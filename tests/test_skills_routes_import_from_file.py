"""POST /api/skills/import-from-file — md + zip pipeline (T4)."""
import io
import textwrap
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException, Request, UploadFile
from fastapi.datastructures import State

from routes.skills_routes import setup_skills_routes
from services.memory.skill_importer import SkillImportError
from services.memory.skills import SkillsManager


def _md_bytes(content: str) -> bytes:
    return content.encode("utf-8")


def _zip_bytes(entries: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for n, c in entries.items():
            zf.writestr(n, c)
    return buf.getvalue()


def _upload(name: str, data: bytes, content_type: str | None = None) -> UploadFile:
    f = UploadFile(filename=name, file=io.BytesIO(data))
    if content_type:
        from starlette.datastructures import Headers
        f.headers = Headers({"content-type": content_type})
    return f


def _request(user: str | None) -> Request:
    class DummyApp:
        state = State()

    # Stub AuthManager so require_admin() lets our test users through.
    auth_mgr = MagicMock()
    auth_mgr.is_configured = True
    auth_mgr.is_admin = MagicMock(return_value=True)
    DummyApp.state.auth_manager = auth_mgr

    return Request(scope={
        "type": "http",
        "method": "POST",
        "headers": [(b"content-type", b"multipart/form-data; boundary=---")],
        "app": DummyApp(),
        "state": {"current_user": user} if user else {},
    }, receive=lambda: {"type": "http.request", "body": b"", "more_body": False})


def _endpoint(router, path: str, method: str = "POST"):
    return next(
        route.endpoint for route in router.routes
        if route.path == path and method in route.methods
    )


# ---------- happy path ----------

@pytest.mark.asyncio
async def test_import_from_file_md_happy_path(tmp_path):
    sm = SkillsManager(str(tmp_path))
    router = setup_skills_routes(sm)
    fn = _endpoint(router, "/api/skills/import-from-file")

    md = textwrap.dedent("""\
        ---
        name: my-cool-skill
        description: A skill that does a thing
        version: 1.0.0
        ---
        ## When to use
        When you need a thing.

        ## Procedure
        1. Do the thing.
    """)
    file = _upload("my-cool-skill.md", _md_bytes(md))
    result = await fn(_request("alice"), file)

    assert result["ok"] is True
    assert result["skill"]["name"] == "my-cool-skill"
    assert result["files"] == 1
    on_disk = list(sm.load_all())
    assert any(s["name"] == "my-cool-skill" and s.get("owner") == "alice" for s in on_disk)


@pytest.mark.asyncio
async def test_import_from_file_zip_happy_path(tmp_path):
    sm = SkillsManager(str(tmp_path))
    router = setup_skills_routes(sm)
    fn = _endpoint(router, "/api/skills/import-from-file")

    md = textwrap.dedent("""\
        ---
        name: zippy
        description: skill with assets
        ---
        ## Procedure
        1. step a
    """)
    blob = _zip_bytes({
        "SKILL.md": md,
        "scripts/build.sh": "echo build\n",
    })
    file = _upload("zippy.zip", blob)
    result = await fn(_request("bob"), file)

    assert result["ok"] is True
    assert result["files"] == 2
    skill_dir = Path(tmp_path) / "skills" / "imported" / "zippy"
    assert (skill_dir / "SKILL.md").exists()
    assert (skill_dir / "scripts" / "build.sh").exists()


# ---------- error mapping ----------

@pytest.mark.asyncio
async def test_import_from_file_rejects_unsupported_type(tmp_path):
    sm = SkillsManager(str(tmp_path))
    router = setup_skills_routes(sm)
    fn = _endpoint(router, "/api/skills/import-from-file")

    file = _upload("evil.exe", b"\x00\x01\x02")
    with pytest.raises(HTTPException) as exc:
        await fn(_request("alice"), file)
    assert exc.value.status_code == 400
    assert "Unsupported file type" in exc.value.detail


@pytest.mark.asyncio
async def test_import_from_file_rejects_md_without_frontmatter(tmp_path):
    sm = SkillsManager(str(tmp_path))
    router = setup_skills_routes(sm)
    fn = _endpoint(router, "/api/skills/import-from-file")

    file = _upload("junk.md", _md_bytes("just a body, no frontmatter"))
    with pytest.raises(HTTPException) as exc:
        await fn(_request("alice"), file)
    assert exc.value.status_code == 400
    assert "missing required frontmatter" in exc.value.detail


@pytest.mark.asyncio
async def test_import_from_file_rejects_zip_missing_skill_md(tmp_path):
    sm = SkillsManager(str(tmp_path))
    router = setup_skills_routes(sm)
    fn = _endpoint(router, "/api/skills/import-from-file")

    blob = _zip_bytes({"scripts/build.sh": "echo\n"})
    file = _upload("nope.zip", blob)
    with pytest.raises(HTTPException) as exc:
        await fn(_request("alice"), file)
    assert exc.value.status_code == 400
    assert "must contain SKILL.md" in exc.value.detail


@pytest.mark.asyncio
async def test_import_from_file_rejects_corrupt_zip(tmp_path):
    sm = SkillsManager(str(tmp_path))
    router = setup_skills_routes(sm)
    fn = _endpoint(router, "/api/skills/import-from-file")

    file = _upload("bad.zip", b"not a real zip at all")
    with pytest.raises(HTTPException) as exc:
        await fn(_request("alice"), file)
    assert exc.value.status_code == 400
    assert "not a valid zip archive" in exc.value.detail


@pytest.mark.asyncio
async def test_import_from_file_rejects_oversized_upload(tmp_path):
    sm = SkillsManager(str(tmp_path))
    router = setup_skills_routes(sm)
    fn = _endpoint(router, "/api/skills/import-from-file")

    big = b"x" * (20_000_001)  # 20 MB + 1 byte
    file = _upload("big.md", big)
    with pytest.raises(HTTPException) as exc:
        await fn(_request("alice"), file)
    assert exc.value.status_code == 413


# ---------- T7: docs path (distillation) ----------

import unittest.mock as mock


@pytest.mark.asyncio
async def test_import_from_file_pdf_triggers_distillation(tmp_path):
    """PDF upload → text extract → LLM distill → import."""
    sm = SkillsManager(str(tmp_path))
    router = setup_skills_routes(sm)
    fn = _endpoint(router, "/api/skills/import-from-file")

    skill_md = textwrap.dedent("""\
        ---
        name: distilled
        description: distilled from a PDF
        ---
        ## Procedure
        1. step a
    """)

    # Patch: extract_upload_to_text returns pre-extracted text, distill returns the bundle.
    with mock.patch("routes.skills_routes.extract_upload_to_text", return_value="PDF TEXT"), \
         mock.patch("routes.skills_routes.resolve_endpoint", return_value=("http://llm/url", "model-x", {"Authorization": "Bearer test"})), \
         mock.patch("routes.skills_routes.distill_document_to_bundle", new=mock.AsyncMock(return_value=({"SKILL.md": skill_md}, "distilled"))):
        file = _upload("doc.pdf", b"%PDF-1.4 fake", content_type="application/pdf")
        result = await fn(_request("alice"), file)

    assert result["ok"] is True
    assert result["skill"]["name"] == "distilled"
    assert result["files"] == 1


@pytest.mark.asyncio
async def test_import_from_file_docx_triggers_distillation(tmp_path):
    """docx upload → markitdown extract → LLM distill → import."""
    sm = SkillsManager(str(tmp_path))
    router = setup_skills_routes(sm)
    fn = _endpoint(router, "/api/skills/import-from-file")

    skill_md = textwrap.dedent("""\
        ---
        name: docx-distilled
        description: distilled from a docx
        ---
        ## Procedure
        1. x
    """)

    with mock.patch("routes.skills_routes.extract_upload_to_text", return_value="DOCX TEXT"), \
         mock.patch("routes.skills_routes.resolve_endpoint", return_value=("http://llm/url", "model-x", {"Authorization": "Bearer test"})), \
         mock.patch("routes.skills_routes.distill_document_to_bundle", new=mock.AsyncMock(return_value=({"SKILL.md": skill_md}, "docx-distilled"))):
        file = _upload("doc.docx", b"PK\x03\x04 fake", content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        result = await fn(_request("bob"), file)

    assert result["ok"] is True
    assert result["skill"]["name"] == "docx-distilled"


@pytest.mark.asyncio
async def test_import_from_file_no_utility_model_returns_400(tmp_path):
    """No utility model configured → 400 with friendly message (V22)."""
    sm = SkillsManager(str(tmp_path))
    router = setup_skills_routes(sm)
    fn = _endpoint(router, "/api/skills/import-from-file")

    # extract_upload_to_text is mocked so the test isolates the resolve_endpoint branch.
    with mock.patch("routes.skills_routes.extract_upload_to_text", return_value="text"), \
         mock.patch("routes.skills_routes.resolve_endpoint", return_value=("", "", {})):
        file = _upload("doc.pdf", b"%PDF-1.4 fake", content_type="application/pdf")
        with pytest.raises(HTTPException) as exc:
            await fn(_request("alice"), file)
    assert exc.value.status_code == 400
    assert "utility model" in exc.value.detail.lower()


@pytest.mark.asyncio
async def test_import_from_file_distill_failure_returns_400(tmp_path):
    """DistillDocumentToBundle raises SkillImportError → 400 (V30)."""
    sm = SkillsManager(str(tmp_path))
    router = setup_skills_routes(sm)
    fn = _endpoint(router, "/api/skills/import-from-file")

    with mock.patch("routes.skills_routes.extract_upload_to_text", return_value="text"), \
         mock.patch("routes.skills_routes.resolve_endpoint", return_value=("http://llm/url", "model-x", {"Authorization": "Bearer test"})), \
         mock.patch("routes.skills_routes.distill_document_to_bundle", new=mock.AsyncMock(side_effect=SkillImportError("model returned junk"))):
        file = _upload("doc.pdf", b"%PDF-1.4 fake", content_type="application/pdf")
        with pytest.raises(HTTPException) as exc:
            await fn(_request("alice"), file)
    assert exc.value.status_code == 400
    assert "model returned junk" in exc.value.detail
