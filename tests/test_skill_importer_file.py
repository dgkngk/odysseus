"""parse_zip_bundle — happy paths."""
import io
import zipfile

from services.memory.skill_importer import parse_zip_bundle


# ---------- helpers ----------

def _zip_bytes(entries: dict) -> bytes:
    """Build an in-memory zip from {filename: text_content}."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
    return buf.getvalue()


# ---------- parse_zip_bundle happy path ----------

def test_parse_zip_bundle_single_skill_md():
    blob = _zip_bytes({"SKILL.md": "---\nname: x\n---\nbody"})
    files = parse_zip_bundle(blob)
    assert files == {"SKILL.md": "---\nname: x\n---\nbody"}


def test_parse_zip_bundle_with_sibling_text_files():
    blob = _zip_bytes({
        "SKILL.md": "---\nname: x\n---\nbody",
        "scripts/build.sh": "echo hi\n",
        "templates/page.html": "<p>hi</p>\n",
    })
    files = parse_zip_bundle(blob)
    assert files["SKILL.md"].startswith("---")
    assert files["scripts/build.sh"] == "echo hi\n"
    assert files["templates/page.html"] == "<p>hi</p>\n"


def test_parse_zip_bundle_with_nested_subdir_files():
    """Sibling assets may live in subfolders; SKILL.md stays at root."""
    blob = _zip_bytes({
        "SKILL.md": "---\nname: x\n---\nbody",
        "references/api.json": '{"k": 1}\n',
    })
    files = parse_zip_bundle(blob)
    assert "references/api.json" in files
    assert files["references/api.json"] == '{"k": 1}\n'


def test_parse_zip_bundle_strips_bom_on_skill_md():
    """BOM is stripped only on the SKILL.md entry, not on sibling assets."""
    blob = _zip_bytes({
        "SKILL.md": "\ufeff---\nname: x\n---\nbody",
        "scripts/build.sh": "\ufeff#!/bin/sh\n",  # BOM preserved on siblings
    })
    files = parse_zip_bundle(blob)
    assert files["SKILL.md"].startswith("---")
    assert not files["SKILL.md"].startswith("\ufeff")
    assert files["scripts/build.sh"].startswith("\ufeff")
