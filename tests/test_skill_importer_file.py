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


# ---------- Task 2: contract + safety + size + edge cases ----------

import pytest

from services.memory.skill_importer import (
    MAX_FILE_BYTES,
    MAX_FILES,
    SkillImportError,
)


# ---------- SKILL.md contract ----------

def test_parse_zip_bundle_rejects_missing_skill_md():
    blob = _zip_bytes({"scripts/build.sh": "echo hi\n"})
    with pytest.raises(SkillImportError, match="must contain SKILL.md"):
        parse_zip_bundle(blob)


def test_parse_zip_bundle_rejects_skill_md_in_subfolder():
    blob = _zip_bytes({"subdir/SKILL.md": "---\nname: x\n---\nbody"})
    with pytest.raises(SkillImportError, match="at the root, not in a subfolder"):
        parse_zip_bundle(blob)


def test_parse_zip_bundle_rejects_duplicate_skill_md_root_and_nested():
    blob = _zip_bytes({
        "SKILL.md": "---\nname: x\n---\nbody",
        "extra/SKILL.md": "---\nname: y\n---\nbody",
    })
    with pytest.raises(SkillImportError, match="exactly one SKILL.md"):
        parse_zip_bundle(blob)


# ---------- path safety ----------

def test_parse_zip_bundle_rejects_parent_traversal():
    blob = _zip_bytes({
        "SKILL.md": "---\nname: x\n---\nbody",
        "../etc/passwd": "x",
    })
    with pytest.raises(SkillImportError, match="unsafe"):
        parse_zip_bundle(blob)


def test_parse_zip_bundle_rejects_absolute_path():
    blob = _zip_bytes({
        "SKILL.md": "---\nname: x\n---\nbody",
        "/etc/passwd": "x",
    })
    with pytest.raises(SkillImportError, match="Unsafe"):
        parse_zip_bundle(blob)


def test_parse_zip_bundle_rejects_too_long_path():
    long_name = "a" * 201
    blob = _zip_bytes({
        "SKILL.md": "---\nname: x\n---\nbody",
        f"{long_name}.md": "x",
    })
    with pytest.raises(SkillImportError, match="too-long path"):
        parse_zip_bundle(blob)


# ---------- size limits ----------

def test_parse_zip_bundle_rejects_oversized_single_file():
    blob = _zip_bytes({
        "SKILL.md": "---\nname: x\n---\nbody",
        "huge.md": "x" * (MAX_FILE_BYTES + 1),
    })
    with pytest.raises(SkillImportError, match="File too large"):
        parse_zip_bundle(blob)


def test_parse_zip_bundle_rejects_oversized_total():
    entries = {"SKILL.md": "---\nname: x\n---\nbody"}
    for i in range(64):
        entries[f"f{i}.md"] = "x" * 32_000
    blob = _zip_bytes(entries)
    with pytest.raises(SkillImportError, match="exceeds total size"):
        parse_zip_bundle(blob)


def test_parse_zip_bundle_rejects_too_many_files():
    entries = {"SKILL.md": "---\nname: x\n---\nbody"}
    for i in range(MAX_FILES + 1):
        entries[f"f{i}.md"] = "x"
    blob = _zip_bytes(entries)
    with pytest.raises(SkillImportError, match="too many files"):
        parse_zip_bundle(blob)


# ---------- edge cases ----------

def test_parse_zip_bundle_skips_macosx_resource_forks():
    """__MACOSX/._SKILL.md and dotfiles in zip are silently dropped."""
    blob = _zip_bytes({
        "__MACOSX/._SKILL.md": "junk",
        "._junk.md": "junk",
        "SKILL.md": "---\nname: x\n---\nbody",
    })
    files = parse_zip_bundle(blob)
    assert files == {"SKILL.md": "---\nname: x\n---\nbody"}


def test_parse_zip_bundle_rejects_non_text_entry():
    blob = _zip_bytes({
        "SKILL.md": "---\nname: x\n---\nbody",
        "icon.png": "\x89PNG\r\n\x1a\n",
    })
    with pytest.raises(SkillImportError, match="Non-text file"):
        parse_zip_bundle(blob)


def test_parse_zip_bundle_rejects_non_utf8_entry():
    blob = _zip_bytes({
        "SKILL.md": "---\nname: x\n---\nbody",
        "scripts/build.sh": b"\xff\xfe bad bytes",
    })
    with pytest.raises(SkillImportError, match="not valid UTF-8"):
        parse_zip_bundle(blob)


def test_parse_zip_bundle_rejects_corrupt_zip():
    with pytest.raises(zipfile.BadZipFile):
        parse_zip_bundle(b"this is not a zip file at all")


def test_parse_zip_bundle_rejects_encrypted_entry():
    """Stdlib raises RuntimeError on encrypted entries — surface as SkillImportError."""
    import unittest.mock as mock
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("SKILL.md", "---\nname: x\n---\nbody")
    blob = buf.getvalue()
    with mock.patch("zipfile.ZipFile.read", side_effect=RuntimeError("encrypted")):
        with pytest.raises(SkillImportError, match="Encrypted"):
            parse_zip_bundle(blob)


def test_parse_zip_bundle_rejects_duplicate_entry():
    """Two zips entries with the same path → 400 (no silent overwrite)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("SKILL.md", "---\nname: x\n---\nbody")
        zf.writestr("SKILL.md", "different content")
    with pytest.raises(SkillImportError, match="Duplicate entry"):
        parse_zip_bundle(buf.getvalue())
