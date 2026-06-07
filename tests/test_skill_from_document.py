"""Unit tests for skill_from_document distillation helpers (T6)."""
import pytest

from services.memory.skill_from_document import (
    _parse_distill_json,
    bundle_from_distill,
    extract_upload_to_text,
    split_document_chunks,
)
from services.memory.skill_importer import (
    MAX_FILES,
    SkillImportError,
)


# ---------- extract_upload_to_text ----------

def test_extract_upload_to_text_decodes_markdown_utf8():
    text = "# Hello\n\nWorld"
    assert extract_upload_to_text(text.encode("utf-8"), "foo.md") == text


def test_extract_upload_to_text_decodes_plain_text():
    text = "just some text\non two lines"
    assert extract_upload_to_text(text.encode("utf-8"), "notes.txt") == text


def test_extract_upload_to_text_strips_trailing_whitespace():
    # The impl uses str.strip() on decoded text — trailing whitespace goes.
    # (BOM is NOT stripped by str.strip() in Python 3, so we don't assert that.)
    text = "# Title\n\nBody  "
    assert extract_upload_to_text(text.encode("utf-8"), "x.markdown") == "# Title\n\nBody"


def test_extract_upload_to_text_rejects_garbage_extension():
    with pytest.raises(SkillImportError, match="unsupported file type"):
        extract_upload_to_text(b"binary stuff", "evil.exe")


def test_extract_upload_to_text_rejects_empty_bytes():
    with pytest.raises(SkillImportError, match="empty"):
        extract_upload_to_text(b"", "x.md")


# ---------- split_document_chunks ----------

def test_split_document_chunks_short_returns_one():
    text = "short text"
    assert split_document_chunks(text) == ["short text"]


def test_split_document_chunks_prefers_paragraph_breaks():
    """Long text should split at \\n\\n boundaries, not in the middle of a word."""
    body = ("paragraph one line a\nline b\n\n"
            "paragraph two line a\nline b\n\n"
            "paragraph three line a\nline b")
    # Force multiple chunks by setting a small chunk_size
    text = body * 20  # ~1200 chars
    chunks = split_document_chunks(text, chunk_size=200)
    assert len(chunks) >= 2
    # Each chunk should end at a paragraph boundary (or hard cut)
    for c in chunks:
        assert not c.endswith("\n\n"), "trailing paragraph break should be stripped"


def test_split_document_chunks_caps_at_max_chunks():
    """Long text → at most 16 chunks; tail is appended to last chunk."""
    text = "a" * 100_000
    chunks = split_document_chunks(text, chunk_size=200)
    # The implementation caps at MAX_CHUNKS=16 and may append a tail
    assert len(chunks) <= 17  # 16 + 1 tail
    assert all(len(c) > 0 for c in chunks)


def test_split_document_chunks_empty_returns_empty():
    assert split_document_chunks("") == []
    assert split_document_chunks("   \n\n  ") == []


# ---------- _parse_distill_json ----------

def test_parse_distill_json_clean_dict():
    raw = '{"name": "x", "skill_md": "hi"}'
    out = _parse_distill_json(raw)
    assert out == {"name": "x", "skill_md": "hi"}


def test_parse_distill_json_strips_fenced_block():
    raw = '```json\n{"name": "x"}\n```'
    out = _parse_distill_json(raw)
    assert out == {"name": "x"}


def test_parse_distill_json_finds_outermost_object():
    raw = 'prefix\n{"name": "x", "skill_md": "hi"}\nsuffix'
    out = _parse_distill_json(raw)
    assert out == {"name": "x", "skill_md": "hi"}


def test_parse_distill_json_retries_with_comma_strip():
    """Trailing comma in the LLM output should still parse."""
    raw = '{"name": "x", "skill_md": "hi",}'  # trailing comma
    out = _parse_distill_json(raw)
    assert out == {"name": "x", "skill_md": "hi"}


def test_parse_distill_json_rejects_no_object():
    with pytest.raises(SkillImportError, match="did not return skill JSON"):
        _parse_distill_json("no json here at all")


# ---------- bundle_from_distill ----------

def test_bundle_from_distill_requires_skill_md():
    with pytest.raises(SkillImportError, match="missing skill_md"):
        bundle_from_distill({"name": "x", "skill_md": ""})


def test_bundle_from_distill_basic():
    data = {
        "name": "x",
        "skill_md": "---\nname: x\ndescription: d\n---\nbody",
        "references": {"glossary.md": "term1: def1\nterm2: def2\n"},
    }
    out = bundle_from_distill(data)
    assert out["SKILL.md"].startswith("---")
    assert "glossary.md" in out


def test_bundle_from_distill_caps_at_max_files():
    """If references exceed MAX_FILES, only MAX_FILES - 1 are kept (SKILL.md is one)."""
    refs = {f"f{i}.md": f"content {i}" for i in range(MAX_FILES + 5)}
    data = {
        "name": "x",
        "skill_md": "---\nname: x\ndescription: d\n---\nbody",
        "references": refs,
    }
    out = bundle_from_distill(data)
    assert len(out) <= MAX_FILES
    assert "SKILL.md" in out
