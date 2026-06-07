"""Frontmatter gate: _skill_has_minimum_content."""
from services.memory.skill_format import Skill, _skill_has_minimum_content


def test_frontmatter_gate_rejects_empty_skill():
    """All-empty Skill (no real name, no desc, no body sections) fails the gate."""
    sk = Skill(name="skill", description="", when_to_use="", procedure=[])
    assert _skill_has_minimum_content(sk) is False


def test_frontmatter_gate_accepts_real_name_and_description():
    sk = Skill(name="my-skill", description="does X", when_to_use="", procedure=[])
    assert _skill_has_minimum_content(sk) is True


def test_frontmatter_gate_accepts_name_and_when_to_use():
    sk = Skill(name="my-skill", description="", when_to_use="when y happens", procedure=[])
    assert _skill_has_minimum_content(sk) is True


def test_frontmatter_gate_rejects_lone_real_name():
    """Only 1 of 4 fields → fail."""
    sk = Skill(name="my-skill", description="", when_to_use="", procedure=[])
    assert _skill_has_minimum_content(sk) is False
