"""Shared helpers for the reference plugins."""

from __future__ import annotations

from pathlib import Path

SKILLS_DIR = Path(__file__).parent / "skills"


def skill_md(domain_dir: str) -> str:
    return str(SKILLS_DIR / domain_dir / "SKILL.md")
