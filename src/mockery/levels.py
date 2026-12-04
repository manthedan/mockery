"""Role-neutral seniority levels shared by Practice sessions, job listings, and question banks."""

from __future__ import annotations

SENIORITY_LEVELS: tuple[str, ...] = ("Entry", "Mid", "Senior", "Lead", "Manager")
DEFAULT_LEVEL = "Senior"

_LEVEL_ALIASES: dict[str, str] = {
    **{level.lower(): level for level in SENIORITY_LEVELS},
    **{k: "Entry" for k in ("l3", "e3", "junior")},
    **{k: "Mid" for k in ("l4", "e4")},
    **{k: "Senior" for k in ("l5", "e5")},
    **{k: "Lead" for k in ("l6", "e6", "l7", "e7", "staff", "staff+", "principal")},
    "em": "Manager",
}


def normalize_level(raw: object) -> str:
    text = str(raw or "").strip()
    return _LEVEL_ALIASES.get(text.lower(), text)
