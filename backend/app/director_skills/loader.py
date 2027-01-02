from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

SKILLS_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class HarnessSkill:
    id: str
    title: str
    tags: List[str]
    priority: int
    body: str


_CACHE: Optional[List[HarnessSkill]] = None


def _parse_skill_md(path: Path) -> Optional[HarnessSkill]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    meta: Dict[str, str] = {}
    body = raw
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, flags=re.DOTALL)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip().lower()] = v.strip()
        body = m.group(2).strip()
    raw_tags = meta.get("tags", "").strip().strip("[]")
    tags = [t.strip().strip("'\"").lower() for t in raw_tags.split(",") if t.strip()]
    try:
        priority = int(meta.get("priority", "5"))
    except ValueError:
        priority = 5
    return HarnessSkill(
        id=meta.get("id") or path.stem,
        title=meta.get("title") or path.stem.replace("_", " ").title(),
        tags=tags,
        priority=priority,
        body=body,
    )


def load_all_harness_skills() -> List[HarnessSkill]:
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    skills: List[HarnessSkill] = []
    for p in sorted(SKILLS_DIR.glob("*.md")):
        sk = _parse_skill_md(p)
        if sk:
            skills.append(sk)
    _CACHE = skills
    return skills


def select_harness_skills(
    query_text: str,
    *,
    context_text: str = "",
    max_skills: int = 3,
    exclude_ids: Sequence[str] = ("series_distillation",),
) -> List[HarnessSkill]:
    """Prefer explicit intent over incidental model names and fields in workspace data."""
    if max_skills <= 0:
        return []

    def words(text: str) -> str:
        # Match whole words and phrases, treating API underscores and hyphens like spaces.
        return " " + " ".join(re.findall(r"[^\W_]+", (text or "").casefold())) + " "

    query, context = words(query_text), words(context_text)
    scored = []
    for sk in load_all_harness_skills():
        if sk.id in exclude_ids:
            continue
        tags = {words(t) for t in sk.tags if t}
        scored.append((sum(t in query for t in tags), sum(t in context for t in tags), sk))
    scored.sort(key=lambda x: (x[0], x[1], x[2].priority), reverse=True)
    # Keep two defaults when space permits, never exceeding the caller's budget.
    return [sk for i, (direct, ambient, sk) in enumerate(scored[:max_skills]) if i < 2 or direct or ambient]


def get_skill_by_id(skill_id: str) -> Optional[HarnessSkill]:
    for sk in load_all_harness_skills():
        if sk.id == skill_id:
            return sk
    return None
