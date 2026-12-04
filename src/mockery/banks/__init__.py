from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import re
import tempfile
import threading
from collections import namedtuple
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from ..levels import normalize_level
from ..models import short_id

logger = logging.getLogger("mockery.banks")
BUNDLED_BANKS_DIR = Path(__file__).resolve().parent
MY_QUESTION_CATEGORIES = ("behavioral", "general", "system_design", "coding")
MY_PACK_TITLE, MY_QUESTIONS_LOCK_FILE, MY_PACK_WRITE_ATTEMPTS = "My questions", ".my_questions.lock", 3
MAX_MY_QUESTIONS, MAX_MY_QUESTION_CHARS, MAX_QUESTION_TITLE_CHARS = 300, 6_000, 64
_JD_TOKEN_RE, _Q_WORD_RE = re.compile(r"[a-z0-9][a-z0-9+#.\-]{1,24}"), re.compile(r"[a-z0-9]{4,20}")
_BLANK_LINE_RE, _WS_RUN_RE = re.compile(r"\n[ \t]*\n+"), re.compile(r"\s+")
_LIST_MARKER_RE = re.compile(r"^(?:[-*•–]|\(?\d{1,3}[.)])[ \t]+")
_LIST_SPLIT_RE = re.compile(r"\n(?=(?:[-*•–]|\(?\d{1,3}[.)])[ \t]+)")
_T = TypeVar("_T")
_IQ = namedtuple("_IQ", "id raw levels levels_lower comp_lower jd_tags_lower text_tokens")
_Pack = namedtuple("_Pack", "mtime_ns size meta cat_lower indexed by_id mine")
_MY_PACK_FILES = {f"my_{cat}.json": cat for cat in MY_QUESTION_CATEGORIES}

class MyQuestionsError(ValueError):
    """A saved-question change that cannot be applied; message is user-facing."""
def my_pack_id(category: str) -> str:
    return f"my_{category}"
def title_from_prompt(prompt: str) -> str:
    first = (prompt.strip().splitlines() or [""])[0].strip()
    return first if len(first) <= MAX_QUESTION_TITLE_CHARS else first[: MAX_QUESTION_TITLE_CHARS - 1].rstrip() + "…"
def split_pasted_questions(text: str) -> list[str]:
    if not (cleaned := text.replace("\r\n", "\n").replace("\r", "\n").strip()):
        return []
    blocks = _BLANK_LINE_RE.split(cleaned) if _BLANK_LINE_RE.search(cleaned) else cleaned.split("\n")
    items = [
        it for b in blocks for lines in ([ln.strip() for ln in b.strip().split("\n")],) for joined in ("\n".join(lines),)
        for it in (_LIST_SPLIT_RE.split(joined) if sum(bool(_LIST_MARKER_RE.match(ln)) for ln in lines) >= 2 else [joined])
    ]
    return [q for it in items if re.search(r"[^\W_]", q := _LIST_MARKER_RE.sub("", it, count=1).strip())]
def _question_key(prompt: str) -> str:
    return _WS_RUN_RE.sub(" ", prompt.strip())

def _parse_pack(path: Path, is_bundled: bool, st: os.stat_result) -> Any:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(raw_qs := data.get("questions"), list):
        return None
    my_cat = None if is_bundled else _MY_PACK_FILES.get(path.name)
    cat = my_cat or str(data.get("category") or "general")
    meta = {
        "pack_id": my_pack_id(my_cat) if my_cat else str(data.get("pack_id") or path.stem),
        "title": str(data.get("title") or path.stem), "category": cat, "version": str(data.get("version") or "1.0"),
        "description": str(data.get("description") or ""), "bundled": is_bundled, "question_count": len(raw_qs), "questions": raw_qs,
    }
    indexed = [
        _IQ(str(q["id"]), q, lvls, frozenset(x.lower() for x in lvls), str(q.get("competency") or "").lower(),
            tuple(str(t).lower() for t in (q.get("jd_tags") or [])),
            tuple(_Q_WORD_RE.findall(f"{q.get('title', '')} {q.get('competency', '')} {q.get('prompt', '')}".lower())))
        for q in raw_qs if isinstance(q, dict) and q.get("id")
        for lvls in (tuple(dict.fromkeys(normalize_level(x) for x in (q.get("levels") or []))),)
    ]
    return _Pack(st.st_mtime_ns, st.st_size, meta, cat.lower(), indexed, {iq.id: iq for iq in reversed(indexed)}, my_cat is not None)

class QuestionBankStore:
    """Loads bundled + user JSON question packs with `(mtime_ns, size)` caching and JD scoring."""

    def __init__(self, user_banks_dir: Path | None = None) -> None:
        self.bundled_dir, self.user_dir = BUNDLED_BANKS_DIR, user_banks_dir
        self._lock, self._my_questions_lock = threading.Lock(), threading.Lock()
        self._pack_cache: dict[tuple[str, bool], Any] = {}
    @staticmethod
    def _mat(cp: Any, iq: Any) -> dict[str, Any]:
        return {**iq.raw, "levels": list(iq.levels), "pack_id": cp.meta["pack_id"], "category": cp.meta["category"], "mine": cp.mine}
    def _load_cached_packs(self) -> list[Any]:
        dirs = [(self.bundled_dir, True), *([(self.user_dir, False)] if self.user_dir else [])]
        live, loaded = set(), []
        with self._lock:
            for d, is_bundled in dirs:
                for path in (sorted(d.glob("*.json")) if d.is_dir() else ()):
                    key = (str(path), is_bundled)
                    try:
                        st = os.stat(path)
                        live.add(key)
                        c = self._pack_cache.get(key)
                        cp = c if c and c.mtime_ns == st.st_mtime_ns and c.size == st.st_size else _parse_pack(path, is_bundled, st)
                        if cp is None:
                            self._pack_cache.pop(key, None)
                        else:
                            self._pack_cache[key] = cp
                            loaded.append(cp)
                    except Exception as exc:
                        self._pack_cache.pop(key, None)
                        if not isinstance(exc, OSError):
                            logger.warning("Failed to parse question bank %s: %s", path, exc)
            for stale in self._pack_cache.keys() - live:
                self._pack_cache.pop(stale, None)
        return loaded
    def list_packs(self) -> list[dict[str, Any]]:
        return [{**cp.meta, "questions": [dict(q) if isinstance(q, dict) else q for q in cp.meta["questions"]]} for cp in self._load_cached_packs()]
    def list_questions(
        self, *, category: str | None = None, level: str | None = None, competency: str | None = None, jd_text: str | None = None
    ) -> list[dict[str, Any]]:
        cat_n, lvl_n, comp_n = (category or "").strip().lower(), normalize_level(level).lower(), (competency or "").strip().lower()
        jd_low = (jd_text or "").lower() if (jd_text and jd_text.strip()) else ""
        jd_toks = set(_JD_TOKEN_RE.findall(jd_low)) if jd_low else set()
        results = [
            {**self._mat(cp, iq), **({"jd_relevance_score": 3 * sum(t in jd_low or t in jd_toks for t in iq.jd_tags_lower) + sum(t in jd_toks for t in iq.text_tokens)} if jd_low else {})}
            for cp in self._load_cached_packs() if not cat_n or cp.cat_lower == cat_n
            for iq in cp.indexed if (not lvl_n or not iq.levels_lower or lvl_n in iq.levels_lower) and (not comp_n or comp_n in iq.comp_lower)
        ]
        return sorted(results, key=lambda it: int(it.get("jd_relevance_score", 0)), reverse=True) if jd_low else results
    def get_question(self, question_id: str, *, category: str | None = None) -> dict[str, Any] | None:
        wanted = (category or "").strip().lower()
        packs = sorted(self._load_cached_packs(), key=lambda c: c.cat_lower != wanted)
        return next((self._mat(cp, iq) for cp in packs if (iq := cp.by_id.get(question_id)) is not None), None)
    def _my_pack_path(self, category: str) -> Path:
        if category not in MY_QUESTION_CATEGORIES:
            raise MyQuestionsError(f"Unknown interview format: {category}")
        if self.user_dir is None:
            raise MyQuestionsError("This install has no folder for saved questions.")
        return self.user_dir / f"{my_pack_id(category)}.json"
    @staticmethod
    def _file_version(path: Path) -> tuple[int, int] | None:
        with contextlib.suppress(FileNotFoundError):
            return (st := path.stat()).st_mtime_ns, st.st_size
        return None
    @classmethod
    def _read_my_pack(cls, path: Path, category: str) -> tuple[dict[str, Any], tuple[int, int] | None]:
        if (ver := cls._file_version(path)) is None:
            desc = "Questions you saved in Mockery. Edit this file freely; each question needs an id and a prompt."
            return {"pack_id": my_pack_id(category), "title": MY_PACK_TITLE, "category": category, "version": "1.0", "description": desc, "questions": []}, None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise MyQuestionsError(f"{path.name} could not be read, so it was left untouched: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
            raise MyQuestionsError(f"{path.name} is not a question pack, so it was left untouched.")
        return data, ver
    def _change_my_pack(self, category: str, change: Callable[[dict[str, Any]], _T]) -> _T:
        path = self._my_pack_path(category)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._my_questions_lock, open(path.parent / MY_QUESTIONS_LOCK_FILE, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            for _ in range(MY_PACK_WRITE_ATTEMPTS):
                data, version = self._read_my_pack(path, category)
                before, result = json.dumps(data, sort_keys=True), change(data)
                if json.dumps(data, sort_keys=True) == before:
                    return result
                fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
                with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                    tmp.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
                tmp_path = Path(tmp_name)
                if self._file_version(path) == version:
                    tmp_path.replace(path)
                    return result
                tmp_path.unlink()
        raise MyQuestionsError(f"{path.name} kept changing while it was being saved. Try again in a moment.")
    def add_my_questions(self, category: str, prompts: list[str]) -> tuple[list[dict[str, Any]], int]:
        texts = [p.strip() for p in prompts if p.strip()]
        if bad := next((t for t in texts if len(t) > MAX_MY_QUESTION_CHARS), None):
            raise MyQuestionsError(f"A question is longer than {MAX_MY_QUESTION_CHARS:,} characters: {title_from_prompt(bad)}")
        def add(data: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
            qs: list[Any] = data["questions"]
            known = {_question_key(str(q.get("prompt") or "")) for q in qs if isinstance(q, dict)}
            taken = {str(q.get("id")) for q in qs if isinstance(q, dict)}
            unique = [t for t in texts if (k := _question_key(t)) not in known and not known.add(k)]
            if len(qs) + len(unique) > MAX_MY_QUESTIONS:
                raise MyQuestionsError(f"My questions holds up to {MAX_MY_QUESTIONS} per format. Remove some before adding more.")
            added = [{"id": next(i for i in iter(lambda: short_id("my"), "") if i not in taken and not taken.add(i)),
                      "title": title_from_prompt(t), "competency": "Your question", "prompt": t} for t in unique]
            qs.extend(added)
            return added, len(texts) - len(unique)
        return self._change_my_pack(category, add)
    def delete_my_question(self, category: str, question_id: str) -> bool:
        def remove(data: dict[str, Any]) -> bool:
            if (idx := next((i for i, q in enumerate(data["questions"]) if isinstance(q, dict) and str(q.get("id")) == question_id), -1)) < 0:
                return False
            del data["questions"][idx]
            return True
        return self._my_pack_path(category).exists() and self._change_my_pack(category, remove)
