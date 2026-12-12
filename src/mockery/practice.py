from __future__ import annotations

import contextlib
import json
import os
import re
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field, create_model

from .levels import DEFAULT_LEVEL, normalize_level
from .models import DEFAULT_PRACTICE_ROLE_TITLE, _id_f, _list_f, _now_ms, atomic_write_private, ensure_private_dir
from .practice_conversation import MAX_DESIGN_NOTES_CHARS, PracticeConversation
from .rubrics import CARL, CODING, GENERAL, SIGNAL_SLOTS, STAR, SYSTEM_DESIGN, AnswerFramework, Rubric, rubric_for

PracticeInterviewType = Literal["behavioral", "system_design", "coding", "general"]
PracticeQuestionSource = Literal["bank_only", "resume_jd_tailored", "mixed"]
PracticePhase = Literal["active", "awaiting_debrief", "debriefing", "completed"]
CarlStatus = Literal["strong", "partial", "missing"]
MAX_CACHED_PRACTICE_SESSIONS, MIN_PRAISE_WORDS = 32, 3
_LevelStr = Annotated[str, BeforeValidator(lambda v: normalize_level(v) or DEFAULT_LEVEL)]

class _PracticeConfigBase(BaseModel):
    @property
    def rubric(self) -> Rubric:
        return rubric_for(self.interview_type, self.answer_framework)

PracticeConfig = create_model(
    "PracticeConfig", __base__=_PracticeConfigBase, __module__=__name__,
    interview_type=(PracticeInterviewType, "behavioral"), question_source=(PracticeQuestionSource, "mixed"),
    target_level=(_LevelStr, DEFAULT_LEVEL), coach_style=(Literal["supportive", "balanced"], "supportive"),
    live_coach_nudges=(bool, True), voice_enabled=(bool, True), question_count=(int, Field(default=4, ge=1, le=8)),
    selected_question_id=(str | None, None), answer_framework=(AnswerFramework, "carl"),
)
PracticeQuestionItem = create_model(
    "PracticeQuestionItem", __module__=__name__, id=(str, _id_f("pq")), bank_question_id=(str | None, None),
    source=(Literal["bank", "tailored", "custom"], "bank"), category=(str, "behavioral"), title=(str, ""),
    competency=(str, ""), prompt=(str, ...), carl_focus=(str, ""), follow_ups=(list[str], _list_f()),
    core_requirements=(list[str], _list_f()), deep_dives=(list[str], _list_f()),
    starter_code=(dict[str, str], Field(default_factory=dict)), tests=(dict[str, str], Field(default_factory=dict)),
    difficulty=(str, ""), level_bar=(str, ""), status=(Literal["pending", "active", "completed"], "pending"),
    follow_up_count=(int, 0),
    carl_signals=(dict[str, str], Field(default_factory=lambda: dict.fromkeys(SIGNAL_SLOTS, "missing"))),
)
PracticeTurn = create_model(
    "PracticeTurn", __module__=__name__, id=(str, _id_f("pt")),
    role=(Literal["interviewer", "candidate", "coach"], ...), question_id=(str | None, None), text=(str, ...),
    timestamp_ms=(int, Field(default_factory=_now_ms)), is_retry=(bool, False),
    carl_signals=(dict[str, str] | None, None), coach_tip=(str, ""), fallback_reason=(str, ""),
)

def _fenced(content: str, lang: str = "") -> list[str]:
    fence = "`" * max(3, max((len(r) for r in re.findall(r"`+", content)), default=0) + 1)
    return [f"{fence}{lang}", content, fence]

_PracticeSessionBase = create_model(
    "_PracticeSessionBase", __module__=__name__, id=(str, _id_f("prac")),
    created_at_iso=(str, Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))),
    updated_at_ms=(int, Field(default_factory=_now_ms)), role_title=(str, DEFAULT_PRACTICE_ROLE_TITLE),
    company=(str, ""), config=(PracticeConfig, Field(default_factory=PracticeConfig)), phase=(PracticePhase, "active"),
    questions=(list[PracticeQuestionItem], _list_f()), current_question_index=(int, 0),
    turns=(list[PracticeTurn], _list_f()), live_nudge=(dict[str, Any] | None, None),
    debrief=(dict[str, Any] | None, None), retry_history=(list[dict[str, Any]], _list_f()),
    workspace_revision=(int, 0), workspace_context=(dict[str, Any], Field(default_factory=dict)), llm_conversation=(PracticeConversation | None, None),
)

class PracticeSession(_PracticeSessionBase):
    def current_question(self) -> PracticeQuestionItem | None:
        return self.questions[i] if 0 <= (i := self.current_question_index) < len(self.questions) else None
    def to_markdown(self) -> str:
        header, cfg = self.role_title + (f" · {self.company}" if self.company else ""), self.config
        lines = [
            f"# Mockery AI Practice Coaching Report — {header}", "",
            f"- **Format:** {cfg.interview_type.replace('_', ' ').title()} | **Level:** {cfg.target_level} "
            f"| **Source:** {cfg.question_source.replace('_', ' ')} | **Date:** {self.created_at_iso}", "",
        ]
        def sec(title: str, body: list[str]) -> None:
            lines.extend([f"## {title}", "", *body, ""])
        if isinstance(d := self.debrief, dict):
            if d.get("overall_encouragement"):
                sec("Coach's Note", [str(d["overall_encouragement"])])
            if strengths := [f"- {s}" for s in (d.get("top_strengths") or []) if s]:
                sec("What you did well", strengths)
            if q_reviews := [qr for qr in (d.get("question_reviews") or []) if isinstance(qr, dict)]:
                rubric = cfg.rubric
                fw = f"{rubric.name} " if rubric.named_framework else ""
                fields = (("strength", "Strength"), ("coaching_tip", "Next-Level Tip"), ("carl_reframe", f"Suggested {fw}Reframe"))
                lines.extend([f"## Question-by-question {fw}coaching", ""])
                for idx, qr in enumerate(q_reviews, 1):
                    graded = qr.get("carl") if isinstance(qr.get("carl"), dict) else {}
                    lines.append(f"### Q{idx}: {qr.get('title') or str(qr.get('prompt', ''))[:80]}")
                    if rubric.coached:
                        lines.append(f"- **{rubric.name}:** " + " · ".join(f"{s.label} `{graded.get(s.slot, '—')}`" for s in rubric.signals))
                    lines.extend([*(f"- **{lbl}:** {qr[k]}" for k, lbl in fields if qr.get(k)), ""])
            if isinstance(drill := d.get("retry_drill"), dict) and drill.get("prompt"):
                sec("Recommended 45-second retry drill", [f"- **Focus:** {drill.get('focus', 'Strengthen your answer')}", f"- **Prompt:** {drill['prompt']}"])
        if self.retry_history:
            fb_f = (("encouragement", "Coach Feedback"), ("what_improved", "What Improved"), ("one_more_polish", "One Final Polish"))
            lines.extend(["## Retry drill progress", ""])
            for idx, r in enumerate(self.retry_history, 1):
                fb = r.get("feedback") or {}
                lines.extend([f"### Retry #{idx}", f"> {r.get('candidate_answer', '')}", "", *(f"- **{lbl}:** {fb[k]}" for k, lbl in fb_f if fb.get(k)), ""])
        if isinstance(ws := self.workspace_context, dict):
            for k, h, lim in (("diagram_summary", "System Design Whiteboard Summary", 6000), ("design_notes", "System Design Notes (API / Schema / Math)", MAX_DESIGN_NOTES_CHARS)):
                if val := str(ws.get(k) or "").strip():
                    sec(h, _fenced(val[:lim], "text"))
            if code := str(ws.get("code") or "").strip():
                lang = re.sub(r"[^A-Za-z0-9_+-]", "", str(ws.get("language") or "text")) or "text"
                extra = ["", "**Latest Test Output:**", *_fenced(to[:4000], "text")] if (to := str(ws.get("test_output") or "").strip()) else []
                sec(f"Coding Studio Solution ({lang})", [*_fenced(code[:12000], lang), *extra])
        sec("Full practice transcript", [
            f"- **{'Coach tip' if t.role == 'coach' else 'AI Interviewer' if t.role == 'interviewer' else ('You (Retry)' if t.is_retry else 'You')}:** {t.text}"
            for t in self.turns
        ])
        return "\n".join(lines)

_FILLER_RE = re.compile(
    r"\b(?:u+h+m*|u+m+|h+m+|e+r+m*|a+h+|o+h+|yeah|yep|yes|no|nope|well|so|like|okay|ok|right|sure|"
    r"hi|hello|hey|sorry|pass|skip|next|test|testing|you know|i mean|i guess|let me think|let me see|"
    r"not sure|no idea|i don't know|i dunno|(?:great|good|nice|tough|hard|interesting) question)\b", re.IGNORECASE,
)
_METRIC_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%(?!\w)|(?:ms|s|x|k|m|million|thousand|hours|days|weeks|users|qps|rps)\b)")
_BIG_O_RE = re.compile(r"\bo\(|o of \w")
_CLAUSE_BREAK_RE = re.compile(r"[.;!?,]|\bbut\b|\bthough\b|\bhowever\b")
_NEGATION_RE = re.compile(r"\b(?:not|never|no|without|cannot|forgot|skipped|\w+n't)\b")
_RANK, _LEVEL = {"missing": 0, "partial": 1, "strong": 2}, ("missing", "partial", "strong")

def _real_words(answer_text: str | None) -> int | None:
    text = answer_text or ""
    return None if re.search(r"\d", text) else len(re.findall(r"[A-Za-z']*[A-Za-z][A-Za-z']*", _FILLER_RE.sub(" ", text)))

def said_too_little(answer_text: str | None) -> bool:
    return _real_words(answer_text) == 0

def too_thin_to_praise(answer_text: str | None) -> bool:
    return (words := _real_words(answer_text)) is not None and words < MIN_PRAISE_WORDS

def _affirmed(low: str, cue: str) -> bool:
    return any((at := c.find(cue)) != -1 and not _NEGATION_RE.search(c[:at]) for c in _CLAUSE_BREAK_RE.split(low))

def _cue_level(cues: tuple[str, ...], strong_re: re.Pattern[str] | None = None) -> Any:
    return lambda low, _wc: "strong" if strong_re and strong_re.search(low) else _LEVEL[min(2, sum(_affirmed(low, c) for c in cues))]

def _any_in(low: str, cues: tuple[str, ...]) -> bool:
    return any(k in low for k in cues)

def _setting_lvl(low: str, wc: int) -> str:
    has = _any_in(low, ("when i", "at my", "our team", "project", "problem", "incident", "outage", "context", "situation", "legacy", "migrat", "quarter", "stakeholder", "deadline"))
    return "strong" if has and wc >= 20 else ("partial" if has or wc >= 40 else "missing")

def _action_lvl(low: str, wc: int) -> str:
    has = _any_in(low, ("i designed", "i built", "i led", "i proposed", "i refactored", "i implemented", "i wrote", "i decided", "i aligned", "i benchmarked", "i set up", "i profiled", "i debugged", "my approach", "i chose", "i worked with", "i convinced")) or (" i " in f" {low} " and wc >= 25)
    return "strong" if has and wc >= 35 else ("partial" if has else "missing")

def _outcome_lvl(low: str, _wc: int) -> str:
    return "strong" if _METRIC_RE.search(low) else ("partial" if _any_in(low, ("reduced", "improved", "increased", "shipped", "launched", "saved", "result", "outcome", "impact", "resolved", "adopted", "unblocked")) else "missing")

_SCORERS = {
    CARL.id: {
        "context": _setting_lvl, "action": _action_lvl, "result": _outcome_lvl,
        "learning": lambda low, _wc: "strong" if _any_in(low, ("learned", "takeaway", "next time", "retrospective", "in hindsight", "changed how", "now i always", "lesson", "would do differently", "taught me")) else "missing",
    },
    SYSTEM_DESIGN.id: {
        "context": _cue_level(("requirement", "constraint", "users", "latency", "read-heavy", "write-heavy", "sla", "assum", "scope")),
        "action": _cue_level(("service", "database", "cache", "queue", "load balancer", "api", "shard", "replica", "storage", "gateway")),
        "result": _cue_level(("bottleneck", "throughput", "partition", "hot key", "capacity", "scale", "peak", "load"), _METRIC_RE),
        "learning": _cue_level(("tradeoff", "trade-off", "instead of", "versus", "at the cost", "consistency", "availability", "downside")),
    },
    CODING.id: {
        "context": _cue_level(("approach", "brute force", "plan", "idea", "i would", "i'd", "hash", "pointer", "sort", "stack", "recurs")),
        "action": _cue_level(("works", "passes", "correct", "handles", "returns", "invariant", "walk through", "trace")),
        "result": _cue_level(("complexity", "linear", "constant time", "quadratic", "logarithmic", "log n", "amortized"), _BIG_O_RE),
        "learning": _cue_level(("edge case", "empty", "null", "duplicate", "overflow", "boundary", "negative", "single element", "zero")),
    },
    STAR.id: {
        "context": _setting_lvl, "result": _action_lvl, "learning": _outcome_lvl,
        "action": lambda low, _wc: "strong" if _any_in(low, ("my job was", "my role was", "i was responsible", "my responsibility", "i was asked to", "i was tasked", "it fell to me", "i owned", "my goal was", "i was brought in to")) else ("partial" if _any_in(low, ("needed to", "had to", "the goal", "our goal", "objective", "responsible for", "supposed to")) else "missing"),
    },
    GENERAL.id: {
        "context": lambda low, wc: "strong" if len(re.split(r"[.!?]", low, maxsplit=1)[0].split()) <= 30 and (wc >= 12 or re.search(r"\d", low)) else "partial",
        "action": lambda low, wc: "strong" if _METRIC_RE.search(low) or _any_in(low, ("for example", "for instance", "specifically", "such as", "one time", "last year", "recently")) else ("partial" if "because" in low or wc >= 40 else "missing"),
        "result": lambda low, _wc: _LEVEL[min(2, sum(k in low for k in ("this role", "the role", "this position", "this job", "your team", "this team", "your company", "the company", "your product", "your mission", "your customers", "working here")))],
        "learning": lambda _low, wc: "strong" if wc <= 220 else ("partial" if wc <= 350 else "missing"),
    },
}

def estimate_carl_heuristic(answer_text: str, existing: dict[str, str] | None = None, rubric: Rubric = CARL) -> dict[str, str]:
    low, prev, answered = (answer_text or "").lower(), existing or {}, not said_too_little(answer_text)
    wc, scorers = len(low.split()), _SCORERS.get(rubric.id, _SCORERS[CARL.id])
    return {s: _LEVEL[max(_RANK.get(prev.get(s, "missing"), 0), _RANK[scorers[s](low, wc)] if answered else 0)] for s in SIGNAL_SLOTS}

_STUDIO_NUDGES = {
    "system_design": ("Good momentum", "call out one concrete bottleneck (traffic, storage, or failure mode) and how you'd mitigate it."),
    "coding": ("Nice thinking out loud", "state the time/space complexity and check an edge case before finalizing."),
}

def build_heuristic_nudge(
    carl: dict[str, str], interview_type: str, rubric: Rubric = CARL, answer_text: str | None = None
) -> dict[str, str]:
    too_little = answer_text is not None and said_too_little(answer_text)
    if studio := _STUDIO_NUDGES.get(interview_type):
        return {"tone": "tip", "message": studio[1].capitalize() if too_little else f"{studio[0]} — {studio[1]}"}
    if too_little:
        return {"tone": "tip", "message": rubric.nothing_yet}
    thin = answer_text is not None and too_thin_to_praise(answer_text)
    for slot in rubric.nudge_order:
        if carl.get(slot) == "missing":
            sig, before = rubric.signal(slot), rubric.preceding(slot)
            earned = before is not None and carl.get(before.slot, "missing") != "missing" and not thin
            msg = f"{sig.earned_praise} {sig.nudge}" if earned and sig.earned_praise else sig.nudge
            return {"tone": sig.nudge_tone if earned else "tip", "message": msg}
    return {"tone": "tip", "message": rubric.reframe_tip} if all(carl.get(s, "missing") == "missing" for s in SIGNAL_SLOTS) else {"tone": "encourage", "message": rubric.all_landed}

class PracticeSessionStore:
    """Thread-safe JSON persistence for Practice sessions with 0600 atomic writes and LRU/summary caches."""

    def __init__(self, practice_dir: Path) -> None:
        self.practice_dir = ensure_private_dir(practice_dir)
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, PracticeSession] = OrderedDict()
        self._summary_cache: dict[str, tuple[int, int, dict[str, Any]]] = {}
    @staticmethod
    def _history_extras(
        questions: list[Any], retry_history: list[Any] | None = None, debrief: Any = None, *, scored: bool = True
    ) -> dict[str, Any]:
        w = {"strong": 1.0, "partial": 0.5}
        items = [q if isinstance(q, dict) else q.model_dump() for q in questions]
        focus = next((t for it in items if (t := str(it.get("title") or it.get("competency") or "").strip()[:80])), "")
        revs = debrief.get("question_reviews") or [] if isinstance(debrief, dict) else []
        by_qid = {str(r["question_id"]): r["carl"] for r in reversed(revs) if isinstance(r, dict) and r.get("question_id") and isinstance(r.get("carl"), dict)}
        rows: list[Any] = [by_qid.get(str(it.get("id") or ""), it.get("carl_signals")) for it in items]
        retry_hit = next(
            ((a["feedback"]["carl_after"], str(a.get("question_id") or "").strip() or None) for a in reversed(retry_history or [])
             if isinstance(a, dict) and isinstance(a.get("feedback"), dict) and isinstance(a["feedback"].get("carl_after"), dict)),
            None,
        )
        if retry_hit is not None and rows:
            drill = debrief.get("retry_drill") if isinstance(debrief, dict) else None
            tq = retry_hit[1] or (str(drill["question_id"]).strip() if isinstance(drill, dict) and drill.get("question_id") else None)
            def _pts(s: Any) -> float:
                return sum(w.get(s.get(d), 0.0) for d in SIGNAL_SLOTS) if isinstance(s, dict) else 0.0
            rows[next((i for i, it in enumerate(items) if tq and it.get("id") == tq), min(range(len(rows)), key=lambda i: _pts(rows[i])))] = retry_hit[0]
        graded = [row for row in rows if isinstance(row, dict)]
        score = sum(
            1.0 if (avg := sum(w.get(r.get(d), 0.0) for r in graded) / len(graded)) >= 0.75 else (0.5 if avg >= 0.25 else 0.0)
            for d in SIGNAL_SLOTS
        ) if scored and graded else None
        return {"focus_title": focus, "answered_count": sum(it.get("status") == "completed" for it in items), "score": score}
    @classmethod
    def _summary_from_raw(cls, raw: dict[str, Any], stem: str) -> dict[str, Any]:
        cfg = raw.get("config") or {}
        itype = cfg.get("interview_type", "behavioral")
        rubric = rubric_for(itype, str(cfg.get("answer_framework") or "carl"))
        return {
            "id": raw.get("id", stem), "created_at_iso": raw.get("created_at_iso", ""),
            "role_title": raw.get("role_title", "Practice Interview"), "company": raw.get("company", ""),
            "interview_type": itype, "target_level": normalize_level(cfg.get("target_level")) or DEFAULT_LEVEL,
            "phase": raw.get("phase", "active"), "question_count": len(raw.get("questions") or []),
            "turn_count": len(raw.get("turns") or []), "has_debrief": bool(raw.get("debrief")),
            **cls._history_extras(raw.get("questions") or [], raw.get("retry_history"), raw.get("debrief"), scored=rubric.coached),
        }
    def _safe_path(self, session_id: str) -> Path:
        if not re.match(r"^[A-Za-z0-9_\-]{4,64}$", session_id or ""):
            raise ValueError("Invalid practice session ID.")
        return self.practice_dir / f"{session_id}.json"
    def _put_cache_locked(self, session: PracticeSession) -> None:
        self._cache[session.id] = session.model_copy(deep=True)
        self._cache.move_to_end(session.id)
        while len(self._cache) > MAX_CACHED_PRACTICE_SESSIONS:
            self._cache.popitem(last=False)
    def save(self, session: PracticeSession) -> PracticeSession:
        snap = session.model_copy(deep=True)
        snap.updated_at_ms = _now_ms()
        path, payload = self._safe_path(snap.id), snap.model_dump_json(indent=2).encode("utf-8")
        with self._lock:
            atomic_write_private(path, payload)
            self._put_cache_locked(snap)
            try:
                st = os.stat(path)
                raw = {**snap.model_dump(exclude={"llm_conversation", "workspace_context", "live_nudge"}), "questions": snap.questions}
                self._summary_cache[path.name] = (st.st_mtime_ns, st.st_size, self._summary_from_raw(raw, snap.id))
            except OSError:
                self._summary_cache.pop(path.name, None)
        session.updated_at_ms = snap.updated_at_ms
        return snap.model_copy(deep=True)
    def get(self, session_id: str) -> PracticeSession | None:
        with contextlib.suppress(ValueError):
            path = self._safe_path(session_id)
            with self._lock:
                if session_id in self._cache:
                    self._cache.move_to_end(session_id)
                    return self._cache[session_id].model_copy(deep=True)
                with contextlib.suppress(Exception):
                    sess = PracticeSession.model_validate(json.loads(path.read_text(encoding="utf-8")))
                    self._put_cache_locked(sess)
                    return sess.model_copy(deep=True)
        return None
    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        with self._lock:
            if not self.practice_dir.is_dir():
                self._summary_cache.clear()
                return []
            entries: list[tuple[int, int, str, str]] = []
            with contextlib.suppress(OSError):
                with os.scandir(self.practice_dir) as it:
                    for e in it:
                        with contextlib.suppress(OSError):
                            if e.name.endswith(".json") and not e.name.startswith(".") and e.is_file():
                                st = e.stat()
                                entries.append((st.st_mtime_ns, st.st_size, e.name, e.path))
            for stale in self._summary_cache.keys() - {r[2] for r in entries}:
                self._summary_cache.pop(stale, None)
            for mtime_ns, size, name, full_path in sorted(entries, key=lambda r: r[0], reverse=True)[:limit]:
                if (c := self._summary_cache.get(name)) and c[0] == mtime_ns and c[1] == size:
                    items.append(dict(c[2]))
                else:
                    try:
                        summary = self._summary_from_raw(json.loads(Path(full_path).read_text(encoding="utf-8")), name[:-5])
                        self._summary_cache[name] = (mtime_ns, size, summary)
                        items.append(dict(summary))
                    except Exception:
                        self._summary_cache.pop(name, None)
        return items
