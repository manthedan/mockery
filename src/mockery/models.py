from __future__ import annotations

import contextlib
import hashlib
import json
import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, create_model

SpeakerRole = Literal["interviewer", "candidate"]
CaptureMode = Literal["remote_meet", "in_person"]
InterviewType = Literal["behavioral", "system_design", "coding", "general"]
HireSignal = Literal["strong_no_hire", "lean_no_hire", "lean_hire", "strong_hire"]
Confidence = Literal["high", "medium", "low"]

_PRESETS: tuple[tuple[Any, ...], ...] = (
    ("gemini", "Google Gemini", "cloud", "Free tier available", "Fastest free-tier cloud setup via Google AI Studio.",
     "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash", "gemini-2.5-pro", {"signup_url": "https://aistudio.google.com/apikey"}),
    ("anthropic", "Anthropic Claude", "cloud", "High quality", "Direct Anthropic Messages API (Haiku for live probes, Sonnet for calibration).",
     "https://api.anthropic.com/v1", "claude-haiku-4-5-20251001", "claude-sonnet-4-5-20250929", {"signup_url": "https://console.anthropic.com/settings/keys"}),
    ("openai", "OpenAI", "cloud", "Popular", "GPT-4.1 mini for live probes, GPT-4.1 for blind calibration.",
     "https://api.openai.com/v1", "gpt-4.1-mini", "gpt-4.1", {"signup_url": "https://platform.openai.com/api-keys"}),
    ("deepseek", "DeepSeek", "cloud", "Low cost", "DeepSeek Flash for fast live probes + Reasoner for debriefs.",
     "https://api.deepseek.com/v1", "deepseek-flash", "deepseek-reasoner", {"signup_url": "https://platform.deepseek.com/api_keys"}),
    ("openrouter", "OpenRouter (Any Model)", "cloud", "Multi-model", "Single API key for Gemini, Claude, GPT, DeepSeek, and Llama.",
     "https://openrouter.ai/api/v1", "google/gemini-2.5-flash", "anthropic/claude-sonnet-4", {"signup_url": "https://openrouter.ai/keys"}),
    ("omlx", "oMLX (Apple Silicon MLX)", "local", "Offline · MLX", "Apple Silicon MLX server with continuous batching & KV caching (default port 8000).",
     "http://localhost:8000/v1", "local-model", "local-model", {"signup_url": "https://github.com/jundot/omlx", "optional_key": True}),
    ("ollama", "Ollama (100% Local)", "local", "Offline", "Runs privately on your Mac via Ollama (16 GB+ unified memory recommended).",
     "http://localhost:11434/v1", "qwen2.5:7b", "qwen2.5:14b", {"signup_url": "https://ollama.com/download"}),
    ("lmstudio", "LM Studio (100% Local)", "local", "Offline", "Connects to LM Studio's local OpenAI server on port 1234.",
     "http://localhost:1234/v1", "local-model", "local-model", {"signup_url": "https://lmstudio.ai"}),
    ("claude_cli", "Claude Code CLI", "cli", "Existing subscription", "Uses your signed-in Claude Code CLI with zero API key.",
     "cli://claude", "haiku", "sonnet", {"cli_bin": "claude"}),
    ("codex_cli", "OpenAI Codex CLI", "cli", "Existing subscription", "Uses your signed-in Codex CLI with zero API key.",
     "cli://codex", "gpt-5.1-codex-mini", "gpt-5.1-codex", {"cli_bin": "codex"}),
    ("gemini_cli", "Gemini CLI", "cli", "Existing account", "Uses your signed-in Gemini CLI with zero API key.",
     "cli://gemini", "gemini-2.5-flash", "gemini-2.5-pro", {"cli_bin": "gemini"}),
    ("agy", "agy CLI", "cli", "Local CLI", "Uses your local agy CLI with zero API key.",
     "cli://agy", "gemini-4-hydrogen:low", "gemini-4-hydrogen:high", {"cli_bin": "agy"}),
    ("pi", "pi CLI", "cli", "Local CLI", "Uses your local pi CLI with zero API key.",
     "cli://pi", "openai-codex/gpt-6-luna:low", "openai-codex/gpt-6.2-sol:high", {"cli_bin": "pi"}),
)
LLM_PRESETS: dict[str, dict[str, Any]] = {
    k: {"label": lbl, "category": cat, "badge": bdg, "hint": hint, "requires_key": cat == "cloud",
        "base_url": url, "fast_model": fast, "calibration_model": cal, **extra}
    for k, lbl, cat, bdg, hint, url, fast, cal, extra in _PRESETS
}
DEFAULT_PARAKEET_MODEL = "mlx-community/parakeet-tdt-0.6b-v2"
PARAKEET_CHECKPOINTS: dict[str, str] = {
    "mlx-community/parakeet-tdt-0.6b-v2": "Parakeet TDT 0.6B v2 (English — recommended)",
    "mlx-community/parakeet-tdt-0.6b-v3": "Parakeet TDT 0.6B v3 (Multilingual — 25 languages)",
}
DEFAULT_PRACTICE_ROLE_TITLE = "General role"

def _now_ms() -> int:
    return int(time.time() * 1000)
def short_id(prefix: str = "") -> str:
    uid = uuid.uuid4().hex[:8]
    return f"{prefix}_{uid}" if prefix else uid
def fmt_ms(ms: int) -> str:
    m, s = divmod(max(0, ms // 1000), 60)
    return f"{m:02d}:{s:02d}"
def ensure_private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(path, 0o700)
    return path
def atomic_write_private(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.stem}.{secrets.token_hex(6)}.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp), str(path))
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(str(tmp))
        raise
def _id_f(prefix: str) -> Any:
    return Field(default_factory=lambda: short_id(prefix))
def _list_f() -> Any:
    return Field(default_factory=list)

Utterance = create_model(
    "Utterance", __module__=__name__, id=(str, _id_f("utt")), rev=(int, 1), final=(bool, True),
    speaker=(SpeakerRole, ...), text=(str, ...), start_ms=(int, ...), end_ms=(int, ...),
)
ProbeSuggestion = create_model("ProbeSuggestion", __module__=__name__, angle=(str, ...), question=(str, ...), why=(str, ...))
DiveDeeperResponse = create_model(
    "DiveDeeperResponse", __module__=__name__, qa_id=(str, ...), quick_read=(str, ...),
    probes=(list[ProbeSuggestion], ...), generated_at_ms=(int, Field(default_factory=_now_ms)),
    model_used=(str, ""), based_on_utt_count=(int, 0), based_on_rev_sum=(int, 0),
)
CardTimingStat = create_model(
    "CardTimingStat", __module__=__name__, qa_id=(str, ...), badge=(str, ...), title=(str, ...),
    span_seconds=(float, ...), interviewer_speak_seconds=(float, ...), candidate_speak_seconds=(float, ...),
    interviewer_words=(int, ...), candidate_words=(int, ...),
)
SessionMetrics = create_model(
    "SessionMetrics", __module__=__name__, duration_seconds=(float, 0.0), interviewer_speak_seconds=(float, 0.0),
    candidate_speak_seconds=(float, 0.0), total_utterances=(int, 0), qa_count=(int, 0), interviewer_words=(int, 0),
    candidate_words=(int, 0), interviewer_talk_pct=(float, 0.0), candidate_talk_pct=(float, 0.0),
    interviewer_time_pct=(float, 0.0), candidate_time_pct=(float, 0.0), avg_candidate_words_per_qa=(float, 0.0),
    probes_requested=(int, 0), echo_bleed_dropped=(int, 0), per_card=(list[CardTimingStat], _list_f()),
)
InterviewerSelfRating = create_model(
    "InterviewerSelfRating", __module__=__name__, hire_signal=(HireSignal, ...), perceived_level=(str, ""),
    gut_rationale=(str, ""), biggest_concern=(str, ""), submitted_at_ms=(int, Field(default_factory=_now_ms)),
)
TurnSegment = create_model("TurnSegment", __module__=__name__, speaker=(SpeakerRole, ...), text=(str, ...))
TurnTriagePlan = create_model(
    "TurnTriagePlan", __module__=__name__, utterance_id=(str, ...), segments=(list[TurnSegment], _list_f()),
    card_action=(Literal["keep_in_current", "open_new_card", "ignore_backchannel"], "keep_in_current"),
    suggested_title=(str, ""), confidence=(Confidence, "high"), rationale=(str, ""),
)
PendingReviewItem = create_model(
    "PendingReviewItem", __module__=__name__, id=(str, _id_f("rev")), utterance_id=(str, ...), qa_id=(str | None, None),
    kind=(Literal["flip_speaker", "split_card", "split_mixed_turn"], ...), suggested_speaker=(SpeakerRole | None, None),
    suggested_segments=(list[TurnSegment], _list_f()), suggested_title=(str, ""), rationale=(str, ""), confidence=(Confidence, "medium"),
)
SessionConfig = create_model(
    "SessionConfig", __module__=__name__, role_title=(str, ""), interview_type=(InterviewType, "behavioral"),
    mode=(CaptureMode, "remote_meet"), rubric_notes=(str, ""), save_raw_audio=(bool, False), auto_diarize=(bool, True),
)

class _QABase(BaseModel):
    def badge_prefix(self) -> str:
        return "P" if self.card_kind == "phase" else "Q"

QAGroup = create_model(
    "QAGroup", __base__=_QABase, __module__=__name__, id=(str, _id_f("qa")), index=(int, ...),
    card_kind=(Literal["question", "phase"], "question"), title=(str, ...), main_question=(str, ""),
    title_source=(Literal["lead", "manual", "topic"], "topic"),
    utterance_ids=(list[str], _list_f()), dive_deeper_history=(list[DiveDeeperResponse], _list_f()),
    speculative_cache=(DiveDeeperResponse | None, None), notes=(str, ""), started_ms=(int, 0), updated_ms=(int, 0),
)

def _tally(utts: list[Utterance]) -> tuple[int, int, int, int, float]:
    iw = sum(len(u.text.split()) for u in utts if u.speaker == "interviewer")
    cw = sum(len(u.text.split()) for u in utts if u.speaker != "interviewer")
    im = sum(max(0, u.end_ms - u.start_ms) for u in utts if u.speaker == "interviewer")
    cm = sum(max(0, u.end_ms - u.start_ms) for u in utts if u.speaker != "interviewer")
    span = max(0.0, (max(u.end_ms for u in utts) - min(u.start_ms for u in utts)) / 1000.0) if utts else 0.0
    return iw, cw, im, cm, span
def _pct(num: float, den: float) -> float:
    return round(num / den * 100.0, 1) if den else 0.0

_SessionBase = create_model(
    "_SessionBase", __module__=__name__,
    id=(str, Field(default_factory=lambda: time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:4])),
    created_at_iso=(str, Field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S%z"))),
    started_epoch_ms=(int, Field(default_factory=_now_ms)), ended_epoch_ms=(int | None, None),
    elapsed_capture_ms=(int, 0), journal_offset=(int | None, None),
    config=(SessionConfig, Field(default_factory=SessionConfig)), utterances=(list[Utterance], _list_f()),
    warmup_utterance_ids=(list[str], _list_f()), qa_groups=(list[QAGroup], _list_f()),
    pending_reviews=(list[PendingReviewItem], _list_f()), echo_bleed_dropped=(int, 0),
    calibration_evidence=(str | None, None),
    self_rating=(InterviewerSelfRating | None, None), calibration_markdown=(str | None, None),
)

class InterviewSession(_SessionBase):
    def evidence_digest(self) -> str:
        evidence = (
            self.config.role_title, self.config.interview_type, self.config.rubric_notes,
            self.self_rating.model_dump(exclude={"submitted_at_ms"}) if self.self_rating else None,
            [(u.id, u.rev, u.final, u.speaker, u.text, u.start_ms, u.end_ms) for u in self.utterances],
            [(q.id, q.index, q.card_kind, q.title, q.notes, q.utterance_ids) for q in self.qa_groups],
        )
        return hashlib.sha256(json.dumps(evidence, ensure_ascii=False).encode()).hexdigest()

    @property
    def calibration_current(self) -> bool:
        return bool(self.calibration_markdown and self.calibration_evidence == self.evidence_digest())

    def record_calibration(self, markdown: str) -> None:
        self.calibration_evidence = self.evidence_digest()
        self.calibration_markdown = markdown

    def utterance_map(self) -> dict[str, Utterance]:
        return {u.id: u for u in self.utterances}
    def upsert_utterance_with_status(self, incoming: Utterance) -> tuple[Utterance, bool, bool]:
        for idx, existing in enumerate(self.utterances):
            if existing.id == incoming.id:
                if incoming.rev >= existing.rev:
                    self.utterances[idx] = incoming
                    return incoming, False, True
                return existing, False, False
        self.utterances.append(incoming)
        self.utterances.sort(key=lambda u: (u.start_ms, u.id))
        return incoming, True, True
    def upsert_utterance(self, incoming: Utterance) -> tuple[Utterance, bool]:
        stored, is_new, _ = self.upsert_utterance_with_status(incoming)
        return stored, is_new
    def remove_utterance(self, utt_id: str) -> bool:
        removed = any(u.id == utt_id for u in self.utterances) or utt_id in self.warmup_utterance_ids
        self.utterances = [u for u in self.utterances if u.id != utt_id]
        self.warmup_utterance_ids = [uid for uid in self.warmup_utterance_ids if uid != utt_id]
        self.pending_reviews = [r for r in self.pending_reviews if r.utterance_id != utt_id]
        umap, kept = self.utterance_map(), []
        for qa in self.qa_groups:
            if utt_id in qa.utterance_ids:
                qa.utterance_ids = [uid for uid in qa.utterance_ids if uid != utt_id]
                qa.speculative_cache, removed = None, True
                if rem := [umap[uid] for uid in qa.utterance_ids if uid in umap]:
                    qa.started_ms, qa.updated_ms = min(u.start_ms for u in rem), max(u.end_ms for u in rem)
                    qa.main_question = next((u.text for u in rem if u.speaker == "interviewer"), "")
            if qa.utterance_ids or qa.notes.strip() or qa.dive_deeper_history:
                qa.index = len(kept) + 1
                kept.append(qa)
        self.qa_groups = kept
        return removed
    def utterances_for_card(
        self, qa: QAGroup, *, include_drafts: bool = True, umap: dict[str, Utterance] | None = None
    ) -> list[Utterance]:
        lookup = self.utterance_map() if umap is None else umap
        return [u for uid in qa.utterance_ids if (u := lookup.get(uid)) is not None and (include_drafts or u.final)]
    def card_revision_sum(self, qa: QAGroup) -> int:
        return sum(u.rev for u in self.utterances_for_card(qa, include_drafts=True))
    def warmup_utterances(self, *, umap: dict[str, Utterance] | None = None) -> list[Utterance]:
        lookup = self.utterance_map() if umap is None else umap
        return [lookup[uid] for uid in self.warmup_utterance_ids if uid in lookup]
    def card_word_counts(self, qa: QAGroup) -> dict[SpeakerRole, int]:
        iw, cw, _, _, _ = _tally(self.utterances_for_card(qa))
        return {"interviewer": iw, "candidate": cw}
    def compute_metrics(self) -> SessionMetrics:
        umap = self.utterance_map()
        iw, cw, im, cm, dur_s = _tally(self.utterances)
        tw, tm, qa_n = iw + cw, im + cm, len(self.qa_groups)
        per_card = [
            CardTimingStat(
                qa_id=qa.id, badge=f"{qa.badge_prefix()}{qa.index}", title=qa.title, span_seconds=round(s, 1),
                interviewer_speak_seconds=round(cim / 1000.0, 1), candidate_speak_seconds=round(ccm / 1000.0, 1),
                interviewer_words=ciw, candidate_words=ccw,
            )
            for qa in self.qa_groups for ciw, ccw, cim, ccm, s in (_tally(self.utterances_for_card(qa, umap=umap)),)
        ]
        return SessionMetrics(
            duration_seconds=round(dur_s, 1), interviewer_speak_seconds=round(im / 1000.0, 1),
            candidate_speak_seconds=round(cm / 1000.0, 1), total_utterances=len(self.utterances), qa_count=qa_n,
            interviewer_words=iw, candidate_words=cw, interviewer_talk_pct=_pct(iw, tw), candidate_talk_pct=_pct(cw, tw),
            interviewer_time_pct=_pct(im, tm), candidate_time_pct=_pct(cm, tm),
            avg_candidate_words_per_qa=round(cw / qa_n, 1) if qa_n else 0.0,
            probes_requested=sum(len(qa.dive_deeper_history) for qa in self.qa_groups),
            echo_bleed_dropped=self.echo_bleed_dropped, per_card=per_card,
        )
    def to_markdown(
        self, *, audience: Literal["interviewer", "candidate"] = "interviewer", metrics: SessionMetrics | None = None
    ) -> str:
        m, umap = (self.compute_metrics() if metrics is None else metrics), self.utterance_map()
        is_int, (mins, secs) = audience == "interviewer", divmod(int(m.duration_seconds), 60)
        title = "Mock Interview Debrief (Interviewer Copy)" if is_int else "Mock Interview Transcript & Notes (Candidate Copy)"
        def _utt(u: Utterance, draft: bool = False) -> str:
            return f"- **[{fmt_ms(u.start_ms)} · `{u.id}`] {u.speaker.title()}:** {u.text}{'' if not draft or u.final else ' *(in-progress)*'}"
        lines = [
            f"# {title} — {self.config.role_title}", "", f"- **Session ID:** `{self.id}`", f"- **Date:** {self.created_at_iso}",
            f"- **Focus:** `{self.config.interview_type}` | **Span:** {mins}m {secs:02d}s",
            f"- **Speaking Time Ratio:** Interviewer {m.interviewer_time_pct}% ({m.interviewer_speak_seconds}s) vs. Candidate {m.candidate_time_pct}% ({m.candidate_speak_seconds}s)",
            f"- **Word Ratio:** Interviewer {m.interviewer_talk_pct}% ({m.interviewer_words}w) vs. Candidate {m.candidate_talk_pct}% ({m.candidate_words}w)", "",
        ]
        if is_int and (sr := self.self_rating) is not None:
            lines.extend(["## Interviewer Blind Pre-Calibration", f"- **Initial Signal:** `{sr.hire_signal}`",
                          f"- **Perceived Level:** {sr.perceived_level or '—'}", f"- **Initial Rationale:** {sr.gut_rationale or '—'}",
                          f"- **Key Concern:** {sr.biggest_concern or '—'}", ""])
        if warm := self.warmup_utterances(umap=umap):
            lines.extend(["## Warm-up / Intro", *(_utt(u) for u in warm), ""])
        lines.extend(["## Organized Interview Transcript", ""])
        for qa, stat in zip(self.qa_groups, m.per_card):
            lines.extend([
                f"### {stat.badge}: {qa.title} *(Span: {stat.span_seconds}s | Candidate: {stat.candidate_words}w)*",
                *(_utt(u, draft=True) for u in self.utterances_for_card(qa, umap=umap)),
                *([f"\n> **Interviewer Note:** {n}"] if is_int and (n := qa.notes.strip()) else []),
                *(["\n**Suggested Dive-Deeper Probes:**", *(f"  - *[{p.angle}]* {p.question} *(Why: {p.why})*" for p in qa.dive_deeper_history[-1].probes)] if is_int and qa.dive_deeper_history else []),
                "",
            ])
        if is_int and self.calibration_current:
            lines.extend(["---", "", "## Calibration & Interviewer Coaching Report", "", self.calibration_markdown, ""])
        return "\n".join(lines)
