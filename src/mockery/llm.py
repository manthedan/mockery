from __future__ import annotations

import asyncio
import codecs
import ipaddress
import json
import logging
import os
import re
import secrets
import shutil
import tempfile
import time
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import httpx
from dotenv import dotenv_values
from openai import AsyncOpenAI

from .banks import title_from_prompt
from .levels import normalize_level
from .models import (
    DEFAULT_PARAKEET_MODEL, DEFAULT_PRACTICE_ROLE_TITLE, LLM_PRESETS,
    DiveDeeperResponse, InterviewSession, ProbeSuggestion, QAGroup, TurnSegment, TurnTriagePlan, Utterance, fmt_ms,
)
from .practice_conversation import (
    build_practice_turn_messages, format_bounded_list, messages_prefix_digest,
    practice_max_followups, render_flat_messages,
)
from .prompts import (
    calibration_rubric_for, practice_debrief_rubric_args, practice_focus_brief, practice_hint_behavioral_nudge,
    practice_reply_rubric_args, practice_signal_schema, practice_tone_instruction, probe_guidance_for,
    render_prompt, triage_diarize_rules,
)
from .rubrics import CARL, SIGNAL_LEVELS, SIGNAL_SLOTS, Rubric, framework_for, rubric_for

if TYPE_CHECKING:
    from .practice import PracticeSession

logger = logging.getLogger(__name__)

PROVIDER_ENV_KEYS: dict[str, str] = {
    "gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY", "openrouter": "OPENROUTER_API_KEY", "omlx": "OMLX_API_KEY",
}
CLI_BACKEND_MAP: dict[str, str] = {
    "claude_cli": "claude", "codex_cli": "codex", "gemini_cli": "gemini", "agy": "agy", "pi": "pi",
}
LOCAL_HTTP_PROVIDERS = {"omlx", "ollama", "lmstudio"}
REASONING_ALLOWANCE_CAP = 8192
REASONING_ASSUMED_TOKENS_PER_SECOND = 40
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>(?!.*</think>)", re.DOTALL | re.IGNORECASE)
_OPUS_4_MINOR_RE = re.compile(r"opus[-_.]4[-_.](\d+)")
_CLAUDE_5_PLUS_RE = re.compile(r"claude[-_.](?:opus|sonnet|haiku|fable)[-_.](\d+)")
AGY_DENY_ALL_SETTINGS = json.dumps(
    {"permissions": {"deny": ["command(*)", "write_file(*)", "read_file(*)", "read_url(*)", "execute_url(*)", "mcp(*)"]}},
    separators=(",", ":"),
)
_GEMINI_DENY_ALL_POLICY_TOML = (
    '[[rule]]\nname = "Deny all tools in Mockery"\ntoolName = "*"\n'
    'decision = "deny"\npriority = 999\ndenyMessage = "Tools are disabled in Mockery."\n'
)
_CODEX_ISOLATED_CONFIG_TOML = (
    "[mcp_servers]\n\n[features]\nshell_tool = false\nunified_exec = false\n"
    "apps = false\nbrowser_use = false\nplugins = false\n"
)
_WARM_SPARE_SYSTEM_PROMPT = (
    "You are a stateless single-turn engine. Follow the instructions inside <INSTRUCTIONS> "
    "strictly and reply with ONLY the requested output format."
)
_WARM_SPARE_TTL_SEC, _CLI_SESSION_TTL_SEC = 600.0, 900.0
_MAX_CLI_SESSION_WORKERS, _STDERR_TAIL_LIMIT, _HINT_HISTORY_MAX_CHARS = 3, 4096, 4500
UNUSABLE_MODEL_REPLY = (
    "Your AI model answered, but not in a form Mockery could use. A more capable model usually fixes this."
)
_SD_CLARIFYING_RE = re.compile(
    r"\b(?:qps|rps|tps|dau|mau|latency|p99|p95|sla|slo|scale|traffic|region\w*|consisten\w*|availab\w*|"
    r"storage|payload\w*|size\w*|read\w*|write\w*|rate|limit\w*|users?|budget\w*|scope|clarif\w*|assum\w*|"
    r"tenant\w*|retent\w*|ttl|expir\w*|throughput|durab\w*|strong|eventual)\b",
    re.IGNORECASE,
)
_SD_CLARIFICATION_CLAUSES = (
    (r"\b(?:qps|rps|tps|dau|mau|traffic|scale|throughput|read\w*|write\w*|users?|latency|p99|p95|sla|slo)\b",
     "assume 50k peak RPS with p99 latency under 200ms"),
    (r"\b(?:consisten\w*|availab\w*|strong|eventual|region\w*|durab\w*)\b",
     "favor high availability and eventual consistency on reads, with strong consistency only where writes require invariants across multi-region deployments"),
    (r"\b(?:retent\w*|storage|ttl|expir\w*|payload\w*|size\w*|budget\w*)\b",
     "assume 90-day hot retention (1-year cold archive) and ~4 KB average payload size"),
    (r"\b(?:tenant\w*|rate|limit\w*)\b",
     "assume multi-tenant traffic where a top tenant can drive 20-30% of peak load and needs per-tenant isolation"),
)
_FALLBACK_PROBES: dict[str, tuple[tuple[str, str, str], ...]] = {
    "system_design": (
        ("Core Bottleneck", "Walk me through the hardest path here under peak load—where does this design feel pressure first?",
         "Shifts focus from boilerplate setup to the real scaling bottleneck."),
        ("Key Tradeoff", "What is the strongest alternative architecture you ruled out here, and what tipped your decision?",
         "Tests deliberate engineering judgment rather than default choices."),
        ("Failure Mode", "What happens if a server drops mid-request or a client loses connectivity abruptly here?",
         "Probes resilience, delivery guarantees, and edge-case recovery."),
    ),
    "coding": (
        ("Edge Cases", "Which tricky inputs or boundary conditions could break this approach right now?",
         "Checks correctness rigor before moving on."),
        ("Complexity Tradeoff", "If input size grew much larger, what's the dominant time or memory bottleneck here?",
         "Tests asymptotic intuition and optimization tradeoffs."),
        ("Testing Strategy", "How would you structure tests or invariants to be confident this stays correct under changes?",
         "Surfaces practical engineering discipline."),
    ),
    "default": (
        ("Decision Tradeoff", "What was the hardest decision or tradeoff on this project, and what alternatives did you rule out?",
         "Tests judgment and reasoning behind the chosen path."),
        ("Your Role", "Of the pieces you described, which technical or cross-team part did you personally drive end-to-end?",
         "Clarifies concrete scope naturally without nitpicking phrasing."),
        ("Hindsight & Risk", "What surprised you or broke along the way, and what would you do differently next time?",
         "Surfaces real-world reflection and senior ownership."),
    ),
}
_SIGNAL_RANK = {level: idx for idx, level in enumerate(SIGNAL_LEVELS)}


def _sanitize_env_val(val: str) -> str:
    return val.replace("\r", "").replace("\n", "").strip()


def _s(d: dict[str, Any], key: str, default: str = "") -> str:
    return str(d.get(key) or default).strip()


def _clip(raw_text: Any, max_len: int = 240) -> str:
    cleaned = " ".join(str(raw_text or "").split()).strip()
    return cleaned if len(cleaned) <= max_len else cleaned[: max(1, max_len - 1)].rstrip() + "…"


def _default_rubric(interview_type: str, rubric: Rubric | None) -> Rubric:
    return rubric or rubric_for(interview_type, framework_for(interview_type, "carl"))


def _merge_signals(
    rubric: Rubric, raw: Any, base: dict[str, str], *, existing: dict[str, str] | None = None
) -> dict[str, str]:
    graded = rubric.signals_from_grader(raw)
    if existing is None:
        return {dim: graded.get(dim, base.get(dim, "missing")) for dim in SIGNAL_SLOTS}
    return {
        dim: SIGNAL_LEVELS[max(_SIGNAL_RANK.get(existing.get(dim, "missing"), 0), _SIGNAL_RANK[graded.get(dim, base[dim])])]
        for dim in SIGNAL_SLOTS
    }


class LLMRuntimeConfig:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.env_local_path, self.env_path = project_root / ".env.local", project_root / ".env"
        merged: dict[str, str] = {}
        for p in (self.env_path, self.env_local_path):
            if p.exists():
                merged.update({k: v for k, v in dotenv_values(p).items() if v is not None})
        def _get(k: str, default: str = "") -> str:
            return merged.get(k) or os.getenv(k, default)

        self._has_saved_provider = bool(_get("LLM_PROVIDER"))
        self.provider = _get("LLM_PROVIDER", "gemini")
        preset = LLM_PRESETS.get(self.provider, LLM_PRESETS["gemini"])
        self.base_url = _get("LLM_BASE_URL", preset["base_url"])
        env_var = PROVIDER_ENV_KEYS.get(self.provider)
        self.api_key = _get("LLM_API_KEY") or (_get(env_var) if env_var else "")
        self.fast_model = _get("LLM_FAST_MODEL", preset["fast_model"])
        self.calibration_model = _get("LLM_CALIBRATION_MODEL", preset["calibration_model"])
        self.parakeet_model = _get("PARAKEET_MODEL") or DEFAULT_PARAKEET_MODEL

    @property
    def cli_backend(self) -> str | None:
        if self.provider in CLI_BACKEND_MAP:
            return CLI_BACKEND_MAP[self.provider]
        if self.base_url.startswith("cli://"):
            bin_name = self.base_url[6:].strip().split("/")[0]
            if bin_name in CLI_BACKEND_MAP.values():
                return bin_name
        return None

    @property
    def is_anthropic_native(self) -> bool:
        return self.provider == "anthropic" or "api.anthropic.com" in self.base_url.lower()

    @property
    def is_local_http(self) -> bool:
        if self.cli_backend is not None or self.provider == "none":
            return False
        if self.provider in LOCAL_HTTP_PROVIDERS:
            return True
        with suppress(ValueError):
            host = (urlparse(self.base_url).hostname or "").strip().lower()
            if host == "localhost" or host.endswith(".localhost"):
                return True
            if host:
                return ipaddress.ip_address(host).is_loopback
        return False

    @property
    def is_configured(self) -> bool:
        if self.provider == "none":
            return False
        return shutil.which(cli) is not None if (cli := self.cli_backend) else (self.is_local_http or bool(self.api_key.strip()))

    def public_dict(self) -> dict[str, Any]:
        if self.provider == "none":
            masked = "Transcript-only mode"
        elif self.api_key:
            masked = f"{self.api_key[:4]}...{self.api_key[-4:]}" if len(self.api_key) > 8 else "••••••••"
        elif self.cli_backend:
            masked = f"local {self.cli_backend} CLI"
        else:
            masked = "Local server (no key)" if self.provider in LOCAL_HTTP_PROVIDERS else ""
        return {
            "provider": self.provider, "base_url": self.base_url, "fast_model": self.fast_model,
            "calibration_model": self.calibration_model,
            "has_api_key": bool(self.api_key.strip()) or bool(self.cli_backend and self.is_configured),
            "masked_api_key": masked, "is_configured": self.is_configured,
            "needs_onboarding": (not self.is_configured) and (not self._has_saved_provider), "presets": LLM_PRESETS,
        }

    def update_and_save(
        self, *, provider: str, base_url: str, fast_model: str, calibration_model: str,
        api_key: str | None = None, parakeet_model: str | None = None,
    ) -> None:
        clean_provider = _sanitize_env_val(provider) or "custom"
        changed = clean_provider != self.provider
        self.provider, self._has_saved_provider = clean_provider, True
        self.base_url, self.fast_model, self.calibration_model = (
            _sanitize_env_val(base_url), _sanitize_env_val(fast_model), _sanitize_env_val(calibration_model)
        )
        existing = {k: v for k, v in dotenv_values(self.env_local_path).items() if v is not None} if self.env_local_path.exists() else {}
        if self.provider == "none":
            self.api_key = ""
        elif api_key is not None and api_key.strip():
            self.api_key = _sanitize_env_val(api_key)
        elif changed:
            env_var = PROVIDER_ENV_KEYS.get(self.provider)
            self.api_key = _sanitize_env_val(existing.get(env_var) or os.getenv(env_var, "")) if env_var else ""
        if parakeet_model:
            self.parakeet_model = _sanitize_env_val(parakeet_model)
        existing.update({
            "LLM_PROVIDER": self.provider, "LLM_BASE_URL": self.base_url, "LLM_API_KEY": self.api_key,
            "LLM_FAST_MODEL": self.fast_model, "LLM_CALIBRATION_MODEL": self.calibration_model, "PARAKEET_MODEL": self.parakeet_model,
        })
        self.env_local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.env_local_path.with_suffix(".local.tmp")
        tmp.write_text("\n".join(f"{k}={_sanitize_env_val(v)}" for k, v in existing.items()) + "\n", encoding="utf-8")
        with suppress(OSError):
            os.chmod(tmp, 0o600)
        tmp.replace(self.env_local_path)


def _is_reasoning_model(model_name: str) -> bool:
    m = model_name.lower()
    return "deepseek-flash" not in m and any(t in m for t in ("reasoner", "deepseek-r1", "/r1", "o1", "o3", "o4-mini", "thinking"))


def _anthropic_supports_temperature(model_name: str) -> bool:
    m = model_name.lower().strip()
    if _is_reasoning_model(m) or "mythos" in m:
        return False
    if (m4 := _OPUS_4_MINOR_RE.search(m)) and int(m4.group(1)) >= 7:
        return False
    return not ((m5 := _CLAUDE_5_PLUS_RE.search(m)) and int(m5.group(1)) >= 5)


def _head_tail_excerpt(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    marker = "\n[... middle omitted ...]\n"
    if max_chars <= len(marker) + 4:
        return text[:max_chars]
    usable = max_chars - len(marker)
    head = max(1, int(usable * 0.35))
    return text[:head].rstrip() + marker + text[-max(1, usable - head) :].lstrip()


def _looks_like_truncated_json(raw: str, finish_reason: str | None = None) -> bool:
    if finish_reason in ("length", "max_tokens"):
        return True
    cleaned = re.sub(r"\s*```$", "", re.sub(r"^```(?:json)?\s*", "", THINK_BLOCK_RE.sub("", raw or "").strip(), flags=re.I)).strip()
    if (start := cleaned.find("{")) == -1:
        return False
    tail = cleaned[start:]
    if not tail.endswith("}"):
        return True
    depth, in_str, esc = 0, False, False
    for ch in tail:
        if in_str:
            esc = (not esc and ch == "\\")
            if not esc and ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{}":
            depth += 1 if ch == "{" else -1
    return in_str or depth > 0


def _valid_int(val: Any) -> int | None:
    return val if isinstance(val, int) and not isinstance(val, bool) and val >= 0 else None


def _get_field(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _extract_usage_counts(usage: Any, *, provider_format: str = "generic") -> dict[str, int | None]:
    if usage is None:
        return {"input_tokens": None, "output_tokens": None, "cache_read_tokens": None, "cache_write_tokens": None}

    def _first(*keys: str) -> Any:
        return next((v for k in keys if (v := _get_field(usage, k)) is not None), None)

    in_i, out_i = _valid_int(_first("input_tokens", "prompt_tokens")), _valid_int(_first("output_tokens", "completion_tokens"))
    raw_cr = _first("cache_read_input_tokens", "cache_read_tokens", "cached_tokens")
    if raw_cr is None and (details := _get_field(usage, "prompt_tokens_details")) is not None:
        raw_cr = _get_field(details, "cached_tokens")
    cr_i, cw_i = _valid_int(raw_cr), _valid_int(_first("cache_creation_input_tokens", "cache_write_tokens"))
    if provider_format == "anthropic" and in_i is not None:
        in_i += (cr_i or 0) + (cw_i or 0)
    return {"input_tokens": in_i, "output_tokens": out_i, "cache_read_tokens": cr_i, "cache_write_tokens": cw_i}


def _reasoning_tokens_spent(usage: Any, thinking_text: str = "", content: str = "") -> int:
    details = _get_field(usage, "completion_tokens_details") if usage is not None else None
    reported = _get_field(details, "reasoning_tokens") if details is not None else None
    if isinstance(reported, int) and not isinstance(reported, bool) and reported > 0:
        return reported
    return len(thinking_text or (content if _UNCLOSED_THINK_RE.search(content) else "")) // 3


def _visible_answer(content: str) -> str:
    if "<think" not in content.lower():
        return content
    without = THINK_BLOCK_RE.sub("", content)
    return (without[: m.start()] if (m := _UNCLOSED_THINK_RE.search(without)) else without).strip()


def _thinking_text(carrier: Any) -> str:
    if carrier is None:
        return ""
    extra = getattr(carrier, "model_extra", None) or {}
    for name in ("reasoning_content", "reasoning"):
        if isinstance(val := getattr(carrier, name, None) or extra.get(name), str) and val:
            return val
    return ""


def _fast_extra_body(model_name: str) -> dict[str, Any] | None:
    return {"thinking": {"type": "disabled"}} if "deepseek-flash" in model_name.lower() else None


def build_compact_session_index(
    session: InterviewSession, *, recent_turns: int = 6, exclude_ids: set[str] | None = None
) -> dict[str, Any]:
    skip = exclude_ids or set()
    recent = [u for u in session.utterances if u.id not in skip][-recent_turns:]
    return {
        "role_title": session.config.role_title, "interview_type": session.config.interview_type,
        "capture_mode": session.config.mode,
        "cards": [
            {"id": qa.id, "badge": f"{qa.badge_prefix()}{qa.index}", "title": qa.title, "utt_count": len(qa.utterance_ids)}
            for qa in session.qa_groups[-8:]
        ],
        "recent_turns": [{"id": u.id, "mm_ss": fmt_ms(u.start_ms), "speaker": u.speaker, "text": u.text[:260]} for u in recent],
    }


def _parse_agy_model_spec(model_spec: str) -> tuple[str, str | None]:
    stripped = re.sub(r"^agy/", "", model_spec.strip())
    if ":" in stripped:
        name, effort = stripped.rsplit(":", 1)
        if effort in ("low", "medium", "high"):
            return name.strip(), effort
    return stripped, None


class _WarmSpareFallbackError(RuntimeError):
    pass


@dataclass
class _CLISessionWorker:
    backend: str
    model_key: tuple[str, str | None]
    proc: asyncio.subprocess.Process
    created_at: float
    last_used: float
    max_turns: int | None = None
    system_prompt: str | None = None
    prefix_digest: str | None = None
    turn_count: int = 0
    stderr_buf: bytearray = field(default_factory=bytearray)
    stderr_task: asyncio.Task[None] | None = None
    in_use: bool = False

    def matches(
        self, backend: str, model_key: tuple[str, str | None], ttl: float, now: float, *,
        use_last: bool = False, system_prompt: str | None = None,
    ) -> bool:
        ts = self.last_used if use_last else self.created_at
        sys_ok = backend != "claude" or system_prompt is None or self.system_prompt == system_prompt
        return self.proc.returncode is None and (now - ts) < ttl and self.backend == backend and self.model_key == model_key and sys_ok


def _cli_sandbox_cwd() -> Path:
    sandbox = Path(tempfile.gettempdir()) / f"mockery_cli_sandbox_{os.getuid()}"
    sandbox.mkdir(parents=True, exist_ok=True)
    with suppress(OSError):
        os.chmod(sandbox, 0o700)
    return sandbox


def _write_private_file_atomic(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        with suppress(OSError):
            if target.read_text(encoding="utf-8") == content:
                os.chmod(target, 0o600)
                return
    tmp = target.parent / f".{target.name}.{secrets.token_hex(6)}.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
        os.replace(str(tmp), str(target))
    except BaseException:
        with suppress(OSError):
            os.unlink(str(tmp))
        raise


def _gemini_deny_policy_path() -> Path:
    p = _cli_sandbox_cwd() / "gemini_deny_all_tools.toml"
    _write_private_file_atomic(p, _GEMINI_DENY_ALL_POLICY_TOML)
    return p


def _sanitize_gemini_cli_prompt(text: str) -> str:
    return re.sub(r"(?<!\S)@(?=\S)", "@ ", text)


def _codex_isolated_env() -> dict[str, str]:
    iso_home = _cli_sandbox_cwd() / "codex_home"
    iso_home.mkdir(parents=True, exist_ok=True)
    os.chmod(iso_home, 0o700)
    _write_private_file_atomic(iso_home / "config.toml", _CODEX_ISOLATED_CONFIG_TOML)
    real_auth = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex")) / "auth.json"
    iso_auth = iso_home / "auth.json"
    if real_auth.is_file():
        with suppress(OSError):
            if iso_auth.is_symlink() and iso_auth.resolve() != real_auth.resolve():
                iso_auth.unlink()
            if not iso_auth.exists() and not iso_auth.is_symlink():
                iso_auth.symlink_to(real_auth)
    return {**os.environ, "CODEX_HOME": str(iso_home)}


def _build_cached_user_blocks(user: str, cache_prefix_len: int) -> str | list[dict[str, Any]]:
    if 0 < cache_prefix_len < len(user):
        prefix, suffix = user[:cache_prefix_len], user[cache_prefix_len:]
        if prefix.strip() and suffix.strip():
            return [{"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": suffix}]
    return user


def _build_cached_non_sys_messages(
    non_sys: list[dict[str, str]], *, cache_prefix_len: int, cache_key: str | None, enable_cache: bool
) -> list[dict[str, Any]]:
    if len(non_sys) == 1 and non_sys[0].get("role") == "user":
        raw_u = str(non_sys[0].get("content", ""))
        content: str | list[dict[str, Any]] = (
            _build_cached_user_blocks(raw_u, cache_prefix_len) if (enable_cache and cache_prefix_len > 0) else
            [{"type": "text", "text": raw_u, "cache_control": {"type": "ephemeral"}}] if (enable_cache and cache_key and raw_u.strip())
            else raw_u
        )
        return [{"role": "user", "content": content}]
    return [
        {
            "role": m["role"],
            "content": [{"type": "text", "text": txt, "cache_control": {"type": "ephemeral"}}]
            if (enable_cache and idx == len(non_sys) - 1 and txt.strip()) else txt,
        }
        for idx, m in enumerate(non_sys) for txt in (str(m.get("content", "")),)
    ]


def _format_workspace_block(
    ws: dict[str, Any] | None, *, diagram_hdr: str, notes_hdr: str, code_hdr: str, test_hdr: str | None = None,
    limits: tuple[int, int, int, int] = (2500, 3000, 3000, 1200), code_fenced: bool = False, trailing_nl: bool = True,
) -> str:
    if not ws:
        return ""
    nl, parts = ("\n" if trailing_nl else ""), []
    if ws.get("diagram_summary"):
        parts.append(f"\n{diagram_hdr}:\n{str(ws['diagram_summary'])[: limits[0]]}{nl}")
    if ws.get("design_notes"):
        parts.append(f"\n{notes_hdr}:\n{_head_tail_excerpt(str(ws['design_notes']).strip(), limits[1])}{nl}")
    if ws.get("code"):
        hdr, code_txt = code_hdr.format(lang=ws.get("language", "code")), str(ws["code"])[: limits[2]]
        parts.append(f"\n{hdr}:\n```\n{code_txt}\n```\n" if code_fenced else f"\n{hdr}:\n{code_txt}{nl}")
    if test_hdr and ws.get("test_output"):
        parts.append(f"\n{test_hdr}:\n{str(ws['test_output'])[: limits[3]]}{nl}")
    return "".join(parts)


async def _terminate_proc(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    with suppress(Exception):
        if proc.stdin is not None and not proc.stdin.is_closing():
            proc.stdin.close()
    with suppress(ProcessLookupError):
        proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=1.5)
    except (TimeoutError, asyncio.TimeoutError):
        with suppress(Exception):
            proc.kill()
            await asyncio.wait_for(proc.wait(), timeout=1.5)


async def _abort_stream_proc(proc: asyncio.subprocess.Process, stderr_task: asyncio.Task[Any]) -> None:
    await _terminate_proc(proc)
    stderr_task.cancel()
    await asyncio.gather(stderr_task, return_exceptions=True)


async def _drain_stderr(stream: Any, buf: bytearray) -> None:
    with suppress(asyncio.CancelledError, Exception):
        while True:
            one_shot = False
            try:
                chunk = await stream.read(1024)
            except TypeError:
                chunk, one_shot = await stream.read(), True
            if chunk:
                buf.extend(chunk)
                if len(buf) > _STDERR_TAIL_LIMIT:
                    del buf[:-_STDERR_TAIL_LIMIT]
            if not chunk or one_shot:
                return


async def _close_worker(worker: _CLISessionWorker) -> None:
    await _terminate_proc(worker.proc)
    if (task := worker.stderr_task) is not None:
        if not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=0.5)
            except Exception:
                task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        worker.stderr_task = None


async def _close_workers_shielded(workers: list[_CLISessionWorker]) -> None:
    if not workers:
        return
    cancelled: asyncio.CancelledError | None = None
    for w in workers:
        try:
            await asyncio.shield(_close_worker(w))
        except asyncio.CancelledError as exc:
            cancelled = exc
            with suppress(BaseException):
                await _terminate_proc(w.proc)
            if w.stderr_task is not None and not w.stderr_task.done():
                w.stderr_task.cancel()
        except Exception:
            pass
    if cancelled is not None:
        raise cancelled


async def _iter_ndjson(stdout: asyncio.StreamReader, deadline: float) -> AsyncIterator[dict[str, Any]]:
    while True:
        if (rem := deadline - time.monotonic()) <= 0:
            raise asyncio.TimeoutError()
        line_b = await asyncio.wait_for(stdout.readline(), timeout=rem)
        if not line_b:
            return
        line = line_b.decode("utf-8", errors="replace").strip()
        if line.startswith("{"):
            with suppress(json.JSONDecodeError):
                yield json.loads(line)


async def _spawn_sandbox_cli(args: list[str], *, stdin: bool = True, env: dict[str, str] | None = None) -> asyncio.subprocess.Process:
    kw: dict[str, Any] = {"cwd": str(_cli_sandbox_cwd()), "stdout": asyncio.subprocess.PIPE, "stderr": asyncio.subprocess.PIPE}
    if stdin:
        kw["stdin"] = asyncio.subprocess.PIPE
    if env is not None:
        kw["env"] = env
    return await asyncio.create_subprocess_exec(*args, **kw)


class InterviewCopilotLLM:
    def __init__(self, config: LLMRuntimeConfig) -> None:
        self.config = config
        self._cached_client: AsyncOpenAI | None = None
        self._cached_client_key: tuple[str, str, int] | None = None
        self._anthropic_http: httpx.AsyncClient | None = None
        self._anthropic_http_loop: asyncio.AbstractEventLoop | None = None
        self._warm_spare: _CLISessionWorker | None = None
        self._warm_spare_reaper: asyncio.Task[Any] | None = None
        self._warm_spare_prewarm_tasks: set[asyncio.Task[Any]] = set()
        self._session_workers: OrderedDict[str, _CLISessionWorker] = OrderedDict()
        self._warm_spare_lock = asyncio.Lock()
        self._warm_spare_tasks: set[asyncio.Task[Any]] = set()
        self._session_prewarm_tasks: dict[str, asyncio.Task[Any]] = {}
        self._closing_tasks: set[asyncio.Task[Any]] = set()
        self._worker_generation = self._warm_spare_generation = 0
        self.recent_usage_events: deque[dict[str, Any]] = deque(maxlen=50)
        self.practice_text_filter: Callable[[str], str] | None = None
        self._reasoning_allowance: dict[tuple[str, str], int] = {}

    def _client(self) -> AsyncOpenAI:
        key, retries = (self.config.api_key.strip() or "ollama-local"), (0 if self.config.is_local_http else 1)
        cache_key = (key, self.config.base_url, retries)
        if self._cached_client is None or self._cached_client_key != cache_key:
            self._cached_client = AsyncOpenAI(api_key=key, base_url=self.config.base_url, timeout=60.0, max_retries=retries)
            self._cached_client_key = cache_key
        return self._cached_client

    def _anthropic_client(self) -> httpx.AsyncClient:
        try:
            cur_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            cur_loop = None
        stale = self._anthropic_http_loop is not None and (self._anthropic_http_loop is not cur_loop or self._anthropic_http_loop.is_closed())
        if self._anthropic_http is None or getattr(self._anthropic_http, "is_closed", False) or stale:
            self._anthropic_http, self._anthropic_http_loop = httpx.AsyncClient(timeout=60.0), cur_loop
        return self._anthropic_http

    def _record_usage(
        self, *, operation: str, transport: str, model: str, mode: str, elapsed_ms: int,
        input_chars: int, output_chars: int, usage: dict[str, int | None] | None, ok: bool,
    ) -> None:
        u = usage or {}
        ev = {
            "op": operation, "transport": transport, "model": model, "mode": mode, "elapsed_ms": elapsed_ms,
            "input_chars": input_chars, "output_chars": output_chars, "input_tokens": u.get("input_tokens"),
            "output_tokens": u.get("output_tokens"), "cache_read_tokens": u.get("cache_read_tokens"),
            "cache_write_tokens": u.get("cache_write_tokens"), "ok": ok,
        }
        self.recent_usage_events.append(ev)
        logger.info("llm_call %s", json.dumps(ev, separators=(",", ":")))

    async def aclose(self) -> None:
        await self.close_all_workers()
        if self._cached_client is not None:
            client, self._cached_client, self._cached_client_key = self._cached_client, None, None
            with suppress(Exception):
                await client.close()
        if self._anthropic_http is not None:
            http_client, http_loop = self._anthropic_http, self._anthropic_http_loop
            self._anthropic_http = self._anthropic_http_loop = None
            try:
                cur_loop = asyncio.get_running_loop()
            except RuntimeError:
                cur_loop = None
            if http_loop is None or (http_loop is cur_loop and not http_loop.is_closed()):
                with suppress(Exception):
                    await http_client.aclose()

    @staticmethod
    def _cli_model_key(backend: str, model: str) -> tuple[str, str | None]:
        return _parse_agy_model_spec(re.sub(rf"^{re.escape(backend)}/", "", model.strip()))

    @staticmethod
    def _cli_format_rule(expect_json: bool) -> str:
        tail = "raw valid JSON (no markdown fences)." if expect_json else "the requested response."
        return f"Do NOT call any tools or read any files. Use ONLY the input below and reply with ONLY {tail}"

    async def _spawn_cli_worker(
        self, backend: str, model_key: tuple[str, str | None], *, max_turns: int | None, system_prompt: str | None = None
    ) -> _CLISessionWorker:
        model_name, effort = model_key
        if backend == "agy":
            args = [
                "agy", "--model", model_name, "--disable-slash-commands", "--sandbox",
                "--settings", AGY_DENY_ALL_SETTINGS, "--input-format", "stream-json", "--output-format", "stream-json",
            ]
        else:
            args = [
                "claude", "-p", "--no-session-persistence", "--tools", "", "--strict-mcp-config", "--setting-sources", "",
                "--disable-slash-commands", "--system-prompt", system_prompt if system_prompt is not None else _WARM_SPARE_SYSTEM_PROMPT,
                "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--include-partial-messages",
                *(["--model", model_name] if model_name else []),
            ]
        if effort:
            args.extend(["--effort", effort])
        proc = await _spawn_sandbox_cli(args, stdin=True)
        now = time.monotonic()
        worker = _CLISessionWorker(
            backend=backend, model_key=model_key, proc=proc, created_at=now, last_used=now,
            max_turns=max_turns, system_prompt=system_prompt if backend == "claude" else None,
        )
        if proc.stderr is not None:
            worker.stderr_task = asyncio.create_task(_drain_stderr(proc.stderr, worker.stderr_buf))
        return worker

    def _spawn_tracked_close(self, workers: list[_CLISessionWorker]) -> None:
        if workers:
            with suppress(RuntimeError):
                task = asyncio.get_running_loop().create_task(_close_workers_shielded(list(workers)))
                self._closing_tasks.add(task)
                task.add_done_callback(self._closing_tasks.discard)

    def _can_prewarm_cli(self) -> tuple[str, str, asyncio.AbstractEventLoop] | None:
        backend, model = self.config.cli_backend, (self.config.fast_model or "").strip()
        if backend not in ("agy", "claude") or not self.config.is_configured or not model:
            return None
        with suppress(RuntimeError):
            return backend, model, asyncio.get_running_loop()
        return None

    def prewarm_fast_model(self, *, expected_spare_gen: int | None = None) -> None:
        if expected_spare_gen is not None and expected_spare_gen != self._warm_spare_generation:
            return
        if (ready := self._can_prewarm_cli()) is None:
            return
        backend, model, loop = ready
        task = loop.create_task(self._ensure_warm_spare(backend, model, spare_gen=self._warm_spare_generation))
        self._warm_spare_tasks.add(task)
        self._warm_spare_prewarm_tasks.add(task)
        task.add_done_callback(lambda t: (self._warm_spare_tasks.discard(t), self._warm_spare_prewarm_tasks.discard(t)))

    def prewarm_session_worker(self, session_key: str, *, system: str | None = None, expect_json: bool = True) -> None:
        if (ready := self._can_prewarm_cli()) is None:
            return
        backend, model, loop = ready
        if (ex := self._session_prewarm_tasks.get(session_key)) is not None and not ex.done():
            return
        claude_sys = f"{(system or '').strip()}\n\n{self._cli_format_rule(expect_json)}".strip() if backend == "claude" and system is not None else None
        task = loop.create_task(self._ensure_session_worker(session_key, backend, model, system_prompt=claude_sys))
        self._session_prewarm_tasks[session_key] = task
        self._warm_spare_tasks.add(task)
        task.add_done_callback(lambda t: (self._warm_spare_tasks.discard(t), self._session_prewarm_tasks.pop(session_key, None) if self._session_prewarm_tasks.get(session_key) is t else None))

    async def _ensure_warm_spare(self, backend: str, model: str, *, spare_gen: int | None = None) -> None:
        model_key, now, stale = self._cli_model_key(backend, model), time.monotonic(), None
        async with self._warm_spare_lock:
            gen, cur_sg = self._worker_generation, (self._warm_spare_generation if spare_gen is None else spare_gen)
            if cur_sg != self._warm_spare_generation:
                return
            if (cur := self._warm_spare) is not None:
                if cur.matches(backend, model_key, _WARM_SPARE_TTL_SEC, now):
                    return
                stale, self._warm_spare = cur, None
        if stale is not None:
            await _close_workers_shielded([stale])
        try:
            worker = await self._spawn_cli_worker(backend, model_key, max_turns=1)
        except Exception as exc:
            logger.debug("Warm CLI spare pre-spawn skipped for %s: %s", backend, exc)
            return
        discard = None
        try:
            async with self._warm_spare_lock:
                if self._worker_generation != gen or self._warm_spare_generation != cur_sg or self._warm_spare is not None:
                    discard = worker
                else:
                    self._warm_spare = worker
                    self._schedule_warm_spare_reaper_locked(worker)
        except BaseException:
            await _close_workers_shielded([worker])
            raise
        if discard is not None:
            await _close_workers_shielded([discard])

    def _schedule_warm_spare_reaper_locked(self, worker: _CLISessionWorker) -> None:
        if self._warm_spare_reaper is not None and not self._warm_spare_reaper.done():
            self._warm_spare_reaper.cancel()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._warm_spare_reaper = None
            return

        async def _reap() -> None:
            with suppress(asyncio.CancelledError):
                await asyncio.sleep(_WARM_SPARE_TTL_SEC)
                expired = None
                async with self._warm_spare_lock:
                    if self._warm_spare is worker:
                        self._warm_spare, expired = None, worker
                if expired is not None:
                    self._spawn_tracked_close([expired])

        self._warm_spare_reaper = loop.create_task(_reap())

    async def _ensure_session_worker(
        self, session_key: str, backend: str, model: str, *, system_prompt: str | None = None
    ) -> None:
        model_key, now, stale = self._cli_model_key(backend, model), time.monotonic(), []
        async with self._warm_spare_lock:
            gen, cur = self._worker_generation, self._session_workers.get(session_key)
            if cur is not None:
                if cur.matches(backend, model_key, _CLI_SESSION_TTL_SEC, now, use_last=True, system_prompt=system_prompt):
                    self._session_workers.move_to_end(session_key)
                    return
                if not cur.in_use:
                    stale.append(self._session_workers.pop(session_key))
        if stale:
            await _close_workers_shielded(stale)
        try:
            worker = await self._spawn_cli_worker(backend, model_key, max_turns=None, system_prompt=system_prompt if backend == "claude" else None)
        except Exception as exc:
            logger.debug("Practice CLI session pre-spawn skipped for %s: %s", backend, exc)
            return
        to_close: list[_CLISessionWorker] = []
        try:
            async with self._warm_spare_lock:
                if self._worker_generation != gen or session_key in self._session_workers:
                    to_close.append(worker)
                else:
                    self._session_workers[session_key] = worker
                    self._session_workers.move_to_end(session_key)
                    to_close.extend(self._evict_excess_session_workers_locked())
        except BaseException:
            await _close_workers_shielded([worker])
            raise
        if to_close:
            await _close_workers_shielded(to_close)

    def _evict_excess_session_workers_locked(self) -> list[_CLISessionWorker]:
        now, evicted = time.monotonic(), []
        for k in list(self._session_workers):
            w = self._session_workers[k]
            if not w.in_use and (w.proc.returncode is not None or (now - w.last_used) >= _CLI_SESSION_TTL_SEC):
                evicted.append(self._session_workers.pop(k))
        while len(self._session_workers) > _MAX_CLI_SESSION_WORKERS:
            if (victim := next((k for k, w in self._session_workers.items() if not w.in_use), None)) is None:
                break
            evicted.append(self._session_workers.pop(victim))
        return evicted

    async def _pop_warm_spare(self, backend: str, model: str) -> _CLISessionWorker | None:
        model_key, now, stale = self._cli_model_key(backend, model), time.monotonic(), None
        async with self._warm_spare_lock:
            if (cur := self._warm_spare) is None:
                return None
            alive = cur.proc.returncode is None and (now - cur.created_at) < _WARM_SPARE_TTL_SEC
            if alive and not (cur.backend == backend and cur.model_key == model_key):
                return None
            self._warm_spare = None
            if self._warm_spare_reaper is not None and not self._warm_spare_reaper.done():
                self._warm_spare_reaper.cancel()
            self._warm_spare_reaper = None
            if alive:
                return cur
            stale = cur
        if stale is not None:
            await _close_workers_shielded([stale])
        return None

    async def _drain_workers(self, *, include_sessions: bool) -> None:
        to_close: list[_CLISessionWorker] = []

        def _collect() -> None:
            if self._warm_spare is not None:
                to_close.append(self._warm_spare)
                self._warm_spare = None
            if include_sessions:
                while self._session_workers:
                    to_close.append(self._session_workers.popitem(last=False)[1])

        async with self._warm_spare_lock:
            self._warm_spare_generation += 1
            if include_sessions:
                self._worker_generation += 1
                tasks = list(self._warm_spare_tasks)
                self._warm_spare_tasks.clear()
                self._warm_spare_prewarm_tasks.clear()
                self._session_prewarm_tasks.clear()
            else:
                tasks = list(self._warm_spare_prewarm_tasks)
                self._warm_spare_prewarm_tasks.clear()
            if self._warm_spare_reaper is not None:
                tasks.append(self._warm_spare_reaper)
                self._warm_spare_reaper = None
            _collect()
        try:
            for t in tasks:
                if not t.done():
                    t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            async with self._warm_spare_lock:
                _collect()
        finally:
            await _close_workers_shielded(to_close)
            if include_sessions and self._closing_tasks:
                await asyncio.gather(*list(self._closing_tasks), return_exceptions=True)

    async def release_warm_spare(self) -> None:
        await self._drain_workers(include_sessions=False)

    async def close_session_worker(self, session_key: str) -> None:
        if (task := self._session_prewarm_tasks.pop(session_key, None)) is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        async with self._warm_spare_lock:
            stale = self._session_workers.pop(session_key, None)
        if stale is not None:
            await _close_workers_shielded([stale])

    async def close_all_workers(self) -> None:
        await self._drain_workers(include_sessions=True)

    async def invalidate_warm_spare(self) -> None:
        await self.close_all_workers()

    @staticmethod
    async def _handle_agy_ndjson_event(
        ev: dict[str, Any], chunks: list[str], on_delta: Callable[[str], Awaitable[None]] | None,
        usage_out: dict[str, int | None] | None,
    ) -> tuple[bool, str | None, dict[str, Any] | None]:
        ev_type = ev.get("event")
        if ev_type == "step_update":
            su = ev.get("step_update") or {}
            if su.get("step_type") == "agent_response" and isinstance(delta := su.get("text_delta"), str) and delta:
                chunks.append(delta)
                if on_delta is not None:
                    await on_delta(delta)
        elif ev_type == "result":
            res_obj = ev.get("result")
            if isinstance(res_obj, dict):
                if (status := res_obj.get("status")) and status != "SUCCESS":
                    raise RuntimeError(f"agy status={status}: {res_obj.get('error', '')}")
                if isinstance(usage := res_obj.get("usage") or res_obj.get("stats"), dict) and usage_out is not None:
                    usage_out.update(_extract_usage_counts(usage))
                return True, str(res_obj.get("response", "")).strip(), res_obj
            return True, None, None
        return False, None, None

    async def _exchange_cli_worker_turn(
        self, worker: _CLISessionWorker, *, prompt_text: str, timeout: float, expect_json: bool,
        on_delta: Callable[[str], Awaitable[None]] | None, usage_out: dict[str, int | None] | None = None,
    ) -> str:
        proc = worker.proc
        assert proc.stdin is not None and proc.stdout is not None
        wire = (json.dumps({"event" if worker.backend == "agy" else "type": "user", "message": {"role": "user", "content": prompt_text}}, ensure_ascii=False) + "\n").encode("utf-8")
        deadline, chunks, final_text = time.monotonic() + timeout, [], None
        delta_cb = on_delta if (on_delta is not None and not expect_json) else None
        try:
            try:
                if (rem := deadline - time.monotonic()) <= 0:
                    raise asyncio.TimeoutError()
                proc.stdin.write(wire)
                await asyncio.wait_for(proc.stdin.drain(), timeout=rem)
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                raise _WarmSpareFallbackError(f"{worker.backend} CLI worker stdin failed: {exc}") from exc
            async for ev in _iter_ndjson(proc.stdout, deadline):
                if worker.backend == "agy":
                    done, text_val, _ = await self._handle_agy_ndjson_event(ev, chunks, delta_cb, usage_out)
                    if done:
                        final_text = text_val
                        break
                elif ev.get("type") == "stream_event":
                    inner = ev.get("event") or {}
                    txt = (inner.get("delta") or {}).get("text") if inner.get("type") == "content_block_delta" else None
                    if isinstance(txt, str) and txt:
                        chunks.append(txt)
                        if delta_cb is not None:
                            await delta_cb(txt)
                elif ev.get("type") == "result":
                    if ev.get("is_error"):
                        raise RuntimeError(f"claude CLI error: {str(ev.get('result', ''))[:300]}")
                    if isinstance(usage := ev.get("usage"), dict) and usage_out is not None:
                        usage_out.update(_extract_usage_counts(usage))
                    final_text = str(ev.get("result", "")).strip()
                    break
        except asyncio.TimeoutError:
            await _close_workers_shielded([worker])
            raise TimeoutError(f"{worker.backend} CLI worker timed out after {timeout:.0f}s")
        except BaseException:
            await _close_workers_shielded([worker])
            raise
        finally:
            if worker.max_turns == 1:
                await _close_workers_shielded([worker])
        if final_text or (final_text := "".join(chunks).strip()):
            return final_text
        stderr = worker.stderr_buf.decode("utf-8", errors="replace").strip()
        await _close_workers_shielded([worker])
        raise _WarmSpareFallbackError(f"{worker.backend} CLI worker returned empty response: {stderr[:300]}")

    async def _run_with_warm_spare(
        self, backend: str, model: str, spare_prompt: str, cold_fn: Callable[[], Awaitable[str]], *,
        timeout: float, expect_json: bool, on_delta: Callable[[str], Awaitable[None]] | None,
        use_warm_spare: bool, meta_out: dict[str, Any] | None,
    ) -> str:
        is_fast = self._cli_model_key(backend, model) == self._cli_model_key(backend, self.config.fast_model)
        spare_gen = self._warm_spare_generation
        if use_warm_spare and (spare := await self._pop_warm_spare(backend, model)) is not None:
            try:
                usage_counts: dict[str, int | None] = {}
                result = await self._exchange_cli_worker_turn(
                    spare, prompt_text=spare_prompt, timeout=timeout, expect_json=expect_json,
                    on_delta=on_delta, usage_out=usage_counts,
                )
                if meta_out is not None:
                    meta_out["mode"], meta_out["usage"] = "warm", usage_counts
                if is_fast:
                    self.prewarm_fast_model(expected_spare_gen=spare_gen)
                return result
            except _WarmSpareFallbackError as exc:
                logger.debug("%s warm spare fallback to one-shot: %s", backend, exc)
        if meta_out is not None:
            meta_out["mode"] = "cold"
        result = await cold_fn()
        if use_warm_spare and is_fast:
            self.prewarm_fast_model(expected_spare_gen=spare_gen)
        return result

    async def _call_persistent_cli_session(
        self, *, backend: str, session_key: str, model: str, messages: list[dict[str, str]],
        timeout: float, expect_json: bool, on_delta: Callable[[str], Awaitable[None]] | None = None,
        meta_out: dict[str, Any] | None = None,
    ) -> str:
        model_key = self._cli_model_key(backend, model)
        sys_str = "\n\n".join(str(m.get("content", "")).strip() for m in messages if m.get("role") == "system" and m.get("content"))
        format_rule = self._cli_format_rule(expect_json)
        claude_sys = f"{sys_str}\n\n{format_rule}".strip() if backend == "claude" else None
        prior_digest = messages_prefix_digest(messages[:-1])
        if (prewarm := self._session_prewarm_tasks.get(session_key)) is not None and not prewarm.done():
            with suppress(Exception):
                await asyncio.wait_for(asyncio.shield(prewarm), timeout=5.0)
        for attempt in range(2):
            now, worker, stale, send_delta_only, registered = time.monotonic(), None, [], False, False
            async with self._warm_spare_lock:
                gen, cur = self._worker_generation, self._session_workers.get(session_key)
                if cur is not None:
                    ok = cur.matches(backend, model_key, _CLI_SESSION_TTL_SEC, now, use_last=True, system_prompt=claude_sys)
                    if ok and not cur.in_use and (cur.turn_count == 0 or cur.prefix_digest == prior_digest):
                        worker, registered, send_delta_only = cur, True, cur.turn_count > 0
                        worker.in_use = True
                        self._session_workers.move_to_end(session_key)
                    elif not cur.in_use:
                        stale.append(self._session_workers.pop(session_key))
            if stale:
                await _close_workers_shielded(stale)
            if worker is None:
                worker = await self._spawn_cli_worker(backend, model_key, max_turns=None, system_prompt=claude_sys)
                worker.in_use, evicted = True, []
                try:
                    async with self._warm_spare_lock:
                        if self._worker_generation == gen:
                            prev = self._session_workers.get(session_key)
                            if prev is None or not prev.in_use:
                                if prev is not None:
                                    evicted.append(self._session_workers.pop(session_key))
                                self._session_workers[session_key] = worker
                                self._session_workers.move_to_end(session_key)
                                registered = True
                            evicted.extend(self._evict_excess_session_workers_locked())
                except BaseException:
                    await _close_workers_shielded([worker])
                    raise
                if evicted:
                    await _close_workers_shielded(evicted)
            prompt_text = (
                str(messages[-1].get("content", "")) if send_delta_only
                else render_flat_messages(messages, include_system=(backend == "agy"), format_rule=format_rule if backend == "agy" else "")
            )
            try:
                usage_counts: dict[str, int | None] = {}
                result = await self._exchange_cli_worker_turn(
                    worker, prompt_text=prompt_text, timeout=timeout, expect_json=expect_json,
                    on_delta=on_delta, usage_out=usage_counts,
                )
                if meta_out is not None:
                    meta_out["mode"], meta_out["usage"] = ("delta" if send_delta_only else "bootstrap"), usage_counts
            except _WarmSpareFallbackError as exc:
                async with self._warm_spare_lock:
                    if self._session_workers.get(session_key) is worker:
                        self._session_workers.pop(session_key, None)
                    invalidated = self._worker_generation != gen
                worker.in_use = False
                if attempt == 0 and not invalidated:
                    continue
                raise RuntimeError(str(exc)) from exc
            except BaseException:
                async with self._warm_spare_lock:
                    if self._session_workers.get(session_key) is worker:
                        self._session_workers.pop(session_key, None)
                worker.in_use = False
                await _close_workers_shielded([worker])
                raise
            to_close: list[_CLISessionWorker] = []
            async with self._warm_spare_lock:
                worker.turn_count += 1
                worker.last_used = time.monotonic()
                worker.prefix_digest = messages_prefix_digest(messages + [{"role": "assistant", "content": result}])
                worker.in_use = False
                if not registered or self._worker_generation != gen or self._session_workers.get(session_key) is not worker:
                    if self._session_workers.get(session_key) is worker:
                        self._session_workers.pop(session_key, None)
                    to_close.append(worker)
                else:
                    self._session_workers.move_to_end(session_key)
                to_close.extend(self._evict_excess_session_workers_locked())
            if to_close:
                await _close_workers_shielded(to_close)
            return result
        raise RuntimeError(f"{backend} persistent session failed after recovery attempt")

    async def _call_agy_cli(
        self, *, model: str, system: str, user: str, timeout: float, expect_json: bool,
        on_delta: Callable[[str], Awaitable[None]] | None = None, use_warm_spare: bool = False,
        meta_out: dict[str, Any] | None = None,
    ) -> str:
        model_name, effort = _parse_agy_model_spec(model)
        combined = f"<INSTRUCTIONS>\n{system}\n</INSTRUCTIONS>\n\n{self._cli_format_rule(expect_json)}\n\n<INPUT>\n{user}\n</INPUT>"

        async def _cold() -> str:
            use_stream = on_delta is not None and not expect_json
            args = [
                "agy", "--model", model_name, "--disable-slash-commands", "--sandbox",
                "--settings", AGY_DENY_ALL_SETTINGS, "--output-format", "stream-json" if use_stream else "json",
                *(["--effort", effort] if effort else []), f"-p={combined}",
            ]
            proc = await _spawn_sandbox_cli(args, stdin=False)
            if not use_stream:
                stdout = await self._communicate_or_stream_cli(proc, name="agy CLI", stdin_text=None, timeout=timeout, on_delta=None)
                env = _extract_json_object(stdout)
                if (st := env.get("status")) and st != "SUCCESS":
                    raise RuntimeError(f"agy status={st}: {env.get('error', '')}")
                if meta_out is not None and isinstance(ru := env.get("usage") or env.get("stats"), dict):
                    meta_out["usage"] = _extract_usage_counts(ru)
                return str(env.get("response", stdout)).strip()
            deadline, chunks, final_res, usage_counts = time.monotonic() + timeout, [], None, {}
            assert proc.stdout is not None and proc.stderr is not None
            stderr_task = asyncio.create_task(proc.stderr.read())
            try:
                async for ev in _iter_ndjson(proc.stdout, deadline):
                    done, _, res_obj = await self._handle_agy_ndjson_event(ev, chunks, on_delta, usage_counts)
                    if done and res_obj is not None:
                        final_res = res_obj
                await asyncio.wait_for(proc.wait(), timeout=max(0.1, deadline - time.monotonic()))
                err_b = await stderr_task
            except asyncio.TimeoutError:
                await _abort_stream_proc(proc, stderr_task)
                raise TimeoutError(f"agy CLI timed out after {timeout:.0f}s")
            except BaseException:
                await _abort_stream_proc(proc, stderr_task)
                raise
            if meta_out is not None and usage_counts:
                meta_out["usage"] = usage_counts
            if final_res is not None and (rt := str(final_res.get("response", "")).strip()):
                return rt
            if proc.returncode != 0:
                raise RuntimeError(f"agy CLI exited {proc.returncode}: {err_b.decode('utf-8', errors='replace').strip()[:300]}")
            return "".join(chunks).strip()

        return await self._run_with_warm_spare(
            "agy", model, combined, _cold, timeout=timeout, expect_json=expect_json,
            on_delta=on_delta, use_warm_spare=use_warm_spare, meta_out=meta_out,
        )

    async def _call_claude_cli(
        self, *, model: str, system: str, user: str, timeout: float, expect_json: bool,
        on_delta: Callable[[str], Awaitable[None]] | None = None, use_warm_spare: bool = False,
        meta_out: dict[str, Any] | None = None,
    ) -> str:
        model_name, effort = _parse_agy_model_spec(re.sub(r"^claude/", "", model.strip()))
        rule = "Reply with ONLY raw valid JSON (no markdown fences)." if expect_json else "Reply with ONLY the requested Markdown response."
        sys_prompt = f"{system.strip()}\n\n{rule}".strip()

        async def _cold() -> str:
            args = [
                "claude", "-p", "--no-session-persistence", "--tools", "", "--strict-mcp-config",
                "--setting-sources", "", "--disable-slash-commands", "--output-format", "text",
                *(["--model", model_name] if model_name else []),
                *(["--effort", effort] if effort else []),
                *(["--system-prompt", sys_prompt] if sys_prompt else []),
            ]
            proc = await _spawn_sandbox_cli(args, stdin=True)
            return await self._communicate_or_stream_cli(proc, name="claude CLI", stdin_text=user, timeout=timeout, on_delta=on_delta)

        return await self._run_with_warm_spare(
            "claude", model, f"<INSTRUCTIONS>\n{sys_prompt}\n</INSTRUCTIONS>\n\n<INPUT>\n{user}\n</INPUT>", _cold,
            timeout=timeout, expect_json=expect_json, on_delta=on_delta, use_warm_spare=use_warm_spare, meta_out=meta_out,
        )

    async def _call_one_shot_cli(
        self, cli: str, *, model: str, system: str, user: str, timeout: float, expect_json: bool,
        on_delta: Callable[[str], Awaitable[None]] | None, use_warm_spare: bool, meta_out: dict[str, Any] | None,
    ) -> str:
        if cli == "agy":
            return await self._call_agy_cli(model=model, system=system, user=user, timeout=timeout, expect_json=expect_json, on_delta=on_delta, use_warm_spare=use_warm_spare, meta_out=meta_out)
        if cli == "claude":
            return await self._call_claude_cli(model=model, system=system, user=user, timeout=timeout, expect_json=expect_json, on_delta=on_delta, use_warm_spare=use_warm_spare, meta_out=meta_out)
        if cli == "pi":
            args = [
                "pi", "-p", "--no-session", "--no-context-files", "--no-tools", "--no-extensions", "--no-mcp",
                "--no-skills", "--no-prompt-templates", "--model", re.sub(r"^pi/", "", model.strip()),
                "--system-prompt", system, "--", user,
            ]
            proc = await _spawn_sandbox_cli(args, stdin=False)
            return await self._communicate_or_stream_cli(proc, name="pi CLI", stdin_text=None, timeout=timeout, on_delta=on_delta)
        tail = "raw valid JSON (no markdown fences)." if expect_json else "the requested Markdown response."
        if cli == "gemini":
            clean_model, deny = re.sub(r"^gemini/", "", model.strip()), str(_gemini_deny_policy_path())
            combined = _sanitize_gemini_cli_prompt(
                f"<INSTRUCTIONS>\n{system}\n</INSTRUCTIONS>\n\nDo NOT call any tools or read any files. Use ONLY the input below and reply with ONLY {tail}\n\n<INPUT>\n{user}\n</INPUT>"
            )
            args = [
                "gemini", "--approval-mode", "plan", "-e", "none", "--allowed-mcp-server-names", "",
                "--policy", deny, "--admin-policy", deny, "-o", "text",
                *(["-m", clean_model] if clean_model else []), "-p", "",
            ]
            proc = await _spawn_sandbox_cli(args, stdin=True)
            return await self._communicate_or_stream_cli(proc, name="gemini CLI", stdin_text=combined, timeout=timeout, on_delta=on_delta)
        clean_model = re.sub(r"^codex/", "", model.strip())
        combined = f"<INSTRUCTIONS>\n{system}\n</INSTRUCTIONS>\n\nDo NOT run commands or inspect files. Use ONLY the input below and reply with ONLY {tail}\n\n<INPUT>\n{user}\n</INPUT>"
        fd, out_path = tempfile.mkstemp(prefix="mockery_codex_", suffix=".txt")
        os.close(fd)
        try:
            args = [
                "codex", "exec", "--skip-git-repo-check", "--ephemeral", "--color", "never", "-s", "read-only",
                "--disable", "shell_tool", "--disable", "unified_exec", "--disable", "apps", "--disable", "browser_use",
                "-c", "mcp_servers={}", "-o", out_path, *(["-m", clean_model] if clean_model else []), "-",
            ]
            proc = await _spawn_sandbox_cli(args, stdin=True, env=_codex_isolated_env())
            stdout = await self._communicate_or_stream_cli(proc, name="codex CLI", stdin_text=combined, timeout=timeout, on_delta=None)
            result = Path(out_path).read_text(encoding="utf-8", errors="replace").strip() or stdout
            if on_delta is not None and result:
                await on_delta(result)
            return result
        finally:
            with suppress(OSError):
                os.unlink(out_path)

    async def _communicate_or_stream_cli(
        self, proc: asyncio.subprocess.Process, *, name: str, stdin_text: str | None, timeout: float,
        on_delta: Callable[[str], Awaitable[None]] | None,
    ) -> str:
        stdin_bytes = stdin_text.encode("utf-8") if stdin_text is not None else None
        if on_delta is None:
            try:
                out_b, err_b = await asyncio.wait_for(proc.communicate(stdin_bytes), timeout=timeout)
            except TimeoutError:
                await _terminate_proc(proc)
                raise TimeoutError(f"{name} timed out after {timeout:.0f}s")
            except BaseException:
                await _terminate_proc(proc)
                raise
            stdout, stderr = out_b.decode("utf-8", errors="replace").strip(), err_b.decode("utf-8", errors="replace").strip()
        else:
            assert proc.stdout is not None and proc.stderr is not None
            deadline, decoder, chunks = time.monotonic() + timeout, codecs.getincrementaldecoder("utf-8")("replace"), []
            stderr_task = asyncio.create_task(proc.stderr.read())
            try:
                if stdin_bytes is not None:
                    assert proc.stdin is not None
                    if (rem := deadline - time.monotonic()) <= 0:
                        raise asyncio.TimeoutError()
                    proc.stdin.write(stdin_bytes)
                    await asyncio.wait_for(proc.stdin.drain(), timeout=rem)
                    proc.stdin.close()
                while True:
                    if (rem := deadline - time.monotonic()) <= 0:
                        raise asyncio.TimeoutError()
                    data = await asyncio.wait_for(proc.stdout.read(256), timeout=rem)
                    if txt := decoder.decode(data, final=not data):
                        chunks.append(txt)
                        await on_delta(txt)
                    if not data:
                        break
                await asyncio.wait_for(proc.wait(), timeout=max(0.1, deadline - time.monotonic()))
                err_b = await stderr_task
            except asyncio.TimeoutError:
                await _abort_stream_proc(proc, stderr_task)
                raise TimeoutError(f"{name} timed out after {timeout:.0f}s")
            except BaseException:
                await _abort_stream_proc(proc, stderr_task)
                raise
            stdout, stderr = "".join(chunks).strip(), err_b.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            raise RuntimeError(f"{name} exited {proc.returncode}: {(stderr or stdout)[:300]}")
        return stdout

    async def _call_anthropic_api(
        self, *, model: str, system: str, user: str = "", messages: list[dict[str, str]] | None = None,
        temperature: float, max_tokens: int, timeout: float, cache_prefix_len: int = 0, cache_key: str | None = None,
        on_delta: Callable[[str], Awaitable[None]] | None = None, meta_out: dict[str, Any] | None = None,
    ) -> str:
        base = self.config.base_url.rstrip("/")
        url = base if base.endswith("/messages") else f"{base}/messages"
        headers = {"x-api-key": self.config.api_key.strip(), "anthropic-version": "2023-06-01", "content-type": "application/json"}
        api_messages = (
            _build_cached_non_sys_messages(
                [m for m in messages if m.get("role") in ("user", "assistant")],
                cache_prefix_len=cache_prefix_len, cache_key=cache_key, enable_cache=True,
            )
            if messages is not None else [{"role": "user", "content": _build_cached_user_blocks(user, cache_prefix_len)}]
        )
        payload: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "messages": api_messages}
        if _anthropic_supports_temperature(model):
            payload["temperature"] = temperature
        if system.strip():
            payload["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        http = self._anthropic_client()
        post_kw: dict[str, Any] = {"headers": headers, "json": payload, **({"timeout": timeout} if isinstance(http, httpx.AsyncClient) else {})}
        if on_delta is None:
            resp = await http.post(url, **post_kw)
            if resp.status_code >= 400:
                raise RuntimeError(f"Anthropic HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            if meta_out is not None:
                if isinstance(data.get("usage"), dict):
                    meta_out["usage"] = _extract_usage_counts(data["usage"], provider_format="anthropic")
                if isinstance(data.get("stop_reason"), str):
                    meta_out["finish_reason"] = data["stop_reason"]
            return "".join(str(b.get("text", "")) for b in (data.get("content") or []) if isinstance(b, dict) and b.get("type") == "text").strip()
        payload["stream"] = True
        parts, stream_usage, stop_reason = [], {}, None
        async with http.stream("POST", url, **post_kw) as resp:
            if resp.status_code >= 400:
                raise RuntimeError(f"Anthropic HTTP {resp.status_code}: {(await resp.aread()).decode('utf-8', errors='replace')[:300]}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:") or (raw := line[5:].strip()) in ("", "[DONE]"):
                    continue
                with suppress(json.JSONDecodeError):
                    ev = json.loads(raw)
                    et = ev.get("type")
                    if et == "message_start" and isinstance(u := (ev.get("message") or {}).get("usage"), dict):
                        stream_usage.update(u)
                    elif et == "message_delta":
                        if isinstance(sr := (ev.get("delta") or {}).get("stop_reason"), str):
                            stop_reason = sr
                        if isinstance(u := ev.get("usage"), dict):
                            stream_usage.update(u)
                    elif et == "content_block_delta" and isinstance(txt := (ev.get("delta") or {}).get("text"), str) and txt:
                        parts.append(txt)
                        await on_delta(txt)
        if meta_out is not None:
            if stream_usage:
                meta_out["usage"] = _extract_usage_counts(stream_usage, provider_format="anthropic")
            if stop_reason:
                meta_out["finish_reason"] = stop_reason
        return "".join(parts).strip()

    async def test_connection(self, timeout: float = 20.0) -> dict[str, Any]:
        if self.config.provider == "none":
            return {"ok": True, "latency_ms": 0, "model": "none", "message": "Transcript-only mode active (local speech recognition ready; no AI provider needed)."}
        if not self.config.is_configured:
            return {"ok": False, "latency_ms": 0, "model": self.config.fast_model, "error": "No API key or local CLI detected for this provider.", "hint": "Paste an API key or choose a detected local CLI / Ollama server."}
        t0 = time.perf_counter()
        try:
            reply = await self._complete_text(
                model=self.config.fast_model, system="You are a connectivity test. Reply with exactly: OK",
                user="Ping", temperature=0.0, max_tokens=16, timeout=timeout, expect_json=False,
            )
            dt_ms = round((time.perf_counter() - t0) * 1000)
            return {"ok": True, "latency_ms": dt_ms, "model": self.config.fast_model, "reply": reply[:60], "message": f"Connected to {self.config.fast_model} in {dt_ms} ms."}
        except Exception as exc:
            msg = str(exc)
            return {"ok": False, "latency_ms": round((time.perf_counter() - t0) * 1000), "model": self.config.fast_model, "error": msg[:260], "hint": _friendly_connection_hint(self.config, msg)}

    async def _complete_messages(
        self, messages: list[dict[str, str]], *, model: str, temperature: float = 0.2, max_tokens: int = 800,
        timeout: float = 30.0, expect_json: bool = False, disable_fast_thinking: bool = True,
        cache_prefix_len: int = 0, cache_key: str | None = None, session_key: str | None = None,
        use_warm_spare: bool = False, operation: str = "completion", max_retries: int | None = None,
        on_delta: Callable[[str], Awaitable[None]] | None = None,
    ) -> str:
        if self.practice_text_filter is not None and operation.startswith("practice"):
            messages = [{**m, "content": self.practice_text_filter(m["content"])} if isinstance(m.get("content"), str) else m for m in messages]
        t0, input_chars = time.perf_counter(), sum(len(str(m.get("content", ""))) for m in messages)
        sys_str = "\n\n".join(str(m.get("content", "")).strip() for m in messages if m.get("role") == "system" and m.get("content"))
        non_sys = [m for m in messages if m.get("role") in ("user", "assistant")]
        cli = self.config.cli_backend
        transport = f"cli:{cli}" if cli else ("anthropic" if self.config.is_anthropic_native else self.config.provider)
        meta: dict[str, Any] = {"mode": "http" if not cli else "cold", "usage": None}
        out, ok = "", False
        try:
            if cli in ("agy", "claude") and session_key:
                out = await self._call_persistent_cli_session(
                    backend=cli, session_key=session_key, model=model, messages=messages,
                    timeout=timeout, expect_json=expect_json, on_delta=on_delta, meta_out=meta,
                )
            elif cli is not None:
                flat_user = (
                    str(non_sys[0].get("content", "")) if len(non_sys) == 1 and non_sys[0].get("role") == "user"
                    else render_flat_messages(messages, include_system=False)
                )
                out = await self._call_one_shot_cli(
                    cli, model=model, system=sys_str, user=flat_user, timeout=timeout, expect_json=expect_json,
                    on_delta=on_delta, use_warm_spare=use_warm_spare, meta_out=meta,
                )
            elif self.config.is_anthropic_native:
                out = await self._call_anthropic_api(
                    model=model, system=sys_str, messages=non_sys, temperature=temperature, max_tokens=max_tokens,
                    timeout=timeout, cache_prefix_len=cache_prefix_len, cache_key=cache_key, on_delta=on_delta, meta_out=meta,
                )
            else:
                client = self._client()
                if max_retries is not None and hasattr(client, "with_options"):
                    client = client.with_options(max_retries=max_retries)
                is_or_claude = self.config.provider == "openrouter" and ("anthropic/" in model.lower() or "claude" in model.lower())
                wire: list[dict[str, Any]] = []
                if sys_str:
                    wire.append({"role": "system", "content": [{"type": "text", "text": sys_str, "cache_control": {"type": "ephemeral"}}] if is_or_claude else sys_str})
                wire.extend(_build_cached_non_sys_messages(non_sys, cache_prefix_len=cache_prefix_len, cache_key=cache_key, enable_cache=is_or_claude))
                kwargs: dict[str, Any] = {"model": model, "messages": wire, "max_tokens": max_tokens}
                if not _is_reasoning_model(model) and (not is_or_claude or _anthropic_supports_temperature(model)):
                    kwargs["temperature"] = temperature
                extra_body: dict[str, Any] = dict(_fast_extra_body(model) or {}) if disable_fast_thinking else {}
                is_openai = self.config.provider == "openai" or "api.openai.com" in self.config.base_url.lower()
                if is_openai and cache_key:
                    extra_body["prompt_cache_key"] = cache_key[:64]
                if extra_body:
                    kwargs["extra_body"] = extra_body
                allowance_key = (self.config.base_url, model)
                allowance = self._reasoning_allowance.get(allowance_key, 0)
                for _ in range(3):
                    kwargs["max_tokens"] = max_tokens + allowance
                    call_timeout = timeout + allowance / REASONING_ASSUMED_TOKENS_PER_SECOND
                    usage_raw, thinking, already_shown = None, "", False
                    meta.pop("finish_reason", None)
                    if on_delta is not None:
                        s_kw = {**kwargs, **({"stream_options": {"include_usage": True}} if (is_openai or self.config.provider == "openrouter") else {})}
                        parts, t_parts = [], []
                        async for chunk in await client.chat.completions.create(**s_kw, stream=True, timeout=call_timeout):
                            if (cu := getattr(chunk, "usage", None)) is not None:
                                usage_raw, meta["usage"] = cu, _extract_usage_counts(cu)
                            if not chunk.choices:
                                continue
                            if isinstance(fr := getattr(chunk.choices[0], "finish_reason", None), str) and fr:
                                meta["finish_reason"] = fr
                            t_parts.append(_thinking_text(chunk.choices[0].delta))
                            if delta := chunk.choices[0].delta.content:
                                parts.append(delta)
                                await on_delta(delta)
                        out, thinking, already_shown = "".join(parts).strip(), "".join(t_parts), bool(parts)
                    else:
                        resp = await client.chat.completions.create(**kwargs, timeout=call_timeout)
                        if (usage_raw := getattr(resp, "usage", None)) is not None:
                            meta["usage"] = _extract_usage_counts(usage_raw)
                        if resp.choices and isinstance(fr := getattr(resp.choices[0], "finish_reason", None), str) and fr:
                            meta["finish_reason"] = fr
                        msg = resp.choices[0].message if resp.choices else None
                        out, thinking = ((msg.content if msg is not None else "") or "").strip(), _thinking_text(msg)
                    spent, out = _reasoning_tokens_spent(usage_raw, thinking, out), _visible_answer(out)
                    lost = bool(spent) and not out and meta.get("finish_reason") in ("length", "max_tokens")
                    if spent:
                        needed = spent + spent // 2 + 256 if lost else spent + spent // 4
                        self._reasoning_allowance[allowance_key] = min(REASONING_ALLOWANCE_CAP, max(allowance, needed))
                    if not lost or already_shown or allowance >= REASONING_ALLOWANCE_CAP:
                        break
                    allowance = min(REASONING_ALLOWANCE_CAP, max(self._reasoning_allowance[allowance_key], allowance * 2))
            ok = True
            return out
        finally:
            self._last_finish_reason: str | None = meta.get("finish_reason")
            self._record_usage(
                operation=operation, transport=transport, model=model, mode=str(meta.get("mode") or "unknown"),
                elapsed_ms=round((time.perf_counter() - t0) * 1000), input_chars=input_chars,
                output_chars=len(out), usage=meta.get("usage"), ok=ok,
            )

    async def _complete_text(self, *, model: str, system: str, user: str, **kwargs: Any) -> str:
        msgs = ([{"role": "system", "content": system}] if system.strip() else []) + [{"role": "user", "content": user}]
        return await self._complete_messages(msgs, model=model, **kwargs)

    async def suggest_probes(self, session: InterviewSession, qa: QAGroup) -> DiveDeeperResponse:
        utts = session.utterances_for_card(qa, include_drafts=True)
        rev_sum = sum(u.rev for u in utts)
        if not self.config.is_configured:
            return self._heuristic_fallback_probes(session, qa, len(utts), rev_sum)
        finals = [f"[{fmt_ms(u.start_ms)} {u.speaker.upper()}]: {u.text}" for u in utts if u.final]
        drafts = [f"[{fmt_ms(u.start_ms)} {u.speaker.upper()} (speaking live)]: {u.text}" for u in utts if not u.final]
        avoid = ([u.text for u in utts if u.speaker == "interviewer"][-6:] + [p.question for h in qa.dive_deeper_history for p in h.probes][-6:])[-10:]
        stable = (
            f"Target Role: {session.config.role_title} | Focus: {session.config.interview_type}\n"
            f"Rubric Context: {session.config.rubric_notes or 'Standard pragmatic engineering bar'}\n\n"
            f"Active Card ({qa.badge_prefix()}{qa.index}: {qa.title}):\n" + ("\n".join(finals) if finals else "(Waiting for first finalized turn)")
        )
        suffix = ("\n" + "\n".join(drafts) if drafts else "") + (
            "\nQuestions already asked or suggested (DO NOT repeat or paraphrase these):\n- " + "\n- ".join(avoid) if avoid else ""
        )
        try:
            raw = await self._complete_text(
                model=self.config.fast_model,
                system=render_prompt("suggest_probes", probe_guidance=_probe_guidance_for(session.config.interview_type)),
                user=stable + suffix, temperature=0.35, max_tokens=420, timeout=35.0, expect_json=True,
                cache_prefix_len=len(stable) if suffix else 0, cache_key=f"mockery:copilot:{session.id}:{qa.id}",
                use_warm_spare=True, operation="suggest_probes",
            )
            parsed = _extract_json_object(raw)
            probes = [
                ProbeSuggestion(angle=str(i.get("angle", "Depth")), question=_s(i, "question"), why=_s(i, "why"))
                for i in parsed.get("probes", [])[:3] if i.get("question")
            ]
            if not probes:
                return self._heuristic_fallback_probes(session, qa, len(utts), rev_sum)
            return DiveDeeperResponse(
                qa_id=qa.id, quick_read=str(parsed.get("quick_read", "Press for individual scope, numbers, and tradeoffs.")),
                probes=probes, model_used=self.config.fast_model, based_on_utt_count=len(utts), based_on_rev_sum=rev_sum,
            )
        except Exception as exc:
            logger.warning("LLM suggest_probes failed (%s); using local heuristic", exc)
            fb = self._heuristic_fallback_probes(session, qa, len(utts), rev_sum)
            fb.quick_read = f"(Offline heuristic — {exc.__class__.__name__}) {fb.quick_read}"
            return fb

    async def triage_turn(self, session: InterviewSession, utterance: Utterance, *, diarize: bool = True) -> TurnTriagePlan | None:
        return (await self.triage_window(session, [utterance], diarize=diarize) or [None])[0] if self.config.is_configured else None

    async def triage_window(self, session: InterviewSession, utterances: list[Utterance], *, diarize: bool = True) -> list[TurnTriagePlan]:
        if not self.config.is_configured or not utterances:
            return []
        payload = {
            "session_index": build_compact_session_index(session, recent_turns=6, exclude_ids={u.id for u in utterances}),
            "incoming_utterances": [
                {"id": u.id, "mm_ss": fmt_ms(u.start_ms), "dur_sec": round(max(0, u.end_ms - u.start_ms) / 1000.0, 1),
                 "current_speaker": u.speaker, "text": u.text}
                for u in utterances
            ],
        }
        try:
            raw = await self._complete_text(
                model=self.config.fast_model,
                system=render_prompt("triage_window", diarize_rules=triage_diarize_rules(diarize)),
                user=json.dumps(payload, ensure_ascii=False), temperature=0.0,
                max_tokens=max(450, 220 * len(utterances)), timeout=max(25.0, 15.0 + 4.0 * len(utterances)),
                expect_json=True, operation="triage_window", max_retries=0,
            )
            parsed = _extract_json_object(raw)
            raw_plans = parsed.get("plans")
            if not isinstance(raw_plans, list):
                raw_plans = [parsed] if ("utterance_id" in parsed or "segments" in parsed) else []
            valid_ids, out = {u.id: u for u in utterances}, []
            for item in raw_plans:
                if not isinstance(item, dict):
                    continue
                uid = _s(item, "utterance_id") or (utterances[0].id if len(utterances) == 1 else "")
                if uid not in valid_ids:
                    continue
                orig = valid_ids[uid]
                segs = [
                    TurnSegment(speaker=spk, text=txt)
                    for s in (item.get("segments") or [])
                    if isinstance(s, dict) and (spk := _s(s, "speaker").lower()) in ("interviewer", "candidate") and (txt := _s(s, "text"))
                ] or [TurnSegment(speaker=orig.speaker, text=orig.text)]
                act = _s(item, "card_action", "keep_in_current")
                conf = _s(item, "confidence", "high").lower()
                out.append(TurnTriagePlan(
                    utterance_id=uid, segments=segs,
                    card_action=act if act in ("open_new_card", "ignore_backchannel") else "keep_in_current",  # type: ignore[arg-type]
                    suggested_title=_s(item, "suggested_title"),
                    confidence=conf if conf in ("high", "low") else "medium",  # type: ignore[arg-type]
                    rationale=_s(item, "rationale"),
                ))
            return out
        except Exception as exc:
            logger.warning("Turn triage LLM call failed: %s", exc)
            return []

    async def classify_topic_shift(self, session: InterviewSession, qa: QAGroup, latest_interviewer_text: str) -> tuple[bool, str]:
        utts = session.utterances_for_card(qa)
        if not self.config.is_configured or len(utts) < 2:
            return (False, qa.title)
        prior = "\n".join(f"[{u.speaker.upper()}]: {u.text[:220]}" for u in utts[:-1][-4:])
        prompt = (
            "Does the interviewer's latest utterance pivot to a BRAND NEW unrelated interview question, or continue/probe the existing Q&A thread?\n"
            'Reply ONLY with JSON: {"is_new_topic": true|false, "title": "<5-8 word topic title>"}\n\n'
            f"Existing Q&A ({qa.title}):\n{prior}\n\nLatest Interviewer Utterance:\n{latest_interviewer_text}"
        )
        try:
            parsed = _extract_json_object(await self._complete_text(
                model=self.config.fast_model, system=render_prompt("classify_topic_shift"),
                user=prompt, temperature=0.0, max_tokens=90, timeout=20.0, expect_json=True,
            ))
            return (bool(parsed.get("is_new_topic", False)), _s(parsed, "title") or qa.title)
        except Exception:
            return (False, qa.title)

    async def check_speaker_role_orientation(self, session: InterviewSession) -> dict[str, Any]:
        default = {"inverted": False, "confidence": "low", "rationale": ""}
        finals = [u for u in session.utterances if u.final and u.text.strip()]
        sample = finals[:16]
        if not self.config.is_configured or len(finals) < 6 or len({u.speaker for u in sample}) < 2:
            return default
        prompt = (
            f"Target Role: {session.config.role_title} ({session.config.interview_type})\n"
            "Below are the opening turns of a live 1-on-1 mock interview transcribed from a single mic.\n"
            "An acoustic diarizer separated the two voices accurately into two clusters labeled INTERVIEWER and CANDIDATE, "
            "but it arbitrarily assumed the first voice heard was INTERVIEWER.\n"
            "Decide whether the two role labels are CORRECTLY oriented or GLOBALLY INVERTED.\n"
            "- Clues for the real INTERVIEWER: introduces the problem/prompt, explains format or time limits, asks probing questions, grants scope clarifications, says 'I was at <Company>' or 'let me start the timer'.\n"
            "- Clues for the real CANDIDATE: says they have an upcoming interview, clarifies requirements, proposes designs/answers, asks the interviewer for permission/confirmation.\n"
            'Return ONLY valid JSON:\n{"inverted": true|false, "confidence": "high"|"medium"|"low", "rationale": "<1 short sentence>"}\n'
            "Use confidence='high' ONLY when the conversational roles are unmistakable.\n\nOpening transcript:\n"
            + "\n".join(f"- [{fmt_ms(u.start_ms)} {u.speaker.upper()}]: {u.text[:240]}" for u in sample)
        )
        try:
            parsed = _extract_json_object(await self._complete_text(
                model=self.config.fast_model, system=render_prompt("check_speaker_role_orientation"),
                user=prompt, temperature=0.0, max_tokens=200, timeout=25.0, expect_json=True,
            ))
            conf = _s(parsed, "confidence", "low").lower()
            return {"inverted": bool(parsed.get("inverted", False)), "confidence": conf if conf in ("high", "medium", "low") else "low", "rationale": _s(parsed, "rationale")}
        except Exception as exc:
            logger.warning("Speaker role-orientation check skipped: %s", exc)
            return default

    async def regroup_cards_full_context(self, session: InterviewSession) -> list[dict[str, Any]]:
        warm = set(session.warmup_utterance_ids)
        utts = [u for u in session.utterances if u.id not in warm]
        if not self.config.is_configured or len(utts) < 3:
            return []
        mode_instr = (
            "Group into major System Design / Coding PHASES (e.g. Requirements & Scope, High-Level Architecture, Deep Dive / Implementation, Bottlenecks & Verification)."
            if session.config.interview_type in ("system_design", "coding")
            else "Group into primary Behavioral / Technical QUESTION threads (keep follow-up probes and clarifications inside their parent question)."
        )
        prompt = (
            f"{mode_instr}\nReturn ONLY valid JSON: "
            '{"cards": [{"start_utterance_id": "<exact utt id starting each card>", "title": "<5-8 word title>"}]}\n'
            f"First card MUST start at `{utts[0].id}`.\n\nUtterances:\n"
            + "\n".join(f"- id={u.id} [{fmt_ms(u.start_ms)} {u.speaker.upper()}]: {u.text[:260]}" for u in utts)
        )
        try:
            cards = _extract_json_object(await self._complete_text(
                model=self.config.fast_model, system=render_prompt("regroup_cards_full_context"),
                user=prompt, temperature=0.1, max_tokens=1000, timeout=45.0, expect_json=True,
            )).get("cards", [])
            return cards if isinstance(cards, list) else []
        except Exception as exc:
            logger.warning("Full-context regroup skipped: %s", exc)
            return []

    async def generate_calibration_report(
        self, session: InterviewSession, *, on_delta: Callable[[str], Awaitable[None]] | None = None
    ) -> str:
        m = session.compute_metrics()
        if not self.config.is_configured:
            return self._offline_calibration_summary(session)
        blocks = [
            f"### {st.badge}: {qa.title} (Code-computed span={st.span_seconds}s, interviewer_speak={st.interviewer_speak_seconds}s/{st.interviewer_words}w, "
            f"candidate_speak={st.candidate_speak_seconds}s/{st.candidate_words}w)\n"
            + "\n".join(f"  - [{fmt_ms(u.start_ms)} | {u.id} | {u.speaker.upper()}]: {u.text}" for u in session.utterances_for_card(qa))
            + (f"\n  - [INTERVIEWER NOTE]: {qa.notes}" if qa.notes.strip() else "")
            for qa, st in zip(session.qa_groups, m.per_card)
        ]
        if (sr := session.self_rating) is not None:
            rating = "\n".join([f"- Hire Signal: {sr.hire_signal}"] + [
                f"- {lbl}: {val.strip()}" for lbl, val in (("Perceived Level", sr.perceived_level), ("Initial Rationale", sr.gut_rationale), ("Biggest Concern", sr.biggest_concern))
                if val and val.strip()
            ])
        else:
            rating = "Interviewer did not submit a pre-rating."
        user_p = (
            f"Target Role: {session.config.role_title} | Focus: {session.config.interview_type}\n"
            f"Rubric Notes: {session.config.rubric_notes or 'Standard pragmatic engineering bar'}\n\n"
            f"Code-Computed Session Metrics (ground truth):\n- Active Span: {m.duration_seconds}s\n"
            f"- Speaking Time Ratio: Interviewer {m.interviewer_time_pct}% ({m.interviewer_speak_seconds}s) vs Candidate {m.candidate_time_pct}% ({m.candidate_speak_seconds}s)\n"
            f"- Word Ratio: Interviewer {m.interviewer_talk_pct}% ({m.interviewer_words}w) vs Candidate {m.candidate_talk_pct}% ({m.candidate_words}w)\n\n"
            f"Interviewer's Blind Pre-Calibration Rating:\n{rating}\n\nTranscript:\n" + ("\n\n".join(blocks) or "(Empty session)")
        )
        try:
            content = await self._complete_text(
                model=self.config.calibration_model,
                system=render_prompt("calibration_report", interview_type=session.config.interview_type, rubric_block=_calibration_rubric_for(session.config.interview_type)),
                user=user_p, temperature=0.25, max_tokens=8000 if _is_reasoning_model(self.config.calibration_model) else 3200,
                timeout=240.0, expect_json=False, disable_fast_thinking=False, on_delta=on_delta,
            )
            return content or self._offline_calibration_summary(session)
        except Exception as exc:
            logger.warning("Calibration LLM call failed: %s", exc)
            return f"> **Note:** LLM call failed (`{exc}`), showing code-computed calibration audit.\n\n" + self._offline_calibration_summary(session)

    @staticmethod
    def _heuristic_fallback_probes(session: InterviewSession, qa: QAGroup, utt_count: int, rev_sum: int = 0) -> DiveDeeperResponse:
        specs = _FALLBACK_PROBES.get(session.config.interview_type, _FALLBACK_PROBES["default"])
        return DiveDeeperResponse(
            qa_id=qa.id, quick_read="Configure an LLM in Settings (or local `agy` CLI) for transcript-tailored probes; showing offline suggestions.",
            probes=[ProbeSuggestion(angle=a, question=q, why=w) for a, q, w in specs],
            model_used="local-heuristic", based_on_utt_count=utt_count, based_on_rev_sum=rev_sum,
        )

    @staticmethod
    def _offline_calibration_summary(session: InterviewSession) -> str:
        m = session.compute_metrics()
        lines = ["### Code-Computed Session & Pacing Audit"]
        if (sr := session.self_rating) is not None:
            lines.append(f"- **Your Blind Pre-Rating:** `{sr.hire_signal}`{f' ({sr.perceived_level})' if sr.perceived_level else ''}{f' — *{sr.gut_rationale}*' if sr.gut_rationale else ''}")
        lines.extend([
            f"- **Speaking Time Ratio:** Interviewer **{m.interviewer_time_pct}%** ({m.interviewer_speak_seconds}s) / Candidate **{m.candidate_time_pct}%** ({m.candidate_speak_seconds}s)",
            f"- **Talk-to-Listen Word Ratio:** Interviewer **{m.interviewer_talk_pct}%** ({m.interviewer_words}w) / Candidate **{m.candidate_talk_pct}%** ({m.candidate_words}w)",
            "", "### Per-Card Timing & Pacing Breakdown",
        ])
        for qa, st in zip(session.qa_groups, m.per_card):
            utts = session.utterances_for_card(qa)
            cite = f"[{fmt_ms(utts[0].start_ms)}, {utts[0].id}]" if utts else "[—]"
            lines.append(f"- **{st.badge} ({qa.title})** {cite}: Span **{st.span_seconds}s** | Interviewer **{st.interviewer_words}w** ({st.interviewer_speak_seconds}s) | Candidate **{st.candidate_words}w** ({st.candidate_speak_seconds}s)")
        return "\n".join(lines)

    async def generate_practice_plan(
        self, *, role_title: str, company: str, interview_type: str, target_level: str, question_source: str,
        question_count: int, bank_candidates: list[dict[str, Any]], redacted_resume: str = "", jd_text: str = "",
        selected_question_id: str | None = None, custom_question: str = "", rubric: Rubric = CARL,
        fallback_reasons: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], str]:
        eff_count, wanted_lvl = (1 if interview_type in ("system_design", "coding") else max(1, min(6, question_count))), normalize_level(target_level)

        def _strs(val: Any) -> list[str]:
            if isinstance(val, str):
                return [val.strip()] if val.strip() else []
            return [
                i.strip() if isinstance(i, str) else str(i) for i in val
                if (isinstance(i, str) and i.strip()) or (isinstance(i, (int, float)) and not isinstance(i, bool))
            ] if isinstance(val, (list, tuple)) else []

        def _bank_item(q: dict[str, Any]) -> dict[str, Any]:
            pb = q.get("playbook") if isinstance(q.get("playbook"), dict) else {}
            exts = pb.get("level_extensions") if isinstance(pb.get("level_extensions"), dict) else {}
            return {
                "bank_question_id": q.get("id"), "source": "bank", "category": q.get("category") or interview_type,
                "title": q.get("title") or q.get("competency") or "Interview Question",
                "competency": q.get("competency") or q.get("title") or "", "prompt": q.get("prompt") or "",
                "carl_focus": q.get("carl_focus") or "",
                "follow_ups": _strs(q.get("follow_ups")) or _strs(q.get("hints")),
                "core_requirements": _strs(q.get("core_requirements")) or _strs(pb.get("core_requirements")),
                "deep_dives": _strs(q.get("deep_dives")) or _strs(pb.get("deep_dives")),
                "starter_code": dict(q["starter_code"]) if isinstance(q.get("starter_code"), dict) else {},
                "tests": dict(q["tests"]) if isinstance(q.get("tests"), dict) else {},
                "difficulty": str(q.get("difficulty") or ""),
                "level_bar": next((str(b or "").strip() for lv, b in exts.items() if normalize_level(lv) == wanted_lvl), ""),
            }

        selected = [_bank_item(q) for q in bank_candidates[:eff_count]]
        pinned: dict[str, Any] | None = None
        if custom_txt := custom_question.strip():
            pinned = {**_bank_item({}), "bank_question_id": None, "source": "custom", "category": interview_type, "title": title_from_prompt(custom_txt), "competency": "Your question", "prompt": custom_txt}
            selected = [pinned, *selected][:eff_count]
        elif selected_question_id:
            pinned = next((i for i in selected if i.get("bank_question_id") == selected_question_id), None)
        remaining = [i for i in selected if i is not pinned]
        ordered = (([pinned] + remaining) if pinned else selected)[:eff_count]
        role_label = f"{role_title} at {company}" if company else role_title
        session_for = f"at the {target_level} level" if role_title == DEFAULT_PRACTICE_ROLE_TITLE and not company else f"for {role_label} ({target_level})"
        opening_fb = f"Welcome! Today we're running a supportive {interview_type.replace('_', ' ')} practice session {session_for}. Take a breath, think out loud whenever helpful, and let's dive right in."
        if not self.config.is_configured or (question_source == "bank_only" and selected):
            return ordered, opening_fb
        if interview_type in ("system_design", "coding") and selected:
            base = pinned or selected[0]
            if not jd_text.strip() or base.get("source") == "custom":
                return [base], opening_fb
            try:
                parsed = _extract_json_object(await self._complete_text(
                    model=self.config.fast_model, system=render_prompt("practice_plan_framing"),
                    user=f"Target Role: {role_label} ({target_level}) | Format: {interview_type}\nBase Problem Title: {base['title']}\nBase Prompt: {base['prompt']}\n\nTarget Job Listing excerpt:\n{jd_text[:3000]}\n",
                    temperature=0.4, max_tokens=360, timeout=25.0, expect_json=True, operation="practice_plan",
                ))
                if parsed.get("tailored_prompt"):
                    base["prompt"] = _s(parsed, "tailored_prompt")
                return [base], _s(parsed, "opening") or opening_fb
            except Exception as exc:
                logger.warning("Practice framing failed (%s); using base bank item", exc)
                if fallback_reasons is not None:
                    fallback_reasons.append(built_in_reason(self.config, exc))
                return [base], opening_fb
        slots = eff_count - (1 if pinned else 0)
        if slots <= 0 and pinned is not None:
            return [pinned], opening_fb
        if selected and not (redacted_resume.strip() or jd_text.strip()):
            return ordered, opening_fb
        want = slots if question_source == "resume_jd_tailored" else max(1, slots // 2)
        bank_slice = [] if question_source == "resume_jd_tailored" else remaining[: max(0, slots - want)]
        try:
            parsed = _extract_json_object(await self._complete_text(
                model=self.config.fast_model,
                system=render_prompt("practice_plan_tailored", focus_brief=practice_focus_brief(rubric.grader, coached=rubric.coached)),
                user=f"Target Role: {role_label} ({target_level}) | Format: {interview_type}\nGenerate exactly {want} distinct, tailored interview question(s).\n\nRedacted Candidate Resume:\n{(redacted_resume or 'Not provided')[:4500]}\n\nTarget Job Listing:\n{(jd_text or 'Not provided')[:3500]}\n",
                temperature=0.45, max_tokens=900, timeout=35.0, expect_json=True, operation="practice_plan",
            ))
            raw_qs = parsed.get("questions") if isinstance(parsed.get("questions"), list) else []
            tailored = [
                {
                    "bank_question_id": None, "source": "tailored", "category": interview_type,
                    "title": _s(it, "title", "Tailored Question"), "competency": _s(it, "competency", "Role Fit"),
                    "prompt": pt, "carl_focus": _s(it, "carl_focus", rubric.default_focus),
                    "follow_ups": [str(f).strip() for f in (it.get("follow_ups") or [])[:3] if str(f).strip()],
                    "core_requirements": [], "deep_dives": [], "starter_code": {}, "tests": {}, "difficulty": "",
                }
                for it in raw_qs[:want] if isinstance(it, dict) and (pt := _s(it, "prompt"))
            ]
            combined: list[dict[str, Any]] = [pinned] if pinned is not None else []
            for i in range(max(len(tailored), len(bank_slice))):
                if i < len(tailored):
                    combined.append(tailored[i])
                if i < len(bank_slice):
                    combined.append(bank_slice[i])
            return (combined[:eff_count] or selected), _s(parsed, "opening") or opening_fb
        except Exception as exc:
            logger.warning("LLM generate_practice_plan failed (%s); falling back to curated banks", exc)
            if fallback_reasons is not None:
                fallback_reasons.append(built_in_reason(self.config, exc))
            return ordered, opening_fb

    async def generate_practice_interviewer_reply(
        self, *, role_title: str, company: str, interview_type: str, target_level: str, coach_style: str,
        current_question: dict[str, Any], next_question: dict[str, Any] | None, recent_turns: list[dict[str, Any]],
        candidate_answer: str, follow_up_count: int, existing_carl: dict[str, str],
        workspace_context: dict[str, Any] | None = None, cache_key: str | None = None,
        session: PracticeSession | None = None, rubric: Rubric | None = None,
    ) -> dict[str, Any]:
        from .practice import build_heuristic_nudge, estimate_carl_heuristic, said_too_little

        rubric = session.config.rubric if session is not None else _default_rubric(interview_type, rubric)
        h_carl = estimate_carl_heuristic(candidate_answer, existing_carl, rubric)
        fups, dives, reqs = list(current_question.get("follow_ups") or []), list(current_question.get("deep_dives") or []), list(current_question.get("core_requirements") or [])
        max_fups = practice_max_followups(interview_type)
        bounded_fups = [c for f in fups[:8] if (c := _clip(f))]
        probes = (
            [
                "Let's lock down the core APIs, data model, and baseline end-to-end architecture on the whiteboard first — how does a single request flow from client to storage?",
                *bounded_fups,
                *[f"Let's dive deeper into {c} — how would you handle that in your design?" for d in dives[:8] if (c := _clip(d))],
                "What breaks first under a 10x traffic spike or hot-key skew, and how would you mitigate it?",
                "Walk me through a node or region failure — what fails, what degrades gracefully, and what tradeoff are you accepting?",
            ]
            if interview_type == "system_design" else bounded_fups
        )
        is_studio = interview_type in ("system_design", "coding")
        no_ans = not is_studio and said_too_little(candidate_answer)
        has_sub = not no_ans and (is_studio or any(h_carl.get(s) != "missing" for s in SIGNAL_SLOTS))
        ans = candidate_answer or ""
        prior_int = "\n".join(
            str(t.get("text") or "") for t in recent_turns
            if t.get("role") == "interviewer" and (not current_question.get("id") or not t.get("question_id") or t.get("question_id") == current_question.get("id"))
        )

        def _fallback() -> dict[str, Any]:
            nxt = (
                next((p for p in probes if p[:48] not in prior_int), None) if interview_type == "system_design"
                else (probes[follow_up_count] if follow_up_count < len(probes) else None)
            )
            if interview_type == "system_design" and "?" in ans and _SD_CLARIFYING_RE.search(ans) and follow_up_count < max_fups:
                clauses = [txt for pat, txt in _SD_CLARIFICATION_CLAUSES if re.search(pat, ans.lower())] or [
                    "assume 50k peak RPS, p99 latency under 200ms, 90-day hot retention, and eventual consistency unless a write path needs strict invariants"
                ]
                reply, adv = f"Good scoping question — {'; '.join(clauses)}.{f' Focus first on: {_clip(reqs[0], 200)}.' if reqs else ''} With those assumptions locked in, what core API and baseline architecture would you sketch next?", False
            elif no_ans and follow_up_count < max_fups:
                reply, adv = f"No rush — take a moment. I'll ask again: {current_question.get('prompt', '')}", False
            elif not no_ans and follow_up_count < max_fups and nxt is not None:
                reply, adv = f"{'Thanks for walking through that. ' if has_sub else 'Let\'s make that concrete. '}{nxt}", False
            elif next_question is not None:
                lead = "That gives me a clear picture — thank you! Let's move on to our next question: " if has_sub else "Let's leave that one there and move on to the next question: "
                reply, adv = f"{lead}{next_question.get('prompt', '')}", True
            else:
                lead = "Thank you for sharing that — you covered a lot of thoughtful ground today! " if has_sub else "Let's stop there for today. "
                reply, adv = f"{lead}Whenever you're ready, click End & Debrief to review your coaching report.", True
            return {"interviewer_reply": reply, "should_advance": adv, "carl_signals": h_carl, "coach_nudge": build_heuristic_nudge(h_carl, interview_type, rubric, candidate_answer)}

        if not self.config.is_configured:
            return _fallback()
        conv_commit, session_key = None, (f"practice:{session.id}" if session is not None else None)
        try:
            if session is not None:
                messages, pending_user, ws_snap, sys_p, reset_c = build_practice_turn_messages(
                    session, current_question=current_question, next_question=next_question, candidate_answer=candidate_answer,
                    follow_up_count=follow_up_count, max_followups=max_fups, workspace_context=workspace_context,
                )
                raw = await self._complete_messages(
                    messages, model=self.config.fast_model, temperature=0.4, max_tokens=480, timeout=30.0, expect_json=True,
                    cache_key=cache_key or f"mockery:practice:{session.id}", session_key=session_key, operation="practice_turn",
                )
                conv_commit = {"system_prompt": sys_p, "user_content": pending_user, "assistant_raw": raw, "workspace_snapshot": ws_snap, "reset_conversation": reset_c}
            else:
                hist = [f"{'INTERVIEWER' if t.get('role') == 'interviewer' else 'CANDIDATE'}: {t.get('text', '')}" for t in recent_turns[-24:] if t.get("role") in ("interviewer", "candidate")]
                ws_block = _format_workspace_block(
                    workspace_context, diagram_hdr="LIVE SYSTEM DESIGN DIAGRAM STATE", notes_hdr="LIVE SYSTEM DESIGN NOTES (API / SCHEMA / MATH)",
                    code_hdr="LIVE CODING WORKSPACE ({lang})", test_hdr="LATEST TEST RUN OUTPUT", code_fenced=True,
                )
                next_q_block = (
                    f"Next planned question (ONLY introduce if should_advance=true): {next_question.get('prompt')}" if next_question
                    else f"This is the FINAL question of the interview. If should_advance=true, wrap up warmly and invite them to view their {rubric.debrief_name}."
                )
                focus = _s(current_question, "carl_focus")[:1000] or format_bounded_list(reqs, max_items=8, max_item_chars=200, max_total_chars=1000)
                b_dives = format_bounded_list(dives, max_items=8, max_item_chars=240, max_total_chars=1600)
                b_fups = format_bounded_list(fups, max_items=8, max_item_chars=240, max_total_chars=1600)
                pacing = (
                    f"(system design: keep should_advance=false while clarifying requirements, sketching the baseline architecture, or exploring deep dives; advance only after requirements, baseline design, and 2-3 concrete bottlenecks/failure modes are covered OR after {max_fups} turns)."
                    if interview_type == "system_design"
                    else f"(advance once you've asked {max_fups} follow-ups OR they've already given strong complete signal)."
                )
                stable = (
                    f"Current Question: {str(current_question.get('prompt') or '')[:2000]}\n{rubric.focus_label}: {focus}\n"
                    + (f"Deep-dive bottlenecks & failure modes to probe: {b_dives}\n" if b_dives else "")
                    + f"Suggested follow-up angles: {b_fups or '[]'}\n{next_q_block}\n\nRecent conversation:\n" + ("\n".join(hist) if hist else "(Opening turn)")
                )
                raw = await self._complete_text(
                    model=self.config.fast_model,
                    system=render_prompt(
                        "practice_interviewer_reply", interview_type_label=interview_type.replace("_", " "), role_title=role_title,
                        target_level=target_level, tone_instruction=practice_tone_instruction(coach_style),
                        **practice_reply_rubric_args(rubric.grader, rubric.signal_keys, coached=rubric.coached),
                    ),
                    user=stable + f"\n\nFollow-ups already asked on this question: {follow_up_count} {pacing}{ws_block}\n\nCandidate's latest answer:\n{candidate_answer}",
                    temperature=0.4, max_tokens=480, timeout=30.0, expect_json=True, cache_prefix_len=len(stable), cache_key=cache_key, operation="practice_turn",
                )
            parsed = _extract_json_object(raw)
            if not (reply := _s(parsed, "interviewer_reply")):
                if session_key:
                    await self.close_session_worker(session_key)
                return {**_fallback(), "fallback_reason": built_in_reason(self.config, None)}
            raw_adv = parsed.get("should_advance", False)
            should_adv = raw_adv if isinstance(raw_adv, bool) else (raw_adv.strip().lower() in ("true", "1", "yes") if isinstance(raw_adv, str) else False)
            moved_by_limit = follow_up_count >= max_fups and not should_adv
            if moved_by_limit:
                should_adv = True
                reply = "Let's leave that one there and move on." if next_question is not None else "Let's stop there for today. Whenever you're ready, click End & Debrief to review your coaching report."
            merged_carl = _merge_signals(rubric, parsed.get("carl_signals"), h_carl, existing=existing_carl)
            n_raw = parsed.get("coach_nudge") if isinstance(parsed.get("coach_nudge"), dict) else {}
            n_msg = _s(n_raw, "message")
            nudge = {"tone": "encourage" if n_raw.get("tone") == "encourage" else "tip", "message": n_msg} if n_msg else build_heuristic_nudge(merged_carl, interview_type, rubric, candidate_answer)
            out: dict[str, Any] = {"interviewer_reply": reply, "should_advance": should_adv, "carl_signals": merged_carl, "coach_nudge": nudge, "reply_replaced": moved_by_limit}
            if conv_commit is not None:
                out["_conversation_commit"] = conv_commit
            return out
        except Exception as exc:
            logger.warning("LLM generate_practice_interviewer_reply failed (%s); using fallback", type(exc).__name__)
            if session_key:
                await self.close_session_worker(session_key)
            return {**_fallback(), "fallback_reason": built_in_reason(self.config, exc)}

    async def generate_practice_hint(
        self, *, interview_type: str, target_level: str, current_question: dict[str, Any],
        recent_turns: list[dict[str, Any]], workspace_context: dict[str, Any] | None = None,
        rubric: Rubric | None = None, fallback_reasons: list[str] | None = None,
    ) -> str:
        rubric = _default_rubric(interview_type, rubric)
        if interview_type == "system_design":
            reqs = current_question.get("core_requirements") or []
            fallback = f"Sketch the core request flow first (Client → API → Storage), then pick one key requirement to nail in detail{': ' + reqs[0] if reqs else ''}."
        elif interview_type == "coding":
            fallback = "Start with a clear brute-force or invariant statement, verify it on a tiny example, and then ask what data structure eliminates the repeated work."
        else:
            fallback = rubric.offline_hint.format(focus=current_question.get("carl_focus") or "your own decisions & measurable impact")
        if not self.config.is_configured:
            return fallback
        kept, used = [], 0
        for line in reversed([f"{t.get('role', '').upper()}: {t.get('text', '')}" for t in recent_turns[-5:] if t.get("role") in ("interviewer", "candidate")]):
            clipped = line[:_HINT_HISTORY_MAX_CHARS] if not kept and len(line) > _HINT_HISTORY_MAX_CHARS else line
            if kept and used + len(clipped) + 1 > _HINT_HISTORY_MAX_CHARS:
                break
            kept.append(clipped)
            used += len(clipped) + 1
        ws_note = _format_workspace_block(
            workspace_context, diagram_hdr="Current diagram", notes_hdr="Current design notes (API / schema / math)",
            code_hdr="Current code", limits=(1500, 1500, 1500, 0), trailing_nl=False,
        )
        usr_p = f"Format: {interview_type} ({target_level})\nQuestion: {current_question.get('prompt')}\nFocus: {current_question.get('carl_focus') or ', '.join(current_question.get('core_requirements') or [])}\nRecent exchange:\n{'\n'.join(reversed(kept))}{ws_note}"
        try:
            txt = (await self._complete_text(
                model=self.config.fast_model,
                system=render_prompt("practice_hint", behavioral_nudge=practice_hint_behavioral_nudge(rubric.grader, coached=rubric.coached)),
                user=usr_p, temperature=0.4, max_tokens=160, timeout=20.0, expect_json=False, use_warm_spare=True, operation="practice_hint",
            )).strip()
            if not txt and fallback_reasons is not None:
                fallback_reasons.append(built_in_reason(self.config, None))
            return txt or fallback
        except Exception as exc:
            if fallback_reasons is not None:
                fallback_reasons.append(built_in_reason(self.config, exc))
            return fallback

    async def generate_practice_debrief(
        self, *, role_title: str, company: str, interview_type: str, target_level: str,
        questions: list[dict[str, Any]], turns: list[dict[str, Any]],
        workspace_context: dict[str, Any] | None = None, rubric: Rubric | None = None,
    ) -> dict[str, Any]:
        rubric = _default_rubric(interview_type, rubric)
        q_reviews_fb, earned, weakest_q, weakest_dim, any_coach = [], [], None, rubric.drill_order[0], False
        for q in questions:
            q_turns = [t for t in turns if t.get("question_id") == q.get("id") and t.get("role") == "candidate"]
            if not q_turns:
                continue
            carl = dict(q.get("carl_signals") or {"context": "partial", "action": "partial", "result": "missing", "learning": "missing"})
            focus_dim = rubric.drill_slot(carl)
            focus_lbl = rubric.signal(focus_dim).label if rubric.coached else "main point"
            if weakest_q is None or carl.get(focus_dim) == "missing":
                weakest_q, weakest_dim = q, focus_dim
            q_title = q.get("title") or q.get("competency") or "Practice Question"
            words = sum(len(str(t.get("text") or "").split()) for t in q_turns)
            landed = [s.label for s in rubric.signals if rubric.coached and carl.get(s.slot) == "strong"]
            touched = [s.label for s in rubric.signals if rubric.coached and carl.get(s.slot) == "partial"]
            if landed:
                strength = f"Your {_join_labels(landed)} came through clearly."
                earned.append(f"{_join_labels(landed)} came through clearly in “{q_title}”.")
            elif touched:
                strength = f"You touched on {_join_labels(touched)}, which gives you something to build on."
            else:
                strength = "You gave this a full answer in your own words." if (not rubric.coached and words >= 40) else ""
            answered = bool(landed or touched or words >= 40)
            any_coach = any_coach or answered
            q_reviews_fb.append({
                "question_id": q.get("id"), "title": q_title, "prompt": q.get("prompt") or "", "carl": carl,
                "strength": strength, "carl_reframe": rubric.reframe_tip,
                "coaching_tip": f"Next pass, spend 15 extra seconds sharpening your {focus_lbl} so a hiring panel immediately hears your {target_level} impact." if answered else rubric.nothing_yet,
            })
        weak_lbl = rubric.signal(weakest_dim).label if rubric.coached else "main point"
        dq = weakest_q or (questions[0] if questions else {})
        finish = f"your {rubric.name} finish" if rubric.named_framework else "how you land each answer"
        fb: dict[str, Any] = {
            "overall_encouragement": (
                f"Good rep. Practicing out loud for {role_title} ({target_level}) builds real fluency, and tightening {finish} will make your answers land with more confidence."
                if any_coach else
                "These answers were too short to coach, so there is nothing to score yet. Pick one real example for each question and talk it through for a minute or two; then this debrief will have something to work with."
            ),
            "top_strengths": earned[:3], "carl_primer": rubric.primer, "question_reviews": q_reviews_fb,
            "retry_drill": {
                "question_id": dq.get("id"), "focus": f"Sharpen {weak_lbl} in 45 seconds",
                "prompt": f"In 45 seconds, re-deliver just the {weak_lbl.upper()} portion of your answer to: \"{dq.get('prompt', 'your main story')}\"",
            },
        }
        non_retry = [t for t in turns if not t.get("is_retry")]
        if not self.config.is_configured or not any(t.get("role") == "candidate" for t in non_retry):
            return fb
        answered_ids = {str(t.get("question_id")) for t in non_retry if t.get("role") == "candidate" and t.get("question_id")}
        answered_qs = [q for q in questions if str(q.get("id")) in answered_ids] or questions[:1]
        budget = max(1200, 10_000 // max(1, len(answered_qs)))
        sections = [
            f"### [{qid}] {q.get('title', 'Question')}\n" + _head_tail_excerpt(
                "\n".join(f"{t['role'].upper()}: {t.get('text', '')}" for t in non_retry if str(t.get("question_id") or "") == qid and t.get("role") in ("interviewer", "candidate")),
                budget,
            )
            for q in answered_qs for qid in (str(q.get("id") or ""),)
        ]
        ws_block = _format_workspace_block(
            workspace_context, diagram_hdr="FINAL DIAGRAM", notes_hdr="FINAL DESIGN NOTES (API / SCHEMA / MATH)",
            code_hdr="FINAL CODE", test_hdr="TEST RESULTS", limits=(2000, 2500, 2500, 1000),
        )
        sys_p = render_prompt("practice_debrief", **practice_debrief_rubric_args(rubric.grader, rubric.signal_keys, coached=rubric.coached))
        usr_p = (
            f"Role: {role_title}{f' at {company}' if company else ''} | Target Level: {target_level} | Format: {interview_type}\n"
            f"Answered Questions:\n" + "\n".join(f"- {q.get('id')}: {q.get('title')} — {q.get('prompt')}" for q in answered_qs)
            + "\n\nPer-Question Transcript Excerpts:\n" + "\n\n".join(sections) + ws_block
        )
        try:
            d_model = self.config.calibration_model or self.config.fast_model
            is_high = _is_reasoning_model(d_model) or d_model.lower().endswith((":high", ":xhigh", ":max"))
            max_toks, timeout_s = (3200, 90.0) if is_high else (1800, 60.0)
            raw = await self._complete_text(
                model=d_model, system=sys_p, user=usr_p, temperature=0.35, max_tokens=max_toks,
                timeout=timeout_s, expect_json=True, disable_fast_thinking=False, operation="practice_debrief",
            )
            try:
                parsed = _extract_json_object(raw)
            except json.JSONDecodeError as p_exc:
                trunc = _looks_like_truncated_json(raw, getattr(self, "_last_finish_reason", None))
                logger.warning("LLM generate_practice_debrief malformed JSON (%s; truncated=%s); retrying at temp=0.0", p_exc, trunc)
                parsed = _extract_json_object(await self._complete_text(
                    model=d_model, system=sys_p,
                    user=usr_p + "\n\nIMPORTANT: Your previous response had invalid JSON syntax. Return ONLY one strictly valid raw JSON object matching the schema. Use single quotes inside string values instead of unescaped double quotes.",
                    temperature=0.0, max_tokens=min(4800, max_toks + 1200) if trunc else max_toks,
                    timeout=timeout_s, expect_json=True, disable_fast_thinking=False, operation="practice_debrief_retry",
                ))
            overall, raw_reviews = _s(parsed, "overall_encouragement"), parsed.get("question_reviews")
            if not overall or not isinstance(raw_reviews, list):
                return {**fb, "fallback_reason": built_in_reason(self.config, None)}
            all_ids, ans_map, seen, clean = {str(q.get("id")) for q in questions if q.get("id")}, {str(q.get("id")): q for q in answered_qs if q.get("id")}, set(), []
            for qr in raw_reviews:
                if not isinstance(qr, dict):
                    continue
                qid = _s(qr, "question_id")
                matched = ans_map.get(qid)
                if matched is None and len(answered_qs) == 1 and qid not in all_ids:
                    matched, qid = answered_qs[0], str(answered_qs[0].get("id") or "")
                if matched is None or qid in seen:
                    continue
                seen.add(qid)
                clean.append({
                    "question_id": qid, "title": _s(qr, "title") or str(matched.get("title") or "Practice Question").strip(),
                    "prompt": _s(qr, "prompt") or str(matched.get("prompt") or "").strip(),
                    "carl": _merge_signals(rubric, qr.get("carl"), dict(matched.get("carl_signals") or {})),
                    "strength": _s(qr, "strength"), "coaching_tip": _s(qr, "coaching_tip"), "carl_reframe": _s(qr, "carl_reframe"),
                })
            if not clean:
                return {**fb, "fallback_reason": built_in_reason(self.config, None)}
            strengths = [str(s).strip() for s in parsed["top_strengths"] if isinstance(s, str) and s.strip()][:5] if isinstance(parsed.get("top_strengths"), list) else list(fb["top_strengths"])
            rd = parsed.get("retry_drill") if isinstance(parsed.get("retry_drill"), dict) else {}
            d_qid, d_prompt = _s(rd, "question_id"), _s(rd, "prompt")
            drill = {"question_id": d_qid, "focus": _s(rd, "focus", "Sharpen clarity in 45 seconds"), "prompt": d_prompt} if (d_prompt and d_qid in ans_map) else dict(fb["retry_drill"])
            return {"overall_encouragement": overall, "top_strengths": strengths, "carl_primer": _s(parsed, "carl_primer", fb["carl_primer"]), "question_reviews": clean, "retry_drill": drill}
        except Exception as exc:
            logger.warning("LLM generate_practice_debrief failed (%s); using heuristic debrief", exc)
            return {**fb, "fallback_reason": built_in_reason(self.config, exc)}

    async def evaluate_practice_retry(
        self, *, role_title: str, target_level: str, drill_focus: str, drill_prompt: str,
        original_answer: str, retry_answer: str, rubric: Rubric = CARL,
    ) -> dict[str, Any]:
        from .practice import estimate_carl_heuristic

        cb, ca = estimate_carl_heuristic(original_answer, rubric=rubric), estimate_carl_heuristic(retry_answer, rubric=rubric)
        sig_w = f"{rubric.name} signal" if rubric.named_framework else "signal"
        improved = [rubric.signal(d).label for d in SIGNAL_SLOTS if rubric.coached and _SIGNAL_RANK[ca[d]] > _SIGNAL_RANK[cb[d]]]
        missing = [rubric.signal(d).label for d in rubric.drill_order if rubric.coached and ca[d] != "strong"]
        if improved:
            enc_fb = f"Great rep — you clearly leveled up {', '.join(improved)} in this 45-second pass!"
            imp_fb = f"Compared to your first answer, {', '.join(improved)} moved up in {sig_w} and reads much tighter for a panel."
        elif sum(_SIGNAL_RANK[v] for v in ca.values()) >= 6:
            enc_fb, imp_fb = f"Strong, crisp delivery — you kept your {sig_w} intact in a tight 45-second window!", "You maintained clear ownership and measurable impact while keeping the pacing focused."
        else:
            enc_fb, imp_fb = "Good effort getting another rep in — let's sharpen one concrete detail on the next pass.", "The retry stayed close to your original coverage; adding one more concrete detail will create a bigger before → after jump."
        pol_fb = f"For one final polish, add a crisp sentence strengthening {missing[0]}." if missing else "Lock this phrasing in — it's clear, specific, and tight."
        fb = {"encouragement": enc_fb, "what_improved": imp_fb, "one_more_polish": pol_fb, "carl_after": ca}
        if not self.config.is_configured:
            return fb
        try:
            parsed = _extract_json_object(await self._complete_text(
                model=self.config.fast_model,
                system=render_prompt("practice_retry_eval", signal_schema=practice_signal_schema(rubric.signal_keys, coached=rubric.coached)),
                user=f"Role: {role_title} ({target_level})\nRetry Drill Focus: {drill_focus}\nDrill Prompt: {drill_prompt}\n\nOriginal Answer:\n{original_answer[:2500]}\n\n45-Second Retry Answer:\n{retry_answer[:2500]}",
                temperature=0.35, max_tokens=380, timeout=25.0, expect_json=True, operation="practice_retry",
            ))
            if not (enc := _s(parsed, "encouragement")):
                return {**fb, "fallback_reason": built_in_reason(self.config, None)}
            return {
                "encouragement": enc, "what_improved": _s(parsed, "what_improved", imp_fb),
                "one_more_polish": _s(parsed, "one_more_polish", pol_fb), "carl_after": _merge_signals(rubric, parsed.get("carl_after"), ca),
            }
        except Exception as exc:
            logger.warning("LLM evaluate_practice_retry failed (%s); using fallback", exc)
            return {**fb, "fallback_reason": built_in_reason(self.config, exc)}


_probe_guidance_for = probe_guidance_for
_calibration_rubric_for = calibration_rubric_for


def _join_labels(labels: list[str]) -> str:
    return " and ".join(labels) if len(labels) <= 2 else f"{', '.join(labels[:-1])} and {labels[-1]}"


def _extract_json_object(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"\s*```$", "", re.sub(r"^```(?:json)?\s*", "", THINK_BLOCK_RE.sub("", raw).strip(), flags=re.I))
    if (start := cleaned.find("{")) == -1:
        return json.loads(cleaned)
    with suppress(json.JSONDecodeError):
        obj, _ = json.JSONDecoder().raw_decode(cleaned, start)
        if isinstance(obj, dict):
            return obj
    end = cleaned.rfind("}")
    return json.loads(cleaned[start : end + 1] if end > start else cleaned)


def built_in_reason(cfg: LLMRuntimeConfig, exc: Exception | None) -> str:
    if exc is None or isinstance(exc, (json.JSONDecodeError, KeyError, TypeError, ValueError)):
        return UNUSABLE_MODEL_REPLY
    return f"Your AI did not respond. {_friendly_connection_hint(cfg, str(exc))}"


def _friendly_connection_hint(cfg: LLMRuntimeConfig, err_msg: str) -> str:
    low = err_msg.lower()
    if cfg.cli_backend:
        return f"Make sure `{cfg.cli_backend}` is signed in on your Mac (try running it once in Terminal)."
    if any(k in low for k in ("401", "unauthorized", "invalid api key", "authentication")):
        return "oMLX requires an API key — paste your oMLX API key (or set OMLX_API_KEY) in Settings." if cfg.provider == "omlx" else "Double-check that your API key is copied completely and has not expired."
    if "404" in low or ("model" in low and "not found" in low):
        return f"Model `{cfg.fast_model}` was not found by this provider — check the model name in Advanced settings."
    if any(k in low for k in ("429", "quota", "rate limit")):
        return "Provider returned a rate limit or quota error — verify billing/free-tier quota."
    if cfg.provider in LOCAL_HTTP_PROVIDERS or "connection" in low or "refused" in low:
        return {
            "omlx": "oMLX does not appear to be running. Open the oMLX menu-bar app (or run `omlx serve`) and load a model first.",
            "ollama": "Ollama does not appear to be running. Open Ollama (or run `ollama serve`) and pull a model first.",
            "lmstudio": "LM Studio local server is not reachable on port 1234. Start the Local Server in LM Studio first.",
        }.get(cfg.provider, "Could not reach the endpoint URL. Check your internet connection or Base URL.")
    return "Check your credentials, model name, and network connection."


def get_system_memory_gb() -> int | None:
    with suppress(ValueError, OSError, AttributeError):
        pages, page_size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return max(1, round((pages * page_size) / (1024**3)))
    return None


def _parse_port(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and 1 <= val <= 65535:
        return val
    return int(val) if isinstance(val, str) and val.isdigit() and 1 <= int(val) <= 65535 else None


def _resolve_omlx_probe_target() -> tuple[int, str]:
    port, api_key = 8000, os.getenv("OMLX_API_KEY", "").strip()
    settings_path = Path.home() / ".omlx" / "settings.json"
    if settings_path.is_file():
        with suppress(Exception):
            raw = json.loads(settings_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cand = raw.get("port") if raw.get("port") is not None else (raw["server"].get("port") if isinstance(raw.get("server"), dict) else None)
                if (p := _parse_port(cand)) is not None:
                    port = p
                if not api_key:
                    ck = raw.get("api_key") if raw.get("api_key") is not None else (raw["auth"].get("api_key") if isinstance(raw.get("auth"), dict) else None)
                    if isinstance(ck, str) and ck.strip():
                        api_key = ck.strip()
    if (env_p := _parse_port(os.getenv("OMLX_PORT", "").strip())) is not None:
        port = env_p
    return port, api_key


async def _probe_omlx(timeout: float = 0.6) -> dict[str, Any]:
    port, api_key = _resolve_omlx_probe_target()
    base_url, headers = f"http://localhost:{port}/v1", ({"Authorization": f"Bearer {api_key}"} if api_key else {})
    with suppress(Exception):
        async with httpx.AsyncClient(timeout=timeout) as http:
            resp = await http.get(f"http://127.0.0.1:{port}/v1/models", headers=headers)
            if resp.status_code == 200 and isinstance(data := resp.json(), dict) and isinstance(data.get("data"), list):
                return {"running": True, "models": [_s(m, "id") for m in data["data"] if isinstance(m, dict) and m.get("id")], "base_url": base_url, "auth_required": False}
            if resp.status_code in (401, 403) and ((Path.home() / ".omlx").exists() or shutil.which("omlx") is not None or Path("/Applications/oMLX.app").exists()):
                return {"running": True, "models": [], "base_url": base_url, "auth_required": True}
    return {"running": False, "models": [], "base_url": base_url, "auth_required": False}


async def _probe_local_http_models(url: str, list_key: str, item_key: str, timeout: float = 0.6) -> dict[str, Any]:
    with suppress(Exception):
        async with httpx.AsyncClient(timeout=timeout) as http:
            resp = await http.get(url)
            if resp.status_code == 200:
                return {"running": True, "models": [_s(m, item_key) for m in (resp.json().get(list_key) or []) if isinstance(m, dict) and m.get(item_key)]}
    return {"running": False, "models": []}


async def discover_available_providers() -> dict[str, Any]:
    detected_clis = [
        {"provider": pid, "cli_bin": cli_bin, "label": p["label"], "badge": p.get("badge", "Detected"), "hint": p.get("hint", ""), "base_url": p["base_url"], "fast_model": p["fast_model"], "calibration_model": p["calibration_model"]}
        for pid, p in LLM_PRESETS.items()
        if p.get("category") == "cli" and (cli_bin := str(p.get("cli_bin") or "")) and shutil.which(cli_bin)
    ]
    omlx_i, ollama_i, lms_i = await asyncio.gather(
        _probe_omlx(),
        _probe_local_http_models("http://127.0.0.1:11434/api/tags", "models", "name"),
        _probe_local_http_models("http://127.0.0.1:1234/v1/models", "data", "id"),
    )
    return {
        "detected_clis": detected_clis,
        "local_servers": {"omlx": omlx_i, "ollama": ollama_i, "lmstudio": lms_i},
        "env_keys_present": [prov for prov, env_name in PROVIDER_ENV_KEYS.items() if os.getenv(env_name, "").strip()],
        "system_memory_gb": get_system_memory_gb(),
    }
