#!/usr/bin/env python3
"""Headless Chrome CDP verification CLI for Mockery (`uat`, `explore`, `snapshots`)."""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import websockets

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mockery.models import InterviewSession, QAGroup, SessionConfig, Utterance
from mockery.practice import PracticeConfig, PracticeQuestionItem, PracticeSession, PracticeSessionStore, PracticeTurn
from mockery.profiles import CandidateProfileStore
from mockery.redactor import RampartRedactor
from mockery.storage import SessionStore

CHROME_CANDIDATES = ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/Applications/Chromium.app/Contents/MacOS/Chromium")

_DEMO_ROLE, _DEMO_COMPANY = "Staff Backend Engineer — Core Payments Ledger", "Pied Piper"
_CODING_JS = (
    "class TTLLRUCache {\n  constructor(capacity) {\n    this.capacity = Math.max(0, capacity);\n    this.entries = new Map();\n  }\n"
    "  get(key, nowMs) {\n    const entry = this.entries.get(key);\n    if (!entry || entry.expiresAt <= nowMs) { this.entries.delete(key); return null; }\n    this.entries.delete(key); this.entries.set(key, entry);\n    return entry.value;\n  }\n"
    "  put(key, value, ttlMs, nowMs) {\n    if (this.capacity === 0 || ttlMs <= 0) return;\n    if (this.entries.has(key)) this.entries.delete(key);\n    else if (this.entries.size >= this.capacity) this.entries.delete(this.entries.keys().next().value);\n    this.entries.set(key, { value, expiresAt: nowMs + ttlMs });\n  }\n}\n"
)
_CODING_TESTS_JS = (
    "const assert = (c, m) => { if (!c) throw new Error(m || 'Assertion failed'); };\n"
    "const c = new TTLLRUCache(2);\nc.put('a', 1, 100, 0);\nc.put('b', 2, 500, 10);\n"
    "assert(c.get('a', 50) === 1, 'a alive');\nassert(c.get('a', 100) === null, 'a expired');\nconsole.log('2/2 assertions passed');\n"
)
_CODING_PY = "class TTLLRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = capacity\n"


def find_chrome() -> str:
    env_bin = os.environ.get("MOCKERY_CHROME_BIN")
    for cand in ([env_bin] if env_bin else []) + list(CHROME_CANDIDATES):
        if Path(cand).exists():
            return cand
    if found := shutil.which("google-chrome") or shutil.which("chromium"):
        return found
    raise RuntimeError("Google Chrome / Chromium not found. Set MOCKERY_CHROME_BIN to override.")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def seed_demo_data_dir(data_dir: Path, *, offline_llm: bool = True) -> None:
    """Populate an isolated temporary data dir with strictly synthetic demo sessions."""
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    env_lines = ["LLM_PROVIDER=openai_compat", "LLM_BASE_URL=http://127.0.0.1:1/v1", "LLM_API_KEY=test-offline-key", "LLM_FAST_MODEL=offline-model", "LLM_CALIBRATION_MODEL=offline-model"] if offline_llm else ["LLM_PROVIDER=agy", "LLM_BASE_URL=cli://agy", "LLM_FAST_MODEL=gemini-4-hydrogen:low", "LLM_CALIBRATION_MODEL=gemini-4-hydrogen:high"]
    (data_dir / ".env.local").write_text("\n".join([*env_lines, "PARAKEET_MODEL=mlx-community/parakeet-tdt-0.6b-v2", ""]), encoding="utf-8")

    # 1. Synthetic Candidate Profile (fictional Jordan Vance / FinScale Payments)
    profile_store = CandidateProfileStore(data_dir / "profiles", RampartRedactor())
    profile_store.set_resume(filename="Jordan_Vance_Resume.pdf", raw_text=(
        "Jordan Vance\nSan Francisco, CA | jordan.vance@finscale.io | (415) 555-0194 | https://github.com/jordanvance\n\n"
        "EXPERIENCE\nStaff Backend Engineer, FinScale Payments (2022–Present)\n"
        "- Architected a multi-region double-entry ledger handling 48,000 TPS at 99.995% availability.\n"
        "- Led zero-downtime migration from monolithic Postgres settlement tables to sharded Spanner partitions.\n"
        "- Built deterministic idempotency-key replay middleware adopted by 14 product teams.\n"
    ))
    profile_store.add_job_listing(
        title=_DEMO_ROLE, company=_DEMO_COMPANY, target_level="L6",
        url="https://piedpiper.com/jobs/listing/staff-backend-engineer-core-payments/6102488",
        text="Pied Piper is looking for a Staff Backend Engineer (L6) to join Core Payments Ledger.\nOwn multi-region double-entry ledger reliability, idempotency, and sub-30ms p99 authorization.",
    )

    practice_store, now_ms = PracticeSessionStore(data_dir / "practice"), int(time.time() * 1000)
    strong = {"context": "strong", "action": "strong", "result": "strong", "learning": "strong"}
    partial = {"context": "strong", "action": "strong", "result": "partial", "learning": "missing"}

    def cfg(itype: str, source: str, count: int) -> PracticeConfig:
        return PracticeConfig(interview_type=itype, question_source=source, target_level="L6", coach_style="supportive", live_coach_nudges=True, voice_enabled=True, question_count=count)
    def q(qid: str, bid: str, source: str, cat: str, title: str, comp: str, prompt: str, **kw: Any) -> PracticeQuestionItem:
        return PracticeQuestionItem(id=qid, bank_question_id=bid, source=source, category=cat, title=title, competency=comp, prompt=prompt, **kw)
    def t(tid: str, role: str, qid: str, text: str, ago_s: int, carl: dict[str, str] | None = None) -> PracticeTurn:
        return PracticeTurn(id=tid, role=role, question_id=qid, text=text, timestamp_ms=now_ms - ago_s * 1000, carl_signals=carl)
    def save_p(sid: str, created: str, c: PracticeConfig, phase: str, idx: int, qs: list[PracticeQuestionItem], turns: list[PracticeTurn], **kw: Any) -> None:
        practice_store.save(PracticeSession(id=sid, created_at_iso=created, role_title=_DEMO_ROLE, company=_DEMO_COMPANY, config=c, phase=phase, current_question_index=idx, questions=qs, turns=turns, **kw))
        time.sleep(0.02)

    # 2a. Completed Debrief + Retry Drill
    save_p(
        "prac_debrief_retry", "2026-11-20T18:30:00+00:00", cfg("behavioral", "mixed", 2), "completed", 1,
        [q("pq_d1", "beh_own_01", "tailored", "behavioral", "Zero-Downtime Ledger Sharding", "Ownership & 0-to-1", "Tell me about a time you drove a high-risk infrastructure migration from 0 to 1 without disrupting live customer traffic.", status="completed", follow_up_count=1, carl_signals=strong),
         q("pq_d2", "beh_conf_02", "bank", "behavioral", "Pushing Back on an Aggressive Launch Date", "Conflict & Pushback", "Tell me about a time you pushed back on a product requirement or aggressive deadline.", status="completed", follow_up_count=1, carl_signals=partial)],
        [t("pt_d1", "interviewer", "pq_d1", "Tell me about a time you drove a high-risk infrastructure migration without disrupting live traffic.", 86400),
         t("pt_d2", "candidate", "pq_d1", "I built a dual-write shadow verifier and migrated cohorts with zero downtime, cutting p99 latency from 184 ms to 29 ms.", 86350, strong),
         t("pt_d3", "interviewer", "pq_d2", "Tell me about a time you pushed back on an aggressive launch date.", 86200),
         t("pt_d4", "candidate", "pq_d2", "I proposed a capped-tier rollout so we could land idempotency guards before full Black Friday volume.", 86120, partial)],
        debrief={
            "overall_encouragement": "Strong Staff-level composure and crisp technical ownership.",
            "carl_primer": "Context sets stakes · Action shows leverage · Result anchors impact · Learning shows growth.",
            "top_strengths": ["Led with concrete latency and reliability stakes.", "Paired pushback with a pragmatic phased-rollout alternative."],
            "question_reviews": [
                {"question_id": "pq_d1", "title": "Zero-Downtime Ledger Sharding", "prompt": "Tell me about a high-risk infrastructure migration.", "carl": strong, "strength": "Immediate clarity on blast radius and dual-write shadow verification.", "coaching_tip": "Note how partner teams aligned on freeze windows.", "carl_reframe": ""},
                {"question_id": "pq_d2", "title": "Pushing Back on an Aggressive Launch Date", "prompt": "Tell me about pushing back on an aggressive launch date.", "carl": partial, "strength": "Constructive phased rollout proposal.", "coaching_tip": "Quantify prevented exposure and add one process takeaway.", "carl_reframe": "Cite $1.4M modeled exposure, $42M clean volume, and the new kickoff checklist."},
            ],
            "retry_drill": {"question_id": "pq_d2", "focus": "Quantify risk saved & add an org-level Learning", "prompt": "Re-deliver the final 45 seconds naming the risk prevented, weekend outcome, and process change."},
        },
        retry_history=[],
    )

    # 2b. Active Coding Studio Session
    save_p(
        "prac_code_active", "2026-11-21T14:15:00+00:00", cfg("coding", "bank_only", 2), "active", 0,
        [q("pq_c1", "code_ttl_lru_01", "bank", "coding", "LRU Cache with Per-Key TTL", "Data Structures & Systems", "Implement TTLLRUCache(capacity) with get(key, now_ms) and put(key, value, ttl_ms, now_ms).", starter_code={"javascript": _CODING_JS, "python": _CODING_PY}, tests={"javascript": _CODING_TESTS_JS, "python": "print('ALL TESTS PASSED')\n"}, status="active", follow_up_count=1, carl_signals=partial),
         q("pq_c2", "code_rate_01", "bank", "coding", "Sliding-Window Rate Limiter", "Practical Systems", "Implement RateLimiter(limit, window_ms) with allow(user_id, now_ms) -> bool.", status="pending")],
        [t("pt_c1", "interviewer", "pq_c1", "Implement TTLLRUCache(capacity) with O(1) average get and put.", 7200),
         t("pt_c2", "candidate", "pq_c1", "I'm using JavaScript's Map for O(1) LRU recency updates with lazy TTL checks.", 7140, partial)],
        workspace_context={"language": "javascript", "code": _CODING_JS, "code_by_lang": {"javascript": _CODING_JS, "python": _CODING_PY, "pseudocode": "// Map + min-heap for earliest expiry\n"}, "tests_by_lang": {"javascript": _CODING_TESTS_JS, "python": "print('ALL TESTS PASSED')\n"}, "test_output": "[PASSED] JavaScript (2 ms)\n\nSTDOUT:\n2/2 assertions passed"},
    )

    # 2c. Active System Design Session with Whiteboard Graph
    sd_nodes = (("n_cli", "client", "Merchant SDKs", "48k TPS · TLS 1.3", 24, 156), ("n_gw", "gateway", "Global API Gateway", "Auth · Idempotency", 216, 156), ("n_svc", "service", "Ledger Core API", "Double-entry validator", 420, 156), ("n_db", "database", "Spanner Ledger DB", "TrueTime · Sharded", 636, 96), ("n_mq", "queue", "Settlement Stream", "Kafka · Exactly-once", 636, 240))
    sd_edges = (("e1", "n_cli", "n_gw", "HTTPS"), ("e2", "n_gw", "n_svc", "gRPC"), ("e3", "n_svc", "n_db", "ACID commit"), ("e4", "n_svc", "n_mq", "Outbox event"))
    sd_graph = {
        "version": 1,
        "nodes": [{"id": nid, "type": nt, "label": lbl, "note": note, "x": x, "y": y} for nid, nt, lbl, note, x, y in sd_nodes],
        "edges": [{"id": eid, "from": src, "to": dst, "label": lbl} for eid, src, dst, lbl in sd_edges],
    }
    save_p(
        "prac_sd_active", "2026-11-21T15:40:00+00:00", cfg("system_design", "mixed", 2), "active", 0,
        [q("pq_sd1", "sd_ratelimit_01", "tailored", "system_design", "Global Payments Gateway & Double-Entry Ledger", "Distributed Systems & API Platform", "Design a multi-region API gateway and double-entry payments ledger capable of 50,000 TPS.", core_requirements=["Sub-5ms gateway overhead with per-merchant rate limiting", "Strict double-entry balance invariants with idempotent retries", "Transactional outbox to Kafka for zero-loss reconciliation"], status="active", follow_up_count=1, carl_signals=partial),
         q("pq_sd2", "sd_rbac_01", "bank", "system_design", "Multi-Tenant Identity & Permissions", "Enterprise Foundations", "Design a fine-grained authorization service (<10ms p99).", status="pending")],
        [t("pt_sd1", "interviewer", "pq_sd1", "Sketch your core data path on the whiteboard and walk me through idempotency.", 3600),
         t("pt_sd2", "candidate", "pq_sd1", "Every mutation carries an Idempotency-Key committed atomically with double-entry rows and an outbox record.", 3520, partial)],
        workspace_context={"diagram_graph": sd_graph, "diagram_summary": "Merchant SDKs -> Global API Gateway -> Ledger Core API -> Spanner Ledger DB & Settlement Stream", "checked_requirements": ["Sub-5ms gateway overhead with per-merchant rate limiting"]},
    )

    # 2d. Active Behavioral Session
    save_p(
        "prac_beh_active", "2026-11-21T16:50:00+00:00", cfg("behavioral", "mixed", 3), "active", 1,
        [q("pq_b1", "beh_own_01", "tailored", "behavioral", "Idempotency Replay Middleware", "Ownership & 0-to-1", "Tell me about an ambiguous reliability gap you took from 0 to 1.", status="completed", follow_up_count=1, carl_signals=strong),
         q("pq_b2", "beh_inf_01", "bank", "behavioral", "Cross-Team Technical Alignment", "Influence Without Authority", "Tell me about a time you drove cross-team alignment when partner teams had competing priorities.", status="active", follow_up_count=1, carl_signals=partial),
         q("pq_b3", "beh_fail_01", "bank", "behavioral", "Production Incident & Recovery", "Failure & Recovery", "Walk me through a meaningful technical mistake you owned.", status="pending")],
        [t("pt_b1", "interviewer", "pq_b2", "Tell me about a time you had to drive cross-team alignment on a technical direction.", 600),
         t("pt_b2", "candidate", "pq_b2", "I audited three teams' retry handlers and built a 2-day drop-in adapter so all three adopted deterministic idempotency.", 520, partial)],
    )

    # 3. Past Copilot Session
    SessionStore(data_dir / "sessions").save(
        InterviewSession(
            id="20261119_143000_fin1", created_at_iso="2026-11-19T14:30:00-0800",
            config=SessionConfig(role_title="Senior Backend Engineer (L5)", interview_type="system_design", mode="remote_meet"),
            utterances=[Utterance(id="utt_1", speaker="interviewer", text="Let's design a webhook delivery service with retries and dead-letter queues.", start_ms=0, end_ms=4200),
                        Utterance(id="utt_2", speaker="candidate", text="I'd separate ingestion from delivery workers using partitioned queues and exponential backoff.", start_ms=4800, end_ms=11800)],
            qa_groups=[QAGroup(id="qa_1", index=1, card_kind="phase", title="Webhook Ingestion & Retry Queue", main_question="Design a webhook delivery service with retries and dead-letter queues.", utterance_ids=["utt_1", "utt_2"], started_ms=0, updated_ms=11800)],
            calibration_markdown="## Summary\nSolid queueing and backoff instincts.",
        )
    )


class CDPClient:
    def __init__(self, ws_url: str, screenshot_dir: Path | None = None) -> None:
        self.ws_url, self.screenshot_dir, self._id, self.ws = ws_url, screenshot_dir, 0, None
        self.console_errors: list[str] = []
        self.exceptions: list[str] = []
        self.http_errors: list[dict[str, Any]] = []
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._reader_task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> CDPClient:
        self.ws = await websockets.connect(self.ws_url, max_size=50 * 1024 * 1024)
        self._reader_task = asyncio.create_task(self._read_loop())
        for domain in ("Page", "Runtime", "Log", "Network"):
            await self.send(f"{domain}.enable")
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._reader_task:
            self._reader_task.cancel()
        if self.ws:
            await self.ws.close()

    async def _read_loop(self) -> None:
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if "id" in msg:
                    if (fut := self._pending.pop(msg["id"], None)) and not fut.done():
                        fut.set_result(msg)
                    continue
                method, params = msg.get("method", ""), msg.get("params") or {}
                if method == "Runtime.exceptionThrown":
                    d = params.get("exceptionDetails") or {}
                    self.exceptions.append(str((d.get("exception") or {}).get("description") or d.get("text") or d))
                elif method == "Runtime.consoleAPICalled" and params.get("type") == "error":
                    self.console_errors.append(" ".join(str(a.get("value") or a.get("description") or "") for a in (params.get("args") or [])).strip())
                elif method == "Network.responseReceived" and int((resp := params.get("response") or {}).get("status") or 0) >= 400:
                    self.http_errors.append({"status": int(resp["status"]), "url": str(resp.get("url") or "")})
        except asyncio.CancelledError:
            pass

    async def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._id += 1
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[self._id] = fut
        await self.ws.send(json.dumps({"id": self._id, "method": method, "params": params or {}}))
        res = await asyncio.wait_for(fut, timeout=20.0)
        if "error" in res:
            raise RuntimeError(f"CDP {method} error: {res['error']}")
        return res.get("result") or {}

    async def eval(self, expr: str, wait: float = 0.0) -> Any:
        res = await self.send("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
        if res.get("exceptionDetails"):
            raise RuntimeError(f"JS eval error: {res['exceptionDetails']}")
        if wait:
            await asyncio.sleep(wait)
        return (res.get("result") or {}).get("value")

    async def set_viewport(self, w: int, h: int, dpr: float = 2.0, wait: float = 0.0) -> None:
        await self.send("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": dpr, "mobile": False})
        if wait:
            await asyncio.sleep(wait)

    async def screenshot(self, filename: str) -> Path | None:
        if self.screenshot_dir is None:
            return None
        out = self.screenshot_dir / filename
        out.write_bytes(base64.b64decode((await self.send("Page.captureScreenshot", {"format": "png"}))["data"]))
        return out

    async def navigate(self, url: str, wait: float = 0.9) -> None:
        await self.send("Page.navigate", {"url": url})
        await asyncio.sleep(wait)

    async def press_key(self, key: str, code: str = "", modifiers: int = 0, wait: float = 0.0) -> None:
        params: dict[str, Any] = {"key": key, "modifiers": modifiers, **({"code": code} if code else {})}
        for ev_type in ("keyDown", "keyUp"):
            await self.send("Input.dispatchKeyEvent", {"type": ev_type, **params})
        if wait:
            await asyncio.sleep(wait)

    async def click(self, selector: str, wait: float = 0.0) -> None:
        await self.eval(f"document.querySelector({json.dumps(selector)})?.click()", wait)

    async def set_theme(self, theme: str, wait: float = 0.0) -> None:
        await self.eval(f"document.documentElement.setAttribute('data-theme', {json.dumps(theme)})", wait)

    async def wait_enabled(self, dom_id: str, tries: int = 25, delay: float = 0.25) -> None:
        for _ in range(tries):
            if not await self.eval(f"document.getElementById({json.dumps(dom_id)})?.disabled || false"):
                return
            await asyncio.sleep(delay)

    async def check_invariants(self, label: str) -> dict[str, Any]:
        return await self.eval(
            f"""(() => {{
              const docW = document.documentElement.scrollWidth, winW = window.innerWidth, clippedButtons = [];
              document.querySelectorAll('button:not([hidden]), a.btn:not([hidden])').forEach(el => {{
                const st = getComputedStyle(el), r = el.getBoundingClientRect();
                if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0' || !r.width || !r.height) return;
                if (r.right > winW + 3 && !el.closest('[style*="overflow"]'))
                  clippedButtons.push({{id: el.id || '', text: (el.innerText || '').trim().slice(0, 30), right: Math.round(r.right), winW}});
              }});
              const toastEl = document.getElementById('toastBanner'), compEl = document.getElementById('practiceComposerWrap');
              let toastCollision = false;
              if (toastEl && !toastEl.classList.contains('hidden') && compEl && getComputedStyle(compEl).display !== 'none') {{
                const tr = toastEl.getBoundingClientRect(), cr = compEl.getBoundingClientRect();
                if (cr.height > 0 && tr.height > 0) toastCollision = !(tr.bottom < cr.top - 4 || tr.top > cr.bottom + 4);
              }}
              return {{ label: {json.dumps(label)}, docW, winW, overflowX: docW > winW + 2, clippedButtons: clippedButtons.slice(0, 8), toastCollision }};
            }})()"""
        )


def start_mockery_server(data_dir: Path, port: int, *, preload_asr: bool = True) -> subprocess.Popen[bytes]:
    cmd = [str(Path(sys.executable).parent / "mockery"), "--host", "127.0.0.1", "--port", str(port), "--data-dir", str(data_dir), "--no-browser"]
    if not preload_asr:
        cmd.append("--no-preload-asr")
    proc = subprocess.Popen(cmd, env={**os.environ, "MOCKERY_NO_BROWSER": "1"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 20.0
    while time.time() < deadline:
        try:
            if httpx.get(f"http://127.0.0.1:{port}/api/status", timeout=1.0).status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(0.2)
    proc.terminate()
    raise RuntimeError(f"Mockery server on port {port} failed to start")


async def launch_chrome() -> tuple[asyncio.subprocess.Process, Path, str]:
    cdp_port, profile = find_free_port(), Path(tempfile.mkdtemp(prefix="mockery_cdp_chrome_"))
    proc = await asyncio.create_subprocess_exec(
        find_chrome(), "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
        f"--user-data-dir={profile}", f"--remote-debugging-port={cdp_port}", "--window-size=1440,900", "about:blank",
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )
    async with httpx.AsyncClient() as client:
        for _ in range(60):
            try:
                for t in (await client.get(f"http://127.0.0.1:{cdp_port}/json/list", timeout=1.0)).json():
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        return proc, profile, t["webSocketDebuggerUrl"]
            except Exception:
                pass
            await asyncio.sleep(0.15)
    proc.terminate()
    raise RuntimeError("Could not obtain Chrome CDP WebSocket URL")


@contextlib.asynccontextmanager
async def _chrome_session() -> AsyncIterator[str]:
    proc, profile, ws_url = await launch_chrome()
    try:
        yield ws_url
    finally:
        proc.terminate()
        shutil.rmtree(profile, ignore_errors=True)


@contextlib.contextmanager
def _temp_server(prefix: str, *, seed: bool = False, offline_llm: bool = True, preload_asr: bool = True) -> Iterator[str]:
    data_dir, srv = Path(tempfile.mkdtemp(prefix=prefix)), None
    try:
        if seed:
            seed_demo_data_dir(data_dir, offline_llm=offline_llm)
        port = find_free_port()
        srv = start_mockery_server(data_dir, port, preload_asr=preload_asr)
        yield f"http://127.0.0.1:{port}"
    finally:
        if srv:
            srv.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                srv.wait(timeout=5)
        shutil.rmtree(data_dir, ignore_errors=True)


async def check_capture_tabs(cdp: CDPClient, base: str, out_dir: Path | None) -> tuple[bool, bool]:
    """Two real app tabs with silent Web Audio tracks and a delayed permission grant."""
    target = (await cdp.send("Target.createTarget", {"url": "about:blank"}))["targetId"]
    peer_url = cdp.ws_url.rsplit("/", 1)[0] + "/" + target
    setup = """
        window.WebSocket = class extends WebSocket {
          constructor(...args) { super(...args); window.testSocket = this; }
        };
        navigator.mediaDevices.getUserMedia = async () => {
          const ctx = new AudioContext();
          const stream = ctx.createMediaStreamDestination().stream;
          window.testMic = stream.getAudioTracks()[0];
          if (window.delayGrant) await new Promise(resolve => window.grant = resolve);
          return stream;
        };
    """

    async def until(tab, condition):
        for _ in range(100):
            if await tab.eval(condition):
                return
            await asyncio.sleep(0.1)
        raise RuntimeError(f"Timed out waiting for {condition} in capture test")

    async def start(tab):
        await tab.send("Runtime.evaluate", {"expression": "document.getElementById('setupStartBtn').click()", "userGesture": True})

    try:
        async with CDPClient(peer_url, out_dir) as peer:
            for tab in (cdp, peer):
                await tab.send("Page.addScriptToEvaluateOnNewDocument", {"source": setup})
                await tab.navigate(base)
                await until(tab, "window.__MOCKERY_STATE__?.wsState === 'connected'")
            await cdp.eval("document.querySelector('[data-setup-mode=in_person]').click()")
            await until(peer, "document.getElementById('modeSelect').value === 'in_person'")
            await peer.eval("window.delayGrant = true")
            await start(peer)
            await until(peer, "!!window.grant")
            await start(cdp)
            await until(cdp, "window.__MOCKERY_STATE__.captureState === 'streaming'")
            await peer.eval("window.grant()")
            await until(peer, "window.__MOCKERY_STATE__.captureState === 'idle'")
            rejected = await peer.eval("""window.testMic.readyState === 'ended' &&
                document.getElementById('setupStartBtn').disabled && document.getElementById('startCaptureBtn').disabled""")
            await cdp.screenshot("capture_owner.png")
            await cdp.eval("window.testSocket.close()")
            await until(cdp, "window.__MOCKERY_STATE__.captureState === 'idle'")
            await until(cdp, "window.__MOCKERY_STATE__.wsState === 'connected'")
            await until(peer, "!document.getElementById('setupStartBtn').disabled")
            interrupted = await cdp.eval("window.testMic.readyState === 'ended' && window.__MOCKERY_STATE__.captureState === 'idle'")
            if peer.exceptions or cdp.exceptions:
                raise RuntimeError(f"Capture exceptions {peer.exceptions + cdp.exceptions}")
            return rejected, interrupted
    finally:
        await cdp.send("Target.closeTarget", {"targetId": target})


async def run_uat(out_dir: Path | None) -> int:
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"check": name, "passed": passed, "detail": detail})
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    def modal_open_js(dom_id: str) -> str:
        return f"(() => {{ const m = document.getElementById({json.dumps(dom_id)}); return !!(m && !m.classList.contains('hidden') && getComputedStyle(m).display !== 'none'); }})()"

    async def check_no_overflow(cdp: CDPClient, name: str, label: str) -> None:
        inv = await cdp.check_invariants(label)
        record(name, not inv["overflowX"] and not inv["clippedButtons"], str(inv))

    async with _chrome_session() as ws_url:
        # SUITE 1: Cold empty first-run
        with _temp_server("mockery_uat_empty_", preload_asr=False) as base_empty:
            async with CDPClient(ws_url, out_dir) as cdp:
                await cdp.set_viewport(1440, 900)
                await cdp.navigate(base_empty, 1.5)

                ob_state = {"open": await cdp.eval(modal_open_js("onboardingModal")), "title": await cdp.eval("document.getElementById('onboardingModalTitle')?.innerText || ''")}
                await cdp.screenshot("01_empty_first_run_onboarding.png")
                record("first_run_onboarding_visible", bool(ob_state["open"]), str(ob_state))
                await cdp.eval("document.getElementById('onboardSkipBtn')?.click() || document.getElementById('closeOnboardingBtn')?.click()", 0.35)
                ob_closed = not await cdp.eval(modal_open_js("onboardingModal"))
                record("first_run_skip_to_empty_home", ob_closed, f"obClosed={ob_closed}")
                await cdp.click("#profileBtn", 0.35)
                prof_empty = {"open": await cdp.eval(modal_open_js("profileModal")), "dropVis": await cdp.eval("!document.getElementById('resumeEmptyState')?.classList.contains('hidden')")}
                record("empty_profile_shows_resume_dropzone", bool(prof_empty["open"] and prof_empty["dropVis"]), str(prof_empty))
                await cdp.press_key("Escape", "Escape", wait=0.25)
                prof_closed = not await cdp.eval(modal_open_js("profileModal"))
                record("escape_closes_profile_modal", prof_closed, f"closed={prof_closed}")
                await cdp.set_theme("light")
                await cdp.set_viewport(860, 900, wait=0.25)
                await check_no_overflow(cdp, "narrow_860x900_home_no_overflow", "empty_home_860x900_light")
                record("suite1_zero_js_exceptions", len(cdp.exceptions) == 0, f"exceptions={cdp.exceptions}")

        # SUITE 2: Seeded studios + adversarial offline/mic/physics checks
        with _temp_server("mockery_uat_seeded_", seed=True, offline_llm=True, preload_asr=False) as base_seeded:
            async with CDPClient(ws_url, out_dir) as cdp:
                await cdp.set_viewport(1440, 900)
                await cdp.navigate(base_seeded, 1.7)

                role_test = await cdp.eval("(() => { const el = document.getElementById('setupRoleInput'); if (!el) return { ok: false }; el.focus(); el.value = 'Principal Systems Engineer\\nPlatform Core'; el.dispatchEvent(new Event('input', { bubbles: true })); return { tag: el.tagName, value: el.value, hasNewline: el.value.includes('\\n') }; })()")
                record("home_role_textarea_strips_newlines", role_test.get("tag") == "TEXTAREA" and not role_test.get("hasNewline"), str(role_test))

                await cdp.click("#profileBtn", 0.35)
                await cdp.press_key("Escape", "Escape", wait=0.2)
                # My questions: paste a list, find it in the picker, remove one, keep on start
                await cdp.click('[data-home-mode="practice"]', 0.6)
                await cdp.eval("(() => { const p = document.getElementById('practiceQuestionPicker'); p.value = '__custom__'; p.dispatchEvent(new Event('change', { bubbles: true })); document.getElementById('practiceQuestionListDetails').open = true; document.getElementById('practiceQuestionListInput').value = '1. Tell me about a missed deadline.\\n2. Why this role?'; document.getElementById('practiceSaveQuestionListBtn').click(); })()", 1.0)
                my_q_probe = "(() => { const p = document.getElementById('practiceQuestionPicker'), mine = [...p.querySelectorAll('optgroup[label=\"My questions\"] option')]; return { titles: mine.map(o => o.textContent), pickedIsMine: mine.some(o => o.value === p.value), removeShown: !!document.getElementById('practiceRemoveMyQuestionBtn')?.offsetParent, boxShown: !!document.getElementById('practiceCustomQuestionInput')?.offsetParent }; })()"
                my_saved = await cdp.eval(my_q_probe)
                record("pasted_list_lands_in_my_questions", my_saved["titles"] == ["Tell me about a missed deadline.", "Why this role?"] and my_saved["pickedIsMine"] and my_saved["removeShown"] and not my_saved["boxShown"], str(my_saved))
                await cdp.click("#practiceRemoveMyQuestionBtn", 0.8)
                my_removed = await cdp.eval(my_q_probe)
                record("my_question_can_be_removed", my_removed["titles"] == ["Why this role?"] and not my_removed["pickedIsMine"] and not my_removed["removeShown"], str(my_removed))
                await cdp.eval("(() => { const p = document.getElementById('practiceQuestionPicker'); p.value = '__custom__'; p.dispatchEvent(new Event('change', { bubbles: true })); document.getElementById('practiceCustomQuestionInput').value = 'Tell me about a launch you would redo.'; const k = document.getElementById('practiceKeepQuestionCheckbox'); if (!k.checked) k.click(); document.getElementById('practiceVoiceCheckbox').checked = false; document.getElementById('practiceStartBtn').click(); })()", 2.5)
                await cdp.click("#practiceHomeBtn", 1.0)
                my_kept = await cdp.eval(my_q_probe)
                record("question_kept_on_start_is_saved_and_selected", my_kept["titles"] == ["Why this role?", "Tell me about a launch you would redo."] and my_kept["pickedIsMine"] and not my_kept["boxShown"], str(my_kept))
                await cdp.click("#practiceKeepQuestionCheckbox")
                await cdp.click('[data-home-mode="copilot"]', 0.3)

                # Profile redaction live toggle
                await cdp.click("#profileBtn", 0.35)
                red_before = await cdp.eval("document.getElementById('resumeRedactedPreview')?.innerText || ''")
                await cdp.click("#resumePiiChips button, #resumePiiChips .pii-chip", 0.45)
                red_after = await cdp.eval("document.getElementById('resumeRedactedPreview')?.innerText || ''")
                await cdp.click("#resumePiiChips button, #resumePiiChips .pii-chip", 0.25)
                await cdp.press_key("Escape", "Escape", wait=0.25)
                record("profile_redaction_chip_toggles_preview", bool(red_before) and red_before != red_after, f"changed={red_before != red_after}")

                # Behavioral: Mic denied + toast clearance + offline LLM recovery
                await cdp.click('[data-open-practice="prac_beh_active"]', 0.8)
                await cdp.eval("(() => { if (!navigator.mediaDevices) navigator.mediaDevices = {}; navigator.mediaDevices.getUserMedia = () => Promise.reject(new DOMException('Permission denied', 'NotAllowedError')); })()")
                dock_probe = "(() => ({ voiceFirst: !!document.getElementById('practiceComposerWrap')?.classList.contains('is-voice-first'), boxShown: !!document.getElementById('practiceAnswerInput')?.offsetParent }))()"
                dock_before = await cdp.eval(dock_probe)
                record("hands_free_dock_is_mic_only", dock_before["voiceFirst"] and not dock_before["boxShown"], str(dock_before))
                await cdp.click("#practiceMicBtn", 0.5)
                dock_denied = await cdp.eval(dock_probe)
                record("mic_denied_brings_back_typing_box", dock_denied["boxShown"] and not dock_denied["voiceFirst"], str(dock_denied))
                mic_inv = await cdp.check_invariants("mic_denied")
                mic_state = await cdp.eval("(() => { const b = document.getElementById('practiceMicBtn'); return { isRec: b?.classList.contains('recording') || b?.getAttribute('aria-pressed') === 'true', status: document.getElementById('practiceMicStatus')?.innerText || '' }; })()")
                record("mic_denied_graceful_recovery", (not mic_state["isRec"]) and bool(mic_state["status"]), str(mic_state))
                record("toast_clears_bottom_composer", not mic_inv["toastCollision"], str(mic_inv))
                await cdp.click("#practiceHintBtn")
                await cdp.wait_enabled("practiceHintBtn", 25, 0.25)
                turns_before = await cdp.eval("document.querySelectorAll('#practiceFeed .pturn').length")
                await cdp.eval("(() => { const i = document.getElementById('practiceAnswerInput'); i.value = 'We cut duplicate charges by 96% with deterministic idempotency keys.'; i.dispatchEvent(new Event('input', { bubbles: true })); document.getElementById('practiceSendBtn')?.click(); })()")
                await cdp.wait_enabled("practiceSendBtn", 25, 0.3)
                off = await cdp.eval("(() => ({ sendDisabled: !!document.getElementById('practiceSendBtn')?.disabled, inputDisabled: !!document.getElementById('practiceAnswerInput')?.disabled, turnCount: document.querySelectorAll('#practiceFeed .pturn').length }))()")
                record("llm_offline_recovers_without_stuck_composer", not off["sendDisabled"] and not off["inputDisabled"] and off["turnCount"] > turns_before, f"before={turns_before}, after={off}")

                # Coding studio: cross-session mic reset, Tab/Esc-Tab, failing test, Python tab, 1024x768
                await cdp.click("#practiceHomeBtn", 0.45)
                await cdp.click('[data-open-practice="prac_code_active"]', 0.8)
                mic_after = await cdp.eval("document.getElementById('practiceMicStatus')?.innerText || ''")
                record("mic_error_resets_across_sessions", mic_after == "Transcribed privately on this Mac", f"status={mic_after!r}")
                await cdp.eval("(() => { const ta = document.querySelector('#practiceStudioSlot textarea'); ta.focus(); ta.selectionStart = ta.selectionEnd = 0; })()")
                await cdp.press_key("Tab", "Tab", wait=0.1)
                starts_space = await cdp.eval("document.querySelector('#practiceStudioSlot textarea')?.value.startsWith('  ')")
                await cdp.press_key("Escape", "Escape", wait=0.1)
                await cdp.press_key("Tab", "Tab", wait=0.1)
                escaped = await cdp.eval("document.activeElement !== document.querySelector('#practiceStudioSlot textarea')")
                record("coding_editor_tab_indents_and_esc_tab_escapes", bool(starts_space and escaped), f"indent={starts_space}, escaped={escaped}")
                await cdp.eval("(() => { const ta = document.querySelector('#practiceStudioSlot textarea'); ta.value = 'class TTLLRUCache { constructor() {} get() { return null; } put() {} }'; ta.dispatchEvent(new Event('input', { bubbles: true })); [...document.querySelectorAll('#practiceStudioSlot button')].find(b => /Run Tests/i.test(b.innerText))?.click(); })()", 0.9)
                fail_res = await cdp.eval(r"(() => { const s = document.getElementById('practiceStudioSlot'); const b = [...s.querySelectorAll('button')].find(x => /Run Tests/i.test(x.innerText)); return { hasFail: /fail|assert|error|0\//i.test(s?.innerText || ''), runDisabled: !!b?.disabled }; })()")
                record("coding_failing_tests_surface_cleanly", bool(fail_res["hasFail"] and not fail_res["runDisabled"]), str(fail_res))
                await cdp.click('#practiceStudioSlot [data-cs-lang="python"]', 0.4)
                py_ok = await cdp.eval("/python|pyodide|install|def /i.test(document.getElementById('practiceStudioSlot')?.innerText || '')")
                record("coding_python_tab_graceful_without_pack", bool(py_ok), f"mentionsPython={py_ok}")
                await cdp.click('#practiceStudioSlot [data-cs-lang="javascript"]')
                await cdp.set_viewport(1024, 768, wait=0.3)
                await check_no_overflow(cdp, "narrow_1024x768_coding_no_overflow", "coding_1024x768")

                # System design whiteboard physics + persistence + collapse + narrow 1024x768
                await cdp.set_viewport(1440, 900)
                await cdp.click("#practiceHomeBtn", 0.45)
                await cdp.click('[data-open-practice="prac_sd_active"]', 0.8)
                node_count_js = "document.querySelectorAll('#practiceStudioSlot g.sd-node').length"
                pane_w_js = "Math.round(document.getElementById('practiceActiveView')?.getBoundingClientRect().width || 0)"
                before_nodes = await cdp.eval(node_count_js)
                await cdp.eval("[...document.querySelectorAll('#practiceStudioSlot button')].find(b => b.innerText.trim() === 'SVC')?.click()", 0.35)
                after_add = await cdp.eval(node_count_js)
                record("whiteboard_add_svc_node_increments_count", after_add == before_nodes + 1, f"{before_nodes}->{after_add}")
                url_before = await cdp.eval("window.location.href")
                await cdp.press_key("Enter", "Enter", wait=0.12)
                await cdp.press_key("Backspace", "Backspace", wait=0.3)
                after_del, url_after = await cdp.eval(node_count_js), await cdp.eval("window.location.href")
                record("whiteboard_backspace_deletes_without_navigating", after_del == before_nodes and url_before == url_after, f"after_del={after_del}")
                await cdp.click("#practiceStudioSlot [data-sd-undo]", 0.35)
                after_undo = await cdp.eval(node_count_js)
                record("whiteboard_undo_restores_deleted_node", after_undo == before_nodes + 1, f"after_undo={after_undo}")
                split_before = await cdp.eval(pane_w_js)
                await cdp.eval("(() => { const h = document.getElementById('practiceSplitHandle'); if (!h) return; const r = h.getBoundingClientRect(), x1 = r.left + r.width / 2, y1 = r.top + r.height / 2; for (const [ev, dx] of [['pointerdown', 0], ['pointermove', 90], ['pointerup', 90]]) h.dispatchEvent(new PointerEvent(ev, { bubbles: true, cancelable: true, pointerId: 1, button: 0, clientX: x1 + dx, clientY: y1 })); })()", 0.3)
                split_after = await cdp.eval(pane_w_js)
                record("split_handle_drag_resizes_conversation_pane", abs(split_after - split_before) >= 25, f"{split_before}->{split_after}")
                await asyncio.sleep(1.3)
                await cdp.navigate(base_seeded, 1.6)
                await cdp.click('[data-open-practice="prac_sd_active"]', 0.8)
                reloaded_nodes, reloaded_split = await cdp.eval(node_count_js), await cdp.eval(pane_w_js)
                record("whiteboard_and_split_persist_across_reload", reloaded_nodes == before_nodes + 1 and abs(reloaded_split - split_after) <= 10, f"nodes={reloaded_nodes}, split={reloaded_split} vs {split_after}")
                await cdp.click("#practiceConvToggleBtn", 0.35)
                collapsed = await cdp.eval("(() => ({ collapsedAttr: document.getElementById('practiceWorkspace')?.hasAttribute('data-conv-collapsed'), slotW: Math.round(document.getElementById('practiceStudioSlot')?.getBoundingClientRect().width || 0) }))()")
                record("split_conv_collapse_expands_whiteboard", bool(collapsed["collapsedAttr"]) and collapsed["slotW"] >= 950, str(collapsed))
                await cdp.click("#practiceConvToggleBtn")
                await cdp.set_viewport(1024, 768, wait=0.35)
                await check_no_overflow(cdp, "narrow_1024x768_whiteboard_no_overflow", "whiteboard_1024x768")
                record("suite2_zero_uncaught_js_exceptions", len(cdp.exceptions) == 0, f"exceptions={cdp.exceptions}")

                await cdp.eval("""(async () => {
                  const sid = "prac_sd_active";
                  const {session} = await (await fetch("/api/practice/sessions/" + sid)).json();
                  const response = await fetch("/api/practice/" + sid + "/workspace", {
                    method: "POST", headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({expected_workspace_revision: session.workspace_revision,
                      workspace_context: {design_notes: "Edit from another tab"}}),
                  });
                  if (!response.ok) throw new Error("Could not stage concurrent edit");
                  [...document.querySelectorAll('#practiceStudioSlot button')].find(b => b.innerText.trim() === 'SVC')?.click();
                })()""", 1.5)
                conflict = await cdp.eval("""(async () => {
                  const pill = document.getElementById("practiceWorkspaceSaveStatus");
                  const {session} = await (await fetch("/api/practice/sessions/prac_sd_active")).json();
                  return pill.textContent.includes("Download both") && !pill.disabled &&
                    session.workspace_context.design_notes === "Edit from another tab" &&
                    document.querySelectorAll("#practiceStudioSlot g.sd-node").length > session.workspace_context.diagram_graph.nodes.length;
                })()""")
                record("workspace_conflict_keeps_both_edits", conflict)
                await cdp.screenshot("workspace_conflict.png")
                await cdp.click("#practiceHomeBtn", 0.4)
                await cdp.click("#practiceHomeBtn", 0.4)
                rejected, interrupted = await check_capture_tabs(cdp, base_seeded, out_dir)
                record("second_tab_releases_mic_on_rejected_start", rejected)
                record("connection_loss_releases_mic_without_silent_resume", interrupted)

    passed = sum(1 for c in checks if c["passed"])
    print(f"\nUAT Summary: {passed}/{len(checks)} passed, {len(checks) - passed} failed")
    return 0 if passed == len(checks) else 1


async def run_explore(steps: int, seed: int) -> int:
    """Bombadil-style property-based UI explorer asserting universal UI invariants at every step."""
    rng, failures, trace = random.Random(seed), [], []
    actions = ("open_session", "go_home", "toggle_theme", "resize", "open_profile", "open_settings", "press_escape", "toggle_conv_rail", "switch_home_mode", "whiteboard_add_or_undo", "coding_switch_lang")
    viewports = [(1440, 900), (1280, 820), (1024, 768), (900, 760)]
    sessions = ["prac_beh_active", "prac_sd_active", "prac_code_active", "prac_debrief_retry"]
    simple_js = {
        "open_profile": ("document.getElementById('profileBtn')?.click() || document.getElementById('practiceProfileBtn')?.click()", 0.25),
        "open_settings": ("document.getElementById('settingsBtn')?.click() || document.getElementById('practiceSettingsBtn')?.click()", 0.25),
        "toggle_conv_rail": ("document.getElementById('practiceConvToggleBtn')?.click()", 0.2),
        "switch_home_mode": ("[...document.querySelectorAll('#homeModeSwitch button')].find(b => b.getAttribute('aria-selected') !== 'true')?.click()", 0.18),
        "whiteboard_add_or_undo": ("[...document.querySelectorAll('#practiceStudioSlot button')].find(b => b.innerText.trim() === 'SVC')?.click()", 0.2),
    }

    async with _chrome_session() as ws_url:
        with _temp_server("mockery_explore_", seed=True, offline_llm=True, preload_asr=False) as base_url:
            async with CDPClient(ws_url) as cdp:
                await cdp.set_viewport(1440, 900)
                await cdp.navigate(base_url, 1.7)

                for step in range(1, steps + 1):
                    action = rng.choice(actions)
                    desc = action
                    if action == "open_session":
                        sid = rng.choice(sessions)
                        desc = f"open_session({sid})"
                        await cdp.click("#practiceHomeBtn", 0.18)
                        await cdp.click(f'[data-open-practice="{sid}"]', 0.45)
                    elif action == "go_home":
                        await cdp.press_key("Escape", "Escape")
                        await cdp.click("#practiceHomeBtn", 0.25)
                    elif action == "toggle_theme":
                        theme = rng.choice(["dark", "light"])
                        desc = f"theme({theme})"
                        await cdp.set_theme(theme, 0.1)
                    elif action == "resize":
                        w, h = rng.choice(viewports)
                        desc = f"resize({w}x{h})"
                        await cdp.set_viewport(w, h, wait=0.18)
                    elif action == "press_escape":
                        await cdp.press_key("Escape", "Escape", wait=0.15)
                    elif action == "coding_switch_lang":
                        lang = rng.choice(["javascript", "python", "pseudocode"])
                        desc = f"coding_lang({lang})"
                        await cdp.click(f'#practiceStudioSlot [data-cs-lang="{lang}"]', 0.2)
                    else:
                        await cdp.eval(*simple_js[action])

                    trace.append(f"{step:02d}:{desc}")
                    inv = await cdp.check_invariants(desc)
                    if inv["overflowX"]:
                        failures.append(f"step {step} ({desc}): horizontal overflow docW={inv['docW']} > winW={inv['winW']}")
                    if inv["clippedButtons"]:
                        failures.append(f"step {step} ({desc}): clipped buttons {inv['clippedButtons']}")
                    if inv["toastCollision"]:
                        failures.append(f"step {step} ({desc}): toast overlaps bottom practice composer")
                    if cdp.exceptions:
                        failures.append(f"step {step} ({desc}): uncaught JS exception {cdp.exceptions[-1]}")
                        break

    print(f"UI Explorer (seed={seed}, steps={len(trace)}): {'PASS' if not failures else 'FAIL'}")
    print("Trace", " -> ".join(trace))
    if failures:
        for f in failures:
            print(f"  [INVARIANT VIOLATION] {f}", file=sys.stderr)
        print(f"Reproduce with: uv run python scripts/verify_ui.py explore --seed {seed} --steps {steps}", file=sys.stderr)
        return 1
    return 0


async def run_snapshots(out_dir: Path) -> int:
    """Capture a deterministic Dark + Light verification screenshot pack across all core screens."""
    out_dir.mkdir(parents=True, exist_ok=True)
    captured: list[str] = []
    async with _chrome_session() as ws_url:
        with _temp_server("mockery_snaps_", seed=True, offline_llm=False) as base_url:
            async with CDPClient(ws_url, out_dir) as cdp:
                await cdp.set_viewport(1440, 900)
                await cdp.navigate(base_url, 1.8)

                async def snap(filename: str) -> None:
                    await cdp.screenshot(filename)
                    captured.append(filename)

                for theme in ("dark", "light"):
                    await cdp.set_theme(theme, 0.2)
                    await cdp.press_key("Escape", "Escape")
                    await cdp.click("#practiceHomeBtn", 0.35)
                    await snap(f"01_home_{theme}.png")
                    for stem, btn in (("02_profile", "#profileBtn"), ("03_settings", "#settingsBtn")):
                        await cdp.click(btn, 0.35)
                        await snap(f"{stem}_{theme}.png")
                        await cdp.press_key("Escape", "Escape", wait=0.2)
                    for idx, (stem, sid) in enumerate((("04_behavioral", "prac_beh_active"), ("05_whiteboard", "prac_sd_active"), ("06_coding", "prac_code_active"), ("07_debrief", "prac_debrief_retry"))):
                        if idx:
                            await cdp.click("#practiceHomeBtn", 0.3)
                        await cdp.click(f'[data-open-practice="{sid}"]', 0.7)
                        await snap(f"{stem}_{theme}.png")
                if cdp.exceptions:
                    print(f"Snapshot capture encountered JS exceptions: {cdp.exceptions}", file=sys.stderr)
                    return 1
    print(f"Captured {len(captured)} Dark + Light verification snapshots in {out_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Mockery headless Chrome CDP verification CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("uat", help="Run deterministic Browser UAT suite.").add_argument("--out-dir", type=Path, default=None, help="Optional directory to save UAT screenshots.")
    p_exp = sub.add_parser("explore", help="Run Bombadil-style property-based UI invariant explorer.")
    p_exp.add_argument("--steps", type=int, default=35, help="Number of randomized UI interaction steps.")
    p_exp.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    sub.add_parser("snapshots", help="Capture deterministic Dark + Light verification screenshot pack.").add_argument("--out-dir", type=Path, required=True, help="Directory where PNG snapshots will be written.")
    args = parser.parse_args()
    handlers = {"uat": lambda: run_uat(args.out_dir), "explore": lambda: run_explore(args.steps, args.seed), "snapshots": lambda: run_snapshots(args.out_dir)}
    return asyncio.run(handlers[args.cmd]()) if args.cmd in handlers else 2


if __name__ == "__main__":
    raise SystemExit(main())
