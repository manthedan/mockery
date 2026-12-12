from __future__ import annotations

import asyncio
import functools
import io
import json
import logging
import os
import re
import secrets
import struct
import sys
import time
import wave
from contextlib import asynccontextmanager, suppress
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from .addons import AddonManager
from .asr import ParakeetEngine
from .banks import QuestionBankStore
from .diarizer import OnlineTwoSpeakerDiarizer, WeSpeakerEmbedder
from .grouper import QAGrouper
from .llm import PROVIDER_ENV_KEYS, InterviewCopilotLLM, LLMRuntimeConfig, discover_available_providers
from .models import (
    LLM_PRESETS,
    InterviewerSelfRating,
    InterviewSession,
    SessionConfig,
    SpeakerRole,
    Utterance,
    short_id,
)
from .paths import is_loopback_host, resolve_data_root
from .practice import PracticeSessionStore
from .profiles import CandidateProfileStore
from .pyodide_pack import PyodidePackManager
from .redactor import RampartRedactor
from .routers import build_addons_router, build_practice_router, build_profile_router
from .routers.practice import PRACTICE_SESSION_ID_RE
from .sources import SegmentedSpeech, SessionAudioRouter
from .state_machines import (
    ASRModelState,
    AsyncJobState,
    CardProbeState,
    InvalidStateTransitionError,
    compute_allowed_session_events,
    derive_card_probe_state,
    derive_session_phase,
    export_machine_specs,
    validate_session_invariants,
)
from .storage import SessionAudioArchive, SessionStore
from .tts import LocalTTSEngine
from .vad import SileroVADRuntime

logger = logging.getLogger("mockery")
PACKAGE_DIR = Path(__file__).resolve().parent
STATIC_DIR = PACKAGE_DIR / "static"
ALLOWED_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]", "testserver"}
MAX_RESUME_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_ASR_AUDIO_BYTES = 4 * 1024 * 1024
MAX_ASR_DURATION_SECONDS = 120
MAX_TTS_REQUEST_BYTES = 32 * 1024
MAX_PRACTICE_REQUEST_BYTES = 256 * 1024


def is_trusted_origin(origin: str | None, host_header: str | None, *, allow_same_host_lan: bool = False) -> bool:
    if not origin:
        return True
    parsed = urlparse(origin)
    if parsed.scheme not in ("http", "https"):
        return False
    if host_header:
        if parsed.netloc.lower() != host_header.strip().lower():
            return False
        if allow_same_host_lan:
            return True
    return is_loopback_host((parsed.hostname or "").lower(), allow_testserver=True)


def _has_valid_token(
    expected: str, *, query_token: str | None, cookie_token: str | None, auth_header: str | None
) -> bool:
    cands = [t.strip() for t in (query_token, cookie_token) if t]
    if auth_header and auth_header.lower().startswith("bearer "):
        cands.append(auth_header[7:].strip())
    return any(secrets.compare_digest(c, expected) for c in cands if c)


class LLMSettingsUpdate(BaseModel):
    provider: str
    base_url: str = ""
    fast_model: str = ""
    calibration_model: str = ""
    api_key: str | None = None
    parakeet_model: str | None = None


class LLMConnectionTestRequest(BaseModel):
    provider: str | None = None
    base_url: str | None = None
    fast_model: str | None = None
    calibration_model: str | None = None
    api_key: str | None = None


@functools.lru_cache(maxsize=16)
def _lowpass_kernel(src_rate: int, dst_rate: int) -> np.ndarray:
    cutoff = 0.45 * (float(dst_rate) / float(src_rate))
    taps = min(31, max(7, int(round(src_rate / dst_rate)) * 4 + 1)) | 1
    n = np.arange(-(taps // 2), taps // 2 + 1, dtype=np.float32)
    kernel = (np.sinc(2.0 * cutoff * n) * np.hanning(taps)).astype(np.float32)
    return kernel / float(kernel.sum()) if float(kernel.sum()) > 0 else kernel


def _lowpass_antialias(pcm: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate <= dst_rate or pcm.size < 16:
        return pcm
    return np.convolve(pcm, _lowpass_kernel(src_rate, dst_rate), mode="same").astype(np.float32)


def _decimate_integer_fir(pcm: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    factor, out_len = src_rate // dst_rate, pcm.size // (src_rate // dst_rate)
    if out_len <= 0:
        return np.empty(0, dtype=np.float32)
    if pcm.size < 16:
        return np.ascontiguousarray(pcm[::factor], dtype=np.float32)
    kernel = _lowpass_kernel(src_rate, dst_rate)
    half = kernel.size // 2
    padded, out, span = np.pad(pcm, (half, half), mode="constant"), np.zeros(out_len, dtype=np.float32), out_len * factor
    for k, w in enumerate(kernel):
        out += w * padded[k : k + span : factor]
    return out


def _decode_audio_to_float32_16k(raw_bytes: bytes, content_type: str = "") -> np.ndarray:
    if not raw_bytes:
        raise ValueError("Audio payload is empty.")
    if raw_bytes[:4] == b"RIFF" or "wav" in (content_type or "").lower():
        try:
            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                channels, sampwidth, rate, nframes = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
                if channels not in (1, 2):
                    raise ValueError(f"Unsupported channel count: {channels}")
                if sampwidth != 2:
                    raise ValueError(f"Only 16-bit PCM WAV is supported (got {sampwidth * 8}-bit).")
                if not (8000 <= rate <= 96000):
                    raise ValueError(f"Unsupported sample rate: {rate} Hz")
                if nframes <= 0:
                    raise ValueError("WAV audio contains no frames.")
                if nframes > rate * MAX_ASR_DURATION_SECONDS:
                    raise ValueError(f"Audio clip exceeds maximum {MAX_ASR_DURATION_SECONDS}-second limit.")
                frames = wf.readframes(nframes)
        except (wave.Error, EOFError, struct.error, OSError) as exc:
            raise ValueError(f"Invalid WAV audio: {exc}") from exc
        if len(frames) != nframes * channels * sampwidth:
            raise ValueError("Truncated or malformed WAV audio payload.")
        raw_i16 = np.frombuffer(frames, dtype="<i2")
        if channels == 2:
            stereo = raw_i16.reshape(-1, 2)
            pcm = np.add(stereo[:, 0], stereo[:, 1], dtype=np.float32) * np.float32(0.5 / 32768.0)
        else:
            pcm = raw_i16.astype(np.float32) * np.float32(1.0 / 32768.0)
        if rate != 16000 and pcm.size > 1:
            if rate > 16000 and rate % 16000 == 0 and pcm.size % (rate // 16000) == 0:
                pcm = _decimate_integer_fir(pcm, rate, 16000)
            else:
                if rate > 16000:
                    pcm = _lowpass_antialias(pcm, rate, 16000)
                target_len = max(1, int(round(pcm.size * (16000.0 / float(rate)))))
                pos = np.minimum(np.arange(target_len, dtype=np.float64) * (float(pcm.size) / float(target_len)), float(pcm.size - 1))
                i0 = pos.astype(np.intp)
                pcm = pcm[i0] + (pos - i0).astype(np.float32) * (pcm[np.minimum(i0 + 1, pcm.size - 1)] - pcm[i0])
        return np.ascontiguousarray(pcm, dtype=np.float32)
    raw_bytes = raw_bytes[:-1] if len(raw_bytes) % 2 else raw_bytes
    if not raw_bytes:
        raise ValueError("Audio payload is too short.")
    pcm = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) * np.float32(1.0 / 32768.0)
    if pcm.size > 16000 * MAX_ASR_DURATION_SECONDS:
        raise ValueError(f"Audio clip exceeds maximum {MAX_ASR_DURATION_SECONDS}-second limit.")
    return np.ascontiguousarray(pcm, dtype=np.float32)


def _cancel_nowait(task: asyncio.Task[Any] | None) -> None:
    if task is not None and not task.done():
        task.cancel()


class AppRuntime:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.llm_config = LLMRuntimeConfig(project_root)
        self.vad_runtime, self.asr = SileroVADRuntime(), ParakeetEngine(model_id=self.llm_config.parakeet_model)
        self.voice_embedder = WeSpeakerEmbedder()
        self.diarizer, self.llm = OnlineTwoSpeakerDiarizer(self.voice_embedder), InterviewCopilotLLM(self.llm_config)
        self.store, self.grouper, self.redactor = SessionStore(project_root / "sessions"), QAGrouper(), RampartRedactor()
        self.llm.practice_text_filter = lambda text: self.redactor.strip_contact_details(text)[0]
        self.profiles, self.banks = CandidateProfileStore(project_root / "profiles", self.redactor), QuestionBankStore(project_root / "banks")
        self.addons, self.tts = AddonManager(project_root, self.redactor), LocalTTSEngine(project_root / "models")
        self.pyodide, self.practice_store = PyodidePackManager(project_root / "models" / "pyodide"), PracticeSessionStore(project_root / "practice")
        self._practice_locks: dict[str, list[Any]] = {}
        self._asr_http_sem, self._tts_sem = asyncio.Semaphore(1), asyncio.Semaphore(2)
        for pack_id, is_inst, inst_fn, uninst_fn, avail in (
            ("phonon_tts", self.tts.is_phonon_installed, self.tts.install_phonon, self.tts.uninstall_phonon, self.tts.is_phonon_available()),
            ("kokoro_tts", self.tts.is_kokoro_installed, self.tts.install_kokoro, self.tts.uninstall_kokoro, self.tts.is_kokoro_available()),
            ("pyodide_python", self.pyodide.is_installed, self.pyodide.install, self.pyodide.uninstall, True),
        ):
            self.addons.register_pack_handler(
                pack_id, is_installed=is_inst, available=avail, uninstall=lambda _fn=uninst_fn: asyncio.to_thread(_fn),
                install=lambda on_progress=None, cancel_event=None, _fn=inst_fn: asyncio.to_thread(
                    self.addons._call_install_handler, _fn, on_progress=on_progress, cancel_event=cancel_event
                ),
            )
        self.addons.set_post_install_hook(self._handle_pack_installed)
        self.addons.set_change_listener(self._handle_addons_change)
        self.active_session = InterviewSession()
        self.audio_router = SessionAudioRouter(self.vad_runtime, mode=self.active_session.config.mode)
        self.audio_archive: SessionAudioArchive | None = None
        self.archive_failed = False
        self.is_capturing, self.capture_started_epoch_ms, self.session_epoch = False, None, 0
        self.regroup_job = self.calibration_job = AsyncJobState.IDLE
        self.practice_debrief_jobs: dict[str, AsyncJobState] = {}
        self.warming_card_ids, self.loading_card_ids, self.card_probe_gen = set(), set(), {}
        self.role_orientation_checked, self.role_orientation_inflight, self.regrouped_signature = set(), set(), {}
        self.ws_senders, self.capturing_sender = set(), None
        self.asr_watcher_task: asyncio.Task[Any] | None = None
        self._addons_broadcast_task: asyncio.Task[Any] | None = None
        self._addons_pending_payloads: list[dict[str, Any]] = []
        self._addons_progress_dirty: tuple[str | None, str | None] | None = None
        self._capture_locks_by_loop: dict[int, asyncio.Lock] = {}

    def capture_lifecycle_lock(self) -> asyncio.Lock:
        return self._capture_locks_by_loop.setdefault(id(asyncio.get_running_loop()), asyncio.Lock())

    @asynccontextmanager
    async def practice_lock(self, session_id: str):
        if not PRACTICE_SESSION_ID_RE.match(session_id or ""):
            raise HTTPException(404, detail="Practice session not found.")
        entry = self._practice_locks.setdefault(session_id, [asyncio.Lock(), 0])
        entry[1] += 1
        try:
            async with entry[0]:
                yield
        finally:
            entry[1] -= 1
            if entry[1] <= 0 and self._practice_locks.get(session_id) is entry:
                self._practice_locks.pop(session_id, None)

    def is_live_session(self, target_session: InterviewSession, epoch: int) -> bool:
        return self.session_epoch == epoch and self.active_session is target_session

    def is_other_capture_owner(self, sender: Any) -> bool:
        return self.is_capturing and self.capturing_sender is not None and self.capturing_sender is not sender

    @staticmethod
    def transcript_regroup_sig(session: InterviewSession) -> tuple[Any, ...]:
        return (
            session.config.interview_type, session.config.role_title,
            tuple((u.id, u.rev, u.speaker) for u in session.utterances), tuple(session.warmup_utterance_ids),
        )

    def current_phase_and_actions(self) -> tuple[str, list[str], dict[str, str]]:
        phase = derive_session_phase(self.active_session, is_capturing=self.is_capturing, calibration_job=self.calibration_job)
        allowed, blocked = compute_allowed_session_events(self.active_session, phase=phase, regroup_job=self.regroup_job)
        return phase.value, allowed, blocked

    def begin_capture(self, *, enforce_transition: bool = False, owner: Any | None = None) -> None:
        if enforce_transition:
            _require_allowed_event(self, "start_capture")
        if not self.is_capturing:
            self.is_capturing, self.capture_started_epoch_ms = True, int(time.time() * 1000)
            self.active_session.ended_epoch_ms = None
        if owner is not None:
            self.capturing_sender = owner

    def pause_or_end_capture(self, *, mark_ended: bool = True) -> None:
        now_ms = int(time.time() * 1000)
        if self.is_capturing and self.capture_started_epoch_ms is not None:
            self.active_session.elapsed_capture_ms += max(0, now_ms - self.capture_started_epoch_ms)
        self.is_capturing, self.capture_started_epoch_ms, self.capturing_sender = False, None, None
        self.close_archive()
        self.asr.clear_streams()
        if mark_ended:
            self.active_session.ended_epoch_ms = now_ms

    def live_elapsed_ms(self) -> int:
        extra = max(0, int(time.time() * 1000) - self.capture_started_epoch_ms) if (self.is_capturing and self.capture_started_epoch_ms is not None) else 0
        return self.active_session.elapsed_capture_ms + extra

    def ensure_archive(self) -> SessionAudioArchive | None:
        if not self.active_session.config.save_raw_audio:
            return None
        if self.audio_archive is None or self.audio_archive.session_id != self.active_session.id:
            self.close_archive()
            self.audio_archive = SessionAudioArchive(self.store.sessions_dir, self.active_session.id)
        return self.audio_archive

    def close_archive(self) -> None:
        if self.audio_archive is not None:
            if not self.audio_archive.close():
                self.archive_failed = True
                self.active_session.config.save_raw_audio = False
            self.audio_archive = None

    def switch_session(self, new_session: InterviewSession) -> None:
        self.pause_or_end_capture(mark_ended=False)
        self.session_epoch += 1
        self.regroup_job = self.calibration_job = AsyncJobState.IDLE
        for s in (self.warming_card_ids, self.loading_card_ids, self.card_probe_gen):
            s.clear()
        self.role_orientation_checked.discard(new_session.id)
        self.role_orientation_inflight.discard(new_session.id)
        self.archive_failed = False
        self.active_session = new_session
        self.diarizer = OnlineTwoSpeakerDiarizer(self.voice_embedder)
        self.grouper.sync_card_kinds(self.active_session)
        offset = max((u.end_ms for u in new_session.utterances), default=0) + 500 if new_session.utterances else 0
        self.audio_router = SessionAudioRouter(self.vad_runtime, mode=new_session.config.mode, initial_offset_ms=offset)

    async def broadcast_all(self, payload: dict[str, Any]) -> None:
        senders = list(self.ws_senders)
        if not senders:
            return

        async def _send_one(sender: Any) -> None:
            with suppress(Exception):
                await asyncio.wait_for(sender(payload), timeout=2.0)

        await (_send_one(senders[0]) if len(senders) == 1 else asyncio.gather(*(_send_one(s) for s in senders), return_exceptions=True))

    async def release_warm_spare_quietly(self) -> None:
        with suppress(BaseException):
            await self.llm.release_warm_spare()

    async def _handle_pack_installed(self, pack_id: str) -> None:
        if pack_id == "rampart_pii":
            try:
                await asyncio.to_thread(self.profiles.refresh_resume_redaction)
            except Exception as exc:
                logger.warning("Failed to refresh resume redaction after Rampart install: %s", exc)

    def _build_addons_ws_payload(self, pack_id: str | None, event: str | None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "addons_status", "pack_id": pack_id, "event": event,
            "addons": self.addons.status_dict(), "tts": self.tts.status_dict(),
        }
        if event in ("installed", "uninstalled"):
            payload["profile"] = self.profiles.public_dict()
        return payload

    def _handle_addons_change(self, pack_id: str | None, event: str | None) -> None:
        if not self.ws_senders:
            return
        if event == "progress":
            self._addons_progress_dirty = (pack_id, event)
        else:
            self._addons_pending_payloads.append(self._build_addons_ws_payload(pack_id, event))
            if self._addons_progress_dirty and self._addons_progress_dirty[0] == pack_id:
                self._addons_progress_dirty = None
        if self._addons_broadcast_task is None or self._addons_broadcast_task.done():
            with suppress(RuntimeError):
                task = asyncio.get_running_loop().create_task(self._drain_addons_broadcasts())
                task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
                self._addons_broadcast_task = task

    async def _drain_addons_broadcasts(self) -> None:
        while self._addons_pending_payloads or self._addons_progress_dirty is not None:
            if not self.ws_senders:
                self._addons_pending_payloads.clear()
                self._addons_progress_dirty = None
                return
            if self._addons_pending_payloads:
                payload = self._addons_pending_payloads.pop(0)
            else:
                pack_id, event = self._addons_progress_dirty  # type: ignore[misc]
                self._addons_progress_dirty = None
                payload = self._build_addons_ws_payload(pack_id, event)
            await self.broadcast_all(payload)

    def speech_status(self) -> dict[str, Any]:
        asr, vad = self.asr.status_dict(), self.vad_runtime.status_dict()
        live = asr["state"] == "ready" and vad["ready"]
        return {
            "asr": asr, "vad": vad, "diarizer": self.diarizer.status_dict(),
            "offline_ready": {
                "practice_transcription": asr["state"] == "ready", "remote_meet": live,
                "in_person": live and (not self.active_session.config.auto_diarize or self.voice_embedder.is_ready),
            },
        }

    def ensure_asr_watcher(self) -> None:
        if self.asr_watcher_task is not None and not self.asr_watcher_task.done():
            return

        async def _watch() -> None:
            while self.asr.state in (ASRModelState.LOADING, ASRModelState.SWITCHING) or self.voice_embedder.status_dict()["loading"]:
                await asyncio.sleep(0.35 if self.asr._download_progress else 0.75)
                await self.broadcast_all({"type": "asr_status", **self.speech_status()})
            await self.broadcast_all({"type": "asr_status", **self.speech_status()})

        with suppress(RuntimeError):
            self.asr_watcher_task = asyncio.create_task(_watch())


def _compact_session_frame(payload: dict[str, Any]) -> dict[str, Any]:
    session = payload["session"].copy()
    session.pop("warmup_resolved")
    session["qa_groups"] = [
        {key: value for key, value in qa.items() if key != "utterances"}
        for qa in session.pop("qa_groups_resolved")
    ]
    return {**payload, "session": session, "compact": True}


def _session_state_msg(runtime: AppRuntime, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "type": "session_state", "session": _serialize_session(runtime), "storage": runtime.store.status(runtime.active_session.id),
        "archive_failed": runtime.archive_failed, **runtime.speech_status(), "manual_speaker": runtime.audio_router.manual_speaker, **(extra or {}),
    }


def create_app(project_root: Path | None = None, preload_asr: bool = True, auth_token: str | None = None) -> FastAPI:
    runtime = AppRuntime(project_root or resolve_data_root())

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async def _warm_tts() -> None:
            with suppress(Exception):
                await asyncio.to_thread(runtime.tts.warm_up_installed)

        async def watch_storage() -> None:
            previous = runtime.store.status(runtime.active_session.id)
            while True:
                await asyncio.sleep(0.5)
                current = runtime.store.status(runtime.active_session.id)
                if current != previous and (current["unsaved"] or previous["unsaved"] or current["errors"] != previous["errors"]):
                    await runtime.broadcast_all({"type": "storage_status", "storage": current})
                previous = current

        async def warm_vad() -> None:
            with suppress(Exception):
                await asyncio.to_thread(runtime.vad_runtime.ensure_loaded)
            await runtime.broadcast_all({"type": "asr_status", **runtime.speech_status()})

        storage_task = asyncio.create_task(watch_storage())
        tts_task = vad_task = None
        if preload_asr:
            runtime.asr.start_background_load()
            runtime.voice_embedder.start_background_load()
            tts_task = asyncio.create_task(_warm_tts())
            vad_task = asyncio.create_task(warm_vad())
        yield
        _cancel_nowait(storage_task)
        _cancel_nowait(tts_task)
        _cancel_nowait(vad_task)
        _cancel_nowait(runtime.asr_watcher_task)
        if runtime._addons_broadcast_task is not None and not runtime._addons_broadcast_task.done():
            runtime._addons_broadcast_task.cancel()
            with suppress(BaseException):
                await runtime._addons_broadcast_task
        runtime.close_archive()
        runtime.asr.clear_streams()
        runtime.store.close()
        await runtime.llm.aclose()

    app = FastAPI(title="Mockery — Local Mock Interview Studio", lifespan=lifespan)
    app.state.runtime, app.state.auth_token = runtime, auth_token

    class _SecurityAndHeadersMiddleware:
        def __init__(self, asgi_app: Any) -> None:
            self.asgi_app = asgi_app

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope.get("type") != "http":
                return await self.asgi_app(scope, receive, send)
            req = Request(scope)
            host, path = req.headers.get("host") or "", req.url.path

            async def _reject(code: int, detail: str) -> None:
                await JSONResponse(status_code=code, content={"detail": detail})(scope, receive, send)

            if not auth_token:
                if not is_loopback_host((urlparse(f"http://{host}").hostname or "").lower(), allow_testserver=True):
                    return await _reject(403, "Untrusted Host header rejected in local loopback mode.")
            elif not _has_valid_token(
                auth_token, query_token=req.query_params.get("token"),
                cookie_token=req.cookies.get("mockery_token"), auth_header=req.headers.get("authorization"),
            ):
                return await _reject(401, "Missing or invalid Mockery LAN access token.")
            if req.method in ("POST", "PUT", "DELETE", "PATCH"):
                if not is_trusted_origin(req.headers.get("origin"), host, allow_same_host_lan=bool(auth_token)):
                    return await _reject(403, "Untrusted Origin rejected.")
                if (cl := req.headers.get("content-length")) and cl.isdigit():
                    for matched, limit_b, msg in (
                        (path.startswith("/api/profile/resume"), MAX_RESUME_UPLOAD_BYTES + 262_144, "Resume upload exceeds 10 MB limit."),
                        (path == "/api/asr/transcribe", MAX_ASR_AUDIO_BYTES + 65_536, "Audio upload exceeds 4 MB limit."),
                        (path in ("/api/tts/speak", "/api/tts/stream"), MAX_TTS_REQUEST_BYTES, "TTS request exceeds 32 KB limit."),
                        (path.startswith("/api/practice"), MAX_PRACTICE_REQUEST_BYTES, "Practice request exceeds 256 KB limit."),
                    ):
                        if matched and int(cl) > limit_b:
                            return await _reject(413, msg)
            needs_no_store, needs_cookie = path.startswith(("/api/practice", "/api/profile", "/api/asr/transcribe")), bool(auth_token and req.query_params.get("token"))

            async def send_with_headers(message: dict[str, Any]) -> None:
                if message.get("type") == "http.response.start":
                    hdrs = list(message.get("headers") or [])
                    if needs_no_store:
                        hdrs = [(k, v) for k, v in hdrs if k.lower() != b"cache-control"] + [(b"cache-control", b"no-store")]
                    if needs_cookie and auth_token:
                        cookie: SimpleCookie[str] = SimpleCookie()
                        cookie["mockery_token"] = auth_token
                        cookie["mockery_token"].update({"path": "/", "httponly": True, "samesite": "strict"})
                        hdrs.append((b"set-cookie", cookie.output(header="").strip().encode("latin-1")))
                    message = {**message, "headers": hdrs}
                await send(message)

            await self.asgi_app(scope, receive, send_with_headers)

    app.add_middleware(_SecurityAndHeadersMiddleware)

    @app.get("/api/machines")
    async def get_machine_specs() -> dict[str, Any]:
        return export_machine_specs()

    @app.get("/api/status")
    async def get_status() -> dict[str, Any]:
        jd, res = runtime.profiles.active_jd(), runtime.profiles.state.resume
        return {
            **runtime.speech_status(), "tts": runtime.tts.status_dict(),
            "llm": runtime.llm_config.public_dict(), "addons": runtime.addons.status_dict(),
            "profile_summary": {
                "has_resume": bool(res and res.raw_text.strip()), "resume_version": runtime.profiles.preview_version(),
                "resume_filename": res.filename if res else "", "resume_redacted_count": res.redacted_count if res else 0,
                "resume_engine": res.engine if res else "rules_only",
                "active_jd": {"id": jd.id, "title": jd.title, "company": jd.company, "target_level": jd.target_level} if jd else None,
                "jd_count": len(runtime.profiles.state.job_listings),
            },
            "data_dir": str(runtime.project_root), "sessions_dir": str(runtime.store.sessions_dir),
            "session": _serialize_session(runtime), "storage": runtime.store.status(runtime.active_session.id),
        }

    app.include_router(build_profile_router(runtime))
    app.include_router(build_addons_router(runtime, decode_audio_fn=_decode_audio_to_float32_16k))
    app.include_router(build_practice_router(runtime))

    @app.get("/api/providers/discover")
    async def discover_providers() -> dict[str, Any]:
        return {**(await discover_available_providers()), "data_dir": str(runtime.project_root), "sessions_dir": str(runtime.store.sessions_dir)}

    @app.post("/api/settings/llm/test")
    async def test_llm_settings(body: LLMConnectionTestRequest) -> dict[str, Any]:
        cfg = LLMRuntimeConfig(runtime.project_root)
        target = (body.provider or runtime.llm_config.provider).strip()
        preset, same = LLM_PRESETS.get(target, {}), target == runtime.llm_config.provider
        cfg.provider = target
        for key in ("base_url", "fast_model", "calibration_model"):
            ov = getattr(body, key)
            setattr(cfg, key, ov.strip() if ov and ov.strip() else (getattr(runtime.llm_config, key) if same else str(preset.get(key, ""))))
        if body.api_key and body.api_key.strip():
            cfg.api_key = body.api_key.strip()
        elif same:
            cfg.api_key = runtime.llm_config.api_key
        else:
            env_var = PROVIDER_ENV_KEYS.get(target)
            cfg.api_key = os.getenv(env_var, "").strip() if env_var else ""
        tester = InterviewCopilotLLM(cfg)
        try:
            return await tester.test_connection(timeout=20.0)
        finally:
            await tester.aclose()

    @app.post("/api/open-data-dir")
    async def open_data_dir() -> dict[str, Any]:
        if auth_token:
            raise HTTPException(403, detail="Opening local folders is disabled in LAN mode.")
        target = runtime.store.sessions_dir
        target.mkdir(parents=True, exist_ok=True)
        if sys.platform == "darwin":
            await asyncio.create_subprocess_exec("open", str(target))
            return {"ok": True, "path": str(target)}
        return {"ok": False, "path": str(target), "detail": "Folder reveal is supported on macOS."}

    @app.post("/api/settings/llm")
    async def update_llm_settings(body: LLMSettingsUpdate) -> dict[str, Any]:
        runtime.llm_config.update_and_save(
            provider=body.provider, base_url=body.base_url, fast_model=body.fast_model,
            calibration_model=body.calibration_model, api_key=body.api_key, parakeet_model=body.parakeet_model,
        )
        try:
            await runtime.llm.invalidate_warm_spare()
        except Exception as exc:
            logger.debug("Warm CLI spare cleanup on settings update ignored: %s", exc)
        if body.parakeet_model:
            runtime.asr.switch_model(body.parakeet_model)
            runtime.ensure_asr_watcher()
        await runtime.broadcast_all({"type": "asr_status", **runtime.speech_status()})
        return {"ok": True, "llm": runtime.llm_config.public_dict(), "asr": runtime.asr.status_dict()}

    @app.get("/api/sessions")
    async def list_sessions() -> dict[str, Any]:
        return {"sessions": runtime.store.list_recent()}

    def _require_historical_load_allowed() -> None:
        phase_str, allowed, blocked = runtime.current_phase_and_actions()
        if "load_historical_session" not in allowed:
            raise HTTPException(409, detail={
                "message": blocked.get("load_historical_session", "Stop live audio capture before switching to a historical session."),
                "state": phase_str, "allowed_events": allowed,
            })

    def _find_session_or_404(session_id: str) -> InterviewSession:
        loaded = runtime.active_session if runtime.active_session.id == session_id else runtime.store.load(session_id)
        if loaded is None:
            raise HTTPException(404, detail="Session not found")
        return loaded

    @app.get("/api/sessions/{session_id}")
    async def get_saved_session(session_id: str) -> dict[str, Any]:
        _require_historical_load_allowed()
        return {"session": _serialize_session_obj(runtime, _find_session_or_404(session_id))}

    @app.post("/api/sessions/{session_id}/load")
    async def load_saved_session(session_id: str) -> dict[str, Any]:
        async with runtime.capture_lifecycle_lock():
            _require_historical_load_allowed()
            if (loaded := runtime.store.load(session_id)) is None:
                raise HTTPException(404, detail="Session not found")
            runtime.switch_session(loaded)
            serialized = _serialize_session(runtime)
        await runtime.broadcast_all(_session_state_msg(runtime, {"session": serialized}))
        return {"session": serialized}

    @app.get("/api/sessions/{session_id}/markdown")
    async def export_session_markdown(
        session_id: str, audience: Literal["interviewer", "candidate"] = Query("interviewer")
    ) -> PlainTextResponse:
        session = _find_session_or_404(session_id)
        suffix = "" if audience == "interviewer" else "_candidate"
        return PlainTextResponse(
            content=session.to_markdown(audience=audience),
            headers={"Content-Disposition": f'attachment; filename="{session.id}{suffix}.md"'},
        )

    @app.websocket("/ws/session")
    async def session_ws(ws: WebSocket) -> None:
        if auth_token and not _has_valid_token(
            auth_token, query_token=ws.query_params.get("token"),
            cookie_token=ws.cookies.get("mockery_token"), auth_header=ws.headers.get("authorization"),
        ):
            return await ws.close(code=1008)
        if not is_trusted_origin(ws.headers.get("origin"), ws.headers.get("host"), allow_same_host_lan=bool(auth_token)):
            return await ws.close(code=1008)
        await ws.accept()
        compact = ws.query_params.get("compact") == "1"
        partial_inflight: dict[SpeakerRole, str] = {}
        superseded_drafts: set[str] = set()
        final_inflight = False
        bg_tasks: set[asyncio.Task[Any]] = set()
        send_lock, triage_lock = asyncio.Lock(), asyncio.Lock()
        final_seg_queue: asyncio.Queue[tuple[InterviewSession, SessionAudioRouter, OnlineTwoSpeakerDiarizer, SegmentedSpeech] | None] = asyncio.Queue(maxsize=8)
        pending_triage_ids: list[str] = []
        triage_state: dict[str, Any] = {"timer_task": None, "closed": False, "capture_gen": 0}
        capture_gate = {"closed": False}

        def spawn_bg(coro: Any) -> asyncio.Task[Any]:
            task = asyncio.create_task(coro)
            bg_tasks.add(task)
            task.add_done_callback(bg_tasks.discard)
            return task

        async def send_json(payload: dict[str, Any]) -> None:
            async with send_lock:
                with suppress(Exception):
                    if compact and payload.get("type") == "session_state":
                        payload = _compact_session_frame(payload)
                    await ws.send_text(json.dumps(payload))

        runtime.ws_senders.add(send_json)

        async def broadcast_session(extra: dict[str, Any] | None = None) -> None:
            await runtime.broadcast_all(_session_state_msg(runtime, extra))

        async def drop_empty_draft(target: InterviewSession, uid: str) -> None:
            if (ex := target.utterance_map().get(uid)) is not None and not ex.final:
                target.remove_utterance(uid)
                runtime.store.save_live(target)
                await broadcast_session()

        async def handle_segmented_speech(
            target: InterviewSession, router: SessionAudioRouter, diarizer: OnlineTwoSpeakerDiarizer, seg: SegmentedSpeech
        ) -> None:
            use_diar = target.config.mode == "in_person" and target.config.auto_diarize

            async def _emit(uid: str, rev: int, final: bool, spk: SpeakerRole, txt: str, s_ms: int, e_ms: int) -> None:
                await upsert_utterance_and_route(
                    target_session=target, router=router,
                    utt=Utterance(id=uid, rev=rev, final=final, speaker=spk, text=txt, start_ms=s_ms, end_ms=e_ms),
                )

            if seg.kind == "partial":
                if seg.speaker in partial_inflight or runtime.asr.state != ASRModelState.READY or final_inflight or not final_seg_queue.empty():
                    return
                partial_inflight[seg.speaker] = seg.utterance_id
                try:
                    asr_coro = asyncio.to_thread(runtime.asr.transcribe_pcm_partial, seg.utterance_id, seg.audio)
                    spk, res = (
                        await asyncio.gather(asyncio.to_thread(diarizer.classify_partial, seg.audio, default_speaker=seg.speaker), asr_coro)
                        if (use_diar and runtime.voice_embedder.is_ready) else (seg.speaker, await asr_coro)
                    )
                    if res.text and runtime.active_session is target and seg.utterance_id not in superseded_drafts and not capture_gate["closed"]:
                        await _emit(seg.utterance_id, seg.rev, False, spk, res.text, seg.start_ms, seg.end_ms)
                except Exception as exc:
                    logger.warning("Partial ASR transcription failed: %s", exc)
                finally:
                    partial_inflight.pop(seg.speaker, None)
                    superseded_drafts.discard(seg.utterance_id)
                return

            if seg.utterance_id in partial_inflight.values():
                superseded_drafts.add(seg.utterance_id)
            runtime.asr.drop_stream(seg.utterance_id)
            sub_segs: list[Any] = []
            if use_diar:
                try:
                    sub_segs = await asyncio.to_thread(diarizer.diarize_segment, seg.audio, seg.start_ms, seg.end_ms, default_speaker=seg.speaker)
                except Exception as exc:
                    logger.warning("Acoustic diarization failed (%s); falling back to manual speaker", exc)
            emitted = False
            for sub in (sub_segs or [seg]):
                res = await asyncio.to_thread(runtime.asr.transcribe_pcm, sub.audio)
                if runtime.active_session is not target:
                    return
                if not res.text:
                    continue
                uid, rev = (seg.utterance_id, seg.rev) if not emitted else (short_id("utt"), 1)
                emitted = True
                if sub_segs:
                    diarizer.bind_utterance(uid, sub)
                await _emit(uid, rev, True, sub.speaker, res.text, sub.start_ms, sub.end_ms)
            if not emitted:
                await drop_empty_draft(target, seg.utterance_id)

        async def upsert_utterance_and_route(
            *, target_session: InterviewSession, router: SessionAudioRouter, utt: Utterance
        ) -> None:
            existing = target_session.utterance_map().get(utt.id)
            if existing is not None and utt.rev < existing.rev:
                return
            if utt.speaker == "candidate":
                router.bleed_filter.record_candidate_text(utt.start_ms, utt.end_ms, utt.text)
            elif target_session.config.mode == "remote_meet" and router.bleed_filter.is_echo_bleed(utt.start_ms, utt.end_ms, utt.text):
                had_draft = target_session.remove_utterance(utt.id)
                target_session.echo_bleed_dropped += 1
                if had_draft:
                    runtime.store.save_live(target_session)
                if runtime.active_session.id == target_session.id:
                    await broadcast_session()
                return
            decision = runtime.grouper.upsert_and_route(target_session, utt)
            if decision.ignored_stale:
                return
            if utt.final or existing is None or (utt.rev % 4 == 0):
                try:
                    runtime.store.append_utterance_event(target_session.id, utt)
                except OSError:
                    logger.exception("Journal write failed, saving the full transcript")
                    if not utt.final:
                        runtime.store.save_live(target_session)
            if utt.final:
                runtime.store.save_live(target_session)
            if runtime.active_session is target_session:
                if not utt.final and existing is not None and not decision.opened_new_qa:
                    draft_msg: dict[str, Any] = {
                        "type": "utterance_draft", "session_id": target_session.id, "qa_id": decision.qa_id,
                        "utterance": utt.model_dump(), "metrics": target_session.compute_metrics().model_dump(),
                    }
                    if (owner_qa := next((q for q in target_session.qa_groups if q.id == decision.qa_id), None)) is not None:
                        ps = derive_card_probe_state(target_session, owner_qa, warming_ids=runtime.warming_card_ids, loading_ids=runtime.loading_card_ids)
                        draft_msg.update(probe_state=ps.value, has_speculative_cache=(ps == CardProbeState.READY_CACHED))
                    await runtime.broadcast_all(draft_msg)
                else:
                    await broadcast_session({"latest_qa_id": decision.qa_id, "opened_new_qa": decision.opened_new_qa})
            job_epoch = runtime.session_epoch
            if decision.should_speculate_probes and runtime.is_capturing and runtime.llm_config.is_configured:
                runtime.llm.prewarm_fast_model()
            if utt.final and runtime.llm_config.is_configured and not runtime.llm_config.is_local_http:
                if decision.needs_async_topic_check and decision.qa_id:
                    schedule_triage_batch(target_session=target_session, utterance_id=utt.id, job_epoch=job_epoch)
                if (
                    target_session.config.mode == "in_person" and target_session.config.auto_diarize
                    and target_session.id not in runtime.role_orientation_checked | runtime.role_orientation_inflight
                    and not runtime.diarizer.has_manual_override
                ):
                    finals = [u for u in target_session.utterances if u.final and u.text.strip()]
                    if (len(finals) >= 8 and sum(u.speaker == "interviewer" for u in finals) >= 2
                        and sum(u.speaker == "candidate" for u in finals) >= 2 and sum(len(u.text.split()) for u in finals) >= 60):
                        spawn_bg(run_speaker_role_orientation_check(target_session, job_epoch))

        async def run_speaker_role_orientation_check(target: InterviewSession, job_epoch: int) -> None:
            sid = target.id
            if sid in runtime.role_orientation_checked or sid in runtime.role_orientation_inflight:
                return
            runtime.role_orientation_inflight.add(sid)
            try:
                res = await runtime.llm.check_speaker_role_orientation(target)
                if not runtime.is_live_session(target, job_epoch):
                    return
                runtime.role_orientation_checked.add(sid)
                if res.get("inverted") is True and res.get("confidence") == "high" and not runtime.diarizer.has_manual_override:
                    runtime.diarizer.swap_roles(mark_manual=False)
                    for u in target.utterances:
                        u.speaker = "candidate" if u.speaker == "interviewer" else "interviewer"
                    runtime.grouper.refresh_speaker_roles(target)
                    runtime.store.save(target)
                    await broadcast_session({"roles_auto_swapped": True, "roles_auto_swapped_rationale": res.get("rationale", "")})
            except Exception as exc:
                logger.warning("Speaker role-orientation background task failed: %s", exc)
            finally:
                runtime.role_orientation_inflight.discard(sid)

        def reset_triage_window(*, close_scheduling: bool = False) -> None:
            triage_state["capture_gen"] += 1
            if close_scheduling:
                triage_state["closed"] = True
            pending_triage_ids.clear()
            _cancel_nowait(triage_state.get("timer_task"))
            triage_state["timer_task"] = None

        def open_triage_window() -> None:
            triage_state["closed"] = False

        def schedule_triage_batch(*, target_session: InterviewSession, utterance_id: str, job_epoch: int) -> None:
            if triage_state["closed"]:
                return
            if utterance_id not in pending_triage_ids:
                pending_triage_ids.append(utterance_id)
            _cancel_nowait(triage_state.get("timer_task"))
            cap_gen = int(triage_state["capture_gen"])

            async def _debounce() -> None:
                with suppress(asyncio.CancelledError):
                    await asyncio.sleep(1.8)
                    if not triage_state["closed"] and triage_state["capture_gen"] == cap_gen:
                        spawn_bg(flush_triage_batch(target_session=target_session, job_epoch=job_epoch, capture_gen=cap_gen))

            triage_state["timer_task"] = spawn_bg(_debounce())

        def flush_triage_now(*, target_session: InterviewSession, job_epoch: int) -> None:
            _cancel_nowait(triage_state.get("timer_task"))
            triage_state["timer_task"] = None
            if pending_triage_ids and not triage_state["closed"]:
                spawn_bg(flush_triage_batch(target_session=target_session, job_epoch=job_epoch, capture_gen=int(triage_state["capture_gen"]), allow_ended=True))

        async def flush_triage_batch(
            *, target_session: InterviewSession, job_epoch: int, capture_gen: int, allow_ended: bool = False
        ) -> None:
            async with triage_lock:
                stale = (
                    not runtime.is_live_session(target_session, job_epoch) or triage_state["capture_gen"] != capture_gen
                    or (not allow_ended and target_session.ended_epoch_ms is not None)
                    or not runtime.llm_config.is_configured or runtime.llm_config.is_local_http
                )
                if stale:
                    if triage_state["capture_gen"] == capture_gen:
                        pending_triage_ids.clear()
                    return
                batch_ids, umap = list(pending_triage_ids), target_session.utterance_map()
                pending_triage_ids.clear()
                batch_utts = [umap[uid] for uid in batch_ids if uid in umap and umap[uid].final]
                if not batch_utts:
                    return
                plans = await runtime.llm.triage_window(target_session, batch_utts, diarize=False)
                if not plans or not runtime.is_live_session(target_session, job_epoch) or triage_state["capture_gen"] != capture_gen:
                    return
                any_changed, latest_qa = False, None
                for plan in plans:
                    res = runtime.grouper.apply_turn_triage(target_session, plan, allow_speaker_mutation=False, allow_card_split=True)
                    if res.mutated or res.queued_review_id:
                        any_changed = True
                        _log_triage_events(runtime, target_session, res, plan.utterance_id if res.mutated else None)
                        latest_qa = res.opened_new_qa_id or latest_qa
                if any_changed:
                    runtime.store.save(target_session)
                    await broadcast_session({"latest_qa_id": latest_qa, "opened_new_qa": True} if latest_qa else None)

        async def final_segment_worker() -> None:
            nonlocal final_inflight
            while True:
                item = await final_seg_queue.get()
                try:
                    if item is None:
                        return
                    final_inflight = True
                    await handle_segmented_speech(*item)
                except Exception as exc:
                    logger.exception("Final segment transcription failed")
                    await send_json({"type": "error", "message": f"Transcription error (skipped segment): {exc}"})
                finally:
                    final_inflight = False
                    final_seg_queue.task_done()

        seg_worker_task = asyncio.create_task(final_segment_worker())
        await send_json(_session_state_msg(runtime, {"addons": runtime.addons.status_dict(), "tts": runtime.tts.status_dict()}))
        await send_json({"type": "asr_status", **runtime.speech_status()})
        if runtime.asr.state in (ASRModelState.LOADING, ASRModelState.SWITCHING) or runtime.voice_embedder.status_dict()["loading"]:
            runtime.ensure_asr_watcher()

        try:
            while True:
                message = await ws.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    if capture_gate["closed"] or runtime.capturing_sender is not send_json:
                        continue
                    raw_bytes = message["bytes"]
                    try:
                        if (arch := runtime.ensure_archive()) is not None:
                            arch.append_frame(raw_bytes)
                    except OSError:
                        runtime.active_session.config.save_raw_audio = False
                        runtime.close_archive()
                        runtime.archive_failed = True
                        await broadcast_session()
                    cur_s, cur_r, cur_d = runtime.active_session, runtime.audio_router, runtime.diarizer
                    for seg in cur_r.ingest_binary_frame(raw_bytes):
                        if seg.kind == "partial":
                            spawn_bg(handle_segmented_speech(cur_s, cur_r, cur_d, seg))
                        else:
                            await final_seg_queue.put((cur_s, cur_r, cur_d, seg))
                elif message.get("text"):
                    try:
                        cmd = json.loads(message["text"])
                        if not isinstance(cmd, dict):
                            raise ValueError("WebSocket command must be a JSON object.")
                        await _handle_ws_command(
                            cmd=cmd, runtime=runtime, spawn_bg=spawn_bg, final_seg_queue=final_seg_queue,
                            send_json=send_json, broadcast_session=broadcast_session,
                            upsert_utterance_and_route=upsert_utterance_and_route, capture_gate=capture_gate,
                            reset_triage_window=reset_triage_window, open_triage_window=open_triage_window,
                            flush_triage_now=flush_triage_now,
                        )
                    except InvalidStateTransitionError as exc:
                        await send_json(exc.to_dict())
                    except OSError:
                        logger.exception("Session file operation failed")
                        await broadcast_session({"session_ended": not runtime.is_capturing, "save_failed": True})
                    except (json.JSONDecodeError, ValidationError, ValueError, TypeError) as exc:
                        logger.warning("Rejected invalid WS command: %s", exc)
                        await send_json({"type": "error", "message": f"Invalid command: {exc}"})
        except WebSocketDisconnect:
            pass
        finally:
            runtime.ws_senders.discard(send_json)
            flushed_triage = False
            async with runtime.capture_lifecycle_lock():
                was_owner = runtime.capturing_sender is send_json
                do_flush = was_owner and not capture_gate["closed"]
                cur_s, cur_r, cur_d, cur_epoch = runtime.active_session, runtime.audio_router, runtime.diarizer, runtime.session_epoch
                if do_flush:
                    capture_gate["closed"] = True
                try:
                    if do_flush and runtime.vad_runtime.is_ready:
                        for seg in cur_r.flush_all():
                            await final_seg_queue.put((cur_s, cur_r, cur_d, seg))
                    await final_seg_queue.put(None)
                    await seg_worker_task
                    if do_flush:
                        flush_triage_now(target_session=cur_s, job_epoch=cur_epoch)
                        triage_state["closed"], flushed_triage = True, True
                finally:
                    if do_flush or was_owner or (not runtime.ws_senders and runtime.capturing_sender is None):
                        runtime.pause_or_end_capture(mark_ended=False)
                        if do_flush and (cur_s.utterances or cur_s.elapsed_capture_ms > 0):
                            runtime.store.save(cur_s)
                        await runtime.release_warm_spare_quietly()
                if do_flush and runtime.ws_senders:
                    await broadcast_session()
            if not flushed_triage:
                reset_triage_window(close_scheduling=True)

    def _serve_worker(filename: str, not_found: str, csp: str) -> FileResponse:
        worker_path = STATIC_DIR / filename
        if not worker_path.is_file():
            raise HTTPException(404, detail=not_found)
        return FileResponse(
            path=worker_path, media_type="application/javascript; charset=utf-8",
            headers={"Content-Security-Policy": csp, "Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"},
        )

    @app.get("/static/js_sandbox_worker.js")
    async def serve_js_sandbox_worker() -> FileResponse:
        return _serve_worker(
            "js_sandbox_worker.js", "JS sandbox worker not found.",
            "default-src 'none'; script-src 'unsafe-eval'; connect-src 'none'; worker-src 'none'; child-src 'none';",
        )

    @app.get("/static/py_sandbox_worker.js")
    async def serve_py_sandbox_worker(request: Request) -> FileResponse:
        scheme = "https" if request.url.scheme == "https" else "http"
        netloc = re.sub(r"[^A-Za-z0-9._:\[\]-]", "", request.url.netloc or "")
        p = f"{scheme}://{netloc}/api/addons/pyodide/" if netloc else "'none'"
        return _serve_worker(
            "py_sandbox_worker.js", "Python sandbox worker not found.",
            f"default-src 'none'; script-src {p} 'unsafe-eval' 'wasm-unsafe-eval'; connect-src {p}; worker-src 'none'; child-src 'none';",
        )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def root_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


def _log_triage_events(runtime: AppRuntime, session: InterviewSession, apply_res: Any, fallback_uid: str | None) -> None:
    umap = session.utterance_map()
    for uid in (apply_res.split_utterance_ids or ([fallback_uid] if fallback_uid else [])):
        if uid in umap:
            runtime.store.append_utterance_event(session.id, umap[uid])


def _require_allowed_event(runtime: AppRuntime, event: str) -> None:
    phase_str, allowed, blocked = runtime.current_phase_and_actions()
    if event not in allowed:
        raise InvalidStateTransitionError(
            machine="session_phase", current_state=phase_str, event=event, allowed_events=allowed,
            remediation=blocked.get(event, f"Event '{event}' is not permitted in state '{phase_str}'."),
        )


def _require_capture_owner(runtime: AppRuntime, send_json: Any, event: str, remediation: str) -> None:
    if runtime.is_other_capture_owner(send_json):
        phase_str, allowed, _ = runtime.current_phase_and_actions()
        raise InvalidStateTransitionError(
            machine="session_phase", current_state=phase_str, event=event, allowed_events=allowed, remediation=remediation
        )


async def _apply_full_regroup(runtime: AppRuntime, target: InterviewSession, job_epoch: int, sig: tuple[Any, ...], *, save: bool) -> bool | None:
    boundaries = await runtime.llm.regroup_cards_full_context(target)
    if not runtime.is_live_session(target, job_epoch):
        return None
    applied = bool(boundaries and runtime.grouper.apply_regroup_boundaries(target, boundaries))
    if applied:
        runtime.regrouped_signature[target.id] = sig
        if save:
            runtime.store.save(target)
    return applied


async def _handle_ws_command(
    *, cmd: dict[str, Any], runtime: AppRuntime, spawn_bg: Any, final_seg_queue: asyncio.Queue[Any],
    send_json: Any, broadcast_session: Any, upsert_utterance_and_route: Any,
    capture_gate: dict[str, bool] | None = None, reset_triage_window: Any = None,
    open_triage_window: Any = None, flush_triage_now: Any = None,
) -> None:
    action = str(cmd.get("type", ""))
    sess = runtime.active_session

    if action == "new_session":
        async with runtime.capture_lifecycle_lock():
            _require_capture_owner(runtime, send_json, "new_session", "Another tab is actively recording — stop capture there before starting a new interview.")
            if reset_triage_window:
                reset_triage_window(close_scheduling=False)
            if open_triage_window:
                open_triage_window()
            runtime.switch_session(InterviewSession(config=SessionConfig.model_validate({**runtime.active_session.config.model_dump(), **dict(cmd.get("config") or {})})))
            if capture_gate is not None:
                capture_gate["closed"] = False
        return await broadcast_session()

    if action == "retry_save":
        runtime.store.save(sess)
        return await broadcast_session()

    if action == "configure_session":
        async with runtime.capture_lifecycle_lock():
            _require_capture_owner(runtime, send_json, action, "Change recording settings in the tab that started capture.")
            sess = runtime.active_session
            cfg = SessionConfig.model_validate({**sess.config.model_dump(), **(cmd.get("config") or {})})
            if runtime.is_capturing and cfg.mode != sess.config.mode:
                phase, allowed, _ = runtime.current_phase_and_actions()
                raise InvalidStateTransitionError(
                    machine="session_phase", current_state=phase, event=action, allowed_events=allowed,
                    remediation="Stop recording before switching capture modes.",
                )
            sess.config, runtime.audio_router.mode = cfg, cfg.mode
            runtime.grouper.sync_card_kinds(sess)
            if not cfg.save_raw_audio:
                runtime.close_archive()
            if sess.utterances:
                runtime.store.save(sess)
        return await broadcast_session()

    if action == "start_capture":
        async with runtime.capture_lifecycle_lock():
            if capture_gate is not None and runtime.capturing_sender is not send_json:
                capture_gate["closed"] = True
            _require_capture_owner(runtime, send_json, action, "Recording is already active in another tab.")
            if not runtime.vad_runtime.is_ready:
                _require_allowed_event(runtime, action)
                try:
                    await asyncio.to_thread(runtime.vad_runtime.ensure_loaded)
                except Exception as exc:
                    if capture_gate is not None:
                        capture_gate["closed"] = True
                    return await send_json({"type": "capture_error", "message": f"Speech detector (Silero VAD) could not load: {exc}"})
            _require_allowed_event(runtime, action)
            if "config" in cmd:
                sess = runtime.active_session
                cfg = SessionConfig.model_validate({**sess.config.model_dump(), **cmd["config"]})
                sess.config, runtime.audio_router.mode = cfg, cfg.mode
                runtime.grouper.sync_card_kinds(sess)
            runtime.begin_capture(owner=send_json)
            if open_triage_window:
                open_triage_window()
            runtime.llm.prewarm_fast_model()
            if capture_gate is not None:
                capture_gate["closed"] = False
        if cmd.get("ack"):
            await send_json({"type": "capture_accepted"})
        return await broadcast_session()

    if action in ("cancel_capture", "flush_and_end"):
        is_end = action == "flush_and_end"
        async with runtime.capture_lifecycle_lock():
            _require_capture_owner(
                runtime, send_json, action,
                "Only the tab that started live recording can stop capture." if is_end
                else "Only the tab that started live recording can stop or cancel capture.",
            )
            if capture_gate is not None:
                capture_gate["closed"] = True
            if is_end:
                cur_s, cur_r, cur_d = runtime.active_session, runtime.audio_router, runtime.diarizer
                for seg in cur_r.flush_all():
                    await final_seg_queue.put((cur_s, cur_r, cur_d, seg))
                await final_seg_queue.join()
                if flush_triage_now:
                    flush_triage_now(target_session=cur_s, job_epoch=runtime.session_epoch)
                runtime.pause_or_end_capture(mark_ended=True)
                await runtime.release_warm_spare_quietly()
                runtime.store.save(cur_s)
            else:
                if reset_triage_window:
                    reset_triage_window(close_scheduling=True)
                runtime.pause_or_end_capture(mark_ended=False)
                await runtime.release_warm_spare_quietly()
        return await broadcast_session({"session_ended": True} if is_end else None)

    if action == "set_manual_speaker":
        _require_capture_owner(runtime, send_json, action, "Change speakers in the tab recording the interview.")
        if (spk := cmd.get("speaker")) in ("interviewer", "candidate"):
            for seg in runtime.audio_router.set_manual_speaker(spk):
                await final_seg_queue.put((sess, runtime.audio_router, runtime.diarizer, seg))
            await runtime.broadcast_all({"type": "manual_speaker", "manual_speaker": runtime.audio_router.manual_speaker})
        return

    if action == "inject_utterance":
        spk, text, s_ms = cmd.get("speaker", "interviewer"), str(cmd.get("text", "")).strip(), int(cmd.get("start_ms", 0))
        if spk in ("interviewer", "candidate") and text:
            fields: dict[str, Any] = {"rev": int(cmd.get("rev", 1)), "final": bool(cmd.get("final", True)), "speaker": spk, "text": text, "start_ms": s_ms, "end_ms": int(cmd.get("end_ms", s_ms + 2500))}
            if cmd.get("id"):
                fields["id"] = str(cmd["id"])
            await upsert_utterance_and_route(target_session=sess, router=runtime.audio_router, utt=Utterance(**fields))
        return

    if action in ("force_new_card", "split_card", "merge_card"):
        _require_allowed_event(runtime, action)
        if action == "force_new_card":
            qa, extra = runtime.grouper.force_new_card(sess, title=str(cmd.get("title", ""))), {"opened_new_qa": True}
        elif action == "split_card":
            qa, extra = runtime.grouper.split_utterance_to_new_card(sess, qa_id=str(cmd.get("qa_id", "")), utterance_id=str(cmd.get("utterance_id", ""))), {"opened_new_qa": True}
        else:
            qa, extra = runtime.grouper.merge_with_previous(sess, qa_id=str(cmd.get("qa_id", ""))), {}
        if qa:
            runtime.store.save(sess)
            await broadcast_session({"latest_qa_id": qa.id, **extra})
        return

    if action == "update_qa_meta":
        if (qa := next((q for q in sess.qa_groups if q.id == str(cmd.get("qa_id", ""))), None)) is not None:
            if "title" in cmd and str(cmd["title"]).strip():
                qa.title, qa.title_source = str(cmd["title"]).strip(), "manual"
            if "notes" in cmd:
                qa.notes = str(cmd["notes"])
            runtime.store.save(sess)
            await broadcast_session()
        return

    if action == "flip_utterance_speaker":
        uid = str(cmd.get("utterance_id", ""))
        if (updated := runtime.grouper.flip_utterance_speaker(sess, uid)) is not None:
            runtime.diarizer.record_manual_correction(uid, updated.speaker)
            runtime.store.append_utterance_event(sess.id, updated)
            runtime.store.save(sess)
            await broadcast_session()
        return

    if action == "swap_all_speakers":
        runtime.diarizer.swap_roles(mark_manual=True)
        runtime.role_orientation_checked.add(sess.id)
        for u in sess.utterances:
            u.speaker = "candidate" if u.speaker == "interviewer" else "interviewer"
        runtime.grouper.refresh_speaker_roles(sess)
        runtime.store.save(sess)
        return await broadcast_session({"roles_swapped": True})

    if action == "resolve_review":
        rid, accept = str(cmd.get("review_id", "")), bool(cmd.get("accept", False))
        rev = next((r for r in sess.pending_reviews if r.id == rid), None)
        res = runtime.grouper.resolve_pending_review(sess, rid, accept=accept)
        if res.mutated:
            _log_triage_events(runtime, sess, res, rev.utterance_id if accept and rev else None)
            runtime.store.save(sess)
            await broadcast_session({"latest_qa_id": res.opened_new_qa_id, "opened_new_qa": True} if res.opened_new_qa_id else None)
        return

    if action == "dive_deeper":
        _require_allowed_event(runtime, "dive_deeper")
        qa_id = str(cmd.get("qa_id", ""))
        qa = next((q for q in sess.qa_groups if q.id == qa_id), None) if qa_id else (sess.qa_groups[-1] if sess.qa_groups else None)
        if qa is None:
            return await send_json({"type": "error", "message": "No Q&A card selected yet."})
        if not qa.utterance_ids:
            _, allowed, _ = runtime.current_phase_and_actions()
            raise InvalidStateTransitionError(
                machine="card_probe", current_state=CardProbeState.EMPTY.value, event="dive_deeper",
                allowed_events=allowed, remediation="Wait for at least one utterance in this card before requesting Dive Deeper.",
            )
        ps = derive_card_probe_state(sess, qa, warming_ids=runtime.warming_card_ids, loading_ids=runtime.loading_card_ids)
        if not bool(cmd.get("force_refresh", False)) and ps == CardProbeState.READY_CACHED and qa.speculative_cache is not None:
            result, qa.speculative_cache = qa.speculative_cache, None
            runtime.card_probe_gen[qa.id] = runtime.card_probe_gen.get(qa.id, 0) + 1
            qa.dive_deeper_history.append(result)
            runtime.store.save(sess)
            await runtime.broadcast_all({"type": "dive_deeper_result", "result": result.model_dump(), "cached": True})
            return await broadcast_session()
        if qa.id in runtime.loading_card_ids:
            return
        job_epoch = runtime.session_epoch
        runtime.card_probe_gen[qa.id] = runtime.card_probe_gen.get(qa.id, 0) + 1
        runtime.loading_card_ids.add(qa.id)
        await runtime.broadcast_all({"type": "dive_deeper_loading", "qa_id": qa.id})

        async def _run_dive() -> None:
            try:
                res = await runtime.llm.suggest_probes(sess, qa)
                if not runtime.is_live_session(sess, job_epoch):
                    return
                qa.speculative_cache = None
                qa.dive_deeper_history.append(res)
                runtime.store.save(sess)
                await runtime.broadcast_all({"type": "dive_deeper_result", "result": res.model_dump(), "cached": False})
            finally:
                runtime.loading_card_ids.discard(qa.id)
                if runtime.is_live_session(sess, job_epoch):
                    await broadcast_session()

        return spawn_bg(_run_dive())

    if action == "submit_self_rating":
        sess.self_rating = InterviewerSelfRating.model_validate(cmd.get("rating") or {})
        runtime.store.save(sess)
        return await broadcast_session()

    if action == "regroup_cards":
        _require_allowed_event(runtime, "regroup_cards")
        job_epoch, runtime.regroup_job = runtime.session_epoch, AsyncJobState.RUNNING
        await runtime.broadcast_all({"type": "regroup_loading"})

        async def _run_regroup() -> None:
            try:
                applied = await _apply_full_regroup(runtime, sess, job_epoch, runtime.transcript_regroup_sig(sess), save=True)
                if applied is not None:
                    runtime.regroup_job = AsyncJobState.IDLE
                    await broadcast_session({"regrouped": applied})
            except Exception:
                if runtime.is_live_session(sess, job_epoch):
                    runtime.regroup_job = AsyncJobState.ERROR
                    await broadcast_session({"regrouped": False})

        return spawn_bg(_run_regroup())

    if action == "generate_calibration":
        _require_allowed_event(runtime, "generate_calibration")
        job_epoch, regroup_first = runtime.session_epoch, bool(cmd.get("regroup_first", True))
        if cmd.get("rating"):
            sess.self_rating = InterviewerSelfRating.model_validate(cmd["rating"])
        runtime.calibration_job = AsyncJobState.RUNNING
        await runtime.broadcast_all({"type": "calibration_loading"})

        async def _run_calibration() -> None:
            try:
                cur_sig = runtime.transcript_regroup_sig(sess)
                if regroup_first and runtime.llm_config.is_configured and runtime.regrouped_signature.get(sess.id) != cur_sig:
                    if runtime.is_live_session(sess, job_epoch):
                        runtime.regroup_job = AsyncJobState.RUNNING
                    try:
                        if await _apply_full_regroup(runtime, sess, job_epoch, cur_sig, save=False) is None:
                            return
                    finally:
                        if runtime.is_live_session(sess, job_epoch):
                            runtime.regroup_job = AsyncJobState.IDLE
                delta_buf, last_flush = [], 0.0

                async def _flush_delta(now: float) -> None:
                    nonlocal last_flush
                    text, last_flush = "".join(delta_buf), now
                    delta_buf.clear()
                    await runtime.broadcast_all({"type": "calibration_delta", "session_id": sess.id, "delta": text})

                async def _on_delta(chunk: str) -> None:
                    if chunk and runtime.is_live_session(sess, job_epoch):
                        delta_buf.append(chunk)
                        now = time.monotonic()
                        if last_flush == 0.0 or (now - last_flush) >= 0.12 or sum(len(c) for c in delta_buf) >= 240:
                            await _flush_delta(now)

                snapshot = sess.model_copy(deep=True)
                evidence = snapshot.evidence_digest()
                report_md = await runtime.llm.generate_calibration_report(snapshot, on_delta=_on_delta)
                if not runtime.is_live_session(sess, job_epoch):
                    return
                if delta_buf:
                    await _flush_delta(time.monotonic())
                if not runtime.is_live_session(sess, job_epoch):
                    return
                runtime.calibration_job = AsyncJobState.IDLE
                if sess.evidence_digest() != evidence:
                    return await broadcast_session({"calibration_discarded": True})
                sess.record_calibration(report_md)
                runtime.store.save(sess)
                await runtime.broadcast_all({"type": "calibration_ready", "markdown": report_md})
                await broadcast_session()
            except Exception:
                if runtime.is_live_session(sess, job_epoch):
                    runtime.calibration_job = AsyncJobState.ERROR
                    await broadcast_session()

        spawn_bg(_run_calibration())


def _serialize_session(runtime: AppRuntime) -> dict[str, Any]:
    return _serialize_session_obj(runtime, runtime.active_session)


def _serialize_session_obj(runtime: AppRuntime, session: InterviewSession) -> dict[str, Any]:
    is_active = session.id == runtime.active_session.id
    data = session.model_dump(exclude={"calibration_evidence"})
    data["calibration_stale"] = bool(session.calibration_markdown and not session.calibration_current)
    if data["calibration_stale"]:
        data["calibration_markdown"] = None
    data["live_elapsed_ms"] = runtime.live_elapsed_ms() if is_active else session.elapsed_capture_ms
    data["metrics"] = session.compute_metrics().model_dump()
    utt_by_id = {u["id"]: u for u in data["utterances"]}
    data["warmup_resolved"] = [utt_by_id[uid] for uid in session.warmup_utterance_ids if uid in utt_by_id]
    warming, loading = (runtime.warming_card_ids, runtime.loading_card_ids) if is_active else (set(), set())
    card_states, resolved = {}, []
    for qa, qa_dict in zip(session.qa_groups, data["qa_groups"]):
        ps = derive_card_probe_state(session, qa, warming_ids=warming, loading_ids=loading)
        card_states[qa.id] = ps.value
        resolved.append({
            **qa_dict, "badge": f"{qa.badge_prefix()}{qa.index}",
            "utterances": [utt_by_id[uid] for uid in qa.utterance_ids if uid in utt_by_id],
            "probe_state": ps.value, "has_speculative_cache": ps == CardProbeState.READY_CACHED,
        })
    data["qa_groups_resolved"] = resolved
    if is_active:
        phase_str, allowed, blocked = runtime.current_phase_and_actions()
        regroup_s, calib_s = runtime.regroup_job.value, runtime.calibration_job.value
    else:
        phase = derive_session_phase(session, is_capturing=False, calibration_job=AsyncJobState.IDLE)
        allowed, blocked = compute_allowed_session_events(session, phase=phase, regroup_job=AsyncJobState.IDLE)
        phase_str, regroup_s, calib_s = phase.value, AsyncJobState.IDLE.value, AsyncJobState.IDLE.value
    violations = validate_session_invariants(session)
    data["state_machines"] = {
        "session": {"phase": phase_str, "allowed_events": allowed, "blocked_reasons": blocked},
        "jobs": {"regroup": regroup_s, "calibration": calib_s},
        "cards": card_states, "invariants_ok": not violations, "invariant_violations": violations,
    }
    return data
