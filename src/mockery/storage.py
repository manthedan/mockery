from __future__ import annotations

import contextlib
import itertools
import json
import logging
import os
import struct
import threading
import time
from pathlib import Path
from typing import Any

from .models import InterviewSession, Utterance, atomic_write_private, ensure_private_dir
from .sources import CHANNEL_CANDIDATE, CHANNEL_INTERVIEWER, CHANNEL_ROOM_MIC
from .vad import SAMPLE_RATE

logger = logging.getLogger(__name__)
WAV_HEADER_BYTES = 44
_CHANNELS = {CHANNEL_INTERVIEWER: "interviewer", CHANNEL_CANDIDATE: "candidate", CHANNEL_ROOM_MIC: "room"}

def _make_wav_header(data_size: int, sample_rate: int = SAMPLE_RATE) -> bytes:
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + data_size, b"WAVE", b"fmt ", 16, 1, 1,
        sample_rate, sample_rate * 2, 2, 16, b"data", data_size,
    )

def _atomic_write_text(path: Path, content: str) -> None:
    atomic_write_private(path, content.encode("utf-8"))

def _private_opener(path: str, flags: int) -> int:
    fd = os.open(path, flags | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(fd, 0o600)
    except OSError:
        os.close(fd)
        raise
    return fd

class SessionAudioArchive:
    """Crash-safe resumable 16kHz mono PCM WAV recorder with periodic RIFF header sync."""

    def __init__(self, sessions_dir: Path, session_id: str, *, header_sync_interval_s: float = 2.0) -> None:
        self.sessions_dir, self.session_id, self.header_sync_interval_s = sessions_dir, session_id, header_sync_interval_s
        ensure_private_dir(self.sessions_dir)
        self._streams: dict[str, list[Any]] = {}  # [fh, data_size, dirty, last_sync]
    def _sync_header(self, st: list[Any]) -> None:
        if st[2]:
            st[0].seek(0)
            st[0].write(_make_wav_header(st[1]))
            st[0].flush()
            st[0].seek(0, 2)
            st[2], st[3] = False, time.monotonic()
    def append_frame(self, payload: bytes) -> None:
        if len(payload) < 3 or (name := _CHANNELS.get(payload[0])) is None or not (pcm := payload[1 : len(payload) - (len(payload) - 1) % 2]):
            return
        if (st := self._streams.get(name)) is None:
            wav = self.sessions_dir / f"{self.session_id}_{name}.wav"
            resuming = wav.exists() and wav.stat().st_size >= WAV_HEADER_BYTES
            fh = open(wav, "r+b" if resuming else "w+b", opener=_private_opener)
            fh.seek(0, 2) if resuming else fh.write(_make_wav_header(0))
            st = self._streams[name] = [fh, max(0, fh.tell() - WAV_HEADER_BYTES) if resuming else 0, False, time.monotonic()]
        st[0].write(pcm)
        st[1], st[2] = st[1] + len(pcm), True
        if time.monotonic() - st[3] >= self.header_sync_interval_s:
            self._sync_header(st)
    def close(self) -> bool:
        saved = True
        for st in self._streams.values():
            try:
                with st[0]:
                    self._sync_header(st)
            except OSError:
                logger.exception("Could not finalize audio for session %s", self.session_id)
                saved = False
        self._streams.clear()
        return saved

class SessionStore:
    """Crash-safe session persistence: JSONL journal, atomic JSON/Markdown snapshots, and coalesced live saves."""

    def __init__(self, sessions_dir: Path) -> None:
        self.sessions_dir = sessions_dir
        ensure_private_dir(self.sessions_dir)
        self._lock, self._io_lock = threading.Lock(), threading.Lock()
        self._pending: dict[str, str] = {}
        self._unsaved: set[str] = set()
        self._worker: threading.Thread | None = None
        self.bg_write_errors, self.last_bg_write_error = 0, None
    def status(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            return {"session_id": session_id, "unsaved": session_id in self._unsaved, "errors": self.bg_write_errors}

    def _set_unsaved(self, sid: str, failed: bool) -> None:
        with self._lock:
            if failed:
                self._unsaved.add(sid)
            else:
                self._unsaved.discard(sid)

    def _jpath(self, safe_id: str) -> Path:
        return self.sessions_dir / f"{safe_id}.events.jsonl"
    def _prep(self, session: InterviewSession) -> str:
        sid = Path(session.id).name
        session.journal_offset = jp.stat().st_size if (jp := self._jpath(sid)).exists() else 0
        return sid
    def _drain_pending(self) -> None:
        while True:
            with self._io_lock:
                with self._lock:
                    if not self._pending:
                        self._worker = None
                        return
                    safe_id, payload = self._pending.popitem()
                try:
                    _atomic_write_text(self.sessions_dir / f"{safe_id}.json", payload)
                except Exception as exc:
                    with self._lock:
                        self._unsaved.add(safe_id)
                        self.bg_write_errors += 1
                        self.last_bg_write_error = f"{safe_id}: {exc}"
                    logger.exception("Background live save failed for session %s", safe_id)
                else:
                    self._set_unsaved(safe_id, False)
    def flush_pending(self) -> None:
        while True:
            with self._lock:
                if (worker := self._worker) is None:
                    return
            worker.join()
    close = flush_pending
    def append_utterance_event(self, session_id: str, utt: Utterance) -> Path:
        path = self._jpath(Path(session_id).name)
        rec = {"logged_at_ms": int(time.time() * 1000), "type": "utterance_upsert", "utterance": utt.model_dump()}
        with open(path, "ab", opener=_private_opener) as fh:
            fh.write((json.dumps(rec) + "\n").encode("utf-8"))
            fh.flush()
        return path
    def save_live(self, session: InterviewSession) -> None:
        sid, payload = self._prep(session), session.model_dump_json()
        with self._lock:
            self._pending[sid] = payload
            if self._worker is None:
                self._worker = threading.Thread(target=self._drain_pending, name="session-store-writer", daemon=True)
                self._worker.start()
    def save(self, session: InterviewSession, *, write_markdown: bool = True, indent: int | None = 2) -> tuple[Path, Path]:
        sid = self._prep(session)
        jp, mp = self.sessions_dir / f"{sid}.json", self.sessions_dir / f"{sid}.md"
        writes = [(jp, session.model_dump_json(indent=indent))]
        if write_markdown:
            m = session.compute_metrics()
            writes.extend([(mp, session.to_markdown(audience="interviewer", metrics=m)), (self.sessions_dir / f"{sid}.candidate.md", session.to_markdown(audience="candidate", metrics=m))])
        with self._io_lock:
            with self._lock:
                self._pending.pop(sid, None)
            try:
                for p, txt in writes:
                    _atomic_write_text(p, txt)
            except OSError:
                self._set_unsaved(sid, True)
                raise
            self._set_unsaved(sid, False)
        return jp, mp
    def _replay_journal_into(self, session: InterviewSession, safe_id: str, *, offset: int = 0) -> int:
        path = self._jpath(safe_id)
        if not path.exists() or offset < 0 or offset >= path.stat().st_size:
            return 0
        from .grouper import QAGrouper
        grouper, replayed = QAGrouper(), 0
        with path.open("rb") as fh:
            fh.seek(offset)
            raw_tail, new_offset = fh.read(), fh.tell()
        for raw in raw_tail.splitlines():
            with contextlib.suppress(Exception):
                if (line := raw.decode("utf-8", errors="replace").strip()) and (rec := json.loads(line)).get("type") == "utterance_upsert" and rec.get("utterance"):
                    grouper.upsert_and_route(session, Utterance.model_validate(rec["utterance"]))
                    replayed += 1
        if replayed:
            grouper.sync_card_kinds(session)
            session.journal_offset = new_offset
        return replayed
    def _recover_from_jsonl(self, safe_id: str) -> InterviewSession | None:
        session = InterviewSession(id=safe_id)
        return session if self._replay_journal_into(session, safe_id, offset=0) > 0 else None
    def load(self, session_id: str) -> InterviewSession | None:
        self.flush_pending()
        sid = Path(session_id).name
        with contextlib.suppress(Exception):
            sess = InterviewSession.model_validate_json((self.sessions_dir / f"{sid}.json").read_text(encoding="utf-8"))
            if sess.journal_offset is not None:
                self._replay_journal_into(sess, sid, offset=sess.journal_offset)
            return sess
        return self._recover_from_jsonl(sid)
    def _summary(self, sid: str) -> dict[str, Any] | None:
        data, recovered = None, False
        with contextlib.suppress(Exception):
            if isinstance(p := json.loads((self.sessions_dir / f"{sid}.json").read_text(encoding="utf-8")), dict) and p.get("id"):
                data = p
        if data is None:
            with contextlib.suppress(Exception):
                if (sess := self._recover_from_jsonl(sid)) is not None:
                    data, recovered = sess.model_dump(), True
        with contextlib.suppress(Exception):
            if data:
                calibrated = False
                if data.get("calibration_markdown"):
                    saved = InterviewSession.model_validate(data)
                    if saved.journal_offset is not None:
                        self._replay_journal_into(saved, sid, offset=saved.journal_offset)
                    calibrated = saved.calibration_current
                    data = saved.model_dump()
                cfg, utts = data.get("config") or {}, data.get("utterances") or []
                span = (max(int(u.get("end_ms", 0)) for u in utts) - min(int(u.get("start_ms", 0)) for u in utts)) if utts else 0
                return {
                    "id": str(data["id"]), "created_at_iso": str(data.get("created_at_iso", "")),
                    "role_title": str(cfg.get("role_title", "")), "interview_type": str(cfg.get("interview_type", "behavioral")),
                    "mode": str(cfg.get("mode", "remote_meet")), "qa_count": len(data.get("qa_groups") or []),
                    "duration_seconds": round(max(0.0, span / 1000.0), 1), "has_calibration": calibrated,
                    **({"recovered": True} if recovered else {}),
                }
        return None
    def list_recent(self, limit: int = 25) -> list[dict[str, Any]]:
        self.flush_pending()
        ids = {p.stem for p in self.sessions_dir.glob("*.json")} | {p.name.removesuffix(".events.jsonl") for p in self.sessions_dir.glob("*.events.jsonl")}
        return list(itertools.islice((s for sid in sorted(ids, reverse=True) if (s := self._summary(sid)) is not None), limit))
