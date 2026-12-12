from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mockery import _format_url_host, _is_loopback_host
from mockery.addons import _hf_repo_cached, _invalidate_hf_repo_cache
from mockery.asr import ASRTranscription, ParakeetEngine, parakeet_snapshot_is_complete
from mockery.models import InterviewSession, Utterance
from mockery.paths import _is_mockery_checkout, resolve_data_root
from mockery.practice import PracticeConfig, PracticeQuestionItem, PracticeSession
from mockery.profiles import CandidateProfileStore, ResumeRedactionPrefs
from mockery.redactor import RampartRedactor
from mockery.server import AppRuntime, create_app
from mockery.sources import CHANNEL_INTERVIEWER
from mockery.storage import SessionStore
from mockery.tts import LocalTTSEngine
from mockery.vad import SileroVADRuntime


def _http_scope(path: str) -> dict[str, Any]:
    return {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": path, "raw_path": path.encode(), "query_string": b"",
        "headers": [(b"host", b"127.0.0.1:8765"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 8765),
    }


def _seed_practice(tmp_path: Path, *, phase: str = "active", q_status: str = "active", debrief: dict[str, Any] | None = None) -> tuple[Any, Any, PracticeSession]:
    app = create_app(project_root=tmp_path, preload_asr=False)
    rt = app.state.runtime
    sess = PracticeSession(
        role_title="Senior Engineer", config=PracticeConfig(interview_type="behavioral"), phase=phase, debrief=debrief,
        questions=[PracticeQuestionItem(id="q_1", title="Conflict resolution", prompt="Tell me about a tough disagreement.", status=q_status)],
    )
    rt.practice_store.save(sess)
    return app, rt, sess


def _sample_debrief() -> dict[str, Any]:
    return {
        "overall_summary": "Solid answer.", "strengths": ["Clear outcome"], "focus_areas": ["Add metric"], "retry_drill": None,
        "question_reviews": [{"question_id": "q_1", "carl": {"context": "strong", "action": "strong", "result": "partial", "learning": "partial"}, "what_worked": "Good framing", "upgrade_tip": "Quantify latency"}],
    }


def test_silero_vad_runtime_is_lazy_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False
    def _boom(*_a: Any, **_kw: Any) -> str:
        nonlocal called
        called = True
        raise RuntimeError("offline")
    monkeypatch.setattr("mockery.vad.hf_hub_download", _boom)
    rt = SileroVADRuntime()
    assert rt.is_ready is False and called is False and rt.status_dict() == {"ready": False, "error": None}


def test_parakeet_stream_cleanup_does_not_block_on_inference_lock() -> None:
    engine = ParakeetEngine(model_id="mlx-community/parakeet-tdt-0.6b-v2")
    with engine._streams_lock:
        engine._streams["utt_1"], engine._streams["utt_2"] = object(), object()  # type: ignore[assignment]
    acquired, release = threading.Event(), threading.Event()
    def _hold() -> None:
        with engine._lock:
            acquired.set()
            release.wait(timeout=5.0)
    t = threading.Thread(target=_hold, daemon=True)
    t.start()
    assert acquired.wait(timeout=2.0)
    try:
        t0 = time.perf_counter()
        engine.drop_stream("utt_1")
        engine.clear_streams()
        assert time.perf_counter() - t0 < 0.25
        with engine._streams_lock:
            assert len(engine._streams) == 0
    finally:
        release.set()
        t.join(timeout=2.0)


def test_parakeet_completeness_rejects_partial_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub, repo_id = tmp_path / "hub", "mlx-community/parakeet-tdt-0.6b-v2"
    snap = hub / "models--mlx-community--parakeet-tdt-0.6b-v2" / "snapshots" / "rev123"
    refs = hub / "models--mlx-community--parakeet-tdt-0.6b-v2" / "refs"
    snap.mkdir(parents=True)
    refs.mkdir(parents=True)
    (refs / "main").write_text("rev123", encoding="utf-8")
    (snap / "config.json").write_text('{"model_type":"parakeet"}', encoding="utf-8")
    assert parakeet_snapshot_is_complete(snap) is False
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(hub))
    _invalidate_hf_repo_cache()
    assert _hf_repo_cached(repo_id, bypass_cache=True, snapshot_validator=parakeet_snapshot_is_complete) is False
    (snap / "model.safetensors").write_bytes(b"\x01\x02\x03\x04")
    assert parakeet_snapshot_is_complete(snap) is True and _hf_repo_cached(repo_id, bypass_cache=True, snapshot_validator=parakeet_snapshot_is_complete) is True


def test_parakeet_completeness_requires_exact_model_safetensors(tmp_path: Path) -> None:
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text("{}", encoding="utf-8")
    (snap / "other.safetensors").write_bytes(b"\x01\x02")
    assert parakeet_snapshot_is_complete(snap) is False
    (snap / "model.safetensors").write_bytes(b"\x01\x02")
    assert parakeet_snapshot_is_complete(snap) is True


def test_phonon_stream_startup_cancel_releases_lock(tmp_path: Path) -> None:
    tts, started, gate = LocalTTSEngine(tmp_path / "models"), threading.Event(), threading.Event()
    class _FakePhonon:
        sample_rate = 24000
        def stream(self, text: str, voice: str = "default"):
            started.set()
            gate.wait(timeout=3.0)
            for _ in range(12):
                yield np.zeros(1200, dtype=np.float32)
    tts._phonon = _FakePhonon()
    tts._phonon_installed_override = True  # type: ignore[attr-defined]
    tts.is_phonon_installed = tts.is_phonon_available = lambda: True  # type: ignore[method-assign]
    async def _run() -> None:
        task = asyncio.create_task(tts._try_phonon_stream("Synthetic test speech.", voice="default"))
        while not started.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        gate.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(_run())
    assert tts._phonon_lock.acquire(timeout=1.5)
    tts._phonon_lock.release()


def test_phonon_stream_close_before_first_read_stops_producer_and_disconnect_final_check(tmp_path: Path) -> None:
    from mockery.diarizer import OnlineTwoSpeakerDiarizer
    from mockery.routers.practice import _await_with_disconnect, _ClientDisconnectedError

    tts, yielded_count, finished = LocalTTSEngine(tmp_path / "models"), 0, threading.Event()
    class _GatedPhonon:
        sample_rate = 24000
        def stream(self, text: str, voice: str = "default"):
            nonlocal yielded_count
            try:
                for _ in range(30):
                    yielded_count += 1
                    yield np.zeros(1200, dtype=np.float32)
            finally:
                finished.set()
    tts._phonon = _GatedPhonon()
    tts.is_phonon_installed = tts.is_phonon_available = lambda: True  # type: ignore[method-assign]

    async def _run() -> None:
        opened = await tts._try_phonon_stream("Cancel before first read.", voice="default")
        assert opened is not None
        _, stream = opened
        await asyncio.sleep(0.08)
        assert not finished.is_set() and 7 <= yielded_count <= 9
        await stream.aclose()
        assert tts._phonon_lock.acquire(timeout=1.5)
        tts._phonon_lock.release()
        assert finished.is_set() and yielded_count < 12

        calls = 0
        class _Req:
            async def is_disconnected(self) -> bool:
                nonlocal calls
                calls += 1
                return calls >= 2
        async def _fast() -> str:
            await asyncio.sleep(0.01)
            return "done"
        with pytest.raises(_ClientDisconnectedError):
            await _await_with_disconnect(_Req(), _fast())  # type: ignore[arg-type]

    asyncio.run(_run())

    class _StubEmbedder:
        is_ready = True
        def embed_one(self, audio: np.ndarray) -> np.ndarray:
            v = np.zeros(8, dtype=np.float32)
            v[0] = 1.0
            return v
    diar = OnlineTwoSpeakerDiarizer(_StubEmbedder())  # type: ignore[arg-type]
    short = np.full(8000, 0.2, dtype=np.float32)
    segs1 = diar.diarize_segment(short, 0, 500, default_speaker="interviewer")
    assert len(segs1) == 1
    diar.bind_utterance("utt_short", segs1[0])
    diar.record_manual_correction("utt_short", "candidate")
    segs2 = diar.diarize_segment(short, 600, 1100, default_speaker="interviewer")
    assert len(segs2) == 1 and segs2[0].speaker == "candidate"

    fifo_dir = tmp_path / "fifo_snap"
    fifo_dir.mkdir()
    os.mkfifo(fifo_dir / "config.json")
    (fifo_dir / "model.safetensors").write_bytes(b"weights")
    assert parakeet_snapshot_is_complete(fifo_dir) is False


def test_profile_resume_upload_clears_unredacted_values_and_blocks_stale_prefs(tmp_path: Path) -> None:
    redactor = RampartRedactor()
    store = CandidateProfileStore(tmp_path / "profiles", redactor)
    p1 = store.set_resume(filename="resume_a.txt", raw_text="Jordan Taylor\nsample@example.invalid\nBuilt distributed caches at Acme Corp.")
    assert p1 is not None
    email_span = next((s for s in p1.spans if s.get("label") == "EMAIL"), None)
    assert email_span is not None
    toggled = store.toggle_span_redaction(email_span["id"])
    assert toggled is not None and "sample@example.invalid" in toggled.redacted_text and toggled.prefs.unredacted_values

    p2 = store.set_resume(filename="resume_b.txt", raw_text="Jordan Taylor\nsample@example.invalid\nLed ML platform migration.")
    assert p2 is not None and p2.prefs.unredacted_values == [] and "sample@example.invalid" not in p2.redacted_text

    entered_b, proceed_b, entered_p, proceed_p, orig_redact = threading.Event(), threading.Event(), threading.Event(), threading.Event(), redactor.redact
    def _controlled_redact(text: str, **kw: Any):
        if "RESUME_NEW_B" in text:
            entered_b.set()
            proceed_b.wait(timeout=3.0)
        elif "Led ML platform migration." in text:
            entered_p.set()
            proceed_p.wait(timeout=3.0)
        return orig_redact(text, **kw)
    redactor.redact = _controlled_redact  # type: ignore[method-assign]
    t_up = threading.Thread(target=lambda: store.set_resume(filename="b.txt", raw_text="RESUME_NEW_B senior engineer"), daemon=True)
    t_up.start()
    assert entered_b.wait(timeout=2.0)
    t_pr = threading.Thread(target=lambda: store.update_redaction_prefs(ResumeRedactionPrefs(keep_location=False)), daemon=True)
    t_pr.start()
    assert entered_p.wait(timeout=2.0)
    proceed_b.set()
    t_up.join(timeout=3.0)
    proceed_p.set()
    t_pr.join(timeout=3.0)
    assert store.state.resume is not None and store.state.resume.filename == "b.txt" and "RESUME_NEW_B" in store.state.resume.raw_text


def test_storage_list_recent_includes_journal_only_and_corrupt_snapshots(tmp_path: Path) -> None:
    store, sid = SessionStore(tmp_path / "sessions"), "20261122_120000_crashrec"
    store.append_utterance_event(sid, Utterance(id="utt_01", rev=1, final=True, speaker="candidate", text="We migrated our queue workers to bounded backpressure.", start_ms=1000, end_ms=5500))
    assert any(item["id"] == sid and item.get("recovered") is True for item in store.list_recent())
    (tmp_path / "sessions" / f"{sid}.json").write_text("{corrupt json", encoding="utf-8")
    assert any(item["id"] == sid and item.get("recovered") is True for item in store.list_recent())


def test_list_recent_isolates_unreadable_recovery_journal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = SessionStore(tmp_path / "sessions")
    store.save(InterviewSession(id="20261122_120001_good"))
    (tmp_path / "sessions" / "20261122_120002_bad.events.jsonl").write_text('{"type":"utterance_upsert"}\n', encoding="utf-8")
    orig_recover = store._recover_from_jsonl
    monkeypatch.setattr(store, "_recover_from_jsonl", lambda sid: (_ for _ in ()).throw(PermissionError("unreadable journal")) if sid == "20261122_120002_bad" else orig_recover(sid))
    assert [item["id"] for item in store.list_recent()] == ["20261122_120001_good"]


def test_resolve_data_root_ignores_unrelated_pyproject(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    other = tmp_path / "unrelated_project"
    other.mkdir()
    (other / "pyproject.toml").write_text('[project]\nname = "other-app"\n', encoding="utf-8")
    (other / ".env.local").write_text("SECRET=1\n", encoding="utf-8")
    monkeypatch.delenv("MOCKERY_HOME", raising=False)
    monkeypatch.chdir(other)
    assert _is_mockery_checkout(other) is False and resolve_data_root() != other
    fake = tmp_path / "mockery_checkout"
    (fake / "src" / "mockery").mkdir(parents=True)
    (fake / "pyproject.toml").write_text('[project]\nname = "mockery"\n', encoding="utf-8")
    monkeypatch.chdir(fake)
    assert _is_mockery_checkout(fake) is True and resolve_data_root() == fake


def test_cli_loopback_and_ipv6_url_helpers() -> None:
    assert all(_is_loopback_host(h) for h in ("127.0.0.1", "127.0.0.2", "localhost", "::1", "[::1]"))
    assert all(not _is_loopback_host(h) for h in ("0.0.0.0", "192.168.1.25"))
    assert all(_format_url_host(raw) == exp for raw, exp in (("127.0.0.1", "127.0.0.1"), ("::1", "[::1]"), ("0.0.0.0", "127.0.0.1"), ("::", "127.0.0.1")))


def test_switch_session_replaces_diarizer_instance_sharing_embedder(tmp_path: Path) -> None:
    rt = AppRuntime(tmp_path)
    old_diarizer, old_embedder = rt.diarizer, rt.voice_embedder
    rt.switch_session(InterviewSession())
    assert rt.diarizer is not old_diarizer and rt.diarizer.embedder is old_embedder


def test_rampart_uninstall_preserves_existing_redacted_resume(tmp_path: Path) -> None:
    app = create_app(project_root=tmp_path, preload_asr=False)
    rt = app.state.runtime
    rt.profiles.set_resume(filename="resume.txt", raw_text="Alex Rivera worked at Nebulon Labs on telemetry.")
    assert rt.profiles.state.resume is not None
    rt.profiles.state.resume.redacted_text = "[PERSON_1] worked at [ORG_1] on telemetry."
    rt.profiles.state.resume.engine, rt.profiles.state.resume.redacted_count = "rampart_onnx", 2
    rt.addons.get_pack_spec = lambda pid: {"id": pid, "state": "installed", "allowed_events": ["uninstall"], "blocked_reasons": {}}  # type: ignore[method-assign]
    async def _fake_uninstall(_pid: str) -> dict[str, Any]:
        return rt.addons.status_dict()
    rt.addons.uninstall_pack = _fake_uninstall  # type: ignore[method-assign]
    assert TestClient(app).delete("/api/addons/rampart_pii").status_code == 200
    assert rt.profiles.state.resume.redacted_text == "[PERSON_1] worked at [ORG_1] on telemetry." and rt.profiles.state.resume.engine == "rampart_onnx"


def test_ws_owner_disconnect_flushes_trailing_audio_and_saves(tmp_path: Path) -> None:
    app = create_app(project_root=tmp_path, preload_asr=False)
    rt = app.state.runtime
    rt.vad_runtime._session = object()  # type: ignore[assignment]
    rt.vad_runtime.step = lambda frame, state: (0.95, state)  # type: ignore[method-assign]
    rt.asr.transcribe_pcm = lambda pcm: ASRTranscription(text="Trailing spoken answer captured on disconnect.", inference_ms=5.0, audio_duration_ms=len(pcm) / 16.0)  # type: ignore[method-assign]
    tone = (np.sin(np.linspace(0, 40 * np.pi, 8192)) * 12000).astype(np.int16).tobytes()
    with TestClient(app).websocket_connect("/ws/session") as ws:
        sid = ws.receive_json()["session"]["id"]
        ws.receive_json()  # asr_status
        ws.send_json({"type": "start_capture"})
        ws.receive_json()  # session_state
        ws.send_bytes(bytes([CHANNEL_INTERVIEWER]) + tone)
        ws.send_json({"type": "set_manual_speaker", "speaker": "interviewer"})
        ws.receive_json()
        ws.close()
    loaded = rt.store.load(sid)
    assert loaded is not None and any("Trailing spoken answer" in u.text for u in loaded.utterances) and rt.is_capturing is False


@pytest.mark.parametrize("form", ["NFC", "NFD"])
def test_rules_redactor_detects_unicode_header_name(form: str) -> None:
    nfc, nfd = unicodedata.normalize("NFC", "María Núñez"), unicodedata.normalize("NFD", "María Núñez")
    text = f"{nfc}\nSenior Distributed Systems Engineer\nBuilt low-latency RPC gateways." if form == "NFC" else f"{nfd}\nStaff Infrastructure Engineer\nSummary: {nfc} designed multi-region failover."
    res = RampartRedactor().redact(text, use_rampart=False)
    assert nfc not in res.redacted_text and (form == "NFC" or nfd not in res.redacted_text) and any(sp.get("label") == "PERSON_NAME" for sp in res.spans)


def test_stale_tab_resume_toggle_rejected_with_409(tmp_path: Path) -> None:
    app = create_app(project_root=tmp_path, preload_asr=False)
    client = TestClient(app)
    r1 = client.post("/api/profile/resume/text", json={"filename": "a.txt", "text": "Alex Rivera\nfirst@example.invalid\nEngineer"})
    r2 = client.post("/api/profile/resume/text", json={"filename": "b.txt", "text": "Sam Patel\nsecond@example.invalid\nEngineer"})
    assert r1.status_code == 200 and r2.status_code == 200 and r1.json()["resume"]["doc_id"] != r2.json()["resume"]["doc_id"]
    stale = client.post(f"/api/profile/resume/toggle/{r1.json()['resume']['spans'][0]['id']}?doc_id={r1.json()['resume']['doc_id']}")
    assert stale.status_code == 409 and "second@example.invalid" not in app.state.runtime.profiles.resume_for_llm()


def test_loopback_host_127_0_0_2_and_lan_semicolon_token(tmp_path: Path) -> None:
    c1 = TestClient(create_app(project_root=tmp_path / "h", preload_asr=False))
    assert c1.get("/api/machines", headers={"Host": "127.0.0.2:8765"}).status_code == 200
    assert c1.get("/api/machines", headers={"Host": "evil.example:8765"}).status_code == 403
    c2 = TestClient(create_app(project_root=tmp_path / "t", auth_token="abc;def=ghi", preload_asr=False))
    assert c2.get("/api/machines", params={"token": "abc;def=ghi"}).status_code == 200 and c2.get("/api/machines").status_code == 200


@pytest.mark.parametrize("cancel_on_close", [False, True])
def test_tts_stream_releases_semaphore_on_header_disconnect(tmp_path: Path, cancel_on_close: bool) -> None:
    app = create_app(project_root=tmp_path, preload_asr=False)
    rt, closed_count = app.state.runtime, 0
    class _FakeStream:
        def __aiter__(self):
            return self
        async def __anext__(self) -> bytes:
            return b"\x00\x00" * 64
        async def aclose(self) -> None:
            nonlocal closed_count
            closed_count += 1
            if cancel_on_close:
                raise asyncio.CancelledError()
    async def _fake_open(*_a: Any, **_kw: Any):
        return ("phonon", 24000, _FakeStream())
    rt.tts.open_pcm_stream = _fake_open  # type: ignore[method-assign]
    async def _run() -> None:
        async def _send_fail(_m: dict[str, Any]) -> None:
            raise RuntimeError("client disconnected before response headers")
        scope = _http_scope("/api/tts/stream")
        for _ in range(3):
            sent = False
            async def _recv() -> dict[str, Any]:
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": b'{"text":"hello"}', "more_body": False}
                return {"type": "http.disconnect"}
            with pytest.raises(RuntimeError):
                await app(scope, _recv, _send_fail)
        assert rt._tts_sem._value == 2 and closed_count == 3
    asyncio.run(_run())


def test_failed_vad_closes_gate_and_stops_packet_spam(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app(project_root=tmp_path, preload_asr=False)
    rt, calls = app.state.runtime, 0
    def _fail_vad() -> Any:
        nonlocal calls
        calls += 1
        raise RuntimeError("offline VAD missing")
    monkeypatch.setattr(rt.vad_runtime, "ensure_loaded", _fail_vad)
    pcm = np.zeros(1600, dtype=np.int16).tobytes()
    with TestClient(app).websocket_connect("/ws/session") as ws:
        ws.receive_json()
        ws.receive_json()
        ws.send_json({"type": "start_capture"})
        assert ws.receive_json()["type"] == "capture_error"
        ws.send_bytes(bytes([CHANNEL_INTERVIEWER]) + pcm)
        ws.send_bytes(bytes([CHANNEL_INTERVIEWER]) + pcm)
        ws.send_json({"type": "set_manual_speaker", "speaker": "interviewer"})
        assert ws.receive_json()["type"] == "manual_speaker"
    assert calls == 1


@pytest.mark.parametrize("payload", [
    {"type": "new_session", "config": {}}, {"type": "cancel_capture"}, {"type": "flush_and_end"},
    {"type": "start_capture", "ack": True}, {"type": "configure_session", "config": {"save_raw_audio": True}},
])
def test_non_owner_tab_cannot_hijack_cancel_or_flush_active_capture(tmp_path: Path, payload: dict[str, Any]) -> None:
    app = create_app(project_root=tmp_path, preload_asr=False)
    rt = app.state.runtime
    rt.vad_runtime._session = object()  # type: ignore[assignment]
    client = TestClient(app)
    with client.websocket_connect("/ws/session") as ws1, client.websocket_connect("/ws/session") as ws2:
        for ws in (ws1, ws2):
            ws.receive_json()
            ws.receive_json()
        ws1.send_json({"type": "start_capture"})
        orig_id = ws1.receive_json()["session"]["id"]
        ws2.receive_json()
        ws2.send_json(payload)
        assert ws2.receive_json()["type"] == "transition_rejected" and rt.active_session.id == orig_id and rt.is_capturing is True


def test_practice_debrief_records_final_answer_directly_without_turn_call(tmp_path: Path) -> None:
    app, rt, sess = _seed_practice(tmp_path)
    seen_turns: list[dict[str, Any]] = []
    async def _fake_debrief(**kw: Any) -> dict[str, Any]:
        seen_turns.extend(kw.get("turns") or [])
        return _sample_debrief()
    rt.llm.generate_practice_debrief = _fake_debrief  # type: ignore[method-assign]
    resp = TestClient(app).post(f"/api/practice/{sess.id}/debrief", json={"final_answer": "I aligned both teams around shared SLO latency budgets.", "expected_question_id": "q_1"})
    assert resp.status_code == 200 and any("shared SLO latency budgets" in t["text"] for t in seen_turns) and resp.json()["session"]["phase"] == "completed"


def test_practice_turn_real_asgi_disconnect_cancels_and_does_not_commit(tmp_path: Path) -> None:
    app, rt, sess = _seed_practice(tmp_path)
    llm_started, llm_cancelled = asyncio.Event(), False
    async def _slow_reply(**_kw: Any) -> dict[str, Any]:
        nonlocal llm_cancelled
        llm_started.set()
        try:
            await asyncio.sleep(5.0)
            return {"interviewer_reply": "Should never commit", "should_advance": False}
        except asyncio.CancelledError:
            llm_cancelled = True
            raise
    rt.llm.generate_practice_interviewer_reply = _slow_reply  # type: ignore[method-assign]
    async def _run() -> None:
        body_bytes, body_sent, disconnect_ev, statuses = json.dumps({"text": "Cancelled answer", "expected_question_id": "q_1"}).encode(), False, asyncio.Event(), []
        async def _recv() -> dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await disconnect_ev.wait()
            return {"type": "http.disconnect"}
        async def _send(msg: dict[str, Any]) -> None:
            if msg.get("type") == "http.response.start":
                statuses.append(int(msg["status"]))
        req_task = asyncio.create_task(app(_http_scope(f"/api/practice/{sess.id}/turn"), _recv, _send))
        await asyncio.wait_for(llm_started.wait(), timeout=2.0)
        disconnect_ev.set()
        await asyncio.wait_for(req_task, timeout=2.0)
        reloaded = rt.practice_store.get(sess.id)
        assert llm_cancelled is True and statuses == [499] and reloaded is not None and reloaded.turns == []
    asyncio.run(_run())


def test_practice_debrief_final_answer_rejects_stale_q_and_avoids_503_duplication(tmp_path: Path) -> None:
    app, rt, sess = _seed_practice(tmp_path)
    client, attempts = TestClient(app), 0
    assert client.post(f"/api/practice/{sess.id}/debrief", json={"final_answer": "My final answer", "expected_question_id": "q_wrong"}).status_code == 409
    async def _flaky_debrief(**_kw: Any) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient provider 503")
        return _sample_debrief()
    rt.llm.generate_practice_debrief = _flaky_debrief  # type: ignore[method-assign]
    assert client.post(f"/api/practice/{sess.id}/debrief", json={"final_answer": "My final answer", "expected_question_id": "q_1"}).status_code == 503
    assert client.post(f"/api/practice/{sess.id}/debrief", json={"final_answer": "My final answer", "expected_question_id": "q_1"}).status_code == 200
    reloaded = rt.practice_store.get(sess.id)
    assert reloaded is not None and len([t for t in reloaded.turns if t.text == "My final answer"]) == 1


def test_completed_debrief_rejects_new_final_answer_with_409(tmp_path: Path) -> None:
    app, _rt, sess = _seed_practice(tmp_path, phase="completed", q_status="completed", debrief={"overall_summary": "Done", "question_reviews": []})
    client = TestClient(app)
    assert client.post(f"/api/practice/{sess.id}/debrief", json={}).status_code == 200
    assert client.post(f"/api/practice/{sess.id}/debrief", json={"final_answer": "Unsaved answer from another tab", "expected_question_id": "q_1"}).status_code == 409


def test_workspace_stale_tabs_and_lost_acknowledgement(tmp_path: Path) -> None:
    app, rt, session = _seed_practice(tmp_path)
    client = TestClient(app)
    base = f"/api/practice/{session.id}"
    payload = {"workspace_context": {"code": "print(2)"}, "expected_workspace_revision": 0}
    for _ in range(2):
        assert client.post(f"{base}/workspace", json=payload).json()["workspace_revision"] == 1
    for route in ("workspace", "hint", "turn", "debrief"):
        stale = {**payload, "workspace_context": {"code": "print(1)"}, "text": "Synthetic turn", "final_answer": "Synthetic answer"}
        conflict = client.post(f"{base}/{route}", json=stale)
        assert conflict.status_code == 409
        assert conflict.json()["detail"]["workspace_context"] == payload["workspace_context"]
    assert rt.practice_store.get(session.id).workspace_context == payload["workspace_context"]
