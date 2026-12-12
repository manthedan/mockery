"""Synthetic, offline speech scheduling and wire format tests."""

import json

import numpy as np
from fastapi.testclient import TestClient

from mockery.models import QAGroup, Utterance
from mockery.server import _compact_session_frame, _session_state_msg, create_app
from mockery.state_machines import ASRModelState
from mockery.vad import FRAME_MS, FRAME_SAMPLES, ChannelVADSegmenter


def test_earlier_first_draft_preserves_final_and_later_cadence():
    class Speaking:
        def step(self, frame, state):
            return 1, state

    audio = np.full(150 * FRAME_SAMPLES, 0.25, dtype=np.float32)
    baseline = ChannelVADSegmenter(Speaking(), first_partial_ms=1250)
    live = ChannelVADSegmenter(Speaking())
    old, new = baseline.push_float32(audio), live.push_float32(audio)
    assert old[0].end_ms - new[0].end_ms == 16 * FRAME_MS
    assert new[1].end_ms - new[0].end_ms == old[1].end_ms - old[0].end_ms
    np.testing.assert_array_equal(baseline.flush().audio, live.flush().audio)


def test_offline_check_needs_models_for_selected_mode(tmp_path, monkeypatch):
    app = create_app(tmp_path, preload_asr=False)
    rt = app.state.runtime
    rt.asr.state = ASRModelState.READY
    calls = []
    monkeypatch.setattr(rt.asr, "transcribe_pcm", lambda clip: calls.append(len(clip)))
    with TestClient(app) as client:
        ready = client.get("/api/status").json()["offline_ready"]
        assert ready == {"practice_transcription": True, "remote_meet": False, "in_person": False}
        assert client.post("/api/asr/check?mode=remote_meet").status_code == 409
        rt.vad_runtime._session = object()
        monkeypatch.setattr(rt.vad_runtime, "step", lambda frame, state: (0, state))
        assert client.post("/api/asr/check?mode=remote_meet").json()["ok"]
        assert client.post("/api/asr/check?mode=in_person").status_code == 409
        assert calls == [16000]
        rt.begin_capture()
        assert client.post("/api/asr/check?mode=remote_meet").status_code == 409


def test_compact_frames_share_utterances_and_keep_legacy_http(tmp_path):
    app = create_app(tmp_path, preload_asr=False)
    rt = app.state.runtime
    s = rt.active_session
    s.utterances = [
        Utterance(id=f"utt_{i}", speaker="interviewer" if i % 2 else "candidate",
                  text="We deployed a rollback after we discovered the issue in our synthetic payment pipeline.",
                  start_ms=i * 6000, end_ms=(i + 1) * 6000)
        for i in range(600)
    ]
    s.qa_groups = [
        QAGroup(index=i + 1, title=f"Question {i}", utterance_ids=[u.id for u in s.utterances[i * 20:(i + 1) * 20]])
        for i in range(30)
    ]
    legacy = _session_state_msg(rt)
    compact = _compact_session_frame(legacy)
    assert len(json.dumps(compact)) < len(json.dumps(legacy)) * 0.6
    assert len(legacy["session"]["qa_groups_resolved"][0]["utterances"]) == 20
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session?compact=1") as ws:
            msg = ws.receive_json()
            assert msg["compact"] and "qa_groups_resolved" not in msg["session"]
            assert msg["session"]["qa_groups"][0]["badge"] == "Q1"
            assert msg["session"]["qa_groups"][0]["utterance_ids"][0] == "utt_0"
            assert len(msg["session"]["utterances"]) == 600
        assert "qa_groups_resolved" in client.get("/api/status").json()["session"]


def test_final_decode_takes_priority_over_new_drafts(tmp_path, monkeypatch):
    import threading

    from mockery.asr import ASRTranscription
    from mockery.sources import SegmentedSpeech

    app = create_app(tmp_path, preload_asr=False)
    rt = app.state.runtime
    rt.vad_runtime._session = object()
    rt.asr.state = ASRModelState.READY
    started, finish = threading.Event(), threading.Event()
    drafts = []
    silence = np.zeros(16000, np.float32)

    def decode(clip):
        started.set()
        assert finish.wait(timeout=5)
        return ASRTranscription("We changed the retry policy.", 1, 1000)

    def segments(data):
        return [SegmentedSpeech("utt_test", 1, "final" if data == b"final" else "partial", "candidate", silence, 0, 1000)]

    monkeypatch.setattr(rt.audio_router, "ingest_binary_frame", segments)
    monkeypatch.setattr(rt.asr, "transcribe_pcm", decode)
    monkeypatch.setattr(rt.asr, "transcribe_pcm_partial", lambda uid, clip: drafts.append(uid))
    with TestClient(app) as client, client.websocket_connect("/ws/session") as ws:
        ws.receive_json()
        ws.receive_json()
        ws.send_json({"type": "start_capture"})
        ws.receive_json()
        ws.send_bytes(b"final")
        try:
            assert started.wait(timeout=3)
            ws.send_bytes(b"draft")
            ws.send_json({"type": "set_manual_speaker", "speaker": "interviewer"})
            assert ws.receive_json()["type"] == "manual_speaker"
        finally:
            finish.set()
        assert ws.receive_json()["session"]["utterances"][0]["final"]
    assert not drafts
