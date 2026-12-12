from __future__ import annotations

import asyncio
import contextlib
import json
import stat
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from parakeet_mlx.audio import get_logmel
from starlette.websockets import WebSocketDisconnect

import mockery.asr as asr_mod
from mockery.asr import CONTROL_TOKEN_RE, WHITESPACE_RE, ParakeetEngine, _FixedRotatingConformerCache
from mockery.diarizer import (
    _FBANK_EPS, _HAMMING_WIN_400, DiarizedSubSegment, OnlineTwoSpeakerDiarizer,
    WeSpeakerEmbedder, _build_kaldi_mel_filterbank, extract_kaldi_fbank80,
)
from mockery.grouper import QAGrouper, make_concise_title
from mockery.llm import (
    LLMRuntimeConfig, _extract_json_object, _fast_extra_body, _parse_agy_model_spec, _resolve_omlx_probe_target,
)
from mockery.models import (
    DiveDeeperResponse, InterviewSession, ProbeSuggestion, SessionConfig, TurnSegment, TurnTriagePlan, Utterance,
)
from mockery.paths import resolve_data_root
from mockery.server import create_app
from mockery.sources import CHANNEL_INTERVIEWER, CHANNEL_ROOM_MIC, CrossChannelBleedFilter, SessionAudioRouter
from mockery.state_machines import (
    AsyncJobState, CardProbeState, SessionPhase, VADTurnState,
    compute_allowed_session_events, derive_card_probe_state, derive_session_phase, validate_session_invariants,
)
from mockery.storage import SessionAudioArchive, SessionStore
from mockery.vad import FRAME_MS, FRAME_SAMPLES, ChannelVADSegmenter, SileroVADRuntime


def _synthesize_pcm16(text: str, *, voice: str | None = None, trailing_silence_s: float = 0.9) -> bytes:
    """Use macOS native `say` + `ffmpeg` to generate genuine 16kHz spoken int16 PCM."""
    with tempfile.TemporaryDirectory() as tmp:
        aiff_path = Path(tmp) / "speech.aiff"
        subprocess.run(["say", *(["-v", voice] if voice else []), "-o", str(aiff_path), text], check=True)
        cmd = [
            "ffmpeg", "-nostdin", "-i", str(aiff_path),
            "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", "16000", "-",
        ]
        raw_pcm = subprocess.run(cmd, capture_output=True, check=True).stdout
    if trailing_silence_s > 0:
        return raw_pcm + np.zeros(int(16000 * trailing_silence_s), dtype=np.int16).tobytes()
    return raw_pcm


def _synth_f32(text: str, *, voice: str | None = None, trailing_silence_s: float = 0.0) -> np.ndarray:
    pcm = _synthesize_pcm16(text, voice=voice, trailing_silence_s=trailing_silence_s)
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def _diarize(diarizer: OnlineTwoSpeakerDiarizer, audio: np.ndarray, start_ms: int) -> list[DiarizedSubSegment]:
    return diarizer.diarize_segment(audio, start_ms, start_ms + int(len(audio) / 16))


def _make_app(root: Path, **kw: Any) -> tuple[Any, TestClient]:
    app = create_app(project_root=root, preload_asr=False, **kw)
    return app, TestClient(app)


class _WS:
    def __init__(self, ws: Any, init: dict[str, Any]) -> None:
        self.ws, self.init = ws, init

    def cmd(self, cmd_type: str, *, recv: bool = True, **payload: Any) -> Any:
        self.ws.send_json({"type": cmd_type, **payload})
        return self.ws.receive_json() if recv else None

    def inject(self, speaker: str, text: str, start_ms: int, end_ms: int, *, recv: bool = True, **kw: Any) -> Any:
        return self.cmd(
            "inject_utterance", recv=recv, speaker=speaker, text=text, start_ms=start_ms, end_ms=end_ms, **kw
        )

    def calib(self, rating: dict[str, Any], **extra: Any) -> tuple[list[str], dict[str, Any], dict[str, Any]]:
        assert self.cmd("generate_calibration", rating=rating, **extra)["type"] == "calibration_loading"
        deltas: list[str] = []
        while True:
            msg = self.ws.receive_json()
            if msg["type"] == "calibration_delta":
                deltas.append(msg["delta"])
            elif msg["type"] == "calibration_ready":
                return deltas, msg, self.ws.receive_json()


@contextlib.contextmanager
def _open_ws(client: TestClient, path: str = "/ws/session", **kw: Any):
    with client.websocket_connect(path, **kw) as ws:
        init_msg = ws.receive_json()
        _ = ws.receive_json()  # initial asr_status
        yield _WS(ws, init_msg)


def _new_session(**cfg_kw: Any) -> tuple[InterviewSession, QAGrouper, Any]:
    session = InterviewSession(config=SessionConfig(**cfg_kw)) if cfg_kw else InterviewSession()
    grouper = QAGrouper()

    def ingest(spk: str, txt: str, start_ms: int, end_ms: int, **kw: Any):
        return grouper.ingest_utterance(session, speaker=spk, text=txt, start_ms=start_ms, end_ms=end_ms, **kw)

    return session, grouper, ingest


def _utt(uid: str, speaker: str, text: str, start_ms: int, end_ms: int, rev: int = 1, final: bool = True) -> Utterance:
    return Utterance(id=uid, rev=rev, final=final, speaker=speaker, text=text, start_ms=start_ms, end_ms=end_ms)


def _pcm_frame(channel: int, n_samples: int = 1600, fill: int = 0) -> bytes:
    return bytes([channel]) + (np.ones if fill else np.zeros)(n_samples, dtype=np.int16).tobytes()


def _wav_info(path: Path) -> tuple[int, int]:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes(), wf.getframerate()


def _probe_resp(qa_id: str, quick_read: str = "Read", angle: str = "Scope", q: str = "How?", why: str = "Why", **kw: Any) -> DiveDeeperResponse:
    return DiveDeeperResponse(qa_id=qa_id, quick_read=quick_read, probes=[ProbeSuggestion(angle=angle, question=q, why=why)], **kw)


def _cache_probe(session: InterviewSession, qa: Any, quick_read: str = "Initial") -> None:
    qa.speculative_cache = _probe_resp(
        qa.id, quick_read, "A", "Q?", "W",
        based_on_utt_count=len(qa.utterance_ids), based_on_rev_sum=session.card_revision_sum(qa),
    )


def _probe_state(session: InterviewSession, qa: Any) -> CardProbeState:
    return derive_card_probe_state(session, qa, warming_ids=set(), loading_ids=set())


def _sm(msg: dict[str, Any]) -> dict[str, Any]:
    return msg["session"]["state_machines"]["session"]


def _triage_plan(utt_id: str, segments: list[tuple[str, str]], **kw: Any) -> TurnTriagePlan:
    return TurnTriagePlan(utterance_id=utt_id, segments=[TurnSegment(speaker=s, text=t) for s, t in segments], **kw)


def _patch_fake_llm(rt: Any, regroup: Any, calib: Any, key: str = "sk-test") -> None:
    rt.llm_config.provider, rt.llm_config.base_url, rt.llm_config.api_key = "openai", "https://api.openai.com/v1", key
    rt.llm.regroup_cards_full_context = regroup
    rt.llm.generate_calibration_report = calib


def _save_cfg(cfg: LLMRuntimeConfig, provider: str, url: str, fast: str, cal: str, **kw: Any) -> None:
    cfg.update_and_save(provider=provider, base_url=url, fast_model=fast, calibration_model=cal, **kw)


def test_dual_channel_vad_and_stable_utt_revisions() -> None:
    router = SessionAudioRouter(SileroVADRuntime(), mode="remote_meet")
    long_speech = _synthesize_pcm16(
        "Tell me about a complex distributed storage system you designed and operated at scale."
    )
    events = [
        ev
        for i in range(0, len(long_speech), 3200)
        for ev in router.ingest_binary_frame(bytes([CHANNEL_INTERVIEWER]) + long_speech[i : i + 3200])
    ]
    assert len([e for e in events if e.kind == "final"]) >= 1 and all(e.speaker == "interviewer" for e in events)
    by_id: dict[str, list[int]] = {}
    for ev in events:
        by_id.setdefault(ev.utterance_id, []).append(ev.rev)
    for revs in by_id.values():
        assert revs == sorted(revs) and len(set(revs)) == len(revs)


def test_upsert_revisions_phase2_speaker_flip_and_regroup() -> None:
    session, grouper, ingest = _new_session()
    assert ingest("interviewer", "Hey, can you hear me okay?", 0, 1500).qa_id is None
    assert len(session.warmup_utterance_ids) == 1
    d1 = ingest(
        "interviewer", "Tell me about a time you resolved a severe production latency spike.",
        2000, 6500, utt_id="utt_q1",
    )
    assert d1.opened_new_qa is True

    ingest("candidate", "I noticed p99 latency jump during a flash sale...", 7000, 10000, utt_id="utt_ans1", rev=1, final=False)
    q1 = session.qa_groups[0]
    assert len(session.utterances_for_card(q1, include_drafts=True)) == 2
    assert session.utterances_for_card(q1)[1].final is False

    ans_final = (
        "I noticed p99 checkout latency jump from 80ms to 1.4s during flash sales because hot inventory rows "
        "caused lock contention, so I moved reservations to Redis Lua scripts."
    )
    assert ingest("candidate", ans_final, 7000, 19000, utt_id="utt_ans1", rev=2, final=True).should_speculate_probes is True
    assert len(session.utterances) == 3 and session.utterances_for_card(q1)[1].final is True

    session.upsert_utterance(_utt("utt_ans1", "candidate", "STALE", 7000, 8000, rev=1, final=False))
    assert "Redis Lua" in session.utterances_for_card(q1)[1].text

    flip_text = "And we verified zero lost orders across two million checkouts."
    ingest("interviewer", flip_text, 20000, 24000, utt_id="utt_diar_flip", rev=1, final=True)
    ingest("candidate", flip_text, 20000, 24000, utt_id="utt_diar_flip", rev=2, final=True)
    assert session.utterance_map()["utt_diar_flip"].speaker == "candidate"

    ingest("interviewer", "Tell me about a disagreement with a senior engineer.", 30000, 34000, utt_id="utt_q2")
    ok = grouper.apply_regroup_boundaries(
        session,
        [
            {"start_utterance_id": "utt_q1", "title": "Flash Sale Lock Contention"},
            {"start_utterance_id": "utt_q2", "title": "Engineering Disagreement"},
        ],
    )
    assert ok is True and len(session.qa_groups) == 2
    assert session.qa_groups[0].title == "Flash Sale Lock Contention" and session.qa_groups[1].utterance_ids == ["utt_q2"]


def test_system_design_phase_cards_and_echo_bleed_filter() -> None:
    session, _, ingest = _new_session(interview_type="system_design")
    ingest("interviewer", "Let's design a global rate limiter for our API gateway.", 1000, 5000)
    assert session.qa_groups[0].card_kind == "phase" and session.qa_groups[0].badge_prefix() == "P"
    ingest(
        "candidate",
        "First let's clarify functional and non-functional requirements: we need per-tenant sliding window limits "
        "under five milliseconds p99 across three regions with eventual quota sync.",
        6000, 16000,
    )
    d_p2 = ingest("interviewer", "Sounds good, let's walk through your high-level design and data model.", 17000, 21000)
    assert d_p2.opened_new_qa is True and len(session.qa_groups) == 2

    bleed = CrossChannelBleedFilter()
    bleed.record_candidate_text(10000, 15000, "We sharded the token buckets using consistent hashing.")
    assert bleed.is_echo_bleed(10800, 15400, "sharded the token buckets using consistent hashing") is True
    assert bleed.is_echo_bleed(16000, 19000, "What happens when a Redis node fails over?") is False
    assert _fast_extra_body("deepseek-flash") == {"thinking": {"type": "disabled"}} and _fast_extra_body("gemini-2.5-flash") is None


def test_websocket_blind_calibration_jsonl_and_dual_exports(tmp_path: Path) -> None:
    _, client = _make_app(tmp_path)
    with _open_ws(client) as s:
        s.cmd("configure_session", config={"save_raw_audio": True, "mode": "remote_meet"})
        s.cmd("start_capture")
        s.ws.send_bytes(_pcm_frame(CHANNEL_INTERVIEWER))
        msg1 = s.inject("interviewer", "Walk me through how your team migrated the billing monolith.", 1000, 5000, id="utt_ask1")
        qa_id = msg1["session"]["qa_groups_resolved"][0]["id"]
        s.inject(
            "candidate", "We strangled the monolith over two quarters and our team reduced deploy risk",
            6000, 13000, id="utt_live_ans", rev=1, final=False,
        )
        assert s.cmd("dive_deeper", qa_id=qa_id)["type"] == "dive_deeper_loading"
        probe_res = s.ws.receive_json()
        assert probe_res["type"] == "dive_deeper_result" and len(probe_res["result"]["probes"]) == 3
        _ = s.ws.receive_json()
        assert s.cmd("generate_calibration")["type"] == "transition_rejected"
        s.cmd("flush_and_end")
        _, cal_ready, final_state = s.calib({
            "hire_signal": "lean_hire", "perceived_level": "L5 Senior",
            "gut_rationale": "Clear migration sequencing", "biggest_concern": "Heavy use of 'we' without clear individual ownership",
        })
        assert "lean_hire" in cal_ready["markdown"]
        session_id = final_state["session"]["id"]

    sessions_dir = tmp_path / "sessions"
    assert (sessions_dir / f"{session_id}.events.jsonl").exists() and (sessions_dir / f"{session_id}_interviewer.wav").exists()
    int_md = client.get(f"/api/sessions/{session_id}/markdown?audience=interviewer").text
    cand_md = client.get(f"/api/sessions/{session_id}/markdown?audience=candidate").text
    assert "Interviewer Blind Pre-Calibration" in int_md and "Interviewer Blind Pre-Calibration" not in cand_md
    assert "Transcript & Notes (Candidate Copy)" in cand_md


def test_codex_review_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Default Parakeet v2 + provider-scoped key fallback + persisted PARAKEET_MODEL override
    monkeypatch.delenv("PARAKEET_MODEL", raising=False)
    assert LLMRuntimeConfig(tmp_path).parakeet_model == "mlx-community/parakeet-tdt-0.6b-v2"
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    (tmp_path / ".env.local").write_text("LLM_PROVIDER=openai\nPARAKEET_MODEL=mlx-community/parakeet-tdt-0.6b-v3\n", encoding="utf-8")
    cfg = LLMRuntimeConfig(tmp_path)
    assert cfg.api_key == "sk-openai-secret" and cfg.parakeet_model == "mlx-community/parakeet-tdt-0.6b-v3"
    app, client = _make_app(tmp_path)
    assert app.state.runtime.asr.model_id == "mlx-community/parakeet-tdt-0.6b-v3"

    # 2. Reject untrusted cross-site HTTP POST & WebSocket Origins
    bad_post = client.post(
        "/api/settings/llm", headers={"Origin": "https://attacker.example"},
        json={"provider": "openai", "base_url": "https://api.openai.com/v1", "fast_model": "gpt-4.1-mini", "calibration_model": "gpt-4.1"},
    )
    assert bad_post.status_code == 403
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/session", headers={"Origin": "https://attacker.example"}):
            pass

    # 3. Resumable WAV archive does NOT truncate prior audio on close -> reopen
    frame = _pcm_frame(CHANNEL_INTERVIEWER, fill=1)
    for _ in range(2):
        arch = SessionAudioArchive(tmp_path, "sess_wav")
        arch.append_frame(frame)
        arch.close()
    assert _wav_info(tmp_path / "sess_wav_interviewer.wav") == (3200, 16000)

    # 4. Draft -> final interviewer pivot splits card; regroup merge preserves BOTH notes & probe history
    session, grouper, ingest = _new_session()
    ingest("interviewer", "Tell me about a system outage you led.", 0, 3000, utt_id="u1")
    ingest("candidate", "I debugged a BGP route leak across two edge PoPs that dropped fifteen percent of ingress traffic.", 4000, 12000, utt_id="u2")
    assert ingest("interviewer", "Awesome thanks so", 13000, 14000, utt_id="u3", rev=1, final=False).opened_new_qa is False
    assert len(session.qa_groups) == 1
    d_final = ingest(
        "interviewer",
        "Awesome thanks, moving on to my next question: tell me about mentoring a junior engineer.",
        13000, 18000, utt_id="u3", rev=2, final=True,
    )
    assert d_final.opened_new_qa is True and len(session.qa_groups) == 2
    session.qa_groups[0].notes, session.qa_groups[1].notes = "Note from Q1", "Note from Q2"
    session.qa_groups[1].dive_deeper_history.append(_probe_resp(session.qa_groups[1].id))
    grouper.apply_regroup_boundaries(session, [{"start_utterance_id": "u1", "title": "Combined"}])
    assert len(session.qa_groups) == 1 and len(session.qa_groups[0].dive_deeper_history) == 1
    assert "Note from Q1" in session.qa_groups[0].notes and "Note from Q2" in session.qa_groups[0].notes

    # 5. Echo bleed on final removes earlier mic draft + 409 guard while capturing
    with _open_ws(client) as s:
        active_id = s.init["session"]["id"]
        app.state.runtime.store.save(app.state.runtime.active_session)
        s1 = s.inject("interviewer", "we partitioned the kafka topic", 5000, 7000, id="utt_echo", rev=1, final=False)
        assert any(u["id"] == "utt_echo" for u in s1["session"]["utterances"])
        s.inject(
            "candidate", "We partitioned the Kafka topic by tenant ID to isolate noisy neighbors.",
            4800, 9500, id="utt_cand_real", rev=1, final=True,
        )
        s3 = s.inject("interviewer", "partitioned the Kafka topic by tenant ID", 5000, 8500, id="utt_echo", rev=2, final=True)
        assert not any(u["id"] == "utt_echo" for u in s3["session"]["utterances"]) and s3["session"]["echo_bleed_dropped"] == 1
        s.cmd("start_capture")
        s.ws.send_bytes(_pcm_frame(CHANNEL_INTERVIEWER))
        assert client.get(f"/api/sessions/{active_id}").status_code == 409


def test_explicit_state_machines_ux_dx_ax(tmp_path: Path) -> None:
    app, client = _make_app(tmp_path)

    # 1. AX/DX Introspection via /api/machines & --dump-machines CLI
    specs = client.get("/api/machines").json()
    assert "session_phase" in specs["machines"] and "stateDiagram-v2" in specs["machines"]["session_phase"]["mermaid"]
    cli_out = subprocess.run(
        ["uv", "run", "mockery", "--dump-machines"],
        cwd=Path(__file__).resolve().parent.parent, capture_output=True, text=True, check=True,
    ).stdout
    assert "card_probe" in json.loads(cli_out)["machines"]

    # 2. VADTurnState explicit finite state machine
    seg = ChannelVADSegmenter(SileroVADRuntime())
    assert seg.state == VADTurnState.SILENCE
    seg.push_pcm_int16(_synthesize_pcm16("Testing explicit voice activity state transitions."))
    assert seg.state == VADTurnState.SILENCE

    # 3. Full SessionPhase lifecycle + transition_rejected contract + dynamic card_kind
    with _open_ws(client) as s:
        assert _sm(s.init)["phase"] == "ready" and s.init["session"]["state_machines"]["invariants_ok"] is True
        assert "start_capture" in _sm(s.init)["allowed_events"] and "start_capture" not in _sm(s.init)["blocked_reasons"]
        s_cap = s.cmd("start_capture")
        assert s_cap["type"] == "session_state" and _sm(s_cap)["phase"] == "capturing"
        assert "load_historical_session" not in _sm(s_cap)["allowed_events"] and "start_capture" not in _sm(s_cap)["allowed_events"]
        rej = s.cmd("start_capture")
        assert (rej["type"], rej["machine"], rej["state"], rej["event"]) == ("transition_rejected", "session_phase", "capturing", "start_capture")
        assert "already active" in rej["remediation"]

        s_q1 = s.inject("interviewer", "Tell me about a time you simplified a stateful system.", 1000, 4000, id="utt_sm_1")
        assert s_q1["session"]["qa_groups_resolved"][0]["id"] and s_q1["session"]["qa_groups_resolved"][0]["badge"] == "Q1"
        assert s.cmd("configure_session", config={"interview_type": "system_design"})["session"]["qa_groups_resolved"][0]["badge"] == "P1"
        s_paused = s.cmd("flush_and_end")
        assert _sm(s_paused)["phase"] == "awaiting_self_rating" and s_paused["session"]["ended_epoch_ms"] is not None
        s_resumed = s.cmd("start_capture")
        assert _sm(s_resumed)["phase"] == "capturing" and s_resumed["session"]["ended_epoch_ms"] is None
        s.cmd("flush_and_end")
        s_rated = s.cmd("submit_self_rating", rating={"hire_signal": "strong_hire", "perceived_level": "L6"})
        assert _sm(s_rated)["phase"] == "rated" and s_rated["session"]["state_machines"]["invariants_ok"] is True

    # 4-5. CardProbeState READY_CACHED -> STALE_CACHED & dangling-reference invariant check
    sess = app.state.runtime.active_session
    qa = sess.qa_groups[0]
    qa.speculative_cache = _probe_resp(qa.id, "Fresh", based_on_utt_count=1)
    assert _probe_state(sess, qa) == CardProbeState.READY_CACHED
    app.state.runtime.grouper.ingest_utterance(
        sess, speaker="candidate", text="We replaced six scattered boolean flags with a single explicit state enum.", start_ms=5000, end_ms=9000,
    )
    assert _probe_state(sess, qa) == CardProbeState.STALE_CACHED and validate_session_invariants(sess) == []
    qa.utterance_ids.append("utt_nonexistent")
    assert any("Dangling utterance reference" in v for v in validate_session_invariants(sess))

    # 6. Entry state `ready`, legacy retired config keys, and busy-phase capture blocking
    assert "setup" not in specs["machines"]["session_phase"]["states"]
    assert "[*] --> ready" in specs["machines"]["session_phase"]["mermaid"]
    legacy = InterviewSession.model_validate({"config": {"retired_flag": False, "save_raw_audio": True}})
    assert not hasattr(legacy.config, "retired_flag") and legacy.config.save_raw_audio is True
    legacy_phase = derive_session_phase(legacy, is_capturing=False, calibration_job=AsyncJobState.IDLE)
    assert legacy_phase == SessionPhase.READY
    allowed_idle, blocked_idle = compute_allowed_session_events(legacy, phase=legacy_phase, regroup_job=AsyncJobState.IDLE)
    assert "start_capture" in allowed_idle and "start_capture" not in blocked_idle
    for busy_phase, needle in ((SessionPhase.CAPTURING, "already active"), (SessionPhase.CALIBRATING, "calibration to finish")):
        allowed_busy, blocked_busy = compute_allowed_session_events(legacy, phase=busy_phase, regroup_job=AsyncJobState.IDLE)
        assert "start_capture" not in allowed_busy and needle in blocked_busy["start_capture"]

    runtime = app.state.runtime
    runtime.calibration_job = AsyncJobState.RUNNING
    try:
        with _open_ws(client) as s:
            rej_cal = s.cmd("start_capture")
            assert (rej_cal["type"], rej_cal["state"], rej_cal["event"]) == ("transition_rejected", "calibrating", "start_capture")
            assert runtime.is_capturing is False
    finally:
        runtime.calibration_job = AsyncJobState.IDLE


def test_audit_correctness_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 0. Multi-sentence interviewer transition picks actual question sentence
    t_title = make_concise_title(
        "Cool. That's awesome to hear. Great. I want to move on to a different question. "
        "So I want to ask you about describing a complex technical problem you solved end-to-end."
    )
    assert "describing a complex technical problem" in t_title.lower() or "ask you about describing" in t_title.lower()
    assert not t_title.lower().startswith("cool")

    # 1. Warmup draft->final stays warmup; chronological order; rev-aware probe cache; split/merge invalidation
    session, grouper, ingest = _new_session()
    assert ingest("interviewer", "Can you hear me", 0, 1000, utt_id="u_warm", rev=1, final=False).qa_id is None
    assert session.warmup_utterance_ids == ["u_warm"]
    assert ingest("interviewer", "Can you hear me okay?", 0, 1800, utt_id="u_warm", rev=2, final=True).qa_id is None
    assert len(session.qa_groups) == 0 and session.warmup_utterance_ids == ["u_warm"]

    ingest("interviewer", "Tell me about a production incident you debugged.", 5000, 8000, utt_id="u_q1")
    ingest("candidate", "We had a memory leak in our Go worker pool.", 12000, 16000, utt_id="u_c2")
    ingest("candidate", "First I checked heap profiles.", 9000, 11500, utt_id="u_c1")
    qa1 = session.qa_groups[0]
    assert qa1.utterance_ids == ["u_q1", "u_c1", "u_c2"]

    _cache_probe(session, qa1, "Initial")
    assert _probe_state(session, qa1) == CardProbeState.READY_CACHED
    ingest("candidate", "We had a goroutine leak in our Go worker pool caused by unclosed channels.", 12000, 17000, utt_id="u_c2", rev=2, final=True)
    assert _probe_state(session, qa1) == CardProbeState.STALE_CACHED

    qa2 = grouper.split_utterance_to_new_card(session, qa1.id, "u_c2")
    assert qa2 is not None and qa1.speculative_cache is None
    qa2.dive_deeper_history.append(_probe_resp(qa2.id, "From Q2", "B", "Q2?", "W2"))
    _cache_probe(session, qa1, "Temp")
    merged = grouper.merge_with_previous(session, qa2.id)
    assert merged is not None and merged.speculative_cache is None
    assert len(merged.dive_deeper_history) == 1 and merged.dive_deeper_history[0].qa_id == merged.id

    # 2. _extract_json_object strips <think> blocks with braces
    parsed = _extract_json_object('<think>Let me consider {"draft": 1} before deciding.</think>\n{"ok": true, "items": [1, 2]}')
    assert parsed == {"ok": True, "items": [1, 2]}

    # 3. LLMRuntimeConfig preserves unrelated keys, 0o600 permissions, and provider key isolation
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-12345678")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-87654321")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    env_file = tmp_path / ".env.local"
    env_file.write_text("CUSTOM_USER_VAR=keep_me\n", encoding="utf-8")
    cfg = LLMRuntimeConfig(tmp_path)
    _save_cfg(cfg, "openai", "https://api.openai.com/v1", "gpt-4.1-mini", "gpt-4.1", api_key="sk-custom-openai-key\nINJECTED=bad")
    assert cfg.api_key == "sk-custom-openai-keyINJECTED=bad" and "CUSTOM_USER_VAR=keep_me" in env_file.read_text(encoding="utf-8")
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    _save_cfg(cfg, "deepseek", "https://api.deepseek.com/v1", "deepseek-chat", "deepseek-reasoner", api_key=None)
    assert cfg.api_key == "sk-deepseek-87654321"

    # 4. SessionStore recovers from .events.jsonl when .json is corrupted
    store, rec_sess = SessionStore(tmp_path / "store_recovery"), InterviewSession()
    store.append_utterance_event(rec_sess.id, _utt("utt_rec_1", "interviewer", "Tell me about a tough architecture tradeoff.", 1000, 4000))
    (store.sessions_dir / f"{rec_sess.id}.json").write_text("{corrupt json", encoding="utf-8")
    recovered = store.load(rec_sess.id)
    assert recovered is not None and recovered.id == rec_sess.id and any(u.id == "utt_rec_1" for u in recovered.utterances)

    # 5. SessionAudioRouter initial_offset_ms & set_manual_speaker flush under previous speaker
    router = SessionAudioRouter(SileroVADRuntime(), mode="in_person", initial_offset_ms=60_000)
    router.set_manual_speaker("interviewer")
    spoken = _synthesize_pcm16("Quick room mic question before tab toggle.")
    voiced_prefix = spoken[: (int(len(spoken) * 0.45) // 2) * 2]
    all_emitted = router.ingest_binary_frame(bytes([CHANNEL_ROOM_MIC]) + voiced_prefix) + router.set_manual_speaker("candidate")
    assert len(all_emitted) >= 1 and all(seg.speaker == "interviewer" and seg.start_ms >= 60_000 for seg in all_emitted)

    # 6. Server WS & HTTP regressions: stale rev, empty dive_deeper, new_session, GET vs POST /load
    app, client = _make_app(tmp_path / "srv")
    with _open_ws(client) as s:
        sess1_id, q_text = s.init["session"]["id"], "Tell me about a tough production outage you debugged?"
        s.inject("interviewer", q_text, 1000, 4000, id="utt_rev_test", rev=2, final=True)
        jsonl_path = tmp_path / "srv" / "sessions" / f"{sess1_id}.events.jsonl"
        assert len(jsonl_path.read_text(encoding="utf-8").strip().splitlines()) == 1
        s.inject("interviewer", "Stale older draft", 1000, 2000, id="utt_rev_test", rev=1, final=False, recv=False)
        s_new_card = s.cmd("force_new_card")
        assert len(jsonl_path.read_text(encoding="utf-8").strip().splitlines()) == 1
        assert s_new_card["session"]["utterances"][0]["text"] == q_text
        rej = s.cmd("dive_deeper", qa_id=s_new_card["session"]["qa_groups_resolved"][-1]["id"])
        assert (rej["type"], rej["machine"], rej["event"]) == ("transition_rejected", "card_probe", "dive_deeper")
        s2 = s.cmd("new_session", config={"role_title": "Staff SWE"})
        sess2_id, sm2 = s2["session"]["id"], s2["session"]["state_machines"]["session"]
        assert sess2_id != sess1_id and s2["session"]["config"]["role_title"] == "Staff SWE" and sm2["phase"] == "ready"
        assert "start_capture" in sm2["allowed_events"] and "start_capture" not in sm2["blocked_reasons"]

    get_res = client.get(f"/api/sessions/{sess1_id}")
    assert get_res.status_code == 200 and get_res.json()["session"]["id"] == sess1_id
    assert app.state.runtime.active_session.id == sess2_id
    assert client.post(f"/api/sessions/{sess1_id}/load", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post(f"/api/sessions/{sess1_id}/load").status_code == 200 and app.state.runtime.active_session.id == sess1_id

    # 7. final_segment_worker survives ASR exception without deadlocking flush_and_end
    def _boom(*_a: Any, **_kw: Any):
        raise RuntimeError("simulated MLX transcription failure")

    monkeypatch.setattr(app.state.runtime.asr, "transcribe_pcm", _boom)
    with _open_ws(client) as s:
        s.cmd("start_capture")
        s.ws.send_bytes(bytes([CHANNEL_INTERVIEWER]) + _synthesize_pcm16("Testing worker survival on ASR exception."))
        s.ws.send_json({"type": "flush_and_end"})
        seen_ended, seen_error = False, False
        for _ in range(6):
            msg = s.ws.receive_json()
            seen_error = seen_error or msg.get("type") == "error"
            if msg.get("type") == "session_state" and msg.get("session_ended"):
                seen_ended = True
                break
        assert seen_error is True and seen_ended is True


def test_scratch_transfer_cli_providers_and_turn_triage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Local agy / pi CLI config & effort parsing
    for spec, expected in [
        ("gemini-4-hydrogen:low", ("gemini-4-hydrogen", "low")),
        ("gemini-4-hydrogen", ("gemini-4-hydrogen", None)),
        ("agy/gemini-4-hydrogen:high", ("gemini-4-hydrogen", "high")),
    ]:
        assert _parse_agy_model_spec(spec) == expected
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/local/bin/{name}" if name in ("agy", "pi") else None)
    cfg = LLMRuntimeConfig(tmp_path / "cli_cfg")
    for prov, fast, cal, label in [
        ("agy", "gemini-4-hydrogen:low", "gemini-4-hydrogen:high", "local agy CLI"),
        ("pi", "openai-codex/gpt-6-luna:low", "openai-codex/gpt-6.2-sol:high", "local pi CLI"),
    ]:
        _save_cfg(cfg, prov, f"cli://{prov}", fast, cal)
        assert cfg.cli_backend == prov and cfg.is_configured is True and cfg.public_dict()["masked_api_key"] == label

    # 2. Confidence-gated Turn Triage: STT cleanup, hallucination reject, mixed split, medium-conf review
    session, grouper, ingest = _new_session()

    def triage(uid: str, segs: list[tuple[str, str]], **kw: Any):
        return grouper.apply_turn_triage(session, _triage_plan(uid, segs, **kw))

    ingest("interviewer", "Tell me about a time you pushed back on a client.", 1000, 4000, utt_id="u1")
    ingest("candidate", "At my previous role as a for deployed engineer I scoped down a custom request.", 5000, 12000, utt_id="u2")

    cleaned = "At my previous role as a forward deployed engineer I scoped down a custom request."
    r_clean = triage("u2", [("candidate", cleaned)], card_action="keep_in_current", confidence="high")
    assert r_clean.mutated is True and session.utterance_map()["u2"].rev == 2
    assert "forward deployed engineer" in session.utterance_map()["u2"].text
    r_halluc = triage("u2", [("candidate", "Completely unrelated fabricated summary text.")], card_action="keep_in_current", confidence="high")
    assert r_halluc.mutated is False and "forward deployed engineer" in session.utterance_map()["u2"].text

    seg1, seg2 = "So that saved us two weeks of rework.", "Awesome, moving on to a complex technical problem you solved end to end?"
    ingest("candidate", f"{seg1} {seg2}", 13000, 21000, utt_id="u3")
    r_split = triage(
        "u3", [("candidate", seg1), ("interviewer", seg2)], card_action="open_new_card",
        suggested_title="Complex Technical Problem Solved End-to-End", confidence="high",
        rationale="Candidate concludes answer and interviewer pivots to Q2.",
    )
    assert r_split.mutated is True and len(r_split.split_utterance_ids) == 2 and r_split.opened_new_qa_id is not None
    assert len(session.qa_groups) == 2 and session.qa_groups[1].title == "Complex Technical Problem Solved End-to-End"
    child_id = r_split.split_utterance_ids[1]
    assert session.utterance_map()["u3"].speaker == "candidate" and session.utterance_map()[child_id].speaker == "interviewer"
    assert child_id == session.qa_groups[1].utterance_ids[0] and validate_session_invariants(session) == []

    u4_text = "Sure, let me walk through the distributed cache migration I led."
    ingest("interviewer", u4_text, 22000, 27000, utt_id="u4")
    r_med = triage(
        "u4", [("candidate", u4_text)], card_action="keep_in_current",
        confidence="medium", rationale="First-person project walk-through sounds like candidate.",
    )
    assert r_med.mutated is False and r_med.queued_review_id is not None
    assert session.utterance_map()["u4"].speaker == "interviewer" and len(session.pending_reviews) == 1
    assert grouper.resolve_pending_review(session, r_med.queued_review_id, accept=True).mutated is True
    assert session.utterance_map()["u4"].speaker == "candidate" and session.pending_reviews == []
    assert validate_session_invariants(session) == []

    # 3. WebSocket flip_utterance_speaker and resolve_review end-to-end
    app, client = _make_app(tmp_path / "ws_triage")
    with _open_ws(client) as s:
        q_ws = "Tell me about a time you collaborated across teams."
        s.inject("interviewer", q_ws, 1000, 4000, id="utt_ws_flip")
        s_flipped = s.cmd("flip_utterance_speaker", utterance_id="utt_ws_flip")
        assert s_flipped["session"]["utterances"][0]["speaker"] == "candidate" and s_flipped["session"]["utterances"][0]["rev"] == 2
        assert s_flipped["session"]["state_machines"]["invariants_ok"] is True

        rev_res = app.state.runtime.grouper.apply_turn_triage(
            app.state.runtime.active_session,
            _triage_plan("utt_ws_flip", [("interviewer", q_ws)], confidence="low", rationale="Question phrasing looks like interviewer."),
        )
        assert rev_res.queued_review_id is not None
        s_resolved = s.cmd("resolve_review", review_id=rev_res.queued_review_id, accept=True)
        assert s_resolved["session"]["utterances"][0]["speaker"] == "interviewer"
        assert s_resolved["session"]["pending_reviews"] == [] and s_resolved["session"]["state_machines"]["invariants_ok"] is True


def test_acoustic_wespeaker_single_mic_diarizer() -> None:
    embedder = WeSpeakerEmbedder()
    embedder.ensure_loaded()
    diarizer = OnlineTwoSpeakerDiarizer(embedder)
    v1_a = _synth_f32("Hey, I built a local mock interview transcription tool and I want to see if it tells us apart.", voice="Daniel")
    v2_a = _synth_f32("Oh nice, do you actually expect it to do real voice recognition instead of guessing from text?", voice="Samantha")
    v1_b = _synth_f32("Yeah, it runs a local neural voice embedding model directly on Apple Silicon.", voice="Daniel")
    v2_b = _synth_f32("That makes way more sense, especially when I ask you questions or jump in randomly.", voice="Samantha")

    for uid, clip, t0, exp in [("u1", v1_a, 0, "interviewer"), ("u2", v2_a, 6000, "candidate")]:
        segs = _diarize(diarizer, clip, t0)
        assert len(segs) == 1 and segs[0].speaker == exp
        diarizer.bind_utterance(uid, segs[0])
    for clip, t0, exp in [(v1_b, 12000, "interviewer"), (v2_b, 18000, "candidate")]:
        segs = _diarize(diarizer, clip, t0)
        assert len(segs) == 1 and segs[0].speaker == exp

    s_mix = _diarize(diarizer, np.concatenate([v1_b, np.zeros(int(16000 * 0.15), dtype=np.float32), v2_b]), 25000)
    assert len(s_mix) == 2 and [s.speaker for s in s_mix] == ["interviewer", "candidate"] and s_mix[0].end_ms == s_mix[1].start_ms
    assert diarizer.record_manual_correction("u1", "candidate") is True
    assert diarizer.record_manual_correction("u2", "interviewer") is True
    assert _diarize(diarizer, v2_a, 40000)[0].speaker == "interviewer"


def test_diarizer_sparse_cold_start_and_self_healing() -> None:
    embedder = WeSpeakerEmbedder()
    embedder.ensure_loaded()
    lets_word = _synth_f32("Let's", voice="Daniel")
    sparse_lead = np.concatenate([
        np.zeros(int(16000 * 0.45), dtype=np.float32),
        lets_word[: int(16000 * 0.30)],
        np.zeros(int(16000 * 0.85), dtype=np.float32),
    ])
    v1_a = _synth_f32("Testing, are we talking right now? Yeah we are talking. Are you talking too?", voice="Daniel")
    v2_a = _synth_f32("Yes, I am talking right now and testing whether it separates our voices.", voice="Samantha")
    v1_b = _synth_f32("Okay great, now let's keep going back and forth so we can verify stability.", voice="Daniel")
    v2_b = _synth_f32("Sounds good, I am speaking again as the second person in the room.", voice="Samantha")

    # 1. Sparse lead-in on a long first chunk does not stall subsequent turns
    d1 = OnlineTwoSpeakerDiarizer(embedder)
    assert len(_diarize(d1, np.concatenate([sparse_lead, v1_a, np.zeros(3200, dtype=np.float32), v2_a]), 1000)) >= 1
    assert _diarize(d1, v1_b, 15000)[0].speaker == "interviewer" and _diarize(d1, v2_b, 22000)[0].speaker == "candidate"

    # 2. Standalone short sparse lead-in must not poison speaker 1 centroid
    d2 = OnlineTwoSpeakerDiarizer(embedder)
    _diarize(d2, sparse_lead, 0)
    assert d2.status_dict()["enrolled_speakers"] == []
    for clip, start_ms, expected in [(v1_a, 2000, "interviewer"), (v2_a, 8000, "candidate"), (v1_b, 14000, "interviewer")]:
        assert _diarize(d2, clip, start_ms)[0].speaker == expected

    # 3. Cold-start self-healing recovers from a poisoned initial centroid after 4 voiced turns
    d3 = OnlineTwoSpeakerDiarizer(embedder)
    poison = np.random.default_rng(42).normal(size=256).astype(np.float32)
    d3._centroids["interviewer"], d3._counts["interviewer"] = poison / np.linalg.norm(poison), 1
    for clip, start_ms in [(v1_a, 0), (v2_a, 6000), (v1_b, 12000), (v2_b, 18000)]:
        _diarize(d3, clip, start_ms)
    assert _diarize(d3, v1_a, 24000)[0].speaker == "interviewer" and _diarize(d3, v2_a, 30000)[0].speaker == "candidate"


def test_diarizer_swap_roles_and_ws_command(tmp_path: Path) -> None:
    d = OnlineTwoSpeakerDiarizer(WeSpeakerEmbedder())
    c_a, c_b = np.zeros(256, dtype=np.float32), np.zeros(256, dtype=np.float32)
    c_a[0], c_b[1] = 1.0, 1.0
    d._centroids.update({"interviewer": c_a, "candidate": c_b})
    d._counts.update({"interviewer": 3, "candidate": 5})
    d._last_speaker = d._first_speaker = "interviewer"
    seg = DiarizedSubSegment(speaker="interviewer", audio=np.zeros(16000, dtype=np.float32), start_ms=0, end_ms=1000, confidence=0.9, embedding=c_a)
    d.bind_utterance("utt_1", seg)
    assert d.has_manual_override is False and d.swap_roles(mark_manual=False) is True and d.has_manual_override is False
    assert np.allclose(d._centroids["interviewer"], c_b) and np.allclose(d._centroids["candidate"], c_a)
    assert d._counts == {"interviewer": 5, "candidate": 3} and d._last_speaker == "candidate"
    assert d._utt_history["utt_1"][2] == "candidate"
    assert d.swap_roles(mark_manual=True) is True and d.has_manual_override is True

    app, client = _make_app(tmp_path)
    rt = app.state.runtime
    for spk, txt, s0, e0, uid in [
        ("interviewer", "I'm doing good, how are you?", 0, 1500, "u_cand_first"),
        ("candidate", "Doing great! Ready for your Meta interview tomorrow?", 1600, 4200, "u_int_second"),
    ]:
        rt.grouper.ingest_utterance(rt.active_session, speaker=spk, text=txt, start_ms=s0, end_ms=e0, utt_id=uid)
    with client.websocket_connect("/ws/session") as ws:
        _ = ws.receive_json()
        ws.send_json({"type": "swap_all_speakers"})
        assert next((m for _ in range(5) if (m := ws.receive_json()).get("roles_swapped") is True), None) is not None
    umap = rt.active_session.utterance_map()
    assert umap["u_cand_first"].speaker == "candidate" and umap["u_int_second"].speaker == "interviewer"
    assert rt.diarizer.has_manual_override is True and rt.active_session.id in rt.role_orientation_checked


def test_fast_kaldi_fbank_and_sliding_windows_equivalence() -> None:
    embedder = WeSpeakerEmbedder()
    embedder.ensure_loaded()
    audio = (np.random.default_rng(42).standard_normal(67683) * 0.05).astype(np.float32)
    win_n, hop_n = 24000, 9600
    starts = [*range(0, len(audio) - win_n + 1, hop_n), len(audio) - win_n]
    fb = extract_kaldi_fbank80(audio[:win_n])
    assert fb.shape == (148, 80) and np.isfinite(fb).all()
    embs_fast = embedder.embed_sliding_windows(audio, starts, win_n)
    embs_ref = embedder.embed_batch([audio[st : st + win_n] for st in starts])
    assert embs_fast.shape == embs_ref.shape == (len(starts), 256)
    assert float(np.sum(embs_fast * embs_ref, axis=1).min()) > 0.9999


def test_parakeet_fast_tdt_decoder_and_optimization_parity() -> None:
    engine = ParakeetEngine()
    model = engine.ensure_loaded()
    assert engine._fast_decoder is not None and "amx-tdt" in engine._optimization_mode
    pcm_f32 = _synth_f32("We migrated the checkout queue to Redis and cut p99 latency in half.", trailing_silence_s=0.3)
    fast_res = engine.transcribe_pcm(pcm_f32)
    assert fast_res.text
    pad_n = int(model.preprocessor_config.sample_rate * 0.2)
    upstream_raw = model.generate(get_logmel(mx.array(np.pad(pcm_f32, (pad_n, pad_n))), model.preprocessor_config))[0].text
    assert fast_res.text == WHITESPACE_RE.sub(" ", CONTROL_TOKEN_RE.sub("", upstream_raw)).strip()


def test_storage_debounced_wav_and_fast_list_recent_parity(tmp_path: Path) -> None:
    arch = SessionAudioArchive(tmp_path, "sess_debounce", header_sync_interval_s=0.05)
    frame = _pcm_frame(CHANNEL_INTERVIEWER, n_samples=800, fill=1)
    for _ in range(3):
        arch.append_frame(frame)
    time.sleep(0.06)
    arch.append_frame(frame)
    assert _wav_info(tmp_path / "sess_debounce_interviewer.wav")[0] == 3200
    arch.append_frame(frame)
    arch.close()
    assert _wav_info(tmp_path / "sess_debounce_interviewer.wav")[0] == 4000

    store = SessionStore(tmp_path)
    cfg = SessionConfig(role_title="Staff Engineer", interview_type="system_design", mode="in_person")
    sess, grouper = InterviewSession(id="20261120_999999_perf", config=cfg), QAGrouper()
    grouper.ingest_utterance(sess, speaker="interviewer", text="Design a rate limiter.", start_ms=1000, end_ms=3500)
    grouper.ingest_utterance(sess, speaker="candidate", text="I would use token buckets.", start_ms=4000, end_ms=9200)
    sess.record_calibration("## Verdict\nStrong Hire")
    store.save(sess)
    recent = store.list_recent()
    assert len(recent) == 1
    item, metrics = recent[0], sess.compute_metrics()
    expected = {
        "id": sess.id, "role_title": "Staff Engineer", "interview_type": "system_design",
        "mode": "in_person", "qa_count": metrics.qa_count, "duration_seconds": metrics.duration_seconds, "has_calibration": True,
    }
    assert {k: item[k] for k in expected} == expected


def test_incremental_utterance_draft_ws_patch_and_jsonl_throttling(tmp_path: Path) -> None:
    _, client = _make_app(tmp_path)
    with _open_ws(client) as s:
        session_id = s.init["session"]["id"]
        m_q1 = s.inject("interviewer", "Walk me through a large distributed cache migration you led.", 0, 3500, id="utt_q1")
        assert m_q1["type"] == "session_state"
        qa_id = m_q1["session"]["qa_groups_resolved"][0]["id"]
        assert s.inject("candidate", "We started by", 4000, 5250, id="utt_ans", rev=1, final=False)["type"] == "session_state"

        for rev, txt in [
            (2, "We started by dual-writing"),
            (3, "We started by dual-writing to Redis cluster"),
            (4, "We started by dual-writing to Redis cluster with shadow reads"),
        ]:
            m_draft = s.inject("candidate", txt, 4000, 4000 + rev * 1250, id="utt_ans", rev=rev, final=False)
            assert m_draft["type"] == "utterance_draft" and m_draft["session_id"] == session_id and m_draft["qa_id"] == qa_id
            assert m_draft["utterance"]["id"] == "utt_ans" and m_draft["utterance"]["rev"] == rev
            assert m_draft["utterance"]["text"] == txt and "probe_state" in m_draft

        fin_text = "We started by dual-writing to Redis cluster with shadow reads and cut over at zero downtime."
        m_fin = s.inject("candidate", fin_text, 4000, 11000, id="utt_ans", rev=5, final=True)
        assert m_fin["type"] == "session_state"
        last_utt = m_fin["session"]["qa_groups_resolved"][0]["utterances"][-1]
        assert last_utt["id"] == "utt_ans" and last_utt["rev"] == 5 and last_utt["final"] is True

    lines = (tmp_path / "sessions" / f"{session_id}.events.jsonl").read_text(encoding="utf-8").splitlines()
    logged = [json.loads(line) for line in lines if line.strip()]
    assert [row["utterance"]["rev"] for row in logged if row.get("utterance", {}).get("id") == "utt_ans"] == [1, 4, 5]


def test_vad_contiguous_buffer_and_ring_preroll_parity() -> None:
    class _ScriptedVADRuntime:
        def __init__(self, probs: list[float]) -> None:
            self._it = iter(probs)

        def step(self, _frame_with_context: np.ndarray, state: np.ndarray) -> tuple[float, np.ndarray]:
            return next(self._it, 0.0), state

    probs = [0.1] * 15 + [0.9] * 20 + [0.1] * 6
    seg = ChannelVADSegmenter(
        _ScriptedVADRuntime(probs),  # type: ignore[arg-type]
        pre_roll_frames=6, min_speech_ms=3 * FRAME_MS, min_silence_ms=5 * FRAME_MS, partial_interval_ms=8 * FRAME_MS,
    )
    events = seg.push_float32(np.concatenate([np.full(FRAME_SAMPLES, (i + 1) * 0.01, dtype=np.float32) for i in range(len(probs))]))
    partials, finals = [e for e in events if e.kind == "partial"], [e for e in events if e.kind == "final"]
    assert len(partials) == 2 and len(finals) == 1
    fin, p1 = finals[0], partials[0]
    assert fin.start_ms == 10 * FRAME_MS and fin.end_ms == 40 * FRAME_MS and fin.audio.size == 30 * FRAME_SAMPLES
    for local_idx, expected_idx in enumerate(range(10, 40)):
        sl = fin.audio[local_idx * FRAME_SAMPLES : (local_idx + 1) * FRAME_SAMPLES]
        np.testing.assert_allclose(sl, (expected_idx + 1) * 0.01, rtol=0, atol=1e-6)
    assert p1.audio.size == (6 + 8) * FRAME_SAMPLES
    np.testing.assert_allclose(p1.audio[:FRAME_SAMPLES], 11 * 0.01, rtol=0, atol=1e-6)
    np.testing.assert_allclose(p1.audio[-FRAME_SAMPLES:], 24 * 0.01, rtol=0, atol=1e-6)


def test_fixed_conformer_conv_cache_preserves_committed_boundary() -> None:
    cache = _FixedRotatingConformerCache(capacity=64, cache_drop_size=4)
    for start, stop, prefix in [(1, 11, [0.0, 0.0]), (7, 15, [5.0, 6.0])]:
        n = stop - start
        out = np.array(cache.update_and_fetch_conv(mx.arange(start, stop, dtype=mx.float32).reshape(1, n, 1), padding=2))[0, :, 0]
        np.testing.assert_allclose(out[:2], prefix)
        np.testing.assert_allclose(out[2 : 2 + n], np.arange(start, stop, dtype=np.float32))
        np.testing.assert_allclose(out[2 + n :], [0.0, 0.0])


def test_session_store_coalesced_live_save_and_lazy_markdown(tmp_path: Path) -> None:
    sessions_dir = tmp_path / "sessions"
    store, sess = SessionStore(sessions_dir), InterviewSession()
    for i in range(5):
        sess.upsert_utterance(_utt(f"utt_{i}", "candidate" if i % 2 else "interviewer", f"Turn number {i}", i * 2000, i * 2000 + 1500))
        store.save_live(sess)
    loaded = store.load(sess.id)
    assert loaded is not None and len(loaded.utterances) == 5 and (sessions_dir / f"{sess.id}.json").exists()
    assert not (sessions_dir / f"{sess.id}.md").exists() and not (sessions_dir / f"{sess.id}.candidate.md").exists()
    store.save(sess)
    assert (sessions_dir / f"{sess.id}.md").exists() and (sessions_dir / f"{sess.id}.candidate.md").exists()
    store.close()


def test_calibration_streaming_deltas_and_skip_redundant_regroup(tmp_path: Path) -> None:
    app, client = _make_app(tmp_path)
    regroup_calls = 0

    async def _fake_regroup(session: InterviewSession):
        nonlocal regroup_calls
        regroup_calls += 1
        return [{"start_utterance_id": session.utterances[0].id, "title": "Core Architecture"}] if session.utterances else []

    async def _fake_calibration(_session: InterviewSession, *, on_delta=None):
        chunks = [
            "### 1. Calibration Check\n", "Evidence supports **Lean Hire**.\n",
            "### 2. Candidate Signal\n", "- **Q1: Core Architecture — Strong**\n",
        ]
        if on_delta is not None:
            for c in chunks:
                await on_delta(c)
        return "".join(chunks)

    _patch_fake_llm(app.state.runtime, _fake_regroup, _fake_calibration, key="sk-test-key")
    with _open_ws(client) as s:
        s.inject("interviewer", "Design a distributed rate limiter.", 1000, 4000, id="utt_1")
        deltas, ready_msg, _ = s.calib({"hire_signal": "lean_hire"})
        assert "".join(deltas) == ready_msg["markdown"] and regroup_calls == 1
        s.calib({"hire_signal": "strong_hire"})
        assert regroup_calls == 1


def test_codex_sol_review_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # #1: Crash recovery replays trailing .events.jsonl turns over an older valid .json snapshot
    store, sess, grouper = SessionStore(tmp_path / "sessions_crash"), InterviewSession(id="crash_test_01"), QAGrouper()
    u1 = _utt("utt_1", "interviewer", "Tell me about caching.", 0, 2000)
    grouper.upsert_and_route(sess, u1)
    store.append_utterance_event(sess.id, u1)
    store.save(sess)
    store.append_utterance_event(sess.id, _utt("utt_2", "candidate", "We used write-through Redis with TTL jitter.", 2500, 6000))
    recovered = store.load(sess.id)
    assert recovered is not None and [u.id for u in recovered.utterances] == ["utt_1", "utt_2"]
    assert recovered.utterances[1].text == "We used write-through Redis with TTL jitter."
    store.close()

    # #8: WeSpeaker Kaldi fbank frontend matches Hamming + mel-space + float32 eps
    assert np.allclose(_HAMMING_WIN_400[0], np.hamming(400).astype(np.float32))
    assert float(_FBANK_EPS) == float(np.finfo(np.float32).eps)
    fb = _build_kaldi_mel_filterbank()
    assert fb.shape == (257, 80) and fb.dtype == np.float32

    # #3: Atomic (model, fast_decoder) acquisition under lock during checkpoint swap
    eng = ParakeetEngine.__new__(ParakeetEngine)
    eng._lock, eng._state_lock, eng._streams = threading.Lock(), threading.Lock(), {}
    eng._optimization_mode, eng.last_inference_ms = "test", 0.0
    fake_cfg = SimpleNamespace(sample_rate=16000, hop_length=160)
    m_v2, d_v2 = SimpleNamespace(tag="v2", preprocessor_config=fake_cfg), SimpleNamespace(tag="v2")
    m_v3, d_v3 = SimpleNamespace(tag="v3", preprocessor_config=fake_cfg), SimpleNamespace(tag="v3")
    eng._model, eng._fast_decoder = m_v2, d_v2
    paired: list[tuple[str, str]] = []

    def _swap_during_ensure() -> object:
        old = eng._model
        with eng._lock:
            eng._model, eng._fast_decoder = m_v3, d_v3
        return old

    eng.ensure_loaded = _swap_during_ensure  # type: ignore[method-assign]
    eng._infer_fast_locked = lambda m, d, _mel: (paired.append((m.tag, d.tag)) or "ok")  # type: ignore[method-assign]
    monkeypatch.setattr(asr_mod, "get_logmel", lambda audio, _cfg: audio)
    assert eng.transcribe_pcm(np.zeros(1600, dtype=np.float32)).text == "ok" and paired == [("v3", "v3")]

    # #2, #5, #7, #10 via live FastAPI TestClient
    app, client = _make_app(tmp_path / "app_root")
    rt, calib_release, calib_done, return_invalid = app.state.runtime, threading.Event(), threading.Event(), True

    async def fake_regroup(session: InterviewSession) -> list[dict[str, str]]:
        if return_invalid:
            return [{"start_utterance_id": "nonexistent_utt_id", "title": "Bogus"}]
        return [{"start_utterance_id": session.utterances[0].id, "title": "Valid Topic"}]

    async def slow_calib(_session: InterviewSession, *, on_delta=None) -> str:
        await asyncio.to_thread(calib_release.wait, 5.0)
        try:
            if on_delta is not None:
                await on_delta("### 1. Calibration Check\nStale report.")
            return "### 1. Calibration Check\nStale report."
        finally:
            calib_done.set()

    _patch_fake_llm(rt, fake_regroup, slow_calib)
    with _open_ws(client) as s:
        assert s.init["type"] == "session_state"
        orig_sid = s.init["session"]["id"]

        # #10: In-place utterance draft patch includes live talk-ratio metrics
        s.inject("interviewer", "Tell me about a time you designed a distributed rate limiter?", 0, 2000, id="utt_q1", rev=1, final=True)
        s.inject("candidate", "I would start with", 2500, 4000, id="utt_a1", rev=1, final=False)
        draft_msg = s.inject("candidate", "I would start with a token bucket in Redis.", 2500, 8500, id="utt_a1", rev=2, final=False)
        assert draft_msg["type"] == "utterance_draft" and draft_msg["metrics"]["candidate_time_pct"] > 60.0
        s.inject("candidate", "I would start with a token bucket in Redis.", 2500, 8500, id="utt_a1", rev=3, final=True)
        s.inject("interviewer", "How did you handle Redis failover?", 9000, 11000, id="utt_q2", rev=1, final=True)

        # #7: Invalid boundary response must NOT cache regrouped_signature; speaker swap invalidates sig
        assert s.cmd("regroup_cards")["type"] == "regroup_loading"
        assert s.ws.receive_json().get("regrouped") is False and orig_sid not in rt.regrouped_signature
        return_invalid = False
        assert s.cmd("regroup_cards")["type"] == "regroup_loading" and s.ws.receive_json().get("regrouped") is True
        sig_before_swap = rt.regrouped_signature[orig_sid]
        s.cmd("swap_all_speakers")
        assert rt.transcript_regroup_sig(rt.active_session) != sig_before_swap
        s.cmd("swap_all_speakers")

        # #5: Late binary PCM after flush_and_end must NOT reopen capture or clear ended_epoch_ms
        s.cmd("start_capture")
        ended_msg = s.cmd("flush_and_end")
        assert ended_msg["session"]["ended_epoch_ms"] is not None and rt.is_capturing is False
        s.ws.send_bytes(_pcm_frame(0))
        after_late_pcm = s.cmd("update_qa_meta", qa_id=rt.active_session.qa_groups[0].id, title="Rate Limiter Q1")
        assert rt.is_capturing is False and after_late_pcm["session"]["ended_epoch_ms"] is not None

        # #2: Start calibration -> New -> Reopen -> Edit -> release stale calibration (must not overwrite)
        assert s.cmd("generate_calibration", regroup_first=False, rating={"hire_signal": "lean_hire"})["type"] == "calibration_loading"
        s.cmd("new_session")
        assert client.post(f"/api/sessions/{orig_sid}/load").status_code == 200
        _ = s.ws.receive_json()  # session_state broadcast from load
        reopened_qa_id = rt.active_session.qa_groups[0].id
        s.cmd("update_qa_meta", qa_id=reopened_qa_id, title="Edited After Reopen")
        calib_release.set()
        assert calib_done.wait(timeout=3.0)
        final_ws_msg = s.cmd("update_qa_meta", qa_id=reopened_qa_id, notes="keep me")
        assert final_ws_msg["type"] == "session_state" and final_ws_msg["session"]["calibration_markdown"] is None
        reloaded_disk = rt.store.load(orig_sid)
        assert reloaded_disk is not None and reloaded_disk.qa_groups[0].title == "Edited After Reopen"
        assert reloaded_disk.calibration_markdown is None


def test_mockery_productization_discovery_auth_and_providers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Data root resolution priority
    explicit, env_home = tmp_path / "explicit_home", tmp_path / "env_home"
    assert resolve_data_root(explicit) == explicit.resolve()
    monkeypatch.setenv("MOCKERY_HOME", str(env_home))
    assert resolve_data_root() == env_home.resolve() and env_home.is_dir()
    monkeypatch.delenv("MOCKERY_HOME", raising=False)

    # 2. Multi-provider config: fresh onboarding, none, Anthropic, oMLX, LM Studio, CLIs
    for env_key in ("LLM_PROVIDER", "LLM_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(env_key, raising=False)
    cfg = LLMRuntimeConfig(tmp_path / "fresh_user")
    assert cfg.provider == "gemini" and cfg.is_configured is False and cfg.public_dict()["needs_onboarding"] is True
    _save_cfg(cfg, "none", "", "", "")
    assert cfg.is_configured is False and cfg.public_dict()["needs_onboarding"] is False

    _save_cfg(
        cfg, "anthropic", "https://api.anthropic.com/v1",
        "claude-haiku-4-5-20251001", "claude-sonnet-4-5-20250929", api_key="sk-ant-test-key",
    )
    assert cfg.is_anthropic_native is True and cfg.is_configured is True

    _save_cfg(cfg, "omlx", "http://localhost:8000/v1", "qwen3-8b", "qwen3-8b:thinking")
    assert cfg.is_configured is True and cfg.public_dict()["masked_api_key"] == "Local server (no key)"
    monkeypatch.setenv("OMLX_PORT", "11435")
    monkeypatch.setenv("OMLX_API_KEY", "omlx-secret-key")
    assert _resolve_omlx_probe_target() == (11435, "omlx-secret-key")
    for env_key in ("OMLX_PORT", "OMLX_API_KEY"):
        monkeypatch.delenv(env_key, raising=False)

    _save_cfg(cfg, "lmstudio", "http://localhost:1234/v1", "local-model", "local-model")
    assert cfg.is_configured is True
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/local/bin/{name}" if name in ("claude", "codex", "gemini") else None)
    for prov_id, expected_bin in [("claude_cli", "claude"), ("codex_cli", "codex"), ("gemini_cli", "gemini")]:
        _save_cfg(cfg, prov_id, f"cli://{expected_bin}", "fast", "cal")
        assert cfg.cli_backend == expected_bin and cfg.is_configured is True

    # 3. Discovery & connection test endpoints
    _, client = _make_app(tmp_path / "disc_srv")
    disc_res = client.get("/api/providers/discover")
    assert disc_res.status_code == 200
    disc_body = disc_res.json()
    assert {"claude_cli", "codex_cli", "gemini_cli"}.issubset({c["provider"] for c in disc_body["detected_clis"]})
    assert {"omlx", "ollama", "lmstudio"}.issubset(disc_body["local_servers"]) and disc_body["data_dir"] == str(tmp_path / "disc_srv")
    test_none = client.post("/api/settings/llm/test", json={"provider": "none"})
    assert test_none.status_code == 200 and test_none.json()["ok"] is True
    test_missing_key = client.post("/api/settings/llm/test", json={"provider": "openai", "api_key": ""})
    assert test_missing_key.status_code == 200 and test_missing_key.json()["ok"] is False and test_missing_key.json().get("hint")

    # 4. LAN token auth guard: rejects unauthenticated HTTP/WS, accepts query/cookie/Bearer
    lan_app, lan_client = _make_app(tmp_path / "lan_srv", auth_token="secret-lan-token-123")
    assert lan_client.get("/api/status").status_code == 401
    with pytest.raises(WebSocketDisconnect):
        with lan_client.websocket_connect("/ws/session"):
            pass
    ok_res = lan_client.get("/api/status?token=secret-lan-token-123")
    assert ok_res.status_code == 200 and "mockery_token" in ok_res.cookies and lan_client.get("/api/status").status_code == 200
    assert TestClient(lan_app).get("/api/status", headers={"Authorization": "Bearer secret-lan-token-123"}).status_code == 200
    with lan_client.websocket_connect("/ws/session?token=secret-lan-token-123") as ws:
        assert ws.receive_json()["type"] == "session_state"
