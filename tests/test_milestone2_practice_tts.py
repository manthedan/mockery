from __future__ import annotations

import asyncio
import hashlib
import io
import os
import stat
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

import mockery.tts as tts_mod
from mockery.practice import PracticeConfig, PracticeQuestionItem, PracticeSession, PracticeSessionStore, PracticeTurn, build_heuristic_nudge, estimate_carl_heuristic
from mockery.server import _decode_audio_to_float32_16k, create_app
from mockery.tts import LocalTTSEngine, _clean_text_for_speech


def _make_wav_bytes(samples: np.ndarray, rate: int = 16000, channels: int = 1) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _offline_client(tmp_path: Path) -> tuple[TestClient, Any]:
    app = create_app(project_root=tmp_path, preload_asr=False)
    rt = app.state.runtime
    rt.llm_config.provider, rt.llm_config.api_key = "none", ""
    return TestClient(app), rt


class _StubKokoro:
    def __init__(self, model_path: str = "", voices_path: str = "") -> None:
        self.model_path, self.voices_path, self.calls = model_path, voices_path, []

    def create(self, text: str, *, voice: str, speed: float, lang: str):
        self.calls.append((text, voice, speed, lang))
        return np.zeros(2400, dtype=np.float32), 24000


class _StubPhonon:
    sample_rate = 24000

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.fail_catalog = False

    def synth(self, text: str, *, voice: str = "default"):
        self.calls.append((text, voice))
        if self.fail_catalog and voice != "default":
            raise RuntimeError("offline: cannot fetch catalog voice")
        return np.zeros(2400, dtype=np.float32)


def _file_client(files: dict[str, bytes]) -> httpx.Client:
    def _handler(req: httpx.Request) -> httpx.Response:
        name = req.url.path.rsplit("/", 1)[-1]
        return httpx.Response(200, content=files[name]) if name in files else httpx.Response(404)
    return httpx.Client(transport=httpx.MockTransport(_handler))


def test_clean_text_for_speech_strips_markdown_and_clamps() -> None:
    cleaned = _clean_text_for_speech("## Question\n**Tell me** about `Redis` and [this link](https://example.com).\n```python\nx = 1\n```")
    assert all(tok not in cleaned for tok in ("```", "https://example.com", "##"))
    assert cleaned == "Question Tell me about Redis and this link." and len(_clean_text_for_speech("a" * 3000)) <= 1600


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS native `say` synthesis test")
def test_local_tts_macos_wav_and_flag_safety(tmp_path: Path) -> None:
    engine = LocalTTSEngine(tmp_path / "models")
    status = engine.status_dict()
    assert status["macos_say_available"] is True and status["engine"] in ("macos_say", "kokoro")
    wav_bytes, used = asyncio.run(engine.synthesize_wav("--voice=bad -f /etc/passwd Hello candidate."))
    assert used in ("macos_say", "kokoro") and wav_bytes[:4] == b"RIFF"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getnframes() > 500


def test_kokoro_verified_download_and_synthesis_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = LocalTTSEngine(tmp_path / "models")
    assert engine.is_kokoro_available() is True and engine.is_kokoro_installed() is False
    files = {"kokoro-v1.0.fp16.onnx": b"fake-kokoro-fp16-onnx-bytes", "voices-v1.0.bin": b"fake-voices-npz-bytes"}
    monkeypatch.setattr(tts_mod, "KOKORO_ASSETS", tuple((n, f"https://example.test/{n}", hashlib.sha256(b).hexdigest()) for n, b in files.items()))

    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=b"tampered"))) as bad:
        with pytest.raises(RuntimeError, match="Checksum mismatch"):
            engine.install_kokoro(client=bad)
    assert engine.is_kokoro_installed() is False and not (engine.models_dir / "kokoro-v1.0.fp16.onnx").exists() and not (engine.models_dir / "kokoro-v1.0.fp16.onnx.tmp").exists()

    stub_holder: dict[str, _StubKokoro] = {}
    def _fake_load() -> bool:
        mp = engine._resolve_model_path()
        assert mp is not None and mp.name == "kokoro-v1.0.fp16.onnx"
        stub = _StubKokoro(str(mp), str(engine.models_dir / "voices-v1.0.bin"))
        engine._kokoro, engine._kokoro_error, stub_holder["stub"] = stub, None, stub
        return True
    monkeypatch.setattr(engine, "_ensure_kokoro_loaded", _fake_load)

    with _file_client(files) as ok_client:
        assert engine.install_kokoro(client=ok_client) is True
    st = engine.status_dict()
    assert engine.is_kokoro_installed() is True and st["engine"] == "kokoro" and st["backend_state"] == "kokoro_ready" and st["default_voice"] == "af_heart"
    wav, used = asyncio.run(engine.synthesize_wav("Tell me about scaling Redis.", voice="bf_emma", rate=1.05))
    assert used == "kokoro" and wav[:4] == b"RIFF" and stub_holder["stub"].calls[-1] == ("Tell me about scaling Redis.", "bf_emma", 1.05, "en-gb")
    assert engine.uninstall_kokoro() is True and engine.is_kokoro_installed() is False


def test_carl_heuristic_monotonic_and_nudge() -> None:
    c1 = estimate_carl_heuristic("When I worked on our legacy payment project, we had an outage.")
    assert c1["context"] in ("partial", "strong") and c1["result"] == "missing"
    c2 = estimate_carl_heuristic(
        "I designed and implemented a circuit breaker that reduced p99 latency by 45% across 2 million users. "
        "What I learned for next time is to always ship load-shedding dashboards first.", existing=c1,
    )
    assert c2["action"] in ("partial", "strong") and c2["result"] == "strong" and c2["learning"] == "strong"
    c3 = estimate_carl_heuristic("Yes, exactly.", existing=c2)
    assert c3["result"] == "strong" and c3["learning"] == "strong"
    nudge = build_heuristic_nudge(c3, "behavioral")
    assert nudge["tone"] in ("encourage", "tip") and nudge["message"]


def test_practice_session_store_permissions_and_id_validation(tmp_path: Path) -> None:
    store = PracticeSessionStore(tmp_path / "practice")
    sess = PracticeSession(
        role_title="Staff Engineer", company="Acme", config=PracticeConfig(interview_type="behavioral", target_level="L6"),
        questions=[PracticeQuestionItem(title="Cross-team alignment", prompt="Tell me about aligning two teams with conflicting goals.", status="active")],
        turns=[PracticeTurn(role="interviewer", text="Welcome! Let's begin.")],
    )
    store.save(sess)
    saved = tmp_path / "practice" / f"{sess.id}.json"
    assert saved.is_file() and stat.S_IMODE(os.stat(saved).st_mode) == 0o600 and store.get("../etc/passwd") is None
    with pytest.raises(ValueError):
        store._safe_path("../../bad")
    store2 = PracticeSessionStore(tmp_path / "practice")
    loaded = store2.get(sess.id)
    assert loaded is not None and loaded.role_title == "Staff Engineer" and len(store2.list_recent()) == 1
    md = loaded.to_markdown()
    assert "Mockery AI Practice Coaching Report" in md and "Staff Engineer" in md


def test_decode_audio_wav_and_raw_pcm() -> None:
    t = np.linspace(0, 0.25, int(44100 * 0.25), endpoint=False, dtype=np.float32)
    mono = 0.25 * np.sin(2 * np.pi * 440 * t)
    decoded = _decode_audio_to_float32_16k(_make_wav_bytes(np.stack([mono, mono], axis=1).reshape(-1), rate=44100, channels=2), "audio/wav")
    assert decoded.dtype == np.float32 and abs(decoded.size - 4000) <= 5
    assert _decode_audio_to_float32_16k(np.zeros(3200, dtype=np.float32).astype("<i2").tobytes(), "application/octet-stream").size == 3200


def test_practice_full_lifecycle_privacy_and_asr_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, rt = _offline_client(tmp_path)
    monkeypatch.setattr(rt.asr, "transcribe_pcm", lambda pcm: SimpleNamespace(text="I led the migration and reduced latency by 40 percent.", inference_ms=12.4, audio_duration_ms=(pcm.size / 16000.0) * 1000.0))
    seen_resumes, orig_plan = [], rt.llm.generate_practice_plan
    async def _spy_plan(**kw: Any):
        seen_resumes.append(kw.get("redacted_resume", ""))
        return await orig_plan(**kw)
    monkeypatch.setattr(rt.llm, "generate_practice_plan", _spy_plan)

    status = client.get("/api/status").json()
    assert "tts" in status and "engine" in status["tts"]
    assert client.post("/api/profile/resume/text", json={"filename": "synthetic_resume.txt", "text": "Jordan Synthetic\njordan.synthetic@example.org | (415) 555-0199 | San Francisco, CA\n\nSenior Software Engineer — Built distributed event pipelines handling 50k QPS."}).status_code == 200
    asr_res = client.post("/api/asr/transcribe", content=np.zeros(4000, dtype="<i2").tobytes(), headers={"Content-Type": "application/octet-stream"})
    assert asr_res.status_code == 200 and "reduced latency by 40 percent" in asr_res.json()["text"]
    assert client.post("/api/asr/transcribe", content=b"").status_code == 400

    client.post("/api/addons/modules", json={"modules": {"practice_mode": False}})
    assert client.post("/api/practice/start", json={"interview_type": "behavioral"}).status_code == 403
    client.post("/api/addons/modules", json={"modules": {"practice_mode": True}})

    preview = client.get("/api/status").json()["profile_summary"]["resume_version"]
    start_res = client.post("/api/practice/start", json={"resume_doc_id": preview["doc_id"], "resume_revision": preview["revision"], "role_title": "Senior Software Engineer, Full-stack", "company": "Anthropic", "interview_type": "behavioral", "question_source": "mixed", "target_level": "L5", "question_count": 2})
    sess = start_res.json()["session"]
    sid = sess["id"]
    assert start_res.status_code == 200 and len(sess["questions"]) == 2 and len(sess["turns"]) == 1 and sess["turns"][0]["role"] == "interviewer"
    assert seen_resumes and "jordan.synthetic@example.org" not in seen_resumes[-1] and "555-0199" not in seen_resumes[-1] and "distributed event pipelines" in seen_resumes[-1]

    turn_res = client.post(f"/api/practice/{sid}/turn", json={"text": "When our team faced a major database outage during a product launch, I designed a read-replica failover queue and led the rollout. We reduced p99 latency by 60% for 500k users, and I learned to automate chaos drills."})
    td = turn_res.json()
    assert turn_res.status_code == 200 and td["interviewer_turn"]["role"] == "interviewer" and td["session"]["questions"][0]["carl_signals"]["result"] == "strong" and td["session"]["questions"][0]["carl_signals"]["learning"] == "strong"
    hint_res = client.post(f"/api/practice/{sid}/hint", json={})
    assert hint_res.status_code == 200 and hint_res.json()["coach_turn"]["role"] == "coach"
    assert client.post(f"/api/practice/{sid}/workspace", json={"workspace_context": {"diagram_summary": "Client -> API -> Postgres"}}).status_code == 200
    assert client.post(f"/api/practice/{sid}/workspace", json={"workspace_context": {"diagram_summary": "x" * 250_000}}).status_code == 400
    next_res = client.post(f"/api/practice/{sid}/next")
    assert next_res.status_code == 200 and next_res.json()["has_more"] is True and next_res.json()["session"]["current_question_index"] == 1

    deb = client.post(f"/api/practice/{sid}/debrief")
    db = deb.json()["debrief"]
    assert deb.status_code == 200 and db["overall_encouragement"] and db["top_strengths"] and db["retry_drill"]["prompt"] and deb.json()["session"]["phase"] == "completed"
    assert client.post(f"/api/practice/{sid}/turn", json={"text": "One more thing"}).status_code == 409
    retry = client.post(f"/api/practice/{sid}/retry", json={"answer_text": "As a result of my failover design, we cut p99 latency by 60% and saved 12 engineer-hours per week. The big learning I carried forward was baking fault injection into CI."})
    assert retry.status_code == 200 and retry.json()["feedback"]["encouragement"] and len(retry.json()["session"]["retry_history"]) == 1
    md = client.get(f"/api/practice/{sid}/markdown")
    assert md.status_code == 200 and "## Retry drill progress" in md.text and "## Full practice transcript" in md.text and f'filename="{sid}_practice.md"' in md.headers["content-disposition"]
    lst = client.get("/api/practice/sessions")
    assert lst.status_code == 200 and any(s["id"] == sid and s["has_debrief"] for s in lst.json()["sessions"]) and lst.headers.get("cache-control") == "no-store"


def test_codex_m2_regressions_state_machine_privacy_and_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert estimate_carl_heuristic("I led the migration and cut latency by 45%.")["result"] == "strong"
    truncated = _make_wav_bytes(np.zeros(4000, dtype=np.float32), rate=16000, channels=1)[:80]
    with pytest.raises(ValueError):
        _decode_audio_to_float32_16k(truncated, "audio/wav")

    store = PracticeSessionStore(tmp_path / "practice_iso")
    s0 = PracticeSession(role_title="Original Role")
    store.save(s0)
    snap = store.get(s0.id)
    assert snap is not None
    snap.role_title = "Mutated Unsaved"
    assert (snap2 := store.get(s0.id)) is not None and snap2.role_title == "Original Role"

    client, rt = _offline_client(tmp_path)
    bad_wav = client.post("/api/asr/transcribe", content=truncated, headers={"Content-Type": "audio/wav"})
    assert bad_wav.status_code == 400 and bad_wav.headers.get("cache-control") == "no-store"
    prof = client.get("/api/profile")
    assert prof.status_code == 200 and prof.headers.get("cache-control") == "no-store"

    bank_qs = rt.banks.list_questions(category="behavioral")
    assert bank_qs
    chosen_id = bank_qs[-1]["id"]
    start = client.post("/api/practice/start", json={"role_title": "Staff SWE", "interview_type": "behavioral", "question_source": "mixed", "question_count": 2, "selected_question_id": chosen_id})
    sess = start.json()["session"]
    sid, q0_id = sess["id"], sess["questions"][0]["id"]
    assert start.status_code == 200 and sess["questions"][0]["bank_question_id"] == chosen_id
    assert client.post(f"/api/practice/{sid}/retry", json={"answer_text": "Too early"}).status_code == 409
    assert client.post(f"/api/practice/{sid}/turn", json={"text": "My answer", "expected_question_id": "wrong_qid"}).status_code == 409
    assert client.post(f"/api/practice/{sid}/next", json={"expected_question_id": "wrong_qid"}).status_code == 409

    n1 = client.post(f"/api/practice/{sid}/next", json={"expected_question_id": q0_id})
    assert n1.status_code == 200 and n1.json()["has_more"] is True
    n2 = client.post(f"/api/practice/{sid}/next", json={"expected_question_id": n1.json()["session"]["questions"][1]["id"]})
    assert n2.status_code == 200 and n2.json()["has_more"] is False and n2.json()["session"]["phase"] == "awaiting_debrief"
    assert client.post(f"/api/practice/{sid}/turn", json={"text": "Late turn"}).status_code == 409
    assert client.post(f"/api/practice/{sid}/hint", json={}).status_code == 409

    debrief_calls, orig_debrief = 0, rt.llm.generate_practice_debrief
    async def _counting_debrief(**kw: Any):
        nonlocal debrief_calls
        debrief_calls += 1
        return await orig_debrief(**kw)
    monkeypatch.setattr(rt.llm, "generate_practice_debrief", _counting_debrief)
    d1, d2 = client.post(f"/api/practice/{sid}/debrief"), client.post(f"/api/practice/{sid}/debrief")
    assert d1.status_code == 200 and d2.status_code == 200 and debrief_calls == 1 and d1.json()["debrief"] == d2.json()["debrief"]
    assert client.post(f"/api/practice/{sid}/workspace", json={"workspace_context": {"diagram_summary": "Late edit"}}).status_code == 409
    assert client.post(f"/api/practice/{sid}/retry", json={"answer_text": "My retry", "question_id": "nonexistent_q"}).status_code == 400

    loaded = rt.practice_store.get(sid)
    assert loaded is not None
    loaded.debrief = {"overall_encouragement": "Nice job!", "top_strengths": ["Clear structure"], "question_reviews": [None, "oops"], "retry_drill": "bad"}
    assert "Nice job!" in loaded.to_markdown()


def test_onboarding_voice_wizard_contracts_and_addon_tts_refresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app(project_root=tmp_path)
    rt = app.state.runtime
    for pack_id, engine, voice in (("kokoro_tts", "kokoro", "af_heart"), ("phonon_tts", "phonon", "Harper")):
        flag = {"on": False}
        monkeypatch.setattr(rt.tts, f"is_{engine}_installed", lambda f=flag: f["on"])
        monkeypatch.setattr(rt.tts, f"install_{engine}", lambda f=flag: (f.__setitem__("on", True) or True))
        monkeypatch.setattr(rt.tts, f"uninstall_{engine}", lambda f=flag: (f.__setitem__("on", False) or True))
        rt.addons.register_pack_handler(pack_id, is_installed=lambda f=flag: f["on"], install=lambda f=flag: (f.__setitem__("on", True) or True), uninstall=lambda f=flag: (f.__setitem__("on", False) or True), available=True)
        with TestClient(app) as client:
            r_inst = client.post(f"/api/addons/{pack_id}/install")
            tts_b = r_inst.json()["tts"]
            assert r_inst.status_code == 200 and tts_b["engine"] == engine and tts_b[f"{engine}_installed"] is True and tts_b["neural_installed"] is True and voice in tts_b["voices"]
            r_del = client.delete(f"/api/addons/{pack_id}")
            assert r_del.status_code == 200 and r_del.json()["tts"][f"{engine}_installed"] is False and r_del.json()["tts"]["engine"] != engine

    static = Path(__file__).resolve().parents[1] / "src" / "mockery" / "static"
    html, app_js, practice_js = (static / "index.html").read_text(encoding="utf-8"), (static / "app.js").read_text(encoding="utf-8"), (static / "practice_studio.js").read_text(encoding="utf-8")
    for rid in ("onboardStepAi", "onboardStepPacks", "onboardPhononCard", "onboardPhononInstallBtn", "onboardPhononPreviewBtn", "onboardKokoroCard", "onboardKokoroInstallBtn", "onboardKokoroPreviewBtn", "onboardOptionalPacksList", "practiceKokoroUpgradeRow", "practiceInstallPhononBtn", "practiceInstallKokoroBtn", "practiceVoicePickerRow", "practiceVoiceSelect", "practicePreviewVoiceBtn"):
        assert f'id="{rid}"' in html, f"Missing DOM element #{rid} in index.html"
    assert all(k in app_js for k in ("setOnboardStep", "renderOnboardingPacksStep", "mockery_onboard_packs_seen"))
    assert all(k in practice_js for k in ("renderVoiceControls", "previewVoice", "mockery_tts_voice", "PHONON_VOICE_LABELS"))


def test_phonon_verified_download_and_dual_engine_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = LocalTTSEngine(tmp_path / "models")
    assert engine.is_phonon_available() is True and engine.is_phonon_installed() is False
    files = {"config.json": b'{"sample_rate": 24000}', "tokenizer.json": b'{"version": "1.0"}', "default-voice.safetensors": b"fake-default-voice", "model.q8.gguf": b"fake-phonon-q8-gguf"}
    monkeypatch.setattr(tts_mod, "PHONON_ASSETS", tuple((n, f"https://example.test/phonon/{n}", hashlib.sha256(b).hexdigest()) for n, b in files.items()))

    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=b"tampered"))) as bad:
        with pytest.raises(RuntimeError, match="Checksum mismatch"):
            engine.install_phonon(client=bad)
    assert engine.is_phonon_installed() is False and not (engine.phonon_dir / "config.json").exists() and not (engine.phonon_dir / "config.json.tmp").exists()

    phonon_stub, kokoro_stub = _StubPhonon(), _StubKokoro()
    monkeypatch.setattr(engine, "_ensure_phonon_loaded", lambda: (setattr(engine, "_phonon", phonon_stub), setattr(engine, "_phonon_error", None), True)[-1])
    with _file_client(files) as ok_client:
        assert engine.install_phonon(client=ok_client) is True
    st = engine.status_dict()
    assert engine.is_phonon_installed() is True and st["engine"] == "phonon" and st["backend_state"] == "phonon_ready" and st["neural_installed"] is True and st["engines"]["phonon"]["ready"] is True and st["default_voice"] == "Harper"

    wav1, used1 = asyncio.run(engine.synthesize_wav("Tell me about caching.", voice="phonon:Hadley"))
    assert used1 == "phonon" and wav1[:4] == b"RIFF" and phonon_stub.calls[-1] == ("Tell me about caching.", "Hadley")
    phonon_stub.fail_catalog = True
    wav2, used2 = asyncio.run(engine.synthesize_wav("Offline test.", engine="phonon"))
    assert used2 == "phonon" and wav2[:4] == b"RIFF" and phonon_stub.calls[-2:] == [("Offline test.", "Harper"), ("Offline test.", "default")]
    phonon_stub.fail_catalog = False

    monkeypatch.setattr(engine, "is_kokoro_installed", lambda: True)
    monkeypatch.setattr(engine, "_ensure_kokoro_loaded", lambda: (setattr(engine, "_kokoro", kokoro_stub) or True))
    st_both = engine.status_dict()
    assert st_both["engines"]["kokoro"]["ready"] is True and st_both["engines"]["phonon"]["ready"] is True
    assert asyncio.run(engine.synthesize_wav("Use studio voice.", voice="kokoro:bf_emma"))[1] == "kokoro" and kokoro_stub.calls[-1][1] == "bf_emma"
    assert asyncio.run(engine.synthesize_wav("Use fast voice.", voice="phonon:Miles"))[1] == "phonon" and phonon_stub.calls[-1] == ("Use fast voice.", "Miles")
    assert engine.uninstall_phonon() is True and engine.is_phonon_installed() is False
