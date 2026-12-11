from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mockery.addons import AddonManager
from mockery.diarizer import OnlineTwoSpeakerDiarizer, WeSpeakerEmbedder
from mockery.practice import PracticeQuestionItem, PracticeSession, PracticeTurn
from mockery.profiles import CandidateProfileStore
from mockery.redactor import RampartRedactor
from mockery.server import create_app
from mockery.state_machines import AddonPackState, DiarizerEnrollmentState, ResumeRedactionState, TTSBackendState, compute_allowed_addon_pack_events, derive_addon_pack_state, derive_tts_backend_state, export_machine_specs, validate_practice_invariants
from mockery.tts import LocalTTSEngine

EXPECTED_MACHINES = {"session_phase", "card_probe", "vad_turn", "asr_model", "utterance", "practice_phase", "addon_pack", "diarizer_enrollment", "resume_redaction", "tts_backend"}


def _pack(packs_or_mgr: Any, pack_id: str) -> dict[str, Any]:
    packs = packs_or_mgr.status_dict()["packs"] if hasattr(packs_or_mgr, "status_dict") else packs_or_mgr
    return next(p for p in packs if p["id"] == pack_id)


def _assert_409(res: Any, **expected: Any) -> dict[str, Any]:
    assert res.status_code == 409
    detail = res.json()["detail"]
    assert detail["type"] == "transition_rejected" and all(detail[k] == v for k, v in expected.items())
    return detail


def _post_5xx(client: TestClient, url: str, **kw: Any) -> None:
    try:
        assert client.post(url, **kw).status_code >= 500
    except RuntimeError:
        pass


def _iter_routes(routes: Any):
    for r in routes:
        if (orig := getattr(r, "original_router", None)) is not None:
            yield from _iter_routes(orig.routes)
        elif (sub := getattr(r, "routes", None)) is not None and not hasattr(r, "endpoint"):
            yield from _iter_routes(sub)
        else:
            yield r


def test_export_machine_specs_includes_all_backend_machines(tmp_path: Path) -> None:
    machines = export_machine_specs()["machines"]
    assert EXPECTED_MACHINES.issubset(machines.keys())
    assert "stateDiagram-v2" in machines["practice_phase"]["mermaid"] and "stateDiagram-v2" in machines["addon_pack"]["mermaid"]
    with TestClient(create_app(project_root=tmp_path, preload_asr=False)) as client:
        res = client.get("/api/machines")
        assert res.status_code == 200 and EXPECTED_MACHINES.issubset(res.json()["machines"].keys())


def test_practice_phase_lifecycle_live_debriefing_rollback_and_invariants(tmp_path: Path) -> None:
    app = create_app(project_root=tmp_path, preload_asr=False)
    rt = app.state.runtime
    fail_turn, fail_debrief = {"flag": False}, {"flag": False}
    debrief_started, debrief_release = threading.Event(), threading.Event()
    async def fake_plan(**_kw: Any):
        return ([
            {"id": "pq_one", "bank_question_id": "beh_1", "source": "bank", "category": "behavioral", "title": "Cross-team conflict", "competency": "Collaboration", "prompt": "Tell me about a time you navigated a cross-team disagreement.", "carl_focus": "Context, Action, Result, Learning"},
            {"id": "pq_two", "bank_question_id": "beh_2", "source": "bank", "category": "behavioral", "title": "High-stakes incident", "competency": "Ownership", "prompt": "Tell me about a production incident you owned end-to-end.", "carl_focus": "Root cause and lasting fix"},
        ], "Welcome to your mock interview.")
    async def fake_reply(**_kw: Any):
        if fail_turn["flag"]:
            fail_turn["flag"] = False
            raise RuntimeError("Simulated LLM outage on turn")
        return {"interviewer_reply": "Can you quantify the exact impact of your approach?", "should_advance": False, "carl_signals": {"context": "strong", "action": "strong", "result": "partial", "learning": "missing"}, "coach_nudge": {"tone": "tip", "message": "Add a concrete metric for Result."}}
    async def fake_hint(**_kw: Any):
        return "Frame your Result with a before/after latency or revenue metric."
    async def fake_debrief(**_kw: Any):
        if fail_debrief["flag"]:
            fail_debrief["flag"] = False
            raise RuntimeError("Simulated debrief LLM timeout")
        debrief_started.set()
        await asyncio.to_thread(debrief_release.wait, 5.0)
        return {"overall_encouragement": "Strong ownership and clear narrative!", "top_strengths": ["Clear personal actions"], "question_reviews": [], "retry_drill": {"question_id": "pq_one", "focus": "Quantify Result & Learning", "prompt": "Re-deliver the result and what changed going forward in 45 seconds."}}
    async def fake_retry(**_kw: Any):
        return {"encouragement": "Much sharper!", "what_improved": "Added concrete 40% reduction metric.", "one_more_polish": "State the durable process change.", "carl_after": {"context": "strong", "action": "strong", "result": "strong", "learning": "strong"}}
    rt.llm.generate_practice_plan, rt.llm.generate_practice_interviewer_reply = fake_plan, fake_reply  # type: ignore[method-assign]
    rt.llm.generate_practice_hint, rt.llm.generate_practice_debrief, rt.llm.evaluate_practice_retry = fake_hint, fake_debrief, fake_retry  # type: ignore[method-assign]

    with TestClient(app) as client:
        r_start = client.post("/api/practice/start", json={"interview_type": "behavioral", "question_count": 2})
        assert r_start.status_code == 200
        sess = r_start.json()["session"]
        sid, sm = sess["id"], sess["state_machines"]
        assert sm["practice"]["phase"] == "active" and sm["invariants_ok"] is True and sm["jobs"]["debrief"] == "idle"
        assert set(sm["practice"]["allowed_events"]) == {"submit_turn", "request_hint", "advance_question", "update_workspace", "generate_debrief"} and "submit_retry" in sm["practice"]["blocked_reasons"]
        detail = _assert_409(client.post(f"/api/practice/{sid}/retry", json={"answer_text": "Too early"}), state="active", event="submit_retry", machine="practice_phase")
        assert "submit_turn" in detail["allowed_events"] and detail["message"] == detail["remediation"]

        turn_count_before, fail_turn["flag"] = len(sess["turns"]), True
        _post_5xx(client, f"/api/practice/{sid}/turn", json={"text": "Answer during outage"})
        s_fail = client.get(f"/api/practice/sessions/{sid}").json()["session"]
        assert len(s_fail["turns"]) == turn_count_before and s_fail["state_machines"]["invariants_ok"] is True
        _assert_409(client.post(f"/api/practice/{sid}/turn", json={"text": "Stale question", "expected_question_id": "pq_two"}), machine="practice_phase")

        fail_debrief["flag"] = True
        _post_5xx(client, f"/api/practice/{sid}/debrief")
        s_deb = client.get(f"/api/practice/sessions/{sid}").json()["session"]
        assert s_deb["phase"] == "active" and s_deb["questions"][0]["status"] == "active" and s_deb["state_machines"]["invariants_ok"] is True and s_deb["state_machines"]["jobs"]["debrief"] == "idle"

        r_turn = client.post(f"/api/practice/{sid}/turn", json={"text": "I aligned both teams around shared SLOs.", "expected_question_id": "pq_one"})
        assert r_turn.status_code == 200 and r_turn.json()["session"]["state_machines"]["invariants_ok"] is True
        r_next1 = client.post(f"/api/practice/{sid}/next", json={"expected_question_id": "pq_one"})
        assert r_next1.status_code == 200 and r_next1.json()["session"]["state_machines"]["practice"]["phase"] == "active" and r_next1.json()["session"]["state_machines"]["invariants_ok"] is True
        r_next2 = client.post(f"/api/practice/{sid}/next", json={"expected_question_id": "pq_two"})
        s_await = r_next2.json()["session"]
        assert r_next2.status_code == 200 and s_await["phase"] == "awaiting_debrief" and s_await["state_machines"]["practice"]["phase"] == "awaiting_debrief"
        assert s_await["state_machines"]["invariants_ok"] is True and set(s_await["state_machines"]["practice"]["allowed_events"]) == {"update_workspace", "generate_debrief"}

        debrief_result: dict[str, Any] = {}
        t = threading.Thread(target=lambda: debrief_result.__setitem__("res", client.post(f"/api/practice/{sid}/debrief")))
        t.start()
        assert debrief_started.wait(timeout=3.0)
        mid = client.get(f"/api/practice/sessions/{sid}").json()["session"]
        assert mid["phase"] == "debriefing" and mid["state_machines"]["practice"]["phase"] == "debriefing" and mid["state_machines"]["jobs"]["debrief"] == "running" and mid["state_machines"]["practice"]["allowed_events"] == []
        assert _assert_409(client.post(f"/api/practice/{sid}/turn", json={"text": "Concurrent turn"}), state="debriefing")["allowed_events"] == []
        debrief_release.set()
        t.join(timeout=5.0)
        assert debrief_result["res"].status_code == 200
        s_done = debrief_result["res"].json()["session"]
        assert s_done["phase"] == "completed" and s_done["state_machines"]["practice"]["phase"] == "completed" and s_done["state_machines"]["jobs"]["debrief"] == "idle"
        assert s_done["state_machines"]["invariants_ok"] is True and set(s_done["state_machines"]["practice"]["allowed_events"]) == {"generate_debrief", "submit_retry"}
        _assert_409(client.post(f"/api/practice/{sid}/workspace", json={"workspace_context": {"code": "x=1"}}), state="completed", event="update_workspace")
        r_retry = client.post(f"/api/practice/{sid}/retry", json={"answer_text": "Cut latency by 40%."})
        assert r_retry.status_code == 200 and r_retry.json()["session"]["state_machines"]["invariants_ok"] is True

    broken = PracticeSession(
        phase="completed", current_question_index=5, debrief=None,
        questions=[PracticeQuestionItem(id="q1", prompt="P1", status="active", carl_signals={"context": "bogus"}), PracticeQuestionItem(id="q1", prompt="P2", status="active")],
        turns=[PracticeTurn(id="t1", role="candidate", question_id="missing_q", text="hi")],
    )
    violations = validate_practice_invariants(broken)
    for snippet in ("Duplicate question ID", "invalid CARL status", "unknown question_id", "out of bounds", "Multiple questions marked active", "missing debrief"):
        assert any(snippet in v for v in violations)


def test_addon_pack_state_machine_uninstalling_and_error(tmp_path: Path) -> None:
    mgr = AddonManager(tmp_path, RampartRedactor())
    installed, fail_install, un_entered, un_release = {"v": False}, {"v": True}, asyncio.Event(), asyncio.Event()
    async def fake_install() -> None:
        if fail_install["v"]:
            raise RuntimeError("Network reset")
        installed["v"] = True
    async def fake_uninstall() -> bool:
        un_entered.set()
        await un_release.wait()
        installed["v"] = False
        return True
    mgr.register_pack_handler("pyodide_python", is_installed=lambda: installed["v"], install=fake_install, uninstall=fake_uninstall, available=True)

    async def _run() -> None:
        p0 = _pack(mgr, "pyodide_python")
        assert p0["state"] == "not_installed" and p0["allowed_events"] == ["install"] and "uninstall" in p0["blocked_reasons"]
        with pytest.raises(RuntimeError, match="Network reset"):
            await mgr.install_pack("pyodide_python")
        p_err = _pack(mgr, "pyodide_python")
        assert p_err["state"] == "error" and p_err["error"] == "Network reset" and p_err["allowed_events"] == ["install"]
        fail_install["v"] = False
        await mgr.install_pack("pyodide_python")
        p_ok = _pack(mgr, "pyodide_python")
        assert p_ok["state"] == "installed" and p_ok["allowed_events"] == ["uninstall"] and "install" in p_ok["blocked_reasons"]
        u_task = asyncio.create_task(mgr.uninstall_pack("pyodide_python"))
        await asyncio.wait_for(un_entered.wait(), timeout=2.0)
        p_un = _pack(mgr, "pyodide_python")
        assert p_un["state"] == "uninstalling" and p_un["allowed_events"] == [] and {"install", "uninstall"}.issubset(p_un["blocked_reasons"])
        un_release.set()
        await u_task
        p_done = _pack(mgr, "pyodide_python")
        assert p_done["state"] == "not_installed" and p_done["allowed_events"] == ["install"]
    asyncio.run(_run())


def test_diarizer_profile_and_tts_state_machines(tmp_path: Path) -> None:
    embedder = WeSpeakerEmbedder(tmp_path / "wespeaker")
    diar = OnlineTwoSpeakerDiarizer(embedder)
    st0 = diar.status_dict()
    assert st0["enrollment_state"] == DiarizerEnrollmentState.UNLOADED.value and "swap_roles" in st0["allowed_events"] and "manual_correction" not in st0["allowed_events"] and "manual_correction" in st0["blocked_reasons"]
    embedder.status_dict = lambda: {"ready": True, "backend": "stub"}  # type: ignore[method-assign]
    st_cold = diar.status_dict()
    assert st_cold["enrollment_state"] == DiarizerEnrollmentState.COLD_START.value and "swap_roles" in st_cold["allowed_events"] and "manual_correction" not in st_cold["allowed_events"]
    v1, v2 = np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)
    diar._centroids["interviewer"], diar._utt_history["u1"] = v1, (v1, 1.5, "interviewer")
    st_one = diar.status_dict()
    assert st_one["enrollment_state"] == DiarizerEnrollmentState.SINGLE_SPEAKER.value and {"swap_roles", "manual_correction"}.issubset(st_one["allowed_events"]) and st_one["utterance_history_count"] == 1
    diar._centroids["candidate"] = v2
    assert diar.status_dict()["enrollment_state"] == DiarizerEnrollmentState.TWO_SPEAKERS.value and "swap_roles" in diar.status_dict()["allowed_events"]
    diar.swap_roles(mark_manual=True)
    st_man = diar.status_dict()
    assert st_man["enrollment_state"] == DiarizerEnrollmentState.MANUAL_CALIBRATED.value and st_man["manual_override"] is True

    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir(parents=True, exist_ok=True)
    (profiles_dir / "profile.json").write_text(json.dumps({"resume": None, "job_listings": [{"id": "jd_keep", "title": "Staff Eng", "text": "Build distributed systems"}], "active_jd_id": "jd_deleted_dangling"}), encoding="utf-8")
    store = CandidateProfileStore(profiles_dir, RampartRedactor())
    pub = store.public_dict()
    assert pub["active_jd_id"] == "jd_keep" and pub["state_machines"]["resume_redaction"]["state"] == ResumeRedactionState.NO_RESUME.value and pub["state_machines"]["invariants_ok"] is True
    store.set_resume(filename="cv.txt", raw_text="Jane Doe jane@example.com built services.")
    pub2 = store.public_dict()
    assert pub2["state_machines"]["resume_redaction"]["state"] in (ResumeRedactionState.REDACTED_RULES_ONLY.value, ResumeRedactionState.REDACTED_RAMPART.value) and pub2["state_machines"]["invariants_ok"] is True

    for ki, kr, err, say, exp in (
        (True, True, None, True, TTSBackendState.KOKORO_READY),
        (True, True, "boom", True, TTSBackendState.KOKORO_FALLBACK_MACOS),
        (False, False, None, True, TTSBackendState.MACOS_SAY),
        (False, False, None, False, TTSBackendState.BROWSER_FALLBACK),
    ):
        assert derive_tts_backend_state(kokoro_installed=ki, kokoro_runtime=kr, kokoro_error=err, macos_say_available=say) == exp

    tts = LocalTTSEngine(tmp_path / "models")
    assert tts.status_dict()["backend_state"] in {s.value for s in TTSBackendState}
    tts.is_kokoro_installed = lambda: True  # type: ignore[method-assign]
    tts._has_kokoro_runtime = lambda: True  # type: ignore[method-assign]
    tts._kokoro = SimpleNamespace(create=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("ONNX runtime crash")))
    tts._ensure_kokoro_loaded = lambda: True  # type: ignore[method-assign]
    wav, eng = asyncio.run(tts.synthesize_wav("Hello candidate"))
    assert wav.startswith(b"RIFF") and eng == "macos_say" and tts._kokoro is None and tts._kokoro_error and "ONNX runtime crash" in tts._kokoro_error
    st_after = tts.status_dict()
    assert st_after["backend_state"] == TTSBackendState.KOKORO_FALLBACK_MACOS.value and st_after["engine"] == "macos_say" and "af_heart" not in st_after["voices"]


def test_phase1_codex_regressions_cancellation_http409_and_invariants(tmp_path: Path) -> None:
    zero_q = PracticeSession(phase="awaiting_debrief", questions=[], turns=[PracticeTurn(id="t1", role="candidate", question_id="orphan_q", text="hi")])
    assert any("unknown question_id" in v for v in validate_practice_invariants(zero_q))
    assert derive_addon_pack_state(installed=False, available=False, error="stale") == AddonPackState.COMING_SOON
    assert derive_addon_pack_state(installed=True, available=True, error="uninstall failed") == AddonPackState.ERROR
    assert set(compute_allowed_addon_pack_events(AddonPackState.ERROR, installed=True, available=True)[0]) == {"install", "uninstall"}
    assert compute_allowed_addon_pack_events(AddonPackState.ERROR, installed=True, available=False)[0] == ["uninstall"]

    mgr = AddonManager(tmp_path / "addon_cancel", RampartRedactor())
    installed, io_entered, io_release = {"v": True}, threading.Event(), threading.Event()
    def slow_un_io() -> bool:
        io_entered.set()
        io_release.wait(timeout=5.0)
        installed["v"] = False
        return True
    async def _set_installed() -> None:
        installed["v"] = True
    mgr.register_pack_handler("pyodide_python", is_installed=lambda: installed["v"], install=_set_installed, uninstall=lambda: asyncio.to_thread(slow_un_io), available=True)
    async def _run_cancel_addon() -> None:
        u_task = asyncio.create_task(mgr.uninstall_pack("pyodide_python"))
        await asyncio.to_thread(io_entered.wait, 2.0)
        u_task.cancel()
        await asyncio.sleep(0.05)
        assert _pack(mgr, "pyodide_python")["state"] == "uninstalling"
        i_task = asyncio.create_task(mgr.install_pack("pyodide_python"))
        await asyncio.sleep(0.05)
        assert not i_task.done()
        io_release.set()
        with pytest.raises(asyncio.CancelledError):
            await u_task
        await i_task
        assert installed["v"] is True
    asyncio.run(_run_cancel_addon())

    app = create_app(project_root=tmp_path / "srv", preload_asr=False)
    rt = app.state.runtime
    inst_entered, inst_release, pack_installed = threading.Event(), threading.Event(), {"v": False}
    async def slow_pack_install() -> None:
        inst_entered.set()
        await asyncio.to_thread(inst_release.wait, 5.0)
        pack_installed["v"] = True
    async def quick_pack_uninstall() -> bool:
        pack_installed["v"] = False
        return True
    rt.addons.register_pack_handler("pyodide_python", is_installed=lambda: pack_installed["v"], install=slow_pack_install, uninstall=quick_pack_uninstall, available=True)
    rt.addons.register_pack_handler("kokoro_tts", is_installed=lambda: False, install=slow_pack_install, uninstall=quick_pack_uninstall, available=False)

    with TestClient(app) as client:
        _assert_409(client.post("/api/addons/kokoro_tts/install"), state="coming_soon")
        assert _pack(client.get("/api/addons").json()["packs"], "kokoro_tts")["state"] == "coming_soon"
        res_holder: dict[str, Any] = {}
        th = threading.Thread(target=lambda: res_holder.__setitem__("res", client.post("/api/addons/pyodide_python/install")))
        th.start()
        assert inst_entered.wait(timeout=3.0)
        _assert_409(client.delete("/api/addons/pyodide_python"), state="installing", event="uninstall")
        inst_release.set()
        th.join(timeout=5.0)
        assert res_holder["res"].status_code == 200 and pack_installed["v"] is True

        async def quick_plan(**_kw: Any):
            return ([{"id": "pq_a", "title": "Design cache", "category": "system_design", "prompt": "Design a distributed cache."}], "Let's begin.")
        async def quick_debrief(**_kw: Any):
            return {"overall_encouragement": "Great work!", "top_strengths": ["Clear trade-offs"], "question_reviews": [], "retry_drill": {"question_id": "pq_a", "focus": "Consistency", "prompt": "Retry."}}
        rt.llm.generate_practice_plan, rt.llm.generate_practice_debrief = quick_plan, quick_debrief  # type: ignore[method-assign]
        r_st = client.post("/api/practice/start", json={"interview_type": "system_design", "question_count": 1})
        assert r_st.status_code == 200
        sid = r_st.json()["session"]["id"]
        orig_save, save_entered, save_release, once = rt.practice_store.save, threading.Event(), threading.Event(), {"f": True}
        def slow_save(sess: PracticeSession) -> None:
            if once["f"] and sess.phase == "completed":
                once["f"] = False
                save_entered.set()
                save_release.wait(timeout=5.0)
            orig_save(sess)
        rt.practice_store.save = slow_save  # type: ignore[method-assign]

        async def _verify_debrief_save_lock() -> None:
            endpoint = next(r.endpoint for r in _iter_routes(app.routes) if getattr(r, "path", None) == "/api/practice/{session_id}/debrief")
            deb_task = asyncio.create_task(endpoint(sid))
            await asyncio.to_thread(save_entered.wait, 3.0)
            deb_task.cancel()
            await asyncio.sleep(0.05)
            assert rt.practice_debrief_jobs.get(sid) is not None
            save_release.set()
            with pytest.raises(asyncio.CancelledError):
                await deb_task
            assert rt.practice_debrief_jobs.get(sid) is None
            persisted = rt.practice_store.get(sid)
            assert persisted is not None and persisted.phase == "completed"
        asyncio.run(_verify_debrief_save_lock())
