"""Phase 2 State Machines Audit tests: client FSMs, modal races, redaction epochs, pack ops."""

import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "src" / "mockery" / "static"
SM_URL = json.dumps((STATIC_DIR / "state_machines.js").as_uri())


def _static(name: str) -> str:
    return (STATIC_DIR / name).read_text(encoding="utf-8")


def _sm_node(body: str) -> dict:
    proc = subprocess.run(["node", "--input-type=module", "-e", f"import * as sm from {SM_URL};\n{body}"], cwd=str(ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, f"Node script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout.strip())


def test_all_static_js_syntax_valid():
    for js_file in sorted(STATIC_DIR.glob("*.js")):
        proc = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Syntax error in {js_file.name}:\n{proc.stderr}"


def test_client_machine_and_registry_transitions():
    res = _sm_node("""
        const reg = sm.createMachineRegistry({ maxTransitions: 5 });
        const run = (m, steps) => steps.map((s) => Array.isArray(s) ? m.transition(s[0], { event: s[1] }) : m.transition(s));
        const micSeq = run(sm.createPracticeMicMachine(reg), [
          ["recording", "bad"], ["transcribing", "retry_transcribe"], ["idle", "retry_done"],
          ["requesting_mic", "request"], ["recording", "granted"], ["transcribing", "stop"], ["idle", "done"],
        ]);
        const opSeq = run(sm.createPracticeOpMachine(reg), ["submitting_turn", "debriefing", "exiting", "idle"]);
        const timerSeq = run(sm.createRetryTimerMachine(reg), ["running", "warning", "expired", "running"]);
        const saveSeq = run(sm.createWorkspaceSaveMachine(reg), ["dirty", "saving", "error", "saving", "saved"]);
        let strictThrew = false;
        const strictM = sm.createMachine({ name: "strict_test", initial: "a", transitions: { a: ["b"], b: ["a"] }, strict: true });
        try { strictM.transition("c"); } catch { strictThrew = true; }
        reg.beginOp("test_op", { k: 1 });
        const opsWhileActiveLen = reg.listOps().length;
        reg.endOp("test_op");
        const snap = reg.snapshot();
        console.log(JSON.stringify({
          micSeq, strictThrew, opSeq, timerSeq, saveSeq, opsWhileActiveLen,
          opsAfterEndLen: snap.activeOps.length, recentLen: snap.recentTransitions.length,
          registeredMachines: Object.keys(snap.machines).sort(),
          details: [
            sm.formatApiDetail("plain msg", "fb"), sm.formatApiDetail({ code: "transition_rejected", message: "Locked" }, "fb"),
            sm.formatApiDetail({ remediation: "Retry later" }, "fb"), sm.formatApiDetail(null, "fallback"),
          ],
        }));
    """)
    assert res == {
        "micSeq": [False, True, True, True, True, True, True], "strictThrew": True,
        "opSeq": [True, False, True, True], "timerSeq": [True, True, True, True],
        "saveSeq": [True, True, True, True, True], "opsWhileActiveLen": 1, "opsAfterEndLen": 0, "recentLen": 5,
        "registeredMachines": ["practice_mic", "practice_op", "practice_retry_timer", "practice_workspace_save"],
        "details": ["plain msg", "Locked", "Retry later", "fallback"],
    }


def test_derive_app_route_and_modal_token_races():
    res = _sm_node("""
        const routes = {
          launchpad: sm.deriveAppRoute({}), practice: sm.deriveAppRoute({ practiceActive: true, forceWorkspace: true }),
          capturing: sm.deriveAppRoute({ captureState: "recording" }), content: sm.deriveAppRoute({ hasCopilotContent: true }),
          forced: sm.deriveAppRoute({ forceWorkspace: true }),
        };
        const modal = sm.createModalTokenController({ registry: sm.createMachineRegistry() });
        const tHist = modal.beginRequest(), tSet = modal.beginRequest();
        const setApplied = modal.set("settings", { reqToken: tSet, event: "open_settings" });
        const staleHistApplied = modal.set("history", { reqToken: tHist, event: "open_history" });
        const afterRace1 = modal.state;
        const tOnb = modal.beginRequest();
        modal.set("onboarding", { reqToken: tOnb, event: "open_onboarding" });
        modal.set("settings", { event: "sync_open_settings" });
        const staleTimerClosed = modal.closeIf("onboarding", tOnb), afterRace2 = modal.state;
        const tOnb2 = modal.beginRequest();
        modal.set("onboarding", { reqToken: tOnb2 });
        console.log(JSON.stringify({
          routes, setApplied, staleHistApplied, afterRace1, staleTimerClosed, afterRace2,
          validTimerClosed: modal.closeIf("onboarding", tOnb2), afterValidClose: modal.state,
        }));
    """)
    assert res == {
        "routes": {"launchpad": "launchpad", "practice": "practice", "capturing": "copilot_workspace", "content": "copilot_workspace", "forced": "copilot_workspace"},
        "setApplied": True, "staleHistApplied": False, "afterRace1": "settings",
        "staleTimerClosed": False, "afterRace2": "settings", "validTimerClosed": True, "afterValidClose": "none",
    }


def test_redaction_queue_epoch_invalidation_and_pack_op_tracker():
    res = _sm_node("""
        const coord = sm.createRedactionQueueCoordinator();
        for (const op of [{ type: "prefs", payload: { a: 1 } }, { type: "prefs", payload: { a: 2 } }, { type: "toggle", spanId: "s1" }, { type: "prefs", payload: { a: 3 } }]) coord.enqueue(op);
        const executed = [];
        let staleSawCurrent = null;
        await coord.drain(async (op, isCurrent) => {
          executed.push(op.type === "prefs" ? `prefs:${op.payload.a}` : `toggle:${op.spanId}`);
          if (op.type === "toggle") { coord.invalidate(); staleSawCurrent = isCurrent(); }
        });
        const packOps = sm.createPackOpTracker(sm.createMachineRegistry()), events = [];
        const unsub = packOps.subscribe((id, op) => events.push(`${id}:${op}`));
        const b1 = packOps.begin("pyodide_python", "installing"), b2 = packOps.begin("pyodide_python", "uninstalling");
        const snapDuring = packOps.snapshot();
        packOps.end("pyodide_python");
        const b3 = packOps.begin("pyodide_python", "uninstalling");
        packOps.end("pyodide_python");
        unsub();
        console.log(JSON.stringify({ executed, staleSawCurrent, pendingAfter: coord.pendingCount, b1, b2, b3, snapDuring, snapAfter: packOps.snapshot(), events }));
    """)
    assert res == {
        "executed": ["prefs:2", "toggle:s1"], "staleSawCurrent": False, "pendingAfter": 0,
        "b1": True, "b2": False, "b3": True, "snapDuring": {"pyodide_python": "installing"}, "snapAfter": {},
        "events": ["pyodide_python:installing", "pyodide_python:idle", "pyodide_python:uninstalling", "pyodide_python:idle"],
    }


@pytest.mark.parametrize(("checks", "absent"), [
    ({"index.html": ('id="practiceWorkspaceSaveStatus"',), "app.js": ("deriveAppRoute", "createModalTokenController", "createPackOpTracker", "recentTransitions"), "practice_studio.js": ("createPracticeOpMachine", "createWorkspaceSaveMachine"), "profile_addons.js": ("createRedactionQueueCoordinator", "data-retry-banks")}, {}),
    ({"practice_studio.js": ("exit_blocked_unsaved", "Could not save your latest workspace edits", "mic_aborted_during_exit", "isPracticeStartingOrActive", "transcribe_discarded_question_changed"), "app.js": ("isPracticeStartingOrActive", 'modalCtrl.closeIf("settings", settingsOpenToken)', "capture_accepted", "Recording interrupted", "state.captureRequest"), "profile_addons.js": ("refreshedFromResponse", 'local.banksState === "ready"', "canPatchInPlace"), "coding_studio.js": ("refreshedFromResponse",)}, {"practice_studio.js": ("pushWorkspaceSnapshot({ force: true })",)}),
    ({
        "index.html": ('id="practiceBargeInLabel"', 'class="speaking-bars"'),
        "styles.css": ("@keyframes spin-ring", "@keyframes typing-wave", "@keyframes progress-glide", "@keyframes eq-bar", ".btn.is-loading::before", ".typing-dots", ".pturn.is-thinking", ".practice-coach-card.is-thinking", ".debrief-pending-card", ".speaking-bars", ".practice-speaking-btn.is-preparing", ".practice-mic-btn.is-transcribing", "prefers-reduced-motion: reduce"),
        "practice_studio.js": ("speakingState", 'setSpeakingUI("preparing"', 'setSpeakingUI("speaking"', "showPendingTurnCard", "showPendingDebriefCard", "setCoachRailThinking", "clearPendingOpUI", "debriefStartedAt", "is-transcribing"),
        "app.js": ("typing-dots", 'calibBtn.classList.toggle("is-loading", calibRunning)', 'btn.classList.add("is-loading")'),
    }, {}),
    ({
        "index.html": ('id="practiceSplitHandle"', 'role="separator"', 'id="practiceConvToggleBtn"', 'placeholder="What role is this for?"', 'class="seg-opt active" data-practice-level="Senior"', ">Resume + job listing</button>"),
        "styles.css": (".practice-split-handle", "cursor: col-resize", "clamp(260px, var(--split-pct, max(300px, 30%)), 560px)", "clamp(260px, var(--split-pct, max(320px, 34%)), 560px)", "[data-conv-collapsed]", ".practice-composer.is-debriefing {"),
        "practice_studio.js": ("mockery_split_pct_", "bindSplitHandle", "setPointerCapture", '"dblclick"', "setConversationCollapsed", 'classList.toggle("is-debriefing", isDebriefing)', "setTargetLevel", "levelTouched"),
        "profile_addons.js": ("autoAlignHomeToJd", "roleEditedByHand", "From your active job listing"), "app.js": ("onLevelApply", "isPracticeHome"),
    }, {"practice_studio.js": ("Finalizing your coaching debrief…",), "index.html": ("Senior Software Engineer",)}),
], ids=["ui_contracts", "codex_regressions", "latency_indicators", "ux92_ergonomics"])
def test_phase2_frontend_contracts(checks: dict[str, tuple[str, ...]], absent: dict[str, tuple[str, ...]]):
    assert all(tok in _static(f) for f, toks in checks.items() for tok in toks)
    assert all(tok not in _static(f) for f, toks in absent.items() for tok in toks)


def test_ux92_ordering_levels_and_job_listing_copy():
    html, practice_js, profile_js = _static("index.html"), _static("practice_studio.js"), _static("profile_addons.js")
    assert html.index('id="practiceStudioSlot"') < html.index('id="practiceSplitHandle"') < html.index('id="practiceActiveView"')
    assert not re.search(r'data-practice-level="(L\d|EM)"', html)
    assert all(stale not in vis for vis in (html, practice_js, profile_js) for stale in ("Resume + JD", "Use JD role", "JD match"))
