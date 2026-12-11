"""Phase 3 State Machines Audit tests: Design Studio FSM, Coding Studio runner FSM, unified AX snapshot."""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "src" / "mockery" / "static"


def _run_node_esm(script: str) -> dict:
    proc = subprocess.run(["node", "--input-type=module", "-e", script], cwd=str(ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, f"Node script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout.strip())


def _map_js(module_name: str, fn_name: str, inputs: dict) -> dict:
    mod_url = json.dumps((STATIC_DIR / module_name).as_uri())
    return _run_node_esm(
        f'import {{ {fn_name} }} from {mod_url};\n'
        f'console.log(JSON.stringify(Object.fromEntries(Object.entries({json.dumps(inputs)}).map(([k, v]) => [k, {fn_name}(v)]))));'
    )


def test_design_studio_discriminated_interaction_fsm():
    mod_url = json.dumps((STATIC_DIR / "design_studio.js").as_uri())
    res = _run_node_esm(f"""
        import {{ createDesignInteractionState, reduceDesignInteraction as r, getSelectedFromInteraction, deriveDesignAllowedActions as acts }} from {mod_url};
        let s = createDesignInteractionState();
        const initialMode = s.mode;
        s = r(r(s, {{ type: "SELECT_ITEM", kind: "node", id: "n1" }}), {{ type: "MARK_TEXT_DIRTY" }});
        const dirtyAfterMark = s.textEditDirty;
        s = r(s, {{ type: "SELECT_ITEM", kind: "edge", id: "e1" }});
        const dirtyAfterSwitch = s.textEditDirty;
        const edgeActions = acts({{ interaction: s, nodeCount: 2, edgeCount: 1, historyLen: 1, futureLen: 0 }});
        const snap = {{ version: 1, nodes: [{{ id: "n1", x: 48, y: 48 }}], edges: [] }};
        s = r(s, {{ type: "START_DRAG", nodeId: "n1", pointerId: 7, startX: 48, startY: 48, snapshot: snap }});
        const dragActions = acts({{ interaction: s, nodeCount: 2, edgeCount: 1, historyLen: 3, futureLen: 2 }});
        const moved = r(s, {{ type: "MOVE_DRAG", pointerId: 7 }});
        const afterEscDrag = r(moved, {{ type: "CANCEL_DRAG", pointerId: null }});
        let c = r(afterEscDrag, {{ type: "START_CONNECT", fromId: null }});
        const blockedDragInConnectMode = r(c, {{ type: "START_DRAG", nodeId: "n1", pointerId: 1 }}).mode;
        c = r(c, {{ type: "SET_CONNECT_SOURCE", fromId: "n1" }});
        const connectSrcSet = c.fromId;
        c = r(c, {{ type: "SET_CONNECT_SOURCE", fromId: "n1" }});
        const connectSrcToggled = c.fromId;
        c = r(r(c, {{ type: "SET_CONNECT_SOURCE", fromId: "n2" }}), {{ type: "DESELECT" }});
        console.log(JSON.stringify({{
          initialMode, dirtyAfterMark, dirtyAfterSwitch, edgeActions, dragActions,
          modeDuringDrag: s.mode, selDuringDrag: getSelectedFromInteraction(s),
          blockedConnectMode: r(s, {{ type: "START_CONNECT", fromId: "n1" }}).mode,
          blockedSelectMode: r(s, {{ type: "SELECT_ITEM", kind: "edge", id: "e1" }}).mode,
          wrongPointerMoved: r(s, {{ type: "MOVE_DRAG", pointerId: 99 }}).moved, rightPointerMoved: moved.moved,
          afterEscDrag, blockedDragInConnectMode, connectSrcSet, connectSrcToggled,
          connectAfterBgClick: {{ mode: c.mode, fromId: c.fromId }}, afterCancelConnect: r(c, {{ type: "CANCEL_CONNECT" }}).mode,
        }}));
    """)
    edge_actions = res.pop("edgeActions")
    assert "reverse_edge" in edge_actions and "undo" in edge_actions and "redo" not in edge_actions
    assert res == {
        "initialMode": "idle", "dirtyAfterMark": True, "dirtyAfterSwitch": False,
        "modeDuringDrag": "dragging", "selDuringDrag": {"kind": "node", "id": "n1"},
        "dragActions": ["move_node", "commit_drag", "cancel_drag"],
        "blockedConnectMode": "dragging", "blockedSelectMode": "dragging",
        "wrongPointerMoved": False, "rightPointerMoved": True,
        "afterEscDrag": {"mode": "selected", "kind": "node", "id": "n1", "textEditDirty": False},
        "blockedDragInConnectMode": "connecting", "connectSrcSet": "n1", "connectSrcToggled": None,
        "connectAfterBgClick": {"mode": "connecting", "fromId": None}, "afterCancelConnect": "idle",
    }


def test_coding_studio_canonical_runner_state_derivation():
    js_run = {"language": "javascript", "booted": True, "phase": "running"}

    def py_run(phase: str, booted: bool = False) -> dict:
        return {"language": "python", "booted": booted, "phase": phase}
    specs = {
        "jsRunningInJs": ({"language": "javascript", "activeRun": js_run}, {"status": "running", "canRun": False, "canCancel": True}, ["cancel_run"], ["run_tests"]),
        "jsRunningViewedInPy": ({"language": "python", "activeRun": js_run, "pyodideInstalled": True}, {"status": "running_other_lang", "pillText": "Running JS…", "pillTone": "running", "canRun": False, "canCancel": True}, [], ["install_pyodide"]),
        "jsRunningViewedInPyMissing": ({"language": "python", "activeRun": js_run, "pyodideInstalled": False}, {"status": "running_other_lang"}, ["install_pyodide"], []),
        "pyStarting": ({"language": "python", "activeRun": py_run("starting"), "pyodideInstalled": True}, {"status": "booting_pyodide", "pillText": "Starting Python…"}, [], []),
        "pyLoading": ({"language": "python", "activeRun": py_run("loading"), "pyodideInstalled": True}, {"status": "booting_pyodide", "pillText": "Loading Python…"}, [], []),
        "pyRunning": ({"language": "python", "activeRun": py_run("running", True), "pyodideInstalled": True}, {"status": "running", "pillText": "Running…"}, [], []),
        "cancelled": ({"language": "javascript", "activeRun": None, "matchingResult": {"status": "passed", "durationMs": 12}, "cancelled": True}, {"status": "cancelled", "pillText": "Cancelled", "canRun": True, "canCancel": False}, [], []),
        "pyInstalling": ({"language": "python", "pyodideInstalled": False, "pyodideInstalling": True}, {"status": "pyodide_installing", "canRun": False}, [], []),
        "pyUninstalling": ({"language": "python", "pyodideInstalled": True, "pyodideUninstalling": True}, {"status": "pyodide_uninstalling", "canRun": False}, [], []),
        "pyMissing": ({"language": "python", "pyodideInstalled": False}, {"status": "pyodide_missing"}, ["install_pyodide"], []),
        "passed": ({"language": "javascript", "matchingResult": {"status": "passed", "durationMs": 42}}, {"status": "passed", "pillText": "Tests Passed · 42 ms", "pillTone": "pass", "consoleTone": "pass"}, [], []),
        "stale": ({"language": "javascript", "staleResult": True}, {"status": "stale", "pillText": "Modified", "canRun": True}, [], []),
        "pseudo": ({"language": "pseudocode", "testsPresent": False}, {"status": "pseudocode", "canRun": False}, [], []),
    }
    res = _map_js("coding_studio.js", "deriveCodingRunnerState", {k: {"testsPresent": True, **inp} for k, (inp, *_) in specs.items()})
    for name, (_, fields, present, absent) in specs.items():
        assert all(res[name][k] == v for k, v in fields.items()), (name, res[name], fields)
        assert all(a in res[name]["allowedActions"] for a in present) and all(a not in res[name]["allowedActions"] for a in absent)


def test_unified_app_allowed_actions_derivation():
    p_idle = {"opState": "idle", "micState": "idle"}
    specs = {
        "settingsOpen": ({"route": "practice", "modalState": "settings"}, None, None),
        "launchpadPractice": ({"route": "launchpad", "captureState": "idle", "practice": {"practiceEnabled": True, "homeMode": "practice", "opState": "idle"}}, ["start_practice", "switch_home_copilot"], ["start_copilot_capture"]),
        "launchpadCopilotPracticeDisabled": ({"route": "launchpad", "captureState": "idle", "practice": {"practiceEnabled": False, "homeMode": "copilot", "opState": "idle"}}, ["start_copilot_capture"], ["start_practice", "switch_home_practice"]),
        "copilotStreaming": ({"route": "copilot_workspace", "captureState": "streaming", "wsState": "connected", "serverAllowedEvents": ["stop_capture", "dive_deeper", "force_new_card"]}, ["stop_copilot_capture", "dive_deeper"], ["go_home"]),
        "practiceWithCoding": ({"route": "practice", "practice": {**p_idle, "phase": "active", "retryTimerState": "running", "workspaceSaveState": "error", "mountedStudio": {"studio": "coding", "allowedActions": ["cancel_run", "switch_language"]}}}, ["submit_practice_turn", "start_practice_mic", "cancel_practice_retry", "retry_workspace_save", "studio:cancel_run", "studio:switch_language"], []),
        "practiceAwaitingDebrief": ({"route": "practice", "practice": {**p_idle, "phase": "awaiting_debrief", "retryTimerState": "idle"}}, ["finish_practice_debrief"], ["submit_practice_turn"]),
        "practiceCompletedWarning": ({"route": "practice", "practice": {**p_idle, "phase": "completed", "retryTimerState": "warning"}}, ["restart_practice", "cancel_practice_retry"], []),
        "practiceExiting": ({"route": "practice", "practice": {"phase": "active", "opState": "exiting", "micState": "idle"}}, [], ["exit_practice", "submit_practice_turn"]),
    }
    res = _map_js("state_machines.js", "deriveAppAllowedActions", {k: {"modalState": "none", **inp} for k, (inp, *_) in specs.items()})
    assert res["settingsOpen"] == ["close_modal", "save_settings"]
    for name, (_, present, absent) in specs.items():
        if present is not None:
            assert all(a in res[name] for a in present) and all(a not in res[name] for a in absent)


def test_phase3_frontend_contracts():
    contracts = {
        "design_studio.js": ('name: "designStudio"', 'unregister?.("designStudio")', "cancelActiveDrag", 'ev.key === "Escape" && state.interaction.mode === "dragging"', "if (state.destroyed) return;", "lostpointercapture", "dragDisabled", "getStateSnapshot()"),
        "coding_studio.js": ('name: "codingStudio"', 'unregister?.("codingStudio")', "data-cs-cancel", 'msg.type === "status"', "cancelledByLang", "data-cs-editor-hint", 'ev.key === "Shift"', "getStateSnapshot()"),
        "practice_studio.js": ("practiceEnabled:",),
        "app.js": (
            "wsState:", "captureState:", "modalState:", "rightTab:", "wideCopilot:", "selectedQaId:", "themePref:", "theme:",
            "asr:", "diarizer:", "addons:", "profileSummary:", "practiceActive:", "serverMachines", "route:", "practice:",
            "profileAddons:", "activeOps:", "recentTransitions:", "clientMachines:", "allowedActions:",
        ),
    }
    assert all(tok in (STATIC_DIR / fname).read_text(encoding="utf-8") for fname, tokens in contracts.items() for tok in tokens)
