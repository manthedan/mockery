"""Lightweight formal verification of Python + JS state machines and cross-language parity."""

import json
import subprocess
from collections import deque
from enum import StrEnum
from pathlib import Path

from mockery import state_machines as sm

ROOT = Path(__file__).resolve().parent.parent
PYTHON_FSMS = [
    ("vad_turn", sm.VADTurnState, sm.VAD_TURN_TRANSITIONS, sm.VADTurnState.SILENCE, set(), {sm.VADTurnState.SILENCE}),
    ("asr_model", sm.ASRModelState, sm.ASR_MODEL_TRANSITIONS, sm.ASRModelState.IDLE, set(), {sm.ASRModelState.READY}),
    ("session_phase", sm.SessionPhase, sm.SESSION_PHASE_TRANSITIONS, sm.SessionPhase.READY, set(), {sm.SessionPhase.CALIBRATED, sm.SessionPhase.CAPTURING}),
    ("practice_phase", sm.PracticePhase, sm.PRACTICE_PHASE_TRANSITIONS, sm.PracticePhase.ACTIVE, set(), {sm.PracticePhase.COMPLETED}),
    ("addon_pack", sm.AddonPackState, sm.ADDON_PACK_TRANSITIONS, sm.AddonPackState.NOT_INSTALLED, {sm.AddonPackState.COMING_SOON}, {sm.AddonPackState.NOT_INSTALLED, sm.AddonPackState.INSTALLED}),
    ("diarizer_enrollment", sm.DiarizerEnrollmentState, sm.DIARIZER_ENROLLMENT_TRANSITIONS, sm.DiarizerEnrollmentState.UNLOADED, set(), {sm.DiarizerEnrollmentState.COLD_START, sm.DiarizerEnrollmentState.MANUAL_CALIBRATED}),
]


def _bfs(initial: StrEnum, graph: dict[StrEnum, set[StrEnum]]) -> set[StrEnum]:
    seen, q = {initial}, deque([initial])
    while q:
        for nxt in graph.get(q.popleft(), set()):
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return seen


def test_python_fsm_completeness_reachability_and_no_unintended_deadlocks() -> None:
    for name, enum_cls, transitions, initial, isolated, recovery in PYTHON_FSMS:
        members, expected = set(enum_cls), set(enum_cls) - isolated
        assert set(transitions) == members and all(dsts <= members for dsts in transitions.values()), name
        assert _bfs(initial, transitions) == expected and all(_bfs(st, transitions) & recovery for st in expected), name
    assert {sm.PracticePhase.ACTIVE, sm.PracticePhase.AWAITING_DEBRIEF, sm.PracticePhase.COMPLETED} <= sm.PRACTICE_PHASE_TRANSITIONS[sm.PracticePhase.DEBRIEFING]
    assert sm.AddonPackState.ERROR in sm.ADDON_PACK_TRANSITIONS[sm.AddonPackState.INSTALLING]
    assert sm.AddonPackState.INSTALLING in sm.ADDON_PACK_TRANSITIONS[sm.AddonPackState.ERROR]


def test_export_machine_specs_matches_live_enums() -> None:
    specs = sm.export_machine_specs()["machines"]
    assert all(specs[name]["states"] == [s.value for s in enum_cls] for name, enum_cls, *_ in PYTHON_FSMS)


def test_js_client_fsms_reachability_recovery_and_python_parity() -> None:
    node_script = f"""
import * as sm from "./src/mockery/static/state_machines.js";
const factories = [["practice_mic", sm.createPracticeMicMachine], ["practice_op", sm.createPracticeOpMachine], ["practice_retry_timer", sm.createRetryTimerMachine], ["practice_workspace_save", sm.createWorkspaceSaveMachine]];
const bfs = (start, nextFn) => {{ const seen = new Set([start]), q = [start]; while (q.length) for (const n of nextFn(q.shift())) if (!seen.has(n)) {{ seen.add(n); q.push(n); }} return seen; }};
const report = {{ machines: {{}}, phaseActions: {{}} }};
for (const [name, make] of factories) {{
  const m = make(), initial = m.state, graph = {{}};
  const visited = bfs(initial, (s) => {{ m.reset(s, {{ event: "verify" }}); return (graph[s] = m.allowedNext()); }});
  const stuck = [...visited].filter((st) => st !== initial && !bfs(st, (c) => graph[c] || []).has(initial));
  let rejectedIllegal = false;
  try {{ sm.createMachine({{ name: name + "_strict", initial, transitions: graph, strict: true }}).transition("__impossible_state__"); }} catch {{ rejectedIllegal = true; }}
  report.machines[name] = {{ initial, states: [...visited], stuck, rejectedIllegal }};
}}
for (const phase of {json.dumps([s.value for s in sm.PracticePhase])}) {{
  report.phaseActions[phase] = sm.deriveAppAllowedActions({{ route: "practice", modalState: "none", practice: {{ phase, opState: "idle", micState: "idle" }} }});
}}
process.stdout.write(JSON.stringify(report));
"""
    report = json.loads(subprocess.run(["node", "--input-type=module", "-e", node_script], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    assert all(len(info["states"]) >= 3 and info["stuck"] == [] and info["rejectedIllegal"] is True for info in report["machines"].values())
    actions = report["phaseActions"]
    assert {"submit_practice_turn", "finish_practice_debrief"} <= set(actions["active"])
    assert "finish_practice_debrief" in actions["awaiting_debrief"] and "submit_practice_turn" not in actions["awaiting_debrief"]
    assert "submit_practice_turn" not in actions["debriefing"]
    assert "restart_practice" in actions["completed"] and "submit_practice_turn" not in actions["completed"]
