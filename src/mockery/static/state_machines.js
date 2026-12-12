/* Zero-dependency explicit client Finite State Machine primitives and coordinators. */

export function formatApiDetail(detail, fallback = "Request failed") {
  if (typeof detail === "string" && detail.trim()) return detail.trim();
  const msg = detail && typeof detail === "object" ? detail.message || detail.remediation : null;
  return typeof msg === "string" && msg.trim() ? msg.trim() : fallback;
}

export function createMachineRegistry({ maxTransitions = 40 } = {}) {
  const machines = new Map();
  const activeOps = new Map();
  const recentTransitions = [];
  const listOps = () => Array.from(activeOps.values(), (op) => ({ ...op }));
  const getRecentTransitions = () => recentTransitions.map((t) => ({ ...t }));

  return {
    register: (m) => machines.set(m.name, m),
    unregister: (name) => machines.delete(name),
    recordTransition(entry) {
      recentTransitions.push({ ts: Date.now(), ...entry });
      if (recentTransitions.length > maxTransitions) recentTransitions.splice(0, recentTransitions.length - maxTransitions);
    },
    beginOp: (opId, meta = {}) => activeOps.set(opId, { id: opId, startedAt: Date.now(), ...meta }),
    endOp: (opId) => activeOps.delete(opId),
    hasOp: (opId) => activeOps.has(opId),
    listOps,
    getRecentTransitions,
    snapshot() {
      const states = {};
      for (const [name, m] of machines) states[name] = { state: m.state, allowed: m.allowedNext() };
      return { machines: states, activeOps: listOps(), recentTransitions: getRecentTransitions() };
    },
  };
}

export function createMachine({ name, initial, transitions, onTransition = null, registry = null, strict = false }) {
  let current = initial;
  const listeners = new Set(typeof onTransition === "function" ? [onTransition] : []);
  const normalized = Object.fromEntries(
    Object.entries(transitions || {}).map(([k, v]) => [k, v instanceof Set ? v : new Set(v || [])])
  );

  function commit(next, event, reason, kind) {
    const prev = current;
    current = next;
    registry?.recordTransition({ machine: name, from: prev, to: next, event, reason });
    for (const fn of listeners) {
      try { fn(next, prev, { event, reason }); }
      catch (err) { console?.error?.(`[${name}] ${kind} listener error:`, err); }
    }
    return true;
  }

  const machine = {
    name,
    get state() { return current; },
    allowedNext: () => Array.from(normalized[current] || []),
    can: (next) => next === current || Boolean(normalized[current]?.has(next)),
    transition(next, { event = null, reason = null } = {}) {
      if (next === current) return false;
      if (!normalized[current]?.has(next)) {
        const msg = `[${name}] Illegal transition: ${current} -> ${next}${event ? ` (${event})` : ""}`;
        if (strict) throw new Error(msg);
        console?.warn?.(msg);
        return false;
      }
      return commit(next, event || `${current}->${next}`, reason, "Transition");
    },
    reset: (target = initial, { event = "reset", reason = null } = {}) =>
      target === current ? false : commit(target, event, reason, "Reset"),
    subscribe(fn) {
      if (typeof fn === "function") listeners.add(fn);
      return () => listeners.delete(fn);
    },
  };
  registry?.register(machine);
  return machine;
}

export function deriveAppRoute({
  practiceActive = false, captureState = "idle", forceWorkspace = false, hasCopilotContent = false,
}) {
  if (practiceActive) return "practice";
  return hasCopilotContent || captureState !== "idle" || forceWorkspace ? "copilot_workspace" : "launchpad";
}

export function createModalTokenController({ initial = "none", onChange = null, registry = null } = {}) {
  let active = initial;
  let token = 0;
  function emit(next, prev, event) {
    if (next !== prev) registry?.recordTransition({ machine: "modal", from: prev, to: next, event, reason: null });
    onChange?.(next, prev);
  }
  return {
    get state() { return active; },
    get currentToken() { return token; },
    beginRequest: () => ++token,
    isCurrent: (reqToken) => reqToken === token,
    set(next, { reqToken = null, event = "set_modal" } = {}) {
      if (reqToken !== null && reqToken !== token) return false;
      if (reqToken === null) token += 1;
      const prev = active;
      active = next;
      emit(next, prev, event);
      return true;
    },
    closeIf(expectedModal, expectedToken = null) {
      if (active !== expectedModal || (expectedToken !== null && expectedToken !== token)) return false;
      token += 1;
      const prev = active;
      active = "none";
      emit("none", prev, `close_if_${expectedModal}`);
      return true;
    },
  };
}

export const createPracticeMicMachine = (registry = null, onTransition = null) =>
  createMachine({
    name: "practice_mic", initial: "idle", registry, onTransition,
    transitions: {
      idle: ["requesting_mic", "transcribing"],
      requesting_mic: ["recording", "idle"],
      recording: ["transcribing", "idle"],
      transcribing: ["idle"],
    },
  });

export function createPracticeOpMachine(registry = null, onTransition = null) {
  const ops = ["starting", "opening", "submitting_turn", "requesting_hint", "advancing", "debriefing", "submitting_retry", "exiting"];
  const transitions = { idle: ops };
  for (const op of ops) transitions[op] = op === "exiting" ? ["idle"] : ["idle", "exiting"];
  return createMachine({ name: "practice_op", initial: "idle", registry, onTransition, transitions });
}

export const createRetryTimerMachine = (registry = null, onTransition = null) =>
  createMachine({
    name: "practice_retry_timer", initial: "idle", registry, onTransition,
    transitions: { idle: ["running"], running: ["warning", "expired", "idle"], warning: ["expired", "idle"], expired: ["running", "idle"] },
  });

export const createWorkspaceSaveMachine = (registry = null, onTransition = null) =>
  createMachine({
    name: "practice_workspace_save", initial: "saved", registry, onTransition,
    transitions: { saved: ["dirty", "saving"], dirty: ["saving", "saved"], saving: ["saved", "dirty", "error"], error: ["dirty", "saving", "saved"] },
  });

export function createRedactionQueueCoordinator() {
  let epoch = 0, queue = [], draining = false;
  return {
    get epoch() { return epoch; },
    get pendingCount() { return queue.length; },
    get busy() { return draining; },
    invalidate() { epoch += 1; queue = []; return epoch; },
    enqueue(op) {
      const last = queue[queue.length - 1];
      if (op.type === "prefs" && last?.type === "prefs" && last.epoch === epoch) { last.payload = { ...last.payload, ...op.payload }; return epoch; }
      queue.push({ ...op, epoch });
      return epoch;
    },
    async drain(executor) {
      if (draining) return;
      draining = true;
      try {
        while (queue.length > 0) {
          const op = queue.shift();
          if (op.epoch === epoch) await executor(op, () => op.epoch === epoch, () => queue.length === 0);
        }
      } finally { draining = false; }
    },
  };
}

export function createPackOpTracker(registry = null) {
  const ops = new Map();
  const listeners = new Set();
  const notify = (packId, op) => {
    for (const fn of listeners) {
      try { fn(packId, op); }
      catch (err) { console?.error?.(`[pack_ops] Listener error for ${packId}:`, err); }
    }
  };
  return {
    get: (id) => ops.get(id) || "idle",
    isBusy: (id) => ops.has(id),
    isInstalling: (id) => ops.get(id) === "installing",
    isUninstalling: (id) => ops.get(id) === "uninstalling",
    begin(id, op) {
      if (ops.has(id)) return false;
      ops.set(id, op);
      registry?.beginOp(`pack:${id}`, { packId: id, op });
      notify(id, op);
      return true;
    },
    end(id) {
      if (!ops.has(id)) return;
      ops.delete(id);
      registry?.endOp(`pack:${id}`);
      notify(id, "idle");
    },
    snapshot: () => Object.fromEntries(ops),
    subscribe(fn) {
      if (typeof fn === "function") listeners.add(fn);
      return () => listeners.delete(fn);
    },
  };
}

export function deriveAppAllowedActions({
  route = "launchpad", modalState = "none", captureState = "idle",
  wsState = "disconnected", serverAllowedEvents = [], practice = null,
} = {}) {
  const actions = [];
  const add = (a) => { if (a && !actions.includes(a)) actions.push(a); };

  if (modalState && modalState !== "none") {
    add("close_modal");
    if (modalState === "settings") add("save_settings");
    if (modalState === "profile") add("manage_profile");
    return actions;
  }
  add("open_settings");
  add("open_profile");

  if (route === "launchpad") {
    const enabled = practice?.practiceEnabled !== false;
    const isPractice = enabled && practice?.homeMode === "practice";
    const busy = practice?.opState && practice.opState !== "idle";
    if (captureState === "idle" && !busy) add(isPractice ? "start_practice" : "start_copilot_capture");
    if (enabled) add(isPractice ? "switch_home_copilot" : "switch_home_practice");
  } else if (route === "copilot_workspace") {
    add("switch_right_tab");
    if (captureState === "idle") { add("go_home"); if (wsState === "connected") add("start_copilot_capture"); }
    else if (captureState === "streaming") add("stop_copilot_capture");
    if (Array.isArray(serverAllowedEvents)) {
      for (const e of serverAllowedEvents) if (typeof e === "string" && e.trim()) add(e.trim());
    }
  } else if (route === "practice") {
    const opState = practice?.opState || "idle", phase = practice?.phase || null;
    if (opState !== "exiting") add("exit_practice");
    if (phase === "active" && opState === "idle") {
      ["submit_practice_turn", "request_practice_hint", "advance_practice_question", "finish_practice_debrief"].forEach(add);
      if (practice?.micState === "idle") add("start_practice_mic");
      if (practice?.micState === "recording") add("stop_practice_mic");
    } else if (phase === "awaiting_debrief" && opState === "idle") add("finish_practice_debrief");
    if (practice?.retryTimerState === "running" || practice?.retryTimerState === "warning") add("cancel_practice_retry");
    if (practice?.workspaceSaveState === "error") add("retry_workspace_save");
    if (phase === "completed" && opState === "idle") add("restart_practice");
    if (Array.isArray(practice?.mountedStudio?.allowedActions)) {
      for (const a of practice.mountedStudio.allowedActions) if (typeof a === "string" && a.trim()) add(`studio:${a.trim()}`);
    }
  }
  return actions;
}
