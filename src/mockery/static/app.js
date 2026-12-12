import {
  createProfileAddonsController,
  patchDownloadProgressBarEl,
  reconcileKeyedRows,
  renderDownloadProgressBarHtml,
} from "./profile_addons.js";
import { createPracticeStudioController } from "./practice_studio.js";
import { createSystemDesignStudioPlugin } from "./design_studio.js";
import { createCodingStudioPlugin } from "./coding_studio.js";
import {
  createMachine,
  createMachineRegistry,
  createModalTokenController,
  createPackOpTracker,
  deriveAppAllowedActions,
  deriveAppRoute,
  formatApiDetail,
} from "./state_machines.js";

const CHANNEL_INTERVIEWER = 0x01;
const CHANNEL_CANDIDATE = 0x02;
const CHANNEL_ROOM_MIC = 0x03;
const INTERVIEW_LIMIT_SEC = 45 * 60;
const DL_RING_CIRCUMFERENCE = 2 * Math.PI * 7.5;

const TYPE_SHORT_LABELS = { behavioral: "Behavioral", system_design: "System Design", coding: "Coding", general: "General" };
const SIGNAL_LABELS = { strong_hire: "Strong Hire", lean_hire: "Lean Hire", lean_no_hire: "Lean No", strong_no_hire: "Strong No" };
const HUMANIZED_ENUMS = { ...SIGNAL_LABELS, ...TYPE_SHORT_LABELS };
const PHASE_LABELS = {
  ready: "Not started", capturing: "Recording", awaiting_self_rating: "Waiting for your call",
  rated: "Call locked", calibrating: "Auditing…", calibrated: "Calibrated",
};
const MODE_NOTES = {
  remote_meet: "Your mic and the Meet tab are captured separately. Wear headphones.",
  in_person: "For in-person or solo practice. Speakers are told apart automatically.",
};
const START_HINTS = {
  remote_meet: "Chrome will ask for your Meet tab, then your microphone.",
  in_person: "Chrome will ask for your microphone.",
};
const WS_TRANSITIONS = {
  connecting: new Set(["connected", "reconnecting"]),
  connected: new Set(["reconnecting"]),
  reconnecting: new Set(["connecting", "connected"]),
};
const CAPTURE_TRANSITIONS = {
  idle: new Set(["requesting_permissions"]),
  requesting_permissions: new Set(["streaming", "idle"]),
  streaming: new Set(["stopping", "idle"]),
  stopping: new Set(["idle"]),
};
const MODAL_IDS = { settings: "settingsModal", history: "historyModal", onboarding: "onboardingModal", profile: "profileModal" };
const POPOVER_PAIRS = [
  ["sessionContextBtn", "sessionSetupPopover"],
  ["transcriptMenuBtn", "transcriptMenuPopover"],
  ["downloadsBtn", "downloadsPopover"],
];
const ICON_COPY = `<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><rect x="5.5" y="5.5" width="7.75" height="7.75" rx="1.75" stroke="currentColor" stroke-width="1.4"/><path d="M10.5 5.5V4.25A1.5 1.5 0 009 2.75H4.25a1.5 1.5 0 00-1.5 1.5V9a1.5 1.5 0 001.5 1.5H5.5" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg>`;
const ICON_CHECK = `<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M3.5 8.4l3 3 6-6.6" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

const clientMachines = createMachineRegistry({ maxTransitions: 40 });
const packOps = createPackOpTracker(clientMachines);

const state = {
  wsState: "connecting", captureState: "idle", modalState: "none", route: "launchpad",
  rightTab: "probes", wideCopilot: false, editingSelfRating: false, searchQuery: "",
  simulatorOpen: false, forceWorkspace: false, ws: null, wsReconnectTimer: null, outbox: [],
  session: null, optimisticBackup: null, selectedQaId: null,
  asr: { state: "loading", generation: 0, last_inference_ms: 0 },
  diarizer: null, llm: null, manualSpeaker: "interviewer", askedProbes: new Set(),
  baseElapsedMs: 0, localSegmentStartedAt: null, timerHandle: null, stopFallbackTimer: null,
  toastTimer: null, navLockUntil: 0, pendingNewSession: false, pendingQARerender: false,
  savingSettings: false, loadingSavedSession: false, sharedAudioCtx: null, audioCleanupFns: [],
  audioFlushFns: [], lastSyncedSessionId: null, activeCitationUttId: null, homeVisible: false,
  streamingCalibrationMd: "", calibrationStreamRaf: null, discovery: null, onboardingChecked: false,
  onboardProvider: "gemini", onboardStep: "ai", addons: null, tts: null, profileSummary: null,
  practiceActive: false, clientMachines, packOps,
};

let profileAddons = null;
let practiceStudio = null;

const _mockeryStateDescriptor = {
  get() {
    const regSnap = clientMachines.snapshot();
    const practiceSnap = practiceStudio?.getStateSnapshot?.() || null;
    const serverMachines = state.session?.state_machines || null;
    return {
      wsState: state.wsState, captureState: state.captureState, modalState: state.modalState,
      onboardStep: state.onboardStep, rightTab: state.rightTab, wideCopilot: state.wideCopilot,
      selectedQaId: state.selectedQaId,
      themePref: document.documentElement.getAttribute("data-theme-pref"),
      theme: document.documentElement.getAttribute("data-theme"),
      asr: state.asr, diarizer: state.diarizer, addons: state.addons, tts: state.tts,
      profileSummary: state.profileSummary, practiceActive: state.practiceActive,
      serverMachines, route: state.route, practice: practiceSnap,
      profileAddons: profileAddons?.getStateSnapshot?.() || null,
      activeOps: regSnap.activeOps, recentTransitions: regSnap.recentTransitions,
      clientMachines: regSnap.machines,
      allowedActions: deriveAppAllowedActions({
        route: state.route, modalState: state.modalState, captureState: state.captureState,
        wsState: state.wsState, serverAllowedEvents: serverMachines?.session?.allowed_events || [],
        practice: practiceSnap,
      }),
    };
  },
};
Object.defineProperty(window, "__MOCKERY_STATE__", _mockeryStateDescriptor);
Object.defineProperty(window, "__MOCK_HELPER_STATE__", _mockeryStateDescriptor);

const el = (id) => document.getElementById(id);
const setHidden = (idOrNode, hide) => (typeof idOrNode === "string" ? el(idOrNode) : idOrNode)?.classList.toggle("hidden", Boolean(hide));
const postJson = (url, body) =>
  fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const syncPills = (selector, attr, val, { ariaPressed = false } = {}) => {
  for (const b of document.querySelectorAll(selector)) {
    const on = b.getAttribute(attr) === val;
    b.classList.toggle("active", on);
    if (ariaPressed) b.setAttribute("aria-pressed", String(on));
  }
};
const setBtnBusy = (btn, busy, label) => {
  if (!btn) return;
  btn.disabled = busy;
  if (busy) btn.classList.add("is-loading");
  else btn.classList.remove("is-loading");
  btn.setAttribute("aria-busy", String(busy));
  if (label !== undefined) btn.textContent = label;
};

/* ---------------- Theme Management ---------------- */

const colorSchemeMql = window.matchMedia?.("(prefers-color-scheme: light)") || null;

function applyTheme(pref) {
  const valid = pref === "light" || pref === "dark" || pref === "auto" ? pref : "auto";
  localStorage.setItem("mockery_theme", valid);
  const resolved = valid === "auto" ? (colorSchemeMql?.matches ? "light" : "dark") : valid;
  document.documentElement.setAttribute("data-theme-pref", valid);
  document.documentElement.setAttribute("data-theme", resolved);
  syncPills("[data-theme-set]", "data-theme-set", valid, { ariaPressed: true });
}

function initTheme() {
  const readPref = () => localStorage.getItem("mockery_theme") || localStorage.getItem("mock_helper_theme") || "auto";
  applyTheme(readPref());
  colorSchemeMql?.addEventListener?.("change", () => { if (readPref() === "auto") applyTheme("auto"); });
  for (const btn of document.querySelectorAll("[data-theme-set]")) {
    btn.addEventListener("click", () => applyTheme(btn.getAttribute("data-theme-set")));
  }
}

/* ---------------- Core State Helpers ---------------- */

let _wsHadConnected = false;
let _wsLostConnection = false;
let _lastModalTrigger = null;

const wsMachine = createMachine({
  name: "ws_transport", initial: "connecting", transitions: WS_TRANSITIONS, registry: clientMachines, strict: false,
  onTransition: (next, prev) => {
    state.wsState = next;
    renderConnectionIndicator();
    if (next === "reconnecting" && prev === "connected") {
      _wsLostConnection = true;
      showToast("Lost the connection. Reconnecting…", 3000);
    } else if (next === "connected") {
      if (_wsHadConnected && _wsLostConnection) showToast("Reconnected.", 2000);
      _wsHadConnected = true;
      _wsLostConnection = false;
    }
  },
});

const captureMachine = createMachine({
  name: "copilot_capture", initial: "idle", transitions: CAPTURE_TRANSITIONS, registry: clientMachines, strict: true,
  onTransition: (next) => {
    state.captureState = next;
    renderCaptureControls();
    renderWorkspaceMode();
  },
});

const _modalRootFor = (name) => (MODAL_IDS[name] ? el(MODAL_IDS[name]) : null);
const _focusableIn = (root) =>
  root
    ? [...root.querySelectorAll('a[href], button:not([disabled]), input:not([disabled]):not([type="hidden"]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])')]
        .filter((n) => n.offsetParent !== null && !n.closest(".hidden"))
    : [];

const modalCtrl = createModalTokenController({
  initial: "none", registry: clientMachines,
  onChange: (next, prev) => {
    if (prev === "none" && next !== "none") {
      _lastModalTrigger = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    }
    state.modalState = next;
    for (const [k, id] of Object.entries(MODAL_IDS)) setHidden(id, next !== k);
    if (next !== "none") {
      const root = _modalRootFor(next);
      const focusables = _focusableIn(root);
      if (focusables.length && root && !root.contains(document.activeElement)) focusables[0].focus({ preventScroll: true });
    } else if (prev !== "none" && _lastModalTrigger?.isConnected) {
      try { _lastModalTrigger.focus({ preventScroll: true }); } catch {}
      _lastModalTrigger = null;
    }
    if (prev === "onboarding" && next !== "onboarding") {
      if (state.onboardStep === "packs") {
        try { window.localStorage?.setItem("mockery_onboard_packs_seen", "1"); } catch {}
      }
      if (!practiceStudio?.isPracticeActive?.()) practiceStudio?.stopSpeaking?.();
    }
  },
});

const setWsState = (next, event = null) => wsMachine.transition(next, { event });
const setCaptureState = (next, event = null) => captureMachine.transition(next, { event });
const setModalState = (next, opts = {}) => modalCtrl.set(next, opts);

function closeAllPopovers() {
  for (const [btnId, popId] of POPOVER_PAIRS) {
    setHidden(popId, true);
    el(btnId)?.setAttribute("aria-expanded", "false");
  }
}

/* ---------------- Background Downloads Tray ---------------- */

const recentDownloads = new Map();
const prevInstallingPackIds = new Set();
let addonsPollTimer = null;
let addonsPollInFlight = false;

const isParakeetAsrDownloading = () =>
  Boolean(state.asr?.download_progress) && (state.asr.state === "loading" || state.asr.state === "switching");

function applyFullStatusPoll(st, fallbackAddons = null) {
  if (st.vad) state.vad = st.vad;
  if (st.asr) { state.asr = st.asr; renderAsrBadge(); }
  if (st.addons || fallbackAddons) applyAddonsLiveUpdate(st.addons || fallbackAddons, st.tts || null, null, {});
  else renderDownloadsTray();
  if (st.profile_summary) profileAddons?.applyStatusSnapshot({ profile_summary: st.profile_summary });
}

function syncAddonsFallbackPoll() {
  const anyPackInstalling = (state.addons?.packs || []).some((p) => p.state === "installing");
  const wsOpen = state.ws?.readyState === WebSocket.OPEN;
  if ((anyPackInstalling || isParakeetAsrDownloading()) && !wsOpen) {
    if (addonsPollTimer) return;
    addonsPollTimer = setInterval(async () => {
      if (addonsPollInFlight) return;
      addonsPollInFlight = true;
      try {
        const curPacks = state.addons?.packs || [];
        const hadInstalling = curPacks.some((p) => p.state === "installing");
        const hadRampart = curPacks.some((p) => p.id === "rampart_pii" && p.state === "installing");
        if (isParakeetAsrDownloading()) {
          const stRes = await fetch("/api/status");
          if (stRes.ok) applyFullStatusPoll(await stRes.json());
          return;
        }
        const res = await fetch("/api/addons");
        if (!res.ok) return;
        const addons = await res.json();
        const stillInstalling = (addons?.packs || []).some((p) => p.state === "installing");
        const rampartReady = (addons?.packs || []).some((p) => p.id === "rampart_pii" && p.state === "installed");
        if (hadInstalling && !stillInstalling) {
          const stRes = await fetch("/api/status").catch(() => null);
          if (stRes?.ok) {
            applyFullStatusPoll(await stRes.json(), addons);
            if (hadRampart && rampartReady) profileAddons?.refreshProfile();
            return;
          }
        }
        applyAddonsLiveUpdate(addons, null, null, {});
        if (hadRampart && rampartReady) profileAddons?.refreshProfile();
      } catch {} finally { addonsPollInFlight = false; }
    }, 1200);
  } else if (addonsPollTimer) {
    clearInterval(addonsPollTimer);
    addonsPollTimer = null;
  }
}

function collectDownloadTrayItems() {
  const items = [];
  const activeIds = new Set();
  for (const pk of state.addons?.packs || []) {
    if (pk.state !== "installing") continue;
    activeIds.add(pk.id);
    items.push({
      id: pk.id, name: pk.name || pk.id, kind: "active", progress: pk.progress || null,
      detail: pk.status_detail || "Downloading…", canCancel: pk.progress?.cancellable !== false,
    });
  }
  if (isParakeetAsrDownloading()) {
    const isV3 = String(state.asr?.model_id || "").includes("v3");
    if (!activeIds.has(isV3 ? "parakeet_v3" : "parakeet_v2")) {
      items.push({
        id: "__asr_startup__", name: isV3 ? "Multilingual Speech Recognition" : "English Speech Recognition",
        kind: "active", progress: state.asr.download_progress, detail: "Downloading speech model…", canCancel: false,
      });
    }
  }
  for (const rec of recentDownloads.values()) {
    if (!activeIds.has(rec.id)) {
      items.push({ id: rec.id, name: rec.name, kind: rec.status === "error" ? "error" : "done", error: rec.error || "" });
    }
  }
  return items;
}

function renderDownloadsTray() {
  const [anchor, btn, ring, label, popStatus, popList, pop] = [
    "downloadsAnchor", "downloadsBtn", "downloadsRingFill", "downloadsBtnLabel",
    "downloadsPopoverStatus", "downloadsPopoverList", "downloadsPopover",
  ].map(el);
  if (!anchor || !btn || !popList) return;
  const items = collectDownloadTrayItems();
  const active = items.filter((i) => i.kind === "active"), errors = items.filter((i) => i.kind === "error"), done = items.filter((i) => i.kind === "done");
  const popOpen = pop && !pop.classList.contains("hidden");
  if (!items.length && !popOpen) return anchor.classList.add("hidden");
  anchor.classList.remove("hidden");
  btn.classList.toggle("is-active", active.length > 0);
  btn.classList.toggle("is-error", !active.length && errors.length > 0);
  btn.classList.toggle("is-done", !active.length && !errors.length && done.length > 0);
  let ringFraction = 0, triggerText = "";
  if (active.length) {
    let totalBytes = 0, doneBytes = 0, pctSum = 0, pctCount = 0;
    for (const { progress: p } of active) {
      if (p?.bytes_total > 0) { totalBytes += p.bytes_total; doneBytes += Math.min(p.bytes_total, p.bytes_done || 0); }
      if (typeof p?.percent === "number") { pctSum += p.percent; pctCount += 1; }
    }
    const aggPct = totalBytes > 0 ? Math.min(99, (doneBytes / totalBytes) * 100) : pctCount > 0 ? pctSum / pctCount : 12;
    ringFraction = Math.max(0.08, Math.min(1, aggPct / 100));
    triggerText = totalBytes > 0 || pctCount > 0
      ? (active.length > 1 ? `${active.length} · ${Math.round(aggPct)}%` : `${Math.round(aggPct)}%`)
      : (active.length > 1 ? `${active.length} downloading` : "Downloading");
  } else if (errors.length) { ringFraction = 1; triggerText = "Failed"; }
  else if (done.length) { ringFraction = 1; triggerText = "Ready"; }
  if (ring) {
    ring.style.strokeDasharray = DL_RING_CIRCUMFERENCE.toFixed(2);
    ring.style.strokeDashoffset = (DL_RING_CIRCUMFERENCE * (1 - ringFraction)).toFixed(2);
  }
  if (label) label.textContent = triggerText;
  if (popStatus) popStatus.textContent = active.length ? `${active.length} active` : items.length ? "Finished" : "Idle";
  if (!items.length) { popList.innerHTML = `<div class="profile-empty-note">No active downloads.</div>`; return; }
  reconcileKeyedRows(popList, items, {
    idAttr: "data-dl-row-id", sigAttr: "data-dl-row-sig",
    getId: (it) => it.id, getSig: (it) => `${it.id}|${it.kind}|${Boolean(it.canCancel)}|${it.error || ""}`,
    patchRow: (rowEl, it) => { if (it.kind === "active") patchDownloadProgressBarEl(rowEl.querySelector(".dl-item-progress"), it.progress, it.detail); },
    renderRowHtml: (it, sig) => {
      const id = escapeHtml(it.id);
      let actionsHtml = `<span class="dl-item-state is-ok">Ready</span><button type="button" class="btn-inline-cancel" data-dl-dismiss="${id}">Clear</button>`;
      let extraHtml = "";
      if (it.kind === "active") {
        actionsHtml = it.canCancel ? `<button type="button" class="btn-inline-cancel" data-dl-cancel="${id}">Cancel</button>` : `<span class="dl-item-state">${it.id === "__asr_startup__" ? "Automatic" : "Finalizing…"}</span>`;
        extraHtml = `<div class="dl-item-progress">${renderDownloadProgressBarHtml(it.progress, it.detail)}</div>`;
      } else if (it.kind === "error") {
        actionsHtml = `<button type="button" class="btn-inline-retry" data-dl-retry="${id}">Retry</button><button type="button" class="btn-inline-cancel" data-dl-dismiss="${id}">Dismiss</button>`;
        extraHtml = `<div class="dl-item-err">${escapeHtml(it.error || "Download failed — please retry.")}</div>`;
      }
      return `<div class="dl-item" data-dl-row-id="${id}" data-dl-row-sig="${escapeHtml(sig)}"><div class="dl-item-head"><span class="dl-item-title">${escapeHtml(it.name)}</span><span class="dl-item-actions">${actionsHtml}</span></div>${extraHtml}</div>`;
    },
  });
}

function applyAddonsLiveUpdate(addons, tts = null, profile = null, { packId = null, event = null } = {}) {
  if (!addons) return;
  const snap = profile ? { addons, tts, profile } : tts ? { addons, tts } : { addons };
  if (profileAddons && profileAddons.applyStatusSnapshot(snap) === false) return;
  const nextInstalling = new Set();
  for (const pk of addons.packs || []) {
    const name = pk.name || pk.id;
    if (pk.state === "installing") { nextInstalling.add(pk.id); recentDownloads.delete(pk.id); }
    else if (prevInstallingPackIds.has(pk.id) || (packId === pk.id && ["installed", "error", "cancelled"].includes(event))) {
      if (pk.state === "installed") {
        recentDownloads.set(pk.id, { id: pk.id, name, status: "installed", error: "", updatedAt: Date.now() });
        showToast(`${name} is ready.`, 3200);
        if (pk.id === "rampart_pii" && !profile && state.modalState === "profile") profileAddons?.refreshProfile();
      } else if (pk.state === "error") {
        const err = pk.error || "Download failed — please retry.";
        recentDownloads.set(pk.id, { id: pk.id, name, status: "error", error: err, updatedAt: Date.now() });
        showToast(pk.error || `${name} failed to download.`, 4500);
      } else if (event === "cancelled") { recentDownloads.delete(pk.id); showToast(`${name} download cancelled.`, 2400); }
    }
  }
  prevInstallingPackIds.clear();
  for (const id of nextInstalling) prevInstallingPackIds.add(id);
  renderDownloadsTray();
  syncAddonsFallbackPoll();
}

function showToast(message, durationMs = 4000) {
  const banner = el("toastBanner");
  banner.textContent = message;
  banner.classList.remove("hidden");
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => banner.classList.add("hidden"), durationMs);
}

const fmtClock = (s) => {
  const t = Math.max(0, Math.floor(s));
  return `${String(Math.floor(t / 60)).padStart(2, "0")}:${String(t % 60).padStart(2, "0")}`;
};
const fmtMs = (ms) => fmtClock(Math.floor((ms || 0) / 1000));
const escapeHtml = (str) =>
  String(str ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const escapeRegExp = (str) => str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const allowedEventsSet = () => new Set(state.session?.state_machines?.session?.allowed_events || []);

/* ---------------- WebSocket Transport ---------------- */

function saveOptimisticBackup() {
  const sm = state.session?.state_machines;
  if (!sm || state.optimisticBackup) return;
  state.optimisticBackup = {
    sessionId: state.session.id, phase: sm.session?.phase,
    allowed_events: [...(sm.session?.allowed_events || [])], jobs: { ...(sm.jobs || {}) },
  };
}

function rollbackOptimisticState() {
  const b = state.optimisticBackup;
  state.optimisticBackup = null;
  if (!b || state.session?.id !== b.sessionId || !state.session.state_machines) return;
  const sm = state.session.state_machines;
  if (sm.session) { sm.session.phase = b.phase; sm.session.allowed_events = b.allowed_events; }
  if (sm.jobs) sm.jobs = { ...sm.jobs, ...b.jobs };
  renderPhaseAndControls();
  renderQAList();
  renderCalibrationPanel();
}

function clearCalibStream() {
  state.streamingCalibrationMd = "";
  if (state.calibrationStreamRaf) { cancelAnimationFrame(state.calibrationStreamRaf); state.calibrationStreamRaf = null; }
}

function connectWS() {
  clearTimeout(state.wsReconnectTimer);
  state.wsReconnectTimer = null;
  if (state.wsState === "reconnecting") setWsState("connecting", "ws_reconnect");
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}/ws/session?compact=1`);
  ws.binaryType = "arraybuffer";
  state.ws = ws;

  ws.onopen = () => {
    if (state.ws !== ws) return;
    clearTimeout(state.wsReconnectTimer);
    state.wsReconnectTimer = null;
    setWsState("connected", "ws_open");
    while (state.outbox.length && ws.readyState === WebSocket.OPEN) {
      const raw = state.outbox.shift();
      ws.send(raw);
    }
    if (state.modalState === "profile") profileAddons?.refreshProfile();
    syncAddonsFallbackPoll();
  };
  ws.onmessage = (ev) => { if (state.ws === ws) handleServerMessage(JSON.parse(ev.data)); };
  ws.onclose = () => {
    if (state.ws !== ws) return;
    state.pendingNewSession = false;
    rollbackOptimisticState();
    setWsState("reconnecting", "ws_close");
    state.captureRequest?.reject(new Error("Connection interrupted."));
    if (state.captureState === "streaming") {
      stopCaptureSession({ flush: false });
      showToast("Recording interrupted. Check the transcript and resume when reconnected.", 8000);
    }
    syncAddonsFallbackPoll();
    clearTimeout(state.wsReconnectTimer);
    state.wsReconnectTimer = setTimeout(() => { state.wsReconnectTimer = null; connectWS(); }, 1400);
  };
}

function sendCmd(payload) {
  const serialized = JSON.stringify(payload);
  if (state.ws?.readyState === WebSocket.OPEN) state.ws.send(serialized);
  else if (state.outbox.length < 32) state.outbox.push(serialized);
}

function sendBinaryPcm(channelId, pcmArrayBuffer) {
  if (state.ws?.readyState !== WebSocket.OPEN) return;
  const pcmBytes = new Uint8Array(pcmArrayBuffer);
  const packet = new Uint8Array(1 + pcmBytes.byteLength);
  packet[0] = channelId;
  packet.set(pcmBytes, 1);
  state.ws.send(packet.buffer);
}

/* ---------------- Server Event Handling ---------------- */

function handleServerMessage(msg) {
  if (msg.storage && msg.storage.session_id === (msg.session || state.session)?.id) {
    const failed = msg.storage.unsaved;
    setHidden("retryLiveSave", !failed);
    if (failed && (!state.saveFailed || msg.save_failed)) showToast("Interview could not be saved. Check disk space and retry before leaving.", 8000);
    else if (!failed && state.saveFailed && state.session?.id === msg.storage.session_id) showToast("Interview saved.");
    state.saveFailed = failed;
  }
  if (msg.archive_failed && state.archiveWarning !== msg.session?.id) {
    state.archiveWarning = msg.session.id;
    showToast("The audio file may be incomplete. Audio saving was turned off.", 8000);
  }
  if (msg.type === "capture_accepted") return state.captureRequest?.resolve();
  if (state.captureRequest && (msg.event === "start_capture" || msg.type === "capture_error" || msg.type === "error")) {
    return state.captureRequest.reject(new Error(msg.remediation || msg.message || "Capture rejected."));
  }
  if (msg.diarizer) state.diarizer = msg.diarizer;
  if (msg.vad) state.vad = msg.vad;
  if (msg.asr) { state.asr = msg.asr; renderAsrBadge(); renderDownloadsTray(); }
  if (msg.type === "addons_status") return applyAddonsLiveUpdate(msg.addons, msg.tts || null, msg.profile || null, { packId: msg.pack_id || null, event: msg.event || null });
  if (msg.addons) applyAddonsLiveUpdate(msg.addons, msg.tts || null, msg.profile || null, {});
  if (msg.type === "transition_rejected" || msg.type === "error" || msg.type === "capture_error") {
    state.pendingNewSession = false;
    rollbackOptimisticState();
    if (msg.type === "capture_error") {
      if (state.captureState === "streaming" || state.captureState === "starting") stopCaptureSession({ flush: false });
      if (!(state.session?.utterances || []).length) { state.forceWorkspace = false; renderWorkspaceMode(); }
      return showToast(msg.message || "Capture failed to start.", 4500);
    }
    return showToast(msg.remediation || msg.message || (msg.type === "error" ? "Something went wrong." : "That isn't available right now."));
  }
  if (msg.type === "manual_speaker") { state.manualSpeaker = msg.manual_speaker; return renderSpeakerToggle(); }
  if (msg.type === "dive_deeper_loading") {
    const qa = (state.session?.qa_groups_resolved || []).find((q) => q.id === msg.qa_id);
    if (qa) { qa.probe_state = "loading"; renderQAList(); renderProbesPanel(); }
    return;
  }
  if (msg.type === "dive_deeper_result") {
    if (!state.selectedQaId) state.selectedQaId = msg.result.qa_id;
    if (state.selectedQaId === msg.result.qa_id) activateRightTab("probes");
    return;
  }
  if (msg.type === "regroup_loading") {
    const sm = state.session?.state_machines;
    if (sm?.jobs) {
      saveOptimisticBackup();
      sm.jobs.regroup = "running";
      sm.session.allowed_events = sm.session.allowed_events.filter((e) => !["force_new_card", "split_card", "merge_card", "regroup_cards"].includes(e));
      renderPhaseAndControls(); renderQAList();
    }
    return;
  }
  if (msg.type === "calibration_loading") {
    clearCalibStream();
    if (state.session?.state_machines) {
      saveOptimisticBackup();
      state.session.state_machines.jobs.calibration = "running";
      state.session.state_machines.session.phase = "calibrating";
      state.editingSelfRating = false;
      renderPhaseAndControls(); renderCalibrationPanel();
    }
    return activateRightTab("calibration");
  }
  if (msg.type === "calibration_delta") {
    if (!state.session || (msg.session_id && msg.session_id !== state.session.id) || typeof msg.delta !== "string" || !msg.delta) return;
    state.streamingCalibrationMd += msg.delta;
    if (!state.calibrationStreamRaf) state.calibrationStreamRaf = requestAnimationFrame(() => { state.calibrationStreamRaf = null; renderCalibrationPanel(); });
    return;
  }
  if (msg.type === "calibration_ready") {
    state.optimisticBackup = null; clearCalibStream();
    if (state.session) state.session.calibration_markdown = msg.markdown;
    state.editingSelfRating = false;
    return renderCalibrationPanel();
  }
  if (msg.type === "utterance_draft") return applyUtteranceDraftPatch(msg);
  if (msg.type !== "session_state") return;
  state.optimisticBackup = null;
  const prevSelected = state.selectedQaId, prevSessionId = state.session?.id;
  if (msg.compact) {
    const session = msg.session, byId = new Map(session.utterances.map((u) => [u.id, u]));
    const resolve = (ids) => ids.map((id) => byId.get(id)).filter(Boolean);
    session.warmup_resolved = resolve(session.warmup_utterance_ids);
    session.qa_groups_resolved = session.qa_groups.map((qa) => ({ ...qa, utterances: resolve(qa.utterance_ids) }));
  }
  state.session = msg.session;
  if (msg.calibration_discarded) {
    clearCalibStream();
    showToast("The interview changed during calibration. Run the audit again.", 6000);
  }
  if (prevSessionId && msg.session.id !== prevSessionId) clearCalibStream();
  if (msg.manual_speaker) state.manualSpeaker = msg.manual_speaker;
  if (msg.session_ended && state.captureState === "stopping") { clearTimeout(state.stopFallbackTimer); state.stopFallbackTimer = null; setCaptureState("idle"); }
  if (state.pendingNewSession && prevSessionId && msg.session.id !== prevSessionId) {
    state.pendingNewSession = false; state.askedProbes.clear(); state.editingSelfRating = false; state.forceWorkspace = false;
  }
  if (state.captureState !== "streaming" && typeof msg.session.live_elapsed_ms === "number") {
    state.baseElapsedMs = msg.session.live_elapsed_ms; renderTimerPill(state.baseElapsedMs / 1000);
  }
  const qas = state.session.qa_groups_resolved || [];
  if (msg.opened_new_qa && msg.latest_qa_id) state.selectedQaId = msg.latest_qa_id;
  else if (!prevSelected || !qas.some((q) => q.id === prevSelected)) state.selectedQaId = qas.length ? qas[qas.length - 1].id : null;
  if (msg.session_ended && !state.pendingNewSession && qas.length) activateRightTab("calibration");
  if (msg.regrouped) showToast("Cards regrouped.", 2600);
  if (msg.roles_auto_swapped) showToast(`Speakers were the wrong way round, so they were swapped${msg.roles_auto_swapped_rationale ? ` (${msg.roles_auto_swapped_rationale})` : ""}.`, 5500);
  else if (msg.roles_swapped) showToast("Speakers swapped.", 2600);
  syncConfigInputsFromSession(); renderWorkspaceMode(); renderPhaseAndControls(); renderQAList(); renderProbesPanel(); renderCalibrationPanel(); renderMetricsBar(); renderSpeakerToggle();
}

function upsertById(arr, item) {
  const idx = arr.findIndex((u) => u.id === item.id);
  if (idx >= 0) arr[idx] = item;
  else arr.push(item);
}

function applyUtteranceDraftPatch(msg) {
  const session = state.session;
  const utt = msg.utterance;
  if (!session || !utt || (msg.session_id && session.id !== msg.session_id)) return;

  let prevSpeaker = null;
  const allUtts = session.utterances || [];
  const uIdx = allUtts.findIndex((u) => u.id === utt.id);
  if (uIdx >= 0) {
    if (utt.rev < allUtts[uIdx].rev) return;
    prevSpeaker = allUtts[uIdx].speaker;
    allUtts[uIdx] = utt;
  } else allUtts.push(utt);

  let targetQa = null;
  let probeStateChanged = false;
  if (msg.qa_id) {
    targetQa = (session.qa_groups_resolved || []).find((q) => q.id === msg.qa_id) || null;
    if (targetQa) {
      upsertById(targetQa.utterances || (targetQa.utterances = []), utt);
      if (msg.probe_state && targetQa.probe_state !== msg.probe_state) { targetQa.probe_state = msg.probe_state; probeStateChanged = true; }
      if (typeof msg.has_speculative_cache === "boolean") targetQa.has_speculative_cache = msg.has_speculative_cache;
    }
  } else {
    upsertById(session.warmup_resolved || (session.warmup_resolved = []), utt);
  }

  if (msg.metrics) { session.metrics = msg.metrics; renderMetricsBar(); }
  const container = el("qaList");
  const span = (prevSpeaker === null || prevSpeaker === utt.speaker) && !state.searchQuery.trim()
    ? container?.querySelector(`[data-utt-row="${CSS.escape(utt.id)}"]`)
    : null;
  if (!span) { renderQAList(); if (probeStateChanged) renderProbesPanel(); return; }

  const wasNearBottom = container.scrollHeight - container.scrollTop - container.clientHeight < 64;
  span.innerHTML = dimFillersHtml(String(utt.text || "").trim());
  const cardEl = span.closest(".qa-card");
  if (cardEl) {
    cardEl._bodySig = "";
    cardEl._uttSig = "";
    if (probeStateChanged && targetQa) {
      const pillHost = cardEl.querySelector(".qa-probe-pill-host");
      if (pillHost) pillHost.innerHTML = renderCardProbePill(targetQa.probe_state || "idle");
    }
  }
  if (wasNearBottom) container.scrollTop = container.scrollHeight;
  updateJumpToBottomVisibility();
  if (probeStateChanged) renderProbesPanel();
}

/* ---------------- Shared-Clock Web Audio Capture ---------------- */

async function ensureSharedAudioContext() {
  if (!state.sharedAudioCtx || state.sharedAudioCtx.state === "closed") {
    const ctx = new AudioContext();
    await ctx.audioWorklet.addModule("/static/pcm-worklet.js?v=perf4");
    state.sharedAudioCtx = ctx;
  }
  if (state.sharedAudioCtx.state === "suspended") await state.sharedAudioCtx.resume();
  return state.sharedAudioCtx;
}

const bindMicEnded = (stream) => {
  for (const t of stream.getAudioTracks()) {
    t.onended = () => {
      if (state.captureState === "streaming") {
        showToast("Microphone disconnected — saving captured audio.", 3500);
        stopCaptureSession();
      }
    };
  }
};

async function acquireAudioStreams(mode) {
  const micOpts = { audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }, video: false };
  if (mode !== "remote_meet") {
    const micStream = await navigator.mediaDevices.getUserMedia(micOpts);
    try {
      const ctx = await ensureSharedAudioContext();
      bindMicEnded(micStream);
      return [{ ctx, stream: micStream, channelId: CHANNEL_ROOM_MIC, meterId: "meterYou" }];
    } catch (err) { micStream.getTracks().forEach((t) => t.stop()); throw err; }
  }
  let tabStream;
  try {
    tabStream = await navigator.mediaDevices.getDisplayMedia({
      video: true,
      audio: { suppressLocalAudioPlayback: false, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  } catch (err) {
    throw new Error(`the Meet tab was not shared — ${err?.name === "NotAllowedError" ? "no tab was chosen." : err?.message || String(err)}`);
  }
  tabStream.getVideoTracks().forEach((t) => t.stop());
  const tabAudio = tabStream.getAudioTracks();
  if (!tabAudio.length) {
    tabStream.getTracks().forEach((t) => t.stop());
    throw new Error("the tab was shared without sound. Pick your Meet tab again and turn on “Also share tab audio”.");
  }
  let micStream;
  try { micStream = await navigator.mediaDevices.getUserMedia(micOpts); }
  catch (err) { tabStream.getTracks().forEach((t) => t.stop()); throw err; }
  let ctx;
  try { ctx = await ensureSharedAudioContext(); }
  catch (err) { tabStream.getTracks().forEach((t) => t.stop()); micStream.getTracks().forEach((t) => t.stop()); throw err; }
  tabAudio[0].onended = () => { if (state.captureState === "streaming") stopCaptureSession(); };
  bindMicEnded(micStream);
  return [
    { ctx, stream: micStream, channelId: CHANNEL_INTERVIEWER, meterId: "meterYou" },
    { ctx, stream: tabStream, channelId: CHANNEL_CANDIDATE, meterId: "meterCand" },
  ];
}

async function startCapture() {
  if (state.captureState !== "idle") return;
  if (state.practiceActive || practiceStudio?.isPracticeStartingOrActive?.()) {
    showToast("Exit Practice Mode before starting live recording.", 3000);
    return;
  }
  const config = currentConfigPayload(), mode = config.mode, socket = state.ws;
  if (socket?.readyState !== WebSocket.OPEN || recordingElsewhere()) return showToast("Recording unavailable. Check the connection and other tabs.");
  closeAllPopovers();
  const prevForceWorkspace = state.forceWorkspace;
  let requested = false;
  state.forceWorkspace = true;
  setCaptureState("requesting_permissions", "start_capture");
  try {
    const streams = await acquireAudioStreams(mode);
    for (const { stream } of streams) state.audioCleanupFns.push(() => stream.getTracks().forEach((track) => track.stop()));
    if (state.ws !== socket || socket.readyState !== WebSocket.OPEN) throw new Error("Connection interrupted.");
    try {
      await new Promise((resolve, reject) => {
        state.captureRequest = { resolve, reject };
        state.captureTimeout = setTimeout(() => reject(new Error("Recording start timed out.")), 30000);
        requested = true;
        sendCmd({ type: "start_capture", config, ack: true });
      });
    } finally {
      clearTimeout(state.captureTimeout);
      state.captureRequest = null;
    }
    if (streams.some(({ stream }) => !stream.getAudioTracks().some((track) => track.readyState === "live"))) throw new Error("Audio source disconnected.");
    state.localSegmentStartedAt = Date.now();
    setCaptureState("streaming", "permissions_granted");
    for (const item of streams) attachStreamToSharedContext(item.ctx, item.stream, item.channelId, item.meterId);
    clearInterval(state.timerHandle);
    state.timerHandle = setInterval(updateTimer, 500);
  } catch (err) {
    stopAudioStreamsOnly();
    state.forceWorkspace = prevForceWorkspace;
    setCaptureState("idle", "permissions_failed");
    if (requested && state.ws === socket && socket.readyState === WebSocket.OPEN) sendCmd({ type: "cancel_capture" });
    showToast(`Could not start recording: ${err.message || err}`, 5500);
  }
}

function attachStreamToSharedContext(ctx, mediaStream, channelId, meterElementId) {
  const source = ctx.createMediaStreamSource(mediaStream);
  const worklet = new AudioWorkletNode(ctx, "pcm16-downsampler", { processorOptions: { targetSampleRate: 16000, chunkSamples: 1600 } });
  const silentGain = ctx.createGain();
  silentGain.gain.value = 0;
  source.connect(worklet);
  worklet.connect(silentGain);
  silentGain.connect(ctx.destination);

  let flushResolve = null;
  let detached = false;
  worklet.port.onmessage = (ev) => {
    const data = ev.data || {};
    if (data.pcmBuffer && !detached) {
      sendBinaryPcm(channelId, data.pcmBuffer);
      const meterEl = el(meterElementId);
      if (meterEl) meterEl.style.width = `${Math.min(100, Math.round(Math.pow((data.rms || 0) * 6.5, 0.65) * 100))}%`;
    }
    if (data.flushed && flushResolve) { const done = flushResolve; flushResolve = null; done(); }
  };
  state.audioFlushFns.push(() => new Promise((resolve) => {
    if (detached) { resolve(); return; }
    const timer = setTimeout(() => { flushResolve = null; resolve(); }, 150);
    flushResolve = () => { clearTimeout(timer); resolve(); };
    try { worklet.port.postMessage({ type: "flush" }); }
    catch { clearTimeout(timer); flushResolve = null; resolve(); }
  }));
  state.audioCleanupFns.push(() => {
    detached = true;
    worklet.port.onmessage = null;
    if (flushResolve) { const done = flushResolve; flushResolve = null; done(); }
    worklet.disconnect();
    source.disconnect();
    silentGain.disconnect();
    mediaStream.getTracks().forEach((t) => t.stop());
  });
}

function stopAudioStreamsOnly() {
  state.audioFlushFns.length = 0;
  while (state.audioCleanupFns.length) { try { state.audioCleanupFns.pop()(); } catch {} }
  if (state.sharedAudioCtx && state.sharedAudioCtx.state !== "closed") {
    state.sharedAudioCtx.close().catch(() => {});
    state.sharedAudioCtx = null;
  }
  el("meterYou").style.width = "0%";
  el("meterCand").style.width = "0%";
}

async function stopCaptureSession({ flush = true } = {}) {
  if (state.captureState !== "streaming") return;
  setCaptureState("stopping");
  if (state.localSegmentStartedAt) {
    state.baseElapsedMs += Math.max(0, Date.now() - state.localSegmentStartedAt);
    state.localSegmentStartedAt = null;
  }
  clearInterval(state.timerHandle);
  state.timerHandle = null;
  if (flush && state.audioFlushFns.length) {
    const flushers = state.audioFlushFns.splice(0);
    await Promise.all(flushers.map((fn) => fn().catch(() => {})));
  }
  stopAudioStreamsOnly();
  if (flush) {
    sendCmd({ type: "flush_and_end" });
    clearTimeout(state.stopFallbackTimer);
    state.stopFallbackTimer = setTimeout(() => {
      state.stopFallbackTimer = null;
      if (state.captureState === "stopping") setCaptureState("idle");
    }, 3500);
  } else setCaptureState("idle");
}

function updateTimer() {
  let totalMs = state.baseElapsedMs;
  if (state.captureState === "streaming" && state.localSegmentStartedAt) totalMs += Math.max(0, Date.now() - state.localSegmentStartedAt);
  renderTimerPill(totalMs / 1000);
}

const isSessionCompleted = () => Boolean(state.session?.calibration_markdown) && state.captureState === "idle";

function renderTimerPill(elapsedSec) {
  const pill = el("timerPill");
  el("timerText").textContent = fmtClock(elapsedSec);
  el("timerProgress").style.width = `${Math.min(100, Math.max(0, (elapsedSec / INTERVIEW_LIMIT_SEC) * 100)).toFixed(1)}%`;
  const completed = isSessionCompleted();
  const rem = INTERVIEW_LIMIT_SEC - Math.floor(elapsedSec);
  const over = !completed && rem <= 60;
  const warn = !completed && !over && rem <= 300;
  pill.classList.toggle("completed", completed);
  pill.classList.toggle("warn", warn);
  pill.classList.toggle("over", over);
  pill.title = over && rem <= 0 ? "Past the 45-minute mark" : over ? "Less than a minute left of 45" : warn ? "Less than five minutes left of 45" : "Elapsed of a 45-minute interview";
}

/* ---------------- Workspace Mode & Topbar Controls ---------------- */

function renderWorkspaceMode() {
  const hasContent = Boolean((state.session?.qa_groups_resolved || []).length || (state.session?.warmup_resolved || []).length);
  const nextRoute = deriveAppRoute({
    practiceActive: state.practiceActive, captureState: state.captureState,
    forceWorkspace: state.forceWorkspace, hasCopilotContent: hasContent,
  });
  if (nextRoute !== state.route) {
    clientMachines.recordTransition({ machine: "app_route", from: state.route, to: nextRoute, event: "render_workspace_mode", reason: null });
    state.route = nextRoute;
  }
  if (nextRoute === "practice") {
    el("appShell").classList.remove("setup-mode");
    setHidden("setupLaunchpad", true);
    setHidden("workspaceGrid", true);
    state.homeVisible = false;
    return;
  }
  const showLaunchpad = nextRoute === "launchpad";
  el("appShell").classList.toggle("setup-mode", showLaunchpad);
  setHidden("setupLaunchpad", !showLaunchpad);
  setHidden("workspaceGrid", showLaunchpad);
  if (el("setupStartBtn")) el("setupStartBtn").disabled = state.captureState !== "idle" || recordingElsewhere();
  if (el("setupStartHint")) el("setupStartHint").textContent = START_HINTS[el("modeSelect").value] || START_HINTS.remote_meet;
  if (showLaunchpad && !state.homeVisible) { refreshHomeSessions(); practiceStudio?.refreshPracticeHistory(); }
  state.homeVisible = showLaunchpad;
  syncTopbarTelemetryVisibility();
}

function syncTopbarTelemetryVisibility() {
  const m = state.session?.metrics;
  const hasSpeech = Boolean(m && (m.interviewer_words > 0 || m.candidate_words > 0));
  const isStreaming = state.captureState === "streaming";
  setHidden("liveMetersGroup", !isStreaming);
  setHidden("liveTelemetryCluster", !(isStreaming || hasSpeech));
}

function renderConnectionIndicator() {
  const dot = el("brandDot");
  dot.title = `WebSocket: ${state.wsState}`;
  dot.classList.toggle("disconnected", state.wsState !== "connected");
}

function recordingElsewhere() {
  return state.captureState === "idle" && state.session?.state_machines?.session?.phase === "capturing";
}

function renderCaptureControls() {
  const [startBtn, stopBtn, startLabel, stopLabel, dot, statusEl, statusText] = [
    "startCaptureBtn", "stopCaptureBtn", "startCaptureLabel", "stopCaptureLabel",
    "brandDot", "captureStatusPill", "captureStatusText",
  ].map(el);
  const cs = state.captureState;
  const phase = state.session?.state_machines?.session?.phase || "ready";
  const completed = Boolean(state.session?.calibration_markdown) && cs === "idle";
  const isResumable = ["awaiting_self_rating", "rated", "calibrated"].includes(phase);

  dot.classList.toggle("recording", cs === "streaming");
  el("modeSelect").disabled = cs !== "idle" || recordingElsewhere();
  el("saveAudioCheckbox").disabled = el("setupSaveAudioProxy").disabled = recordingElsewhere() || cs === "requesting_permissions";
  el("setupStartBtn").disabled = cs !== "idle" || recordingElsewhere() || phase === "calibrating";
  setHidden("newCardBtn", completed);

  if (statusEl && statusText) {
    const [tone, label] = cs === "streaming" ? ["rec", "Recording"]
      : cs === "stopping" ? ["busy", "Saving…"]
      : cs === "requesting_permissions" ? ["busy", "Waiting for permission…"]
      : recordingElsewhere() ? ["busy", "Recording in another tab"]
      : phase === "calibrating" ? ["busy", "Stopped"]
      : isResumable ? ["ended", "Stopped"]
      : ["idle", "Not recording"];
    statusEl.className = `capture-state ${tone}`;
    statusText.textContent = label;
  }
  renderTimerPill(state.baseElapsedMs / 1000);

  const showStop = cs === "streaming" || cs === "stopping";
  setHidden(startBtn, showStop);
  setHidden(stopBtn, !showStop);
  if (showStop) {
    stopBtn.disabled = cs === "stopping";
    stopLabel.textContent = cs === "stopping" ? "Saving…" : "End interview";
  } else if (cs === "requesting_permissions") {
    startBtn.disabled = true;
    startBtn.classList.add("btn-primary");
    startBtn.classList.remove("btn-outline");
    startLabel.textContent = "Starting…";
  } else {
    startBtn.disabled = phase === "calibrating" || recordingElsewhere();
    startLabel.textContent = isResumable ? "Resume interview" : "Start recording";
    startBtn.classList.toggle("btn-primary", !isResumable);
    startBtn.classList.toggle("btn-outline", isResumable);
  }
}

function renderPhaseAndControls() {
  const sm = state.session?.state_machines;
  if (!sm) return;
  const phase = sm.session?.phase || "ready";
  const allowed = allowedEventsSet();
  el("phaseBadge").textContent = PHASE_LABELS[phase] || phase;
  const regroupBtn = el("regroupBtn");
  regroupBtn.disabled = !allowed.has("regroup_cards");
  regroupBtn.querySelector("span").textContent = sm.jobs?.regroup === "running" ? "Regrouping…" : "Regroup cards";
  regroupBtn.title = sm.session?.blocked_reasons?.regroup_cards || "Re-draw card boundaries from the whole transcript";
  el("newCardBtn").disabled = !allowed.has("force_new_card");
  setHidden("calibReadyDot", !state.session?.calibration_markdown);
  renderCaptureControls();
}

function renderAsrBadge() {
  const badge = el("asrBadge");
  const textEl = el("asrBadgeText");
  if (!badge || !textEl) return;
  const st = state.asr.state;
  const live = !practiceStudio?.isHomePracticeMode?.();
  const needVad = live && !state.vad?.ready;
  const needSpeakers = live && el("modeSelect").value === "in_person" && state.session?.config?.auto_diarize !== false && !state.diarizer?.ready;
  const failed = st === "error" || st === "failed" || Boolean(needVad && state.vad?.error || needSpeakers && state.diarizer?.error);
  setHidden("checkOfflineSpeech", !live || st !== "ready" || needVad || needSpeakers);
  setHidden(badge, !(st === "loading" || st === "switching" || failed || needVad || needSpeakers));
  badge.classList.toggle("error", failed);
  badge.removeAttribute("title");
  if (st === "loading") textEl.textContent = "Preparing offline speech engine (downloads once on first launch)…";
  else if (st === "switching") textEl.textContent = "Switching speech model…";
  else if (state.asr.error) textEl.textContent = "The speech model failed to load.";
  else if (needVad) textEl.textContent = state.vad?.error ? "Speech detection unavailable. Reconnect and restart." : "Preparing speech detection…";
  else if (needSpeakers) textEl.textContent = state.diarizer?.error ? "Speaker detection unavailable. Use manual labels." : "Preparing speaker detection…";
}

async function checkOfflineSpeech() {
  const button = el("checkOfflineSpeech");
  button.disabled = true;
  try {
    const response = await fetch(`/api/asr/check?mode=${encodeURIComponent(el("modeSelect").value)}`, { method: "POST" });
    const data = await response.json();
    showToast(response.ok ? "Local speech models passed. Microphone access is checked when you start." : data.detail, 5000);
  } catch {
    showToast("Speech check interrupted. Try again.", 4000);
  } finally { button.disabled = false; }
}

const diarizerEnrolledCount = () =>
  Array.isArray(state.diarizer?.enrolled_speakers) ? state.diarizer.enrolled_speakers.length : Number(state.diarizer?.enrolled_speakers || 0);
const isAutoDiarizerActive = () =>
  Boolean(state.session?.config?.auto_diarize ?? true) && Boolean(state.diarizer?.ready ?? state.diarizer?.embedder_ready) && !state.diarizer?.manual_override;

function renderSpeakerToggle() {
  renderAsrBadge();
  const mode = el("modeSelect").value;
  const inPersonActive = mode === "in_person" && !isSessionCompleted();
  setHidden("speakerToggleBtn", !inPersonActive);
  setHidden("candMeterWrap", mode === "in_person");
  setHidden("swapAllSpeakersBtn", !inPersonActive || !(state.session?.utterances || []).length);
  if (!inPersonActive) return;

  const auto = isAutoDiarizerActive();
  const isYou = !auto && state.manualSpeaker === "interviewer";
  el("manualSpeakerLabel").textContent = auto ? (diarizerEnrolledCount() >= 2 ? "Auto (2)" : "Auto") : isYou ? "You" : "Cand";
  el("diarizerModeDot").classList.toggle("you", isYou);
  setHidden("speakerTabKbd", auto);
}

function updateContextSummaryChip() {
  const typeVal = el("typeSelect").value || "behavioral";
  const modeVal = el("modeSelect").value || "remote_meet";
  el("contextRoleSummary").textContent = el("roleInput").value.trim() || "Untitled interview";
  el("contextTypeSummary").textContent = TYPE_SHORT_LABELS[typeVal] || typeVal;
  if (!practiceStudio?.isHomePracticeMode?.()) syncPills("#setupTypePills [data-setup-type]", "data-setup-type", typeVal);
  syncPills("#setupModePills [data-setup-mode]", "data-setup-mode", modeVal);
  if (el("setupModeDesc")) el("setupModeDesc").textContent = MODE_NOTES[modeVal] || "";
}

function setHireSignalValue(val) {
  el("selfHireSignal").value = val;
  syncPills("#hireSignalPills [data-signal]", "data-signal", val);
}

function syncConfigInputsFromSession() {
  if (!state.session) return;
  const cfg = state.session.config;
  const syncVal = (id, val, cond = true) => { if (cond && document.activeElement !== el(id)) el(id).value = val; };
  syncVal("roleInput", cfg.role_title);
  syncVal("setupRoleInput", cfg.role_title, !practiceStudio?.isHomePracticeMode?.());
  syncVal("typeSelect", cfg.interview_type);
  syncVal("rubricInput", cfg.rubric_notes || "");
  syncVal("setupRubricInput", cfg.rubric_notes || "");
  syncVal("modeSelect", cfg.mode, state.captureState === "idle");
  el("saveAudioCheckbox").checked = el("setupSaveAudioProxy").checked = Boolean(cfg.save_raw_audio);

  updateContextSummaryChip();
  el("leftPaneTitle").textContent = cfg.interview_type === "system_design" || cfg.interview_type === "coding" ? "Phases" : "Q&A";

  const changed = state.lastSyncedSessionId !== state.session.id;
  state.lastSyncedSessionId = state.session.id;
  if (state.session.self_rating) {
    const sr = state.session.self_rating;
    if (document.activeElement !== el("selfHireSignal")) setHireSignalValue(sr.hire_signal || "lean_hire");
    syncVal("selfLevelInput", sr.perceived_level || "");
    syncVal("selfRationaleInput", sr.gut_rationale || "");
    syncVal("selfConcernInput", sr.biggest_concern || "");
  } else if (changed) {
    setHireSignalValue("lean_hire");
    el("selfLevelInput").value = el("selfRationaleInput").value = el("selfConcernInput").value = "";
  }
}

function renderMetricsBar() {
  const m = state.session?.metrics;
  const has = Boolean(m && (m.interviewer_words > 0 || m.candidate_words > 0));
  if (el("ratioYouText")) el("ratioYouText").textContent = has ? `You ${Math.round(m.interviewer_time_pct)}%` : "You —";
  if (el("ratioCandText")) el("ratioCandText").textContent = has ? `Candidate ${Math.round(m.candidate_time_pct)}%` : "Candidate —";
  syncTopbarTelemetryVisibility();
}

const renderCardProbePill = (s) =>
  s === "ready_cached" ? "follow-ups ready" : s === "warming" || s === "loading" ? "thinking…" : s === "stale_cached" || s === "revealed_stale" ? "new answers" : "";

/* ---------------- Transcript Rendering ---------------- */

function renderPendingReviewsHtml(uttId) {
  const reviews = (state.session?.pending_reviews || []).filter((r) => r.utterance_id === uttId);
  return reviews.map((r) => {
    const label = r.kind === "flip_speaker"
      ? `This sounds like ${r.suggested_speaker === "interviewer" ? "you" : "the candidate"}`
      : r.kind === "split_mixed_turn"
        ? `${(r.suggested_segments || []).length || 2} speakers in one turn — split it`
        : r.kind === "split_card"
          ? (r.suggested_title ? `Start a new card here: “${r.suggested_title}”` : "Start a new card here")
          : "Suggestion";
    const id = escapeHtml(r.id);
    return `<div class="review-chip" data-review-chip="${id}"><span class="review-chip-text"><strong>${escapeHtml(label)}</strong>${escapeHtml(r.rationale ? ` — ${r.rationale}` : "")}</span><span class="review-chip-actions"><button type="button" class="link-quiet is-strong" data-action="accept-review" data-review="${id}">Accept</button><button type="button" class="link-quiet" data-action="dismiss-review" data-review="${id}">Dismiss</button></span></div>`;
  }).join("");
}

function highlightSearchHtml(rawText, query) {
  const safe = escapeHtml(rawText);
  return query ? safe.replace(new RegExp(`(${escapeRegExp(escapeHtml(query))})`, "gi"), "<mark>$1</mark>") : safe;
}

const BACKCHANNEL_RE = /^(um+|uh+|hmm+|mhm+|yeah|yep|ok(ay)?|right|sure|got it)[.,…]*$/i;
const isBackchannelFiller = (text) => { const t = String(text || "").trim(); return t.length <= 10 && BACKCHANNEL_RE.test(t); };
const FILLER_WORD_RE = /(^|[^\p{L}\p{N}'’-])((?:u+h+m*|u+m+|h+m+|mhm+|erm+|uh-huh|mm-hmm)(?![\p{L}\p{N}'’-])[,.…]*)/giu;

function dimFillersHtml(rawText) {
  const text = String(rawText || "");
  let out = "", last = 0;
  for (const m of text.matchAll(FILLER_WORD_RE)) {
    const start = m.index + m[1].length;
    out += `${escapeHtml(text.slice(last, start))}<span class="utt-filler">${escapeHtml(m[2])}</span>`;
    last = start + m[2].length;
  }
  return out + escapeHtml(text.slice(last));
}

function renderUtteranceRowsHtml(utts, { qaId = null, canSplitAny = false } = {}) {
  const q = state.searchQuery.trim();
  const filtered = q ? utts.filter((u) => (u.text || "").toLowerCase().includes(q.toLowerCase())) : utts;
  if (!filtered.length) return `<div class="utt-empty-note">${q ? "Nothing here matches." : "Listening…"}</div>`;

  const blocks = [];
  for (let i = 0; i < filtered.length; i++) {
    const u = filtered[i];
    const hasReviews = (state.session?.pending_reviews || []).some((r) => r.utterance_id === u.id);
    const prev = blocks[blocks.length - 1];
    if (prev && prev.speaker === u.speaker && !q && !hasReviews && !prev.hasReviews && u.final && prev.allFinal) {
      prev.items.push({ u, idx: i });
    } else {
      blocks.push({ speaker: u.speaker, hasReviews, allFinal: Boolean(u.final), items: [{ u, idx: i }] });
    }
  }

  return blocks.map((block) => {
    const first = block.items[0];
    const isYou = block.speaker === "interviewer";
    const canSplit = qaId && first.idx > 0 && canSplitAny && !q;
    const paragraphs = [];
    let cur = [], curWords = 0, prevEndMs = null;
    for (const { u } of block.items) {
      const text = String(u.text || "").trim();
      const isFiller = isBackchannelFiller(text);
      const words = text ? text.split(/\s+/).length : 0;
      const pauseMs = prevEndMs != null && u.start_ms != null ? u.start_ms - prevEndMs : 0;
      if (cur.length && !isFiller && (pauseMs >= 10000 || curWords >= 65)) { paragraphs.push(cur); cur = []; curWords = 0; }
      cur.push({ u, text, isFiller });
      curWords += words;
      prevEndMs = u.end_ms || u.start_ms;
    }
    if (cur.length) paragraphs.push(cur);

    const parasHtml = paragraphs.map((para, pIdx) => {
      const ts = fmtMs(para[0].u.start_ms);
      const spansHtml = para.map(({ u, text, isFiller }, sIdx) => {
        const cls = `${isFiller && para.length > 1 ? " utt-filler" : ""}${state.activeCitationUttId === u.id ? " cite-selected" : ""}${u.final ? "" : " draft-utt"}`;
        return `<span class="utt-seg${cls}" data-utt-row="${escapeHtml(u.id)}" title="${fmtMs(u.start_ms)}">${q ? highlightSearchHtml(text, q) : dimFillersHtml(text)}</span>${sIdx < para.length - 1 ? " " : ""}`;
      }).join("");
      const gutterHtml = pIdx > 0 ? `<span class="utt-ts" title="Continued at ${ts}">${ts}</span>` : `<span class="utt-ts" aria-hidden="true"></span>`;
      return `<div class="utt-row${pIdx > 0 ? " utt-row-cont" : ""}">${gutterHtml}<p class="utt-para">${spansHtml}</p></div>`;
    }).join("");

    const reviewsHtml = block.items.map(({ u }) => renderPendingReviewsHtml(u.id)).join("");
    const splitHtml = canSplit
      ? `<button type="button" class="link-quiet" data-action="split" data-qa="${escapeHtml(qaId)}" data-utt="${escapeHtml(first.u.id)}" title="Start a new card from this turn">New card from here</button>`
      : "";
    return `<div class="utterance-block ${block.speaker}"><div class="utt-row utt-row-head"><span class="utt-ts utt-ts-head">${fmtMs(first.u.start_ms)}</span><div class="utt-meta"><div class="utt-meta-left"><button type="button" class="role-flip-btn ${isYou ? "role-you" : "role-cand"}" data-action="flip-speaker" data-utt="${escapeHtml(first.u.id)}" title="Wrong speaker? Click to switch.">${isYou ? "You" : "Candidate"}</button>${first.u.final ? "" : `<span class="draft-pill">live</span>`}</div><div class="utt-actions">${splitHtml}</div></div></div><div class="utt-prose">${parasHtml}</div>${reviewsHtml ? `<div class="utt-reviews">${reviewsHtml}</div>` : ""}</div>`;
  }).join("");
}

const PHASE_STOPWORDS = new Set([
  "the", "and", "for", "of", "with", "to", "in", "a", "an", "on", "at", "by",
  "phase", "question", "topic", "discussion", "overview", "system", "design",
  "interview", "deep", "dive", "follow", "up", "final", "initial", "general",
]);

function shortPhaseKeyword(title) {
  const clean = String(title || "").replace(/^(?:P|Q)\d+\s*[:—–-]\s*/i, "").replace(/[&/]+/g, " ").trim();
  if (!clean) return "";
  const words = clean.split(/\s+/).map((w) => w.replace(/[^A-Za-z0-9-]/g, "")).filter(Boolean);
  if (!words.length) return "";
  const meaningful = words.filter((w) => !PHASE_STOPWORDS.has(w.toLowerCase()) && w.length >= 3);
  const low = clean.toLowerCase();
  let pick = meaningful.length >= 2 ? meaningful[meaningful.length - 1] : meaningful[0] || words[0];
  if (low.includes("wrap")) pick = "Wrap-up";
  else if (low.includes("intro") && low.includes("scop")) pick = "Scope";
  else if (low.includes("fan-out") || low.includes("messaging")) pick = "Messaging";
  else if (low.includes("schema")) pick = "Schema";
  else if (low.includes("scale") || low.includes("scaling")) pick = "Scale";
  else if (low.includes("sync")) pick = "Sync";
  else if (low.includes("api")) pick = "API";
  return pick.length > 10 ? `${pick.slice(0, 9)}…` : pick;
}

function syncPhaseTableActive() {
  const table = el("phaseSignalsStrip");
  if (!table) return;
  const openBadge = String((state.session?.qa_groups_resolved || []).find((q) => q.id === state.selectedQaId)?.badge || "").toUpperCase();
  for (const row of table.querySelectorAll("[data-jump-badge]")) {
    const isOpen = Boolean(openBadge) && row.getAttribute("data-jump-badge") === openBadge;
    row.classList.toggle("active", isOpen);
    if (isOpen) row.setAttribute("aria-current", "true");
    else row.removeAttribute("aria-current");
  }
}

function renderPhaseNavStrip(qas) {
  const strip = el("phaseNavStrip");
  syncPhaseTableActive();
  if (!qas.length) {
    if (strip._navSig !== "") { strip.innerHTML = ""; strip._navSig = ""; }
    return;
  }
  const navSig = qas.map((qa) => `${qa.id}|${qa.badge}|${qa.title}|${qa.id === state.selectedQaId ? 1 : 0}`).join("||");
  if (strip._navSig === navSig) return;
  strip._navSig = navSig;
  strip.innerHTML = qas.map((qa) => {
    const kw = shortPhaseKeyword(qa.title);
    return `<button type="button" class="phase-tab ${qa.id === state.selectedQaId ? "active" : ""}" data-jump-qa="${escapeHtml(qa.id)}" title="${escapeHtml(qa.badge)}: ${escapeHtml(qa.title)}"><span class="phase-tab-code">${escapeHtml(qa.badge)}</span>${kw ? `<span>${escapeHtml(kw)}</span>` : ""}</button>`;
  }).join("");
}

const _cardHtmlTemplate = document.createElement("template");
const _buildCardElement = (html) => { _cardHtmlTemplate.innerHTML = html.trim(); return _cardHtmlTemplate.content.firstElementChild; };

function _computeUtterancesSig(utts, { q, activeCite, canSplitAny, reviewsByUttId }) {
  let parts = `${q}|${canSplitAny ? 1 : 0}|${utts.length}`;
  for (const u of utts) {
    const revList = reviewsByUttId?.get(u.id);
    parts += `\n${u.id}:${u.rev}:${u.final ? 1 : 0}:${u.speaker[0]}:${u.start_ms}:${activeCite === u.id ? "!" : ""}${revList ? `#${revList.join(",")}` : ""}:${u.text || ""}`;
  }
  return parts;
}

function renderQAList() {
  const container = el("qaList"), session = state.session;
  if (!session) return;
  const qas = session.qa_groups_resolved || [], warmup = session.warmup_resolved || [];
  const allowed = allowedEventsSet(), canSplitAny = allowed.has("split_card"), canMergeAny = allowed.has("merge_card");
  const completed = isSessionCompleted(), q = state.searchQuery.trim(), activeCite = state.activeCitationUttId || "";
  const reviewsByUttId = session.pending_reviews?.length ? new Map() : null;
  for (const r of session.pending_reviews || []) {
    if (!reviewsByUttId.has(r.utterance_id)) reviewsByUttId.set(r.utterance_id, []);
    reviewsByUttId.get(r.utterance_id).push(r.id);
  }
  renderPhaseNavStrip(qas);
  const sigArgs = (split) => ({ q, activeCite, canSplitAny: split, reviewsByUttId });
  const patchList = (cardEl, sel, utts, opts) => {
    const uSig = _computeUtterancesSig(utts, sigArgs(Boolean(opts?.canSplitAny)));
    if (cardEl._uttSig !== uSig) {
      const list = cardEl.querySelector(sel);
      if (list) list.innerHTML = renderUtteranceRowsHtml(utts, opts);
      cardEl._uttSig = uSig;
      cardEl._bodySig = "";
    }
  };
  const activeEl = document.activeElement;
  if (activeEl && container.contains(activeEl) && (activeEl.classList.contains("qa-title-input") || activeEl.classList.contains("qa-note-input"))) {
    state.pendingQARerender = true;
    const warmCard = warmup.length ? container.querySelector('[data-warmup-card="true"]') : null;
    if (warmCard) patchList(warmCard, '[data-warmup-list="true"]', warmup);
    for (const qa of qas) {
      const cardEl = container.querySelector(`[data-qa-card="${CSS.escape(qa.id)}"]`);
      if (!cardEl) continue;
      patchList(cardEl, ".utterance-list", qa.utterances || [], { qaId: qa.id, canSplitAny });
      const pState = qa.probe_state || "idle";
      if (cardEl._probeState !== pState) {
        const pill = cardEl.querySelector(".qa-probe-pill-host");
        if (pill) pill.innerHTML = renderCardProbePill(pState);
        cardEl._probeState = pState;
        cardEl._bodySig = "";
      }
    }
    return;
  }
  state.pendingQARerender = false;
  const prevScrollTop = container.scrollTop, hadContent = container.querySelector(".qa-card") !== null;
  const wasNearBottom = !hadContent || container.scrollHeight - container.scrollTop - container.clientHeight < 64;
  if (!qas.length && !warmup.length) {
    const emptySig = `${state.captureState === "streaming" ? 1 : 0}|${state.simulatorOpen ? 1 : 0}`;
    if (container._emptySig !== emptySig || hadContent) {
      const emptyTitle = state.captureState === "streaming" ? "Listening…" : "Nothing said yet.";
      const emptyBody = state.simulatorOpen ? "Type a turn below and the transcript will build itself into cards." : "The transcript appears here as you talk, grouped into cards as the interview moves along.";
      container.innerHTML = `<div class="quiet-state"><p class="quiet-title">${escapeHtml(emptyTitle)}</p><p>${escapeHtml(emptyBody)}</p></div>`;
      container._emptySig = emptySig;
    }
    return updateJumpToBottomVisibility();
  }
  container._emptySig = "";
  let existingWarmup = null, domMutated = false;
  const existingById = new Map(), desiredNodes = [];
  for (const child of Array.from(container.children)) {
    if (child.hasAttribute("data-warmup-card")) existingWarmup = child;
    else if (child.hasAttribute("data-qa-card")) existingById.set(child.getAttribute("data-qa-card"), child);
    else child.remove();
  }
  if (warmup.length) {
    const wUttSig = _computeUtterancesSig(warmup, sigArgs(false)), wBodySig = `warm|${warmup.length}|${wUttSig}`;
    let warmEl = existingWarmup;
    if (!warmEl || warmEl._bodySig !== wBodySig) {
      const nextWarm = _buildCardElement(`<article class="qa-card warmup-card" data-warmup-card="true"><div class="qa-card-header"><span class="qa-badge"></span><span class="qa-title-static">Before the first question</span><div class="qa-card-actions"><span>${warmup.length} turn${warmup.length === 1 ? "" : "s"}</span></div></div><div class="utterance-list" data-warmup-list="true">${renderUtteranceRowsHtml(warmup)}</div></article>`);
      nextWarm._bodySig = wBodySig;
      nextWarm._uttSig = wUttSig;
      warmEl?.replaceWith(nextWarm);
      warmEl = nextWarm;
      domMutated = true;
    }
    desiredNodes.push(warmEl);
  }
  qas.forEach((qa, i) => {
    const isSelected = qa.id === state.selectedQaId, pState = qa.probe_state || "idle", utts = qa.utterances || [];
    const canMerge = i > 0 && canMergeAny && !completed;
    const uttSig = _computeUtterancesSig(utts, sigArgs(canSplitAny));
    const bodySig = `${qa.badge}|${qa.title}|${qa.notes || ""}|${pState}|${canMerge ? 1 : 0}|${uttSig}`;
    let cardEl = existingById.get(qa.id);
    if (cardEl && cardEl._bodySig === bodySig) cardEl.classList.toggle("selected", isSelected);
    else {
      const qaId = escapeHtml(qa.id);
      const mergeHtml = canMerge ? `<button type="button" class="link-quiet qa-merge-btn" data-action="merge" data-qa="${qaId}" title="Merge this card into the one above">Merge up</button>` : "";
      const nextCard = _buildCardElement(`<article class="qa-card ${isSelected ? "selected" : ""}" data-qa-card="${qaId}"><div class="qa-card-header"><span class="qa-badge">${escapeHtml(qa.badge)}</span><input class="qa-title-input" data-qa-title="${qaId}" value="${escapeHtml(qa.title)}" title="Click to rename" spellcheck="false" /><div class="qa-card-actions">${mergeHtml}<span class="qa-probe-pill-host qa-probe-state">${renderCardProbePill(pState)}</span><span>${utts.length} turn${utts.length === 1 ? "" : "s"}</span></div></div><div class="utterance-list">${renderUtteranceRowsHtml(utts, { qaId: qa.id, canSplitAny })}</div><div class="qa-card-footer"><input class="qa-note-input" data-qa-note="${qaId}" placeholder="Add a private note…" value="${escapeHtml(qa.notes || "")}" /></div></article>`);
      nextCard._bodySig = bodySig;
      nextCard._uttSig = uttSig;
      nextCard._probeState = pState;
      cardEl?.replaceWith(nextCard);
      cardEl = nextCard;
      domMutated = true;
    }
    desiredNodes.push(cardEl);
  });
  const desiredSet = new Set(desiredNodes);
  for (const child of Array.from(container.children)) {
    if (!desiredSet.has(child)) { child.remove(); domMutated = true; }
  }
  desiredNodes.forEach((node, i) => {
    if (container.children[i] !== node) { container.insertBefore(node, container.children[i] || null); domMutated = true; }
  });
  if (domMutated) container.scrollTop = wasNearBottom ? container.scrollHeight : prevScrollTop;
  updateJumpToBottomVisibility();
}

function updateJumpToBottomVisibility() {
  const container = el("qaList");
  const btn = el("jumpToBottomBtn");
  if (!container || !btn) return;
  if (isSessionCompleted()) { btn.classList.add("hidden"); return; }
  const dist = container.scrollHeight - container.scrollTop - container.clientHeight;
  btn.classList.toggle("hidden", !container.querySelector(".qa-card") || dist < 140);
}

/* ---------------- Follow-ups Teleprompter ---------------- */

const sentenceCase = (str) =>
  String(str || "").trim().split(/\s+/).filter(Boolean)
    .map((w, i) => (i === 0 || /^[A-Z0-9&/+-]{2,}$/.test(w) ? w : w.toLowerCase())).join(" ");

const probeKeyForNumber = (num) =>
  el("probesContent").querySelector(`[data-probe-num="${Number(num)}"]`)?.getAttribute("data-probe-asked") || null;

function toggleProbeAsked(key) {
  if (!key) return;
  const hadFocus = document.activeElement?.getAttribute?.("data-probe-asked") === key;
  if (state.askedProbes.has(key)) state.askedProbes.delete(key);
  else state.askedProbes.add(key);
  renderProbesPanel();
  if (hadFocus) el("probesContent").querySelector(`[data-probe-asked="${CSS.escape(key)}"]`)?.focus();
}

function renderProbesPanel() {
  const qas = state.session?.qa_groups_resolved || [], qa = qas.find((q) => q.id === state.selectedQaId) || qas[qas.length - 1] || null;
  const [diveBtn, label, stateEl, content] = ["diveDeeperBtn", "selectedQaLabel", "probeReadinessBadge", "probesContent"].map(el);
  if (qa) state.selectedQaId = qa.id;
  const pState = qa?.probe_state || "idle", history = qa?.dive_deeper_history || [], latest = history[history.length - 1] || null;
  const askedBits = (latest?.probes || []).map((_, i) => (state.askedProbes.has(`${qa.id}:${history.length}:${i}`) ? "1" : "0")).join("");
  const probesSig = qa ? `${qa.id}|${qa.badge}|${qa.title}|${pState}|${history.length}|${askedBits}|${latest?.quick_read || ""}|${latest?.model_used || ""}` : "none";
  if (content._probesSig === probesSig) return;
  content._probesSig = probesSig;
  const setDiveBtn = (text, { disabled = false, hidden = false } = {}) => {
    diveBtn.disabled = disabled; setHidden(diveBtn, hidden);
    diveBtn.innerHTML = `<span id="diveDeeperLabel">${escapeHtml(text)}</span> <kbd>D</kbd>`;
  };
  const setState = (text, ready = false) => {
    stateEl.textContent = text;
    stateEl.className = `probes-context-state${text ? "" : " hidden"}${ready ? " is-ready" : ""}`;
  };
  if (!qa) {
    label.textContent = ""; label.removeAttribute("title"); setState(""); setDiveBtn("Ask now", { disabled: true, hidden: true });
    content.innerHTML = `<div class="quiet-state"><p class="quiet-title">Follow-ups will appear here.</p><p>When the candidate gives a real answer, three follow-up questions are written in the background. Press <kbd>D</kbd> to see them — even mid-sentence.</p></div>`;
    return;
  }
  label.textContent = `${qa.badge} · ${qa.title}`; label.title = qa.title;
  if (pState === "loading") {
    setState(""); setDiveBtn("Thinking…", { disabled: true });
    content.innerHTML = `<p class="probe-thinking"><span class="typing-dots" aria-hidden="true"><span></span><span></span><span></span></span><span>Thinking of follow-ups…</span></p>`;
    return;
  }
  if (!history.length) {
    const emptyMap = {
      ready_cached: ["Three follow-ups are ready.", "Press <kbd>D</kbd> to see them.", `<button type="button" class="btn btn-primary" data-trigger-dive="true">Show follow-ups</button>`],
      warming: ["Writing follow-ups…", "They are prepared in the background while the candidate talks.", ""],
      stale_cached: ["The candidate has said more.", "Press <kbd>D</kbd> for follow-ups on the latest answer.", ""],
      empty: ["Nothing to follow up on yet.", "Follow-ups appear once the candidate has answered.", ""],
    };
    const [titleHtml, bodyHtml, actionHtml] = emptyMap[pState] || ["No follow-ups yet.", `Press <kbd>D</kbd> to get three, grounded in what the candidate has said in ${escapeHtml(qa.badge)}.`, ""];
    setState(""); setDiveBtn("Ask now", { disabled: pState === "empty", hidden: pState === "empty" });
    content.innerHTML = `<div class="quiet-state"><p class="quiet-title">${titleHtml}</p><p>${bodyHtml}</p>${actionHtml}</div>`;
    return;
  }
  const isStale = pState === "revealed_stale" || pState === "stale_cached";
  setState(pState === "ready_cached" ? "new ones ready" : pState === "warming" ? "writing new ones…" : "", pState === "ready_cached");
  setDiveBtn(pState === "ready_cached" ? "Show new" : "New angles");
  const probes = (latest.probes || []).map((p, idx) => { const key = `${qa.id}:${history.length}:${idx}`; return { p, num: idx + 1, key, isAsked: state.askedProbes.has(key) }; });
  const rowsHtml = [...probes.filter((r) => !r.isAsked), ...probes.filter((r) => r.isAsked)].map(({ p, num, key, isAsked }) => {
    const hk = num <= 9 ? ` or press ${num}` : "";
    if (isAsked) return `<li class="probe asked" data-probe-asked="${escapeHtml(key)}" data-probe-num="${num}" role="button" tabindex="0" aria-pressed="true" title="Asked — click${hk} to bring it back"><span class="probe-num">${ICON_CHECK}</span><div class="probe-body"><p class="probe-question">${escapeHtml(p.question)}</p></div></li>`;
    const angle = sentenceCase(p.angle);
    return `<li class="probe" data-probe-asked="${escapeHtml(key)}" data-probe-num="${num}" role="button" tabindex="0" aria-pressed="false" title="Click${hk} once you've asked it"><span class="probe-num">${num}</span><div class="probe-body">${angle ? `<p class="probe-angle">${escapeHtml(angle)}</p>` : ""}<p class="probe-question">${escapeHtml(p.question)}</p>${p.why ? `<p class="probe-why">${escapeHtml(p.why)}</p>` : ""}</div><button type="button" class="probe-copy" data-probe-copy="${escapeHtml(p.question)}" title="Copy question" aria-label="Copy question">${ICON_COPY}</button></li>`;
  }).join("");
  const keysHtml = probes.slice(0, 9).map((r) => `<kbd>${r.num}</kbd>`).join(" ");
  const hintHtml = probes.length && probes.every((r) => r.isAsked) ? `All asked. ${keysHtml} bring one back.` : `${keysHtml} mark as asked`;
  const staleHtml = isStale ? `<p class="probe-stale">The candidate has said more since these were written.</p>` : "";
  const footHtml = probes.length ? `<p class="probe-hint">${hintHtml}</p>` : "";
  content.innerHTML = `<p class="probe-read">${escapeHtml(latest.quick_read)}</p>${staleHtml}<ol class="probe-list" title="Written by ${escapeHtml(latest.model_used || "the default model")}">${rowsHtml}</ol>${footHtml}`;
}

/* ---------------- Calibration Parser, Scorecard & Markdown ---------------- */

const CALIB_SCALE = [
  { key: "strong_no_hire", short: "Strong No" }, { key: "lean_no_hire", short: "Lean No" },
  { key: "lean_hire", short: "Lean Hire" }, { key: "strong_hire", short: "Strong Hire" },
];
const VERDICT_LEAD_RE = /(?:supports?|recommends?|recommendation(?:\s+is)?|verdict\s*(?:is|:)?|points?\s+to|indicates?|suggests?|warrants?|lands?\s+(?:at|on)|reads?\s+as)\s*:?\s*(?:(?:an?|the|your)\s+)?(?:(?:clear|firm|solid|borderline)\s+)?\*\*([^*]+)\*\*/i;
const VERDICT_PHRASE_RE = /\b(strong(?:ly)?[\s_-]+no(?:[\s_-]+hire)?|lean[\s_-]+no(?:[\s_-]+hire)?|no[\s_-]+hire|strong[\s_-]+hire|lean[\s_-]+hire|hire)\b/gi;
const NOTCH_WORDS = ["", "One notch", "Two notches", "Three notches"];

function classifyVerdictPhrase(phrase) {
  const p = String(phrase).toLowerCase().replace(/[\s_-]+/g, " ").trim();
  if (p.startsWith("strong") && p.includes(" no")) return { key: "strong_no_hire", label: "Strong No" };
  if (p.startsWith("lean no")) return { key: "lean_no_hire", label: "Lean No" };
  if (p === "no hire") return { key: "strong_no_hire", label: "No Hire" };
  if (p === "strong hire") return { key: "strong_hire", label: "Strong Hire" };
  return { key: "lean_hire", label: p === "hire" ? "Hire" : "Lean Hire" };
}

function findVerdictPhrases(source, { allowBareHire = true } = {}) {
  const found = [];
  for (const m of String(source || "").matchAll(VERDICT_PHRASE_RE)) {
    if (!allowBareHire && m[1].toLowerCase() === "hire") continue;
    found.push({ ...classifyVerdictPhrase(m[1]), index: m.index });
  }
  return found;
}

function sectionOneText(text) {
  const first = text.search(/^#{1,4}\s+/m);
  const from = first >= 0 ? first + 1 : 0;
  const next = text.slice(from).search(/\n#{1,4}\s+/);
  return next >= 0 ? text.slice(0, from + next) : text.slice(0, 2400);
}

function parsePhaseSignalLine(line) {
  const m = String(line).trim().match(/^(?:[-*]\s+\*\*|#{2,5}\s+\*{0,2})((?:P|Q)\d+)\s*:\s*(.+)$/);
  if (!m) return null;
  const body = m[2].replace(/\*\*/g, "").replace(/\s*\(`.*$/, "").trim();
  let cut = Math.max(body.lastIndexOf("—"), body.lastIndexOf("–"));
  let sepLen = 1;
  if (cut < 0) { cut = body.lastIndexOf(" - "); sepLen = 3; }
  if (cut <= 0) return null;
  const title = body.slice(0, cut).trim();
  const rating = body.slice(cut + sepLen).replace(/\s*signal\s*$/i, "").split("/")[0].replace(/[:.]+$/, "").trim();
  if (!title || !rating || rating.length > 24) return null;
  const rl = rating.toLowerCase();
  const tone = /strong|positive|solid/.test(rl) ? "strong" : /weak|\bno\b|red|concern/.test(rl) ? "weak" : "mixed";
  return { badge: m[1].toUpperCase(), title, rating, tone };
}

const cleanAuditLine = (raw) =>
  String(raw || "").replace(/\s*\(with\s+`?Perceived Level:\s*Unspecified`?,\s*`?Initial Rationale:\s*None`?,?\s*and\s+`?Biggest Concern:\s*None`?\)/gi, "");

function parseCalibrationInsights(md) {
  const text = String(md || "");
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const allHeadings = [];
  for (const line of lines) {
    const m = line.trim().match(/^(#{1,4})\s+(.+)$/);
    if (!m) continue;
    const rawTitle = m[2].replace(/\*\*/g, "").trim();
    const sm = rawTitle.match(/^(\d+\.)\s*([^:–—(]+)/);
    let short = (sm ? sm[2].trim() : rawTitle)
      .replace(/\bCalibration Check\b/i, "Calibration")
      .replace(/\bInterviewer Probing\b/i, "Probing")
      .replace(/\bConstructive Takeaways\b/i, "Takeaways");
    if (short.length > 20) {
      const words = short.split(/\s+/).slice(0, 2);
      if (words.length > 1 && /^(?:&|and|for|of|the|vs\.?|to|in|on)$/i.test(words[1])) words.pop();
      short = words.join(" ");
    }
    allHeadings.push({ id: `audit-sec-${allHeadings.length + 1}`, level: m[1].length, title: rawTitle, short });
  }
  const topLevel = allHeadings.reduce((min, h) => Math.min(min, h.level), 9);
  const sections = allHeadings.filter((h) => h.level === topLevel);

  const intro = text.slice(0, 950);
  let aiKey = null, aiLabel = "See Audit", aiDetail = "", aiAlt = "", aiLead = "";
  const verdictMatch = intro.match(VERDICT_LEAD_RE);
  let verdicts = verdictMatch ? findVerdictPhrases(verdictMatch[1], { allowBareHire: true }) : [];
  if (verdictMatch) aiLead = cleanAuditLine(verdictMatch[0]).replace(/[*`]/g, "").replace(/\s+/g, " ").trim();
  if (!verdicts.length) {
    const withoutUserCall = intro
      .replace(/`(?:strong|lean)_(?:no_)?hire`/gi, " ")
      .replace(/\b(?:your|the\s+interviewer'?s?)\s+(?:blind\s+|gut\s+|initial\s+|pre-calibration\s+)*(?:rating|call|signal|read|verdict)\b[^.\n]*?\*\*[^*]+\*\*/gi, " ");
    verdicts = findVerdictPhrases(withoutUserCall, { allowBareHire: false });
    if (!verdicts.length) {
      const leadPara = intro.split("\n").map((l) => l.trim()).find((l) => l && !l.startsWith("#")) || "";
      const disputes = /\btoo\s+(?:generous|harsh|strict|lenient|high|low)\b|unsupported|not\s+supported|cannot\s+support|inflated|over-?rated|under-?rated/i.test(leadPara);
      const endorses = /\b(?:well[-\s]calibrated|accurate|spot[-\s]on|aligned|aligns|matches|agrees?|captures|consistent\s+with|defensible)\b/i.test(intro);
      if (endorses && !disputes) verdicts = findVerdictPhrases(intro, { allowBareHire: false }).slice(0, 1);
    }
  }
  if (verdicts.length) {
    aiKey = verdicts[0].key;
    aiLabel = verdicts[0].label;
    const alt = verdicts.find((v) => v.label !== aiLabel);
    if (verdictMatch && alt) aiAlt = alt.label;
  } else if (/insufficient\s+signal|\bno[-\s]read\b|inconclusive/i.test(sectionOneText(text))) {
    aiLabel = "No Read";
    aiDetail = "Insufficient signal to rate";
  }

  const dlMatch = intro.match(/down-?level(?:ing|ed)?\s+(?:the\s+candidate\s+)?to\s+(?:an?\s+)?([A-Za-z][\w/-]*(?:\s+(?:[A-Z][\w/-]*|\d+))?)/);
  if (dlMatch && aiKey) {
    const lvl = dlMatch[1].trim();
    aiDetail = `Down-level → ${lvl[0].toUpperCase()}${lvl.slice(1)}`;
  } else if (aiKey && verdictMatch) {
    const barM = verdictMatch[1].match(/for\s+(Senior|Staff|Mid|Junior|L\d)/i);
    if (barM) aiDetail = `For ${barM[1]} bar`;
  }

  const phaseSignals = [];
  const seenBadges = new Set();
  for (const line of lines) {
    const sig = parsePhaseSignalLine(line);
    if (sig && !seenBadges.has(sig.badge)) { seenBadges.add(sig.badge); phaseSignals.push(sig); }
  }
  return { sections, aiKey, aiLabel, aiDetail, aiAlt, aiLead, phaseSignals };
}

function formatInlineMarkdown(raw) {
  let s = escapeHtml(cleanAuditLine(raw));
  const tokens = [];
  const stash = (html) => `\u0000TOK${tokens.push(html) - 1}\u0000`;
  const citeBtn = (ts, uttId) =>
    stash(`<button type="button" class="cite-link${state.activeCitationUttId === uttId ? " active" : ""}" data-cite-utt="${uttId}" title="Show this moment in the transcript">${ts}</button>`);

  s = s.replace(/`([^`]+)`/g, (_, inner) => {
    const trimmed = inner.trim();
    const cm = trimmed.match(/^\[(\d{1,2}:\d{2}),\s*(utt_[A-Za-z0-9_-]+)\]$/);
    if (cm) return citeBtn(cm[1], cm[2]);
    const qm = trimmed.match(/^&quot;([\s\S]+)&quot;$/);
    if (qm) return stash(`<q class="evidence-quote">${qm[1]}</q>`);
    if (HUMANIZED_ENUMS[trimmed]) return stash(`<strong>${HUMANIZED_ENUMS[trimmed]}</strong>`);
    if (/^(Perceived Level|Initial Rationale|Biggest Concern):/i.test(trimmed)) return stash(trimmed);
    return stash(`<code>${inner}</code>`);
  });
  s = s.replace(/\[(\d{1,2}:\d{2}),\s*(utt_[A-Za-z0-9_-]+)\]/g, (_, ts, id) => citeBtn(ts, id));
  s = s.replace(/\(\s*(\u0000TOK\d+\u0000(?:\s*\u0000TOK\d+\u0000)*)\s*\)/g, "$1");
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  return s.replace(/\u0000TOK(\d+)\u0000/g, (_, idx) => tokens[Number(idx)] || "");
}

const parseTableRow = (line) => line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
const isTableSeparator = (line) => { const c = parseTableRow(line); return c.length >= 2 && c.every((x) => /^:?-{2,}:?$/.test(x)); };

function renderMarkdownSafe(md) {
  const lines = String(md || "").replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let listTag = "", para = [], secIdx = 0;
  const flushPara = () => { if (para.length) { out.push(`<p>${para.map(formatInlineMarkdown).join("<br>")}</p>`); para = []; } };
  const closeLists = () => { if (listTag) { out.push(`</${listTag}>`); listTag = ""; } };
  const ensureList = (tag) => { if (listTag !== tag) { closeLists(); out.push(`<${tag}>`); listTag = tag; } };

  for (let i = 0; i < lines.length; i++) {
    const rawLine = lines[i], trimmed = rawLine.trim();
    if (!trimmed) { flushPara(); closeLists(); continue; }
    if (trimmed.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1].trim())) {
      flushPara(); closeLists();
      const headers = parseTableRow(trimmed);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].trim().includes("|") && lines[i].trim()) { bodyRows.push(parseTableRow(lines[i++].trim())); }
      i--;
      out.push(`<div class="md-table-wrap"><table class="md-table"><thead><tr>${headers.map((h) => `<th>${formatInlineMarkdown(h)}</th>`).join("")}</tr></thead><tbody>${bodyRows.map((r) => `<tr>${r.map((c) => `<td>${formatInlineMarkdown(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
      continue;
    }
    let m;
    if ((m = trimmed.match(/^(#{1,4})\s+(.+)$/))) {
      flushPara(); closeLists();
      const lvl = Math.min(4, Math.max(2, m[1].length));
      out.push(`<h${lvl} id="audit-sec-${++secIdx}">${formatInlineMarkdown(m[2])}</h${lvl}>`);
    } else if (/^[-*_]{3,}$/.test(trimmed)) { flushPara(); closeLists(); out.push("<hr />"); }
    else if ((m = trimmed.match(/^>\s?(.*)$/))) { flushPara(); closeLists(); out.push(`<blockquote>${formatInlineMarkdown(m[1])}</blockquote>`); }
    else if ((m = rawLine.match(/^[-*]\s+\*\*([^*]+:?)\*\*\s*$/))) {
      flushPara(); closeLists();
      const ps = parsePhaseSignalLine(rawLine);
      out.push(ps
        ? `<div class="audit-subhead">${escapeHtml(ps.badge)} · ${escapeHtml(ps.title)}<span class="audit-subhead-rating ${ps.tone}">${escapeHtml(ps.rating)}</span></div>`
        : `<div class="audit-subhead">${escapeHtml(m[1].replace(/:$/, "").trim())}</div>`);
    } else if ((m = trimmed.match(/^[-*]\s+(.+)$/))) { flushPara(); ensureList("ul"); out.push(`<li>${formatInlineMarkdown(m[1])}</li>`); }
    else if ((m = trimmed.match(/^\d+\.\s+(.+)$/))) { flushPara(); ensureList("ol"); out.push(`<li>${formatInlineMarkdown(m[1])}</li>`); }
    else { closeLists(); para.push(trimmed); }
  }
  flushPara(); closeLists();
  return out.join("\n");
}

function jumpToUtteranceCitation(uttId, triggerBtn = null) {
  if (!uttId) return;
  const container = el("qaList"), row = container.querySelector(`[data-utt-row="${CSS.escape(uttId)}"]`);
  if (!row) {
    if (state.searchQuery) {
      state.searchQuery = ""; el("transcriptSearchInput").value = ""; renderQAList();
      return jumpToUtteranceCitation(uttId, triggerBtn);
    }
    return showToast("That moment is no longer in the transcript.");
  }
  state.activeCitationUttId = uttId;
  for (const c of el("calibrationOutput").querySelectorAll(".cite-link.active")) c.classList.remove("active");
  (triggerBtn || el("calibrationOutput").querySelector(`[data-cite-utt="${CSS.escape(uttId)}"]`))?.classList.add("active");
  for (const s of container.querySelectorAll("[data-utt-row].cite-selected")) s.classList.remove("cite-selected");
  row.classList.add("cite-selected");
  const card = row.closest("[data-qa-card]"), qaId = card?.getAttribute("data-qa-card");
  if (qaId && state.selectedQaId !== qaId) {
    state.selectedQaId = qaId;
    for (const c of container.querySelectorAll(".qa-card.selected")) c.classList.remove("selected");
    card.classList.add("selected");
    renderPhaseNavStrip(state.session?.qa_groups_resolved || []);
    renderProbesPanel();
  }
  const cRect = container.getBoundingClientRect(), rRect = row.getBoundingClientRect();
  let targetTop = rRect.top - cRect.top + container.scrollTop - Math.round((container.clientHeight - rRect.height) * 0.42);
  if (card) {
    const headerH = card.querySelector(".qa-card-header")?.offsetHeight || 44, cutoff = targetTop + headerH;
    for (const blk of card.querySelectorAll(".utterance-block")) {
      const br = blk.getBoundingClientRect(), bTop = br.top - cRect.top + container.scrollTop;
      if (bTop < cutoff + 6 && bTop + br.height > cutoff) { targetTop = bTop - headerH - 8; break; }
    }
  }
  const finalTop = Math.max(0, targetTop);
  container.scrollTo({ top: finalTop, behavior: Math.abs(finalTop - container.scrollTop) > 2200 ? "auto" : "smooth" });
  row.classList.remove("cite-highlight"); void row.offsetWidth; row.classList.add("cite-highlight");
  setTimeout(() => row.classList.remove("cite-highlight"), 1600);
}

/* ---------------- Final Calibration Panel ---------------- */

function renderVerdictCompareCard(insights) {
  const sr = state.session?.self_rating || {}, userKey = sr.hire_signal || "lean_hire";
  const userIdx = CALIB_SCALE.findIndex((s) => s.key === userKey), aiIdx = CALIB_SCALE.findIndex((s) => s.key === insights.aiKey);
  const aiTone = insights.aiKey ? (insights.aiKey.includes("no_hire") ? "tone-no" : "tone-hire") : "";
  const headline = el("verdictHeadline"), youHtml = `You said ${escapeHtml(SIGNAL_LABELS[userKey] || userKey)}.`;
  let sub = "";
  if (userIdx >= 0 && aiIdx >= 0) {
    const diff = Math.abs(userIdx - aiIdx);
    if (diff === 0) { headline.innerHTML = `${youHtml} <span class="verdict-ai ${aiTone}">The evidence agrees.</span>`; sub = "Your call matches what the transcript supports."; }
    else {
      headline.innerHTML = `${youHtml} The evidence says <span class="verdict-ai ${aiTone}">${escapeHtml(insights.aiLabel)}</span>.`;
      const notches = NOTCH_WORDS[diff] || `${diff} notches`;
      sub = (userIdx >= 2) !== (aiIdx >= 2) ? `${notches} apart, on opposite sides of the hire line.` : `${notches} ${userIdx > aiIdx ? "more generous" : "stricter"} than the evidence.`;
    }
  } else if (insights.aiLabel === "No Read") { headline.innerHTML = `${youHtml} The evidence is too thin to say.`; sub = "There was not enough signal in the transcript to compare against."; }
  else { headline.innerHTML = youHtml; sub = "The audit below weighs that against the transcript."; }
  headline.title = insights.aiLead ? `From the audit: “${insights.aiLead}”` : "";
  const dl = (insights.aiDetail || "").match(/^Down-level → (.+)$/);
  if (dl) sub += ` The audit suggests ${dl[1]} instead.`;
  const note = [sr.perceived_level, sr.gut_rationale].filter(Boolean).join(" — ");
  if (note) sub += ` Your note: ${note}.`;
  el("verdictSub").textContent = sub;
  renderPhaseTable(insights);
}

function renderPhaseTable(insights) {
  const perCard = state.session?.metrics?.per_card || [];
  const signals = new Map((insights.phaseSignals || []).map((ps) => [ps.badge, ps]));
  const rows = perCard.length
    ? perCard.map((c) => ({ badge: String(c.badge || "").toUpperCase(), title: c.title, stats: c }))
    : [...signals.values()].map((ps) => ({ badge: ps.badge, title: ps.title, stats: null }));
  el("phaseSignalsStrip").innerHTML = rows.map(({ badge, title, stats }) => {
    const sig = signals.get(badge);
    const detail = stats ? `${fmtClock(stats.span_seconds)} · candidate ${stats.candidate_words} words · you ${stats.interviewer_words} words` : "";
    return `<button type="button" class="phase-row" data-jump-badge="${escapeHtml(badge)}" title="${escapeHtml(detail ? `Show ${badge} in the transcript — ${detail}` : `Show ${badge} in the transcript`)}"><span class="phase-row-code">${escapeHtml(badge)}</span><span class="phase-row-title">${escapeHtml(title)}</span><span class="phase-row-rating ${sig ? sig.tone : ""}">${sig ? escapeHtml(sig.rating) : ""}</span><span class="phase-row-time">${stats ? fmtClock(stats.span_seconds) : ""}</span></button>`;
  }).join("");
  syncPhaseTableActive();
}

function syncReportNavToScroll() {
  if (Date.now() < (state.navLockUntil || 0)) return;
  const view = el("calibrationView");
  const pills = [...el("reportSectionNav").querySelectorAll("[data-scroll-sec]")];
  if (!pills.length || view.classList.contains("hidden")) return;
  const threshold = view.getBoundingClientRect().top + el("reportToolbar").offsetHeight + 24;
  let activePill = pills[0];
  for (const pill of pills) {
    const h = el(pill.getAttribute("data-scroll-sec"));
    if (h && h.getBoundingClientRect().top <= threshold) activePill = pill;
  }
  for (const pill of pills) {
    const isAct = pill === activePill;
    pill.classList.toggle("active", isAct);
    pill.setAttribute("aria-selected", String(isAct));
  }
}

function renderCalibrationPanel() {
  const sm = state.session?.state_machines;
  const calibRunning = sm?.jobs?.calibration === "running";
  const allowed = allowedEventsSet();
  const reportMd = state.session?.calibration_markdown || "";
  const hasReport = Boolean(reportMd);

  const calibBtn = el("runCalibrationBtn");
  calibBtn.disabled = !allowed.has("generate_calibration") || calibRunning;
  calibBtn.classList.toggle("is-loading", calibRunning);
  calibBtn.setAttribute("aria-busy", String(calibRunning));
  calibBtn.textContent = calibRunning ? "Reading the transcript…" : "Reveal the audit";
  if (el("blindCallNote")) {
    el("blindCallNote").textContent = !calibRunning && state.session?.calibration_stale
      ? "Previous report is out of date. Run the audit again for this transcript."
      : !calibRunning && !allowed.has("generate_calibration")
      ? (state.captureState === "streaming" ? "Available when the interview ends." : sm?.session?.blocked_reasons?.generate_calibration || "")
      : "";
  }

  const showVerdictCard = hasReport && !state.editingSelfRating && !calibRunning;
  setHidden("verdictCompareCard", !showVerdictCard);
  setHidden("selfRatingCard", showVerdictCard);
  setHidden("collapseSelfRatingBtn", !hasReport);

  const [outputEl, toolbarEl, secNavEl] = ["calibrationOutput", "reportToolbar", "reportSectionNav"].map(el);
  const sr = state.session?.self_rating;
  const srSig = sr ? `${sr.hire_signal || ""}|${sr.perceived_level || ""}|${sr.gut_rationale || ""}|${sr.biggest_concern || ""}` : "";
  const perCardSig = (state.session?.metrics?.per_card || [])
    .map((c) => `${c.badge}|${c.title}|${c.span_seconds}|${c.candidate_words}|${c.interviewer_words}`).join(";");
  const streamingMd = calibRunning ? state.streamingCalibrationMd : "";
  const reportSig = `${calibRunning ? 1 : 0}|${hasReport ? 1 : 0}|${showVerdictCard ? 1 : 0}|${srSig}|${perCardSig}|${streamingMd.length}|${reportMd}`;
  if (outputEl._reportSig === reportSig) { if (showVerdictCard) syncPhaseTableActive(); return; }
  outputEl._reportSig = reportSig;

  if (calibRunning) {
    setHidden(toolbarEl, true);
    outputEl.classList.toggle("empty-report", !streamingMd);
    outputEl.innerHTML = streamingMd
      ? renderMarkdownSafe(streamingMd)
      : `<p class="probe-thinking" role="status" aria-live="polite"><span class="typing-dots" aria-hidden="true"><span></span><span></span><span></span></span><span>Reading the whole transcript against your call…</span></p>`;
  } else if (hasReport) {
    const insights = parseCalibrationInsights(reportMd);
    if (showVerdictCard) renderVerdictCompareCard(insights);
    setHidden(toolbarEl, false);
    secNavEl.innerHTML = insights.sections
      .map((s, idx) => `<button type="button" class="report-nav-link${idx === 0 ? " active" : ""}" role="tab" aria-selected="${idx === 0}" data-scroll-sec="${escapeHtml(s.id)}" title="${escapeHtml(s.title)}">${escapeHtml(s.short)}</button>`)
      .join("");
    outputEl.classList.remove("empty-report");
    outputEl.innerHTML = renderMarkdownSafe(reportMd);
    syncReportNavToScroll();
  } else {
    setHidden(toolbarEl, true);
    outputEl.classList.remove("empty-report");
    outputEl.textContent = "";
  }
}

function activateRightTab(which) {
  state.rightTab = which;
  const isProbes = which === "probes";
  el("tabProbes").classList.toggle("active", isProbes);
  el("tabProbes").setAttribute("aria-selected", String(isProbes));
  el("tabCalibration").classList.toggle("active", !isProbes);
  el("tabCalibration").setAttribute("aria-selected", String(!isProbes));
  setHidden("probesView", !isProbes);
  setHidden("calibrationView", isProbes);
  renderCaptureControls();
  renderMetricsBar();
}

/* ---------------- Settings & Onboarding Modals ---------------- */

function syncModelChoosers({ redetect = false } = {}) {
  for (const group of document.querySelectorAll(".quick-chips[data-target-input]")) {
    const input = el(group.getAttribute("data-target-input"));
    if (!input) continue;
    const hasPresets = !group.classList.contains("hidden");
    const curVal = input.value.trim();
    const presetChips = [...group.querySelectorAll("[data-chip-val]")];
    if (redetect) group.dataset.custom = String(!presetChips.some((c) => c.getAttribute("data-chip-val") === curVal));
    const isCustom = group.dataset.custom === "true";
    for (const chip of presetChips) {
      const active = !isCustom && chip.getAttribute("data-chip-val") === curVal;
      chip.classList.toggle("active", active);
      chip.setAttribute("aria-pressed", String(active));
    }
    const customChip = group.querySelector("[data-chip-custom]");
    if (customChip) { customChip.classList.toggle("active", isCustom); customChip.setAttribute("aria-pressed", String(isCustom)); }
    setHidden(input, hasPresets && !isCustom);
  }
}

async function fetchDiscovery() {
  try { const res = await fetch("/api/providers/discover"); if (res.ok) state.discovery = await res.json(); } catch {}
  return state.discovery || { detected_clis: [], local_servers: {}, env_keys_present: [], system_memory_gb: null };
}

const syncHomeAiPrompt = (llm) => setHidden("homeSetupAiBtn", Boolean(llm?.is_configured));

function showInlineTestResult(targetEl, resObj) {
  if (!targetEl) return;
  targetEl.classList.remove("hidden", "is-ok", "is-err");
  targetEl.classList.add(resObj.ok ? "is-ok" : "is-err");
  targetEl.textContent = resObj.ok
    ? `✓ ${resObj.message || "Connected."}`
    : `✕ ${resObj.hint || resObj.error || "Connection failed."}`;
}

async function openSettingsModal() {
  closeAllPopovers();
  const reqToken = modalCtrl.beginRequest();
  let statusRes, disc;
  try { [statusRes, disc] = await Promise.all([fetch("/api/status"), fetchDiscovery()]); }
  catch (err) { if (modalCtrl.isCurrent(reqToken)) showToast(`Could not load settings: ${err.message || "network error"}`); return; }
  const data = await statusRes.json();
  if (!modalCtrl.isCurrent(reqToken)) return;
  state.llm = data.llm;
  syncHomeAiPrompt(data.llm);
  profileAddons?.applyStatusSnapshot(data);
  profileAddons?.renderAddonsSection();
  const testResultEl = el("testLlmResult");
  if (testResultEl) { testResultEl.classList.add("hidden"); testResultEl.textContent = ""; }
  if (el("dataDirPath") && data.sessions_dir) el("dataDirPath").textContent = data.sessions_dir;
  const ckptSelect = el("parakeetModelSelect");
  ckptSelect.innerHTML = Object.entries(data.asr.checkpoints || {}).map(([id, lbl]) => `<option value="${escapeHtml(id)}">${escapeHtml(lbl)}</option>`).join("");
  if (data.asr.model_id) ckptSelect.value = data.asr.model_id;
  const presetSelect = el("llmPresetSelect"), presets = data.llm.presets || {}, detectedCliIds = new Set((disc.detected_clis || []).map((c) => c.provider)), localServers = disc.local_servers || {}, entries = Object.entries(presets);
  const cliOpts = entries.filter(([k, v]) => v.category === "cli" && (detectedCliIds.has(k) || data.llm.provider === k))
    .map(([k, v]) => `<option value="${escapeHtml(k)}">${escapeHtml(v.label || k)}${detectedCliIds.has(k) ? " · Detected" : " · Not installed"}</option>`);
  const cloudOpts = entries.filter(([, v]) => v.category === "cloud")
    .map(([k, v]) => `<option value="${escapeHtml(k)}">${escapeHtml(v.label || k)}${v.badge ? ` · ${escapeHtml(v.badge)}` : ""}</option>`);
  const localOpts = entries.filter(([, v]) => v.category === "local").map(([k, v]) => {
    const srv = localServers[k], badge = srv?.running ? (srv.auth_required ? " · Running (API key required)" : ` · Running (${(srv.models || []).length} models)`) : " · Offline";
    return `<option value="${escapeHtml(k)}">${escapeHtml(v.label || k)}${badge}</option>`;
  });
  const cliGroupHtml = cliOpts.length ? `<optgroup label="Detected on this Mac (No API Key)">${cliOpts.join("")}</optgroup>` : "";
  const cloudOptsHtml = cloudOpts.join(""), localOptsHtml = localOpts.join("");
  presetSelect.innerHTML = `${cliGroupHtml}<optgroup label="Cloud APIs">${cloudOptsHtml}</optgroup><optgroup label="Local Models (100% Offline)">${localOptsHtml}</optgroup><optgroup label="No AI"><option value="none">Transcript-Only (Offline speech only)</option></optgroup>`;
  if (data.llm.provider === "none" || presets[data.llm.provider]) presetSelect.value = data.llm.provider;
  el("llmBaseUrlInput").value = data.llm.base_url || "";
  el("llmFastModelInput").value = data.llm.fast_model || "";
  el("llmCalibModelInput").value = data.llm.calibration_model || "";
  el("llmApiKeyInput").value = "";
  const localName = (k) => ({ omlx: "oMLX", ollama: "Ollama" }[k] || "LM Studio");
  const updateProviderFields = (key) => {
    const preset = presets[key] || {}, srv = localServers[key], isNone = key === "none", isCli = preset.category === "cli", isLocal = preset.category === "local";
    const needsKey = Boolean(preset.requires_key), showOptKey = Boolean(preset.optional_key) && (Boolean(srv?.auth_required) || (key === data.llm.provider && Boolean(data.llm.has_api_key))), showKeyRow = needsKey || showOptKey;
    setHidden("apiKeyRow", !showKeyRow); setHidden("advancedLlmDetails", isNone); setHidden("baseUrlRow", isCli); setHidden("testLlmBtn", isNone); setHidden("localModelRow", !isLocal);
    for (const g of document.querySelectorAll(".quick-chips")) setHidden(g, key !== "agy");
    el("providerHintText").textContent = isNone ? "Offline transcription, diarization, cards, and Markdown export work with zero AI setup." : isCli ? (preset.hint || "Uses your signed-in local CLI. No API key needed.") : (preset.hint || "");
    const signupEl = el("providerSignupLink");
    if (!isNone && !isCli && preset.signup_url) { signupEl.href = preset.signup_url; signupEl.textContent = isLocal ? `Get ${localName(key)} ↗` : "Get API key ↗"; signupEl.classList.remove("hidden"); }
    else signupEl.classList.add("hidden");
    if (showKeyRow) {
      const saved = key === data.llm.provider && data.llm.has_api_key;
      el("maskedKeyHint").textContent = saved ? `Saved key: ${data.llm.masked_api_key}` : showOptKey && !needsKey ? (srv?.auth_required ? `${localName(key)} has API key auth enabled.` : "Optional — leave blank if local auth is disabled.") : "No key saved yet.";
      el("llmApiKeyInput").placeholder = saved ? "Leave blank to keep saved key" : `Paste your ${showOptKey && !needsKey ? localName(key) : preset.label || key} API key`;
    }
    if (!isLocal) return;
    const localSelect = el("localModelSelect"), models = srv?.models || [];
    if (srv?.running && models.length) {
      localSelect.disabled = false;
      localSelect.innerHTML = models.map((m) => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`).join("");
      const cur = el("llmFastModelInput").value.trim();
      localSelect.value = models.includes(cur) ? cur : models[0];
      if (!models.includes(cur)) el("llmFastModelInput").value = el("llmCalibModelInput").value = models[0];
      localSelect.onchange = () => { el("llmFastModelInput").value = el("llmCalibModelInput").value = localSelect.value; };
    } else {
      localSelect.disabled = true;
      localSelect.innerHTML = `<option value="">${escapeHtml(srv?.running ? (srv.auth_required ? `${localName(key)} requires an API key — enter it above` : "No models loaded yet") : `${localName(key)} is not running`)}</option>`;
    }
    if (el("localRamNote")) {
      const gb = disc.system_memory_gb;
      el("localRamNote").textContent = gb ? `Your Mac has ${gb} GB unified memory${gb >= 16 ? " (handles 7B–14B+ local models smoothly)." : " (8B or smaller models recommended, or use a Cloud API)."}` : "16 GB+ unified memory recommended for local LLMs.";
    }
  };
  updateProviderFields(presetSelect.value);
  syncModelChoosers({ redetect: true });
  presetSelect.onchange = () => {
    const k = presetSelect.value, p = presets[k], srv = localServers[k];
    el("llmBaseUrlInput").value = p ? (srv?.base_url || p.base_url || "") : "";
    el("llmFastModelInput").value = p?.fast_model || "";
    el("llmCalibModelInput").value = p?.calibration_model || "";
    setHidden(testResultEl, true);
    updateProviderFields(k);
    syncModelChoosers({ redetect: true });
  };
  setModalState("settings", { reqToken, event: "open_settings" });
}

const currentLlmSettingsPayload = () => ({
  provider: el("llmPresetSelect").value, base_url: el("llmBaseUrlInput").value,
  fast_model: el("llmFastModelInput").value, calibration_model: el("llmCalibModelInput").value, api_key: el("llmApiKeyInput").value || null,
});

async function testSettingsConnection() {
  const btn = el("testLlmBtn"), out = el("testLlmResult"), origLabel = btn.textContent;
  setBtnBusy(btn, true, "Testing…");
  out.classList.remove("hidden", "is-ok", "is-err");
  out.textContent = "Sending a quick test ping…";
  try { showInlineTestResult(out, await (await postJson("/api/settings/llm/test", currentLlmSettingsPayload())).json()); }
  catch (err) { showInlineTestResult(out, { ok: false, error: err.message || "Network error" }); }
  finally { setBtnBusy(btn, false, origLabel); }
}

async function openDataDirectory() {
  try {
    const res = await fetch("/api/open-data-dir", { method: "POST" }), data = await res.json();
    if (!res.ok || !data.ok) showToast(formatApiDetail(data.detail, `Sessions folder: ${data.path || "local"}`), 3500);
  } catch (err) { showToast(`Could not open folder: ${err.message || "network error"}`); }
}

async function saveSettings() {
  if (state.savingSettings) return;
  state.savingSettings = true;
  const settingsOpenToken = modalCtrl.currentToken, saveBtn = el("saveSettingsBtn"), origLabel = saveBtn?.textContent || "Save";
  clientMachines.beginOp("save_settings");
  setBtnBusy(saveBtn, true, "Saving…");
  try {
    const res = await postJson("/api/settings/llm", { ...currentLlmSettingsPayload(), parakeet_model: el("parakeetModelSelect").value });
    if (!res.ok) { showToast(formatApiDetail((await res.json().catch(() => ({}))).detail, `Could not save settings (${res.status}).`)); return; }
    const data = await res.json();
    if (data.llm) { state.llm = data.llm; syncHomeAiPrompt(data.llm); }
    if (data.asr) { state.asr = data.asr; renderAsrBadge(); }
    showToast("Settings saved.", 2200);
    modalCtrl.closeIf("settings", settingsOpenToken);
  } catch (err) { showToast(`Failed to save settings: ${err.message || "network error"}`); }
  finally { state.savingSettings = false; clientMachines.endOp("save_settings"); setBtnBusy(saveBtn, false, origLabel); }
}

function shouldPromptVoiceStep() {
  if (state.tts) return Boolean(state.tts.kokoro_available || state.tts.phonon_available) && !Boolean(state.tts.neural_installed || state.tts.kokoro_installed || state.tts.phonon_installed);
  const vp = (state.addons?.packs || []).filter((p) => p.id === "phonon_tts" || p.id === "kokoro_tts");
  return vp.some((p) => p.available) && !vp.some((p) => p.installed);
}
const isCloudLlmActive = () => ["gemini", "anthropic", "openai", "deepseek", "openrouter"].includes(state.llm?.provider || "");

function renderOnboardingPacksStep() {
  const packs = state.addons?.packs || [], ttsEngines = state.tts?.engines || {};
  const renderVoiceCard = (packId, shortName, defaultSize, engKey) => {
    const pack = packs.find((p) => p.id === packId) || null, op = packOps.get(packId), ttsEng = ttsEngines[engKey];
    const installed = Boolean((state.tts?.[`${engKey}_installed`] ?? ttsEng?.installed) || pack?.installed);
    const installing = op === "installing" || pack?.state === "installing", uninstalling = op === "uninstalling" || pack?.state === "uninstalling";
    const availRaw = state.tts?.[`${engKey}_available`] ?? ttsEng?.available, avail = availRaw !== undefined ? Boolean(availRaw) : pack?.available !== false;
    const pre = `onboard${shortName}`, installBtn = el(`${pre}InstallBtn`), progressEl = el(`${pre}Progress`), errEl = el(`${pre}Error`);
    el(`${pre}Card`)?.classList.toggle("is-installed", installed);
    setHidden(`${pre}Badge`, !installed); setHidden(`${pre}PreviewBtn`, !installed); setHidden(`${pre}CancelBtn`, !installing || pack?.progress?.cancellable === false);
    if (installBtn) {
      const pct = pack?.progress?.percent;
      setHidden(installBtn, installed || !avail);
      installBtn.disabled = installing || uninstalling;
      installBtn.textContent = installing ? (typeof pct === "number" && pct > 0 ? `Downloading ${Math.round(pct)}%…` : "Downloading…") : uninstalling ? "Removing…" : pack?.state === "error" ? `Retry ${shortName}` : `Install ${shortName}`;
      installBtn.classList.toggle("is-loading", installing);
      installBtn.title = `${shortName} · ${pack?.size_mb || defaultSize} MB download, then fully offline`;
    }
    if (progressEl) {
      if (installing) { patchDownloadProgressBarEl(progressEl, pack?.progress || null, pack?.status_detail || "Downloading…"); progressEl.classList.remove("hidden"); }
      else { progressEl.innerHTML = ""; progressEl.classList.add("hidden"); }
    }
    if (errEl) { const msg = !installing ? pack?.error || ttsEng?.error || "" : ""; errEl.textContent = msg; setHidden(errEl, !msg); }
    return installed;
  };
  const anyVoice = renderVoiceCard("phonon_tts", "Phonon", 62, "phonon") | renderVoiceCard("kokoro_tts", "Kokoro", 183, "kokoro");
  const anyInst = packs.some((p) => p.state === "installing" || packOps.isInstalling(p.id));
  const doneBtn = el("onboardDoneBtn");
  if (doneBtn) {
    const primary = Boolean(anyVoice || anyInst);
    doneBtn.textContent = anyVoice ? "Start using Mockery" : anyInst ? "Continue while downloading" : "Continue with macOS voice";
    doneBtn.classList.toggle("btn-primary", primary); doneBtn.classList.toggle("btn-outline", !primary);
  }
  setHidden("onboardBgDownloadNote", !anyInst);
  const optList = el("onboardOptionalPacksList");
  if (!optList) return;
  const cloudActive = isCloudLlmActive(), shortDesc = { rampart_pii: "Hides names and contact details before anything reaches a cloud AI", pyodide_python: "Runs your Python tests on this Mac" };
  reconcileKeyedRows(optList, ["rampart_pii", "pyodide_python"].map((id) => packs.find((p) => p.id === id)).filter(Boolean), {
    idAttr: "data-onboard-row-id", sigAttr: "data-onboard-row-sig", getId: (pk) => pk.id,
    getSig: (pk) => `${pk.id}|${pk.state}|${packOps.get(pk.id) === "installing" || pk.state === "installing"}|${packOps.get(pk.id) === "uninstalling" || pk.state === "uninstalling"}|${pk.progress?.cancellable !== false}|${Boolean(pk.installed)}|${pk.error || ""}|${cloudActive}`,
    patchRow: (rowEl, pk) => { if (packOps.get(pk.id) === "installing" || pk.state === "installing") patchDownloadProgressBarEl(rowEl.querySelector(".onboard-pack-progress"), pk.progress, pk.status_detail || "Downloading…"); },
    renderRowHtml: (pk, sig) => {
      const op = packOps.get(pk.id), isInst = op === "installing" || pk.state === "installing", isUninst = op === "uninstalling" || pk.state === "uninstalling";
      const desc = [shortDesc[pk.id] || pk.description, pk.size_mb ? `${pk.size_mb} MB` : ""].filter(Boolean).join(" · "), id = escapeHtml(pk.id);
      const recHtml = pk.id === "rampart_pii" && cloudActive ? `<span class="addon-size-pill is-rec">Recommended with cloud AI</span>` : "";
      const progressHtml = isInst ? `<div class="onboard-pack-progress">${renderDownloadProgressBarHtml(pk.progress, pk.status_detail || "Downloading…")}</div>` : "";
      const actionHtml = isInst ? (pk.progress?.cancellable !== false ? `<button type="button" class="btn btn-ghost btn-sm" data-onboard-cancel="${id}">Cancel</button>` : `<span class="addon-state-badge">Finalizing…</span>`) : isUninst ? `<span class="addon-state-badge is-busy">Removing…</span>` : pk.installed ? `<span class="addon-state-badge is-ok">Installed</span>` : `<button type="button" class="btn btn-outline btn-sm" data-onboard-install="${id}">${pk.state === "error" ? "Retry" : "Install"}</button>`;
      const errHtml = !isInst && pk.error ? `<div class="addon-row-err">${escapeHtml(pk.error)}</div>` : "";
      return `<div class="onboard-pack-row" data-onboard-row-id="${id}" data-onboard-row-sig="${escapeHtml(sig)}"><div class="onboard-pack-main"><div class="onboard-pack-title">${escapeHtml(pk.name)} ${recHtml}</div><div class="onboard-pack-desc">${escapeHtml(desc)}</div>${progressHtml}${errHtml}</div><div class="onboard-pack-actions">${actionHtml}</div></div>`;
    },
  });
}

function setOnboardStep(step) {
  const next = step === "packs" ? "packs" : "ai";
  state.onboardStep = next;
  for (const [id, hide] of [["onboardStepAi", next !== "ai"], ["onboardStepPacks", next !== "packs"], ["onboardSkipBtn", next !== "ai"], ["onboardNextStepBtn", next !== "ai"], ["onboardBackBtn", next !== "packs"], ["onboardDoneBtn", next !== "packs"]]) setHidden(id, hide);
  for (const pill of document.querySelectorAll("[data-onboard-step]")) {
    const k = pill.getAttribute("data-onboard-step"), active = k === next;
    pill.classList.toggle("active", active); pill.classList.toggle("is-done", next === "packs" && k === "ai"); pill.setAttribute("aria-selected", String(active));
    if (active) pill.setAttribute("aria-current", "step"); else pill.removeAttribute("aria-current");
  }
  if (next === "packs") renderOnboardingPacksStep();
}

async function openOnboardingModal(statusData = null, { initialStep = null } = {}) {
  const reqToken = modalCtrl.beginRequest();
  let data, disc;
  try { [data, disc] = await Promise.all([statusData ? Promise.resolve(statusData) : fetch("/api/status").then((r) => r.json()), fetchDiscovery()]); }
  catch (err) { if (modalCtrl.isCurrent(reqToken)) showToast(`Could not load AI setup: ${err.message || "network error"}`); return; }
  if (!modalCtrl.isCurrent(reqToken)) return;
  state.llm = data.llm;
  if (data.addons) applyAddonsLiveUpdate(data.addons, data.tts || null, null, {});
  else if (data.tts) { state.tts = data.tts; practiceStudio?.applyStatusSnapshot({ tts: data.tts }); }
  const presets = data.llm.presets || {};
  const detectedItems = (disc.detected_clis || []).map((c) => ({ provider: c.provider, label: c.label, sub: c.hint || `Uses local ${c.cli_bin} CLI`, badge: "Use now →", base_url: c.base_url, fast_model: c.fast_model, calibration_model: c.calibration_model }));
  for (const k of ["omlx", "ollama", "lmstudio"]) {
    const srv = disc.local_servers?.[k];
    if (srv?.running && !srv.auth_required && srv.models?.length) {
      const m = srv.models[0], p = presets[k] || {};
      detectedItems.push({ provider: k, label: `${p.label || k} (${m})`, sub: `${srv.models.length} local model${srv.models.length === 1 ? "" : "s"} ready offline on your Mac`, badge: "Use offline →", base_url: srv.base_url || p.base_url || "", fast_model: m, calibration_model: m });
    }
  }
  const detList = el("onboardDetectedList");
  setHidden("onboardDetectedSection", !detectedItems.length);
  if (detectedItems.length) {
    detList.innerHTML = detectedItems.map((it, idx) => `<button type="button" class="onboard-detected-btn" data-onboard-detected="${idx}"><div><div class="onboard-detected-title">${escapeHtml(it.label)}</div><div class="onboard-detected-sub">${escapeHtml(it.sub)}</div></div><span class="onboard-detected-badge">${escapeHtml(it.badge)}</span></button>`).join("");
    detList.onclick = async (ev) => {
      const btn = ev.target.closest("[data-onboard-detected]"), chosen = btn ? detectedItems[Number(btn.getAttribute("data-onboard-detected"))] : null;
      if (!chosen) return;
      btn.disabled = true;
      const res = await postJson("/api/settings/llm", { provider: chosen.provider, base_url: chosen.base_url, fast_model: chosen.fast_model, calibration_model: chosen.calibration_model });
      if (res.ok) {
        const saved = await res.json(); state.llm = saved.llm; syncHomeAiPrompt(saved.llm); showToast(`Connected ${chosen.label}.`, 2600);
        if (shouldPromptVoiceStep()) { btn.disabled = false; setOnboardStep("packs"); } else setModalState("none");
      } else { btn.disabled = false; showToast("Could not activate provider."); }
    };
  } else detList.innerHTML = "";
  const selectCloud = (provKey) => {
    state.onboardProvider = provKey;
    const p = presets[provKey] || {}, link = el("onboardSignupLink");
    syncPills("[data-onboard-provider]", "data-onboard-provider", provKey);
    el("onboardApiKeyInput").placeholder = `Paste your ${p.label || provKey} API key`;
    el("onboardProviderHint").textContent = p.hint || "";
    if (p.signup_url) { link.href = p.signup_url; link.textContent = provKey === "gemini" ? "Get a free key ↗" : "Get an API key ↗"; link.classList.remove("hidden"); }
    else link.classList.add("hidden");
    setHidden("onboardStatus", true);
  };
  selectCloud(state.onboardProvider || "gemini");
  el("onboardCloudPills").onclick = (ev) => { const pill = ev.target.closest("[data-onboard-provider]"); if (pill) selectCloud(pill.getAttribute("data-onboard-provider")); };
  el("onboardApiKeyInput").value = "";
  setHidden("onboardStatus", true);
  setOnboardStep(initialStep || "ai");
  setModalState("onboarding", { reqToken, event: "open_onboarding" });
}

async function testAndSaveOnboardingKey() {
  const token = modalCtrl.currentToken, provKey = state.onboardProvider || "gemini", p = state.llm?.presets?.[provKey] || {}, apiKey = el("onboardApiKeyInput").value.trim(), statusEl = el("onboardStatus"), btn = el("onboardTestSaveBtn");
  if (!apiKey) { showInlineTestResult(statusEl, { ok: false, hint: `Paste your ${p.label || provKey} API key first.` }); return; }
  setBtnBusy(btn, true, "Testing…"); statusEl.classList.remove("hidden", "is-ok", "is-err"); statusEl.textContent = `Testing ${p.label || provKey}…`;
  const payload = { provider: provKey, base_url: p.base_url || "", fast_model: p.fast_model || "", calibration_model: p.calibration_model || "", api_key: apiKey };
  try {
    const result = await (await postJson("/api/settings/llm/test", payload)).json();
    showInlineTestResult(statusEl, result);
    if (!result.ok) return;
    const saveRes = await postJson("/api/settings/llm", payload);
    if (saveRes.ok) {
      const saved = await saveRes.json(); state.llm = saved.llm; syncHomeAiPrompt(saved.llm);
      setTimeout(() => {
        if (!modalCtrl.isCurrent(token) || state.modalState !== "onboarding") return;
        showToast(`${p.label || provKey} connected and ready.`, 2600);
        if (shouldPromptVoiceStep()) setOnboardStep("packs"); else modalCtrl.closeIf("onboarding", token);
      }, 450);
    }
  } catch (err) { showInlineTestResult(statusEl, { ok: false, error: err.message || "Network error" }); }
  finally { setBtnBusy(btn, false, "Test & Save"); }
}

async function skipOnboardingTranscriptOnly() {
  try {
    const res = await postJson("/api/settings/llm", { provider: "none", base_url: "", fast_model: "", calibration_model: "" });
    if (res.ok) {
      const saved = await res.json(); state.llm = saved.llm; syncHomeAiPrompt(saved.llm); setModalState("none");
      showToast("Transcript-only mode enabled. You can connect an AI anytime in Settings.", 3200);
      return;
    }
  } catch {}
  setModalState("none");
  showToast("Couldn't save transcript-only preference — you can update it anytime in Settings.", 3600);
}

async function checkInitialOnboarding() {
  if (state.onboardingChecked) return;
  state.onboardingChecked = true;
  try {
    const res = await fetch("/api/status");
    if (!res.ok) return;
    const data = await res.json();
    state.llm = data.llm; state.addons = data.addons || state.addons; state.tts = data.tts || state.tts;
    if (data.diarizer) { state.diarizer = data.diarizer; renderSpeakerToggle(); }
    syncHomeAiPrompt(data.llm); profileAddons?.applyStatusSnapshot(data); practiceStudio?.applyStatusSnapshot(data); practiceStudio?.refreshPracticeHistory();
    if (data.llm?.needs_onboarding && state.modalState === "none") await openOnboardingModal(data, { initialStep: "ai" });
    else if (shouldPromptVoiceStep() && state.modalState === "none") {
      let seen = false;
      try { seen = window.localStorage?.getItem("mockery_onboard_packs_seen") === "1"; } catch {}
      if (!seen) await openOnboardingModal(data, { initialStep: "packs" });
    }
  } catch {}
}

function fmtDayLabel(isoStr) {
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return "Earlier";
  const sod = (x) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
  const days = Math.round((sod(new Date()) - sod(d)) / 86400000);
  return days <= 0 ? "Today" : days === 1 ? "Yesterday" : d.toLocaleDateString(undefined, { month: "long", day: "numeric" });
}
function fmtDurationShort(seconds) {
  const total = Math.max(0, Number(seconds) || 0);
  if (total < 60) return "<1m";
  const mins = Math.round(total / 60);
  return mins < 60 ? `${mins}m` : mins % 60 ? `${Math.floor(mins / 60)}h ${mins % 60}m` : `${Math.floor(mins / 60)}h`;
}
function sessionMetaParts(s, { withDay = false } = {}) {
  const d = new Date(s.created_at_iso), clock = Number.isNaN(d.getTime()) ? "" : d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" }), cards = Number(s.qa_count) || 0;
  const main = [TYPE_SHORT_LABELS[s.interview_type] || s.interview_type, cards > 0 ? `${cards} card${cards === 1 ? "" : "s"}` : "No cards", fmtDurationShort(s.duration_seconds)].filter(Boolean).join(" · ");
  return { main, time: withDay && clock ? `${fmtDayLabel(s.created_at_iso)}, ${clock}` : clock };
}
const sessionDotHtml = (s) => s.has_calibration ? `<span class="session-dot" role="img" aria-label="Calibrated" title="Calibrated — the verdict and audit are saved"></span>` : "";
const fetchSavedSessions = async () => (await (await fetch("/api/sessions")).json()).sessions || [];

async function refreshHomeSessions() {
  const list = el("homeSessionList");
  if (!list) return;
  let sessions;
  try { sessions = await fetchSavedSessions(); } catch { return; }
  if (!sessions.length) { list.innerHTML = `<div class="home-empty">Interviews you run are kept here.</div>`; return; }
  let lastDay = null;
  list.innerHTML = sessions.map((s) => {
    const day = fmtDayLabel(s.created_at_iso), headHtml = day !== lastDay ? `<div class="home-group">${escapeHtml(day)}</div>` : "", meta = sessionMetaParts(s);
    lastDay = day;
    return `${headHtml}<button type="button" class="home-item" data-load-session="${escapeHtml(s.id)}"><span class="home-item-top"><span class="home-item-title">${escapeHtml(s.role_title || "Untitled interview")}</span>${sessionDotHtml(s)}</span><span class="home-item-meta"><span class="session-meta-main">${escapeHtml(meta.main)}</span><span class="session-time">${escapeHtml(meta.time)}</span></span></button>`;
  }).join("");
}

async function openHistoryModal() {
  closeAllPopovers();
  const reqToken = modalCtrl.beginRequest();
  let sessions;
  try { sessions = await fetchSavedSessions(); }
  catch (err) { if (modalCtrl.isCurrent(reqToken)) showToast(`Could not load interview history: ${err.message || "network error"}`); return; }
  if (!modalCtrl.isCurrent(reqToken)) return;
  el("historyList").innerHTML = !sessions.length ? `<div class="history-empty">No interviews saved yet.</div>` : sessions.map((s) => {
    const meta = sessionMetaParts(s, { withDay: true }), enc = encodeURIComponent(s.id);
    return `<div class="history-item"><button type="button" class="history-open" data-load-session="${escapeHtml(s.id)}"><span class="history-top"><span class="history-title">${escapeHtml(s.role_title || "Untitled interview")}</span>${sessionDotHtml(s)}</span><span class="history-meta">${escapeHtml([meta.time, meta.main].filter(Boolean).join(" · "))}</span></button><span class="history-actions"><a class="link-quiet" href="/api/sessions/${enc}/markdown?audience=interviewer" title="Download the full debrief as Markdown">Debrief</a><a class="link-quiet" href="/api/sessions/${enc}/markdown?audience=candidate" title="Download a clean transcript for the candidate">Candidate copy</a></span></div>`;
  }).join("");
  setModalState("history", { reqToken, event: "open_history" });
}

async function loadSavedSession(id) {
  if (!id || state.loadingSavedSession) return;
  if (!allowedEventsSet().has("load_historical_session") || state.captureState !== "idle") { showToast("End the recording before opening another interview."); return; }
  state.loadingSavedSession = true;
  clientMachines.beginOp("load_saved_session", { sessionId: id });
  try {
    if (state.practiceActive && practiceStudio?.exitPracticeToHome) await practiceStudio.exitPracticeToHome();
    const res = await fetch(`/api/sessions/${encodeURIComponent(id)}/load`, { method: "POST" });
    if (!res.ok) { showToast(formatApiDetail((await res.json().catch(() => ({}))).detail, "Could not open that interview.")); return; }
    const data = await res.json(), qas = data.session.qa_groups_resolved || [];
    Object.assign(state, { session: data.session, optimisticBackup: null, activeCitationUttId: null, editingSelfRating: false, baseElapsedMs: data.session.live_elapsed_ms || 0, selectedQaId: qas.length ? qas[0].id : null });
    renderTimerPill(state.baseElapsedMs / 1000); syncConfigInputsFromSession(); renderWorkspaceMode(); renderSpeakerToggle(); renderPhaseAndControls(); renderQAList();
    el("qaList").scrollTop = 0; updateJumpToBottomVisibility(); renderProbesPanel(); renderCalibrationPanel(); renderMetricsBar();
    activateRightTab(state.session.calibration_markdown ? "calibration" : "probes");
    setModalState("none", { event: "loaded_saved_session" });
  } catch (err) { showToast(`Could not open that interview: ${err.message || "network error"}`); }
  finally { state.loadingSavedSession = false; clientMachines.endOp("load_saved_session"); }
}

const currentConfigPayload = () => ({ role_title: el("roleInput").value, interview_type: el("typeSelect").value, mode: el("modeSelect").value, rubric_notes: el("rubricInput").value, save_raw_audio: el("saveAudioCheckbox").checked });
function pushSessionConfig(field) {
  updateContextSummaryChip(); renderWorkspaceMode();
  if (recordingElsewhere()) return;
  sendCmd({ type: "configure_session", config: { [field]: currentConfigPayload()[field] } });
}

function selectAndJumpToQa(qaId) {
  state.selectedQaId = qaId;
  renderPhaseNavStrip(state.session?.qa_groups_resolved || []); renderProbesPanel();
  const container = el("qaList"), card = container.querySelector(`[data-qa-card="${CSS.escape(qaId)}"]`);
  if (!card) return;
  for (const c of container.querySelectorAll(".qa-card.selected")) c.classList.remove("selected");
  card.classList.add("selected");
  const top = Math.max(0, card.getBoundingClientRect().top - container.getBoundingClientRect().top + container.scrollTop);
  container.scrollTo({ top, behavior: Math.abs(top - container.scrollTop) > 2200 ? "auto" : "smooth" });
}

function bindRoleHeadline(field) {
  if (!field) return;
  const native = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value");
  const sizesItself = typeof CSS !== "undefined" && CSS.supports?.("field-sizing", "content");
  const fit = () => {
    const len = native.get.call(field).trim().length, tier = len > 84 ? "sm" : len > 60 ? "md" : "";
    if (tier) field.dataset.fit = tier; else delete field.dataset.fit;
    if (!sizesItself) { field.style.height = "auto"; field.style.height = field.scrollHeight ? `${field.scrollHeight}px` : ""; }
  };
  Object.defineProperty(field, "value", { configurable: true, get: () => native.get.call(field), set: (next) => { native.set.call(field, String(next ?? "").replace(/\s*[\r\n]+\s*/g, " ")); fit(); } });
  field.addEventListener("keydown", (ev) => { if (ev.key === "Enter" && !ev.isComposing) { ev.preventDefault(); field.blur(); } });
  field.addEventListener("input", () => { const raw = native.get.call(field); if (/[\r\n]/.test(raw)) { const c = field.selectionStart; field.value = raw; field.setSelectionRange(c, c); } else fit(); });
  if (!sizesItself && typeof ResizeObserver === "function") new ResizeObserver(fit).observe(field.parentElement || field);
  fit();
}

function initEvents() {
  const onClick = (id, fn) => el(id)?.addEventListener("click", fn);
  const exportMd = (audience) => () => {
    closeAllPopovers();
    if (!state.session?.id) return;
    const a = Object.assign(document.createElement("a"), { href: `/api/sessions/${encodeURIComponent(state.session.id)}/markdown?audience=${audience}`, download: "" });
    document.body.appendChild(a); a.click(); a.remove();
  };
  for (const [id, fn] of [
    ["checkOfflineSpeech", checkOfflineSpeech], ["retryLiveSave", () => sendCmd({ type: "retry_save" })],
    ["startCaptureBtn", startCapture], ["setupStartBtn", startCapture], ["stopCaptureBtn", () => stopCaptureSession({ flush: true })],
    ["setupSimulateBtn", () => { state.forceWorkspace = state.simulatorOpen = true; setHidden("manualForm", false); el("toggleSimulatorLabel").textContent = "Stop typing turns by hand"; renderWorkspaceMode(); el("manualTextInput").focus(); }],
    ["speakerToggleBtn", () => sendCmd({ type: "set_manual_speaker", speaker: state.manualSpeaker === "interviewer" ? "candidate" : "interviewer" })],
    ["swapAllSpeakersBtn", () => { closeAllPopovers(); sendCmd({ type: "swap_all_speakers" }); }],
    ["menuSwapSpeakersBtn", () => { closeAllPopovers(); sendCmd({ type: "swap_all_speakers" }); }],
    ["newCardBtn", () => sendCmd({ type: "force_new_card" })], ["regroupBtn", () => { closeAllPopovers(); sendCmd({ type: "regroup_cards" }); }],
    ["jumpToBottomBtn", () => el("qaList").scrollTo({ top: el("qaList").scrollHeight, behavior: "smooth" })],
    ["toggleSimulatorBtn", () => { closeAllPopovers(); state.simulatorOpen = !state.simulatorOpen; setHidden("manualForm", !state.simulatorOpen); el("toggleSimulatorLabel").textContent = state.simulatorOpen ? "Stop typing turns by hand" : "Type turns by hand"; renderQAList(); if (state.simulatorOpen) el("manualTextInput").focus(); }],
    ["toggleWideCalibBtn", () => { state.wideCopilot = !state.wideCopilot; el("workspaceGrid").classList.toggle("wide-copilot", state.wideCopilot); const hint = state.wideCopilot ? "Narrow this pane" : "Widen this pane"; el("toggleWideCalibBtn").title = hint; el("toggleWideCalibBtn").setAttribute("aria-label", hint); }],
    ["editSelfRatingBtn", () => { state.editingSelfRating = true; renderCalibrationPanel(); }],
    ["collapseSelfRatingBtn", () => { state.editingSelfRating = false; renderCalibrationPanel(); }],
    ["runCalibrationBtn", () => { state.editingSelfRating = false; sendCmd({ type: "generate_calibration", regroup_first: true, rating: { hire_signal: el("selfHireSignal").value, perceived_level: el("selfLevelInput").value.trim(), gut_rationale: el("selfRationaleInput").value.trim(), biggest_concern: el("selfConcernInput").value.trim() } }); }],
    ["exportInterviewerMdBtn", exportMd("interviewer")], ["exportCandidateMdBtn", exportMd("candidate")],
    ["tabProbes", () => activateRightTab("probes")], ["tabCalibration", () => activateRightTab("calibration")],
    ["settingsBtn", openSettingsModal], ["saveSettingsBtn", saveSettings], ["testLlmBtn", testSettingsConnection], ["openDataDirBtn", openDataDirectory],
    ["closeSettingsBtn", () => setModalState("none")], ["cancelSettingsBtn", () => setModalState("none")], ["closeHistoryBtn", () => setModalState("none")],
    ["homeSetupAiBtn", () => openOnboardingModal()], ["closeOnboardingBtn", () => setModalState("none")], ["onboardDoneBtn", () => setModalState("none")],
    ["onboardTestSaveBtn", testAndSaveOnboardingKey], ["onboardSkipBtn", skipOnboardingTranscriptOnly],
    ["onboardNextStepBtn", () => setOnboardStep("packs")], ["onboardBackBtn", () => setOnboardStep("ai")], ["historyBtn", openHistoryModal],
  ]) onClick(id, fn);

  bindRoleHeadline(el("setupRoleInput"));
  el("setupRoleInput").oninput = () => { if (!practiceStudio?.isHomePracticeMode?.()) { el("roleInput").value = el("setupRoleInput").value; updateContextSummaryChip(); } };
  el("setupRoleInput").onchange = () => { if (!practiceStudio?.isHomePracticeMode?.()) pushSessionConfig("role_title"); };
  el("roleInput").oninput = () => { el("setupRoleInput").value = el("roleInput").value; updateContextSummaryChip(); };
  el("roleInput").onchange = () => pushSessionConfig("role_title");
  el("typeSelect").onchange = () => pushSessionConfig("interview_type");
  el("setupRubricInput").onchange = () => { el("rubricInput").value = el("setupRubricInput").value; pushSessionConfig("rubric_notes"); };
  el("rubricInput").onchange = () => { el("setupRubricInput").value = el("rubricInput").value; pushSessionConfig("rubric_notes"); };
  el("saveAudioCheckbox").onchange = () => { el("setupSaveAudioProxy").checked = el("saveAudioCheckbox").checked; pushSessionConfig("save_raw_audio"); };
  el("setupSaveAudioProxy").onchange = () => { el("saveAudioCheckbox").checked = el("setupSaveAudioProxy").checked; pushSessionConfig("save_raw_audio"); };
  el("modeSelect").onchange = () => { renderSpeakerToggle(); pushSessionConfig("mode"); };
  el("llmFastModelInput").oninput = el("llmCalibModelInput").oninput = () => syncModelChoosers();

  el("setupTypePills").onclick = (ev) => {
    const btn = ev.target.closest("[data-setup-type]");
    if (!btn) return;
    if (practiceStudio?.isHomePracticeMode?.()) { syncPills("#setupTypePills [data-setup-type]", "data-setup-type", btn.getAttribute("data-setup-type"), { ariaPressed: true }); practiceStudio.refreshQuestionPicker?.(); return; }
    el("typeSelect").value = btn.getAttribute("data-setup-type"); pushSessionConfig("interview_type");
  };
  el("setupModePills").onclick = (ev) => { const b = ev.target.closest("[data-setup-mode]"); if (b) { el("modeSelect").value = b.getAttribute("data-setup-mode"); renderSpeakerToggle(); pushSessionConfig("mode"); } };

  for (const [btnId, popId] of POPOVER_PAIRS) onClick(btnId, (ev) => {
    ev.stopPropagation();
    const pop = el(popId);
    if (!pop) return;
    const open = pop.classList.contains("hidden");
    closeAllPopovers();
    if (open) { pop.classList.remove("hidden"); el(btnId)?.setAttribute("aria-expanded", "true"); if (popId === "downloadsPopover") renderDownloadsTray(); }
  });
  onClick("downloadsPopoverList", (ev) => {
    const c = ev.target.closest("[data-dl-cancel]"), r = ev.target.closest("[data-dl-retry]"), d = ev.target.closest("[data-dl-dismiss]");
    if (c) profileAddons?.cancelPack(c.getAttribute("data-dl-cancel"));
    else if (r) { const id = r.getAttribute("data-dl-retry"); recentDownloads.delete(id); profileAddons?.installPack(id); }
    else if (d) { recentDownloads.delete(d.getAttribute("data-dl-dismiss")); renderDownloadsTray(); }
  });
  document.addEventListener("click", (ev) => { if (!ev.target.closest(".popover-anchor")) closeAllPopovers(); });

  onClick("newSessionBtn", async () => {
    if (state.startingNewSession) return;
    state.startingNewSession = true;
    try {
      closeAllPopovers();
      Object.assign(state, { pendingNewSession: true, forceWorkspace: false, editingSelfRating: false, activeCitationUttId: null, selectedQaId: null, localSegmentStartedAt: null, baseElapsedMs: 0, searchQuery: "" });
      if (state.captureState === "streaming") await stopCaptureSession({ flush: true });
      el("transcriptSearchInput").value = ""; renderTimerPill(0); activateRightTab("probes");
      sendCmd({ type: "new_session", config: currentConfigPayload() });
    } finally { state.startingNewSession = false; }
  });
  onClick("toggleSearchBtn", () => {
    const opening = el("searchWrap").classList.contains("hidden");
    setHidden("searchWrap", !opening);
    if (opening) el("transcriptSearchInput").focus(); else { state.searchQuery = el("transcriptSearchInput").value = ""; renderQAList(); }
  });
  el("transcriptSearchInput").oninput = (ev) => { state.searchQuery = ev.target.value; renderQAList(); };
  el("phaseNavStrip").onclick = (ev) => { const b = ev.target.closest("[data-jump-qa]"); if (b) selectAndJumpToQa(b.getAttribute("data-jump-qa")); };
  el("qaList").addEventListener("scroll", updateJumpToBottomVisibility, { passive: true });
  onClick("diveDeeperBtn", () => {
    if (!state.selectedQaId) return;
    const qa = (state.session?.qa_groups_resolved || []).find((q) => q.id === state.selectedQaId);
    sendCmd({ type: "dive_deeper", qa_id: state.selectedQaId, force_refresh: Boolean(qa?.dive_deeper_history?.length) });
  });
  el("probesContent").onclick = async (ev) => {
    if (ev.target.closest("[data-trigger-dive]")) { if (state.selectedQaId) sendCmd({ type: "dive_deeper", qa_id: state.selectedQaId, force_refresh: false }); return; }
    const copyBtn = ev.target.closest("[data-probe-copy]"), probe = ev.target.closest("[data-probe-asked]");
    if (copyBtn) {
      try { await navigator.clipboard.writeText(copyBtn.getAttribute("data-probe-copy") || ""); copyBtn.classList.add("is-copied"); copyBtn.innerHTML = ICON_CHECK; setTimeout(() => { copyBtn.classList.remove("is-copied"); copyBtn.innerHTML = ICON_COPY; }, 1200); }
      catch { showToast("Could not copy to the clipboard."); }
    } else if (probe) toggleProbeAsked(probe.getAttribute("data-probe-asked"));
  };
  el("probesContent").addEventListener("keydown", (ev) => {
    if (ev.key !== "Enter" && ev.key !== " ") return;
    const probe = ev.target.closest?.("[data-probe-asked]");
    if (probe && ev.target === probe) { ev.preventDefault(); toggleProbeAsked(probe.getAttribute("data-probe-asked")); }
  });
  el("hireSignalPills").onclick = (ev) => { const b = ev.target.closest("[data-signal]"); if (b) setHireSignalValue(b.getAttribute("data-signal")); };
  onClick("copyCalibrationBtn", async () => {
    const md = state.session?.calibration_markdown;
    if (!md) return;
    try { await navigator.clipboard.writeText(md); const btn = el("copyCalibrationBtn"); btn.textContent = "Copied"; setTimeout(() => { btn.textContent = "Copy as Markdown"; }, 1400); }
    catch { showToast("Could not copy to the clipboard."); }
  });
  el("calibrationOutput").onclick = (ev) => { const b = ev.target.closest("[data-cite-utt]"); if (b) jumpToUtteranceCitation(b.getAttribute("data-cite-utt"), b); };
  onClick("reportSectionNav", (ev) => {
    const btn = ev.target.closest("[data-scroll-sec]"), nav = el("reportSectionNav");
    if (!btn) return;
    const target = el(btn.getAttribute("data-scroll-sec"));
    if (target) { state.navLockUntil = Date.now() + 900; target.scrollIntoView({ behavior: "smooth", block: "start" }); }
    for (const pill of nav.querySelectorAll(".report-nav-link")) { const on = pill === btn; pill.classList.toggle("active", on); pill.setAttribute("aria-selected", String(on)); }
  });
  el("calibrationView").addEventListener("scroll", syncReportNavToScroll, { passive: true });
  onClick("phaseSignalsStrip", (ev) => {
    const badge = ev.target.closest("[data-jump-badge]")?.getAttribute("data-jump-badge")?.toUpperCase();
    const match = badge && (state.session?.qa_groups_resolved || []).find((q) => (q.badge || "").toUpperCase() === badge);
    if (match) selectAndJumpToQa(match.id);
  });
  el("settingsModal").onclick = (ev) => {
    if (ev.target === el("settingsModal")) { setModalState("none"); return; }
    const chip = ev.target.closest("[data-chip-val], [data-chip-custom]"), group = chip?.closest("[data-target-input]"), input = el(group?.getAttribute("data-target-input"));
    if (!chip || !input) return;
    const isCustom = chip.hasAttribute("data-chip-custom");
    group.dataset.custom = String(isCustom);
    if (!isCustom) input.value = chip.getAttribute("data-chip-val");
    syncModelChoosers();
    if (isCustom) { input.focus(); input.select(); }
  };
  for (const id of ["onboardingModal", "historyModal"]) onClick(id, (ev) => { if (ev.target === el(id)) setModalState("none"); });
  for (const [name, packId, eng] of [["Phonon", "phonon_tts", "phonon"], ["Kokoro", "kokoro_tts", "kokoro"]]) {
    onClick(`onboard${name}InstallBtn`, () => profileAddons?.installPack(packId));
    onClick(`onboard${name}CancelBtn`, () => profileAddons?.cancelPack(packId));
    onClick(`onboard${name}PreviewBtn`, () => practiceStudio?.previewVoice?.({ engine: eng }));
  }
  onClick("onboardOptionalPacksList", (ev) => {
    const c = ev.target.closest("[data-onboard-cancel]"), b = ev.target.closest("[data-onboard-install]");
    if (c) profileAddons?.cancelPack(c.getAttribute("data-onboard-cancel"));
    else if (b) profileAddons?.installPack(b.getAttribute("data-onboard-install"));
  });
  for (const stepBtn of document.querySelectorAll("[data-onboard-step]")) stepBtn.addEventListener("click", () => setOnboardStep(stepBtn.getAttribute("data-onboard-step")));
  el("onboardApiKeyInput")?.addEventListener("keydown", (ev) => { if (ev.key === "Enter") { ev.preventDefault(); testAndSaveOnboardingKey(); } });
  const onSessionClick = (ev) => { const b = ev.target.closest("[data-load-session]"); if (b) loadSavedSession(b.getAttribute("data-load-session")); };
  el("historyList").onclick = el("homeSessionList").onclick = onSessionClick;

  const qaList = el("qaList");
  qaList.onclick = (ev) => {
    const btn = ev.target.closest("[data-action]");
    if (btn) {
      ev.stopPropagation();
      const act = btn.getAttribute("data-action"), cmdMap = {
        merge: { type: "merge_card", qa_id: btn.getAttribute("data-qa") },
        split: { type: "split_card", qa_id: btn.getAttribute("data-qa"), utterance_id: btn.getAttribute("data-utt") },
        "flip-speaker": { type: "flip_utterance_speaker", utterance_id: btn.getAttribute("data-utt") },
        "accept-review": { type: "resolve_review", review_id: btn.getAttribute("data-review"), accept: true },
        "dismiss-review": { type: "resolve_review", review_id: btn.getAttribute("data-review"), accept: false },
      };
      if (cmdMap[act]) sendCmd(cmdMap[act]);
      return;
    }
    const qaId = ev.target.closest("[data-qa-card]")?.getAttribute("data-qa-card");
    if (qaId && state.selectedQaId !== qaId) { state.selectedQaId = qaId; renderQAList(); renderProbesPanel(); }
  };
  qaList.onchange = (ev) => {
    const t = ev.target.closest("[data-qa-title]"), n = ev.target.closest("[data-qa-note]");
    if (t) sendCmd({ type: "update_qa_meta", qa_id: t.getAttribute("data-qa-title"), title: t.value });
    else if (n) sendCmd({ type: "update_qa_meta", qa_id: n.getAttribute("data-qa-note"), notes: n.value });
  };
  qaList.addEventListener("focusout", () => {
    if (!state.pendingQARerender) return;
    setTimeout(() => {
      const a = document.activeElement, editing = a && qaList.contains(a) && (a.classList.contains("qa-title-input") || a.classList.contains("qa-note-input"));
      if (!editing && state.pendingQARerender) renderQAList();
    }, 0);
  });
  el("manualForm").onsubmit = (ev) => {
    ev.preventDefault();
    const inp = el("manualTextInput"), text = inp.value.trim();
    if (!text) return;
    const speaker = el("manualRoleSelect").value, lastMs = (state.session?.utterances || []).reduce((m, u) => Math.max(m, u.end_ms || 0), 0);
    sendCmd({ type: "inject_utterance", speaker, text, start_ms: lastMs + 1000, end_ms: lastMs + 4500 });
    inp.value = ""; el("manualRoleSelect").value = speaker === "interviewer" ? "candidate" : "interviewer";
  };
  window.addEventListener("beforeunload", (ev) => { if (state.captureState === "streaming" || state.saveFailed || practiceStudio?.hasUnsavedWork?.()) { ev.preventDefault(); ev.returnValue = ""; } });
  window.addEventListener("keydown", (ev) => {
    if (state.modalState !== "none" && ev.key === "Tab") {
      const root = _modalRootFor(state.modalState), focusables = _focusableIn(root);
      if (focusables.length) {
        const first = focusables[0], last = focusables[focusables.length - 1];
        if (ev.shiftKey && (document.activeElement === first || !root.contains(document.activeElement))) { ev.preventDefault(); last.focus(); }
        else if (!ev.shiftKey && (document.activeElement === last || !root.contains(document.activeElement))) { ev.preventDefault(); first.focus(); }
      }
      return;
    }
    if (ev.key === "Escape") {
      if (state.modalState !== "none") { ev.preventDefault(); setModalState("none"); return; }
      if (state.practiceActive && practiceStudio?.handleEscape?.()) { ev.preventDefault(); return; }
      closeAllPopovers(); return;
    }
    if ((ev.metaKey || ev.ctrlKey) && ev.key === "Enter" && state.modalState === "settings") { ev.preventDefault(); saveSettings(); return; }
    const tag = (ev.target?.tagName || "").toUpperCase();
    if (["INPUT", "TEXTAREA", "SELECT"].includes(tag) || ev.target?.isContentEditable || state.modalState !== "none") return;
    const noMod = !ev.metaKey && !ev.ctrlKey && !ev.altKey;
    if (state.practiceActive) {
      if ((ev.key === "m" || ev.key === "M" || ev.code === "Space") && !ev.repeat && noMod && tag !== "BUTTON" && tag !== "A" && practiceStudio?.toggleVoiceShortcut?.()) ev.preventDefault();
      return;
    }
    if (!el("workspaceGrid") || el("workspaceGrid").classList.contains("hidden") || !noMod) return;
    if ((ev.key === "d" || ev.key === "D") && !ev.repeat) {
      ev.preventDefault();
      const qa = (state.session?.qa_groups_resolved || []).find((q) => q.id === state.selectedQaId);
      if (qa && qa.probe_state !== "empty" && qa.probe_state !== "loading" && allowedEventsSet().has("dive_deeper")) sendCmd({ type: "dive_deeper", qa_id: state.selectedQaId, force_refresh: false });
    } else if (/^[1-9]$/.test(ev.key) && state.rightTab === "probes") {
      const key = probeKeyForNumber(ev.key); if (key) { ev.preventDefault(); toggleProbeAsked(key); }
    } else if ((ev.key === "n" || ev.key === "N") && !ev.repeat) {
      ev.preventDefault(); if (allowedEventsSet().has("force_new_card")) sendCmd({ type: "force_new_card" });
    } else if (ev.key === "Tab" && !ev.shiftKey && state.captureState === "streaming" && el("modeSelect").value === "in_person" && !isAutoDiarizerActive()) {
      ev.preventDefault(); sendCmd({ type: "set_manual_speaker", speaker: state.manualSpeaker === "interviewer" ? "candidate" : "interviewer" });
    }
  });
}

initTheme();
initEvents();
profileAddons = createProfileAddonsController({
  state, el, escapeHtml, showToast, setModalState, clientMachines, packOps,
  onPracticeQuestion: async (q) => { const ok = await practiceStudio?.selectBankQuestion(q); if (ok) setModalState("none"); return ok; },
  onRoleApply: (jd) => {
    if (!jd?.title) return;
    const roleLabel = jd.company ? `${jd.title} (${jd.company})` : jd.title;
    el("setupRoleInput").value = el("roleInput").value = roleLabel;
    if (el("contextRoleSummary")) el("contextRoleSummary").textContent = roleLabel;
    pushSessionConfig("role_title");
    if (!practiceStudio?.setTargetLevel(jd.target_level)) practiceStudio?.refreshQuestionPicker();
  },
  onLevelApply: (level, opts) => practiceStudio?.setTargetLevel(level, opts),
  onProfileSummaryChange: () => practiceStudio?.renderSourceNote(),
  isPracticeHome: () => Boolean(practiceStudio?.isHomePracticeMode?.()),
  onAddonsChange: (addons, tts = null) => {
    state.addons = addons; if (tts) state.tts = tts;
    for (const pk of addons?.packs || []) if (pk.state === "installing") prevInstallingPackIds.add(pk.id);
    practiceStudio?.applyStatusSnapshot(tts ? { addons, tts } : { addons });
    renderDownloadsTray(); syncAddonsFallbackPoll();
    if (state.modalState === "onboarding" && state.onboardStep === "packs") renderOnboardingPacksStep();
  },
});
practiceStudio = createPracticeStudioController({
  state, el, escapeHtml, showToast, clientMachines, packOps,
  reviewResume: () => profileAddons.openProfileModal(),
  isResumeUpdating: () => profileAddons.isResumeUpdating(),
  onInstallPack: (packId) => profileAddons?.installPack(packId),
  onPracticeActiveChange: () => renderWorkspaceMode(),
  onHomeModeChange: () => { profileAddons?.syncHomeJdTarget(); renderAsrBadge(); },
});
packOps.subscribe(() => { if (state.modalState === "onboarding" && state.onboardStep === "packs") renderOnboardingPacksStep(); });
practiceStudio.registerStudioPlugin("system_design", createSystemDesignStudioPlugin({ escapeHtml, showToast, clientMachines }));
practiceStudio.registerStudioPlugin("coding", createCodingStudioPlugin({
  escapeHtml, showToast, clientMachines, packOps,
  getAddons: () => state.addons || profileAddons.getAddons(),
  onAddonsUpdated: (addons) => applyAddonsLiveUpdate(addons, null, null, {}),
}));
renderSpeakerToggle();
renderCaptureControls();
connectWS();
checkInitialOnboarding();
