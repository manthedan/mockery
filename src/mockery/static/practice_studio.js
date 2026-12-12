/* AI Mock Practice Studio — Solo AI Interviewer, Local Voice (TTS + Parakeet Mic),
 * Live Coaching Meter (CARL, STAR, or per-format signals), Supportive Debrief, 45-Second Retry Drill,
 * and extensible Studio Slot for System Design & Coding studios.
 */
import {
  createPracticeMicMachine, createPracticeOpMachine,
  createRetryTimerMachine, createWorkspaceSaveMachine, formatApiDetail,
} from "./state_machines.js";
import { jdRoleLabel } from "./profile_addons.js";
import { ASR_SAMPLE_RATE, splitClipForAsr, splitForSpeech } from "./voice_clip.js";

const SOURCE_NOTES = {
  mixed: "Blends curated role-ranked prompts with questions tailored to your locally redacted resume & job listing.",
  bank_only: "Uses only Mockery's curated question banks — ranked by relevance to your target job listing.",
  resume_jd_tailored: "Generates tailored prompts from your locally redacted resume and target job listing.",
};
const SOURCE_NOTE_NOTHING_TO_TAILOR =
  "No resume or job listing yet, so questions come from Mockery's curated bank. Add either under Context to get tailored questions.";
const CUSTOM_QUESTION_VALUE = "__custom__";
const HANDS_FREE_STORAGE_KEY = "mockery_practice_hands_free";
const KEEP_QUESTION_STORAGE_KEY = "mockery_practice_keep_question";
const FRAMEWORK_STORAGE_KEY = "mockery_practice_framework";
const MAX_TAKE_SECONDS = 360, MIN_TAKE_SAMPLES = ASR_SAMPLE_RATE / 10, DEFAULT_TTS_MAX_CHARS = 1600;
const SAVE_STATUS_GRACE_MS = 1600, RETRY_SECONDS = 45;
const DEFAULT_PRACTICE_START_HINT = "Answer out loud. A supportive debrief follows.";
const SPLIT_PCT_MIN = 22, SPLIT_PCT_MAX = 48, SPLIT_PX_MIN = 260, SPLIT_PX_MAX = 560;
const SPLIT_PCT_DEFAULT = { system_design: 30, coding: 34 };

const CUSTOM_QUESTION_PLACEHOLDERS = {
  behavioral: "Type the question you want to practice, such as one a recruiter told you to expect.",
  general: "Type the question you want to practice, such as one a recruiter told you to expect.",
  system_design: "Describe the system to design, with any scale or constraints you want to be held to.",
  coding: "Paste the problem statement, with examples if you have them. You can add your own tests in the studio.",
};
const FORMAT_LABELS = { behavioral: "Behavioral", system_design: "System Design", coding: "Coding", general: "General" };
const CARL_STATE_LABELS = { strong: "Strong", partial: "Partial", missing: "Pending" };
const CARL_STATE_LABELS_FINAL = { strong: "Strong", partial: "Partial", missing: "Missing" };
const CARL_DIMS = ["context", "action", "result", "learning"];
const CARL_RUBRIC = {
  coached: true, named: "CARL", kicker: "Live CARL Meter",
  help: "Context → Action (what you drove) → Result (metric or outcome) → Learning.",
  readyTip: "Think out loud. Set the context, show what you drove, and close with a measurable result and what you learned.",
  dims: { context: ["C", "Context"], action: ["A", "Action"], result: ["R", "Result"], learning: ["L", "Learning"] },
};
const FRAMEWORK_NOTES = {
  carl: "Context → Action → Result → Learning. The live meter and coaching follow it.",
  star: "Situation → Task → Action → Result. The live meter and coaching follow it.",
  none: "No framework and no live meter. Coaching looks at what you said, not the shape you said it in.",
};
const KOKORO_VOICE_LABELS = {
  af_heart: "Heart (US · Warm)", af_bella: "Bella (US · Natural)", af_sarah: "Sarah (US · Clear)",
  am_michael: "Michael (US · Calm)", am_fenrir: "Fenrir (US · Deep)", bf_emma: "Emma (UK · Crisp)", bm_george: "George (UK · Warm)",
};
const PHONON_VOICE_LABELS = {
  Harper: "Harper (US · Clear)", Hadley: "Hadley (US · Warm)", Easton: "Easton (US · Calm)",
  Juniper: "Juniper (US · Bright)", Trevor: "Trevor (US · Steady)", Maeve: "Maeve (US · Expressive)",
  Miles: "Miles (US · Deep)", default: "Default (Offline Built-in)",
};
const VOICE_PREVIEW_TEXT = "Hi! I'm your local interview coach. Ready to walk through your next mock interview?";
const VOICE_PREVIEW_BY_ENGINE = {
  phonon: "Hi! I'm your Phonon interview coach running locally on your Mac. Ready to practice?",
  kokoro: "Hi! I'm your Kokoro interview coach running locally on your Mac. Ready to practice?",
};
const SAVE_PILL_STATES = {
  saving: ["Saving…", "is-saving", true, "Saving workspace changes locally…"],
  dirty: ["Autosaving…", "is-dirty", false, "Changes will autosave momentarily — click to save now"],
  error: ["Save failed · Retry", "is-error", false, "Click to retry saving workspace"],
  saved: ["Saved", "", true, "Workspace synced locally"],
};

const clampNum = (n, lo, hi) => Math.min(hi, Math.max(lo, n));
const splitStorageKey = (fmt) => `mockery_split_pct_${fmt}`;
const quietly = (fn) => { try { return fn(); } catch { return undefined; } };
const readStore = (key, fallback = "") => quietly(() => window.localStorage?.getItem(key)) ?? fallback;
const writeStore = (key, val) => quietly(() => (val === null ? window.localStorage?.removeItem(key) : window.localStorage?.setItem(key, val)));
const stopTracks = (stream) => stream?.getTracks?.().forEach((t) => quietly(() => t.stop()));

async function apiJson(url, opts) {
  const res = await fetch(url, opts);
  const data = res.ok ? await res.json() : await res.json().catch(() => ({}));
  return { res, data };
}
const postJson = (url, body, extra = {}) =>
  apiJson(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), ...extra });

function rubricOf(sess) {
  const raw = sess?.rubric;
  if (!raw || !Array.isArray(raw.signals)) return CARL_RUBRIC;
  const dims = Object.fromEntries(raw.signals.map((s) => [s.slot, [s.letter, s.label]]));
  if (!CARL_DIMS.every((slot) => dims[slot])) return CARL_RUBRIC;
  return {
    coached: raw.coached !== false, named: raw.id === "carl" || raw.id === "star" ? raw.name : "",
    kicker: raw.meter_title, help: raw.summary, readyTip: raw.ready_tip, dims,
  };
}
const carlScore = (signals) => CARL_DIMS.reduce((s, d) => s + (signals?.[d] === "strong" ? 1 : signals?.[d] === "partial" ? 0.5 : 0), 0);
const fmtScore = (score) => (Number.isInteger(score) ? String(score) : score.toFixed(1));
const fmtShortClock = (sec) => { const s = Math.max(0, Math.floor(sec)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };

function fmtRelativeTime(iso) {
  const t = Date.parse(iso || "");
  if (!Number.isFinite(t)) return "";
  const d = Math.max(0, (Date.now() - t) / 1000);
  if (d < 60) return "now";
  if (d < 3600) return `${Math.floor(d / 60)}m ago`;
  if (d < 86400) return `${Math.floor(d / 3600)}h ago`;
  if (d < 86400 * 7) return `${Math.floor(d / 86400)}d ago`;
  return quietly(() => new Date(t).toLocaleDateString(undefined, { month: "short", day: "numeric" })) || "";
}

function downsampleToInt16(floatChunks, inputRate, targetRate = 16000) {
  const totalLen = floatChunks.reduce((n, ch) => n + ch.length, 0);
  if (!totalLen) return new Int16Array(0);
  const merged = new Float32Array(totalLen);
  for (let offset = 0, i = 0; i < floatChunks.length; i++) { merged.set(floatChunks[i], offset); offset += floatChunks[i].length; }
  const ratio = inputRate / targetRate;
  let src = merged;
  if (ratio > 1.05 && merged.length >= 8) {
    const r = clampNum(Math.round(ratio), 1, 6);
    src = new Float32Array(merged.length);
    for (let i = 0; i < merged.length; i++) {
      let acc = 0, wsum = 0;
      for (let j = Math.max(0, i - r), hi = Math.min(merged.length - 1, i + r); j <= hi; j++) {
        const w = r + 1 - Math.abs(j - i);
        acc += merged[j] * w; wsum += w;
      }
      src[i] = wsum > 0 ? acc / wsum : merged[i];
    }
  }
  const outLen = inputRate === targetRate ? src.length : Math.max(1, Math.round(src.length / ratio));
  const out = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio, idx = Math.floor(pos), s0 = src[idx] || 0;
    const val = inputRate === targetRate ? src[i] : s0 + ((src[Math.min(idx + 1, src.length - 1)] || s0) - s0) * (pos - idx);
    const c = clampNum(val, -1, 1);
    out[i] = c < 0 ? c * 0x8000 : c * 0x7fff;
  }
  return out;
}

export function createPracticeStudioController({
  state, el, escapeHtml, showToast, onPracticeActiveChange,
  clientMachines = null, packOps = null, onInstallPack = null, reviewResume = null, isResumeUpdating = null, onHomeModeChange = null,
}) {
  const storedFw = readStore(FRAMEWORK_STORAGE_KEY, "carl");
  const local = {
    homeMode: "copilot", questionSource: "mixed", answerFramework: FRAMEWORK_NOTES[storedFw] ? storedFw : "carl",
    targetLevel: "Senior", session: null, sessionGen: 0, ttsStatus: null, busy: false,
    voiceEnabled: true, selectedVoice: readStore("mockery_tts_voice", ""),
    isSpeaking: false, speakingState: "idle", speakingPreviewEngine: null,
    speakGen: 0, ttsAbort: null, ttsAudioCtx: null, activeStreamSources: [],
    streamDoneTimer: null, activeAudio: null, activeAudioUrl: null,
    pendingOpTimer: null, pendingOpNodes: [], opAbortController: null,
    debriefStartedAt: 0, debriefConfirmTimer: null, debriefConfirmArmed: false, nextQConfirmTimer: null, nextQConfirmArmed: false,
    handsFree: readStore(HANDS_FREE_STORAGE_KEY, "1") !== "0",
    micBlocked: false, listenAfterGen: -1, speechQueue: [], speechOptions: null,
    recordingTarget: null, micTarget: null, lastFailedClip: null,
    recGen: 0, recSamples: 0, recAutoStopping: false, recStream: null, recAudioCtx: null,
    recProcessor: null, recSource: null, recChunks: [], recStartedAt: 0, recTimerHandle: null,
    retrySecondsLeft: RETRY_SECONDS, retryDeadlineMs: 0, retryTimerHandle: null,
    studioPlugins: new Map(), mountedPlugin: null, mountedPluginKey: null,
    workspaceSyncTimer: null, workspaceDirty: false, savePendingSince: 0, saveStatusTimer: null,
    workspaceSaveSeq: 0, workspaceAckSeq: 0, debriefPollTimer: null,
    convCollapsed: false, convSeenTurns: 0, convSessionId: null, convPhase: null,
    levelTouched: false, pickerSeq: 0, myQuestionIds: new Set(), exitForceArmed: false, exitForceTimer: null,
  };

  const micMachine = createPracticeMicMachine(clientMachines);
  const opMachine = createPracticeOpMachine(clientMachines, (next) => {
    local.busy = next !== "idle";
    if (next === "idle") clientMachines?.endOp("practice_op");
    else clientMachines?.beginOp("practice_op", { op: next, sessionId: local.session?.id || null });
  });
  const retryTimerMachine = createRetryTimerMachine(clientMachines);
  const workspaceSaveMachine = createWorkspaceSaveMachine(clientMachines, () => renderWorkspaceSaveStatus());

  const setHidden = (id, hidden) => el(id)?.classList.toggle("hidden", hidden);
  const setText = (id, text) => { const n = el(id); if (n) n.textContent = text; };
  const setVal = (id, v) => { const n = el(id); if (n) n.value = v; };
  const setDisabled = (id, d) => { const n = el(id); if (n) n.disabled = d; };
  const trimVal = (id) => (el(id)?.value || "").trim();
  const isMicBusy = () => micMachine.state === "requesting_mic" || micMachine.state === "transcribing";
  const isCaptureActive = () => Boolean(state.captureState && state.captureState !== "idle");
  const clearTimer = (key, interval = false) => { if (!local[key]) return; (interval ? clearInterval : clearTimeout)(local[key]); local[key] = null; };
  const clearExitForceArm = () => { local.exitForceArmed = false; clearTimer("exitForceTimer"); };
  const getSelectedFormat = () => el("setupTypePills")?.querySelector(".seg-opt.active")?.getAttribute("data-setup-type") || el("typeSelect")?.value || "behavioral";
  const currentQuestionId = () => {
    const qs = local.session?.questions;
    return Array.isArray(qs) && qs.length ? qs[Math.min(local.session.current_question_index || 0, qs.length - 1)]?.id || null : null;
  };
  const renderInline = (text) => escapeHtml(String(text || "")).replace(/`([^`\n]+)`/g, '<code class="inline-code">$1</code>');
  const formatWithNewlines = (text) => renderInline(text).replace(/\n/g, "<br>");

  function renderWorkspaceSaveStatus() {
    const pill = el("practiceWorkspaceSaveStatus");
    if (!pill) return;
    const show = Boolean(local.session && local.mountedPlugin && local.session.phase !== "completed");
    pill.classList.toggle("hidden", !show);
    if (!show) return;
    const st = workspaceSaveMachine.state;
    pill.classList.remove("is-saving", "is-dirty", "is-error");
    if (local.workspaceConflict) {
      pill.textContent = "Conflict · Download both";
      pill.title = "Save a local JSON copy of your edits and the server version for comparison";
      pill.disabled = false;
      pill.classList.add("is-error");
      return;
    }
    if (st === "dirty" || st === "saving") {
      if (!local.savePendingSince) local.savePendingSince = Date.now();
      const waited = Date.now() - local.savePendingSince;
      if (waited < SAVE_STATUS_GRACE_MS) {
        if (!local.saveStatusTimer) local.saveStatusTimer = setTimeout(() => { local.saveStatusTimer = null; renderWorkspaceSaveStatus(); }, SAVE_STATUS_GRACE_MS - waited + 16);
        pill.textContent = "Saved"; pill.disabled = true; pill.title = "Changes save automatically on this Mac";
        return;
      }
    } else { local.savePendingSince = 0; clearTimer("saveStatusTimer"); }
    const [text, cls, disabled, title] = SAVE_PILL_STATES[st] || SAVE_PILL_STATES.saved;
    pill.textContent = text; if (cls) pill.classList.add(cls); pill.disabled = disabled; pill.title = title;
  }

  function resetWorkspaceSaveState() {
    clearTimer("workspaceSyncTimer"); clearTimer("saveStatusTimer"); clearExitForceArm();
    workspaceWrites = Promise.resolve();
    local.workspaceConflict = null;
    local.workspaceDirty = false; local.workspaceSaveSeq = local.workspaceAckSeq = local.savePendingSince = 0;
    workspaceSaveMachine.reset("saved", { event: "session_reset" });
    renderWorkspaceSaveStatus();
  }

  /* ---------------- Home Mode Switching & Voice Controls ---------------- */
  function setHomeMode(mode) {
    const next = mode === "practice" && state.addons?.modules_map?.practice_mode !== false ? "practice" : "copilot";
    local.homeMode = next;
    el("homeModeSwitch")?.querySelectorAll("[data-home-mode]").forEach((btn) => {
      const act = btn.getAttribute("data-home-mode") === next;
      btn.classList.toggle("active", act); btn.setAttribute("aria-selected", act ? "true" : "false");
    });
    const isPractice = next === "practice";
    ["copilotLaunchRows", "copilotLaunchCta", "setupSimulateBtn"].forEach((id) => setHidden(id, isPractice));
    ["practiceLaunchRows", "practiceLaunchCta"].forEach((id) => setHidden(id, !isPractice));
    setText("homeKickerLabel", isPractice ? "Practicing for" : "New interview");
    setText("homeModeCaption", isPractice ? "A solo AI interviewer with supportive coaching" : "Live transcript & probes while you interview someone");
    el("setupLaunchpad")?.setAttribute("data-home-mode", next);
    onHomeModeChange?.(next);
    if (isPractice) refreshQuestionPicker();
  }

  function setTargetLevel(level, { auto = false } = {}) {
    const pills = el("practiceLevelPills"), btn = pills?.querySelector(`[data-practice-level="${CSS.escape(String(level || ""))}"]`);
    if (!btn || (auto && local.levelTouched) || local.targetLevel === level) return false;
    local.targetLevel = level;
    pills.querySelectorAll("[data-practice-level]").forEach((b) => b.classList.toggle("active", b === btn));
    refreshQuestionPicker();
    return true;
  }

  function buildAvailableVoiceGroups(tts = local.ttsStatus) {
    if (!tts) return [];
    const engines = tts.engines || {};
    return [["phonon", "Phonon · Fast", PHONON_VOICE_LABELS], ["kokoro", "Kokoro · Studio", KOKORO_VOICE_LABELS]].flatMap(([eng, label, labels]) => {
      const voices = engines[eng]?.ready && engines[eng].voices?.length ? engines[eng].voices : tts.engine === eng && tts.voices?.length ? tts.voices : [];
      return voices.length ? [{ engine: eng, label, voices: voices.map((v) => ({ value: `${eng}:${v}`, raw: v, label: labels[v] || v })) }] : [];
    });
  }

  function resolveEffectiveVoice() {
    const tts = local.ttsStatus;
    if (!tts) return "";
    const groups = buildAvailableVoiceGroups(tts);
    if (groups.length) {
      const all = groups.flatMap((g) => g.voices), saved = String(local.selectedVoice || "").trim();
      const match = saved && (all.find((o) => o.value === saved) || all.find((o) => o.raw === saved));
      return match ? match.value : (groups.find((g) => g.engine === tts.engine) || groups[0])?.voices[0]?.value || "";
    }
    if (!Array.isArray(tts.voices) || !tts.voices.length) return "";
    return local.selectedVoice && tts.voices.includes(local.selectedVoice) ? local.selectedVoice : tts.default_voice || tts.voices[0] || "";
  }

  function renderVoiceControls() {
    const tts = local.ttsStatus, groups = buildAvailableVoiceGroups(tts), eff = resolveEffectiveVoice();
    const activeEngine = eff.startsWith("phonon:") ? "phonon" : eff.startsWith("kokoro:") ? "kokoro" : tts?.engine || "browser";
    const voiceLbl = el("practiceVoiceLabel");
    if (voiceLbl && tts) { voiceLbl.textContent = "Interviewer reads questions aloud"; voiceLbl.dataset.engine = activeEngine; }

    const upgradeRow = el("practiceKokoroUpgradeRow");
    if (upgradeRow && tts) {
      upgradeRow.classList.toggle("hidden", !Boolean((tts.kokoro_available || tts.phonon_available) && !(tts.neural_installed || tts.kokoro_installed || tts.phonon_installed)));
      const note = upgradeRow.querySelector(".practice-voice-note");
      if (note) note.textContent = activeEngine === "macos_say" ? "Using macOS voice" : "Using browser voice";
      const packs = state.addons?.packs || [];
      for (const [btnId, avail, packId, idleLabel] of [
        ["practiceInstallPhononBtn", tts.phonon_available, "phonon_tts", "Phonon · 62 MB"],
        ["practiceInstallKokoroBtn", tts.kokoro_available, "kokoro_tts", "Kokoro · 183 MB"],
      ]) {
        const btn = el(btnId);
        if (!btn) continue;
        const op = packOps?.get?.(packId) || null, pk = packs.find((p) => p.id === packId);
        const inst = op === "installing" || pk?.state === "installing", busy = inst || op === "uninstalling" || pk?.state === "uninstalling";
        const pct = pk?.progress?.percent;
        btn.classList.toggle("hidden", !avail); btn.disabled = busy; btn.classList.toggle("is-busy", busy);
        btn.textContent = inst ? (typeof pct === "number" && pct > 0 ? `Downloading ${Math.round(pct)}%…` : "Downloading…") : op === "uninstalling" ? "Removing…" : idleLabel;
      }
    }
    const pickerRow = el("practiceVoicePickerRow"), voiceSel = el("practiceVoiceSelect");
    if (pickerRow && tts) {
      pickerRow.classList.toggle("hidden", !groups.length);
      if (groups.length && voiceSel) {
        const sig = groups.map((g) => `${g.engine}:${g.voices.map((v) => v.raw).join(",")}`).join("|");
        if (voiceSel.dataset.voicesSig !== sig) {
          voiceSel.innerHTML = groups.map((g) => `<optgroup label="${escapeHtml(g.label)}">${g.voices.map((o) => `<option value="${escapeHtml(o.value)}">${escapeHtml(o.label)}</option>`).join("")}</optgroup>`).join("");
          voiceSel.dataset.voicesSig = sig;
        }
        if (eff && voiceSel.value !== eff) voiceSel.value = eff;
      }
    }
    setText("practicePreviewVoiceBtn", local.isSpeaking && local.speakingPreviewEngine === "picker" ? "Stop preview" : "Preview voice");
  }

  function applyStatusSnapshot(data) {
    if (data?.tts) local.ttsStatus = data.tts;
    if (data?.addons?.modules_map) {
      const practiceOn = data.addons.modules_map.practice_mode !== false;
      setHidden("homeModeSwitchRow", !practiceOn);
      if (!practiceOn && local.homeMode === "practice") setHomeMode("copilot");
      if (!practiceOn && local.session) exitPracticeToHome();
      else if (local.session) { syncStudioSlot(); local.mountedPlugin?.updateAddons?.(data.addons); }
    } else if (data?.addons) local.mountedPlugin?.updateAddons?.(data.addons);
    renderVoiceControls();
  }

  /* ---------------- Question Picker, My Questions & History ---------------- */
  const canTailorQuestions = () => Boolean(state.profileSummary?.has_resume || state.profileSummary?.active_jd);
  const renderSourceNote = () => setText(
    "practiceSourceDesc",
    local.questionSource !== "bank_only" && !canTailorQuestions() ? SOURCE_NOTE_NOTHING_TO_TAILOR : SOURCE_NOTES[local.questionSource] || SOURCE_NOTES.mixed
  );
  function renderFrameworkRow() {
    setHidden("practiceFrameworkRow", getSelectedFormat() !== "behavioral");
    el("practiceFrameworkPills")?.querySelectorAll("[data-practice-framework]").forEach((btn) => {
      const act = btn.getAttribute("data-practice-framework") === local.answerFramework;
      btn.classList.toggle("active", act); btn.setAttribute("aria-checked", act ? "true" : "false");
    });
    setText("practiceFrameworkDesc", FRAMEWORK_NOTES[local.answerFramework] || FRAMEWORK_NOTES.carl);
  }

  async function refreshQuestionPicker() {
    renderSourceNote(); renderFrameworkRow();
    const picker = el("practiceQuestionPicker");
    if (!picker) return;
    const catParam = `&category=${encodeURIComponent(getSelectedFormat())}`;
    const lvlParam = local.targetLevel ? `&level=${encodeURIComponent(local.targetLevel)}` : "";
    const seq = ++local.pickerSeq;
    try {
      const { res, data } = await apiJson(`/api/banks?match_active_jd=true${catParam}${lvlParam}`);
      if (!res.ok) return;
      let questions = data.questions || [];
      if (!questions.length) { const fb = await apiJson(`/api/banks?match_active_jd=true${catParam}`); if (fb.res.ok) questions = fb.data.questions || []; }
      if (seq !== local.pickerSeq) return;
      const prevVal = picker.value;
      const optionFor = (q) => `<option value="${escapeHtml(q.id)}">${escapeHtml(`${q.title || q.prompt?.slice(0, 60) || q.competency || q.id}${q.difficulty ? ` · ${q.difficulty}` : ""}`)}${q.jd_relevance_score > 0 ? " ★ matches your listing" : ""}</option>`;
      const mine = questions.filter((q) => q.mine);
      const bank = questions.filter((q) => !q.mine).slice(0, 24);
      local.myQuestionIds = new Set(mine.map((q) => q.id));
      const grp = (label, items) => (items.length ? `<optgroup label="${label}">${items.map(optionFor).join("")}</optgroup>` : "");
      const mineHtml = grp("My questions", mine);
      const bankHtml = mine.length ? grp("Question bank", bank) : bank.map(optionFor).join("");
      picker.innerHTML = `<option value="">Auto-select the best match for your job listing</option><option value="${CUSTOM_QUESTION_VALUE}">Write my own question…</option>${mineHtml}${bankHtml}`;
      if ([...picker.options].some((o) => o.value === prevVal)) picker.value = prevVal;
    } catch { /* ignore */ }
    syncCustomQuestionField();
  }

  function syncCustomQuestionField() {
    const field = el("practiceCustomQuestionInput");
    if (!field) return;
    const picked = el("practiceQuestionPicker")?.value || "", isCustom = picked === CUSTOM_QUESTION_VALUE;
    ["practiceCustomQuestionInput", "practiceCustomQuestionTools", "practiceCustomQuestionNote"].forEach((id) => setHidden(id, !isCustom));
    setHidden("practiceMyQuestionRow", !local.myQuestionIds.has(picked));
    field.placeholder = CUSTOM_QUESTION_PLACEHOLDERS[getSelectedFormat()] || CUSTOM_QUESTION_PLACEHOLDERS.behavioral;
  }

  async function saveMyQuestions(category, text, { asList }) {
    try {
      const { res, data } = await postJson("/api/banks/mine", { category, text, as_list: asList });
      if (!res.ok) throw new Error(formatApiDetail(data.detail, "Could not save to My questions"));
      return data;
    } catch (err) { showToast(String(err?.message || "Could not save to My questions."), 3800); return null; }
  }
  const savedQuestionsSummary = (data) => [
    data.added?.length && `Added ${data.added.length} ${data.added.length === 1 ? "question" : "questions"} to My questions.`,
    data.already_saved && `${data.already_saved} already there.`,
    data.removed_details?.length && `Removed first: ${data.removed_details.join(", ")}.`,
  ].filter(Boolean).join(" ");

  async function showSavedQuestion(category, data) {
    await refreshQuestionPicker();
    const picker = el("practiceQuestionPicker"), firstId = data.added?.[0]?.id;
    if (getSelectedFormat() === category && picker?.value === CUSTOM_QUESTION_VALUE && firstId && local.myQuestionIds.has(firstId)) {
      picker.value = firstId; syncCustomQuestionField();
    }
  }

  async function saveQuestionList() {
    const field = el("practiceQuestionListInput"), button = el("practiceSaveQuestionListBtn"), text = (field?.value || "").trim();
    if (!text) { showToast("Paste the questions you want to keep, one per line.", 3000); field?.focus(); return; }
    if (button?.disabled) return;
    const category = getSelectedFormat();
    if (button) button.disabled = true;
    const data = await saveMyQuestions(category, text, { asList: true });
    if (button) button.disabled = false;
    if (!data) return;
    showToast(savedQuestionsSummary(data), 4200);
    if (field.value.trim() === text) { field.value = ""; el("practiceQuestionListDetails")?.removeAttribute("open"); }
    await showSavedQuestion(category, data);
  }
  async function keepStartedQuestion(category, text) {
    const data = await saveMyQuestions(category, text, { asList: false });
    if (!data) return;
    const field = el("practiceCustomQuestionInput");
    if (field && field.value.trim() === text) field.value = "";
    await showSavedQuestion(category, data);
  }
  async function removeMyQuestion() {
    const picker = el("practiceQuestionPicker"), id = picker?.value || "";
    if (!local.myQuestionIds.has(id)) return;
    try {
      const { res, data } = await apiJson(`/api/banks/mine/${encodeURIComponent(getSelectedFormat())}/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (!res.ok) throw new Error(formatApiDetail(data.detail, "Could not remove the question"));
    } catch (err) { return showToast(String(err?.message || "Could not remove the question."), 3800); }
    local.myQuestionIds.delete(id);
    [...picker.options].find((o) => o.value === id)?.remove();
    picker.value = ""; syncCustomQuestionField();
    await refreshQuestionPicker();
    showToast("Removed from My questions.", 2600);
  }

  async function refreshPracticeHistory() {
    const section = el("homePracticeHistorySection"), listEl = el("homePracticeList");
    if (!section || !listEl) return;
    if (state.addons?.modules_map?.practice_mode === false) return section.classList.add("hidden");
    try {
      const { res, data } = await apiJson("/api/practice/sessions");
      if (!res.ok) return;
      const items = data.sessions || [];
      section.classList.toggle("hidden", !items.length);
      if (!items.length) { listEl.innerHTML = ""; return; }
      listEl.innerHTML = items.slice(0, 12).map((s) => {
        const role = s.company ? `${s.role_title} · ${s.company}` : s.role_title;
        const fmtKey = FORMAT_LABELS[s.interview_type] ? s.interview_type : "general";
        const fmt = FORMAT_LABELS[s.interview_type] || s.interview_type || "Practice";
        const theme = String(s.focus_title || "").trim(), title = theme || `${fmt} practice`;
        const qCount = Number(s.question_count || 0), answered = Number(s.answered_count || 0), score = Number.isFinite(s.score) ? Number(s.score) : null;
        const [pillCls, pillText] = s.has_debrief || s.phase === "completed"
          ? ["is-done", score !== null ? `${fmtScore(score)} / 4` : "Debriefed"]
          : s.phase === "awaiting_debrief" || s.phase === "debriefing"
            ? ["is-ready", "Ready to debrief"]
            : ["is-progress", qCount > 1 ? `Q${Math.min(answered + 1, qCount)} of ${qCount}` : "In progress"];
        const moreHtml = theme && qCount > 1 ? `<span class="ph-more">${escapeHtml(` +${qCount - 1}`)}</span>` : "";
        return `<button type="button" class="home-item practice-history-item" data-open-practice="${escapeHtml(s.id)}" title="${escapeHtml(`${title} — ${role}`)}">
          <span class="home-item-top"><span class="home-item-title">${escapeHtml(title)}${moreHtml}</span><span class="session-time">${escapeHtml(fmtRelativeTime(s.created_at_iso))}</span></span>
          <span class="home-item-meta ph-meta"><span class="ph-badge ph-badge-${escapeHtml(fmtKey)}">${escapeHtml(fmt)}</span><span class="ph-pill ${pillCls}">${escapeHtml(pillText)}</span><span class="session-meta-main">${escapeHtml(`${role} · ${s.target_level || "Senior"}`)}</span></span>
        </button>`;
      }).join("");
    } catch { /* ignore */ }
  }

  /* ---------------- Local Voice Playback & Instant Barge-In ---------------- */
  function setSpeakingUI(mode, previewTag = null) {
    const stateMode = mode === "preparing" ? "preparing" : mode === true || mode === "speaking" ? "speaking" : "idle";
    const active = stateMode !== "idle";
    local.speakingState = stateMode; local.isSpeaking = active; local.speakingPreviewEngine = active ? previewTag : null;
    const bargeBtn = el("practiceBargeInBtn");
    if (bargeBtn) { bargeBtn.classList.toggle("hidden", !active); bargeBtn.classList.toggle("is-preparing", stateMode === "preparing"); }
    setText("practiceBargeInLabel", stateMode === "preparing" ? "Preparing voice…" : "Stop speaking");
    for (const [id, tag, idleLabel] of [
      ["practicePreviewVoiceBtn", "picker", "Preview voice"],
      ["onboardPhononPreviewBtn", "phonon", "Preview Phonon"],
      ["onboardKokoroPreviewBtn", "kokoro", "Preview Kokoro"],
    ]) {
      const btn = el(id);
      if (!btn) continue;
      const isThis = active && local.speakingPreviewEngine === tag;
      btn.classList.toggle("is-loading", isThis && stateMode === "preparing");
      btn.textContent = isThis ? (stateMode === "preparing" ? "Loading voice…" : "Stop preview") : idleLabel;
    }
  }

  async function getTtsAudioContext() {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;
    if (!local.ttsAudioCtx || local.ttsAudioCtx.state === "closed") local.ttsAudioCtx = quietly(() => new AudioCtx()) || null;
    if (local.ttsAudioCtx?.state === "suspended") try { await local.ttsAudioCtx.resume(); } catch { /* autoplay */ }
    return local.ttsAudioCtx;
  }

  function releasePlayback() {
    clearTimer("streamDoneTimer");
    quietly(() => local.ttsAbort?.abort()); local.ttsAbort = null;
    for (const src of local.activeStreamSources.splice(0)) quietly(() => { src.onended = null; src.stop(); src.disconnect(); });
    if (local.activeAudio) { quietly(() => { local.activeAudio.pause(); local.activeAudio.src = ""; }); local.activeAudio = null; }
    if (local.activeAudioUrl) { quietly(() => URL.revokeObjectURL(local.activeAudioUrl)); local.activeAudioUrl = null; }
    quietly(() => window.speechSynthesis?.cancel());
  }
  function stopSpeaking() { local.speakGen += 1; local.speechQueue = []; releasePlayback(); setSpeakingUI(false, null); }
  function finishSpeaking(myGen) {
    if (myGen !== local.speakGen) return;
    if (local.speechQueue.length) { releasePlayback(); speakNextPiece(myGen); return; }
    const handFloorToMic = local.listenAfterGen === myGen;
    stopSpeaking();
    if (handFloorToMic) autoListen();
  }
  const autoListenWelcome = () =>
    Boolean(local.handsFree && !local.micBlocked && !local.mountedPluginKey && local.session?.phase === "active" &&
      opMachine.state === "idle" && !document.hidden && !(state.modalState && state.modalState !== "none"));
  function autoListen() {
    const micBtn = el("practiceMicBtn");
    if (autoListenWelcome() && micMachine.state === "idle" && micBtn && !micBtn.disabled) toggleMicRecording("answer", { auto: true });
  }

  async function tryStreamSpeak(payload, myGen, ctrl) {
    if (!(window.AudioContext || window.webkitAudioContext) || typeof ReadableStream === "undefined") return false;
    const res = await fetch("/api/tts/stream", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload), signal: ctrl?.signal });
    if (myGen !== local.speakGen) { quietly(() => res.body?.cancel()); return true; }
    if (!res.ok || !res.body) return false;
    const sampleRate = parseInt(res.headers.get("X-TTS-Sample-Rate") || "24000", 10) || 24000;
    const ctx = await getTtsAudioContext();
    if (!ctx || myGen !== local.speakGen) { quietly(() => res.body.cancel()); return myGen !== local.speakGen; }

    const reader = res.body.getReader();
    let carryByte = null, nextStartTime = 0, scheduledCount = 0;
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (myGen !== local.speakGen) { reader.cancel().catch(() => {}); return true; }
        if (done) break;
        if (!value?.byteLength) continue;
        let chunk = value;
        if (carryByte !== null) {
          const merged = new Uint8Array(1 + value.byteLength);
          merged[0] = carryByte; merged.set(value, 1); chunk = merged; carryByte = null;
        }
        if (chunk.byteLength & 1) { carryByte = chunk[chunk.byteLength - 1]; chunk = chunk.subarray(0, chunk.byteLength - 1); }
        const numSamples = chunk.byteLength >> 1;
        if (!numSamples) continue;
        const floats = new Float32Array(numSamples), dv = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
        for (let i = 0; i < numSamples; i++) floats[i] = dv.getInt16(i * 2, true) / 32768.0;
        const audioBuf = ctx.createBuffer(1, numSamples, sampleRate);
        audioBuf.copyToChannel(floats, 0);
        const src = ctx.createBufferSource();
        src.buffer = audioBuf; src.connect(ctx.destination);
        if (ctx.state === "suspended") try { await ctx.resume(); } catch { /* ignore */ }
        if (myGen !== local.speakGen) { reader.cancel().catch(() => {}); return true; }
        const startAt = Math.max(ctx.currentTime + 0.015, nextStartTime);
        nextStartTime = startAt + audioBuf.duration;
        local.activeStreamSources.push(src);
        src.onended = () => { const i = local.activeStreamSources.indexOf(src); if (i >= 0) local.activeStreamSources.splice(i, 1); quietly(() => src.disconnect()); };
        src.start(startAt);
        if (++scheduledCount === 1 && myGen === local.speakGen) setSpeakingUI("speaking", local.speakingPreviewEngine);
      }
    } finally { if (local.ttsAbort === ctrl) local.ttsAbort = null; }
    if (myGen !== local.speakGen) return true;
    if (!scheduledCount) return false;
    local.streamDoneTimer = window.setTimeout(() => finishSpeaking(myGen), Math.max(0, Math.ceil((nextStartTime - ctx.currentTime) * 1000)) + 40);
    return true;
  }

  async function speakText(text, { force = false, voice = null, engine = null, previewTag = null, thenListen = false } = {}) {
    const clean = String(text || "").trim();
    if (!clean || (!local.voiceEnabled && !force)) return;
    stopSpeaking();
    const myGen = local.speakGen;
    local.listenAfterGen = thenListen ? myGen : -1;
    local.speechQueue = splitForSpeech(clean, Math.floor((Number(local.ttsStatus?.max_chars) || DEFAULT_TTS_MAX_CHARS) / 2));
    local.speechOptions = { voice, engine, previewTag };
    setSpeakingUI("preparing", previewTag);
    await speakNextPiece(myGen);
  }

  async function speakNextPiece(myGen) {
    const piece = local.speechQueue.shift();
    if (!piece || myGen !== local.speakGen) return;
    const { voice, engine } = local.speechOptions;
    const payload = { text: piece, rate: 1.0 };
    if (engine) { payload.engine = engine; if (voice) payload.voice = voice; }
    else { const v = voice || resolveEffectiveVoice(); if (v) payload.voice = v; }
    const runStage = async (fn) => {
      const ctrl = (local.ttsAbort = typeof AbortController !== "undefined" ? new AbortController() : null);
      try { return (await fn(ctrl)) || myGen !== local.speakGen; }
      catch (err) { if (local.ttsAbort === ctrl) local.ttsAbort = null; return err?.name === "AbortError" || myGen !== local.speakGen; }
    };
    // 1. Streaming PCM16 via Web Audio API; 2. Buffered WAV fallback; 3. Local-only SpeechSynthesis.
    if (await runStage((ctrl) => tryStreamSpeak(payload, myGen, ctrl))) return;
    if (await runStage(async (ctrl) => {
      const res = await fetch("/api/tts/speak", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload), signal: ctrl?.signal });
      if (myGen !== local.speakGen) return true;
      if (local.ttsAbort === ctrl) local.ttsAbort = null;
      if (!res.ok) return false;
      const blob = await res.blob();
      if (myGen !== local.speakGen) return true;
      const url = URL.createObjectURL(blob), audio = new Audio(url);
      local.activeAudio = audio; local.activeAudioUrl = url;
      audio.onended = () => { if (local.activeAudio === audio) finishSpeaking(myGen); };
      audio.onerror = () => { if (local.activeAudio === audio && myGen === local.speakGen) stopSpeaking(); };
      setSpeakingUI("speaking", local.speakingPreviewEngine);
      await audio.play();
      return true;
    })) return;
    if (myGen !== local.speakGen) return;
    const spoke = window.speechSynthesis && quietly(() => {
      const voices = window.speechSynthesis.getVoices?.() || [];
      const localVoice = voices.find((v) => v.localService === true && /^en\b/i.test(v.lang || "")) || voices.find((v) => v.localService === true);
      if (!localVoice) return false;
      const utt = Object.assign(new SpeechSynthesisUtterance(piece), {
        voice: localVoice, rate: 1.02, onend: () => finishSpeaking(myGen), onerror: () => { if (myGen === local.speakGen) stopSpeaking(); },
      });
      setSpeakingUI("speaking", local.speakingPreviewEngine);
      window.speechSynthesis.speak(utt);
      return true;
    });
    if (!spoke) stopSpeaking();
  }

  /* ---------------- Local Mic Capture -> Parakeet ASR ---------------- */
  const micEls = (target) => (target === "retry"
    ? { btn: el("practiceRetryMicBtn"), lbl: el("practiceRetryMicLabel"), status: el("practiceRetryMicStatus"), discard: el("practiceRetryDiscardBtn"), input: el("practiceRetryInput") }
    : { btn: el("practiceMicBtn"), lbl: el("practiceMicLabel"), status: el("practiceMicStatus"), discard: el("practiceDiscardTakeBtn"), input: el("practiceAnswerInput") });
  const isDebriefInFlight = () => local.session?.phase === "debriefing" || opMachine.state === "debriefing";

  function updateMicUI(target, phase, note = "") {
    const isRetry = target === "retry", { btn, lbl, status, discard } = micEls(target);
    const lockedByPhase = Boolean(!isRetry && local.session && (local.session.phase === "awaiting_debrief" || isDebriefInFlight()));
    if (btn) {
      btn.classList.toggle("is-recording", phase === "recording");
      btn.classList.toggle("is-transcribing", phase === "transcribing" || phase === "requesting_mic");
      btn.disabled = phase === "transcribing" || phase === "requesting_mic" || lockedByPhase || (phase === "idle" && Boolean(local.busy));
    }
    if (lbl) {
      lbl.textContent = phase === "requesting_mic" ? "Requesting mic…"
        : phase === "recording" ? (!local.handsFree ? "Done speaking" : isRetry ? "Evaluate retry" : "Send answer")
        : phase === "transcribing" ? "Transcribing…" : isRetry ? "Speak retry" : "Speak answer";
    }
    discard?.classList.toggle("hidden", phase !== "recording");
    if (status && note && !lockedByPhase) { status.textContent = note; delete status.dataset.lockNote; }
    if (isRetry) syncRetrySubmit();
  }

  function syncComposerLock() {
    const phase = local.session?.phase || "active", isDebriefing = isDebriefInFlight();
    const locked = isDebriefing || phase === "awaiting_debrief", waiting = Boolean(local.busy) && !locked;
    const composer = el("practiceComposerWrap");
    if (composer) { composer.classList.toggle("is-locked", locked); composer.classList.toggle("is-debriefing", isDebriefing); }
    setDisabled("practiceAnswerInput", locked);
    if (micMachine.state === "idle") { setDisabled("practiceMicBtn", locked || waiting); setDisabled("practiceRetryMicBtn", Boolean(local.busy)); }
    const status = el("practiceMicStatus");
    if (status) {
      if (locked) { status.textContent = "Every question answered — your debrief is ready when you are"; status.dataset.lockNote = "1"; }
      else if (status.dataset.lockNote) {
        delete status.dataset.lockNote;
        if (local.lastFailedClip?.target === "answer") renderMicRetryButton("answer", local.lastFailedClip.error || "Transcription failed");
        else status.textContent = "Transcribed privately on this Mac";
      }
    }
    syncAnswerDock();
  }

  function syncAnswerDock() {
    const canSpeak = local.handsFree && !local.micBlocked && state.asr?.state !== "error";
    for (const [dockId, inputId, sendingOp, target] of [
      ["practiceComposerWrap", "practiceAnswerInput", "submitting_turn", "answer"],
      ["practiceRetryRep", "practiceRetryInput", "submitting_retry", "retry"],
    ]) {
      const hasDraft = opMachine.state !== sendingOp && Boolean(trimVal(inputId));
      const transcriptionFailed = local.lastFailedClip?.target === target;
      el(dockId)?.classList.toggle("is-voice-first", canSpeak && !hasDraft && !transcriptionFailed);
    }
    const modeLabel = local.handsFree ? "Type instead" : "Answer out loud";
    if (el("practiceAnswerModeBtn")) el("practiceAnswerModeBtn").textContent = modeLabel;
    if (el("practiceRetryModeBtn")) el("practiceRetryModeBtn").textContent = modeLabel;
    if (el("practiceHandsFreeCheckbox")) el("practiceHandsFreeCheckbox").checked = local.handsFree;
  }

  function setHandsFree(on) {
    local.handsFree = Boolean(on);
    if (local.handsFree) local.micBlocked = false;
    writeStore(HANDS_FREE_STORAGE_KEY, local.handsFree ? "1" : "0");
    syncAnswerDock();
    if (local.handsFree) return;
    if (micMachine.state === "requesting_mic") {
      const target = local.micTarget || "answer";
      local.recGen += 1; local.micTarget = null;
      micMachine.reset("idle", { event: "mic_request_cancelled" });
      updateMicUI(target, "idle", target === "retry" ? "One focused 45-second rep" : "Type your answer below");
    } else if (micMachine.state === "recording") stopMicAndTranscribe();
  }
  const focusAnswerControl = () => el(el("practiceComposerWrap")?.classList.contains("is-voice-first") ? "practiceMicBtn" : "practiceAnswerInput")?.focus({ preventScroll: true });

  function cleanupMicResources() {
    clearTimer("recTimerHandle", true);
    quietly(() => { local.recProcessor.onaudioprocess = null; local.recProcessor.disconnect(); });
    quietly(() => local.recSource?.disconnect());
    stopTracks(local.recStream);
    quietly(() => local.recAudioCtx?.close());
    Object.assign(local, { recProcessor: null, recSource: null, recStream: null, recAudioCtx: null, recChunks: [], recSamples: 0, recAutoStopping: false });
  }
  function abortMicRecording() {
    local.recGen += 1; local.recordingTarget = local.micTarget = local.lastFailedClip = null;
    micMachine.reset("idle", { event: "abort_mic" });
    cleanupMicResources();
    updateMicUI("answer", "idle", "Transcribed privately on this Mac");
    updateMicUI("retry", "idle", "One focused 45-second rep");
  }
  function renderMicRetryButton(target, errMsg) {
    const { status } = micEls(target);
    if (!status) return;
    status.innerHTML = `${escapeHtml(`Local transcription error: ${errMsg}`)} <button type="button" class="btn-inline-retry" data-retry-asr="${escapeHtml(target)}">Retry transcription</button>`;
    status.querySelector("[data-retry-asr]")?.addEventListener("click", () => retryFailedTranscription());
  }

  async function transcribeInt16Clip(int16, { target, myQuestionId, mySessionGen, myRecGen }) {
    micMachine.transition("transcribing", { event: "start_transcribe" });
    updateMicUI(target, "transcribing", "Transcribing on this Mac…");
    try {
      const pieces = splitClipForAsr(int16), heard = [];
      let inferenceMs = 0;
      for (let i = 0; i < pieces.length; i++) {
        if (pieces.length > 1) updateMicUI(target, "transcribing", `Transcribing on this Mac… part ${i + 1} of ${pieces.length}`);
        const { res, data } = await apiJson("/api/asr/transcribe", { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: pieces[i] });
        if (mySessionGen !== local.sessionGen || myRecGen !== local.recGen) return false;
        if (!res.ok) throw new Error(formatApiDetail(data.detail, "Transcription failed"));
        heard.push(String(data.text || "").trim());
        inferenceMs += Number(data.inference_ms) || 0;
      }
      local.lastFailedClip = null;
      if (target === "answer" && myQuestionId && currentQuestionId() !== myQuestionId) {
        local.micTarget = null;
        micMachine.transition("idle", { event: "transcribe_discarded_question_changed" });
        updateMicUI(target, "idle", "Transcribed privately on this Mac");
        return false;
      }
      const transcript = heard.filter(Boolean).join(" "), { input } = micEls(target);
      if (input && transcript) {
        input.value = input.value.trim() ? `${input.value.trim()} ${transcript}` : transcript;
        if (!local.handsFree) input.focus();
      }
      local.micTarget = null;
      micMachine.transition("idle", { event: "transcribe_done" });
      const ms = inferenceMs ? ` (${Math.round(inferenceMs)} ms local)` : "";
      updateMicUI(target, "idle", !transcript ? "No speech detected — try speaking closer to the mic" : local.handsFree ? `Transcribed locally${ms}` : `Transcribed locally${ms} — edit or press Send`);
      syncAnswerDock();
      return Boolean(transcript);
    } catch (err) {
      if (mySessionGen !== local.sessionGen || myRecGen !== local.recGen) return false;
      local.micTarget = null;
      const errText = String(err.message || err);
      local.lastFailedClip = { target, questionId: myQuestionId, int16, error: errText };
      micMachine.transition("idle", { event: "transcribe_error" });
      syncAnswerDock();
      updateMicUI(target, "idle", `Local transcription error: ${errText}`);
      renderMicRetryButton(target, errText);
      showToast(`${errText} — click Retry transcription to try again.`, 3800);
      return false;
    }
  }

  const deliverSpokenAnswer = (target) => { if (local.handsFree) (target === "retry" ? submitRetry : submitTurn)(); };
  async function retryFailedTranscription() {
    const clip = local.lastFailedClip;
    if (!clip?.int16 || micMachine.state !== "idle" || opMachine.state === "exiting") return;
    local.micTarget = clip.target;
    if (await transcribeInt16Clip(clip.int16, { target: clip.target, myQuestionId: clip.questionId, mySessionGen: local.sessionGen, myRecGen: ++local.recGen })) {
      deliverSpokenAnswer(clip.target);
    }
  }
  async function finishTake() { const target = local.recordingTarget; if (await stopMicAndTranscribe()) deliverSpokenAnswer(target); }
  function discardTake() {
    const target = local.recordingTarget;
    if (!target || micMachine.state !== "recording") return;
    local.recGen += 1; local.recordingTarget = local.micTarget = null;
    cleanupMicResources();
    micMachine.transition("idle", { event: "take_discarded" });
    updateMicUI(target, "idle", "Take discarded — nothing was sent");
    if (target === "retry") resetRetryTimer();
  }

  async function toggleMicRecording(target = "answer", { auto = false } = {}) {
    stopSpeaking();
    if (opMachine.state === "exiting" || isMicBusy()) return;
    if (micMachine.state === "recording" && local.recordingTarget === target) return finishTake();
    if (micMachine.state === "recording" && local.recordingTarget && local.recordingTarget !== target) {
      await stopMicAndTranscribe();
      if (micMachine.state !== "idle") return;
    }
    if (!local.session || opMachine.state === "exiting") return;
    if (!navigator.mediaDevices?.getUserMedia) return showToast("Microphone capture is unavailable in this browser.", 3000);
    if (!micMachine.transition("requesting_mic", { event: "request_mic" })) return;

    local.micTarget = target;
    updateMicUI(target, "requesting_mic", "Requesting microphone access…");
    const myRecGen = ++local.recGen, mySessionGen = local.sessionGen;
    let stream = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
      if (myRecGen !== local.recGen || mySessionGen !== local.sessionGen || !local.session || opMachine.state === "exiting" || (auto && !autoListenWelcome())) {
        stopTracks(stream);
        if (myRecGen === local.recGen) {
          local.micTarget = null;
          micMachine.reset("idle", { event: "mic_aborted_during_exit" });
          updateMicUI(target, "idle", "Transcribed privately on this Mac");
        }
        return;
      }
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const source = ctx.createMediaStreamSource(stream), processor = ctx.createScriptProcessor(4096, 1, 1);
      const maxSamples = Math.round((ctx.sampleRate || 48000) * MAX_TAKE_SECONDS);
      Object.assign(local, { recChunks: [], recSamples: 0, recAutoStopping: false, recStream: stream, recAudioCtx: ctx, recSource: source, recProcessor: processor, recordingTarget: target, recStartedAt: Date.now() });
      micMachine.transition("recording", { event: "mic_granted" });
      processor.onaudioprocess = (ev) => {
        if (myRecGen !== local.recGen || local.recAutoStopping) return;
        const ch = ev.inputBuffer.getChannelData(0), remaining = maxSamples - local.recSamples;
        if (remaining <= 0) { local.recAutoStopping = true; stopMicAndTranscribe(); return; }
        if (ch.length > remaining) {
          local.recChunks.push(new Float32Array(ch.subarray(0, remaining)));
          local.recSamples += remaining; local.recAutoStopping = true;
          showToast(`Reached the ${MAX_TAKE_SECONDS / 60}-minute limit for one take — your words are in the box to review and send.`, 4200);
          stopMicAndTranscribe();
          return;
        }
        local.recChunks.push(new Float32Array(ch)); local.recSamples += ch.length;
      };
      source.connect(processor);
      processor.connect(ctx.destination);
      local.lastFailedClip = null; local.micBlocked = false;
      syncAnswerDock(); updateMicUI(target, "recording", "Listening · 0:00");
      if (target === "retry") startRetryTimerIfIdle();
      local.recTimerHandle = setInterval(() => {
        const elapsed = (Date.now() - local.recStartedAt) / 1000, left = Math.max(0, Math.ceil(MAX_TAKE_SECONDS - elapsed));
        updateMicUI(target, "recording", left <= 30 ? `Listening · ${fmtShortClock(elapsed)} (${left}s left)` : `Listening · ${fmtShortClock(elapsed)}`);
      }, 400);
    } catch (err) {
      stopTracks(stream);
      if (myRecGen === local.recGen) {
        cleanupMicResources();
        local.recordingTarget = local.micTarget = null; local.micBlocked = true;
        micMachine.reset("idle", { event: "mic_denied" });
        updateMicUI(target, "idle", "Microphone unavailable — type your answer below");
        syncAnswerDock();
      }
      showToast(`Microphone access denied: ${err.message || err}`, 3200);
    }
  }

  async function stopMicAndTranscribe() {
    const target = local.recordingTarget;
    if (!target || micMachine.state !== "recording") return false;
    const myRecGen = ++local.recGen, mySessionGen = local.sessionGen, myQuestionId = target === "answer" ? currentQuestionId() : null;
    const sampleRate = local.recAudioCtx?.sampleRate || 48000, chunks = local.recChunks.slice();
    local.recordingTarget = null; cleanupMicResources();
    const int16 = downsampleToInt16(chunks, sampleRate, ASR_SAMPLE_RATE);
    if (int16.length < MIN_TAKE_SAMPLES) {
      local.micTarget = null; micMachine.transition("idle", { event: "clip_too_short" });
      updateMicUI(target, "idle", "Recording was too short — try again or type below.");
      return false;
    }
    return transcribeInt16Clip(int16, { target, myQuestionId, mySessionGen, myRecGen });
  }

  /* ---------------- Studio Slot, Split Handle & Workspace Sync ---------------- */
  const registerStudioPlugin = (type, factory) => { local.studioPlugins.set(type, factory); if (local.session?.config?.interview_type === type) syncStudioSlot(); };
  const readSplitPct = (fmt) => { const n = Number.parseFloat(readStore(splitStorageKey(fmt), "")); return Number.isFinite(n) ? clampNum(n, SPLIT_PCT_MIN, SPLIT_PCT_MAX) : null; };
  const storeSplitPct = (fmt, pct) => writeStore(splitStorageKey(fmt), pct === null ? null : pct.toFixed(1));
  function applySplitPct(fmt, pct) {
    const ws = el("practiceWorkspace");
    if (!ws) return;
    if (pct === null) ws.style.removeProperty("--split-pct"); else ws.style.setProperty("--split-pct", `${pct.toFixed(2)}%`);
    el("practiceSplitHandle")?.setAttribute("aria-valuenow", String(Math.round(pct ?? SPLIT_PCT_DEFAULT[fmt] ?? SPLIT_PCT_DEFAULT.system_design)));
  }
  function setStudioLayout(fmt) {
    const ws = el("practiceWorkspace");
    if (!ws) return;
    const changed = (ws.getAttribute("data-studio") || null) !== (fmt || null);
    if (fmt) ws.setAttribute("data-studio", fmt); else ws.removeAttribute("data-studio");
    if (changed) applySplitPct(fmt || null, fmt ? readSplitPct(fmt) : null);
  }

  function bindSplitHandle() {
    const handle = el("practiceSplitHandle"), ws = el("practiceWorkspace");
    if (!handle || !ws) return;
    let drag = null;
    const mainRect = () => handle.parentElement.getBoundingClientRect();
    const convRight = () => el("practiceActiveView")?.getBoundingClientRect().right ?? mainRect().left;
    const pctForEdge = (edgeX) => {
      const r = mainRect();
      return r.width > 0 ? clampNum((clampNum(edgeX - r.left, SPLIT_PX_MIN, SPLIT_PX_MAX) / r.width) * 100, SPLIT_PCT_MIN, SPLIT_PCT_MAX) : null;
    };
    const endDrag = (ev) => {
      if (!drag || ev.pointerId !== drag.pointerId) return;
      if (drag.pct !== null) storeSplitPct(drag.fmt, drag.pct);
      drag = null; ws.classList.remove("is-split-resizing");
    };
    const resetSplit = () => { const fmt = ws.getAttribute("data-studio"); if (fmt) { storeSplitPct(fmt, null); applySplitPct(fmt, null); } };
    handle.addEventListener("pointerdown", (ev) => {
      const fmt = ws.getAttribute("data-studio");
      if (!fmt || ev.button !== 0) return;
      ev.preventDefault();
      drag = { pointerId: ev.pointerId, fmt, grabOffset: ev.clientX - convRight(), pct: null };
      quietly(() => handle.setPointerCapture(ev.pointerId));
      ws.classList.add("is-split-resizing");
    });
    handle.addEventListener("pointermove", (ev) => {
      if (!drag || ev.pointerId !== drag.pointerId) return;
      const pct = pctForEdge(ev.clientX - drag.grabOffset);
      if (pct !== null) { drag.pct = pct; applySplitPct(drag.fmt, pct); }
    });
    ["pointerup", "pointercancel", "lostpointercapture"].forEach((e) => handle.addEventListener(e, endDrag));
    handle.addEventListener("dblclick", resetSplit);
    handle.addEventListener("keydown", (ev) => {
      const fmt = ws.getAttribute("data-studio");
      if (!fmt) return;
      if (ev.key === "Enter") { ev.preventDefault(); return resetSplit(); }
      if (ev.key !== "ArrowLeft" && ev.key !== "ArrowRight") return;
      ev.preventDefault();
      const r = mainRect(), pct = r.width > 0 ? pctForEdge(convRight() + (ev.key === "ArrowLeft" ? -1 : 1) * (r.width * 0.02)) : null;
      if (pct !== null) { applySplitPct(fmt, pct); storeSplitPct(fmt, pct); }
    });
  }

  function renderConversationToggle() {
    const collapsed = local.convCollapsed, turnCount = local.session?.turns?.length || 0, btn = el("practiceConvToggleBtn");
    el("practiceWorkspace")?.toggleAttribute("data-conv-collapsed", collapsed);
    if (!collapsed) local.convSeenTurns = turnCount;
    if (!btn) return;
    const label = collapsed ? "Show conversation" : "Hide conversation — focus on your workspace";
    btn.setAttribute("aria-pressed", collapsed ? "true" : "false"); btn.setAttribute("aria-label", label); btn.title = label;
    btn.classList.toggle("has-unread", collapsed && turnCount > local.convSeenTurns);
  }
  function setConversationCollapsed(collapsed) {
    const next = Boolean(collapsed);
    if (local.convCollapsed === next) return;
    local.convCollapsed = next; renderConversationToggle();
    const feed = !next && el("practiceFeed");
    if (feed) feed.scrollTop = feed.scrollHeight;
  }
  function syncConversationPanel(sess) {
    const changed = sess.id !== local.convSessionId, wrapping = sess.phase !== local.convPhase && sess.phase !== "active";
    local.convSessionId = sess.id; local.convPhase = sess.phase;
    if (changed) local.convSeenTurns = 0;
    if (local.convCollapsed && (changed || wrapping)) local.convCollapsed = false;
    renderConversationToggle();
  }

  const canPersistWorkspace = () => Boolean(local.session && local.session.phase !== "completed" && local.session.phase !== "debriefing");
  const hasPendingWorkspaceSync = () => Boolean(local.workspaceSyncTimer || local.workspaceDirty || local.workspaceSaveSeq > local.workspaceAckSeq);
  const getActiveWorkspaceContext = () => quietly(() => local.mountedPlugin?.getWorkspaceContext?.()) || null;
  const mirrorWorkspaceContext = (ctx) => { if (local.session && ctx) local.session.workspace_context = { ...(local.session.workspace_context || {}), ...ctx }; };

  function unmountStudioPlugin({ flush = true } = {}) {
    setStudioLayout(null);
    const hadPending = hasPendingWorkspaceSync();
    clearTimer("workspaceSyncTimer");
    const snap = flush && hadPending && local.mountedPlugin && canPersistWorkspace() ? getActiveWorkspaceContext() : null;
    const flushPromise = snap ? pushWorkspaceSnapshot(snap, { keepalive: false }) : Promise.resolve(true);
    quietly(() => local.mountedPlugin?.destroy?.());
    local.mountedPlugin = local.mountedPluginKey = null;
    const slot = el("practiceStudioSlot");
    if (slot) { slot.innerHTML = ""; slot.classList.add("hidden"); }
    renderWorkspaceSaveStatus();
    return flushPromise;
  }

  function downloadWorkspaceConflict() {
    const saved = local.workspaceConflict;
    const comparison = {
      session_id: local.session.id, base_revision: local.session.workspace_revision,
      local: getActiveWorkspaceContext() || local.session.workspace_context,
      saved_revision: saved.workspace_revision, saved: saved.workspace_context,
    };
    const href = URL.createObjectURL(new Blob([JSON.stringify(comparison, null, 2)], { type: "application/json" }));
    const link = Object.assign(document.createElement("a"), { href, download: "mockery-workspace-conflict.json" });
    link.click();
    setTimeout(() => URL.revokeObjectURL(href), 1000);
  }

  let workspaceWrites = Promise.resolve();
  function queueWorkspaceWrite(path, body, opts, seq = null) {
    const sid = local.session.id, gen = local.sessionGen;
    const write = workspaceWrites.then(async () => {
      if (gen !== local.sessionGen || local.session?.id !== sid) throw new Error("Practice session changed.");
      if (seq !== null && seq < local.workspaceSaveSeq && !opts.keepalive) return null;
      const result = await postJson(`/api/practice/${encodeURIComponent(sid)}/${path}`, {
        ...body, expected_workspace_revision: local.session.workspace_revision ?? 0,
      }, opts);
      if (gen !== local.sessionGen || local.session?.id !== sid) return result;
      if (result.data.detail?.code === "workspace_conflict") {
        local.workspaceConflict = result.data.detail;
        local.workspaceDirty = true;
        renderWorkspaceSaveStatus();
      } else if (result.res.ok && body.workspace_context) {
        local.workspaceConflict = null;
        const revision = result.data.session?.workspace_revision ?? result.data.workspace_revision;
        if (revision != null) local.session.workspace_revision = revision;
      }
      return result;
    });
    workspaceWrites = write.catch(() => {});
    return write;
  }

  async function pushWorkspaceSnapshot(contextOverride = null, { keepalive = false } = {}) {
    if (!canPersistWorkspace()) return false;
    clearTimer("workspaceSyncTimer");
    const sid = local.session.id, myGen = local.sessionGen, ctx = contextOverride || getActiveWorkspaceContext();
    if (!ctx) return false;
    const saveSeq = contextOverride || local.workspaceSaveSeq <= local.workspaceAckSeq ? ++local.workspaceSaveSeq : local.workspaceSaveSeq;
    local.workspaceDirty = true;
    workspaceSaveMachine.transition("saving", { event: "workspace_save_start" });
    mirrorWorkspaceContext(ctx);
    try {
      const result = await queueWorkspaceWrite("workspace", { workspace_context: ctx }, { keepalive }, saveSeq);
      if (!result) return false;
      const { res, data } = result;
      if (res.status === 409 && myGen === local.sessionGen) showToast(formatApiDetail(data.detail, "Workspace conflict."), 7000);
      if (!res.ok) {
        if (myGen === local.sessionGen && saveSeq === local.workspaceSaveSeq) workspaceSaveMachine.transition("error", { event: "workspace_save_http_error" });
        return false;
      }
      if (myGen !== local.sessionGen) return true;
      if (saveSeq > local.workspaceAckSeq) local.workspaceAckSeq = saveSeq;
      if (saveSeq === local.workspaceSaveSeq) {
        local.workspaceDirty = false; clearExitForceArm();
        workspaceSaveMachine.transition("saved", { event: "workspace_save_ok" });
        if (local.session?.id === sid && data?.workspace_context) local.session.workspace_context = data.workspace_context;
      } else if (local.workspaceAckSeq < local.workspaceSaveSeq) {
        workspaceSaveMachine.transition("dirty", { event: "workspace_save_superseded" });
      }
      return true;
    } catch {
      if (myGen === local.sessionGen && saveSeq === local.workspaceSaveSeq) workspaceSaveMachine.transition("error", { event: "workspace_save_network_error" });
      return false;
    }
  }

  function scheduleWorkspaceSync() {
    if (!canPersistWorkspace()) return;
    clearExitForceArm(); local.workspaceSaveSeq += 1; local.workspaceDirty = true;
    workspaceSaveMachine.transition("dirty", { event: "workspace_edit" });
    mirrorWorkspaceContext(getActiveWorkspaceContext());
    clearTimer("workspaceSyncTimer");
    local.workspaceSyncTimer = setTimeout(() => { local.workspaceSyncTimer = null; pushWorkspaceSnapshot(); }, 900);
  }

  function syncStudioSlot() {
    if (opMachine.state === "exiting") return;
    const slot = el("practiceStudioSlot");
    if (!slot || !local.session) return unmountStudioPlugin();
    const fmt = local.session.config?.interview_type, mods = state.addons?.modules_map || {};
    const allowed = fmt === "system_design" ? mods.system_design_studio !== false : fmt === "coding" ? mods.coding_studio !== false : false;
    const factory = allowed ? local.studioPlugins.get(fmt) : null;
    if (!factory || !["active", "awaiting_debrief", "debriefing"].includes(local.session.phase)) return unmountStudioPlugin();
    const pluginKey = `${local.session.id}:${fmt}`;
    if (local.mountedPluginKey === pluginKey && local.mountedPlugin) {
      local.mountedPlugin.updateSession?.(local.session);
      slot.classList.remove("hidden"); setStudioLayout(fmt); renderWorkspaceSaveStatus();
      return;
    }
    unmountStudioPlugin();
    slot.classList.remove("hidden"); setStudioLayout(fmt);
    local.mountedPluginKey = pluginKey;
    local.mountedPlugin = factory({
      containerEl: slot, session: local.session,
      onWorkspaceChange: () => { scheduleWorkspaceSync(); renderRoadmapCard(); },
      onAskAiReview: (promptText) => { if (!local.busy && local.session?.phase === "active") submitTurn(promptText); },
    });
    renderWorkspaceSaveStatus();
  }

  const stopDebriefPoll = () => clearTimer("debriefPollTimer");
  function ensureDebriefPoll() {
    if (local.debriefPollTimer || local.session?.phase !== "debriefing") return;
    const sid = local.session.id, myGen = local.sessionGen;
    local.debriefPollTimer = setTimeout(async () => {
      local.debriefPollTimer = null;
      if (myGen !== local.sessionGen || local.session?.id !== sid || local.session.phase !== "debriefing") return;
      try {
        const { res, data } = await apiJson(`/api/practice/sessions/${encodeURIComponent(sid)}`);
        if (myGen !== local.sessionGen || local.session?.id !== sid) return;
        if (res.ok && data.session) { local.session = data.session; renderPracticeSession(); return; }
      } catch { /* retry while debriefing */ }
      if (myGen === local.sessionGen && local.session?.id === sid && local.session.phase === "debriefing") ensureDebriefPoll();
    }, 1200);
  }

  /* ---------------- Session Lifecycle & Pending Indicators ---------------- */
  function setPracticeVisible(active) {
    state.practiceActive = active;
    el("appShell")?.classList.toggle("practice-mode", active);
    setHidden("practiceWorkspace", !active);
    onPracticeActiveChange?.(active);
  }
  function stopSessionMedia() {
    stopDebriefPoll();
    stopSpeaking();
    abortMicRecording();
    stopRetryTimer();
  }
  function clearDraftInputs() {
    setVal("practiceAnswerInput", "");
    setVal("practiceRetryInput", "");
    syncRetrySubmit();
    syncAnswerDock();
  }
  function resetSessionTransientState() {
    local.sessionGen += 1;
    local.debriefStartedAt = 0;
    stopSessionMedia();
    clearPendingOpUI({ force: true });
    resetWorkspaceSaveState();
    clearDraftInputs();
    return local.sessionGen;
  }
  function setButtonLoading(btnId, loading, loadingLabel = null, idleLabel = null) {
    const btn = el(btnId);
    if (!btn) return;
    btn.classList.toggle("is-loading", Boolean(loading)); btn.setAttribute("aria-busy", loading ? "true" : "false");
    if (loading && loadingLabel !== null) btn.textContent = loadingLabel;
    else if (!loading && idleLabel !== null) btn.textContent = idleLabel;
  }
  function setCoachRailThinking(active, toneText = "Analyzing", messageText = "", { quiet = false } = {}) {
    const toneEl = el("practiceCoachTone"), msgEl = el("practiceCoachMessage");
    const card = toneEl?.closest(".practice-coach-card") || msgEl?.closest(".practice-coach-card");
    if (card) { card.classList.toggle("is-thinking", Boolean(active)); card.classList.toggle("is-quiet", Boolean(active && quiet)); }
    const meterCard = el("practiceMeterCard");
    if (meterCard) {
      meterCard.classList.toggle("is-updating", Boolean(active));
      if (active) meterCard.setAttribute("aria-busy", "true"); else meterCard.removeAttribute("aria-busy");
    }
    if (active) { if (toneEl) toneEl.textContent = toneText; if (msgEl && messageText) msgEl.textContent = messageText; }
  }
  function clearPendingOpUI({ force = false } = {}) {
    clearTimer("pendingOpTimer", true);
    local.pendingOpNodes.splice(0).forEach((node) => quietly(() => node.remove()));
    [["practiceSendBtn", "Send"], ["practiceHintBtn", "Hint"], ["practiceNextQBtn", "Next Q"], ["practiceRetrySubmitBtn", "Evaluate retry"]].forEach(([id, lbl]) => setButtonLoading(id, false, null, lbl));
    if (force || local.session?.phase !== "debriefing") { setButtonLoading("practiceDebriefBtn", false, null, "End & Debrief"); setCoachRailThinking(false); }
  }
  function startPendingTimer(onTick, startedAtMs = Date.now()) {
    clearTimer("pendingOpTimer", true);
    const startedAt = Number.isFinite(startedAtMs) && startedAtMs > 0 ? startedAtMs : Date.now();
    const tick = () => onTick(Math.max(0, (Date.now() - startedAt) / 1000));
    tick(); local.pendingOpTimer = window.setInterval(tick, 250);
  }
  const beginOpAbort = () => { quietly(() => local.opAbortController?.abort()); return (local.opAbortController = new AbortController()); };
  function cancelActiveOp() {
    const ctrl = local.opAbortController;
    if (!ctrl) return false;
    local.opAbortController = null; quietly(() => ctrl.abort());
    return true;
  }
  function clearConfirmArms() {
    for (const [timerKey, armedKey, btnId, idleLabel] of [
      ["debriefConfirmTimer", "debriefConfirmArmed", "practiceDebriefBtn", "End & Debrief"],
      ["nextQConfirmTimer", "nextQConfirmArmed", "practiceNextQBtn", "Next Q"],
    ]) {
      clearTimer(timerKey);
      if (local[armedKey]) {
        local[armedKey] = false;
        const btn = el(btnId);
        if (btn && !btn.classList.contains("is-loading")) btn.textContent = idleLabel;
      }
    }
  }
  function armConfirm(timerKey, armedKey, btnId, armText, toastMsg, toastMs) {
    clearConfirmArms(); local[armedKey] = true; setText(btnId, armText);
    local[timerKey] = setTimeout(() => clearConfirmArms(), 5000);
    showToast(toastMsg, toastMs);
  }

  function mountPendingCard(container, className, cardHtml, onTick, startedAtMs = Date.now()) {
    if (!container) return null;
    const card = document.createElement("div");
    card.className = className; card.setAttribute("role", "status"); card.setAttribute("aria-live", "polite");
    card.innerHTML = `${cardHtml}`;
    container.appendChild(card); local.pendingOpNodes.push(card); container.scrollTop = container.scrollHeight;
    const elapsedEl = card.querySelector(".thinking-elapsed");
    startPendingTimer((sec) => {
      if (!card.isConnected) return clearTimer("pendingOpTimer", true);
      if (elapsedEl && sec >= 1.0) { elapsedEl.textContent = `${sec.toFixed(1)}s`; elapsedEl.classList.add("is-visible"); }
      onTick?.(sec, card);
    }, startedAtMs);
    return card;
  }

  function showPendingTurnCard({ container, roleClass = "pturn-interviewer", title = "Interviewer", stages = [], coachRailMsg = "", onCancel = null }) {
    const cancelHtml = onCancel ? `<button type="button" class="btn-inline-cancel" data-cancel-op>Cancel</button>` : "";
    const html = `<div class="pturn-head"><span>${escapeHtml(title)}</span><span class="pturn-head-actions"><span class="thinking-elapsed" aria-hidden="true"></span>${cancelHtml}</span></div>
      <div class="pturn-body"><span class="typing-dots" aria-hidden="true"><span></span><span></span><span></span></span><span class="thinking-stage-text">${escapeHtml(stages[0]?.text || "Thinking…")}</span></div>`;
    const card = mountPendingCard(container, `pturn ${roleClass} is-thinking`, html, (sec, elCard) => {
      const stageEl = elCard.querySelector(".thinking-stage-text");
      if (!stageEl || !stages.length) return;
      let text = stages[0].text;
      for (const st of stages) if (sec >= st.at) text = st.text;
      if (stageEl.textContent !== text) stageEl.textContent = text;
    });
    if (!card) return null;
    if (onCancel) card.querySelector("[data-cancel-op]")?.addEventListener("click", () => onCancel());
    if (coachRailMsg) setCoachRailThinking(true, "Analyzing", coachRailMsg);
    return card;
  }

  function showPendingDebriefCard(container, startedAtMs = Date.now()) {
    if (!container) return null;
    container.querySelectorAll(".debrief-pending-card").forEach((n) => n.remove());
    const steps = ["Reviewing your transcript &amp; workspace", "Scoring your four signals", "Choosing one thing to retry"]
      .map((t, i) => `<li data-step="${i}"${i === 0 ? ' class="is-active"' : ""}><span class="debrief-step-dot"></span><span>${t}</span></li>`)
      .join("");
    const html = `<div class="debrief-pending-head"><span class="debrief-pending-title"><span class="inline-spinner" aria-hidden="true"></span><span>Writing your coaching debrief…</span></span><span class="thinking-elapsed" aria-hidden="true"></span></div>
      <ul class="debrief-pending-steps">${steps}</ul>
      <div class="debrief-skeleton-lines" aria-hidden="true"><div class="debrief-skeleton-line" style="width: 88%"></div><div class="debrief-skeleton-line" style="width: 72%"></div><div class="debrief-skeleton-line" style="width: 54%"></div></div>`;
    const card = mountPendingCard(container, "debrief-pending-card", html, (sec, elCard) => {
      const step = sec >= 5.5 ? 2 : sec >= 2.2 ? 1 : 0;
      elCard.querySelectorAll(".debrief-pending-steps li").forEach((li, i) => {
        li.classList.toggle("is-done", i < step);
        li.classList.toggle("is-active", i === step);
      });
    }, startedAtMs);
    setCoachRailThinking(true, "Debriefing", "Pulling together your strengths, a question-by-question breakdown, and one retry drill…", { quiet: true });
    return card;
  }

  function setBusy(busy) {
    local.busy = busy;
    const phase = local.session?.phase || "active", isDebriefing = phase === "debriefing", locked = phase === "awaiting_debrief" || isDebriefing;
    ["practiceSendBtn", "practiceHintBtn", "practiceNextQBtn"].forEach((id) => setDisabled(id, busy || locked));
    setDisabled("practiceDebriefBtn", busy || isDebriefing);
    syncRetrySubmit(); syncComposerLock();
  }
  const syncRetrySubmit = () =>
    setDisabled("practiceRetrySubmitBtn", Boolean(local.busy) || !(trimVal("practiceRetryInput") || (micMachine.state === "recording" && local.recordingTarget === "retry")));

  async function exitPracticeToHome({ force = false } = {}) {
    if (opMachine.state === "exiting") return false;
    const forceNow = Boolean(force || local.exitForceArmed);
    if (!opMachine.transition("exiting", { event: "exit_practice" })) opMachine.reset("exiting", { event: "exit_practice" });
    setBusy(true);
    setDisabled("practiceMicBtn", true);
    setDisabled("practiceRetryMicBtn", true);
    stopSessionMedia();

    const myGen = local.sessionGen;
    const bailIfSuperseded = () => {
      if (myGen === local.sessionGen) return false;
      if (opMachine.state === "exiting") {
        opMachine.reset("idle", { event: "exit_superseded" });
        setBusy(false);
      }
      return true;
    };
    const needsFlush = Boolean(local.mountedPlugin && canPersistWorkspace() && (hasPendingWorkspaceSync() || workspaceSaveMachine.state === "error"));
    if (needsFlush && !forceNow) {
      let savedOk = false;
      try { savedOk = Boolean(await Promise.race([pushWorkspaceSnapshot(), new Promise((r) => setTimeout(() => r(false), 2000))])); } catch { savedOk = false; }
      if (bailIfSuperseded()) return false;
      if (!savedOk) {
        clearExitForceArm();
        local.exitForceArmed = true;
        local.exitForceTimer = setTimeout(() => { local.exitForceArmed = false; local.exitForceTimer = null; }, 8000);
        opMachine.reset("idle", { event: "exit_blocked_unsaved" });
        setBusy(false);
        renderPracticeSession();
        showToast(local.workspaceConflict
          ? "Download both workspace versions before leaving. Click Home again to discard local edits."
          : "Could not save your latest workspace edits — click Retry Save, or click Home again to leave without saving.", 4500);
        return false;
      }
    }
    if (bailIfSuperseded()) return false;
    // Invalidate in-flight requests before unmounting so nothing remounts after exit.
    cancelActiveOp();
    clearConfirmArms();
    unmountStudioPlugin({ flush: false });
    resetSessionTransientState();
    local.session = null;
    opMachine.reset("idle", { event: "exited_practice" });
    setBusy(false);
    setPracticeVisible(false);
    refreshPracticeHistory();
    return true;
  }

  async function enterPracticeSession({ opState, event, doneEvent, captureBlockMsg, captureCancelMsg, errToastMs, run, onFinally }) {
    if (isCaptureActive()) return showToast(captureBlockMsg, 3200);
    if (opMachine.state !== "idle" || !opMachine.transition(opState, { event })) return;
    const myGen = resetSessionTransientState();
    try {
      const resData = await run(myGen);
      if (!resData || myGen !== local.sessionGen) return;
      if (isCaptureActive()) return showToast(captureCancelMsg, 3200);
      local.session = resData.session;
      if (resData.syncVoiceFromConfig) local.voiceEnabled = Boolean(local.session.config?.voice_enabled ?? true);
      setPracticeVisible(true);
      renderPracticeSession();
      resData.afterRender?.();
    } catch (err) {
      if (myGen === local.sessionGen) showToast(String(err.message || err), errToastMs);
    } finally {
      onFinally?.();
      if (opMachine.state === opState) opMachine.transition("idle", { event: doneEvent });
      if (myGen === local.sessionGen) setBusy(false);
    }
  }

  function startNewPractice() {
    const picked = el("practiceQuestionPicker")?.value || "", isCustom = picked === CUSTOM_QUESTION_VALUE;
    const customQuestion = isCustom ? trimVal("practiceCustomQuestionInput") : "";
    if (isCustom && !customQuestion) {
      showToast("Type the question you want to practice, or pick one from the list.", 3000);
      el("practiceCustomQuestionInput")?.focus();
      return;
    }
    const preview = state.reviewedResume, latest = state.profileSummary?.resume_version;
    if (local.questionSource !== "bank_only" && isResumeUpdating?.()) {
      return showToast("Wait for the resume preview to finish updating.", 3500);
    }
    if (local.questionSource !== "bank_only" && state.profileSummary?.has_resume &&
        (!preview || preview.doc_id !== latest?.doc_id || preview.revision !== latest?.revision)) {
      reviewResume?.();
      return showToast("Review the redacted resume, then start your practice session.", 5000);
    }
    const btn = el("practiceStartBtn"), hintEl = el("practiceStartHint");
    return enterPracticeSession({
      opState: "starting", event: "start_practice", doneEvent: "start_practice_done",
      captureBlockMsg: "Stop live Copilot capture before starting an AI mock interview.",
      captureCancelMsg: "Live Copilot recording started — cancelled entering Practice Mode.",
      errToastMs: 3500,
      async run() {
        if (btn) { btn.disabled = true; btn.classList.add("is-loading"); btn.setAttribute("aria-busy", "true"); }
        setText("practiceStartBtnLabel", "Preparing your interview…");
        hintEl?.classList.add("is-loading");
        const typedRole = trimVal("setupRoleInput"), activeJd = state.profileSummary?.active_jd;
        const roleTitle = activeJd?.title && activeJd.company && typedRole === jdRoleLabel(activeJd) ? activeJd.title : typedRole;
        const fmt = getSelectedFormat(), keepQuestion = isCustom && Boolean(el("practiceKeepQuestionCheckbox")?.checked);
        local.voiceEnabled = Boolean(el("practiceVoiceCheckbox")?.checked ?? true);
        const isTailored = local.questionSource !== "bank_only" && canTailorQuestions();
        startPendingTimer((sec) => {
          if (!hintEl) return;
          const suffix = sec >= 1.5 ? ` (${sec.toFixed(1)}s)` : "";
          hintEl.textContent = sec >= 6.0 ? `Still working — waiting on model response to open your session…${suffix}`
            : sec >= 2.2 && isTailored ? `Tailoring interview questions to your redacted resume & job listing…${suffix}`
            : `Selecting prompts and warming up your AI interviewer…${suffix}`;
        });
        const { res, data } = await postJson("/api/practice/start", {
          resume_doc_id: preview?.doc_id, resume_revision: preview?.revision,
          role_title: roleTitle, interview_type: fmt, question_source: local.questionSource,
          answer_framework: fmt === "behavioral" ? local.answerFramework : "carl",
          target_level: local.targetLevel, coach_style: "supportive",
          live_coach_nudges: Boolean(el("practiceNudgesCheckbox")?.checked ?? true),
          voice_enabled: local.voiceEnabled, question_count: fmt === "system_design" || fmt === "coding" ? 1 : 4,
          selected_question_id: isCustom ? null : picked || null, custom_question: customQuestion,
        });
        if (res.status === 409) await reviewResume?.();
        if (!res.ok) throw new Error(formatApiDetail(data.detail, "Could not start practice session"));
        return {
          session: data.session,
          afterRender: () => {
            if (data.removed_details?.length) showToast(`Removed from your question before it was sent: ${data.removed_details.join(", ")}.`, 4200);
            if (keepQuestion) keepStartedQuestion(fmt, customQuestion);
            if (data.opening_turn?.text && local.voiceEnabled) speakText(data.opening_turn.text, { thenListen: true });
          },
        };
      },
      onFinally() {
        clearPendingOpUI();
        if (btn) { btn.disabled = false; btn.classList.remove("is-loading"); btn.setAttribute("aria-busy", "false"); }
        setText("practiceStartBtnLabel", "Start AI mock interview");
        if (hintEl) { hintEl.classList.remove("is-loading"); hintEl.textContent = DEFAULT_PRACTICE_START_HINT; }
      },
    });
  }

  const openPracticeSession = (sessionId) => enterPracticeSession({
    opState: "opening", event: "open_practice", doneEvent: "open_practice_done",
    captureBlockMsg: "Stop live Copilot capture before opening a Practice session.",
    captureCancelMsg: "Live Copilot recording started — cancelled opening Practice session.",
    errToastMs: 3200,
    async run() {
      const { res, data } = await apiJson(`/api/practice/sessions/${encodeURIComponent(sessionId)}`);
      if (!res.ok) throw new Error(formatApiDetail(data.detail, "Could not load practice session"));
      return { session: data.session, syncVoiceFromConfig: true };
    },
  });

  async function postPractice(path, body, fallbackErr, signal = null) {
    const { res, data } = await queueWorkspaceWrite(path, body, signal ? { signal } : {});
    if (!res.ok) throw new Error(formatApiDetail(data.detail, fallbackErr));
    return data;
  }

  async function runSessionOp({ opState, event, doneEvent, activeOnly = false, blockOnMic = false, clearArms = true, run, onError, onFinally }) {
    if (!local.session || opMachine.state !== "idle" || (activeOnly && local.session.phase !== "active")) return;
    if (blockOnMic && isMicBusy()) return showToast("Finishing voice capture — try again in a moment.", 2000);
    if (clearArms) clearConfirmArms();
    const myGen = local.sessionGen;
    if (!opMachine.transition(opState, { event })) return;
    setBusy(true);
    let opCtrl = null;
    const isAlive = () => myGen === local.sessionGen && opMachine.state !== "exiting";
    try {
      await run({ isAlive, startAbort: () => (opCtrl = beginOpAbort()) });
    } catch (err) {
      if (isAlive()) await onError?.(err, { isAlive });
    } finally {
      if (opCtrl && local.opAbortController === opCtrl) local.opAbortController = null;
      if (onFinally) onFinally({ isAlive }); else clearPendingOpUI();
      if (opMachine.state === opState) opMachine.transition("idle", { event: doneEvent });
      if (isAlive()) { setBusy(false); if (opState === "submitting_turn") focusAnswerControl(); }
    }
  }

  function submitTurn(explicitText = null) {
    let clearedDraft = false, submittedText = "";
    const prevTurnCount = local.session?.turns?.length || 0;
    return runSessionOp({
      opState: "submitting_turn", event: "submit_turn", doneEvent: "submit_turn_done", activeOnly: true, blockOnMic: true,
      async run({ isAlive, startAbort }) {
        if (micMachine.state === "recording" && local.recordingTarget === "answer") { await stopMicAndTranscribe(); if (!isAlive() || !local.session) return; }
        stopSpeaking();
        const inputEl = el("practiceAnswerInput"), text = (explicitText !== null ? String(explicitText) : inputEl?.value || "").trim();
        if (!text) return;
        submittedText = text;
        if (explicitText === null && inputEl) { inputEl.value = ""; clearedDraft = true; }
        setButtonLoading("practiceSendBtn", true, "Thinking…");
        const opCtrl = startAbort(), feed = el("practiceFeed");
        if (feed) {
          const pendingEl = document.createElement("div");
          pendingEl.className = "pturn pturn-candidate";
          pendingEl.innerHTML = `<div class="pturn-head">You</div><div class="pturn-body">${formatWithNewlines(text)}</div>`;
          feed.appendChild(pendingEl);
          showPendingTurnCard({
            container: feed, roleClass: "pturn-interviewer", title: "Interviewer", onCancel: cancelActiveOp,
            coachRailMsg: "Reading your answer for its strongest signals…",
            stages: [
              { at: 0, text: "Reviewing your answer…" },
              { at: 2.2, text: "Weighing your answer and shaping a follow-up…" },
              { at: 6.5, text: "Still thinking — waiting on model response…" },
            ],
          });
        }
        const data = await postPractice("turn", { text, workspace_context: getActiveWorkspaceContext(), expected_question_id: currentQuestionId() }, "Turn failed", opCtrl.signal);
        if (!isAlive()) return;
        clearedDraft = false; local.session = data.session; renderPracticeSession();
        if (data.interviewer_turn?.text && local.voiceEnabled) speakText(data.interviewer_turn.text, { thenListen: true });
        if (data.interviewer_turn?.fallback_reason) showToast(`Built-in reply: ${data.interviewer_turn.fallback_reason}`, 6000);
      },
      async onError(err, { isAlive }) {
        let committed = false;
        if (err?.name === "AbortError" && local.session?.id) {
          try {
            const { res, data } = await apiJson(`/api/practice/sessions/${encodeURIComponent(local.session.id)}`);
            if (!isAlive()) return;
            if (res.ok && data?.session?.turns?.length > prevTurnCount) { local.session = data.session; committed = true; }
          } catch { /* restore draft */ }
        }
        if (!isAlive()) return;
        const inputEl = el("practiceAnswerInput");
        if (!committed && clearedDraft && submittedText && inputEl && !inputEl.value.trim()) inputEl.value = submittedText;
        showToast(committed ? "Your answer had already been submitted — synced with latest reply." : err?.name === "AbortError" ? "Cancelled — your answer is still in the box." : `${err.message || err} — your answer was kept in the box.`, 3600);
        renderPracticeSession();
      },
    });
  }

  const requestHint = () => runSessionOp({
    opState: "requesting_hint", event: "request_hint", doneEvent: "request_hint_done", activeOnly: true,
    async run({ isAlive, startAbort }) {
      stopSpeaking(); setButtonLoading("practiceHintBtn", true, "Hint…");
      const opCtrl = startAbort();
      showPendingTurnCard({
        container: el("practiceFeed"), roleClass: "pturn-coach", title: "Supportive Coach", onCancel: cancelActiveOp,
        coachRailMsg: "Finding the most helpful nudge for where you are…",
        stages: [
          { at: 0, text: "Crafting a gentle hint without giving it away…" },
          { at: 2.5, text: "Checking your progress & workspace context…" },
          { at: 6.5, text: "Still thinking — waiting on model response…" },
        ],
      });
      const data = await postPractice("hint", { workspace_context: getActiveWorkspaceContext() }, "Could not get hint", opCtrl.signal);
      if (!isAlive()) return;
      local.session = data.session; renderPracticeSession();
    },
    onError(err) { showToast(err?.name === "AbortError" ? "Hint request cancelled." : String(err.message || err), 3000); renderPracticeSession(); },
  });

  function advanceNextQuestion() {
    if (!local.session || opMachine.state !== "idle" || local.session.phase !== "active") return;
    if (isMicBusy()) return showToast("Finishing voice capture — try again in a moment.", 2000);
    if ((micMachine.state === "recording" || Boolean(trimVal("practiceAnswerInput"))) && !local.nextQConfirmArmed) {
      return armConfirm("nextQConfirmTimer", "nextQConfirmArmed", "practiceNextQBtn", "Skip draft?",
        "You have an unsent answer — send it first, or click Next Q again to skip it.", 3800);
    }
    return runSessionOp({
      opState: "advancing", event: "advance_question", doneEvent: "advance_question_done", activeOnly: true,
      async run({ isAlive, startAbort }) {
        stopSpeaking(); abortMicRecording(); setButtonLoading("practiceNextQBtn", true, "Loading…");
        const opCtrl = startAbort();
        showPendingTurnCard({
          container: el("practiceFeed"), roleClass: "pturn-interviewer", title: "Interviewer", onCancel: cancelActiveOp,
          stages: [
            { at: 0, text: "Preparing the next question…" },
            { at: 2.5, text: "Tailoring the transition from your last answer…" },
            { at: 6.5, text: "Still thinking — waiting on model response…" },
          ],
        });
        const data = await postPractice("next", { expected_question_id: currentQuestionId() }, "Could not advance question", opCtrl.signal);
        if (!isAlive()) return;
        setVal("practiceAnswerInput", ""); local.session = data.session; renderPracticeSession();
        if (!data.has_more) showToast("All questions complete — click End & Debrief when you are ready.", 3400);
        else if (data.interviewer_turn?.text && local.voiceEnabled) speakText(data.interviewer_turn.text, { thenListen: true });
      },
      onError(err) { showToast(err?.name === "AbortError" ? "Cancelled." : String(err.message || err), 3000); renderPracticeSession(); },
    });
  }

  function runDebrief() {
    if (!local.session || opMachine.state !== "idle" || ["debriefing", "completed"].includes(local.session.phase)) return;
    if (isMicBusy()) return showToast("Finishing voice capture — try again in a moment.", 2000);
    const qTotal = local.session.questions?.length || 0, qIdx = Number(local.session.current_question_index || 0);
    if (local.session.phase === "active" && qTotal > 0 && qIdx < qTotal - 1 && !local.debriefConfirmArmed) {
      const left = qTotal - 1 - qIdx;
      return armConfirm("debriefConfirmTimer", "debriefConfirmArmed", "practiceDebriefBtn", "Confirm End?",
        `${left} question${left === 1 ? "" : "s"} remaining — click End & Debrief again to finish and grade now.`, 4000);
    }
    return runSessionOp({
      opState: "debriefing", event: "run_debrief", doneEvent: "run_debrief_done",
      async run({ isAlive }) {
        stopSpeaking(); local.debriefStartedAt = Date.now();
        setConversationCollapsed(false);
        showPendingDebriefCard(el("practiceFeed"), local.debriefStartedAt);
        if (micMachine.state === "recording" && local.recordingTarget) {
          const ok = await stopMicAndTranscribe();
          if (!isAlive() || !local.session) return;
          if (!ok) {
            return showToast(local.lastFailedClip
              ? "Your last spoken answer could not be transcribed yet — click Retry transcription or type below before ending."
              : "That recording was too short — speak or type your final answer, or click End & Debrief again.", 4200);
          }
        }
        if (local.mountedPlugin) {
          const savedOk = await pushWorkspaceSnapshot();
          if (!isAlive() || !local.session) return;
          if (!savedOk && (local.workspaceDirty || workspaceSaveMachine.state === "error")) {
            return showToast("Could not save your latest workspace edits — retry saving before generating the debrief.", 4000);
          }
        }
        const unsentDraft = local.session.phase === "active" ? trimVal("practiceAnswerInput") : "";
        const payload = unsentDraft ? { final_answer: unsentDraft, expected_question_id: currentQuestionId(), workspace_context: getActiveWorkspaceContext() } : {};
        const data = await postPractice("debrief", payload, "Could not generate debrief");
        if (!isAlive()) return;
        if (unsentDraft) setVal("practiceAnswerInput", "");
        local.session = data.session; renderPracticeSession(); refreshPracticeHistory();
      },
      onError(err) { showToast(String(err.message || err), 3400); renderPracticeSession(); },
      onFinally() { if (local.session?.phase !== "debriefing") clearPendingOpUI(); },
    });
  }

  /* ---------------- 45-Second Retry Weak Part Drill ---------------- */
  function stopRetryTimer({ nextState = "idle" } = {}) {
    clearTimer("retryTimerHandle", true); local.retryDeadlineMs = 0;
    if (retryTimerMachine.state !== nextState && !retryTimerMachine.transition(nextState, { event: `retry_timer_${nextState}` })) {
      retryTimerMachine.reset(nextState, { event: `retry_timer_${nextState}` });
    }
  }
  function paintRetryTimer(remSec, { running = false } = {}) {
    const clock = el("practiceRetryClock"), ring = el("practiceRetryRing"), card = el("practiceRetryCard"), warn = running && remSec <= 10;
    if (clock) { clock.textContent = fmtShortClock(remSec); clock.classList.toggle("is-warn", warn); }
    if (ring) {
      const exact = running && local.retryDeadlineMs ? Math.max(0, (local.retryDeadlineMs - Date.now()) / 1000) : remSec;
      ring.style.setProperty("--p", String(clampNum((exact / RETRY_SECONDS) * 100, 0, 100)));
      ring.classList.toggle("is-warn", warn);
    }
    if (card) { card.classList.toggle("is-timing", running); card.classList.toggle("is-warn", warn); }
  }
  function resetRetryTimer() { stopRetryTimer({ nextState: "idle" }); local.retrySecondsLeft = RETRY_SECONDS; paintRetryTimer(RETRY_SECONDS); setText("practiceRetryTimerBtn", "Start timer"); }
  const startRetryTimerIfIdle = () => { if (!["running", "warning"].includes(retryTimerMachine.state) && local.session?.phase === "completed") toggleRetryTimer(); };

  function toggleRetryTimer() {
    if (["running", "warning"].includes(retryTimerMachine.state)) return resetRetryTimer();
    if (!retryTimerMachine.transition("running", { event: "start_retry_timer" })) retryTimerMachine.reset("running", { event: "start_retry_timer" });
    local.retrySecondsLeft = RETRY_SECONDS; local.retryDeadlineMs = Date.now() + RETRY_SECONDS * 1000;
    paintRetryTimer(RETRY_SECONDS, { running: true }); setText("practiceRetryTimerBtn", "Reset");
    local.retryTimerHandle = setInterval(() => {
      const remSec = Math.max(0, Math.ceil((local.retryDeadlineMs - Date.now()) / 1000));
      local.retrySecondsLeft = remSec; paintRetryTimer(remSec, { running: true });
      if (remSec <= 10 && remSec > 0 && retryTimerMachine.state === "running") retryTimerMachine.transition("warning", { event: "retry_timer_warning" });
      if (remSec <= 0) {
        stopRetryTimer({ nextState: "expired" }); paintRetryTimer(0); setText("practiceRetryTimerBtn", "Restart");
        if (micMachine.state === "recording" && local.recordingTarget === "retry") stopMicAndTranscribe();
        showToast("Time. Submit your retry to see what changed.", 3200);
      }
    }, 250);
  }

  const submitRetry = () => runSessionOp({
    opState: "submitting_retry", event: "submit_retry", doneEvent: "submit_retry_done", blockOnMic: true, clearArms: false,
    async run({ isAlive, startAbort }) {
      if (micMachine.state === "recording" && local.recordingTarget === "retry") { await stopMicAndTranscribe(); if (!isAlive() || !local.session) return; }
      stopRetryTimer({ nextState: "idle" });
      const text = trimVal("practiceRetryInput");
      if (!text) return showToast("Speak or type your retry first.", 2600);
      setButtonLoading("practiceRetrySubmitBtn", true, "Evaluating retry…");
      const opCtrl = startAbort(), drill = local.session.debrief?.retry_drill || {};
      showPendingTurnCard({
        container: el("practiceRetryHistory"), roleClass: "pturn-coach", title: "Coach", onCancel: cancelActiveOp,
        stages: [
          { at: 0, text: "Comparing your retry against your original answer…" },
          { at: 2.5, text: "Writing before → after coaching feedback…" },
          { at: 6.5, text: "Still working — waiting on model response…" },
        ],
      });
      const data = await postPractice("retry", { answer_text: text, question_id: drill.question_id || null, focus: drill.focus || "" }, "Could not evaluate retry", opCtrl.signal);
      if (!isAlive()) return;
      local.session = data.session; setVal("practiceRetryInput", ""); resetRetryTimer(); renderPracticeSession();
      showToast("Nice rep. Your before → after is below.", 2800);
    },
    onError(err) { showToast(err?.name === "AbortError" ? "Retry evaluation cancelled." : String(err.message || err), 3200); },
  });

  /* ---------------- Rendering & Post-Session Scoring ---------------- */
  const carlStateLabel = (val, final = false) => (final ? CARL_STATE_LABELS_FINAL : CARL_STATE_LABELS)[val] || (final ? "Missing" : "Pending");

  function renderCarlMeter(carl, { final = false, kicker = null } = {}) {
    const rubric = rubricOf(local.session);
    setHidden("practiceMeterCard", !rubric.coached);
    if (!rubric.coached) return;
    const signals = carl || { context: "missing", action: "missing", result: "missing", learning: "missing" };
    for (const dim of CARL_DIMS) {
      const val = signals[dim] || "missing", pill = el("practiceCarlPills")?.querySelector(`[data-carl-dim="${dim}"]`);
      if (!pill) continue;
      const [letter, name] = rubric.dims[dim];
      pill.classList.remove("is-strong", "is-partial", "is-missing"); pill.classList.add(`is-${val}`);
      pill.title = `${name}: ${carlStateLabel(val, final)}`;
      const [lEl, nEl, sEl] = [".carl-letter", ".carl-name", ".carl-state"].map((s) => pill.querySelector(s));
      if (lEl && lEl.textContent !== letter) lEl.textContent = letter;
      if (nEl && nEl.textContent !== name) nEl.textContent = name;
      if (sEl) sEl.textContent = carlStateLabel(val, final);
    }
    setText("practiceMeterKicker", kicker || rubric.kicker);
    if (el("practiceMeterHelp")) el("practiceMeterHelp").title = rubric.help;
    setText("practiceCarlScore", `${fmtScore(carlScore(signals))} / 4`);
  }

  function renderCarlBadgesInline(carl, { final = false } = {}) {
    const rubric = rubricOf(local.session);
    if (!rubric.coached) return "";
    return `<span class="carl-inline-strip">${CARL_DIMS.map((k) => {
      const val = carl?.[k] || "missing", [letter, name] = rubric.dims[k];
      return `<span class="carl-chip is-${escapeHtml(val)}" title="${escapeHtml(`${name}: ${carlStateLabel(val, final)}`)}">${letter}</span>`;
    }).join("")}</span>`;
  }

  function latestRetryEntry(sess) {
    const hist = Array.isArray(sess?.retry_history) ? sess.retry_history : [];
    for (let i = hist.length - 1; i >= 0; i--) {
      if (hist[i]?.feedback?.carl_after && typeof hist[i].feedback.carl_after === "object") {
        return { after: hist[i].feedback.carl_after, questionId: hist[i]?.question_id || null };
      }
    }
    return null;
  }
  function originalQuestionSignals(sess, idx) {
    const q = sess?.questions?.[idx] || null, reviews = Array.isArray(sess?.debrief?.question_reviews) ? sess.debrief.question_reviews : [];
    const review = (q?.id ? reviews.find((r) => r?.question_id === q.id) : reviews[idx]) || null;
    return review?.carl && typeof review.carl === "object" ? review.carl : q?.carl_signals || null;
  }
  function drillQuestionIndex(sess, preferredQuestionId = null) {
    const qs = Array.isArray(sess?.questions) ? sess.questions : [];
    if (!qs.length) return -1;
    const qid = preferredQuestionId || sess?.debrief?.retry_drill?.question_id;
    const byId = qid ? qs.findIndex((q) => q.id === qid) : -1;
    if (byId >= 0) return byId;
    let weakest = 0;
    for (let i = 1; i < qs.length; i++) if (carlScore(originalQuestionSignals(sess, i)) < carlScore(originalQuestionSignals(sess, weakest))) weakest = i;
    return weakest;
  }
  function effectiveQuestionSignals(sess) {
    const qs = Array.isArray(sess?.questions) ? sess.questions : [], entry = latestRetryEntry(sess);
    const drillIdx = entry ? drillQuestionIndex(sess, entry.questionId) : -1;
    return qs.map((_q, idx) => (idx === drillIdx ? entry.after : originalQuestionSignals(sess, idx)));
  }
  function aggregateSignals(list) {
    const rows = list.filter(Boolean);
    return Object.fromEntries(CARL_DIMS.map((dim) => {
      if (!rows.length) return [dim, "missing"];
      const avg = rows.reduce((s, r) => s + (r[dim] === "strong" ? 1 : r[dim] === "partial" ? 0.5 : 0), 0) / rows.length;
      return [dim, avg >= 0.75 ? "strong" : avg >= 0.25 ? "partial" : "missing"];
    }));
  }

  function renderRetryOutcome(before, after) {
    const rubric = rubricOf(local.session);
    if (!after || !rubric.coached) return "";
    const rank = { missing: 0, partial: 1, strong: 2 };
    const moves = CARL_DIMS.flatMap((dim) => {
      const from = before?.[dim] || "missing", to = after[dim] || "missing";
      if (from === to) return [];
      const dir = (rank[to] || 0) > (rank[from] || 0) ? "is-up" : "is-down";
      return [`<span class="retry-delta ${dir}"><span class="retry-delta-dim">${escapeHtml(rubric.dims[dim][1])}</span><span class="retry-delta-from">${escapeHtml(carlStateLabel(from, true))}</span><span class="retry-delta-arrow" aria-hidden="true">→</span><span class="retry-delta-to">${escapeHtml(carlStateLabel(to, true))}</span></span>`];
    });
    return moves.length
      ? `<div class="retry-outcome">${moves.join("")}<span class="retry-outcome-score">${escapeHtml(`${fmtScore(carlScore(before))} → ${fmtScore(carlScore(after))} / 4`)}</span></div>`
      : `<div class="retry-outcome"><span class="retry-delta is-flat">Held steady at ${escapeHtml(`${fmtScore(carlScore(after))} / 4`)}</span></div>`;
  }

  const renderBuiltInNote = (reason, what = "This is a built-in reply.") =>
    reason ? `<p class="built-in-note" role="note"><span>${escapeHtml(what)} ${escapeHtml(reason)}</span> <button type="button" class="link-quiet" data-open-ai-settings>Open Settings</button></p>` : "";

  function renderTurnCard(t, { showCoachNote = false } = {}) {
    if (t.role === "interviewer") {
      return `<article class="pturn pturn-interviewer">
        <div class="pturn-head"><span>Interviewer</span><button type="button" class="link-quiet pturn-replay-btn" data-replay-turn="${escapeHtml(t.id)}" title="Hear this question again" aria-label="Replay this question aloud"><svg class="icon-xs" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M5 3.4v9.2a.5.5 0 00.77.42l7.1-4.6a.5.5 0 000-.84l-7.1-4.6A.5.5 0 005 3.4z" fill="currentColor"/></svg><span>Replay</span></button></div>
        <div class="pturn-body pturn-serif">${formatWithNewlines(t.text)}</div>${renderBuiltInNote(t.fallback_reason)}
      </article>`;
    }
    if (t.role === "coach") {
      return `<article class="pturn pturn-coach"><div class="pturn-head"><span>Coach hint</span></div><div class="pturn-body">${formatWithNewlines(t.text)}</div>${renderBuiltInNote(t.fallback_reason, "This is a built-in hint.")}</article>`;
    }
    const retryTag = t.is_retry ? `<span class="pturn-retry-tag">Retry</span>` : "";
    const tipHtml = showCoachNote && t.coach_tip ? `<div class="pturn-coach-note">${escapeHtml(t.coach_tip)}</div>` : "";
    return `<article class="pturn pturn-candidate">
      <div class="pturn-head"><span>You ${retryTag}</span>${t.carl_signals ? renderCarlBadgesInline(t.carl_signals) : ""}</div>
      <div class="pturn-body">${formatWithNewlines(t.text)}</div>${tipHtml}
    </article>`;
  }

  function renderDebriefView(sess) {
    const contentEl = el("practiceDebriefContent"), retryCard = el("practiceRetryCard"), debrief = sess.debrief;
    if (!contentEl || !debrief) return;
    const rubric = rubricOf(sess), strengths = Array.isArray(debrief.top_strengths) ? debrief.top_strengths : [];
    const reviews = Array.isArray(debrief.question_reviews) ? debrief.question_reviews : [];
    const drill = debrief.retry_drill || {}, retries = Array.isArray(sess.retry_history) ? sess.retry_history : [];
    const retryEntry = latestRetryEntry(sess), retried = Boolean(retryEntry);
    const drillIdx = drillQuestionIndex(sess, retryEntry?.questionId || null);
    const drillQid = (drillIdx >= 0 && sess?.questions?.[drillIdx]?.id) || retryEntry?.questionId || drill.question_id || null;
    const sessionSignals = aggregateSignals(effectiveQuestionSignals(sess));

    const primerHtml = debrief.carl_primer ? `<p class="debrief-primer">${escapeHtml(debrief.carl_primer)}</p>` : "";
    const jumpBtnHtml = drill.prompt
      ? retries.length ? `<button type="button" class="btn btn-outline btn-sm" data-jump-retry>View your retry ↓</button>`
        : `<button type="button" class="btn btn-primary btn-sm" data-jump-retry>Jump to 45s retry drill ↓</button>` : "";
    const scoreHtml = rubric.coached
      ? `<span class="debrief-hero-score"><span class="debrief-hero-score-num">${escapeHtml(fmtScore(carlScore(sessionSignals)))} / 4</span><span>session score${retried ? " · after your retry" : ""}</span></span>` : "";
    const strengthsHtml = strengths.length
      ? `<section class="debrief-section"><h3 class="debrief-section-title">What you did well</h3><ul class="debrief-strengths">${strengths.map((s) => `<li>${escapeHtml(s)}</li>`).join("")}</ul></section>` : "";
    const reviewsHtml = reviews.length ? `<section class="debrief-section"><h3 class="debrief-section-title">Question-by-question breakdown</h3><div class="debrief-q-list">${reviews.map((qr, idx) => {
      const improved = retried && (qr.question_id && drillQid ? qr.question_id === drillQid : idx === drillIdx) ? retryEntry?.after || null : null;
      const reframeKicker = rubric.named ? `Suggested ${escapeHtml(rubric.named)} reframe` : "Suggested reframe";
      return `<article class="debrief-q-card">
        <div class="debrief-q-head"><div class="debrief-q-heading"><span class="debrief-q-num">Q${idx + 1}</span><span class="debrief-q-title">${escapeHtml(qr.title || "Practice Question")}</span></div><span class="debrief-q-score">${improved ? `<span class="debrief-q-retried">After retry</span>` : ""}${renderCarlBadgesInline(improved || qr.carl, { final: true })}</span></div>
        ${qr.prompt ? `<p class="debrief-q-prompt">${renderInline(qr.prompt)}</p>` : ""}
        ${qr.strength ? `<div class="debrief-q-row"><span class="debrief-q-label">What worked</span><span>${renderInline(qr.strength)}</span></div>` : ""}
        ${qr.coaching_tip ? `<div class="debrief-q-row"><span class="debrief-q-label">Next level</span><span>${renderInline(qr.coaching_tip)}</span></div>` : ""}
        ${qr.carl_reframe ? `<div class="debrief-q-reframe"><span class="practice-kicker">${reframeKicker}</span><p>${renderInline(qr.carl_reframe)}</p></div>` : ""}
      </article>`;
    }).join("")}</div></section>` : "";
    contentEl.innerHTML = `<section class="debrief-hero">
      ${renderBuiltInNote(debrief.fallback_reason, "This is a built-in debrief, not one written by your AI.")}
      <div class="practice-kicker">Coaching debrief</div>
      <h2 class="debrief-encouragement">${escapeHtml(debrief.overall_encouragement || "Great practice session!")}</h2>
      ${primerHtml}<div class="debrief-hero-actions">${jumpBtnHtml}${scoreHtml}</div>
    </section>${strengthsHtml}${reviewsHtml}`;

    if (retryCard && drill.prompt) {
      retryCard.classList.remove("hidden");
      setText("practiceRetryFocus", drill.focus || "Sharpen your finish");
      setText("practiceRetryPrompt", drill.prompt);
      const hasRetries = retries.length > 0;
      retryCard.classList.toggle("has-retries", hasRetries);
      setHidden("practiceRetryAgainHint", !hasRetries);
      const histEl = el("practiceRetryHistory"), repEl = el("practiceRetryRep"), timerEl = el("practiceRetryTimerWrap");
      if (histEl && repEl) {
        if (hasRetries && histEl.nextElementSibling !== repEl) retryCard.insertBefore(histEl, repEl);
        else if (!hasRetries && repEl.nextElementSibling !== histEl) retryCard.insertBefore(histEl, repEl.nextSibling);
      }
      const timerHome = el(hasRetries ? "practiceRetryRepHead" : "practiceRetryHead");
      if (timerEl && timerHome && timerEl.parentElement !== timerHome) timerHome.appendChild(timerEl);
      syncRetrySubmit();
      if (histEl) {
        const beforeByQIdx = new Map();
        histEl.innerHTML = retries.map((r, idx) => {
          const fb = r.feedback || {}, after = fb.carl_after && typeof fb.carl_after === "object" ? fb.carl_after : null;
          const targetIdx = drillQuestionIndex(sess, r.question_id || null);
          const before = beforeByQIdx.has(targetIdx) ? beforeByQIdx.get(targetIdx) : originalQuestionSignals(sess, targetIdx);
          const outcomeHtml = renderRetryOutcome(before, after);
          if (after) beforeByQIdx.set(targetIdx, after);
          return `<div class="retry-result-card">
            <div class="retry-result-head"><span>Retry ${idx + 1}</span>${after ? renderCarlBadgesInline(after, { final: true }) : ""}</div>
            ${outcomeHtml}<blockquote class="retry-quote">${escapeHtml(r.candidate_answer || "")}</blockquote>
            ${renderBuiltInNote(fb.fallback_reason, "This is built-in feedback.")}
            ${fb.encouragement ? `<p class="retry-encourage">${escapeHtml(fb.encouragement)}</p>` : ""}
            ${fb.what_improved ? `<p class="retry-detail"><span class="debrief-q-label">What improved</span><span>${escapeHtml(fb.what_improved)}</span></p>` : ""}
            ${fb.one_more_polish ? `<p class="retry-detail"><span class="debrief-q-label">One more polish</span><span>${escapeHtml(fb.one_more_polish)}</span></p>` : ""}
          </div>`;
        }).join("");
      }
    } else retryCard?.classList.add("hidden");

    const transEl = el("practiceDebriefTranscript");
    if (transEl) transEl.innerHTML = (sess.turns || []).map((t) => renderTurnCard(t, { showCoachNote: true })).join("");
  }

  function renderRoadmapCard(sess = local.session) {
    const roadmap = el("practiceRoadmap"), card = el("practiceRoadmapCard"), kicker = el("practiceRoadmapKicker");
    if (!roadmap || !sess) return;
    const questions = Array.isArray(sess.questions) ? sess.questions : [];
    const isCompleted = sess.phase === "completed" && Boolean(sess.debrief), isAwaiting = sess.phase === "awaiting_debrief";
    if (questions.length === 1 && !isCompleted) {
      const reqs = Array.isArray(questions[0].core_requirements) ? questions[0].core_requirements : [];
      if (!reqs.length) { card?.classList.add("hidden"); roadmap.innerHTML = ""; return; }
      const checkedRaw = (local.mountedPlugin ? getActiveWorkspaceContext()?.checked_requirements : null) || sess.workspace_context?.checked_requirements || [];
      const checked = new Set((Array.isArray(checkedRaw) ? checkedRaw : []).map((r) => String(r).trim()));
      card?.classList.remove("hidden");
      if (kicker) kicker.textContent = `Requirements · ${reqs.filter((r) => checked.has(String(r).trim())).length} of ${reqs.length}`;
      const rowsHtml = reqs.map((r) => `<li class="roadmap-req ${checked.has(String(r).trim()) ? "is-done" : ""}"><span class="roadmap-req-mark" aria-hidden="true"></span><span>${escapeHtml(r)}</span></li>`).join("");
      roadmap.innerHTML = `<ul class="roadmap-reqs">${rowsHtml}</ul>`;
      return;
    }
    card?.classList.remove("hidden");
    if (kicker) kicker.textContent = isCompleted ? "Questions" : "Question Roadmap";
    const curIdx = Math.min(sess.current_question_index || 0, Math.max(1, questions.length) - 1);
    const effective = isCompleted ? effectiveQuestionSignals(sess) : null;
    roadmap.innerHTML = questions.map((q, idx) => {
      const cls = !isCompleted && !isAwaiting && idx === curIdx ? "is-active" : q.status === "completed" ? "is-done" : "";
      const badge = q.source === "tailored" ? "Tailored" : q.source === "custom" ? "Yours" : "Bank";
      return `<div class="roadmap-item ${cls}"><div class="roadmap-head"><span class="roadmap-num">Q${idx + 1}</span><span class="roadmap-title">${escapeHtml(q.title || q.competency || "Question")}</span><span class="roadmap-src">${escapeHtml(badge)}</span></div><div class="roadmap-carl">${renderCarlBadgesInline(effective ? effective[idx] || q.carl_signals : q.carl_signals, { final: isCompleted })}</div></div>`;
    }).join("");
  }

  function renderVoiceToggle() {
    setText("practiceVoiceToggleLabel", local.voiceEnabled ? "Voice on" : "Voice off");
    const btn = el("practiceVoiceToggleBtn");
    if (btn) { btn.setAttribute("aria-pressed", local.voiceEnabled ? "true" : "false"); btn.classList.toggle("is-off", !local.voiceEnabled); }
  }

  function coachRailCopy(sess, curQ, isCompleted, isDebriefing, isAwaiting) {
    if (isCompleted) {
      const retried = Boolean(latestRetryEntry(sess)?.after);
      const maxed = retried && carlScore(aggregateSignals(effectiveQuestionSignals(sess))) >= CARL_DIMS.length;
      return [retried ? "Retry scored" : "Debrief ready", maxed ? "All four signals landed cleanly — export your report or start another practice." : retried ? "Your session score now reflects the retry. Run it again to lock the stronger version in, or export the report." : "Start with what went well, then run the retry drill while the feedback is fresh."];
    }
    if (isDebriefing) return ["Debriefing", "Pulling together your strengths, a question-by-question breakdown, and one retry drill…"];
    if (isAwaiting) return ["Wrap up", "Every question answered — nicely done. Click End & Debrief above for your breakdown and a quick retry drill."];
    if (sess.live_nudge?.message) return [sess.live_nudge.tone === "encourage" ? "Nice signal" : "Coach tip", sess.live_nudge.message];
    if (curQ?.carl_focus) return ["Focus", curQ.carl_focus];
    if (curQ?.core_requirements?.length) return ["Focus", `Key requirements: ${curQ.core_requirements.slice(0, 2).join(" · ")}`];
    return ["Ready", rubricOf(sess).readyTip];
  }

  function renderPracticeSession() {
    const sess = local.session;
    if (!sess || opMachine.state === "exiting") return;
    const isCompleted = sess.phase === "completed" && Boolean(sess.debrief), isDebriefing = sess.phase === "debriefing";
    const isAwaiting = sess.phase === "awaiting_debrief", locked = isAwaiting || isDebriefing;
    const totalQ = Math.max(1, (sess.questions || []).length), curIdx = Math.min(sess.current_question_index || 0, totalQ - 1);
    const curQ = (sess.questions || [])[curIdx] || null, fmtKey = sess.config?.interview_type || "behavioral";

    el("practiceWorkspace")?.setAttribute("data-phase", isCompleted ? "completed" : sess.phase || "active");
    el("practiceWorkspace")?.setAttribute("data-format", fmtKey);
    setText("practiceRoleTitle", sess.company ? `${sess.role_title} · ${sess.company}` : sess.role_title);
    setText("practiceMetaPill", `${FORMAT_LABELS[fmtKey] || fmtKey || "Practice"} · ${sess.config?.target_level || "Senior"}`);
    setText("practiceProgressBadge", isCompleted || isDebriefing ? "Debrief" : isAwaiting ? "Ready for debrief" : `Q${curIdx + 1} of ${totalQ}`);
    renderVoiceToggle();
    setHidden("practiceVoiceToggleBtn", isCompleted);
    setHidden("practiceHintBtn", isCompleted || locked);
    setHidden("practiceNextQBtn", isCompleted || locked || curIdx + 1 >= totalQ);
    const debriefBtn = el("practiceDebriefBtn");
    if (debriefBtn) {
      debriefBtn.classList.toggle("hidden", isCompleted); debriefBtn.classList.toggle("is-ready", isAwaiting);
      if (isDebriefing || opMachine.state === "idle") { debriefBtn.disabled = isDebriefing; setButtonLoading("practiceDebriefBtn", false, null, "End & Debrief"); }
    }
    if (el("practiceAnswerInput")) el("practiceAnswerInput").placeholder = isAwaiting ? "All questions complete — click End & Debrief above when you are ready." : "Speak, or type your answer here…";
    if (opMachine.state === "idle") setDisabled("practiceSendBtn", locked);
    syncComposerLock(); setHidden("practiceActiveView", isCompleted); setHidden("practiceDebriefView", !isCompleted);
    syncStudioSlot(); renderWorkspaceSaveStatus(); syncConversationPanel(sess);

    const feed = el("practiceFeed");
    if (feed && !isCompleted) {
      feed.innerHTML = (sess.turns || []).map((t) => renderTurnCard(t)).join("");
      if (isDebriefing) { if (!local.debriefStartedAt) local.debriefStartedAt = Date.now(); showPendingDebriefCard(feed, local.debriefStartedAt); }
      feed.scrollTop = feed.scrollHeight;
    }
    if (isCompleted) renderDebriefView(sess);
    if (isCompleted) renderCarlMeter(aggregateSignals(effectiveQuestionSignals(sess)), { final: true, kicker: "Session Score" });
    else renderCarlMeter(curQ?.carl_signals);

    const [tone, msg] = coachRailCopy(sess, curQ, isCompleted, isDebriefing, isAwaiting);
    setText("practiceCoachTone", tone); setText("practiceCoachMessage", msg);
    if (isDebriefing) ensureDebriefPoll();
    else { local.debriefStartedAt = 0; stopDebriefPoll(); if (opMachine.state === "idle") clearPendingOpUI(); }
    renderRoadmapCard(sess);
  }

  const getStateSnapshot = () => ({
    active: Boolean(local.session), practiceEnabled: state.addons?.modules_map?.practice_mode !== false,
    homeMode: local.homeMode, sessionId: local.session?.id || null, phase: local.session?.phase || null,
    interviewType: local.session?.config?.interview_type || null, opState: opMachine.state,
    micState: micMachine.state, micTarget: local.micTarget, handsFree: local.handsFree,
    voiceEnabled: local.voiceEnabled, isSpeaking: local.isSpeaking, speakingState: local.speakingState,
    retryTimerState: retryTimerMachine.state, retrySecondsLeft: local.retrySecondsLeft,
    workspaceSaveState: workspaceSaveMachine.state, workspaceDirty: local.workspaceDirty,
    mountedStudioKey: local.mountedPluginKey,
    mountedStudio: typeof local.mountedPlugin?.getStateSnapshot === "function" ? local.mountedPlugin.getStateSnapshot() : null,
  });

  /* ---------------- Voice Preview, Bank Picker & Events ---------------- */
  function previewVoice({ engine = null } = {}) {
    const tag = engine || "picker";
    if (local.isSpeaking && local.speakingPreviewEngine === tag) return stopSpeaking();
    const eff = resolveEffectiveVoice(), effEngine = engine || (eff.startsWith("phonon:") ? "phonon" : eff.startsWith("kokoro:") ? "kokoro" : null);
    speakText(VOICE_PREVIEW_BY_ENGINE[effEngine] || VOICE_PREVIEW_TEXT, { force: true, engine: engine || null, previewTag: tag });
  }

  async function selectBankQuestion({ id, category = "", title = "" } = {}) {
    if (!id) return false;
    if (local.session || opMachine.state === "starting" || opMachine.state === "opening") { showToast("Finish or leave your current session to practice this question.", 3000); return false; }
    if (state.addons?.modules_map?.practice_mode === false) { showToast("Turn on AI Mock Practice in Settings to practice this question.", 3000); return false; }
    setHomeMode("practice");
    const fmtBtn = category ? el("setupTypePills")?.querySelector(`[data-setup-type="${CSS.escape(category)}"]`) : null;
    if (fmtBtn && !fmtBtn.classList.contains("active")) fmtBtn.click();
    await refreshQuestionPicker();
    const picker = el("practiceQuestionPicker");
    if (picker) {
      if (![...picker.options].some((o) => o.value === id)) picker.appendChild(Object.assign(document.createElement("option"), { value: id, textContent: title || "Selected bank question" }));
      picker.value = id; picker.classList.add("is-flash");
      window.setTimeout(() => picker.classList.remove("is-flash"), 1400);
    }
    el("practiceStartBtn")?.focus({ preventScroll: true });
    showToast(`Opening question set${title ? `: ${title}` : ""}. Press Start when you are ready.`, 3000);
    return true;
  }

  function bindEvents() {
    const on = (id, ev, fn) => el(id)?.addEventListener(ev, fn);
    const onClosest = (id, attr, fn) => on(id, "click", (ev) => { const b = ev.target.closest(`[${attr}]`); if (b) fn(b.getAttribute(attr), b); });
    const onCmdEnter = (id, fn) => on(id, "keydown", (ev) => { if ((ev.metaKey || ev.ctrlKey) && ev.key === "Enter") { ev.preventDefault(); fn(); } });

    onClosest("homeModeSwitch", "data-home-mode", setHomeMode);
    onClosest("practiceSourcePills", "data-practice-source", (val, btn) => {
      local.questionSource = val || "mixed";
      el("practiceSourcePills")?.querySelectorAll("[data-practice-source]").forEach((b) => b.classList.toggle("active", b === btn));
      renderSourceNote();
    });
    onClosest("practiceFrameworkPills", "data-practice-framework", (picked) => {
      local.answerFramework = FRAMEWORK_NOTES[picked] ? picked : "carl";
      writeStore(FRAMEWORK_STORAGE_KEY, local.answerFramework); renderFrameworkRow();
    });
    onClosest("practiceLevelPills", "data-practice-level", (lvl) => { local.levelTouched = true; setTargetLevel(lvl || "Senior"); });
    on("practiceQuestionPicker", "change", () => {
      syncCustomQuestionField();
      if (el("practiceQuestionPicker")?.value === CUSTOM_QUESTION_VALUE) el("practiceCustomQuestionInput")?.focus();
    });
    const keepBox = el("practiceKeepQuestionCheckbox");
    if (keepBox) {
      keepBox.checked = readStore(KEEP_QUESTION_STORAGE_KEY, "0") === "1";
      keepBox.addEventListener("change", () => writeStore(KEEP_QUESTION_STORAGE_KEY, keepBox.checked ? "1" : "0"));
    }

    bindSplitHandle();
    onClosest("homePracticeList", "data-open-practice", openPracticeSession);
    for (const [id, fn] of [
      ["practiceSaveQuestionListBtn", saveQuestionList], ["practiceRemoveMyQuestionBtn", removeMyQuestion],
      ["practiceStartBtn", startNewPractice], ["practiceConvToggleBtn", () => setConversationCollapsed(!local.convCollapsed)],
      ["practiceHomeBtn", () => exitPracticeToHome()],
      ["practiceNewFromDebriefBtn", async () => { if (await exitPracticeToHome()) setHomeMode("practice"); }],
      ["practiceWorkspaceSaveStatus", () => { if (local.workspaceConflict) downloadWorkspaceConflict(); else if (["error", "dirty"].includes(workspaceSaveMachine.state)) pushWorkspaceSnapshot(); }],
      ["practiceBargeInBtn", stopSpeaking],
      ["practiceVoiceToggleBtn", () => { local.voiceEnabled = !local.voiceEnabled; if (!local.voiceEnabled) stopSpeaking(); renderVoiceToggle(); }],
      ["practiceProfileBtn", () => el("profileBtn")?.click()], ["practiceSettingsBtn", () => el("settingsBtn")?.click()],
      ["practiceHintBtn", requestHint], ["practiceNextQBtn", advanceNextQuestion], ["practiceDebriefBtn", runDebrief],
      ["practiceSendBtn", () => submitTurn()], ["practiceMicBtn", () => toggleMicRecording("answer")],
      ["practiceRetryMicBtn", () => toggleMicRecording("retry")], ["practiceRetryTimerBtn", toggleRetryTimer],
      ["practiceRetrySubmitBtn", submitRetry], ["practiceInstallPhononBtn", () => onInstallPack?.("phonon_tts")],
      ["practiceInstallKokoroBtn", () => onInstallPack?.("kokoro_tts")], ["practicePreviewVoiceBtn", () => previewVoice()],
    ]) on(id, "click", fn);

    onClosest("practiceDebriefContent", "data-jump-retry", () => {
      const card = el("practiceRetryCard");
      if (!card) return;
      card.scrollIntoView({ behavior: window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ? "auto" : "smooth", block: "start" });
      card.classList.add("is-spotlit"); window.setTimeout(() => card.classList.remove("is-spotlit"), 1600);
      el("practiceRetryMicBtn")?.focus({ preventScroll: true });
    });
    el("practiceDiscardTakeBtn")?.addEventListener("click", discardTake);
    el("practiceRetryDiscardBtn")?.addEventListener("click", discardTake);
    el("practiceAnswerModeBtn")?.addEventListener("click", () => { setHandsFree(!local.handsFree); focusAnswerControl(); });
    el("practiceRetryModeBtn")?.addEventListener("click", () => { setHandsFree(!local.handsFree); if (!local.handsFree) el("practiceRetryInput")?.focus({ preventScroll: true }); });
    el("practiceHandsFreeCheckbox")?.addEventListener("change", (ev) => setHandsFree(Boolean(ev.target?.checked)));
    on("practiceAnswerInput", "input", syncAnswerDock);
    on("practiceRetryInput", "input", () => { syncRetrySubmit(); syncAnswerDock(); });
    onCmdEnter("practiceAnswerInput", () => submitTurn());
    onCmdEnter("practiceRetryInput", () => { if (!el("practiceRetrySubmitBtn")?.disabled) submitRetry(); });
    on("practiceExportMdBtn", "click", () => {
      if (!local.session) return;
      const a = Object.assign(document.createElement("a"), { href: `/api/practice/${encodeURIComponent(local.session.id)}/markdown`, download: "" });
      document.body.appendChild(a); a.click(); a.remove();
    });
    on("practiceToggleTranscriptBtn", "click", () => {
      const box = el("practiceDebriefTranscript"), btn = el("practiceToggleTranscriptBtn");
      if (!box) return;
      const hidden = box.classList.toggle("hidden");
      if (btn) { btn.textContent = hidden ? "Show full transcript" : "Hide full transcript"; btn.setAttribute("aria-expanded", hidden ? "false" : "true"); }
      if (!hidden) box.scrollIntoView({ block: "nearest" });
    });
    const onReplay = (tid) => { const turn = (local.session?.turns || []).find((t) => t.id === tid); if (turn?.text) speakText(turn.text, { force: true }); };
    onClosest("practiceFeed", "data-replay-turn", onReplay);
    onClosest("practiceDebriefTranscript", "data-replay-turn", onReplay);
    onClosest("practiceWorkspace", "data-open-ai-settings", () => el("settingsBtn")?.click());
    on("practiceVoiceSelect", "change", (ev) => {
      const val = String(ev.target?.value || "").trim();
      if (!val) return;
      local.selectedVoice = val; writeStore("mockery_tts_voice", val); renderVoiceControls();
    });
  }

  packOps?.subscribe?.(() => renderVoiceControls());
  bindEvents();

  return {
    applyStatusSnapshot, refreshPracticeHistory, refreshQuestionPicker, renderSourceNote,
    openPracticeSession, exitPracticeToHome, setHomeMode, setTargetLevel, selectBankQuestion,
    registerStudioPlugin, pushWorkspaceSnapshot, previewVoice, stopSpeaking, getStateSnapshot,
    handleEscape: () => (local.isSpeaking ? (stopSpeaking(), true) : false),
    toggleVoiceShortcut: () => {
      if (!local.session || opMachine.state !== "idle") return false;
      const isActive = local.session.phase === "active", isCompleted = local.session.phase === "completed";
      const btn = isActive ? el("practiceMicBtn") : isCompleted && !el("practiceRetryCard")?.classList.contains("hidden") ? el("practiceRetryMicBtn") : null;
      if (!btn || btn.disabled) return false;
      toggleMicRecording(isActive ? "answer" : "retry");
      return true;
    },
    hasUnsavedWork: () => Boolean(local.session && (micMachine.state === "recording" || local.workspaceDirty || trimVal("practiceAnswerInput"))),
    isPracticeActive: () => Boolean(local.session),
    isPracticeStartingOrActive: () => Boolean(local.session) || opMachine.state === "starting" || opMachine.state === "opening",
    isHomePracticeMode: () => local.homeMode === "practice",
  };
}
