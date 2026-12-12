/* Candidate Profile (Resume + Rampart PII Redaction + Target JD + Question Banks)
 * and Add-Ons & Modules manager.
 */
import { createPackOpTracker, createRedactionQueueCoordinator, formatApiDetail } from "./state_machines.js";

const CATEGORY_LABELS = { behavioral: "Behavioral", system_design: "System Design", coding: "Coding", general: "General" };
const LABEL_FRIENDLY = {
  PERSON_NAME: "Name", FIRST_NAME: "First Name", LAST_NAME: "Last Name", EMAIL: "Email", PHONE: "Phone", URL: "URL",
  STREET_ADDRESS: "Address", CITY: "City", STATE: "State", ZIP_CODE: "ZIP", SSN: "SSN", CREDIT_CARD: "Card",
  IP_ADDRESS: "IP", COMPANY: "Employer", SCHOOL: "School", CUSTOM: "Custom",
};
const INDETERMINATE_PHASES = new Set(["retrying", "verifying", "loading"]);
const PHASE_NOTES = { verifying: "Verifying checksum…", loading: "Initializing on Mac…" };

const friendlyLabel = (raw) => LABEL_FRIENDLY[raw] || String(raw || "PII").replace(/_/g, " ");
const cssEsc = (val) => (CSS.escape ? CSS.escape(val) : val);
const htmlBtn = (cls, attrs, label) => `<button type="button" class="btn ${cls}" ${attrs}>${label}</button>`;
const escapeHtmlBasic = (val) =>
  String(val ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");

export const jdRoleLabel = (jd) => (jd?.title ? (jd.company ? `${jd.title} (${jd.company})` : jd.title) : "");

const fmtPackSize = (mb) => mb >= 1024 ? `${(mb * 2**20 / 1e9).toFixed(2)} GB` : (Number.isFinite(Number(mb)) && Number(mb) > 0 ? `${Number(mb) >= 10 ? Math.round(mb) : Math.round(mb * 10) / 10} MB` : "");
const fmtBytesMb = (bytes) => {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  const mb = Number(bytes) / (1024 * 1024);
  return Number.isFinite(mb) && mb > 0 ? `${mb >= 100 ? Math.round(mb) : mb.toFixed(1)} MB` : "0 MB";
};
const fmtEta = (secs) => {
  const s = Number(secs);
  if (!Number.isFinite(s) || s < 1) return "";
  const m = Math.floor(s / 60), rem = Math.round(s % 60);
  return s < 60 ? `~${Math.round(s)}s left` : `~${m}m${rem > 0 ? ` ${rem}s` : ""} left`;
};

export function formatDownloadMeta(progress, fallbackDetail = "Downloading…") {
  if (!progress || typeof progress !== "object") return fallbackDetail || "Downloading…";
  if (progress.phase === "retrying" && progress.retry_note) return progress.retry_note;
  if (PHASE_NOTES[progress.phase]) return PHASE_NOTES[progress.phase];
  const parts = [];
  if (progress.bytes_done > 0) {
    parts.push(progress.bytes_total > 0 ? `${fmtBytesMb(progress.bytes_done)} / ${fmtBytesMb(progress.bytes_total)}` : fmtBytesMb(progress.bytes_done));
  }
  if (progress.speed_bps > 1024) {
    const mbps = progress.speed_bps / (1024 * 1024);
    parts.push(mbps >= 1 ? `${mbps.toFixed(1)} MB/s` : `${Math.round(progress.speed_bps / 1024)} KB/s`);
  }
  const eta = fmtEta(progress.eta_seconds);
  if (eta) parts.push(eta);
  return parts.length ? parts.join(" · ") : fallbackDetail || "Downloading…";
}

function downloadBarState(progress, fallbackDetail) {
  const raw = progress?.percent;
  const pct = typeof raw === "number" && Number.isFinite(raw) ? Math.max(0, Math.min(100, raw)) : null;
  return {
    pct,
    indeterminate: pct === null || INDETERMINATE_PHASES.has(progress?.phase),
    metaText: formatDownloadMeta(progress, fallbackDetail),
    pctText: pct !== null && progress?.phase === "downloading" ? `${Math.round(pct)}%` : "",
  };
}

export function renderDownloadProgressBarHtml(progress, fallbackDetail = "Downloading…") {
  const { pct, indeterminate, metaText, pctText } = downloadBarState(progress, fallbackDetail);
  const widthStyle = indeterminate ? "" : `style="width:${pct.toFixed(1)}%"`;
  return `<div class="dl-bar-wrap"><div class="dl-bar"><div class="dl-bar-fill${indeterminate ? " is-indeterminate" : ""}" ${widthStyle}></div></div><div class="dl-bar-meta"><span class="dl-bar-meta-text">${escapeHtmlBasic(metaText)}</span><span class="dl-bar-meta-pct">${escapeHtmlBasic(pctText)}</span></div></div>`;
}

export function patchDownloadProgressBarEl(containerEl, progress, fallbackDetail = "Downloading…") {
  if (!containerEl) return;
  const [fill, metaEl, pctEl] = [".dl-bar-fill", ".dl-bar-meta-text", ".dl-bar-meta-pct"].map((s) => containerEl.querySelector(s));
  if (!fill || !metaEl || !pctEl) {
    const barHtml = renderDownloadProgressBarHtml(progress, fallbackDetail);
    containerEl.innerHTML = `${barHtml}`;
    return;
  }
  const { pct, indeterminate, metaText, pctText } = downloadBarState(progress, fallbackDetail);
  fill.classList.toggle("is-indeterminate", indeterminate);
  fill.style.width = indeterminate ? "" : `${pct.toFixed(1)}%`;
  metaEl.textContent = metaText;
  pctEl.textContent = pctText;
}

export function reconcileKeyedRows(container, items, { idAttr, sigAttr, getId, getSig, renderRowHtml, patchRow }) {
  if (!container) return;
  if (!items?.length) { container.innerHTML = ""; return; }
  const existing = new Map();
  for (const child of [...container.children]) if (child.getAttribute?.(idAttr)) existing.set(child.getAttribute(idAttr), child);
  const desired = [];
  for (const item of items) {
    const id = String(getId(item)), sig = String(getSig(item)), prev = existing.get(id);
    if (prev && prev.getAttribute(sigAttr) === sig) {
      patchRow?.(prev, item);
      desired.push(prev);
      existing.delete(id);
    } else {
      const tpl = document.createElement("template");
      tpl.innerHTML = renderRowHtml(item, sig).trim();
      if (tpl.content.firstElementChild) desired.push(tpl.content.firstElementChild);
    }
  }
  existing.forEach((stale) => stale.remove());
  const desiredSet = new Set(desired);
  for (const child of [...container.children]) if (!desiredSet.has(child)) child.remove();
  desired.forEach((node, i) => { if (container.children[i] !== node) container.insertBefore(node, container.children[i] || null); });
}

async function apiJson(url, opts) {
  const res = await fetch(url, opts);
  return { res, data: await res.json().catch(() => ({})) };
}
const jsonPostOpts = (body) => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const postJson = (url, body) => apiJson(url, jsonPostOpts(body));

export function createProfileAddonsController(opts) {
  const {
    state, el, escapeHtml, showToast, setModalState, onRoleApply,
    onLevelApply = null, onProfileSummaryChange = null, isPracticeHome = null,
    onAddonsChange, onPracticeQuestion = null, clientMachines = null, packOps = null,
  } = opts;
  const sharedPackOps = packOps || createPackOpTracker(clientMachines);
  const redactionCoord = createRedactionQueueCoordinator();
  const local = {
    profile: null, addons: null, latestServerEpoch: null, latestAddonsRevision: -1,
    activeTab: "resume", banksData: null, banksState: "idle", banksError: "",
    banksAbort: null, banksReqId: 0, bankCategory: "", bankLevel: "", bankMatchJd: true,
    pasteResumeOpen: false, pasteJdOpen: false, expandedJdId: null,
    busyResumeMutation: false, busyJdImport: false, busyJdIds: new Set(), busyModules: new Set(),
    roleEditedByHand: false, autoRoleLabel: "",
  };

  sharedPackOps.subscribe(() => { renderAddonsSection(); renderResumeTab(); });
  const setHidden = (id, hidden) => el(id)?.classList.toggle("hidden", hidden);
  const toastNetErr = (prefix, err) => showToast(`${prefix}: ${err.message || "network error"}`);
  const setEmptyNote = (node, bodyHtml) => { if (node) node.innerHTML = `<div class="profile-empty-note">${bodyHtml}</div>`; };
  const setProfile = (profile) => { local.profile = profile; renderProfileModal(); renderProfileSummaryIndicators(); };
  const getActiveJd = (profile = local.profile) => {
    const list = profile?.job_listings;
    return Array.isArray(list) && list.length
      ? (profile.active_jd_id && list.find((j) => j.id === profile.active_jd_id)) || list[0]
      : null;
  };

  /* Practice Home stays aligned with the active target job until edited by hand. */
  function autoAlignHomeToJd(jd) {
    const input = el("setupRoleInput");
    if (!jd?.title || !input || local.roleEditedByHand || !isPracticeHome?.() || document.activeElement === input) return;
    const current = input.value.trim(), label = jdRoleLabel(jd);
    if (current !== label) {
      if (current !== input.defaultValue && !(local.autoRoleLabel && current === local.autoRoleLabel)) return;
      input.value = label;
    }
    local.autoRoleLabel = label;
    onLevelApply?.(jd.target_level, { auto: true });
  }

  function buildSummaryFromProfile(profile) {
    if (!profile) return null;
    const jd = getActiveJd(profile), r = profile.resume;
    return {
      has_resume: Boolean(r?.char_count > 0), resume_version: { doc_id: r?.doc_id, revision: r?.revision },
      resume_filename: r?.filename || "",
      resume_redacted_count: r?.redacted_count || 0,
      resume_engine: r?.engine || "rules_only",
      active_jd: jd ? { id: jd.id, title: jd.title, company: jd.company, target_level: jd.target_level } : null,
      jd_count: (profile.job_listings || []).length,
    };
  }

  function renderProfileSummaryIndicators(summary = null) {
    const sum = summary || buildSummaryFromProfile(local.profile);
    state.profileSummary = sum;
    if (!sum?.has_resume) state.reviewedResume = null;
    onProfileSummaryChange?.(sum);
    setHidden("profileReadyDot", !Boolean(sum?.has_resume || sum?.active_jd));
    const jd = sum?.active_jd || null, homeSummary = el("homeProfileSummary");
    if (homeSummary) {
      const cnt = Number(sum?.resume_redacted_count || 0);
      const text = sum?.has_resume
        ? cnt > 0 ? `Resume added · ${cnt} personal detail${cnt === 1 ? "" : "s"} hidden` : "Resume added · kept private"
        : jd ? "Job listing saved" : "";
      homeSummary.textContent = text || "Add your resume and a job listing for tailored questions";
      homeSummary.classList.toggle("is-populated", Boolean(text));
    }
    autoAlignHomeToJd(jd);
    const roleVal = String(el("setupRoleInput")?.value || "").trim();
    const applied = Boolean(jd) && roleVal !== "" && roleVal === jdRoleLabel(jd);
    const jdLine = el("homeJdTargetLine");
    if (jdLine) { jdLine.classList.toggle("hidden", !jd); jdLine.classList.toggle("is-applied", applied); }
    const jdText = el("homeJdTargetText");
    if (jdText && jd) {
      const label = jd.company ? `${jd.title} · ${jd.company}` : jd.title;
      jdText.textContent = applied ? `From your active job listing · ${jd.company || jd.title}` : `Job listing: ${label}`;
      jdText.title = label;
    }
    setHidden("homeApplyJdRoleBtn", !jd || applied);
  }

  function syncPackOpsFromAddons(addons) {
    const activeById = new Map(
      (addons?.packs || []).filter((p) => p.state === "installing" || p.state === "uninstalling").map((p) => [p.id, p.state])
    );
    for (const [pid, op] of Object.entries(sharedPackOps.snapshot())) {
      if (activeById.get(pid) !== op) {
        sharedPackOps.end(pid);
        if (activeById.has(pid)) sharedPackOps.begin(pid, activeById.get(pid));
      }
    }
    for (const [pid, op] of activeById) if (!sharedPackOps.isBusy(pid)) sharedPackOps.begin(pid, op);
  }

  function acceptAddonsSnapshot(addons) {
    if (!addons) return false;
    const epoch = typeof addons.server_epoch === "string" && addons.server_epoch ? addons.server_epoch : null;
    if (epoch && local.latestServerEpoch && epoch !== local.latestServerEpoch) local.latestAddonsRevision = -1;
    if (epoch) local.latestServerEpoch = epoch;
    const rev = Number(addons.revision);
    if (Number.isFinite(rev)) { if (rev < local.latestAddonsRevision) return false; local.latestAddonsRevision = rev; }
    local.addons = state.addons = addons;
    syncPackOpsFromAddons(addons);
    return true;
  }

  function applyStatusSnapshot(statusData) {
    if (statusData?.addons && !acceptAddonsSnapshot(statusData.addons)) return false;
    if (statusData?.profile_summary) renderProfileSummaryIndicators(statusData.profile_summary);
    if (statusData?.profile) {
      local.profile = statusData.profile;
      renderProfileSummaryIndicators();
      if (state.modalState === "profile") renderProfileModal();
    }
    if (statusData?.addons) { renderAddonsSection(); onAddonsChange?.(statusData.addons, statusData.tts || null); }
    return true;
  }
  const applyAddonsResponse = (data) =>
    Boolean(data.addons || data.profile) &&
    applyStatusSnapshot({ addons: data.addons || null, tts: data.tts || null, profile: data.profile || null });

  /* ---------------- Profile Modal Tabs ---------------- */
  function setProfileTab(tab, { skipLoadBanks = false } = {}) {
    local.activeTab = tab;
    for (const btn of document.querySelectorAll("[data-profile-tab]")) {
      const act = btn.getAttribute("data-profile-tab") === tab;
      btn.classList.toggle("active", act);
      btn.setAttribute("aria-selected", act ? "true" : "false");
    }
    [["profileTabResume", "resume"], ["profileTabJd", "jd"], ["profileTabBanks", "banks"]].forEach(([id, t]) => setHidden(id, tab !== t));
    setHidden("profileFooterHint", tab === "banks");
    el("profileModal")?.setAttribute("data-profile-tab-active", tab);
    if (tab === "resume" && !skipLoadBanks) renderResumeTab();
    if (tab === "banks" && !skipLoadBanks) loadBanks();
  }
  async function openProfileModal(initialTab = "resume") {
    setProfileTab(initialTab, { skipLoadBanks: true });
    setModalState("profile");
    await refreshProfile();
    if (local.activeTab === "banks") await loadBanks();
  }
  async function refreshProfile() {
    try { const { res, data } = await apiJson("/api/profile"); if (res.ok) setProfile(data); } catch { /* ignore */ }
  }

  /* ---------------- Tab 1: Resume & Rampart PII Redaction ---------------- */

  function renderHighlightedRedactedText(redactedText, spans) {
    if (!redactedText) return "";
    const map = new Map();
    for (const sp of spans || []) if (sp.active && sp.placeholder && !map.has(sp.placeholder)) map.set(sp.placeholder, sp);
    if (!map.size) return escapeHtml(redactedText);
    return redactedText.split(/(\[[A-Z_]+_\d+\])/g).map((part) => {
      const sp = map.get(part);
      if (!sp) return escapeHtml(part);
      const num = Number((part.match(/_(\d+)\]$/) || [])[1] || 1), name = friendlyLabel(sp.label);
      return `<span class="pii-inline-tag" title="${escapeHtml(`Hidden — the AI only sees ${part}`)}">${escapeHtml(num > 1 ? `${name} ${num}` : name)}</span>`;
    }).join("");
  }

  function renderResumeTab() {
    const r = local.profile?.resume || null, rampart = local.profile?.rampart || {};
    const rampartReady = Boolean(rampart.ready ?? (rampart.installed && !rampart.error));
    const badge = el("rampartEngineBadge");
    if (badge) {
      badge.textContent = rampartReady ? "Smart detection on" : "Basic detection";
      badge.title = rampartReady
        ? "On-device Rampart classifier + pattern rules"
        : rampart.error
          ? `Resume Privacy Scrubber could not start (${rampart.error}). Pattern rules are still protecting you.`
          : "Pattern rules catch emails, phones, and links. Add Resume Privacy Scrubber for names and employers.";
      badge.classList.toggle("is-ok", rampartReady);
    }
    const installBtn = el("installRampartQuickBtn");
    if (installBtn) {
      const inst = sharedPackOps.isInstalling("rampart_pii"), uninst = sharedPackOps.isUninstalling("rampart_pii");
      installBtn.classList.toggle("hidden", rampartReady && !inst && !uninst);
      installBtn.disabled = inst || uninst;
      installBtn.textContent = inst ? "Downloading…" : uninst ? "Removing…" : rampart.installed ? "Retry scrubber" : "Add scrubber · 15 MB";
    }
    setHidden("resumeEmptyState", Boolean(r));
    setHidden("resumeLoadedState", !r);
    setHidden("resumePasteWrap", !local.pasteResumeOpen);
    if (!r) return;

    el("resumeFileTitle").textContent = r.filename || "resume.txt";
    const detected = Number(r.total_detected || 0);
    el("resumeFileMeta").textContent = detected > 0
      ? `${r.char_count.toLocaleString()} characters · ${r.redacted_count} of ${detected} personal detail${detected === 1 ? "" : "s"} hidden`
      : `${r.char_count.toLocaleString()} characters · nothing personal found`;

    const prefs = r.prefs || {}, customEl = el("prefCustomTerms");
    if (el("prefKeepLocation")) el("prefKeepLocation").checked = prefs.keep_location !== false;
    if (el("prefHideOrgs")) el("prefHideOrgs").checked = Boolean(prefs.hide_employers_and_schools);
    if (customEl && document.activeElement !== customEl) customEl.value = (prefs.custom_terms || []).join(", ");

    const chipsEl = el("resumePiiChips");
    if (chipsEl) {
      const seen = new Map();
      for (const sp of r.spans || []) {
        const k = `${sp.placeholder}::${sp.active ? 1 : 0}`;
        if (!seen.has(k)) seen.set(k, sp);
      }
      chipsEl.innerHTML = !seen.size
        ? `<span class="set-note">Nothing personal found in this resume.</span>`
        : Array.from(seen.values()).map((sp) => {
            const disp = String(sp.display_value || sp.placeholder || "");
            const preview = disp.length > 30 ? `${disp.slice(0, 27)}…` : disp;
            const hint = sp.active ? "Hidden from the AI — click to make visible" : "Visible to the AI — click to hide";
            return `<button type="button" class="pii-chip ${sp.active ? "is-redacted" : "is-kept"}" data-toggle-span-id="${escapeHtml(sp.id)}" aria-pressed="${sp.active ? "true" : "false"}" title="${escapeHtml(`${friendlyLabel(sp.label)}: ${disp} — ${hint}`)}"><span class="pii-chip-label">${escapeHtml(friendlyLabel(sp.label))}</span><span class="pii-chip-orig">${escapeHtml(preview)}</span><span class="pii-chip-state">${sp.active ? "Hidden" : "Visible"}</span></button>`;
          }).join("");
    }
    const previewEl = el("resumeRedactedPreview");
    if (previewEl) previewEl.innerHTML = renderHighlightedRedactedText(r.redacted_text || "", r.spans || []);
    if (previewEl && state.modalState === "profile" && local.activeTab === "resume") {
      state.reviewedResume = { doc_id: r.doc_id, revision: r.revision };
    }
  }

  async function runResumeMutation(op, url, fetchOpts, { meta, startToast, fallbackErr, failMs, errPrefix, onSuccess }) {
    if (local.busyResumeMutation) return;
    local.busyResumeMutation = true;
    clientMachines?.beginOp(op, meta);
    if (startToast) showToast(startToast, 2500);
    try {
      const { res, data } = await apiJson(url, fetchOpts);
      if (!res.ok) {
        showToast(formatApiDetail(data.detail, fallbackErr(res.status)), failMs);
        if (!redactionCoord.busy) await refreshProfile();
        return;
      }
      redactionCoord.invalidate();
      onSuccess?.(data);
      setProfile(data);
    } catch (err) {
      toastNetErr(errPrefix, err);
      if (!redactionCoord.busy) await refreshProfile();
    } finally {
      local.busyResumeMutation = false;
      clientMachines?.endOp(op);
    }
  }

  const onResumeScrubbed = (data) => {
    local.pasteResumeOpen = false;
    showToast(`Resume scrubbed locally (${data.resume?.redacted_count || 0} PII items hidden).`, 2600);
  };
  function uploadResumeFile(file) {
    if (!file) return;
    const body = new FormData();
    body.append("file", file);
    return runResumeMutation("resume_upload", "/api/profile/resume/file", { method: "POST", body }, {
      meta: { filename: file.name }, startToast: `Scanning & scrubbing ${file.name} locally…`,
      fallbackErr: (s) => `Could not read resume (${s}).`, failMs: 4000, errPrefix: "Upload failed", onSuccess: onResumeScrubbed,
    });
  }
  function submitPastedResume() {
    const input = el("resumePasteTextarea"), text = input?.value?.trim() || "";
    if (!text) return showToast("Paste your resume text first.");
    return runResumeMutation("resume_paste", "/api/profile/resume/text", jsonPostOpts({ filename: "pasted_resume.txt", text }), {
      fallbackErr: () => "Could not process resume text.", errPrefix: "Could not process resume",
      onSuccess: (data) => { if (input) input.value = ""; onResumeScrubbed(data); },
    });
  }
  const previewQuery = (r) => new URLSearchParams({ doc_id: r?.doc_id || "", revision: r?.revision ?? -1 });
  const deleteResume = () => runResumeMutation("resume_delete", `/api/profile/resume?${previewQuery(local.profile?.resume)}`, { method: "DELETE" }, {
    fallbackErr: () => "Could not remove resume.", errPrefix: "Could not remove resume",
    onSuccess: () => showToast("Resume removed from this Mac.", 2200),
  });

  async function drainRedactionQueue() {
    clientMachines?.beginOp("resume_redaction");
    try {
      await redactionCoord.drain(async (op, isCurrent, isQueueEmpty) => {
        if (!local.profile?.resume || !isCurrent()) return;
        const query = previewQuery(op.preview);
        const result = op.type === "prefs"
          ? await postJson(`/api/profile/resume/redact?${query}`, op.payload)
          : op.type === "toggle"
            ? await apiJson(`/api/profile/resume/toggle/${encodeURIComponent(op.spanId)}?${query}`, { method: "POST" })
            : null;
        if (!result || !isCurrent()) return;
        const { res, data } = result;
        if (!res.ok) {
          showToast(formatApiDetail(data.detail, "Could not update redaction."));
          if (res.status === 409) { redactionCoord.invalidate(); await refreshProfile(); }
          return;
        }
        if (data.resume?.doc_id !== op.preview.doc_id || data.resume.revision !== op.preview.revision + 1) {
          redactionCoord.invalidate();
          await refreshProfile();
          showToast("Resume changed. Review the latest preview before making more edits.");
          return;
        }
        op.preview.revision = data.resume.revision;
        local.profile = data;
        if (isQueueEmpty()) setProfile(data);
      });
    } catch (err) {
      redactionCoord.invalidate(); await refreshProfile();
      toastNetErr("Redaction update failed", err);
    } finally {
      if (!redactionCoord.busy) clientMachines?.endOp("resume_redaction");
    }
  }

  let queuePreview;
  function enqueueRedaction(op) {
    if (!local.profile?.resume || local.busyResumeMutation) return;
    if (!redactionCoord.busy) queuePreview = { doc_id: local.profile.resume.doc_id, revision: local.profile.resume.revision };
    redactionCoord.enqueue({ ...op, preview: queuePreview });
    return drainRedactionQueue();
  }
  const saveCustomTerms = () => enqueueRedaction({
    type: "prefs",
    payload: { custom_terms: (el("prefCustomTerms")?.value || "").split(",").map((s) => s.trim()).filter((s) => s.length >= 2) },
  });
  const toggleSpanRedaction = (spanId) =>
    spanId ? enqueueRedaction({ type: "toggle", spanId }) : undefined;

  /* ---------------- Tab 2: Target Job Listings ---------------- */

  function renderJdTab() {
    const listEl = el("jdListContainer");
    setHidden("jdPasteWrap", !local.pasteJdOpen);
    if (!listEl) return;
    const listings = local.profile?.job_listings || [], activeId = local.profile?.active_jd_id || listings[0]?.id || null;
    if (!listings.length) {
      return setEmptyNote(listEl, "No job listings saved yet. Paste a Greenhouse, Lever, Ashby, or careers URL above, or paste the listing text.");
    }
    listEl.innerHTML = listings.map((jd) => {
      const isActive = jd.id === activeId, isExp = local.expandedJdId === jd.id, idEsc = escapeHtml(jd.id);
      const sub = [jd.company, jd.target_level, `${jd.text.length.toLocaleString()} characters`].filter(Boolean).join(" · ");
      const previewHtml = isExp ? `<pre class="jd-preview-text">${escapeHtml(jd.text.slice(0, 4000))}${jd.text.length > 4000 ? "\n…" : ""}</pre>` : "";
      return `<div class="jd-card ${isActive ? "is-active" : ""}"><div class="jd-card-top">
        <div class="jd-card-info"><div class="jd-card-title">${escapeHtml(jd.title)}${isActive ? `<span class="jd-active-pill">Active</span>` : ""}</div><div class="jd-card-meta">${escapeHtml(sub)}</div></div>
        <div class="jd-card-actions">${isActive ? "" : htmlBtn("btn-outline btn-sm", `data-jd-select="${idEsc}"`, "Set active")}${htmlBtn("btn-ghost btn-sm", `data-jd-apply-role="${idEsc}" title="Fill the interview role field with this title"`, "Use role")}${htmlBtn("btn-ghost btn-sm", `data-jd-toggle="${idEsc}"`, isExp ? "Hide" : "Preview")}${htmlBtn("btn-ghost btn-sm is-danger-text", `data-jd-delete="${idEsc}"`, "Remove")}</div>
      </div>${previewHtml}</div>`;
    }).join("");
  }

  async function importJobListing() {
    if (local.busyJdImport) return;
    const [urlIn, titleIn, companyIn, textIn] = ["jdUrlInput", "jdPasteTitleInput", "jdPasteCompanyInput", "jdPasteTextarea"].map(el);
    const statusEl = el("jdImportStatus"), btn = el("jdImportBtn"), url = urlIn?.value?.trim() || "";
    const [text, title, company] = local.pasteJdOpen ? [textIn, titleIn, companyIn].map((i) => i?.value?.trim() || "") : ["", "", ""];
    if (!url && !text) return showToast("Paste a job listing URL or switch to Paste text.");
    const setStatus = (msg, tone = "") => {
      if (!statusEl) return;
      statusEl.classList.remove("hidden", "is-ok", "is-err");
      if (tone) statusEl.classList.add(tone);
      statusEl.textContent = msg;
    };
    local.busyJdImport = true;
    if (btn) { btn.disabled = true; btn.textContent = url && !text ? "Importing…" : "Saving…"; }
    setStatus(url && !text ? "Fetching & cleaning job listing…" : "Saving…");
    try {
      const { res, data } = await postJson("/api/profile/jd", { url, text, title, company, target_level: el("jdLevelSelect")?.value || "Senior" });
      if (!res.ok) return setStatus(formatApiDetail(data.detail, `Import failed (${res.status})`), "is-err");
      [urlIn, textIn, titleIn, companyIn].forEach((inp) => { if (inp) inp.value = ""; });
      local.pasteJdOpen = false;
      local.banksData = null;
      const imp = data.imported_jd;
      setStatus(imp ? `Imported ${imp.title}${imp.company ? ` at ${imp.company}` : ""} (${imp.text.length.toLocaleString()} chars).` : "Job listing saved.", "is-ok");
      setProfile(data);
    } catch (err) {
      setStatus(err.message || "Network error", "is-err");
    } finally {
      local.busyJdImport = false;
      if (btn) { btn.disabled = false; btn.textContent = "Import"; }
    }
  }

  async function mutateJobListing(jdId, url, method, verb) {
    if (!jdId || local.busyJdIds.has(jdId)) return;
    local.busyJdIds.add(jdId);
    try {
      const { res, data } = await apiJson(url, { method });
      if (!res.ok) return showToast(formatApiDetail(data.detail, `Could not ${verb} job listing.`));
      local.banksData = null;
      setProfile(data);
    } catch (err) {
      toastNetErr(`Could not ${verb} job listing`, err);
    } finally {
      local.busyJdIds.delete(jdId);
    }
  }
  const selectJobListing = (id) => mutateJobListing(id, `/api/profile/jd/${encodeURIComponent(id)}/select`, "POST", "select");
  const deleteJobListing = (id) => mutateJobListing(id, `/api/profile/jd/${encodeURIComponent(id)}`, "DELETE", "remove");

  /* ---------------- Tab 3: Curated Question Banks ---------------- */

  async function loadBanks() {
    try { local.banksAbort?.abort(); } catch { /* ignore */ }
    const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
    local.banksAbort = ctrl;
    const reqId = ++local.banksReqId, listEl = el("banksListContainer");
    local.banksState = "loading";
    local.banksError = "";
    setEmptyNote(listEl, "Loading question banks…");
    const params = new URLSearchParams({ match_active_jd: local.bankMatchJd ? "true" : "false" });
    if (local.bankCategory) params.set("category", local.bankCategory);
    if (local.bankLevel) params.set("level", local.bankLevel);
    try {
      const { res, data } = await apiJson(`/api/banks?${params}`, ctrl ? { signal: ctrl.signal } : {});
      if (reqId !== local.banksReqId) return;
      if (!res.ok) throw new Error(formatApiDetail(data.detail, `Could not load question banks (${res.status}).`));
      local.banksData = data;
      local.banksState = "ready";
      renderBanksTab();
    } catch (err) {
      if (err?.name === "AbortError" || reqId !== local.banksReqId) return;
      local.banksData = null;
      local.banksState = "error";
      local.banksError = String(err?.message || "Could not load question banks.");
      setEmptyNote(listEl, `${escapeHtml(local.banksError)}<div style="margin-top:8px;">${htmlBtn("btn-outline btn-sm", "data-retry-banks", "Retry")}</div>`);
    } finally {
      if (local.banksAbort === ctrl) local.banksAbort = null;
    }
  }

  const renderInlineCode = (text) =>
    escapeHtml(String(text ?? "")).replace(/`([^`\n]+)`/g, (_m, code) => `<code class="md-code">${code}</code>`);

  function renderBanksTab() {
    const listEl = el("banksListContainer"), countEl = el("banksCountLabel");
    if (!listEl || !local.banksData) return;
    const questions = local.banksData.questions || [];
    if (countEl) {
      const jd = getActiveJd();
      const suffix = local.bankMatchJd && jd ? `, ranked for ${jd.title}${jd.company ? ` at ${jd.company}` : ""}` : "";
      countEl.textContent = `${questions.length} question${questions.length === 1 ? "" : "s"}${suffix}`;
    }
    if (!questions.length) return setEmptyNote(listEl, "No questions match those filters.");
    listEl.innerHTML = questions.map((q) => {
      const catLabel = CATEGORY_LABELS[q.category] || q.category, title = q.title || q.competency || catLabel;
      const levels = Array.isArray(q.levels) ? q.levels.join(" / ") : "";
      const extras = [
        q.carl_focus && `Focus: ${q.carl_focus}`,
        q.core_requirements?.length && `Covers ${q.core_requirements.slice(0, 3).join(", ")}`,
        q.follow_ups?.length && `${q.follow_ups.length} follow-up${q.follow_ups.length === 1 ? "" : "s"}`,
      ].filter(Boolean);
      const practiceBtnHtml = q.id
        ? `<button type="button" class="chip-action bank-practice-btn" data-bank-practice="${escapeHtml(q.id)}" data-bank-category="${escapeHtml(q.category || "")}" data-bank-title="${escapeHtml(title)}" title="Start a practice session with this question">Practice <span aria-hidden="true">→</span></button>` : "";
      return `<article class="bank-item">
        <div class="bank-item-head"><span class="bank-item-title">${renderInlineCode(title)}</span>${practiceBtnHtml}</div>
        <div class="bank-item-meta"><span class="bank-cat-pill">${escapeHtml(catLabel)}</span>${levels ? `<span class="bank-level-pill">${escapeHtml(levels)}</span>` : ""}${q.difficulty ? `<span class="bank-level-pill">${escapeHtml(String(q.difficulty))}</span>` : ""}${Number(q.jd_relevance_score || 0) > 0 ? `<span class="bank-jd-match">Matches your job listing</span>` : ""}</div>
        <p class="bank-item-prompt">${renderInlineCode(q.prompt)}</p>
        ${extras.length ? `<div class="bank-item-foot">${extras.map((x) => `<span>${renderInlineCode(x)}</span>`).join("")}</div>` : ""}
      </article>`;
    }).join("");
  }

  function renderProfileModal() {
    renderResumeTab();
    renderJdTab();
    if (local.activeTab === "banks" && local.banksState === "ready" && local.banksData) renderBanksTab();
  }

  /* ---------------- Settings Modal: Add-Ons & Modules ---------------- */

  async function refreshAddons() {
    try { const { res, data } = await apiJson("/api/addons"); if (res.ok) applyStatusSnapshot({ addons: data }); } catch { /* ignore */ }
  }

  function renderPackActionHtml(pk, installing, uninstalling, cancellable, sizeLabel) {
    const id = escapeHtml(pk.id);
    if (installing) return cancellable ? htmlBtn("btn-ghost btn-sm", `data-addon-cancel="${id}"`, "Cancel") : `<span class="addon-state-badge">Finalizing…</span>`;
    if (uninstalling) return htmlBtn("btn-outline btn-sm", "disabled", "Removing…");
    if (pk.state === "installed") {
      return `<span class="addon-state-badge is-ok">Installed</span>${htmlBtn("btn-ghost btn-sm addon-remove-btn", `data-addon-uninstall="${id}" title="Remove from this Mac${sizeLabel ? ` · frees ${sizeLabel}` : ""}"`, "Remove")}`;
    }
    if (pk.state === "error") {
      return (pk.available !== false ? htmlBtn("btn-outline btn-sm", `data-addon-install="${id}"`, "Retry") : "") +
        (pk.installed ? htmlBtn("btn-ghost btn-sm", `data-addon-uninstall="${id}"`, "Remove") : "");
    }
    if (pk.state === "coming_soon") return `<span class="addon-state-badge">Available soon</span>`;
    return htmlBtn("btn-outline btn-sm", `data-addon-install="${id}"`, `Install${sizeLabel ? ` · ${sizeLabel}` : ""}`);
  }

  function renderAddonsSection() {
    if (!local.addons) return;
    const modList = el("addonsModulesList");
    if (modList) {
      const modules = local.addons.modules || [], inputs = Array.from(modList.querySelectorAll("[data-addon-module]"));
      const canPatchInPlace = inputs.length === modules.length && modules.every((m, i) => inputs[i]?.getAttribute("data-addon-module") === m.id);
      if (canPatchInPlace) {
        modules.forEach((m, i) => { inputs[i].checked = Boolean(m.enabled); inputs[i].disabled = local.busyModules.has(m.id); });
      } else {
        modList.innerHTML = modules.map((m) => `<label class="addon-row"><span class="addon-row-main"><span class="addon-row-title">${escapeHtml(m.label)}</span><span class="addon-row-desc">${escapeHtml(m.description)}</span></span><input type="checkbox" role="switch" class="switch addon-mod-toggle" data-addon-module="${escapeHtml(m.id)}" ${m.enabled ? "checked" : ""} ${local.busyModules.has(m.id) ? "disabled" : ""} /></label>`).join("");
      }
    }
    const packList = el("addonsPacksList");
    if (!packList) return;
    const isInst = (pk) => sharedPackOps.isInstalling(pk.id) || pk.state === "installing";
    const isUninst = (pk) => sharedPackOps.isUninstalling(pk.id) || pk.state === "uninstalling";
    reconcileKeyedRows(packList, local.addons.packs || [], {
      idAttr: "data-addon-row-id", sigAttr: "data-addon-row-sig", getId: (pk) => pk.id,
      getSig: (pk) => `${pk.id}|${pk.state}|${isInst(pk)}|${isUninst(pk)}|${pk.progress?.cancellable !== false}|${Boolean(pk.installed)}|${pk.error || ""}`,
      patchRow: (rowEl, pk) => {
        if (isInst(pk)) patchDownloadProgressBarEl(rowEl.querySelector(".addon-pack-progress"), pk.progress, pk.status_detail || "Downloading…");
      },
      renderRowHtml: (pk, sig) => {
        const inst = isInst(pk), uninst = isUninst(pk);
        const progressHtml = inst ? `<div class="addon-pack-progress">${renderDownloadProgressBarHtml(pk.progress, pk.status_detail || "Downloading…")}</div>` : "";
        const actionHtml = renderPackActionHtml(pk, inst, uninst, pk.progress?.cancellable !== false, fmtPackSize(pk.size_mb));
        return `<div class="addon-row" data-addon-row-id="${escapeHtml(pk.id)}" data-addon-row-sig="${escapeHtml(sig)}"><div class="addon-row-main"><div class="addon-row-title"><span>${escapeHtml(pk.name)}</span>${pk.model ? `<span class="addon-model-id">${escapeHtml(pk.model)}</span>` : ""}</div><div class="addon-row-desc">${escapeHtml(pk.description)}</div>${progressHtml}${pk.error ? `<div class="addon-row-err">${escapeHtml(pk.error)}</div>` : ""}</div><div class="addon-row-actions">${actionHtml}</div></div>`;
      },
    });
  }

  async function toggleModule(modId, enabled) {
    if (!modId || local.busyModules.has(modId)) return;
    local.busyModules.add(modId);
    const sel = `[data-addon-module="${cssEsc(modId)}"]`, target = el("addonsModulesList")?.querySelector(sel);
    const hadFocus = Boolean(target && document.activeElement === target);
    if (target) target.disabled = true; else renderAddonsSection();
    try {
      const { res, data } = await postJson("/api/addons/modules", { modules: { [modId]: enabled } });
      if (!res.ok) return showToast(formatApiDetail(data.detail, "Could not update add-on module."));
      applyStatusSnapshot({ addons: data });
    } catch (err) {
      toastNetErr("Could not update add-on module", err);
    } finally {
      local.busyModules.delete(modId);
      renderAddonsSection();
      if (hadFocus) el("addonsModulesList")?.querySelector(sel)?.focus?.();
    }
  }

  async function runPackOp(packId, { op, url, method, startToast, okToast, okMs, failFallback, errPrefix, background = false }) {
    if (!packId || !sharedPackOps.begin(packId, op)) return false;
    if (startToast) showToast(startToast, 3000);
    let refreshedFromResponse = false, runningInBackground = false;
    try {
      const { res, data } = await apiJson(url, { method });
      if (applyAddonsResponse(data)) refreshedFromResponse = true;
      if (!res.ok) { showToast(formatApiDetail(data.detail, failFallback(res.status)), 4000); return false; }
      const pk = (local.addons?.packs || []).find((p) => p.id === packId);
      if (background && pk?.state === "installing") { runningInBackground = true; renderAddonsSection(); return true; }
      if (!background && okToast) showToast(okToast, okMs);
      return true;
    } catch (err) {
      toastNetErr(errPrefix, err);
      return false;
    } finally {
      if (!runningInBackground) {
        const pk = (local.addons?.packs || []).find((p) => p.id === packId);
        if (pk?.state !== "installing" && pk?.state !== "uninstalling") sharedPackOps.end(packId);
      }
      if (!refreshedFromResponse) await refreshAddons();
    }
  }

  function installPack(packId) {
    const label = (local.addons?.packs || []).find((p) => p.id === packId)?.name || String(packId || "").replace(/_/g, " ");
    return runPackOp(packId, {
      op: "installing", url: `/api/addons/${encodeURIComponent(packId)}/install?background=true`, method: "POST",
      startToast: `Downloading ${label} in the background…`, okToast: `${label} installed and ready.`, okMs: 2400,
      failFallback: (s) => `Install failed (${s})`, errPrefix: "Install failed", background: true,
    });
  }
  async function cancelPack(packId) {
    if (!packId) return false;
    try {
      const { res, data } = await apiJson(`/api/addons/${encodeURIComponent(packId)}/cancel`, { method: "POST" });
      applyAddonsResponse(data);
      if (!res.ok) { showToast(formatApiDetail(data.detail, "Could not cancel download."), 3200); return false; }
      showToast("Cancelling download…", 2000);
      return true;
    } catch (err) {
      toastNetErr("Cancel failed", err);
      return false;
    }
  }
  const uninstallPack = (packId) => runPackOp(packId, {
    op: "uninstalling", url: `/api/addons/${encodeURIComponent(packId)}`, method: "DELETE",
    okToast: "Add-on removed from local cache.", okMs: 2200,
    failFallback: () => "Could not remove add-on.", errPrefix: "Remove failed",
  });
  const getStateSnapshot = () => ({
    activeTab: local.activeTab, banksState: local.banksState, redactionBusy: redactionCoord.busy,
    redactionEpoch: redactionCoord.epoch, redactionPendingCount: redactionCoord.pendingCount,
    busyResumeMutation: local.busyResumeMutation, busyJdImport: local.busyJdImport, packOps: sharedPackOps.snapshot(),
  });

  /* ---------------- Event Binding ---------------- */

  function applyRoleChoice(jd, summary = null) {
    if (!jd || typeof onRoleApply !== "function") return;
    onRoleApply(jd);
    renderProfileSummaryIndicators(summary);
    showToast(`Role set to ${jd.title}.`, 1800);
  }

  function bindEvents() {
    const on = (id, ev, fn) => el(id)?.addEventListener(ev, fn);
    const onAll = (ids, ev, fn) => ids.forEach((id) => on(id, ev, fn));
    const onEnter = (id, fn) => on(id, "keydown", (ev) => { if (ev.key === "Enter") { ev.preventDefault(); fn(); } });
    const onClosest = (id, evName, handlers) => on(id, evName, (ev) => {
      for (const [attr, fn] of handlers) {
        const node = ev.target.closest(`[${attr}]`);
        if (node) return fn(node.getAttribute(attr), node);
      }
    });

    onAll(["profileBtn", "homeEditProfileBtn"], "click", () => openProfileModal("resume"));
    onAll(["closeProfileBtn", "doneProfileBtn"], "click", () => setModalState("none"));
    on("profileModal", "click", (ev) => { if (ev.target === el("profileModal")) setModalState("none"); });
    on("homeApplyJdRoleBtn", "click", () => applyRoleChoice(state.profileSummary?.active_jd, state.profileSummary));
    on("setupRoleInput", "input", () => {
      local.roleEditedByHand = true;
      if (state.profileSummary) renderProfileSummaryIndicators(state.profileSummary);
    });
    document.querySelectorAll("[data-profile-tab]").forEach((btn) =>
      btn.addEventListener("click", () => setProfileTab(btn.getAttribute("data-profile-tab")))
    );

    const fileInput = el("resumeFileInput"), dropzone = el("resumeDropzone");
    onAll(["resumeChooseFileBtn", "resumeReplaceBtn"], "click", () => fileInput?.click());
    fileInput?.addEventListener("change", () => { if (fileInput.files?.[0]) { uploadResumeFile(fileInput.files[0]); fileInput.value = ""; } });
    if (dropzone) {
      dropzone.addEventListener("dragover", (ev) => { ev.preventDefault(); dropzone.classList.add("is-dragover"); });
      dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
      dropzone.addEventListener("drop", (ev) => { ev.preventDefault(); dropzone.classList.remove("is-dragover"); if (ev.dataTransfer?.files?.[0]) uploadResumeFile(ev.dataTransfer.files[0]); });
    }
    on("resumeTogglePasteBtn", "click", () => { local.pasteResumeOpen = !local.pasteResumeOpen; renderResumeTab(); });
    on("resumeSubmitPasteBtn", "click", submitPastedResume);
    on("resumeDeleteBtn", "click", deleteResume);
    on("installRampartQuickBtn", "click", () => installPack("rampart_pii"));
    on("prefKeepLocation", "change", (ev) => enqueueRedaction({ type: "prefs", payload: { keep_location: ev.target.checked } }));
    on("prefHideOrgs", "change", (ev) => enqueueRedaction({ type: "prefs", payload: { hide_employers_and_schools: ev.target.checked } }));
    on("prefApplyCustomBtn", "click", saveCustomTerms);
    onEnter("prefCustomTerms", saveCustomTerms);
    onClosest("resumePiiChips", "click", [["data-toggle-span-id", toggleSpanRedaction]]);

    on("jdImportBtn", "click", importJobListing);
    onEnter("jdUrlInput", importJobListing);
    on("jdTogglePasteBtn", "click", () => { local.pasteJdOpen = !local.pasteJdOpen; renderJdTab(); });
    onClosest("jdListContainer", "click", [
      ["data-jd-select", selectJobListing],
      ["data-jd-apply-role", (id) => applyRoleChoice((local.profile?.job_listings || []).find((j) => j.id === id))],
      ["data-jd-toggle", (id) => { local.expandedJdId = local.expandedJdId === id ? null : id; renderJdTab(); }],
      ["data-jd-delete", deleteJobListing],
    ]);

    [["bankCategorySelect", "bankCategory"], ["bankLevelSelect", "bankLevel"], ["bankMatchJdCheckbox", "bankMatchJd", true]].forEach(
      ([id, key, bool]) => on(id, "change", (ev) => { local[key] = bool ? Boolean(ev.target.checked) : ev.target.value; loadBanks(); })
    );
    onClosest("banksListContainer", "click", [
      ["data-retry-banks", loadBanks],
      ["data-bank-practice", (id, btn) => {
        if (typeof onPracticeQuestion !== "function") return;
        btn.disabled = true;
        Promise.resolve(onPracticeQuestion({ id, category: btn.getAttribute("data-bank-category") || "", title: btn.getAttribute("data-bank-title") || "" }))
          .catch(() => false).then(() => { if (btn.isConnected) btn.disabled = false; });
      }],
    ]);
    onClosest("addonsModulesList", "change", [["data-addon-module", (id, chk) => toggleModule(id, Boolean(chk.checked))]]);
    onClosest("addonsPacksList", "click", [["data-addon-install", installPack], ["data-addon-cancel", cancelPack], ["data-addon-uninstall", uninstallPack]]);
  }

  bindEvents();
  return {
    isResumeUpdating: () => local.busyResumeMutation || redactionCoord.busy,
    applyStatusSnapshot, syncPackOpsFromAddons, openProfileModal, refreshProfile, refreshAddons,
    renderAddonsSection, installPack, cancelPack, getStateSnapshot,
    syncHomeJdTarget: () => { if (state.profileSummary) renderProfileSummaryIndicators(state.profileSummary); },
    getProfile: () => local.profile,
    getAddons: () => local.addons,
  };
}
