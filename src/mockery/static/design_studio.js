/* System Design Whiteboard Studio
 * Offline SVG architecture canvas registered as a Practice Studio plugin (Light & Dark modes).
 */
import { createMachine } from "./state_machines.js";

const CANVAS_W = 920, CANVAS_H = 420, CANVAS_BLEED = 2400;
const NODE_W = 148, NODE_H = 58, GRID_STEP = 12;
const MAX_NODES = 50, MAX_EDGES = 100, MAX_HISTORY = 40;
const MAX_SUMMARY_COMP_CHARS = 3400, MAX_SUMMARY_FLOW_CHARS = 2400;
const MAX_DESIGN_NOTES_CHARS = 16000;

const NODE_SPECS = [
  ["client", "Client", "CLI", "Web / Mobile Client", "Browser / App", "cli user users browser web mobile app frontend"],
  ["gateway", "API Gateway", "GW", "API Gateway / LB", "Auth · Rate Limit", "lb load_balancer loadbalancer api_gateway apigateway proxy edge router ingress"],
  ["service", "Service", "SVC", "Core Service", "Stateless API", "svc api server backend microservice"],
  ["database", "Database", "DB", "Primary DB", "Postgres / Sharded", "db sql nosql postgres postgresql mysql datastore data_store store table rdbms dynamodb mongodb cassandra"],
  ["cache", "Cache", "CACHE", "Redis Cache", "Sub-ms reads", "redis memcached memcache kv kv_store"],
  ["queue", "Queue", "MQ", "Event Stream", "Kafka / Streams", "mq kafka stream streams pubsub pub_sub bus event_bus message_queue sqs topic"],
  ["storage", "Storage / CDN", "CDN", "Object Store / CDN", "S3 + Edge", "cdn s3 blob blob_store object_store object_storage bucket files"],
  ["worker", "Worker / LLM", "AI", "Async Worker", "Inference / Jobs", "ai llm model ml job jobs cron consumer inference"],
  ["note", "Note", "NOTE", "Capacity / Trade-off", "10k RPS · p99 < 100ms", "comment annotation text label"],
];

export const NODE_TYPES = NODE_SPECS.map(([type, label, badge, defaultTitle, defaultNote]) => ({
  type, label, badge, defaultTitle, defaultNote,
}));
const NODE_TYPE_MAP = new Map(NODE_TYPES.map((t) => [t.type, t]));
const NODE_TYPE_ALIASES = new Map(NODE_SPECS.flatMap(([type, , , , , words]) => words.split(" ").map((w) => [w, type])));

const INVALID_XML_RE = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\ufffe\uffff]|[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/g;
const XML_ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const clampNodeX = (x) => clamp(x, 12, CANVAS_W - NODE_W - 12);
const clampNodeY = (y) => clamp(y, 12, CANVAS_H - NODE_H - 12);
const snap = (v) => Math.round(v / GRID_STEP) * GRID_STEP;
const shortLocalId = (p) => `${p}_${Math.random().toString(36).slice(2, 8)}`;
const safeStr = (val, fb = "") =>
  typeof val === "string" ? val.replace(INVALID_XML_RE, "")
    : (typeof val === "number" && Number.isFinite(val)) || typeof val === "boolean" ? String(val) : fb;
const safeNum = (val, fb) => {
  const n = typeof val === "number" ? val : typeof val === "string" && val.trim() ? Number(val.trim()) : NaN;
  return Number.isFinite(n) ? n : fb;
};
const clipChars = (text, max, ellipsis = false) => {
  const clean = ellipsis ? safeStr(text).trim() : safeStr(text), chars = Array.from(clean);
  if (chars.length <= max) return clean;
  return ellipsis ? `${chars.slice(0, Math.max(1, max - 1)).join("")}…` : chars.slice(0, Math.max(0, max)).join("");
};
const xmlEscape = (text) => safeStr(text).replace(/[&<>"']/g, (c) => XML_ESC[c]);

export function resolveNodeType(rawType) {
  const raw = typeof rawType === "string" ? rawType : "";
  if (NODE_TYPE_MAP.has(raw)) return raw;
  const key = raw.trim().toLowerCase().replace(/[\s-]+/g, "_");
  return NODE_TYPE_MAP.has(key) ? key : NODE_TYPE_ALIASES.get(key) || "service";
}

export function normalizeDiagramGraph(raw) {
  const safe = { version: 1, nodes: [], edges: [] };
  if (!raw || typeof raw !== "object") return safe;
  const seenNodes = new Set();
  for (const n of Array.isArray(raw.nodes) ? raw.nodes : []) {
    if (!n || typeof n !== "object" || safe.nodes.length >= MAX_NODES) continue;
    const id = clipChars(safeStr(n.id).trim() || shortLocalId("n"), 40);
    if (!id || seenNodes.has(id)) continue;
    seenNodes.add(id);
    const type = resolveNodeType(safeStr(n.type)), meta = NODE_TYPE_MAP.get(type);
    safe.nodes.push({
      id, type,
      label: clipChars(safeStr(n.label, meta.defaultTitle).trim(), 80) || meta.defaultTitle,
      note: clipChars(safeStr(n.note, "").trim(), 140),
      x: clampNodeX(Math.round(safeNum(n.x, 60))), y: clampNodeY(Math.round(safeNum(n.y, 60))),
    });
  }
  const seenEdges = new Set(), seenPairs = new Set();
  for (const e of Array.isArray(raw.edges) ? raw.edges : []) {
    if (!e || typeof e !== "object" || safe.edges.length >= MAX_EDGES) continue;
    const from = safeStr(e.from), to = safeStr(e.to), pair = `${from}->${to}`;
    const id = clipChars(safeStr(e.id).trim() || shortLocalId("e"), 40);
    if (!id || !seenNodes.has(from) || !seenNodes.has(to) || from === to || seenPairs.has(pair) || seenEdges.has(id)) continue;
    seenEdges.add(id);
    seenPairs.add(pair);
    safe.edges.push({ id, from, to, label: clipChars(safeStr(e.label, "").trim(), 60) });
  }
  return safe;
}

function buildBudgetSection(heading, lines, budget, noun) {
  const out = [heading];
  let used = heading.length + 1, omitted = 0;
  for (const line of lines) {
    if (used + line.length + 1 > budget) omitted += 1;
    else { out.push(line); used += line.length + 1; }
  }
  if (omitted > 0) out.push(`- … (+${omitted} more ${noun}${omitted === 1 ? "" : "s"})`);
  return out;
}
export function serializeDiagramSummary(graph) {
  const g = normalizeDiagramGraph(graph);
  if (!g.nodes.length) return "System Design Whiteboard is currently empty (0 components).";
  const byId = new Map(g.nodes.map((n) => [n.id, n]));
  const comps = g.nodes.map((n) => `- [${(NODE_TYPE_MAP.get(n.type) || NODE_TYPES[2]).label}] ${n.label}${n.note ? ` — ${n.note}` : ""}`);
  const out = [`System Design Whiteboard (${g.nodes.length} components, ${g.edges.length} connections):`, ...buildBudgetSection("Components:", comps, MAX_SUMMARY_COMP_CHARS, "component")];
  if (g.edges.length) {
    const flows = g.edges.map((e) => (byId.has(e.from) && byId.has(e.to) ? `- ${byId.get(e.from).label} -> ${byId.get(e.to).label}${e.label ? ` (${e.label})` : ""}` : null)).filter(Boolean);
    out.push(...buildBudgetSection("Data Flows:", flows, MAX_SUMMARY_FLOW_CHARS, "flow"));
  }
  return out.join("\n");
}

const STARTER_TEMPLATES = [
  [/stream|assistant|claude|llm/, [
    ["n_cli", "client", "Web Workspace", "SSE client + Artifact sandbox", 36, 168],
    ["n_gw", "gateway", "Edge Gateway", "Auth · Rate limits · Sticky SSE", 240, 168],
    ["n_orch", "service", "Chat Orchestrator", "Context assembly + Tool router", 444, 96],
    ["n_llm", "worker", "Inference Pool", "Token streaming + KV affinity", 696, 60],
    ["n_buf", "queue", "Stream Buffer", "Redis Streams (resumable offset)", 696, 192],
    ["n_db", "database", "Conversation DB", "Branching message tree", 444, 276],
  ], [["n_cli", "n_gw", "HTTPS / SSE"], ["n_gw", "n_orch", "Prompt + cursor"], ["n_orch", "n_llm", "gRPC stream"], ["n_llm", "n_buf", "Token chunks"], ["n_buf", "n_gw", "Fan-out / resume"], ["n_orch", "n_db", "Persist turns"]]],
  [/collab|editor|docs/, [
    ["n_cli", "client", "Editor Clients", "Local CRDT + Optimistic UI", 36, 168],
    ["n_gw", "gateway", "WS Gateway", "Sticky routing by doc_id", 240, 168],
    ["n_room", "service", "Doc Room Server", "Merge ops + Presence fan-out", 456, 108],
    ["n_cache", "cache", "Presence Store", "Ephemeral cursors (Redis)", 696, 72],
    ["n_db", "database", "Op Log + Snapshots", "Durable ops & version history", 696, 228],
  ], [["n_cli", "n_gw", "WebSocket"], ["n_gw", "n_room", "Doc room"], ["n_room", "n_cache", "Cursors"], ["n_room", "n_db", "Append & compact"]]],
  [null, [
    ["n_cli", "client", "Client Apps", "Web & Mobile", 36, 168],
    ["n_gw", "gateway", "API Gateway", "TLS · Auth · Rate Limit", 240, 168],
    ["n_svc", "service", "Core Service", "Stateless replicas", 456, 168],
    ["n_cache", "cache", "Redis Cache", "Hot read path", 696, 84],
    ["n_db", "database", "Primary DB", "Durable store + replicas", 696, 240],
  ], [["n_cli", "n_gw", "HTTPS"], ["n_gw", "n_svc", "gRPC / REST"], ["n_svc", "n_cache", "Read-through"], ["n_svc", "n_db", "Write / Fallback"]]],
];

export function createStarterGraph(question = null) {
  const title = `${question?.title || ""} ${question?.prompt || ""}`.toLowerCase();
  const [, nodes, edges] = STARTER_TEMPLATES.find(([re]) => !re || re.test(title));
  return normalizeDiagramGraph({
    version: 1,
    nodes: nodes.map(([id, type, label, note, x, y]) => ({ id, type, label, note, x, y })),
    edges: edges.map(([from, to, label], i) => ({ id: `e_${i + 1}`, from, to, label })),
  });
}

/* ---------------- Edge routing & label placement ---------------- */

const EDGE_TIP_GAP = 4.5, EDGE_ARROW_ROOM = 8, EDGE_MIN_LEG = 20, EDGE_CORNER_R = 8;
const EDGE_LANE = 7, EDGE_LABEL_H = 17, EDGE_LABEL_PAD_X = 7;
const EDGE_LABEL_FONT = '500 10px -apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", sans-serif';
const nodeRect = (n) => ({ x1: n.x, y1: n.y, x2: n.x + NODE_W, y2: n.y + NODE_H, cx: n.x + NODE_W / 2, cy: n.y + NODE_H / 2 });
const rectsOverlap = (r, o, pad = 0) => r.x1 < o.x2 + pad && r.x2 > o.x1 - pad && r.y1 < o.y2 + pad && r.y2 > o.y1 - pad;

function segmentHitsRect(p, q, r) {
  let t0 = 0, t1 = 1;
  const dx = q.x - p.x, dy = q.y - p.y;
  for (const [den, num] of [[-dx, p.x - r.x1], [dx, r.x2 - p.x], [-dy, p.y - r.y1], [dy, r.y2 - p.y]]) {
    if (den === 0) { if (num < 0) return false; continue; }
    const t = num / den;
    if (den < 0) { if (t > t1) return false; t0 = Math.max(t0, t); }
    else { if (t < t0) return false; t1 = Math.min(t1, t); }
  }
  return true;
}

export function routeEdge(a, b, { paired = false, obstacles = [] } = {}) {
  const A = nodeRect(a), B = nodeRect(b);
  const dx = B.cx - A.cx, dy = B.cy - A.cy, right = dx >= 0, down = dy >= 0;
  const gapX = Math.abs(dx) - NODE_W, gapY = Math.abs(dy) - NODE_H, lane = paired ? EDGE_LANE : 0;
  const straightH = () => {
    const y = (Math.max(A.y1, B.y1) + Math.min(A.y2, B.y2)) / 2 + (right ? -1 : 1) * Math.min(lane, Math.max(0, -gapY / 2 - 4));
    return [{ x: right ? A.x2 : A.x1, y }, { x: right ? B.x1 - EDGE_TIP_GAP : B.x2 + EDGE_TIP_GAP, y }];
  };
  const straightV = () => {
    const x = (Math.max(A.x1, B.x1) + Math.min(A.x2, B.x2)) / 2 + (down ? 1 : -1) * Math.min(lane, Math.max(0, -gapX / 2 - 4));
    return [{ x, y: down ? A.y2 : A.y1 }, { x, y: down ? B.y1 - EDGE_TIP_GAP : B.y2 + EDGE_TIP_GAP }];
  };
  if (gapX > 0 && -gapY >= NODE_H / 2) return straightH();
  if (gapY > 0 && -gapX >= NODE_W / 2) return straightV();

  if (Math.abs(dx) - NODE_W / 2 - EDGE_TIP_GAP >= EDGE_MIN_LEG && Math.abs(dy) - NODE_H / 2 - EDGE_TIP_GAP >= EDGE_MIN_LEG) {
    const viaSide = [{ x: A.cx, y: down ? A.y2 : A.y1 }, { x: A.cx, y: B.cy }, { x: right ? B.x1 - EDGE_TIP_GAP : B.x2 + EDGE_TIP_GAP, y: B.cy }];
    if (paired) return viaSide;
    const viaTop = [{ x: right ? A.x2 : A.x1, y: A.cy }, { x: B.cx, y: A.cy }, { x: B.cx, y: down ? B.y1 - EDGE_TIP_GAP : B.y2 + EDGE_TIP_GAP }];
    const others = obstacles.filter((o) => !(o.x1 === A.x1 && o.y1 === A.y1) && !(o.x1 === B.x1 && o.y1 === B.y1));
    const crossings = (pts) => others.reduce((n, o) => {
      const air = { x1: o.x1 - 6, y1: o.y1 - 6, x2: o.x2 + 6, y2: o.y2 + 6 };
      return n + (segmentHitsRect(pts[0], pts[1], air) || segmentHitsRect(pts[1], pts[2], air) ? 1 : 0);
    }, 0);
    return crossings(viaTop) < crossings(viaSide) ? viaTop : viaSide;
  }
  if (gapY > 0 && -gapX >= 16) return straightV();
  if (gapX > 0 && -gapY >= 10) return straightH();

  const clip = (from, box, pad) => {
    const ddx = box.cx - from.cx, ddy = box.cy - from.cy;
    if (Math.abs(ddx) < 0.001 && Math.abs(ddy) < 0.001) return { x: box.cx, y: box.cy };
    const t = Math.min(1, Math.abs(ddx) > 0.001 ? (NODE_W / 2 + pad) / Math.abs(ddx) : Infinity, Math.abs(ddy) > 0.001 ? (NODE_H / 2 + pad) / Math.abs(ddy) : Infinity);
    return { x: box.cx - ddx * t, y: box.cy - ddy * t };
  };
  const dist = Math.hypot(dx, dy) || 1, sx = (dy / dist) * lane, sy = (-dx / dist) * lane;
  const start = clip(B, A, 0), end = clip(A, B, EDGE_TIP_GAP);
  return [{ x: start.x + sx, y: start.y + sy }, { x: end.x + sx, y: end.y + sy }];
}

export function edgePathD(pts) {
  const f = (n) => n.toFixed(1);
  let d = `M ${f(pts[0].x)} ${f(pts[0].y)}`;
  for (let i = 1; i < pts.length; i++) {
    const p = pts[i], prev = pts[i - 1], next = pts[i + 1];
    if (!next) return `${d} L ${f(p.x)} ${f(p.y)}`;
    const inLen = Math.hypot(p.x - prev.x, p.y - prev.y) || 1;
    const outLen = Math.hypot(next.x - p.x, next.y - p.y) || 1;
    const r = Math.max(0, Math.min(EDGE_CORNER_R, inLen / 2, i === pts.length - 2 ? outLen - EDGE_ARROW_ROOM : outLen / 2));
    d += ` L ${f(p.x - ((p.x - prev.x) / inLen) * r)} ${f(p.y - ((p.y - prev.y) / inLen) * r)} Q ${f(p.x)} ${f(p.y)} ${f(p.x + ((next.x - p.x) / outLen) * r)} ${f(p.y + ((next.y - p.y) / outLen) * r)}`;
  }
  return d;
}

export function placeEdgeLabel(pts, w, h, { boxes = [], labels = [], lines = [] } = {}) {
  const legs = [];
  for (let i = 0; i < pts.length - 1; i++) {
    const p = pts[i], q = pts[i + 1], len = Math.hypot(q.x - p.x, q.y - p.y);
    if (len < 1) continue;
    const ux = (q.x - p.x) / len, uy = (q.y - p.y) / len;
    const cover = Math.min(Math.abs(ux) > 0.01 ? w / Math.abs(ux) : Infinity, Math.abs(uy) > 0.01 ? h / Math.abs(uy) : Infinity);
    const tail = i === pts.length - 2 ? EDGE_ARROW_ROOM + 5 : 5, lo = cover / 2 + 5;
    legs.push({ p, ux, uy, len, lo, room: len - cover / 2 - tail - lo });
  }
  if (!legs.length) {
    const last = pts[pts.length - 1];
    return { x: (pts[0].x + last.x) / 2, y: (pts[0].y + last.y) / 2 };
  }
  legs.sort((s, t) => t.room - s.room);
  const at = (leg, along, off = 0) => ({ x: leg.p.x + leg.ux * along - leg.uy * off, y: leg.p.y + leg.uy * along + leg.ux * off });
  const candidates = [];
  for (const leg of legs) {
    if (leg.room >= 0) for (const frac of [0.5, 0.15, 0.85]) candidates.push({ ...at(leg, leg.lo + leg.room * frac), away: 0 });
  }
  for (let step = 0; step <= 12; step++) {
    for (const leg of legs) {
      const off = (Math.abs(leg.uy) * w) / 2 + (Math.abs(leg.ux) * h) / 2 + 5 + step * 3;
      const sides = [at(leg, leg.len / 2, -off), at(leg, leg.len / 2, off)].sort((m, n) => m.y - n.y || n.x - m.x);
      for (const side of sides) candidates.push({ ...side, away: step });
    }
  }
  let best = candidates[0], bestCost = Infinity;
  candidates.forEach((c, idx) => {
    const r = { x1: c.x - w / 2, y1: c.y - h / 2, x2: c.x + w / 2, y2: c.y + h / 2 };
    const near = { x1: r.x1 - 2, y1: r.y1 - 2, x2: r.x2 + 2, y2: r.y2 + 2 };
    let cost = idx * 0.005 + c.away + (r.x1 < 2 || r.y1 < 2 || r.x2 > CANVAS_W - 2 || r.y2 > CANVAS_H - 2 ? 100 : 0);
    for (const box of boxes) cost += rectsOverlap(r, box, 1) ? 100 : rectsOverlap(r, box, 3) ? 1 : 0;
    for (const lbl of labels) if (rectsOverlap(r, lbl, 2)) cost += 60;
    for (const [p, q] of lines) if (segmentHitsRect(p, q, near)) cost += 25;
    if (cost < bestCost) { best = c; bestCost = cost; }
  });
  return { x: best.x, y: best.y };
}

let edgeLabelMeasureCtx;
function edgeLabelWidth(text) {
  if (edgeLabelMeasureCtx === undefined) {
    try {
      edgeLabelMeasureCtx = document.createElement("canvas").getContext("2d");
      if (edgeLabelMeasureCtx) edgeLabelMeasureCtx.font = EDGE_LABEL_FONT;
    } catch { edgeLabelMeasureCtx = null; }
  }
  return Math.ceil(edgeLabelMeasureCtx ? edgeLabelMeasureCtx.measureText(text).width : Array.from(text).length * 5.9) + EDGE_LABEL_PAD_X * 2;
}

/* ---------------- Discriminated Interaction State Machine ---------------- */

export const createDesignInteractionState = () => ({ mode: "idle" });
export function getSelectedFromInteraction(interaction) {
  if (interaction?.mode === "selected") return { kind: interaction.kind, id: interaction.id };
  if (interaction?.mode === "dragging") return { kind: "node", id: interaction.nodeId };
  return null;
}

const selState = (kind, id) => ({ mode: "selected", kind, id, textEditDirty: false });
const INTERACTION_REDUCERS = {
  SELECT_TOOL: (cur) => (cur.mode === "connecting" ? { mode: "idle" } : cur),
  START_CONNECT: (cur, a) => (cur.mode === "dragging" ? cur : { mode: "connecting", fromId: a.fromId || null }),
  SET_CONNECT_SOURCE: (cur, a) => {
    if (cur.mode !== "connecting") return cur;
    const next = a.fromId || null;
    return { mode: "connecting", fromId: cur.fromId && cur.fromId === next ? null : next };
  },
  CANCEL_CONNECT: (cur) => (cur.mode === "connecting" ? { mode: "idle" } : cur),
  SELECT_ITEM: (cur, a) => (cur.mode === "dragging" || (a.kind !== "node" && a.kind !== "edge") || !a.id ? cur : selState(a.kind, a.id)),
  MARK_TEXT_DIRTY: (cur) => (cur.mode === "selected" && !cur.textEditDirty ? { ...cur, textEditDirty: true } : cur),
  CLEAR_TEXT_DIRTY: (cur) => (cur.mode === "selected" && cur.textEditDirty ? { ...cur, textEditDirty: false } : cur),
  DESELECT: (cur) => (cur.mode === "selected" ? { mode: "idle" } : cur.mode === "connecting" ? { mode: "connecting", fromId: null } : cur),
  START_DRAG: (cur, a) =>
    (cur.mode !== "idle" && cur.mode !== "selected") || !a.nodeId
      ? cur
      : { mode: "dragging", nodeId: a.nodeId, pointerId: a.pointerId, captureEl: a.captureEl || null, offsetX: a.offsetX || 0, offsetY: a.offsetY || 0, startX: a.startX || 0, startY: a.startY || 0, moved: false, snapshot: a.snapshot || null },
  MOVE_DRAG: (cur, a) => (cur.mode === "dragging" && cur.pointerId === a.pointerId && !cur.moved ? { ...cur, moved: true } : cur),
  COMMIT_DRAG: (cur, a) => (cur.mode === "dragging" && cur.pointerId === a.pointerId ? selState("node", cur.nodeId) : cur),
  CANCEL_DRAG: (cur, a) => (cur.mode !== "dragging" || (a.pointerId != null && cur.pointerId !== a.pointerId) ? cur : selState("node", cur.nodeId)),
  RESET_IDLE: () => ({ mode: "idle" }),
};

export function reduceDesignInteraction(current, action) {
  const cur = current && typeof current === "object" && current.mode ? current : { mode: "idle" };
  const act = action && typeof action === "object" ? action : {};
  return INTERACTION_REDUCERS[act.type] ? INTERACTION_REDUCERS[act.type](cur, act) : cur;
}

export function deriveDesignAllowedActions({ interaction, nodeCount = 0, edgeCount = 0, historyLen = 0, futureLen = 0, hasNotes = false }) {
  const mode = interaction?.mode || "idle";
  if (mode === "dragging") return ["move_node", "commit_drag", "cancel_drag"];
  const actions = mode === "connecting" ? ["pick_connect_node", "cancel_connect"] : ["start_connect"];
  if (nodeCount < MAX_NODES) actions.push("add_node");
  if (mode === "selected") {
    actions.push("edit_selected", "delete_selected", "deselect");
    if (interaction?.kind === "edge") actions.push("reverse_edge");
  }
  if (historyLen > 0) actions.push("undo");
  if (futureLen > 0) actions.push("redo");
  actions.push("load_starter_template", "export_png");
  if (nodeCount > 0 || edgeCount > 0) actions.push("clear_canvas");
  if (nodeCount > 0 || hasNotes) actions.push("ask_ai_review");
  return actions;
}

/* ---------------- System Design Studio Plugin ---------------- */

const INSPECTOR_EDIT_FIELDS = [
  ["[data-sd-edit-label]", "node", "label", 80, "edit_label"],
  ["[data-sd-edit-note]", "node", "note", 140, "edit_note"],
  ["[data-sd-edit-edge-label]", "edge", "label", 60, "edit_edge_label"],
];
const INSPECTOR_INPUT_SEL = INSPECTOR_EDIT_FIELDS.map(([sel]) => sel).join(", ");
const EXPORT_CSS_VARS = [
  ["bg", "--bg", "#faf8f4"], ["raised", "--raised", "#ffffff"], ["ink", "--ink", "#1b1917"],
  ["ink2", "--ink-2", "#57534e"], ["ink3", "--ink-3", "#78716c"],
  ["lineStrong", "--line-strong", "#d6d3d1"], ["accent", "--accent", "#1c1917"],
];
const svgIcon = (body, size = 14, cls = "") =>
  `<svg${cls ? ` class="${cls}"` : ""} viewBox="0 0 16 16" width="${size}" height="${size}" aria-hidden="true">${body}</svg>`;
const svgStroke = (d, cap = false) =>
  `<path d="${d}" fill="none" stroke="currentColor" stroke-width="1.4"${cap ? ' stroke-linecap="round"' : ""} stroke-linejoin="round"/>`;
const SD_ICONS = {
  reviewHtml: svgIcon('<path d="M8 1.6l1.5 4.1 4.1 1.5-4.1 1.5L8 12.8 6.5 8.7 2.4 7.2l4.1-1.5z" fill="currentColor"/>', 12, "sd-review-glyph"),
  selectHtml: svgIcon(svgStroke("M3.2 2.2l9.4 4.6-4 1.3-1.4 4z"), 13),
  connectHtml: svgIcon(svgStroke("M2.5 12.5l9-9M7 3.2h4.8V8", true), 13),
  undoHtml: svgIcon(svgStroke("M5.6 3.4L2.6 6.4l3 3M2.9 6.4h6.2a3.6 3.6 0 010 7.2H6.4", true)),
  redoHtml: svgIcon(svgStroke("M10.4 3.4l3 3-3 3M13.1 6.4H6.9a3.6 3.6 0 000 7.2h2.7", true)),
  moreHtml: svgIcon('<circle cx="3.5" cy="8" r="1.2" fill="currentColor"/><circle cx="8" cy="8" r="1.2" fill="currentColor"/><circle cx="12.5" cy="8" r="1.2" fill="currentColor"/>'),
};
const buildExportCss = (v) =>
  `.sd-bg-rect{fill:${v.bg}}.sd-artboard{fill:none;stroke:none}.sd-grid-dot{fill:${v.lineStrong};opacity:.45}` +
  `.sd-node-box{fill:${v.raised};stroke:${v.lineStrong};stroke-width:1.4}.sd-node-badge-bg{fill:${v.bg};stroke:${v.lineStrong};stroke-width:1}` +
  `.sd-node-badge-txt{fill:${v.ink3};font:700 8.5px ui-monospace,Menlo,monospace}` +
  `.sd-node-title{fill:${v.ink};font:600 12px -apple-system,BlinkMacSystemFont,sans-serif}` +
  `.sd-node-note{fill:${v.ink2};font:400 10px -apple-system,BlinkMacSystemFont,sans-serif}` +
  `.sd-edge-hit{stroke:transparent}.sd-edge-line{stroke:${v.ink2};stroke-width:1.6}` +
  `.sd-arrow-fill{fill:${v.ink2}}.sd-arrow-fill-sel{fill:${v.accent}}` +
  `.sd-edge-label-bg{fill:${v.bg};stroke:${v.lineStrong};stroke-width:1}.sd-edge-label{fill:${v.ink2};font:500 10px -apple-system,BlinkMacSystemFont,sans-serif}`;

const arrowMarker = (id, cls) =>
  `<marker id="${id}" viewBox="0 0 10 10" refX="7" refY="5" markerUnits="userSpaceOnUse" markerWidth="10.4" markerHeight="10.4" orient="auto-start-reverse"><path d="M 0 1.2 L 10 5 L 0 8.8 z" class="${cls}"></path></marker>`;

function renderShellHtml({ paletteButtons, gridId, markerId, markerSelId }) {
  return `<div class="sd-studio" data-sd-root>
    <div class="sd-header">
      <div class="sd-header-left"><span class="practice-kicker">Whiteboard</span><span class="sd-count-pill" data-sd-count>0 components · 0 flows</span></div>
      <div class="sd-header-actions">
        <button type="button" class="sd-chip-btn" data-sd-notes-toggle aria-expanded="false">Notes · API &amp; Math</button>
        <button type="button" class="sd-chip-btn" data-sd-playbook-toggle>Requirements</button>
        <button type="button" class="btn btn-ink btn-xs sd-review-btn" data-sd-review title="Send your diagram and design notes to your interviewer for feedback">${SD_ICONS.reviewHtml}<span>Ask AI to review</span></button>
      </div>
    </div>
    <div class="sd-playbook hidden" data-sd-playbook></div>
    <div class="sd-notes-panel hidden" data-sd-notes-panel>
      <div class="sd-notes-head"><span class="practice-kicker">API · Schema · Capacity Math</span><span class="sd-notes-meta" data-sd-notes-meta>Shared live with your interviewer</span></div>
      <textarea class="sd-notes-textarea" data-sd-notes rows="5" maxlength="${MAX_DESIGN_NOTES_CHARS}" spellcheck="false" aria-label="System design notes for APIs, schemas, and capacity math" placeholder="APIs: POST /v1/...&#10;Schema: tables, partition keys, indexes&#10;Math: peak QPS, p99 budget, storage/day"></textarea>
    </div>
    <div class="sd-toolbar">
      <div class="sd-mode-group" role="group" aria-label="Whiteboard tool">
        <button type="button" class="sd-tool-btn active" data-sd-tool="select" title="Move and select (V)" aria-label="Move and select">${SD_ICONS.selectHtml}<span>Select</span></button>
        <button type="button" class="sd-tool-btn" data-sd-tool="connect" title="Draw a flow between two components" aria-label="Connect components">${SD_ICONS.connectHtml}<span>Connect</span></button>
      </div>
      <span class="sd-toolbar-rule" aria-hidden="true"></span>
      <div class="sd-palette" role="group" aria-label="Add architecture component">${paletteButtons}</div>
      <span class="sd-toolbar-spacer" aria-hidden="true"></span>
      <div class="sd-history-group" role="group" aria-label="History">
        <button type="button" class="sd-icon-btn" data-sd-undo title="Undo (⌘/Ctrl+Z)" aria-label="Undo" disabled>${SD_ICONS.undoHtml}</button>
        <button type="button" class="sd-icon-btn" data-sd-redo title="Redo (⇧⌘Z)" aria-label="Redo" disabled>${SD_ICONS.redoHtml}</button>
      </div>
      <details class="sd-more" data-sd-pop>
        <summary class="sd-icon-btn" title="More whiteboard actions" aria-label="More whiteboard actions">${SD_ICONS.moreHtml}</summary>
        <div class="sd-more-menu" role="menu">
          <button type="button" class="sd-menu-item" role="menuitem" data-sd-template title="Load a starter architecture blueprint">Start from a template</button>
          <button type="button" class="sd-menu-item" role="menuitem" data-sd-export title="Export whiteboard as PNG">Export as PNG</button>
          <span class="sd-menu-rule" aria-hidden="true"></span>
          <button type="button" class="sd-menu-item is-danger" role="menuitem" data-sd-clear title="Clear whiteboard">Clear whiteboard</button>
        </div>
      </details>
    </div>
    <div class="sd-canvas-wrap">
      <svg class="sd-svg" data-sd-svg tabindex="0" viewBox="0 0 ${CANVAS_W} ${CANVAS_H}" role="application" aria-label="System design architecture canvas">
        <defs>
          <pattern id="${gridId}" width="24" height="24" patternUnits="userSpaceOnUse"><circle cx="1.5" cy="1.5" r="1" class="sd-grid-dot"></circle></pattern>
          ${arrowMarker(markerId, "sd-arrow-fill")}${arrowMarker(markerSelId, "sd-arrow-fill-sel")}
        </defs>
        <rect x="${-CANVAS_BLEED}" y="${-CANVAS_BLEED}" width="${CANVAS_W + CANVAS_BLEED * 2}" height="${CANVAS_H + CANVAS_BLEED * 2}" fill="url(#${gridId})" class="sd-bg-rect" data-sd-bg></rect>
        <rect x="0.5" y="0.5" width="${CANVAS_W - 1}" height="${CANVAS_H - 1}" rx="10" class="sd-artboard" aria-hidden="true"></rect>
        <g data-sd-edges></g><g data-sd-nodes></g>
      </svg>
      <div class="sd-empty-hint hidden" data-sd-empty>
        <span class="sd-empty-title">Start from a blank whiteboard</span>
        <span class="sd-empty-sub">Clarify requirements first, add components above, or</span>
        <button type="button" class="chip-action" data-sd-template>load a starter template</button>
      </div>
    </div>
    <div class="sd-inspector" data-sd-inspector></div>
  </div>`;
}

export function createSystemDesignStudioPlugin({ escapeHtml, showToast, clientMachines = null }) {
  return function mountSystemDesignStudio({ containerEl, session, onWorkspaceChange, onAskAiReview }) {
    const uid = shortLocalId("sd"), markerId = `${uid}_arrow`, markerSelId = `${uid}_arrow_sel`, gridId = `${uid}_grid`;
    const wsCtx = session?.workspace_context;
    const initialNotes = clipChars(safeStr(wsCtx?.design_notes, ""), MAX_DESIGN_NOTES_CHARS);
    const state = {
      session, graph: normalizeDiagramGraph(wsCtx?.diagram_graph), designNotes: initialNotes,
      checkedReqs: new Set(Array.isArray(wsCtx?.checked_requirements) ? wsCtx.checked_requirements.map((r) => safeStr(r).trim()).filter(Boolean) : []),
      interaction: createDesignInteractionState(), history: [], future: [],
      playbookOpen: false, notesOpen: Boolean(initialNotes.trim()), placeCursor: 0, destroyed: false,
    };
    const modeMachine = createMachine({
      name: "designStudio", initial: "idle", registry: clientMachines,
      transitions: { idle: ["selected", "dragging", "connecting"], selected: ["idle", "dragging", "connecting"], dragging: ["selected", "idle"], connecting: ["idle", "selected"] },
    });

    const q = (sel) => containerEl.querySelector(sel);
    const findNode = (id) => state.graph.nodes.find((n) => n.id === id);
    const findEdge = (id) => state.graph.edges.find((e) => e.id === id);
    const currentTool = () => (state.interaction.mode === "connecting" ? "connect" : "select");
    const currentSelected = () => getSelectedFromInteraction(state.interaction);
    const notifyChanged = () => onWorkspaceChange?.();
    const focusCanvas = () => q("[data-sd-svg]")?.focus?.({ preventScroll: true });
    const isActiveDrag = (ev) => state.interaction.mode === "dragging" && ev.pointerId === state.interaction.pointerId;
    const cloneGraph = (g = state.graph) => ({ version: 1, nodes: g.nodes.map((n) => ({ ...n })), edges: g.edges.map((e) => ({ ...e })) });
    const getCurrentQuestion = () => {
      const qs = state.session?.questions || [];
      return qs.length ? qs[Math.min(state.session?.current_question_index || 0, qs.length - 1)] || qs[0] : null;
    };

    function dispatchInteraction(action, reason = null) {
      const prev = state.interaction, next = reduceDesignInteraction(prev, action);
      state.interaction = next;
      if (next.mode !== prev.mode) {
        const meta = { event: action?.type || "interaction", reason };
        if (!modeMachine.transition(next.mode, meta)) modeMachine.reset(next.mode, meta);
      }
      return next;
    }
    const dispatchAndRender = (action, reason, opts) => { dispatchInteraction(action, reason); renderAll(opts); };
    const pushHistory = (snapshot = null) => {
      state.history.push(snapshot || cloneGraph());
      if (state.history.length > MAX_HISTORY) state.history.shift();
      state.future = [];
    };
    const syncToggleChip = (btn, label, open, complete) => {
      if (!btn) return;
      btn.textContent = label;
      btn.classList.toggle("is-open", !!open);
      btn.classList.toggle("is-complete", !!complete);
      btn.setAttribute("aria-expanded", String(!!open));
    };

    function renderPlaybook() {
      const box = q("[data-sd-playbook]");
      if (!box) return;
      const curQ = getCurrentQuestion();
      const reqs = Array.isArray(curQ?.core_requirements) ? curQ.core_requirements : [];
      const dives = Array.isArray(curQ?.deep_dives) ? curQ.deep_dives : [];
      const covered = reqs.filter((r) => state.checkedReqs.has(r)).length;
      syncToggleChip(q("[data-sd-playbook-toggle]"), reqs.length ? `Requirements ${covered}/${reqs.length}` : "Requirements", state.playbookOpen, reqs.length > 0 && covered === reqs.length);
      box.classList.toggle("hidden", !state.playbookOpen);
      if (!state.playbookOpen) return;
      if (!reqs.length && !dives.length) {
        box.innerHTML = `<div class="sd-playbook-empty">Sketch core components, data flows, capacity estimates, and failure modes.</div>`;
        return;
      }
      const reqsHtml = reqs.length ? `<div class="sd-playbook-col"><div class="practice-kicker">Core requirements</div><div class="sd-req-list">${reqs.map((r, i) => `<label class="sd-req-item"><input type="checkbox" class="studio-check" data-sd-req-idx="${i}" ${state.checkedReqs.has(r) ? "checked" : ""} /><span>${escapeHtml(r)}</span></label>`).join("")}</div></div>` : "";
      const divesHtml = dives.length ? `<div class="sd-playbook-col"><details class="sd-dives-spoiler"><summary class="practice-kicker sd-dives-summary">Expected deep dives (spoilers)</summary><ul class="sd-dive-list">${dives.map((d) => `<li>${escapeHtml(d)}</li>`).join("")}</ul></details></div>` : "";
      box.innerHTML = `<div class="sd-playbook-grid">${reqsHtml}${divesHtml}</div>`;
    }
    function renderNotes() {
      const hasNotes = state.designNotes.trim().length > 0;
      syncToggleChip(q("[data-sd-notes-toggle]"), hasNotes ? "Notes · API & Math •" : "Notes · API & Math", state.notesOpen, hasNotes);
      q("[data-sd-notes-panel]")?.classList.toggle("hidden", !state.notesOpen);
      const ta = q("[data-sd-notes]"), metaEl = q("[data-sd-notes-meta]");
      if (ta && document.activeElement !== ta && ta.value !== state.designNotes) ta.value = state.designNotes;
      if (metaEl) metaEl.textContent = hasNotes ? `${state.designNotes.length.toLocaleString()} / ${MAX_DESIGN_NOTES_CHARS.toLocaleString()} chars · synced live` : "Shared live with your interviewer";
    }

    function renderCanvas() {
      const edgesLayer = q("[data-sd-edges]"), nodesLayer = q("[data-sd-nodes]");
      if (!edgesLayer || !nodesLayer) return;
      const { nodes, edges } = state.graph, nodeMap = new Map(nodes.map((n) => [n.id, n]));
      const countEl = q("[data-sd-count]");
      if (countEl) countEl.textContent = `${nodes.length} component${nodes.length === 1 ? "" : "s"} · ${edges.length} flow${edges.length === 1 ? "" : "s"}`;
      q("[data-sd-empty]")?.classList.toggle("hidden", nodes.length > 0);
      const activeTool = currentTool(), selected = currentSelected(), isDragging = state.interaction.mode === "dragging";
      containerEl.querySelectorAll("[data-sd-tool]").forEach((btn) => btn.classList.toggle("active", btn.getAttribute("data-sd-tool") === activeTool));
      q("[data-sd-svg]")?.classList.toggle("is-dragging", isDragging);
      if (q("[data-sd-undo]")) q("[data-sd-undo]").disabled = isDragging || !state.history.length;
      if (q("[data-sd-redo]")) q("[data-sd-redo]").disabled = isDragging || !state.future.length;

      const boxes = nodes.map(nodeRect);
      const routed = edges.map((edge) => {
        const a = nodeMap.get(edge.from), b = nodeMap.get(edge.to);
        return a && b ? { edge, pts: routeEdge(a, b, { paired: edges.some((o) => o.from === edge.to && o.to === edge.from), obstacles: boxes }) } : null;
      }).filter(Boolean);

      const lineMarkup = [], labelMarkup = [], placedLabels = [];
      for (const r of routed) {
        const e = r.edge, isSel = selected?.kind === "edge" && selected.id === e.id;
        const groupCls = `sd-edge-group ${isSel ? "is-selected" : ""}`, pathD = edgePathD(r.pts);
        lineMarkup.push(`<g class="${groupCls}" data-sd-edge="${xmlEscape(e.id)}"><path d="${pathD}" class="sd-edge-hit" fill="none"></path><path d="${pathD}" class="sd-edge-line" fill="none" marker-end="url(#${isSel ? markerSelId : markerId})"></path></g>`);
        const lbl = clipChars(e.label, 24, true);
        if (!lbl) continue;
        const w = edgeLabelWidth(lbl);
        const lines = routed.flatMap((o) => (o === r ? [] : o.pts.slice(0, -1).map((p, i) => [p, o.pts[i + 1]])));
        const c = placeEdgeLabel(r.pts, w, EDGE_LABEL_H, { boxes, labels: placedLabels, lines });
        placedLabels.push({ x1: c.x - w / 2, y1: c.y - EDGE_LABEL_H / 2, x2: c.x + w / 2, y2: c.y + EDGE_LABEL_H / 2 });
        labelMarkup.push(`<g class="${groupCls} sd-edge-label-group" data-sd-edge="${xmlEscape(e.id)}" transform="translate(${c.x.toFixed(1)}, ${c.y.toFixed(1)})"><rect x="${(-w / 2).toFixed(1)}" y="${-EDGE_LABEL_H / 2}" width="${w}" height="${EDGE_LABEL_H}" rx="${EDGE_LABEL_H / 2}" class="sd-edge-label-bg"></rect><text x="0" y="3.5" text-anchor="middle" class="sd-edge-label">${xmlEscape(lbl)}</text></g>`);
      }
      edgesLayer.innerHTML = lineMarkup.join("") + labelMarkup.join("");
      nodesLayer.innerHTML = nodes.map((n) => {
        const meta = NODE_TYPE_MAP.get(n.type) || NODE_TYPES[2];
        const isSel = selected?.kind === "node" && selected.id === n.id;
        const isConnectSrc = state.interaction.mode === "connecting" && state.interaction.fromId === n.id;
        const badgeW = Math.max(26, meta.badge.length * 6.5 + 10), noteTxt = clipChars(n.note, 24, true);
        const cls = ["sd-node", `sd-node-type-${n.type}`, isSel && "is-selected", isConnectSrc && "is-connect-src"].filter(Boolean).join(" ");
        return `<g class="${cls}" data-sd-node="${xmlEscape(n.id)}" transform="translate(${n.x}, ${n.y})"><rect x="0" y="0" width="${NODE_W}" height="${NODE_H}" rx="8" class="sd-node-box"></rect><rect x="8" y="8" width="${badgeW}" height="15" rx="3" class="sd-node-badge-bg"></rect><text x="${8 + badgeW / 2}" y="18.5" text-anchor="middle" class="sd-node-badge-txt">${xmlEscape(meta.badge)}</text><text x="10" y="36" class="sd-node-title">${xmlEscape(clipChars(n.label, 20, true))}</text>${noteTxt ? `<text x="10" y="50" class="sd-node-note">${xmlEscape(noteTxt)}</text>` : ""}</g>`;
      }).join("");
    }

    function renderInspector({ focusLabel = false } = {}) {
      const box = q("[data-sd-inspector]");
      if (!box) return;
      if (state.interaction.mode === "connecting") {
        const src = state.interaction.fromId && findNode(state.interaction.fromId);
        const promptHtml = src ? `From <strong>${escapeHtml(src.label)}</strong> — now click the component it flows to` : "Click a component to start a flow, then click where it goes";
        box.innerHTML = `<div class="sd-inspector-status"><span>${promptHtml}</span><button type="button" class="btn btn-quiet btn-xs" data-sd-cancel-connect>Done <kbd>esc</kbd></button></div>`;
        return;
      }
      const selected = currentSelected(), dragDisabled = state.interaction.mode === "dragging" ? "disabled" : "";
      const node = selected?.kind === "node" ? findNode(selected.id) : null;
      const edge = selected?.kind === "edge" ? findEdge(selected.id) : null;
      let focusSel = "";
      if (node) {
        const typeOpts = NODE_TYPES.map((t) => `<option value="${escapeHtml(t.type)}" ${t.type === node.type ? "selected" : ""}>${escapeHtml(t.label)}</option>`).join("");
        box.innerHTML = `<div class="sd-inspector-form"><select class="field-input sd-insp-select" data-sd-edit-type aria-label="Component type" ${dragDisabled}>${typeOpts}</select><input type="text" class="field-input sd-insp-input" data-sd-edit-label value="${escapeHtml(node.label)}" maxlength="80" placeholder="Component name" aria-label="Component name" ${dragDisabled} /><input type="text" class="field-input sd-insp-note" data-sd-edit-note value="${escapeHtml(node.note)}" maxlength="140" placeholder="Tech / scale notes (e.g. Redis · 50k RPS)" aria-label="Component notes" ${dragDisabled} /><button type="button" class="btn btn-quiet btn-xs" data-sd-connect-from="${escapeHtml(node.id)}" ${dragDisabled}>Connect →</button><button type="button" class="btn btn-quiet btn-xs sd-danger-btn" data-sd-delete-selected ${dragDisabled}>Delete</button></div>`;
        if (focusLabel && !dragDisabled) focusSel = "[data-sd-edit-label]";
      } else if (edge) {
        box.innerHTML = `<div class="sd-inspector-form"><span class="sd-insp-flow">${escapeHtml(findNode(edge.from)?.label || "?")} → ${escapeHtml(findNode(edge.to)?.label || "?")}</span><input type="text" class="field-input sd-insp-input" data-sd-edit-edge-label value="${escapeHtml(edge.label)}" maxlength="60" placeholder="Flow label (e.g. HTTPS, gRPC, SSE stream)" aria-label="Flow label" /><button type="button" class="btn btn-quiet btn-xs" data-sd-reverse-edge>Reverse ⇄</button><button type="button" class="btn btn-quiet btn-xs sd-danger-btn" data-sd-delete-selected>Delete</button></div>`;
        if (focusLabel) focusSel = "[data-sd-edit-edge-label]";
      } else {
        box.innerHTML = `<div class="sd-inspector-hint"><span>Drag to arrange</span><span class="sd-hint-dot" aria-hidden="true">·</span><span>Double-click to rename</span><span class="sd-hint-dot" aria-hidden="true">·</span><span><kbd>⌫</kbd> removes the selection</span></div>`;
      }
      if (focusSel) {
        const inp = box.querySelector(focusSel);
        inp?.focus();
        inp?.select();
      }
    }

    const renderAll = (opts = {}) => { renderPlaybook(); renderNotes(); renderCanvas(); renderInspector(opts); };
    const commitReset = (reason) => { dispatchAndRender({ type: "RESET_IDLE" }, reason); notifyChanged(); };
    function svgPointFromEvent(ev) {
      const svg = q("[data-sd-svg]"), ctm = svg?.getScreenCTM?.();
      if (!svg || !ctm) return { x: 0, y: 0 };
      const pt = Object.assign(svg.createSVGPoint(), { x: ev.clientX, y: ev.clientY }).matrixTransform(ctm.inverse());
      return { x: pt.x, y: pt.y };
    }

    function addNode(type) {
      if (state.interaction.mode === "dragging") return;
      if (state.graph.nodes.length >= MAX_NODES) return showToast(`Whiteboard supports up to ${MAX_NODES} components.`, 2400);
      const meta = NODE_TYPE_MAP.get(type) || NODE_TYPES[2];
      pushHistory();
      state.placeCursor = Math.max(state.placeCursor, state.graph.nodes.length);
      let x = 48, y = 36;
      for (let attempt = 0; attempt < 24; attempt++) {
        const idx = state.placeCursor + attempt;
        x = clampNodeX(snap(48 + (idx % 4) * 196 + ((idx * 12) % 24)));
        y = clampNodeY(snap(36 + (Math.floor(idx / 4) % 4) * 88));
        if (!state.graph.nodes.some((n) => Math.abs(n.x - x) < 36 && Math.abs(n.y - y) < 28)) {
          state.placeCursor = idx + 1;
          break;
        }
        if (attempt === 23) state.placeCursor += 1;
      }
      const node = { id: shortLocalId("n"), type: meta.type, label: meta.defaultTitle, note: meta.defaultNote, x, y };
      state.graph.nodes.push(node);
      dispatchAndRender({ type: "SELECT_ITEM", kind: "node", id: node.id }, "add_node", { focusLabel: true });
      notifyChanged();
    }

    function deleteSelected() {
      if (state.interaction.mode !== "selected") return;
      const { kind, id } = state.interaction;
      pushHistory();
      if (kind === "node") {
        state.graph.nodes = state.graph.nodes.filter((n) => n.id !== id);
        state.graph.edges = state.graph.edges.filter((e) => e.from !== id && e.to !== id);
      } else state.graph.edges = state.graph.edges.filter((e) => e.id !== id);
      commitReset("delete_selected");
    }

    function stepHistory(fromStack, toStack, reason) {
      if (state.interaction.mode === "dragging" || !fromStack.length) return;
      toStack.push(cloneGraph());
      state.graph = fromStack.pop();
      commitReset(reason);
    }

    function exportPng() {
      if (state.destroyed || state.interaction.mode === "dragging") return;
      const svg = q("[data-sd-svg]");
      if (!svg) return;
      const cs = getComputedStyle(document.documentElement);
      const v = Object.fromEntries(EXPORT_CSS_VARS.map(([k, prop, fb]) => [k, cs.getPropertyValue(prop).trim() || fb]));
      const setAttrs = (el, attrs) => Object.entries(attrs).forEach(([k, val]) => el.setAttribute(k, String(val)));
      const svgEl = (tag, attrs = {}, text = "") => {
        const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
        setAttrs(el, attrs);
        if (text) el.textContent = text;
        return el;
      };
      const clone = svg.cloneNode(true);
      setAttrs(clone, { xmlns: "http://www.w3.org/2000/svg", width: CANVAS_W, height: CANVAS_H });
      clone.insertBefore(svgEl("style", {}, buildExportCss(v)), clone.firstChild);
      clone.insertBefore(svgEl("rect", { x: 0, y: 0, width: CANVAS_W, height: CANVAS_H, fill: v.bg }), clone.querySelector("[data-sd-bg]"));

      const url = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(clone)], { type: "image/svg+xml;charset=utf-8" }));
      const img = new Image();
      img.onload = () => {
        try {
          if (state.destroyed) return;
          const canvas = Object.assign(document.createElement("canvas"), { width: CANVAS_W * 2, height: CANVAS_H * 2 });
          const ctx = canvas.getContext("2d");
          ctx.scale(2, 2);
          ctx.fillStyle = v.bg;
          ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
          ctx.drawImage(img, 0, 0, CANVAS_W, CANVAS_H);
          const pngUrl = canvas.toDataURL("image/png");
          if (state.destroyed) return;
          Object.assign(document.createElement("a"), { href: pngUrl, download: "mockery_system_design.png" }).click();
          showToast("Exported architecture whiteboard PNG.", 2200);
        } catch {
          if (!state.destroyed) showToast("Could not export PNG in this browser.", 2600);
        } finally { URL.revokeObjectURL(url); }
      };
      img.onerror = () => { URL.revokeObjectURL(url); if (!state.destroyed) showToast("Could not render whiteboard PNG.", 2600); };
      img.src = url;
    }

    /* ---------------- Event Handlers ---------------- */

    const releaseDragCapture = (d) => { try { if (d?.captureEl?.hasPointerCapture?.(d.pointerId)) d.captureEl.releasePointerCapture(d.pointerId); } catch {} };
    const detectDoubleTap = (key, id, force = false) => {
      const now = Date.now(), hit = force || (state[key]?.id === id && now - state[key].at <= 380);
      state[key] = hit ? null : { id, at: now };
      return hit;
    };

    function cancelActiveDrag(pointerId = null, { render = true, reason = "cancel_drag" } = {}) {
      if (state.interaction.mode !== "dragging" || (pointerId != null && state.interaction.pointerId !== pointerId)) return false;
      const drag = state.interaction;
      dispatchInteraction({ type: "CANCEL_DRAG", pointerId }, reason);
      releaseDragCapture(drag);
      if (drag.snapshot) state.graph = cloneGraph(drag.snapshot);
      else {
        const node = findNode(drag.nodeId);
        if (node) { node.x = drag.startX; node.y = drag.startY; }
      }
      if (render && !state.destroyed) renderAll();
      return true;
    }

    const CLICK_ACTIONS = [
      ["[data-sd-add]", (el) => addNode(el.getAttribute("data-sd-add"))],
      ["[data-sd-tool]", (el) => {
        const isConnect = (el.getAttribute("data-sd-tool") || "select") === "connect";
        dispatchAndRender(isConnect ? { type: "START_CONNECT", fromId: null } : { type: "SELECT_TOOL" }, isConnect ? "toolbar_connect" : "toolbar_select");
      }],
      ["[data-sd-cancel-connect]", () => dispatchAndRender({ type: "CANCEL_CONNECT" }, "done_connecting")],
      ["[data-sd-notes-toggle]", () => { state.notesOpen = !state.notesOpen; renderNotes(); if (state.notesOpen) q("[data-sd-notes]")?.focus(); }],
      ["[data-sd-playbook-toggle]", () => { state.playbookOpen = !state.playbookOpen; renderPlaybook(); }],
      ["[data-sd-template]", () => {
        pushHistory();
        state.graph = createStarterGraph(getCurrentQuestion());
        commitReset("starter_template");
        showToast("Starter blueprint loaded — drag, edit, or add components freely!", 2400);
      }],
      ["[data-sd-undo]", () => stepHistory(state.history, state.future, "undo")],
      ["[data-sd-redo]", () => stepHistory(state.future, state.history, "redo")],
      ["[data-sd-export]", exportPng],
      ["[data-sd-clear]", () => {
        if (!state.graph.nodes.length && !state.graph.edges.length) return;
        pushHistory();
        state.graph = { version: 1, nodes: [], edges: [] };
        commitReset("clear_canvas");
      }],
      ["[data-sd-review]", () => {
        const hasNodes = state.graph.nodes.length > 0, hasNotes = state.designNotes.trim().length > 0;
        if (!hasNodes && !hasNotes) return showToast("Add a few components or jot down API/schema notes before asking for a review.", 2600);
        notifyChanged();
        const artifact = hasNodes && hasNotes ? "whiteboard diagram and API/schema/capacity notes" : hasNodes ? "whiteboard diagram" : "API/schema/capacity design notes";
        onAskAiReview?.(`Please review my current System Design ${artifact} — highlight what looks solid and probe one key bottleneck, trade-off, or missing failure mode.`);
      }],
      ["[data-sd-connect-from]", (el) => dispatchAndRender({ type: "START_CONNECT", fromId: el.getAttribute("data-sd-connect-from") }, "inspector_connect")],
      ["[data-sd-delete-selected]", deleteSelected],
      ["[data-sd-reverse-edge]", () => {
        if (state.interaction.mode !== "selected" || state.interaction.kind !== "edge") return;
        const e = findEdge(state.interaction.id);
        if (!e) return;
        const opp = state.graph.edges.find((x) => x.id !== e.id && x.from === e.to && x.to === e.from);
        if (opp) {
          dispatchAndRender({ type: "SELECT_ITEM", kind: "edge", id: opp.id }, "select_opposite_edge");
          return showToast("A flow in the opposite direction already exists — selected it.", 2400);
        }
        pushHistory();
        [e.from, e.to] = [e.to, e.from];
        dispatchAndRender({ type: "CLEAR_TEXT_DIRTY" }, "reverse_edge");
        notifyChanged();
      }],
      ["[data-sd-edge]", (el, ev) => {
        const eid = el.getAttribute("data-sd-edge"), isDblTap = detectDoubleTap("lastEdgeTap", eid, ev.detail >= 2);
        if (!isDblTap) focusCanvas();
        dispatchAndRender({ type: "SELECT_ITEM", kind: "edge", id: eid }, isDblTap ? "dblclick_edge" : "click_edge", { focusLabel: isDblTap });
      }],
      ["[data-sd-bg]", () => { focusCanvas(); dispatchAndRender({ type: "DESELECT" }, "click_bg"); }],
    ];

    function onClick(ev) {
      containerEl.querySelectorAll("details[data-sd-pop][open]").forEach((d) => {
        if (!(ev.target && d.contains(ev.target) && ev.target.closest("summary"))) d.open = false;
      });
      if (state.interaction.mode === "dragging") return;
      for (const [sel, fn] of CLICK_ACTIONS) {
        const hit = ev.target.closest(sel);
        if (hit) return fn(hit, ev);
      }
    }

    function onDblClick(ev) {
      if (state.interaction.mode === "dragging") return;
      const nodeEl = ev.target.closest("[data-sd-node]"), edgeEl = !nodeEl && ev.target.closest("[data-sd-edge]");
      if (!nodeEl && !edgeEl) return;
      const kind = nodeEl ? "node" : "edge";
      dispatchAndRender({ type: "SELECT_ITEM", kind, id: (nodeEl || edgeEl).getAttribute(nodeEl ? "data-sd-node" : "data-sd-edge") }, `dblclick_${kind}`, { focusLabel: true });
    }

    function onPointerDown(ev) {
      const nodeEl = ev.target.closest("[data-sd-node]");
      if (!nodeEl) {
        if (ev.target.closest("[data-sd-svg]")) focusCanvas();
        return;
      }
      const nid = nodeEl.getAttribute("data-sd-node"), node = findNode(nid);
      if (!node) return;
      focusCanvas();

      if (state.interaction.mode === "connecting") {
        ev.preventDefault();
        const fromId = state.interaction.fromId;
        if (!fromId || fromId === nid) return dispatchAndRender({ type: "SET_CONNECT_SOURCE", fromId: nid }, fromId ? "clear_source" : "pick_source");
        if (state.graph.edges.length >= MAX_EDGES) return showToast(`Maximum ${MAX_EDGES} flows reached.`, 2200);
        const dup = state.graph.edges.find((e) => e.from === fromId && e.to === nid);
        if (dup) return dispatchAndRender({ type: "SELECT_ITEM", kind: "edge", id: dup.id }, "select_dup_edge", { focusLabel: true });
        pushHistory();
        const edge = { id: shortLocalId("e"), from: fromId, to: nid, label: "" };
        state.graph.edges.push(edge);
        dispatchAndRender({ type: "SELECT_ITEM", kind: "edge", id: edge.id }, "create_edge", { focusLabel: true });
        return notifyChanged();
      }

      if (state.interaction.mode === "dragging") return;
      ev.preventDefault();
      const pt = svgPointFromEvent(ev), svg = q("[data-sd-svg]");
      dispatchInteraction({
        type: "START_DRAG", nodeId: nid, pointerId: ev.pointerId, captureEl: svg || null,
        offsetX: pt.x - node.x, offsetY: pt.y - node.y, startX: node.x, startY: node.y, snapshot: cloneGraph(),
      }, "pointer_down");
      try { svg?.setPointerCapture?.(ev.pointerId); } catch {}
      renderAll();
    }

    function onPointerMove(ev) {
      if (!isActiveDrag(ev)) return;
      const drag = state.interaction, node = findNode(drag.nodeId);
      if (!node) return;
      const pt = svgPointFromEvent(ev), nextX = clampNodeX(snap(pt.x - drag.offsetX)), nextY = clampNodeY(snap(pt.y - drag.offsetY));
      if (nextX === node.x && nextY === node.y) return;
      node.x = nextX;
      node.y = nextY;
      dispatchInteraction({ type: "MOVE_DRAG", pointerId: ev.pointerId }, "pointer_move");
      renderCanvas();
    }
    function onPointerUp(ev) {
      if (!isActiveDrag(ev)) return;
      const drag = state.interaction;
      dispatchInteraction({ type: "COMMIT_DRAG", pointerId: ev.pointerId }, "pointer_up");
      releaseDragCapture(drag);
      if (drag.moved) {
        state.lastNodeTap = null;
        pushHistory(drag.snapshot);
        renderAll();
        notifyChanged();
      } else renderAll({ focusLabel: detectDoubleTap("lastNodeTap", drag.nodeId) });
    }
    function onInput(ev) {
      if (ev.target.matches("[data-sd-notes]")) {
        state.designNotes = clipChars(ev.target.value, MAX_DESIGN_NOTES_CHARS);
        renderNotes();
        return notifyChanged();
      }
      if (state.interaction.mode !== "selected") return;
      for (const [sel, kind, prop, maxLen, reason] of INSPECTOR_EDIT_FIELDS) {
        if (!ev.target.matches(sel) || state.interaction.kind !== kind) continue;
        const item = kind === "node" ? findNode(state.interaction.id) : findEdge(state.interaction.id);
        if (!item) return;
        if (!state.interaction.textEditDirty) { pushHistory(); dispatchInteraction({ type: "MARK_TEXT_DIRTY" }, reason); }
        item[prop] = clipChars(ev.target.value, maxLen);
        renderCanvas();
        return notifyChanged();
      }
    }
    function onChange(ev) {
      if (ev.target.matches("[data-sd-edit-type]") && state.interaction.mode === "selected" && state.interaction.kind === "node") {
        const n = findNode(state.interaction.id);
        if (n && NODE_TYPE_MAP.has(ev.target.value)) {
          pushHistory();
          n.type = ev.target.value;
          dispatchAndRender({ type: "CLEAR_TEXT_DIRTY" }, "edit_type");
          notifyChanged();
        }
      } else if (ev.target.matches("[data-sd-req-idx]")) {
        const reqs = Array.isArray(getCurrentQuestion()?.core_requirements) ? getCurrentQuestion().core_requirements : [];
        const reqText = reqs[Number(ev.target.getAttribute("data-sd-req-idx"))];
        if (!reqText) return;
        state.checkedReqs[ev.target.checked ? "add" : "delete"](reqText);
        renderPlaybook();
        notifyChanged();
      }
    }

    function onKeyDown(ev) {
      if (ev.key === "Escape" && state.interaction.mode === "dragging") {
        ev.preventDefault();
        return cancelActiveDrag(null, { reason: "escape_drag" });
      }
      const active = document.activeElement, mode = state.interaction.mode;
      if (!active || !containerEl.contains(active)) return;
      if (ev.key === "Escape" && mode === "connecting") {
        ev.preventDefault();
        return dispatchAndRender({ type: "CANCEL_CONNECT" }, "escape_connect");
      }
      if (["INPUT", "TEXTAREA", "SELECT"].includes(active.tagName) || active.isContentEditable) {
        if ((ev.key === "Enter" || ev.key === "Escape") && active.matches?.(INSPECTOR_INPUT_SEL)) {
          ev.preventDefault();
          active.blur?.();
          focusCanvas();
        }
        return;
      }
      if (ev.key === "Escape" && mode === "selected") {
        ev.preventDefault();
        return dispatchAndRender({ type: "DESELECT" }, "escape_deselect");
      }
      if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "z") {
        ev.preventDefault();
        return stepHistory(ev.shiftKey ? state.future : state.history, ev.shiftKey ? state.history : state.future, ev.shiftKey ? "redo" : "undo");
      }
      if ((ev.key === "Delete" || ev.key === "Backspace") && mode === "selected" && !["BUTTON", "A", "SUMMARY"].includes(active.tagName)) {
        ev.preventDefault();
        deleteSelected();
      }
    }

    const paletteButtons = NODE_TYPES.map(
      (t) => `<button type="button" class="sd-palette-btn" data-sd-add="${escapeHtml(t.type)}" data-sd-kind="${escapeHtml(t.type)}" title="Add ${escapeHtml(t.label)}" aria-label="Add ${escapeHtml(t.label)}"><span class="sd-palette-tag">${escapeHtml(t.badge)}</span><span class="sd-palette-name">${escapeHtml(t.label)}</span></button>`
    ).join("");
    containerEl.innerHTML = renderShellHtml({ paletteButtons, gridId, markerId, markerSelId });
    renderAll();

    const listeners = [
      [containerEl, {
        click: onClick, dblclick: onDblClick, pointerdown: onPointerDown, input: onInput, change: onChange,
        lostpointercapture: (ev) => cancelActiveDrag(ev.pointerId, { reason: "lost_pointer_capture" }),
        focusout: (ev) => { if (ev.target?.matches?.(INSPECTOR_INPUT_SEL)) dispatchInteraction({ type: "CLEAR_TEXT_DIRTY" }, "focus_out"); },
      }],
      [window, {
        pointermove: onPointerMove, pointerup: onPointerUp, keydown: onKeyDown,
        pointercancel: (ev) => cancelActiveDrag(ev.pointerId, { reason: "pointer_cancel" }),
      }],
    ];
    const bindListeners = (op) => listeners.forEach(([t, map]) => Object.entries(map).forEach(([k, fn]) => t[op](k, fn)));
    bindListeners("addEventListener");

    return {
      getWorkspaceContext() {
        const graph = state.interaction.mode === "dragging" && state.interaction.snapshot ? cloneGraph(state.interaction.snapshot) : cloneGraph();
        return { diagram_graph: graph, diagram_summary: serializeDiagramSummary(graph), design_notes: state.designNotes, checked_requirements: Array.from(state.checkedReqs).slice(0, 100) };
      },
      getStateSnapshot() {
        const inter = state.interaction, hasNotes = state.designNotes.trim().length > 0;
        const nodeCount = state.graph.nodes.length, edgeCount = state.graph.edges.length;
        return {
          studio: "system_design", mode: inter.mode, tool: currentTool(), selected: currentSelected(),
          connectFromId: inter.mode === "connecting" ? inter.fromId : null,
          draggingNodeId: inter.mode === "dragging" ? inter.nodeId : null,
          nodeCount, edgeCount,
          canUndo: inter.mode !== "dragging" && state.history.length > 0,
          canRedo: inter.mode !== "dragging" && state.future.length > 0,
          playbookOpen: state.playbookOpen, notesOpen: state.notesOpen, hasNotes,
          allowedActions: deriveDesignAllowedActions({ interaction: inter, nodeCount, edgeCount, historyLen: state.history.length, futureLen: state.future.length, hasNotes }),
        };
      },
      updateSession(nextSession) { state.session = nextSession; renderPlaybook(); },
      destroy() {
        state.destroyed = true;
        cancelActiveDrag(null, { render: false, reason: "destroy" });
        clientMachines?.unregister?.("designStudio");
        bindListeners("removeEventListener");
      },
    };
  };
}
