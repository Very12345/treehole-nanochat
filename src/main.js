import {
  env,
  AutoTokenizer,
  AutoModelForCausalLM,
  TextStreamer,
  Tensor,
  StoppingCriteria,
} from "@huggingface/transformers";
import "./style.css";
import { MAX_CTX, DEFAULT_MAX_NEW, buildChatPrompt, buildContinuePrompt, buildRawPrompt, buildRolePrompt, buildRoleContinuePrompt, personaFallback } from "./persona.js";

// Both directories carry a version suffix because browser Cache API entries
// are keyed by URL: -v8 is the restored persona model and -base is the
// untouched pretrain base.
const MODELS = {
  persona: {
    id: "treehole-nanochat-v8",
    label: "人设模型 v8",
    loadingTitle: "正在叫醒洞洞…",
    placeholder: "跟洞洞说点什么…（Enter 发送，Shift+Enter 换行）",
  },
  base: {
    id: "treehole-nanochat-base",
    label: "原始基座 pretrain",
    loadingTitle: "正在加载原始基座…",
    placeholder: "输入一段话，看原始基座怎么续写…（Enter 发送，Shift+Enter 换行）",
    bytesWebgpu: "约 49 MB", bytesWasm: "约 25 MB",
  },
  v6: {
    id: "treehole-nanochat-v6",
    label: "树洞角色模型 v6 · 50M",
    loadingTitle: "正在加载角色模型 v6…",
    placeholder: "和树洞角色模型 v6 聊聊，或试试算术/知识题…（Enter 发送，Shift+Enter 换行）",
    bytesWebgpu: "约 113 MB", bytesWasm: "约 57 MB",
    allowWebGPU: true,
  },
  v7: {
    id: "treehole-nanochat-v7",
    label: "树洞角色模型 v7 · 50M B级",
    loadingTitle: "正在加载角色模型 v7…",
    placeholder: "和树洞角色模型 v7 聊聊，或试试算术题…（Enter 发送，Shift+Enter 换行）",
    bytesWebgpu: "约 113 MB", bytesWasm: "约 57 MB",
    allowWebGPU: true,
  },
  v7b: {
    id: "treehole-nanochat-v7b",
    label: "树洞角色模型 v7b · 50M B级",
    loadingTitle: "正在加载角色模型 v7b…",
    placeholder: "和树洞角色模型 v7b 聊聊，或试试算术题…（Enter 发送，Shift+Enter 换行）",
    bytesWebgpu: "约 113 MB", bytesWasm: "约 57 MB",
    allowWebGPU: true,
  },
  v7c: {
    id: "treehole-nanochat-v7c",
    label: "树洞角色模型 v7c · 50M B级",
    loadingTitle: "正在加载角色模型 v7c…",
    placeholder: "和树洞角色模型 v7c 聊聊，或试试算术题…（Enter 发送，Shift+Enter 换行）",
    bytesWebgpu: "约 113 MB", bytesWasm: "约 57 MB",
    allowWebGPU: true,
  },
  v8: {
    id: "treehole-nanochat-v8-50m",
    label: "洞洞 v8",
    loadingTitle: "正在加载…",
    placeholder: "跟洞洞说点什么…",
    bytesWebgpu: "约 113 MB", bytesWasm: "约 57 MB",
    allowWebGPU: true,
  },
  v10: {
    id: "treehole-nanochat-v10-50m",
    label: "洞洞 v10（实验·含合成数据）",
    loadingTitle: "正在加载洞洞 v10…",
    placeholder: "跟洞洞说点什么…",
    bytesWebgpu: "约 113 MB", bytesWasm: "约 57 MB",
    allowWebGPU: true,
  },
};
const ROLE_KEYS = new Set(["v6", "v7", "v7b", "v7c", "v8", "v10"]);
const query = new URLSearchParams(location.search);
// Default back to v8: v10 was trained with synthetic template data that the user has ruled out.
const initialModelKey = MODELS[query.get("model")] ? query.get("model") : "v8";
const MODEL = MODELS[initialModelKey];
const MODEL_ID = MODEL.id;
const MAX_NEW = DEFAULT_MAX_NEW;

const $ = (id) => document.getElementById(id);
const els = {
  statusDot: $("statusDot"),
  statusText: $("statusText"),
  loadingPanel: $("loadingPanel"),
  loadingTitle: $("loadingTitle"),
  loadingDesc: $("loadingDesc"),
  progressTrack: $("progressTrack"),
  progressBar: $("progressBar"),
  progressText: $("progressText"),
  progressDetail: $("progressDetail"),
  loadingError: $("loadingError"),
  loadingErrorText: $("loadingErrorText"),
  retryBtn: $("retryBtn"),
  fallbackBtn: $("fallbackBtn"),
  chatBody: $("chatBody"),
  messages: $("messages"),
  chips: $("chips"),
  input: $("input"),
  sendBtn: $("sendBtn"),
  stopBtn: $("stopBtn"),
  temp: $("temp"),
  tempVal: $("tempVal"),
  newChatBtn: $("newChatBtn"),
  conversationList: $("conversationList"),
  guardHint: $("guardHint"),
  guardToggle: $("guardToggle"),
  runtimeValue: $("runtimeValue"),
  switchRuntimeBtn: $("switchRuntimeBtn"),
  speedText: $("speedText"),
  ctxText: $("ctxText"),
  chatSub: $("chatSub"),
  modelSelect: $("modelSelect"),
  modelValue: $("modelValue"),
  guardRow: $("guardToggle")?.closest(".switch-row"),
};

const state = {
  modelKey: initialModelKey,
  model: null,
  tokenizer: null,
  runtime: null,
  ready: false,
  loading: false,
  busy: false,
  history: [],
  lastInfo: null,
  stopRequested: false,
  forcedDevice: (() => {
    const d = new URLSearchParams(location.search).get("device");
    return d === "wasm" || d === "webgpu" ? d : null;
  })(),
  guardOn: false,
  conversations: [],
  currentConversationId: null,
};

const progressFiles = new Map();
let progressFrame = 0;
const SESSIONS_KEY = `treehole-chat:${MODEL_ID}:sessions:v1`;
const TEMP_KEY = `treehole-chat:${MODEL_ID}:temperature`;
const MAX_CONVERSATIONS = 40;

function makeConversation() {
  return {
    id: Date.now().toString(36) + Math.random().toString(36).slice(2, 8),
    title: "新对话",
    history: [],
    createdAt: Date.now(),
  };
}

function titleFromText(text) {
  const clean = String(text || "").replace(/\s+/g, " ").trim();
  if (!clean) return "新对话";
  return clean.length > 16 ? clean.slice(0, 16) + "…" : clean;
}

function currentConversation() {
  return state.conversations.find((c) => c.id === state.currentConversationId) || null;
}

function persistSessions() {
  try {
    localStorage.setItem(SESSIONS_KEY, JSON.stringify({ currentId: state.currentConversationId, conversations: state.conversations }));
  } catch (err) {
    console.warn("[sessions] save failed:", err);
  }
}

function loadSessions() {
  let data = null;
  try { data = JSON.parse(localStorage.getItem(SESSIONS_KEY) || "null"); } catch (err) { data = null; }
  if (data && Array.isArray(data.conversations)) {
    const convs = data.conversations
      .filter((c) => c && c.id && Array.isArray(c.history))
      .map((c) => ({
        id: String(c.id),
        title: typeof c.title === "string" && c.title ? c.title : "新对话",
        history: c.history.filter((h) => h && typeof h.user === "string" && typeof h.assistant === "string"),
        createdAt: Number(c.createdAt) || Date.now(),
      }));
    if (convs.length) {
      state.conversations = convs.slice(0, MAX_CONVERSATIONS);
      state.currentConversationId = convs.some((c) => c.id === data.currentId) ? String(data.currentId) : convs[0].id;
      state.history = currentConversation().history;
    }
  }
  if (!state.conversations.length) {
    const conv = makeConversation();
    state.conversations = [conv];
    state.currentConversationId = conv.id;
    state.history = conv.history;
  }
  try {
    const savedTemp = localStorage.getItem(TEMP_KEY);
    if (savedTemp !== null && Number.isFinite(Number(savedTemp))) {
      els.temp.value = String(Math.min(1.5, Math.max(0, Number(savedTemp))));
      els.tempVal.textContent = Number(els.temp.value).toFixed(2);
    }
  } catch (err) { /* ignore */ }
}

function renderConversationList() {
  if (!els.conversationList) return;
  els.conversationList.innerHTML = "";
  for (const conv of state.conversations) {
    const item = document.createElement("div");
    item.className = "conv-item" + (conv.id === state.currentConversationId ? " active" : "");
    item.dataset.id = conv.id;
    item.setAttribute("role", "listitem");
    const open = document.createElement("button");
    open.type = "button";
    open.className = "conv-open";
    open.textContent = conv.title || "新对话";
    open.title = conv.title || "新对话";
    if (conv.id === state.currentConversationId) open.setAttribute("aria-current", "true");
    item.appendChild(open);
    const del = document.createElement("button");
    del.type = "button";
    del.className = "conv-del";
    del.textContent = "×";
    del.title = "删除对话";
    del.setAttribute("aria-label", "删除对话");
    item.appendChild(del);
    els.conversationList.appendChild(item);
  }
}

function renderCurrentConversation() {
  els.messages.innerHTML = "";
  const conv = currentConversation();
  const history = conv ? conv.history : [];
  state.history = history;
  for (const pair of history) {
    appendMessage({ role: "user", text: pair.user });
    appendMessage({ role: "assistant", text: pair.assistant, badge: MODEL.label });
  }
  els.speedText.textContent = "—";
  els.ctxText.textContent = `0 / ${MAX_CTX}`;
  updateSendButton();
  scrollToBottom();
}

function initSessions() {
  loadSessions();
  renderConversationList();
  renderCurrentConversation();
}

function enterConversation(id) {
  if (state.busy || !state.ready) return;
  if (id === state.currentConversationId) return;
  const conv = state.conversations.find((c) => c.id === id);
  if (!conv) return;
  state.currentConversationId = conv.id;
  state.history = conv.history;
  state.lastInfo = null;
  renderConversationList();
  renderCurrentConversation();
  persistSessions();
  els.input.focus({ preventScroll: true });
}

function createConversation() {
  if (state.busy || !state.ready) return;
  const cur = currentConversation();
  if (cur && cur.history.length === 0) {
    els.input.focus({ preventScroll: true });
    return;
  }
  const conv = makeConversation();
  state.conversations.unshift(conv);
  while (state.conversations.length > MAX_CONVERSATIONS) {
    let idx = state.conversations.findIndex((c) => c.id !== conv.id && c.history.length === 0);
    if (idx < 0) idx = state.conversations.length - 1;
    if (state.conversations[idx].id === conv.id) break;
    state.conversations.splice(idx, 1);
  }
  state.currentConversationId = conv.id;
  state.history = conv.history;
  state.lastInfo = null;
  renderConversationList();
  renderCurrentConversation();
  persistSessions();
  els.input.focus({ preventScroll: true });
}

function deleteConversation(id) {
  if (state.busy || !state.ready) return;
  const idx = state.conversations.findIndex((c) => c.id === id);
  if (idx < 0) return;
  const conv = state.conversations[idx];
  if (conv.history.length && !window.confirm("删除这个对话？")) return;
  const wasCurrent = conv.id === state.currentConversationId;
  state.conversations.splice(idx, 1);
  if (!state.conversations.length) state.conversations.push(makeConversation());
  if (wasCurrent) {
    const next = state.conversations[Math.min(idx, state.conversations.length - 1)];
    state.currentConversationId = next.id;
    state.history = next.history;
    state.lastInfo = null;
    renderCurrentConversation();
  }
  renderConversationList();
  persistSessions();
}

function setStatus(kind, text) {
  els.statusDot.className = `status-dot is-${kind}`;
  els.statusText.textContent = text;
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 MB";
  return `${(bytes / 1024 / 1024).toFixed(bytes > 10 * 1024 * 1024 ? 0 : 1)} MB`;
}

function shortFile(name) {
  if (!name) return "";
  return String(name).split("/").pop();
}

function setProgress(percent, detail) {
  const p = Math.max(0, Math.min(100, Number.isFinite(percent) ? percent : 0));
  els.progressBar.style.width = `${p}%`;
  els.progressText.textContent = `${Math.round(p)}%`;
  els.progressTrack.setAttribute("aria-valuenow", String(Math.round(p)));
  if (detail) els.progressDetail.textContent = detail;
}

function resetProgressUI(runtime) {
  progressFiles.clear();
  setProgress(0, "连接本地资源…");
  els.loadingError.classList.add("hidden");
  els.loadingErrorText.textContent = "";
  els.fallbackBtn.classList.toggle("hidden", runtime?.device !== "webgpu");
  els.loadingTitle.textContent = MODEL.loadingTitle;
  els.loadingDesc.textContent = `首次加载会下载模型，之后浏览器会缓存。`;
}

function progressCallback(ev) {
  if (!ev || !ev.status) return;
  if (ev.status === "progress_total" && ev.total > 0) {
    const detail =
      ev.loaded >= ev.total
        ? "准备初始化模型…"
        : `下载中 · ${formatBytes(ev.loaded)} / ${formatBytes(ev.total)}`;
    setProgress(ev.progress ?? (ev.loaded / ev.total) * 100, detail);
    return;
  }
  if (ev.status === "progress" && ev.file) {
    progressFiles.set(ev.file, {
      loaded: Math.max(0, Number(ev.loaded) || 0),
      total: Math.max(0, Number(ev.total) || 0),
    });
    // Aggregate per-file progress when the aggregate event is unavailable.
    let loaded = 0;
    let total = 0;
    for (const f of progressFiles.values()) {
      loaded += f.loaded;
      total += f.total;
    }
    if (total > 0) {
      setProgress((loaded / total) * 100, `读取 ${shortFile(ev.file)} · ${formatBytes(loaded)} / ${formatBytes(total)}`);
    } else {
      els.progressDetail.textContent = `读取 ${shortFile(ev.file)}…`;
    }
    return;
  }
  if (ev.status === "initiate" && ev.file) {
    els.progressDetail.textContent = `请求 ${shortFile(ev.file)}…`;
    return;
  }
  if (ev.status === "done" && ev.file) {
    if (/\.onnx$/i.test(ev.file)) {
      els.progressDetail.textContent = "权重已读取，正在创建 WebGPU 会话…";
      setProgress(100, els.progressDetail.textContent);
    }
    return;
  }
  if (ev.status === "ready") {
    els.progressDetail.textContent = "模型就绪";
  }
}

function configureEnvironment() {
  const base = new URL("./", document.baseURI).href;
  env.allowRemoteModels = false;
  env.allowLocalModels = true;
  // Keep this relative: Transformers.js treats non-URL localModelPath entries as
  // locally readable files (needed for tokenizer metadata probing on static hosts).
  env.localModelPath = "models/";
  env.useBrowserCache = true;
  env.logLevel = "warning";
  const wasm = env.backends?.onnx?.wasm;
  if (wasm) {
    wasm.wasmPaths = {
      mjs: `${base}ort/ort-wasm-simd-threaded.asyncify.mjs`,
      wasm: `${base}ort/ort-wasm-simd-threaded.asyncify.wasm`,
    };
    // GitHub Pages cannot set COOP/COEP, so keep WASM single-threaded.
    wasm.numThreads = 1;
    wasm.proxy = false;
  }
}

async function detectRuntime(forceDevice) {
  if (MODEL.allowWebGPU !== false && forceDevice !== "wasm" && "gpu" in navigator) {
    let adapter = null;
    try {
      adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    } catch (err) {
      console.warn("[runtime] WebGPU adapter probe failed:", err);
      if (forceDevice === "webgpu") throw err;
    }
    if (adapter) {
      const fp16 = adapter.features?.has("shader-f16");
      // Preferred automatic path: use WebGPU fp16 whenever the browser exposes
      // an adapter with shader-f16, regardless of GPU vendor / integrated status.
      if (fp16) {
        return { device: "webgpu", dtype: "fp16", label: "WebGPU · fp16", bytesHint: MODEL.bytesWebgpu || "约 49 MB" };
      }
      if (forceDevice === "webgpu") {
        throw new Error("当前 GPU 不支持 WebGPU shader-f16，无法加载 fp16 模型。");
      }
    } else if (forceDevice === "webgpu") {
      throw new Error("浏览器没有提供可用的 WebGPU 适配器。");
    }
  }
  return {
    device: "wasm",
    dtype: "q8",
    label: "WASM · q8 兼容模式",
    bytesHint: MODEL.bytesWasm || "约 25 MB",
  };
}

function friendlyError(err) {
  const raw = err?.message || String(err);
  if (/webgpu|adapter|device lost|shader/i.test(raw)) {
    return `WebGPU 初始化失败：${raw}`;
  }
  return raw;
}

async function loadModel(forceDevice = null) {
  if (state.loading) return;
  state.loading = true;
  state.ready = false;
  state.busy = false;
  state.stopRequested = false;
  state.model = null;
  state.tokenizer = null;
  state.forcedDevice = forceDevice;
  state.guardOn = els.guardToggle.checked;

  configureEnvironment();
  els.loadingPanel.classList.remove("hidden");
  els.chatBody.classList.add("hidden");
  els.loadingTitle.textContent = MODEL.loadingTitle;
  setStatus("loading", "加载中");
  els.statusDot.classList.add("is-loading");
  els.runtimeValue.textContent = "检测中…";
  els.input.disabled = true;
  els.sendBtn.disabled = true;
  els.newChatBtn.disabled = true;

  let runtime;
  try {
    runtime = await detectRuntime(forceDevice);
  } catch (err) {
    console.error("[load] runtime detection failed:", err);
    state.loading = false;
    state.ready = false;
    setStatus("off", "加载失败");
    els.statusDot.classList.remove("is-loading");
    els.loadingTitle.textContent = state.modelKey === "base" ? "原始基座没加载成功" : ROLE_KEYS.has(state.modelKey) ? "角色模型没加载成功" : "洞洞没被叫醒";
    els.loadingDesc.textContent = "WebGPU 初始化失败，可以改用较慢的 WASM 兼容模式。";
    els.loadingErrorText.textContent = friendlyError(err);
    els.loadingError.classList.remove("hidden");
    els.fallbackBtn.classList.remove("hidden");
    return;
  }
  state.runtime = runtime;
  resetProgressUI(runtime);
  els.chatSub.textContent = runtime.label;
  els.loadingDesc.textContent = `首次加载会下载模型，之后浏览器会缓存。`;
  els.progressDetail.textContent = `运行时：${runtime.label} · 加载分词器…`;
  els.runtimeValue.textContent = runtime.label;

  try {
    state.tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID, {
      progress_callback: progressCallback,
    });
    els.progressDetail.textContent = `运行时：${runtime.label} · 创建 ONNX 会话…`;
    state.model = await AutoModelForCausalLM.from_pretrained(MODEL_ID, {
      dtype: runtime.dtype,
      device: runtime.device,
      progress_callback: progressCallback,
      session_options: { logSeverityLevel: 3 },
    });
    state.ready = true;
    state.loading = false;
    onModelReady();
  } catch (err) {
    console.error("[load] failed:", err);
    state.loading = false;
    state.ready = false;
    setStatus("off", "加载失败");
    els.statusDot.classList.remove("is-loading");
    els.loadingTitle.textContent = state.modelKey === "base" ? "原始基座没加载成功" : ROLE_KEYS.has(state.modelKey) ? "角色模型没加载成功" : "洞洞没被叫醒";
    els.loadingDesc.textContent =
      runtime.device === "webgpu"
        ? "WebGPU 会话建立失败。可以重试，或改用较慢的 WASM 兼容模式。"
        : "模型加载失败，请检查网络后重试。";
    els.loadingErrorText.textContent = friendlyError(err);
    els.loadingError.classList.remove("hidden");
    els.fallbackBtn.classList.toggle("hidden", runtime.device !== "webgpu");
  }
}

function onModelReady() {
  const runtime = state.runtime;
  setStatus("on", "已连接");
  els.statusDot.classList.remove("is-loading");
  els.chatSub.textContent = `${MODEL.label} · ${runtime.label}`;
  els.runtimeValue.textContent = runtime.label;
  els.modelValue.textContent = MODEL.label;
  els.loadingPanel.classList.add("hidden");
  els.chatBody.classList.remove("hidden");
  els.input.disabled = false;
  els.input.placeholder = MODEL.placeholder;
  els.newChatBtn.disabled = false;
  els.switchRuntimeBtn.classList.remove("hidden");
  if (ROLE_KEYS.has(state.modelKey)) els.switchRuntimeBtn.classList.add("hidden");
  els.switchRuntimeBtn.textContent =
    runtime.device === "webgpu" ? "改用 WASM 模式（兼容）" : "尝试 WebGPU 模式";
  els.guardRow?.classList.toggle("hidden", state.modelKey === "base" || ROLE_KEYS.has(state.modelKey));
  els.input.focus({ preventScroll: true });
  initSessions();
  refreshGuardHint();
}

function refreshGuardHint(note = "") {
  if (state.modelKey === "base") {
    els.guardHint.textContent = "原始基座 · 不提供人设兜底";
    return;
  }
  if (ROLE_KEYS.has(state.modelKey)) {
    els.guardHint.textContent = `角色感知预训练模型 ${MODEL.label} · 不使用人设兜底`;
    return;
  }
  if (note) {
    els.guardHint.textContent = note;
    return;
  }
  els.guardHint.textContent = state.guardOn === false ? "人设兜底已关闭" : "人设兜底已开启";
}

function scrollToBottom() {
  els.messages.scrollTop = els.messages.scrollHeight;
}

function createMessage({ role, text, badge = "", pending = false, streaming = false, fallback = false }) {
  const row = document.createElement("div");
  row.className = `msg ${role}`;

  if (role === "assistant") {
    const avatar = document.createElement("span");
    avatar.className = "msg-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "洞";
    row.appendChild(avatar);
  }

  const main = document.createElement("div");
  main.className = "msg-main";

  let meta = null;
  if (role === "assistant" || role === "user") {
    meta = document.createElement("div");
    meta.className = "msg-meta";
    const name = document.createElement("strong");
    name.textContent = role === "assistant" ? "洞洞" : "你";
    meta.appendChild(name);
    if (badge && state.modelKey !== "v8") {
      const badgeEl = document.createElement("span");
      badgeEl.className = "msg-badge";
      badgeEl.textContent = badge;
      meta.appendChild(badgeEl);
    }
    main.appendChild(meta);
  }

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  if (fallback) bubble.classList.add("from-fallback");
  if (streaming) bubble.classList.add("is-streaming");

  if (pending) {
    bubble.innerHTML = '<span class="typing" aria-label="正在生成"><i></i><i></i><i></i></span>';
  } else {
    bubble.textContent = text;
  }

  main.appendChild(bubble);

  let actions = null;
  let continueBtn = null;
  if (role === "assistant") {
    actions = document.createElement("div");
    actions.className = "msg-actions hidden";
    continueBtn = document.createElement("button");
    continueBtn.className = "continue-btn";
    continueBtn.type = "button";
    continueBtn.textContent = "继续生成 →";
    actions.appendChild(continueBtn);
    main.appendChild(actions);
  }

  row.appendChild(main);
  els.messages.appendChild(row);
  scrollToBottom();
  return { row, bubble, meta, actions, continueBtn };
}

function appendMessage(opts) {
  return createMessage(opts);
}

function updateSendButton() {
  els.sendBtn.disabled = !state.ready || state.busy || !els.input.value.trim();
}

function setBusyUI(busy) {
  state.busy = busy;
  els.input.disabled = !state.ready || busy;
  els.newChatBtn.disabled = !state.ready || busy;
  els.sendBtn.classList.toggle("hidden", busy);
  els.stopBtn.classList.toggle("hidden", !busy || !state.ready);
  els.stopBtn.disabled = false;
  els.stopBtn.textContent = "停止";
  if (!busy) {
    updateSendButton();
    els.input.focus({ preventScroll: true });
  }
}

function autoResizeInput() {
  els.input.style.height = "auto";
  els.input.style.height = `${Math.min(els.input.scrollHeight, 132)}px`;
}

class StopOnFlag extends StoppingCriteria {
  _call(inputIds) {
    return inputIds.map(() => state.stopRequested);
  }
}

function hideContinueButtons() {
  els.messages.querySelectorAll(".msg-actions").forEach((el) => el.classList.add("hidden"));
}

async function generateOnce(prompt, streamer) {
  const temperature = Number(els.temp.value);
  const inputIds = new Tensor(
    "int64",
    BigInt64Array.from(prompt.ids.map((x) => BigInt(x))),
    [1, prompt.ids.length],
  );
  const attentionMask = new Tensor(
    "int64",
    new BigInt64Array(prompt.ids.length).fill(1n),
    [1, prompt.ids.length],
  );
  const genOptions = {
    inputs: inputIds,
    attention_mask: attentionMask,
    max_new_tokens: MAX_NEW,
    do_sample: temperature > 0,
    repetition_penalty: ((state.modelKey === "v7" || state.modelKey === "v7b" || state.modelKey === "v7c" || state.modelKey === "v8" || state.modelKey === "v10") ? 1.3 : ROLE_KEYS.has(state.modelKey) ? 1.15 : 1.1),
    eos_token_id: 1,
    pad_token_id: 0,
    streamer,
    stopping_criteria: new StopOnFlag(),
  };
  if (state.modelKey === "base") {
    // The raw pretrain base often puts >50% probability on EOS as a document
    // end. Force a short minimum continuation so the user sees raw pretraining
    // behavior instead of an empty reply.
    genOptions.min_new_tokens = 12;
  }
  if (temperature > 0) {
    genOptions.temperature = temperature;
    genOptions.top_k = 50;
    genOptions.top_p = 0.9;
  }
  const started = performance.now();
  const output = await state.model.generate(genOptions);
  const seq = output.tolist()[0];
  const newIds = seq.slice(prompt.ids.length);
  const elapsed = Math.max(0.001, (performance.now() - started) / 1000);
  return { newIds, generatedCount: newIds.length, elapsed, stopped: state.stopRequested };
}

function finishAssistant({ assistant, text, generatedCount, elapsed, stopped, hitLimit }) {
  assistant.bubble.classList.remove("is-streaming");
  assistant.bubble.textContent = text;
  if (assistant.meta) {
    const b = assistant.meta.querySelector(".msg-badge");
    if (b) b.textContent = stopped ? "已手动停止" : MODEL.label;
  }
  const speed = generatedCount / elapsed;
  els.speedText.textContent = generatedCount > 0 ? `${speed.toFixed(1)} tok/s` : "—";
  setStatus("on", stopped ? "已停止" : "已连接");
  assistant.actions?.classList.toggle("hidden", !hitLimit);
  if (assistant.continueBtn) assistant.continueBtn.disabled = false;
}

function markGenerationError(err, assistant) {
  console.error("[generate] failed:", err);
  assistant.row.classList.add("error");
  assistant.bubble.classList.remove("is-streaming");
  assistant.bubble.textContent = `生成出错：${friendlyError(err)}`;
  if (assistant.meta) {
    const b = assistant.meta.querySelector(".msg-badge");
    if (b) b.textContent = "出错";
  }
  assistant.actions?.classList.add("hidden");
  setStatus("on", "已连接");
  setBusyUI(false);
  refreshGuardHint();
}

async function continueGeneration(row) {
  if (!row || !state.ready || state.busy || !state.history.length) return;
  const last = state.history[state.history.length - 1];
  if (!last || typeof last.assistant !== "string") return;
  const assistant = {
    row,
    bubble: row.querySelector(".msg-bubble"),
    meta: row.querySelector(".msg-meta"),
    actions: row.querySelector(".msg-actions"),
    continueBtn: row.querySelector(".continue-btn"),
  };
  if (!assistant.bubble) return;
  hideContinueButtons();
  state.stopRequested = false;
  setBusyUI(true);
  setStatus("on", "继续生成中");
  els.speedText.textContent = "继续生成中…";

  const baseText = last.assistant;
  const prompt =
    state.modelKey === "base"
      ? buildRawPrompt(state.tokenizer, last.user + baseText, MAX_NEW)
      : ROLE_KEYS.has(state.modelKey)
        ? buildRoleContinuePrompt(state.tokenizer, state.history, MAX_NEW)
        : buildContinuePrompt(state.tokenizer, state.history, MAX_NEW);
  if (!prompt) {
    setBusyUI(false);
    refreshGuardHint();
    return;
  }
  state.lastInfo = prompt.info;
  els.ctxText.textContent = `${prompt.info.used} / ${MAX_CTX}`;

  let streamed = "";
  const streamer = new TextStreamer(state.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (chunk) => {
      streamed += chunk;
      assistant.bubble.classList.remove("is-streaming");
      assistant.bubble.textContent = baseText + streamed;
      assistant.bubble.classList.add("is-streaming");
      scrollToBottom();
    },
  });
  let result;
  try {
    result = await generateOnce(prompt, streamer);
  } catch (err) {
    markGenerationError(err, assistant);
    return;
  }
  const { newIds, generatedCount, elapsed, stopped } = result;
  const continuation =
    state.tokenizer.decode(newIds, { skip_special_tokens: true }).trim() || streamed.trim();
  const finalText = continuation ? baseText + continuation : baseText;
  if (continuation) { last.assistant = finalText; persistSessions(); }
  const hitLimit =
    Boolean(continuation) &&
    !stopped &&
    newIds.length >= MAX_NEW &&
    Number(newIds[newIds.length - 1]) !== 1;
  finishAssistant({ assistant, text: finalText, generatedCount, elapsed, stopped, hitLimit });
  state.stopRequested = false;
  refreshGuardHint();
  setBusyUI(false);
}

async function sendMessage(rawText) {
  const text = String(rawText ?? "").trim();
  if (!text || !state.ready || state.busy) return;
  els.input.value = "";
  autoResizeInput();
  els.chips.classList.add("hidden");
  hideContinueButtons();
  refreshGuardHint();

  appendMessage({ role: "user", text });
  const conv = currentConversation();
  if (conv && conv.history.length === 0) {
    conv.title = titleFromText(text);
    renderConversationList();
  }

  const fallback = state.modelKey === "persona" && state.guardOn ? personaFallback(text, state.history) : null;
  if (fallback) {
    appendMessage({ role: "assistant", text: fallback, badge: "人设兜底", fallback: true });
    state.history.push({ user: text, assistant: fallback });
    persistSessions();
    renderConversationList();
    els.speedText.textContent = "兜底回复";
    refreshGuardHint("本次使用了人设兜底");
    updateSendButton();
    els.input.focus({ preventScroll: true });
    return;
  }

  setBusyUI(true);
  setStatus("on", "生成中");
  els.speedText.textContent = "生成中…";

  const assistant = appendMessage({
    role: "assistant",
    text: "",
    badge: MODEL.label,
    pending: true,
    streaming: false,
  });

  const prompt =
    state.modelKey === "base"
      ? buildRawPrompt(state.tokenizer, text, MAX_NEW)
      : ROLE_KEYS.has(state.modelKey)
        ? buildRolePrompt(state.tokenizer, state.history, text, MAX_NEW)
        : buildChatPrompt(state.tokenizer, state.history, text, MAX_NEW);
  const ctxInfo = prompt.info;
  state.lastInfo = ctxInfo;
  els.ctxText.textContent = `${ctxInfo.used} / ${MAX_CTX}`;

  let streamed = "";
  const streamer = new TextStreamer(state.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (chunk) => {
      streamed += chunk;
      assistant.bubble.classList.remove("is-streaming");
      assistant.bubble.textContent = streamed;
      assistant.bubble.classList.add("is-streaming");
      scrollToBottom();
    },
  });

  let result;
  try {
    result = await generateOnce(prompt, streamer);
  } catch (err) {
    markGenerationError(err, assistant);
    return;
  }
  const { newIds, generatedCount, elapsed, stopped } = result;
  const finalText =
    state.tokenizer.decode(newIds, { skip_special_tokens: true }).trim() ||
    streamed.trim() ||
    "（模型没有生成内容）";
  // If generation used the whole token budget without emitting EOS, the reply
  // was cut off mid-sentence. Offer an on-demand continuation button.
  const hitLimit =
    !stopped &&
    newIds.length >= MAX_NEW &&
    (newIds.length === 0 || Number(newIds[newIds.length - 1]) !== 1);
  finishAssistant({ assistant, text: finalText, generatedCount, elapsed, stopped, hitLimit });
  state.history.push({ user: text, assistant: finalText });
  persistSessions();
  state.stopRequested = false;
  refreshGuardHint();
  setBusyUI(false);
}

// ---------- events ----------

els.input.addEventListener("input", () => {
  autoResizeInput();
  updateSendButton();
});

els.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!els.sendBtn.disabled) sendMessage(els.input.value);
  }
});

els.sendBtn.addEventListener("click", () => sendMessage(els.input.value));

els.stopBtn.addEventListener("click", () => {
  if (!state.busy) return;
  state.stopRequested = true;
  els.stopBtn.disabled = true;
  els.stopBtn.textContent = "正在停止…";
  setStatus("on", "停止中");
});

els.messages.addEventListener("click", (e) => {
  const btn = e.target.closest(".continue-btn");
  if (!btn) return;
  const row = btn.closest(".msg");
  if (row) continueGeneration(row);
});

els.temp.addEventListener("input", () => {
  els.tempVal.textContent = Number(els.temp.value).toFixed(2);
  try { localStorage.setItem(TEMP_KEY, els.temp.value); } catch (err) { /* ignore */ }
});

els.newChatBtn.addEventListener("click", () => createConversation());

els.conversationList.addEventListener("click", (e) => {
  const item = e.target.closest(".conv-item");
  if (!item) return;
  const id = item.dataset.id;
  if (e.target.closest(".conv-del")) {
    e.stopPropagation();
    deleteConversation(id);
    return;
  }
  enterConversation(id);
});

els.guardToggle.addEventListener("change", () => {
  state.guardOn = els.guardToggle.checked;
  refreshGuardHint();
});

els.chips.addEventListener("click", (e) => {
  const chip = e.target.closest(".chip");
  if (!chip || !state.ready || state.busy) return;
  const text = chip.dataset.prompt || "";
  if (text) sendMessage(text);
});

els.modelSelect.addEventListener("change", () => {
  const key = els.modelSelect.value;
  const url = new URL(location.href);
  if (key === "v7c") url.searchParams.delete("model");
  else url.searchParams.set("model", key);
  location.href = url.toString();
});

els.retryBtn.addEventListener("click", () => loadModel(state.forcedDevice));
els.fallbackBtn.addEventListener("click", () => loadModel("wasm"));
els.switchRuntimeBtn.addEventListener("click", () => {
  const next = state.runtime?.device === "webgpu" ? "wasm" : "webgpu";
  const url = new URL(location.href);
  url.searchParams.set("device", next);
  location.href = url.toString();
});

els.tempVal.textContent = Number(els.temp.value).toFixed(2);
els.modelSelect.value = state.modelKey;
els.modelValue.textContent = MODEL.label;
if (state.modelKey === "base" || ROLE_KEYS.has(state.modelKey)) els.guardRow?.classList.add("hidden");
autoResizeInput();
loadModel(state.forcedDevice);
