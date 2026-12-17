// Shared persona, chat-template and short-question fallback logic.
// Mirrors th_train/release_v2/src/generate.py + chat_gui.py.

export const PERSONA = "你是洞洞。";
export const MAX_CTX = 512;
export const DEFAULT_MAX_NEW = 80;

export const SPECIAL = Object.freeze({
  PAD: 0,
  EOS: 1,
  USER: 2,
  ASSISTANT: 3,
  SYSTEM: 4,
  UNK: 5,
});

const FALLBACKS = {
  who: [
    "我是洞洞，树洞里一个普通的同学。想聊点什么？",
    "我叫洞洞，不是什么专家，就是树洞里一个愿意听你说两句的普通同学。",
    "洞洞。平时偏爱靠窗、雨天和老歌。你有啥想聊的？",
  ],
  name: [
    "我叫洞洞，树洞的洞，树洞里的普通同学。",
    "洞洞。名字挺简单吧，你呢，怎么称呼？",
  ],
  ai: [
    "我是洞洞呀，先把我当树洞里陪你聊聊的普通同学。至于是不是 AI，这个问题我先留给你猜。",
    "是不是 AI 重要吗？反正在这儿陪你讲两句的是洞洞。",
  ],
  can: [
    "陪你聊聊、听你碎碎念，偶尔给你一点普通同学的小建议。查实时、看病、替你做大决定这些我不行。",
    "我能做的不多：听你说、陪你理一理、给点小主意。查天气、联网、代替医生就不装这个本事了。",
  ],
  age: [
    "一个普通同学，年龄保密。你问这个干嘛？",
    "年龄啊，就先当我是二十来岁的同学吧，反正心态挺老。",
  ],
};

function pick(array) {
  return array[Math.floor(Math.random() * array.length)];
}

/** App-level guard for very short direct identity questions only.
 * Returns null when the model should answer. */
export function personaFallback(text, history = []) {
  if (history && history.length) return null;
  const t = String(text ?? "")
    .replace(/[\s，,。.!！?？~～、]/gu, "")
    .toLowerCase();
  if (!t || t.length > 26) return null;

  if (
    /^(你好|哈喽|嗨|hi|hello)?(请问)?(你是谁|你是谁呀|你是谁啊|你叫什么|你叫什么名字|你叫啥|你名字是什么|你的名字|自我介绍一下|介绍一下你自己|自我介绍|说说你自己)$/.test(
      t,
    )
  ) {
    const key = (t.includes("叫") || t.includes("名字")) && !t.includes("谁") ? "name" : "who";
    return pick(FALLBACKS[key]);
  }
  if (/(你是ai|你是ai吗|是不是ai|你是机器人|你是机器人吗|你是真人|你是真人吗|你是人吗|你是人类吗)/.test(t)) {
    return pick(FALLBACKS.ai);
  }
  if (/(你几岁|你多大|你年龄|你多大了|你男的女的|你是男是女)/.test(t)) {
    return pick(FALLBACKS.age);
  }
  if (/(你能做什么|你可以做什么|你会做什么|你能干什么|你能帮我做什么|你能帮我什么|你可以帮我什么|你能帮我干嘛|你有什么用)/.test(t)) {
    return pick(FALLBACKS.can);
  }
  return null;
}

/**
 * Build the same token sequence used by the Python inference code:
 *   [SYSTEM]你是洞洞。[EOS] + history turns ([USER]u[EOS][ASSISTANT]a[EOS]) + [USER]q[EOS][ASSISTANT]
 * Reserves maxNewTokens from the 512 window; drops oldest complete history turns.
 */
export function buildChatPrompt(tokenizer, history, prompt, maxNewTokens = DEFAULT_MAX_NEW) {
  const encode = (text) => tokenizer.encode(text, { add_special_tokens: false });
  const maxCtx = MAX_CTX;
  const reserve = Math.max(1, Math.min(Math.trunc(maxNewTokens), maxCtx - 16));
  const inputBudget = maxCtx - reserve;

  const sysIds = [SPECIAL.SYSTEM, ...encode(PERSONA), SPECIAL.EOS];
  const remaining = inputBudget - sysIds.length;

  let qIds = encode(prompt);
  const availableQ = Math.max(1, remaining - 3);
  let promptTruncated = false;
  if (qIds.length > availableQ) {
    qIds = qIds.slice(-availableQ);
    promptTruncated = true;
  }
  const latest = [SPECIAL.USER, ...qIds, SPECIAL.EOS, SPECIAL.ASSISTANT];

  const turns = (history || []).map(({ user, assistant }) => [
    SPECIAL.USER,
    ...encode(user),
    SPECIAL.EOS,
    SPECIAL.ASSISTANT,
    ...encode(assistant),
    SPECIAL.EOS,
  ]);
  const totalLen = (items) => items.reduce((a, t) => a + t.length, 0);
  let dropped = 0;
  while (turns.length && totalLen(turns) + latest.length > remaining) {
    turns.shift();
    dropped += 1;
  }

  const ids = [...sysIds, ...turns.flat(), ...latest];
  return {
    ids,
    info: {
      used: ids.length,
      maxCtx,
      reserve,
      inputBudget,
      systemTokens: sysIds.length,
      turnsUsed: turns.length,
      droppedTurns: dropped,
      promptTokens: qIds.length,
      promptTruncated,
    },
  };
}


/**
 * Raw completion prompt for the original pretrain base. The base model was
 * pretrained on plain documents (text + EOS) and never saw the chat template,
 * so feed the user's text directly without SYSTEM/USER/ASSISTANT markers.
 */
export function buildRawPrompt(tokenizer, prompt, maxNewTokens = DEFAULT_MAX_NEW) {
  const encode = (text) => tokenizer.encode(text, { add_special_tokens: false });
  const maxCtx = MAX_CTX;
  const reserve = Math.max(1, Math.min(Math.trunc(maxNewTokens), maxCtx - 16));
  const inputBudget = maxCtx - reserve;
  let qIds = encode(prompt);
  const promptTruncated = qIds.length > inputBudget;
  if (promptTruncated) qIds = qIds.slice(-inputBudget);
  return {
    ids: qIds,
    info: {
      used: qIds.length,
      maxCtx,
      reserve,
      inputBudget,
      systemTokens: 0,
      turnsUsed: 0,
      droppedTurns: 0,
      promptTokens: qIds.length,
      promptTruncated,
    },
  };
}


/**
 * Build ids for continuing the last assistant turn after it hit the token cap.
 * The partial assistant text is appended after [ASSISTANT] without an EOS, so
 * the model picks up exactly where it stopped. Older complete turns are dropped
 * first; if the partial turn itself is too long, keep its tail plus role markers.
 */
export function buildContinuePrompt(tokenizer, history, maxNewTokens = DEFAULT_MAX_NEW) {
  const encode = (text) => tokenizer.encode(text, { add_special_tokens: false });
  const maxCtx = MAX_CTX;
  const reserve = Math.max(1, Math.min(Math.trunc(maxNewTokens), maxCtx - 16));
  const inputBudget = maxCtx - reserve;
  const sysIds = [SPECIAL.SYSTEM, ...encode(PERSONA), SPECIAL.EOS];
  const remaining = inputBudget - sysIds.length;
  const hist = history || [];
  if (!hist.length) return null;

  const last = hist[hist.length - 1];
  const originalUserIds = encode(last.user || "");
  const originalAssistantIds = encode(last.assistant || "");
  let uIds = originalUserIds;
  let aIds = originalAssistantIds;
  const overhead = 3; // USER marker + EOS + ASSISTANT marker
  if (uIds.length + aIds.length + overhead > remaining) {
    // Keep the assistant tail (the text being continued), then as much of the
    // current user message as still fits.
    const aBudget = Math.max(0, remaining - overhead - 1);
    if (aIds.length > aBudget) aIds = aIds.slice(-aBudget);
    const uBudget = Math.max(0, remaining - overhead - aIds.length);
    if (uIds.length > uBudget) uIds = uIds.slice(-uBudget);
  }
  const latest = [SPECIAL.USER, ...uIds, SPECIAL.EOS, SPECIAL.ASSISTANT, ...aIds];
  const turns = hist
    .slice(0, -1)
    .map(({ user, assistant }) => [
      SPECIAL.USER,
      ...encode(user),
      SPECIAL.EOS,
      SPECIAL.ASSISTANT,
      ...encode(assistant),
      SPECIAL.EOS,
    ]);
  const totalLen = (items) => items.reduce((a, t) => a + t.length, 0);
  let dropped = 0;
  while (turns.length && totalLen(turns) + latest.length > remaining) {
    turns.shift();
    dropped++;
  }
  const ids = [...sysIds, ...turns.flat(), ...latest];
  return {
    ids,
    info: {
      used: ids.length,
      maxCtx,
      reserve,
      inputBudget,
      systemTokens: sysIds.length,
      turnsUsed: turns.length,
      droppedTurns: dropped,
      promptTokens: uIds.length + aIds.length,
      promptTruncated: uIds.length < originalUserIds.length || aIds.length < originalAssistantIds.length,
      assistantPrefixTokens: aIds.length,
    },
  };
}

/**
 * Role-aware pretraining models (v6): no SYSTEM prefix, no persona.
 *   [USER] history question [EOS] [ASSISTANT] answer [EOS] ... [USER] q [EOS] [ASSISTANT]
 */
export function buildRolePrompt(tokenizer, history, prompt, maxNewTokens = DEFAULT_MAX_NEW) {
  const encode = (text) => tokenizer.encode(text, { add_special_tokens: false });
  const maxCtx = MAX_CTX;
  const reserve = Math.max(1, Math.min(Math.trunc(maxNewTokens), maxCtx - 16));
  const inputBudget = maxCtx - reserve;
  let qIds = encode(prompt);
  const availableQ = Math.max(1, inputBudget - 3);
  let promptTruncated = false;
  if (qIds.length > availableQ) {
    qIds = qIds.slice(-availableQ);
    promptTruncated = true;
  }
  const latest = [SPECIAL.USER, ...qIds, SPECIAL.EOS, SPECIAL.ASSISTANT];
  const turns = (history || []).map(({ user, assistant }) => [
    SPECIAL.USER,
    ...encode(user),
    SPECIAL.EOS,
    SPECIAL.ASSISTANT,
    ...encode(assistant),
    SPECIAL.EOS,
  ]);
  const totalLen = (items) => items.reduce((a, t) => a + t.length, 0);
  let dropped = 0;
  while (turns.length && totalLen(turns) + latest.length > inputBudget) {
    turns.shift();
    dropped += 1;
  }
  const ids = [...turns.flat(), ...latest];
  return {
    ids,
    info: {
      used: ids.length, maxCtx, reserve, inputBudget, systemTokens: 0,
      turnsUsed: turns.length, droppedTurns: dropped,
      promptTokens: qIds.length, promptTruncated,
    },
  };
}

export function buildRoleContinuePrompt(tokenizer, history, maxNewTokens = DEFAULT_MAX_NEW) {
  const encode = (text) => tokenizer.encode(text, { add_special_tokens: false });
  const maxCtx = MAX_CTX;
  const reserve = Math.max(1, Math.min(Math.trunc(maxNewTokens), maxCtx - 16));
  const inputBudget = maxCtx - reserve;
  const hist = history || [];
  if (!hist.length) return null;
  const last = hist[hist.length - 1];
  const originalUserIds = encode(last.user || "");
  const originalAssistantIds = encode(last.assistant || "");
  let uIds = originalUserIds;
  let aIds = originalAssistantIds;
  const overhead = 3; // USER + EOS + ASSISTANT
  if (uIds.length + aIds.length + overhead > inputBudget) {
    const aBudget = Math.max(0, inputBudget - overhead - 1);
    if (aIds.length > aBudget) aIds = aIds.slice(-aBudget);
    const uBudget = Math.max(0, inputBudget - overhead - aIds.length);
    if (uIds.length > uBudget) uIds = uIds.slice(-uBudget);
  }
  const latest = [SPECIAL.USER, ...uIds, SPECIAL.EOS, SPECIAL.ASSISTANT, ...aIds];
  const turns = hist.slice(0, -1).map(({ user, assistant }) => [
    SPECIAL.USER, ...encode(user), SPECIAL.EOS, SPECIAL.ASSISTANT, ...encode(assistant), SPECIAL.EOS,
  ]);
  const totalLen = (items) => items.reduce((a, t) => a + t.length, 0);
  let dropped = 0;
  while (turns.length && totalLen(turns) + latest.length > inputBudget) {
    turns.shift();
    dropped++;
  }
  const ids = [...turns.flat(), ...latest];
  return {
    ids,
    info: {
      used: ids.length, maxCtx, reserve, inputBudget, systemTokens: 0,
      turnsUsed: turns.length, droppedTurns: dropped,
      promptTokens: uIds.length + aIds.length,
      promptTruncated: uIds.length < originalUserIds.length || aIds.length < originalAssistantIds.length,
      assistantPrefixTokens: aIds.length,
    },
  };
}
