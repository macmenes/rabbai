/* RabbAI PWA front end.
   Streams from POST /api/chat, which emits SSE frames of the shape
   {type: "start"|"reasoning"|"content"|"done"|"saved"|"error", ...}. */

const $ = (sel) => document.querySelector(sel);

const state = {
  mode: "chat",
  conversationId: null,
  streaming: false,
  today: new Date().toISOString().slice(0, 10),
  floor: { modeh_ani: false, shema: false, avot: false },
};

const transcript = $("#transcript");
const messageBox = $("#message");
const sendBtn = $("#send");
const refRow = $("#ref-row");
const refInput = $("#ref");

/* ---------- rendering ---------- */

const HEBREW = /[֐-׿]/;

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

// Wrap runs of Hebrew so they get the RTL serif treatment.
//
// The run must START and END on a Hebrew character. Letting it trail into
// neighbouring punctuation puts that punctuation inside an RTL isolate, which
// flips it to the wrong side — "נֹתֵן (noten)" renders as ") נֹתֵן noten)".
// Interior spaces and maqaf are allowed so a Hebrew phrase stays one run.
const HEBREW_RUN = /[֐-׿]+(?:[\s־׳״]+[֐-׿]+)*/g;

function markHebrew(text) {
  return text.replace(HEBREW_RUN, (run) => `<span class="he">${run}</span>`);
}

// Deliberately small Markdown subset — headings, lists, bold, italic, code,
// blockquote. Enough for what the model actually emits, and no dependency.
function renderMarkdown(src) {
  const lines = escapeHtml(src).split("\n");
  const out = [];
  let listType = null;
  let para = [];

  const flushPara = () => {
    if (para.length) {
      out.push(`<p>${inline(para.join(" "))}</p>`);
      para = [];
    }
  };
  const flushList = () => {
    if (listType) { out.push(`</${listType}>`); listType = null; }
  };

  const inline = (s) => markHebrew(
    s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
     .replace(/(^|[\s(])\*([^*\n]+)\*/g, "$1<em>$2</em>")
     .replace(/`([^`]+)`/g, "<code>$1</code>")
  );

  for (const raw of lines) {
    const line = raw.trimEnd();

    if (!line.trim()) { flushPara(); flushList(); continue; }

    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    if (heading) {
      flushPara(); flushList();
      const level = Math.min(heading[1].length + 1, 4);
      out.push(`<h${level}>${inline(heading[2])}</h${level}>`);
      continue;
    }

    if (/^>\s?/.test(line)) {
      flushPara(); flushList();
      out.push(`<blockquote>${inline(line.replace(/^>\s?/, ""))}</blockquote>`);
      continue;
    }

    const ol = line.match(/^\s*(\d+)[.)]\s+(.*)$/);
    const ul = line.match(/^\s*[-*•]\s+(.*)$/);
    if (ol || ul) {
      flushPara();
      const want = ol ? "ol" : "ul";
      if (listType !== want) { flushList(); out.push(`<${want}>`); listType = want; }
      out.push(`<li>${inline(ol ? ol[2] : ul[1])}</li>`);
      continue;
    }

    flushList();
    para.push(line.trim());
  }
  flushPara(); flushList();

  let html = out.join("\n");
  // Give the closing Socratic question its own frame.
  html = html.replace(
    /<p>((?:<strong>)?\s*(?:l['’]chshov|לחשוב)\b[\s\S]*?)<\/p>/i,
    '<p class="lchshov">$1</p>'
  );
  return html;
}

function clearEmpty() {
  const empty = $("#empty");
  if (empty) empty.remove();
}

function addUserTurn(text, ref) {
  clearEmpty();
  const el = document.createElement("div");
  el.className = "turn user";
  el.innerHTML =
    `<div class="meta">${state.mode}${ref ? " · " + escapeHtml(ref) : ""}</div>` +
    `<div class="body">${renderMarkdown(text)}</div>`;
  transcript.appendChild(el);
  scroll();
}

function addAssistantTurn() {
  clearEmpty();
  const el = document.createElement("div");
  el.className = "turn assistant";
  el.innerHTML = `
    <div class="meta"><span class="tier-pill" data-tier></span><span data-routing></span></div>
    <details class="thinking" hidden><summary>Thinking</summary><div class="stream"></div></details>
    <div class="body"></div>`;
  transcript.appendChild(el);
  scroll();
  return {
    root: el,
    meta: el.querySelector(".meta"),
    pill: el.querySelector("[data-tier]"),
    routing: el.querySelector("[data-routing]"),
    thinking: el.querySelector("details.thinking"),
    thinkingStream: el.querySelector(".stream"),
    body: el.querySelector(".body"),
  };
}

function scroll() {
  transcript.scrollTop = transcript.scrollHeight;
  window.scrollTo(0, document.body.scrollHeight);
}

/* ---------- streaming ---------- */

async function send(text) {
  if (state.streaming || !text.trim()) return;
  const ref = state.mode === "learning" ? refInput.value.trim() : "";

  addUserTurn(text, ref);
  messageBox.value = "";
  autoGrow();
  setStreaming(true);

  const turn = addAssistantTurn();
  let content = "";
  let reasoning = "";
  let truncatedNote = "";
  const cursor = '<span class="cursor"></span>';

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: text,
        mode: state.mode,
        ref,
        conversation_id: state.conversationId,
      }),
    });

    if (!resp.ok || !resp.body) {
      throw new Error(`Server returned ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        const line = frame.trim();
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (payload === "[DONE]") continue;

        let evt;
        try { evt = JSON.parse(payload); } catch { continue; }

        if (evt.type === "start") {
          state.conversationId = evt.conversation_id;
          turn.pill.textContent = evt.tier;
          turn.pill.className = `tier-pill ${evt.tier}`;
          turn.routing.textContent = evt.routing || "";
        } else if (evt.type === "reasoning") {
          reasoning += evt.text;
          turn.thinking.hidden = false;
          turn.thinkingStream.textContent = reasoning;
          turn.thinkingStream.scrollTop = turn.thinkingStream.scrollHeight;
        } else if (evt.type === "content") {
          content += evt.text;
          turn.body.innerHTML = renderMarkdown(content) + cursor;
          scroll();
        } else if (evt.type === "done") {
          const u = evt.usage || {};
          if (u.completion_tokens) {
            $("#hint-right").textContent =
              `${u.prompt_tokens || 0} in / ${u.completion_tokens} out · ${evt.model}`;
          }
        } else if (evt.type === "truncated") {
          truncatedNote = evt.message;
        } else if (evt.type === "error") {
          throw new Error(evt.message);
        }
      }
    }

    turn.body.innerHTML =
      (content
        ? renderMarkdown(content)
        : '<span class="error">No answer was returned.</span>') +
      (truncatedNote ? `<p class="truncated">${escapeHtml(truncatedNote)}</p>` : "");
    // Collapse the thinking panel once the answer has landed.
    turn.thinking.open = false;
  } catch (err) {
    turn.body.innerHTML = `<div class="error">${escapeHtml(err.message)}</div>`;
  } finally {
    setStreaming(false);
    scroll();
  }
}

function setStreaming(on) {
  state.streaming = on;
  sendBtn.disabled = on;
  sendBtn.textContent = on ? "…" : "Ask";
}

/* ---------- modes ---------- */

$("#modebar").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-mode]");
  if (!btn) return;
  state.mode = btn.dataset.mode;
  for (const b of $("#modebar").querySelectorAll("button")) {
    b.setAttribute("aria-pressed", String(b === btn));
  }
  refRow.hidden = state.mode !== "learning";
  const placeholders = {
    learning: "What should we work through in this text?",
    chat: "Ask, or paste a text to work through…",
    recap: "What have I covered lately?",
    quiz: "Quiz me on what I've studied.",
    reminder: "Check in on today.",
  };
  messageBox.placeholder = placeholders[state.mode] || placeholders.chat;
  messageBox.focus();
});

/* ---------- composer ---------- */

function autoGrow() {
  messageBox.style.height = "auto";
  messageBox.style.height = Math.min(messageBox.scrollHeight, 180) + "px";
}

messageBox.addEventListener("input", autoGrow);
messageBox.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    send(messageBox.value);
  }
});

$("#composer").addEventListener("submit", (e) => {
  e.preventDefault();
  send(messageBox.value);
});

/* ---------- parsha ---------- */

async function loadParsha() {
  const strip = $("#parsha-strip");
  try {
    const p = await (await fetch("/api/parsha")).json();
    if (p.error) throw new Error(p.error);
    const aliyah = p.aliyot && p.aliyot.length ? p.aliyot[0] : p.ref;
    strip.innerHTML =
      `<span>This week: <strong>${escapeHtml(p.name)}</strong></span>` +
      `<span class="he">${escapeHtml(p.he_name)}</span>` +
      `<span>${escapeHtml(p.ref)}</span>` +
      `<button type="button" id="study-parsha">Study ${escapeHtml(aliyah)}</button>`;
    $("#study-parsha").addEventListener("click", () => {
      for (const b of $("#modebar").querySelectorAll("button")) {
        b.setAttribute("aria-pressed", String(b.dataset.mode === "learning"));
      }
      state.mode = "learning";
      refRow.hidden = false;
      refInput.value = aliyah;
      messageBox.value = "Walk me through this, verse by verse.";
      messageBox.focus();
      autoGrow();
    });
  } catch (err) {
    strip.innerHTML = `<span class="loading">Parsha unavailable (${escapeHtml(err.message)})</span>`;
  }
}

/* ---------- prayer floor ---------- */

async function loadFloor() {
  try {
    const data = await (await fetch("/api/prayer")).json();
    const today = (data.history || []).find((r) => r.day === state.today);
    if (today) {
      state.floor = {
        modeh_ani: !!today.modeh_ani,
        shema: !!today.shema,
        avot: !!today.avot,
      };
    }
    paintFloor(data.streak || 0);
  } catch { /* offline — leave the toggles at their defaults */ }
}

function paintFloor(streak) {
  for (const btn of $("#floor").querySelectorAll("button.check")) {
    btn.setAttribute("aria-pressed", String(!!state.floor[btn.dataset.key]));
  }
  const el = $("#streak");
  el.textContent = streak ? `${streak} day${streak === 1 ? "" : "s"}` : "";
}

$("#floor").addEventListener("click", async (e) => {
  const btn = e.target.closest("button.check");
  if (!btn) return;
  const key = btn.dataset.key;
  state.floor[key] = !state.floor[key];
  paintFloor(Number(($("#streak").textContent || "0").split(" ")[0]) || 0);
  try {
    const resp = await fetch("/api/prayer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ day: state.today, ...state.floor }),
    });
    const data = await resp.json();
    paintFloor(data.streak || 0);
  } catch { /* keep the optimistic state; it syncs on next load */ }
});

/* ---------- boot ---------- */

loadParsha();
loadFloor();
autoGrow();

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js").catch(() => {});
}
