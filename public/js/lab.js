// Strawberry Lab: live token split + truth on the client, LLM answer from /api/count_letters.
import { post, health, debounce } from "./api.js";
import { renderTokens, segmented } from "./tokens.js";

const $ = (id) => document.getElementById(id);
const wordEl = $("word");
const letterEl = $("letter");
const askBtn = $("ask");
const WORD_RE = /^[A-Za-z]{1,30}$/;
const LETTER_RE = /^[A-Za-z]$/;
let splitVocab = null;
let split = [];
let busy = false;
let cooldownTimer = null;

const modeCtl = segmented($("mode"), () => { updatePrompt(); resetAnswer(); });
const modelCtl = segmented($("model"), () => resetAnswer());

function valid() {
  const w = wordEl.value.trim();
  const l = letterEl.value.trim();
  const wOk = WORD_RE.test(w);
  const lOk = LETTER_RE.test(l);
  $("word-err").textContent = wOk ? "" : "Use 1-30 letters A-Z (no spaces, digits or accents).";
  $("letter-err").textContent = lOk ? "" : "One letter A-Z.";
  wordEl.setAttribute("aria-invalid", String(!wOk));
  letterEl.setAttribute("aria-invalid", String(!lOk));
  return wOk && lOk ? { word: w.toLowerCase(), letter: l.toLowerCase() } : null;
}

function updatePrompt() {
  const v = valid();
  if (!v) { $("prompt-preview").textContent = ""; return; }
  const shown = modeCtl.value() === "spelled" ? v.word.split("").join(" ") : `"${v.word}"`;
  $("prompt-preview").textContent = `Prompt: How many "${v.letter}" in ${shown}?`;
}

function resetAnswer() {
  $("llm").textContent = "?";
  $("verdict").textContent = 'Press "Ask the LLM"';
  $("verdict").className = "verdict";
  $("raw").textContent = "";
  $("degraded").hidden = true;
  $("error").hidden = true;
  explain(null);
}

function plural(n, s) { return `${n} ${s}${n === 1 ? "" : "s"}`; }

function explain(result) {
  const v = valid();
  if (!v) { $("explain").textContent = ""; return; }
  const truth = v.word.split(v.letter).length - 1;
  const pieces = split.map((t) => t.display);
  const holding = pieces.filter((p) => p.toLowerCase().includes(v.letter));
  const quoted = pieces.map((p) => `"${p}"`).join(" + ");
  let s;
  if (truth === 0) {
    s = `"${v.word}" has no "${v.letter}" at all, which is a good trick question.`;
  } else if (pieces.length === 1) {
    s = `Our tokenizer keeps "${v.word}" as a single token. The model gets one ID and has to remember its spelling to find the ${plural(truth, `"${v.letter}"`)}.`;
  } else {
    s = `Our tokenizer splits the word into ${pieces.length} tokens: ${quoted}. The ${plural(truth, `"${v.letter}"`)} ${truth === 1 ? "is" : "are"} hidden inside ${plural(holding.length, "token")}; the model sees token IDs, not letters, so it must recall each token's spelling and add the counts.`;
  }
  if (modeCtl.value() === "spelled") {
    s += " In spelled-out mode every letter is sent separately, so each one becomes its own token and counting is much easier.";
  }
  if (result && result.llm_answer !== null && result.llm_answer !== undefined) {
    s += result.correct
      ? ` This time the model got it right (${result.llm_answer}).`
      : ` This time the model said ${result.llm_answer} instead of ${truth}.`;
    if (modelCtl.value() === "reasoning") {
      s += " Reasoning models often spell the word out for themselves before answering, which works around tokenization.";
    }
  }
  $("explain").textContent = s;
}

async function refreshSplit() {
  const v = valid();
  updatePrompt();
  if (!v) {
    renderTokens($("split"), [], { emptyText: "Enter a valid word." });
    $("truth").textContent = "-";
    return;
  }
  $("truth").textContent = String(v.word.split(v.letter).length - 1);
  try {
    const body = { text: v.word };
    if (splitVocab) body.vocab_size = splitVocab;
    const d = await post("/api/encode", body);
    split = d.tokens;
    $("split-caption").textContent =
      `Our tokenizer at ${d.vocab_size.toLocaleString()} tokens. The "${v.letter}" is highlighted inside each token.`;
    renderTokens($("split"), d.tokens, { highlightLetter: v.letter });
  } catch (err) {
    split = [];
    renderTokens($("split"), [], { emptyText: `Couldn't load the token split: ${err.message}` });
  }
  explain(null);
}

function startCooldown(seconds) {
  clearInterval(cooldownTimer);
  let left = seconds;
  askBtn.disabled = true;
  const tick = () => {
    askBtn.textContent = left > 0 ? `Try again in ${left} s` : "Ask the LLM";
    if (left <= 0) { clearInterval(cooldownTimer); askBtn.disabled = false; }
    left -= 1;
  };
  tick();
  cooldownTimer = setInterval(tick, 1000);
}

function showLoading() {
  const sk = document.createElement("span");
  sk.className = "skeleton";
  sk.style.cssText = "display:block;width:2.5ch;height:40px";
  $("llm").replaceChildren(sk);
  $("verdict").textContent = "Asking the model...";
  $("verdict").className = "verdict";
  $("raw").textContent = "";
  $("answers").setAttribute("aria-busy", "true");
}

function showResult(r) {
  $("llm").textContent = r.llm_answer === null || r.llm_answer === undefined ? "?" : String(r.llm_answer);
  $("verdict").textContent = r.llm_answer === null || r.llm_answer === undefined
    ? "✗ Couldn't read a number" : r.correct ? "✓ Correct" : `✗ Wrong (truth is ${r.truth})`;
  $("verdict").className = `verdict ${r.correct ? "ok" : "bad"}`;
  const who = [r.model, r.provider].filter(Boolean).join(" via ");
  const tags = [who, r.cached ? (r.degraded ? "recorded answer" : "cached") : "live"].filter(Boolean).join(" · ");
  $("raw").textContent = `${tags}${r.raw_reply ? ` · reply: "${r.raw_reply.slice(0, 120)}"` : ""}`;
  if (r.degraded && r.message) {
    $("degraded").textContent = r.message;
    $("degraded").hidden = false;
  }
  explain(r);
}

async function ask(e) {
  e.preventDefault();
  const v = valid();
  if (!v || busy) return;
  busy = true;
  askBtn.disabled = true;
  $("error").hidden = true;
  $("degraded").hidden = true;
  showLoading();
  try {
    const r = await post("/api/count_letters", {
      word: v.word, letter: v.letter, mode: modeCtl.value(), model: modelCtl.value(),
    }, { timeout: 25000 });
    showResult(r);
  } catch (err) {
    $("llm").textContent = "?";
    $("verdict").textContent = "";
    $("error-text").textContent = err.code === "AI_UNAVAILABLE"
      ? `${err.message} The token split and true count above still work.`
      : err.message;
    $("error").hidden = false;
    if (err.code === "RATE_LIMITED") startCooldown(err.retryAfter || 30);
    explain(null);
  } finally {
    $("answers").setAttribute("aria-busy", "false");
    busy = false;
    if (!cooldownTimer || askBtn.textContent === "Ask the LLM") askBtn.disabled = false;
  }
}

const onInput = debounce(() => { resetAnswer(); refreshSplit(); }, 250);
wordEl.addEventListener("input", onInput);
letterEl.addEventListener("input", onInput);
$("form").addEventListener("submit", ask);
document.querySelectorAll("[data-word]").forEach((b) =>
  b.addEventListener("click", () => {
    wordEl.value = b.dataset.word;
    letterEl.value = b.dataset.letter;
    resetAnswer();
    refreshSplit();
  })
);

(async function init() {
  const h = await health();
  if (h && h.vocab_sizes && h.vocab_sizes.length) {
    const sizes = h.vocab_sizes.filter((s) => s <= 4096);
    splitVocab = sizes.length ? sizes[sizes.length - 1] : h.vocab_sizes[0];
  }
  resetAnswer();
  refreshSplit();
})();
