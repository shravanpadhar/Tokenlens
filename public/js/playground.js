// Playground: debounced live tokenization with a vocab-size switcher and stats.
import { post, health, debounce } from "./api.js";
import { renderTokens, segmented, fmt } from "./tokens.js";

const MAX = 5000;
const $ = (id) => document.getElementById(id);
const text = $("text");
const tokensEl = $("tokens");
const errorEl = $("error");
let vocab = 4096;
let inflight = null;
let lastGood = false;

const vocabCtl = segmented($("vocab"), (v) => {
  vocab = Number(v);
  run();
});

function setBusy(busy) {
  tokensEl.setAttribute("aria-busy", String(busy));
  $("spinner").hidden = !busy;
}

function updateCounter() {
  const n = text.value.length;
  $("counter").textContent = `${fmt(n)} / ${fmt(MAX)}`;
  $("counter").classList.toggle("over", n >= MAX);
  $("limit-msg").textContent = n >= MAX ? "Limit reached: 5,000 characters." : "";
}

function showStats(d) {
  $("s-tokens").textContent = fmt(d ? d.n_tokens : 0);
  $("s-bytes").textContent = fmt(d ? d.n_bytes : 0);
  $("s-chars").textContent = fmt(d ? d.n_chars : 0);
  $("s-bpt").firstChild.textContent = d && d.n_tokens ? `${fmt(d.bytes_per_token, 2)} ` : "0 ";
}

async function run() {
  updateCounter();
  const value = text.value;
  if (inflight) inflight.abort();
  if (!value) {
    renderTokens(tokensEl, [], { emptyText: "Type something, or try an example." });
    showStats(null);
    errorEl.hidden = true;
    setBusy(false);
    return;
  }
  const ctrl = new AbortController();
  inflight = ctrl;
  setBusy(true);
  try {
    const d = await post("/api/encode", { text: value, vocab_size: vocab }, { signal: ctrl.signal });
    if (ctrl.signal.aborted) return;
    renderTokens(tokensEl, d.tokens);
    showStats(d);
    errorEl.hidden = true;
    lastGood = true;
  } catch (err) {
    if (err.code === "ABORTED") return;
    $("error-text").textContent = err.message;
    errorEl.hidden = false; // keep the old result visible
    if (!lastGood) renderTokens(tokensEl, [], { emptyText: "No result yet." });
  } finally {
    if (inflight === ctrl) {
      inflight = null;
      setBusy(false);
    }
  }
}

const debounced = debounce(run, 300);
text.addEventListener("input", () => {
  updateCounter();
  debounced();
});
$("retry").addEventListener("click", run);
$("show-ids").addEventListener("change", (e) => tokensEl.classList.toggle("show-ids", e.target.checked));
document.querySelectorAll("[data-example]").forEach((b) =>
  b.addEventListener("click", () => {
    text.value = b.dataset.example;
    run();
    text.focus();
  })
);

(async function init() {
  const h = await health();
  if (h && h.vocab_sizes && h.vocab_sizes.length) {
    const sizes = h.vocab_sizes;
    document.querySelectorAll("#vocab button").forEach((b) => {
      const ok = sizes.includes(Number(b.dataset.value));
      b.disabled = !ok;
    });
    if (sizes.length < 5) {
      $("vocab-help").textContent += ` Sizes above ${sizes[sizes.length - 1].toLocaleString()} unlock after the full training run.`;
    }
    if (!sizes.includes(vocab)) {
      vocab = sizes[sizes.length - 1];
      vocabCtl.set(vocab);
    }
    $("placeholder-note").hidden = !(h.tokenizer && h.tokenizer.placeholder);
  }
  const params = new URLSearchParams(location.search);
  if (params.get("text")) text.value = params.get("text").slice(0, MAX);
  updateCounter();
  if (text.value) run();
  else renderTokens(tokensEl, [], { emptyText: "Type something, or try an example." });
})();
