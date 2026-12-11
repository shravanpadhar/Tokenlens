// Merge Stepper: trains the naive BPE on a tiny text (server side) and plays back each merge.
import { post, prefersReducedMotion } from "./api.js";
import { renderTokens } from "./tokens.js";

const $ = (id) => document.getElementById(id);
let data = null;
let index = 0; // 0 = initial bytes, k = after merge k
let timer = null;

const total = () => (data ? data.steps.length : 0);
const asChips = (preview) => preview.map((d) => ({ display: d }));

function setControls() {
  const has = !!data && total() > 0;
  $("play").disabled = !has;
  $("prev").disabled = !has || index === 0;
  $("next").disabled = !has || index >= total();
  $("reset").disabled = !has || index === 0;
  $("play").textContent = timer ? "Pause" : "Play";
}

function renderPairs(step) {
  const body = $("pairs");
  body.replaceChildren();
  const rows = step ? step.top_pairs : [];
  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 2;
    td.className = "muted";
    td.textContent = index === 0 && data ? "Step forward to see which pairs compete for the first merge." : "Top pairs appear here.";
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }
  rows.forEach((p, i) => {
    const tr = document.createElement("tr");
    if (i === 0) tr.className = "chosen";
    const a = document.createElement("td");
    a.className = "mono";
    a.textContent = `"${p.pair_text[0]}" + "${p.pair_text[1]}"${i === 0 ? "  ← merged" : ""}`;
    const c = document.createElement("td");
    c.className = "num";
    c.textContent = p.count;
    tr.append(a, c);
    body.appendChild(tr);
  });
}

function show() {
  if (!data) return;
  const step = index > 0 ? data.steps[index - 1] : null;
  const seq = step ? step.sequence_preview : data.initial.sequence_preview;
  const n = step ? step.n_tokens : data.initial.n_tokens;
  renderTokens($("seq"), asChips(seq));
  $("progress").textContent = `Step ${index} of ${total()}`;
  $("step-title").textContent = step
    ? `Merge ${step.step}: "${step.pair_text[0]}" + "${step.pair_text[1]}" → "${step.new_token}" (seen ${step.count} times, new ID ${step.new_id})`
    : `Start: ${n} byte tokens. Nothing merged yet.`;
  const shown = seq.length < n ? ` (showing the first ${seq.length})` : "";
  let note = `${n} tokens${shown}.`;
  if (index === total() && data.stopped_early) note += " Training stopped early: no remaining pair occurs at least twice.";
  $("seq-note").textContent = note;
  renderPairs(step);
  setControls();
}

function go(i) {
  index = Math.max(0, Math.min(total(), i));
  show();
}

function stop() {
  clearInterval(timer);
  timer = null;
  setControls();
}

function play() {
  if (timer) return stop();
  if (prefersReducedMotion()) return go(total()); // no animation: jump to the end
  if (index >= total()) go(0);
  timer = setInterval(() => {
    if (index >= total()) return stop();
    go(index + 1);
  }, 900);
  setControls();
}

async function train() {
  stop();
  const text = $("toy-text").value;
  const merges = Number($("toy-merges").value);
  $("toy-err").textContent = "";
  if (!text.trim()) { $("toy-err").textContent = "Enter some text to train on."; return; }
  if (text.length > 2000) { $("toy-err").textContent = "Limit is 2,000 characters."; return; }
  if (!Number.isInteger(merges) || merges < 1 || merges > 30) {
    $("toy-err").textContent = "Merges must be a whole number from 1 to 30.";
    return;
  }
  $("train").disabled = true;
  $("play").disabled = true;
  $("progress").textContent = "Training...";
  try {
    data = await post("/api/train_toy", { text, num_merges: merges });
    go(0);
    $("stepper").focus();
  } catch (err) {
    $("toy-err").textContent = err.message;
    $("progress").textContent = "Press Train to start.";
  } finally {
    $("train").disabled = false;
  }
}

$("train").addEventListener("click", train);
$("play").addEventListener("click", play);
$("prev").addEventListener("click", () => { stop(); go(index - 1); });
$("next").addEventListener("click", () => { stop(); go(index + 1); });
$("reset").addEventListener("click", () => { stop(); go(0); });
$("stepper").addEventListener("keydown", (e) => {
  if (!data || e.target.closest(".tokens")) return;
  if (e.key === "ArrowRight") { e.preventDefault(); stop(); go(index + 1); }
  if (e.key === "ArrowLeft") { e.preventDefault(); stop(); go(index - 1); }
});
