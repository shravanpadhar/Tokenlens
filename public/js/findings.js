// Findings: five Chart.js charts drawn from the notebook JSON, each with a computed takeaway
// and a table fallback. No hard-coded numbers.
import { get } from "./api.js";
import { segmented, fmt } from "./tokens.js";

const FINDINGS = "/data/findings.json";
const LETTERS = "/data/letter_count_results.json";
const charts = {};
let F = null;
let L = null;
let source = "en";

const $ = (id) => document.getElementById(id);
const card = (id) => $(id);
const part = (id, role) => card(id).querySelector(`[data-role="${role}"]`);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const pct = (x) => `${Math.round(x * 100)}%`;
const SRC = { en: "English", hi: "Hindi", code: "Python code" };
const ROLE = { small: "Small model", reasoning: "Reasoning model" };
const MODE = { direct: "direct", spelled: "spelled out" };

function theme() {
  return {
    s1: css("--series-1"), s2: css("--series-2"), s3: css("--series-3"),
    ref: css("--ref"), grid: css("--grid"), ink: css("--ink"), muted: css("--muted"),
    surface: css("--surface"),
  };
}

// ---------------------------------------------------------------- helpers
function setTakeaway(id, text) {
  part(id, "takeaway").textContent = text;
}

function setLegend(id, items) {
  const el = part(id, "legend");
  el.replaceChildren();
  items.forEach(({ label, color, dash }) => {
    const s = document.createElement("span");
    s.textContent = label;
    s.style.setProperty("--sw", color);
    if (dash) s.className = "dash";
    el.appendChild(s);
  });
}

function setTable(id, headers, rows) {
  const t = document.createElement("table");
  const thead = t.createTHead().insertRow();
  headers.forEach((h, i) => {
    const th = document.createElement("th");
    th.textContent = h;
    if (i > 0) th.className = "num";
    thead.appendChild(th);
  });
  const body = t.createTBody();
  rows.forEach((r) => {
    const tr = body.insertRow();
    r.forEach((v, i) => {
      const td = tr.insertCell();
      td.textContent = v;
      if (i > 0) td.className = "num";
    });
  });
  part(id, "table").replaceChildren(t);
}

function setLink(id, href) {
  part(id, "data-link").href = href;
}

function hideCard(id, message) {
  setTakeaway(id, message);
  part(id, "canvas").closest(".chart-box").hidden = true;
  part(id, "legend").hidden = true;
}

function baseOptions(t, { yTitle, yMax, percent = false } = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? false : { duration: 300 },
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { display: false }, // HTML legend above each chart
      tooltip: {
        callbacks: percent
          ? { label: (c) => `${c.dataset.label}: ${pct(c.parsed.y)}${ciText(c)}` }
          : { label: (c) => `${c.dataset.label}: ${fmt(c.parsed.y, 2)}` },
      },
    },
    scales: {
      x: { grid: { display: false }, ticks: { color: t.muted }, border: { color: t.grid } },
      y: {
        beginAtZero: true,
        max: yMax,
        grid: { color: t.grid },
        border: { display: false },
        ticks: { color: t.muted, callback: percent ? (v) => pct(v) : undefined },
        title: yTitle ? { display: true, text: yTitle, color: t.muted } : undefined,
      },
    },
  };
}

function ciText(c) {
  const ci = c.dataset.ci && c.dataset.ci[c.dataIndex];
  return ci ? ` (95% CI ${pct(ci[0])}-${pct(ci[1])})` : "";
}

const errorBars = {
  id: "errorBars",
  afterDatasetsDraw(chart) {
    const { ctx, scales } = chart;
    ctx.save();
    ctx.strokeStyle = css("--ink");
    ctx.lineWidth = 1.5;
    chart.data.datasets.forEach((ds, di) => {
      if (!ds.ci) return;
      const meta = chart.getDatasetMeta(di);
      if (meta.hidden) return;
      meta.data.forEach((bar, i) => {
        const ci = ds.ci[i];
        if (!ci) return;
        const top = scales.y.getPixelForValue(ci[1]);
        const bottom = scales.y.getPixelForValue(ci[0]);
        const cap = Math.min(8, bar.width / 4);
        ctx.beginPath();
        ctx.moveTo(bar.x, top); ctx.lineTo(bar.x, bottom);
        ctx.moveTo(bar.x - cap, top); ctx.lineTo(bar.x + cap, top);
        ctx.moveTo(bar.x - cap, bottom); ctx.lineTo(bar.x + cap, bottom);
        ctx.stroke();
      });
    });
    ctx.restore();
  },
};

function draw(id, config) {
  if (!window.Chart) return; // tables and takeaways still render without Chart.js
  if (charts[id]) charts[id].destroy();
  const canvas = part(id, "canvas");
  canvas.setAttribute("aria-label", part(id, "takeaway").textContent);
  charts[id] = new window.Chart(canvas, config);
}

const bar = (label, data, color, extra = {}) => ({
  label, data, backgroundColor: color, borderRadius: 4, borderSkipped: "start",
  barPercentage: 0.85, categoryPercentage: 0.8, ...extra,
});

// ---------------------------------------------------------------- charts
function drawCompression() {
  const id = "compression";
  const t = theme();
  const ours = F.compression.filter((r) => r.tokenizer.startsWith("ours-"));
  const refs = F.compression.filter((r) => !r.tokenizer.startsWith("ours-"));
  const labels = ours.map((r) => fmt(Number(r.tokenizer.slice(5))));
  const refColors = [t.ref, t.ref, t.ref];
  const dashes = [[6, 4], [2, 3], [10, 3, 2, 3]];
  const datasets = [{
    label: "ours", data: ours.map((r) => r[source]), borderColor: t.s1, backgroundColor: t.s1,
    borderWidth: 2, pointRadius: 4, pointHoverRadius: 6, tension: 0,
  }];
  refs.forEach((r, i) => datasets.push({
    label: r.tokenizer, data: labels.map(() => r[source]), borderColor: refColors[i],
    borderDash: dashes[i % dashes.length], borderWidth: 1.5, pointRadius: 0, pointHoverRadius: 0,
  }));
  const last = ours[ours.length - 1];
  const o200k = refs.find((r) => r.tokenizer === "o200k");
  let text = `At ${fmt(Number(last.tokenizer.slice(5)))} tokens, ours packs ${fmt(last[source], 2)} bytes of ${SRC[source]} per token`;
  text += o200k ? `, vs ${fmt(o200k[source], 2)} for o200k (a ~200K vocabulary trained on far more text).` : ".";
  if (ours.length > 1) {
    text += ` Going from ${labels[0]} to ${labels[labels.length - 1]} tokens improves compression ${fmt(last[source] / ours[0][source], 1)}x.`;
  }
  setTakeaway(id, text);
  // Reference lines can overlap (e.g. all near 4.5 on English), so the legend carries each value.
  setLegend(id, [{ label: "ours", color: t.s1 },
    ...refs.map((r) => ({ label: `${r.tokenizer} ${fmt(r[source], 2)}`, color: t.ref, dash: true }))]);
  const opts = baseOptions(t, { yTitle: "bytes per token (higher is better)" });
  opts.scales.x.title = { display: true, text: "our vocabulary size", color: t.muted };
  draw(id, { type: "line", data: { labels, datasets }, options: opts });
  setTable(id, ["Tokenizer", "English", "Hindi", "Code"],
    F.compression.map((r) => [r.tokenizer, fmt(r.en, 2), fmt(r.hi, 2), fmt(r.code, 2)]));
  setLink(id, FINDINGS);
}

function drawSpeed() {
  const id = "speed";
  const t = theme();
  const tr = F.training;
  setTakeaway(id, `On ${fmt(tr.bench_bytes / 1024)} KB of English and ${tr.bench_merges} merges, the optimized trainer took ${fmt(tr.optimized_seconds, 2)} s vs ${fmt(tr.naive_seconds, 2)} s: x${fmt(tr.speedup, 1)} faster, with merge-for-merge identical output.`);
  setLegend(id, []);
  const opts = baseOptions(t, { yTitle: "seconds (lower is better)" });
  draw(id, {
    type: "bar",
    data: { labels: ["Naive (full recount)", "Optimized (incremental + heap)"],
      datasets: [bar("training time (s)", [tr.naive_seconds, tr.optimized_seconds], t.s1)] },
    options: opts,
  });
  setTable(id, ["Trainer", "Seconds"], [["Naive", fmt(tr.naive_seconds, 3)], ["Optimized", fmt(tr.optimized_seconds, 3)], ["Speed-up", `x${fmt(tr.speedup, 1)}`]]);
  setLink(id, FINDINGS);
}

function drawTax() {
  const id = "tax";
  const t = theme();
  const rows = F.token_tax;
  const colors = [t.s1, t.s2, t.s3];
  const keys = ["en", "hi", "code"];
  const datasets = keys.map((k, i) => bar(SRC[k], rows.map((r) => r[`${k}_tpw`]), colors[i]));
  const ours = rows[0];
  const o200k = rows.find((r) => r.tokenizer === "o200k");
  let text = `With ${ours.tokenizer}, Hindi costs ${fmt(ours.hi_tpw / ours.en_tpw, 1)}x as many tokens per word as English`;
  text += o200k ? ` (o200k: ${fmt(o200k.hi_tpw / o200k.en_tpw, 1)}x).` : ".";
  text += " Devanagari takes 3 bytes per character, and the tokenizer saw less of it.";
  setTakeaway(id, text);
  setLegend(id, keys.map((k, i) => ({ label: SRC[k], color: colors[i] })));
  draw(id, { type: "bar", data: { labels: rows.map((r) => r.tokenizer), datasets },
    options: baseOptions(t, { yTitle: "tokens per word (lower is better)" }) });
  setTable(id, ["Tokenizer", "English", "Hindi", "Code"],
    rows.map((r) => [r.tokenizer, fmt(r.en_tpw, 2), fmt(r.hi_tpw, 2), fmt(r.code_tpw, 2)]));
  setLink(id, FINDINGS);
}

function cond(role, mode) {
  return L.conditions.find((c) => c.model_role === role && c.mode === mode);
}

function drawAccuracy() {
  const id = "accuracy";
  const t = theme();
  const roles = ["small", "reasoning"];
  const modes = ["direct", "spelled"];
  const colors = [t.s1, t.s2];
  const datasets = modes.map((m, i) => {
    const cs = roles.map((r) => cond(r, m));
    return bar(`word sent ${MODE[m]}`, cs.map((c) => (c ? c.accuracy : null)), colors[i],
      { ci: cs.map((c) => (c ? [c.ci_low, c.ci_high] : null)) });
  });
  const sd = cond("small", "direct");
  const ss = cond("small", "spelled");
  const rd = cond("reasoning", "direct");
  let text = sd && ss
    ? `The small model counts correctly ${pct(sd.accuracy)} of the time when it sees the word, and ${pct(ss.accuracy)} when the word is spelled out letter by letter.`
    : "Accuracy per condition.";
  if (rd) text += ` The reasoning model reaches ${pct(rd.accuracy)} on the plain word.`;
  setTakeaway(id, text);
  setLegend(id, modes.map((m, i) => ({ label: `word sent ${MODE[m]}`, color: colors[i] })));
  draw(id, { type: "bar", data: { labels: roles.map((r) => ROLE[r]), datasets },
    options: baseOptions(t, { yMax: 1, percent: true, yTitle: "accuracy" }), plugins: [errorBars] });
  setTable(id, ["Condition", "n", "Accuracy", "95% CI", "Mean abs. error"],
    L.conditions.map((c) => [`${ROLE[c.model_role]}, ${MODE[c.mode]}`, c.n, pct(c.accuracy),
      `${pct(c.ci_low)}-${pct(c.ci_high)}`, c.mae === null ? "-" : fmt(c.mae, 2)]));
  setLink(id, LETTERS);
}

function drawSplit() {
  const id = "split";
  const t = theme();
  const rows = L.by_split || [];
  if (!rows.length) {
    hideCard(id, "This analysis needs a tokenizer split; it appears after notebook 02 runs.");
    return;
  }
  const tok = rows.some((r) => r.tokenizer === "o200k") ? "o200k" : rows[0].tokenizer;
  const mine = rows.filter((r) => r.tokenizer === tok);
  const conds = [];
  ["small", "reasoning"].forEach((r) => ["direct", "spelled"].forEach((m) => conds.push([r, m])));
  const find = (r, m, s) => mine.find((x) => x.model_role === r && x.mode === m && x.spans === s);
  const colors = [t.s1, t.s2];
  const series = [[true, "letter in 2+ tokens"], [false, "letter in 1 token"]];
  const datasets = series.map(([flag, label], i) => {
    const cs = conds.map(([r, m]) => find(r, m, flag));
    return bar(label, cs.map((c) => (c ? c.accuracy : null)), colors[i],
      { ci: cs.map((c) => (c ? [c.ci_low, c.ci_high] : null)) });
  });
  const a = find("small", "direct", true);
  const b = find("small", "direct", false);
  setTakeaway(id, a && b
    ? `Small model, plain word (split by ${tok}): ${pct(a.accuracy)} correct when the letter is spread over 2+ tokens (n=${a.n}) vs ${pct(b.accuracy)} when it sits in one token (n=${b.n}).`
    : `Accuracy by whether the target letter is split across ${tok} tokens.`);
  setLegend(id, series.map(([, label], i) => ({ label, color: colors[i] })));
  draw(id, { type: "bar",
    data: { labels: conds.map(([r, m]) => `${r === "small" ? "Small" : "Reasoning"}, ${m}`), datasets },
    options: baseOptions(t, { yMax: 1, percent: true, yTitle: "accuracy" }), plugins: [errorBars] });
  setTable(id, ["Condition", "Letter spans tokens", "n", "Accuracy", "95% CI"],
    mine.map((c) => [`${ROLE[c.model_role]}, ${MODE[c.mode]}`, c.spans ? "yes" : "no", c.n, pct(c.accuracy),
      `${pct(c.ci_low)}-${pct(c.ci_high)}`]));
  setLink(id, LETTERS);
}

function tiles() {
  const el = $("tiles");
  el.replaceChildren();
  const add = (value, label) => {
    const d = document.createElement("div");
    d.className = "card tile";
    const v = document.createElement("span");
    v.className = "v";
    v.textContent = value;
    const k = document.createElement("span");
    k.className = "k";
    k.textContent = label;
    d.append(v, k);
    el.appendChild(d);
  };
  if (F) {
    add(`x${fmt(F.training.speedup, 1)}`, "training speed-up, identical merges");
    const ours = F.compression.filter((r) => r.tokenizer.startsWith("ours-"));
    const last = ours[ours.length - 1];
    add(fmt(last.en, 2), `bytes/token on English at ${fmt(Number(last.tokenizer.slice(5)))} tokens`);
    const tax = F.token_tax[0];
    add(`${fmt(tax.hi_tpw / tax.en_tpw, 1)}x`, "Hindi token tax vs English (ours)");
  }
  if (L) {
    const sd = cond("small", "direct");
    const ss = cond("small", "spelled");
    const sim = L.placeholder || L.dry_run ? " (simulated, pending)" : "";
    if (sd && ss) add(`${pct(sd.accuracy)} → ${pct(ss.accuracy)}`, `small model accuracy: plain → spelled out${sim}`);
  }
}

function drawAll() {
  if (F) { drawCompression(); drawSpeed(); drawTax(); }
  if (L) { drawAccuracy(); drawSplit(); }
}

function banner() {
  const notes = [];
  if (F && F.placeholder) notes.push("the tokenizer numbers come from a tiny local smoke run, not the 10 MB Kaggle corpus");
  if (L && (L.placeholder || L.dry_run)) notes.push("the letter-counting numbers come from a simulated model (dry run), not a real LLM");
  if (notes.length) {
    $("pending-text").textContent = `Until the Kaggle notebooks are run, ${notes.join(", and ")}. Treat them as layout previews.`;
    $("pending").hidden = false;
  }
}

async function waitForChart() {
  for (let i = 0; i < 100 && !window.Chart; i++) await new Promise((r) => setTimeout(r, 50));
  return !!window.Chart;
}

(async function init() {
  const [f, l] = await Promise.allSettled([get(FINDINGS), get(LETTERS)]);
  F = f.status === "fulfilled" ? f.value : null;
  L = l.status === "fulfilled" ? l.value : null;
  if (!F && !L) {
    $("load-error").hidden = false;
    ["compression", "speed", "tax", "accuracy", "split"].forEach((id) => hideCard(id, ""));
    return;
  }
  if (!F) ["compression", "speed", "tax"].forEach((id) => hideCard(id, "Couldn't load findings.json."));
  if (!L) ["accuracy", "split"].forEach((id) => hideCard(id, "Couldn't load letter_count_results.json."));
  banner();
  tiles();
  const src = part("compression", "source");
  if (src) segmented(src, (v) => { source = v; if (F) drawCompression(); });
  if (!(await waitForChart())) {
    ["compression", "speed", "tax", "accuracy", "split"].forEach((id) => {
      part(id, "canvas").closest(".chart-box").hidden = true;
    });
  }
  drawAll();
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawAll);
})();
