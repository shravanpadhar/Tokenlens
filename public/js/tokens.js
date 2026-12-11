// Token-chip rendering shared by the Playground, the Strawberry Lab and the Merge Stepper.
// All text goes in with textContent / text nodes: never innerHTML.

const WS = { " ": "·", "\n": "↵", "\t": "→", "\r": "␍" };

let tooltip = null;
function getTooltip() {
  if (!tooltip) {
    tooltip = document.createElement("div");
    tooltip.className = "tooltip";
    tooltip.setAttribute("role", "tooltip");
    tooltip.id = "token-tooltip";
    tooltip.hidden = true;
    document.body.appendChild(tooltip);
  }
  return tooltip;
}

function showTooltip(chip) {
  const tip = getTooltip();
  const lines = [`ID ${chip.dataset.id}`];
  if (chip.dataset.hex) lines.push(`bytes ${chip.dataset.hex}`);
  if (chip.dataset.rank) lines.push(`merge rank ${chip.dataset.rank}`);
  if (chip.dataset.partial === "1") lines.push("partial UTF-8 (part of a character)");
  tip.textContent = lines.join("\n");
  tip.style.whiteSpace = "pre";
  tip.hidden = false;
  const r = chip.getBoundingClientRect();
  const top = r.bottom + 6 + tip.offsetHeight > window.innerHeight ? r.top - tip.offsetHeight - 6 : r.bottom + 6;
  tip.style.top = `${Math.max(4, top)}px`;
  tip.style.left = `${Math.min(window.innerWidth - tip.offsetWidth - 4, Math.max(4, r.left))}px`;
}

function hideTooltip() {
  if (tooltip) tooltip.hidden = true;
}

/** Append `text` to `parent`, showing whitespace visibly and highlighting `letter`. */
function appendVisible(parent, text, letter) {
  const target = letter ? letter.toLowerCase() : null;
  let buf = "";
  const flush = () => {
    if (buf) parent.appendChild(document.createTextNode(buf));
    buf = "";
  };
  for (const ch of text) {
    if (WS[ch]) {
      flush();
      const s = document.createElement("span");
      s.className = "ws";
      s.textContent = WS[ch];
      parent.appendChild(s);
    } else if (target && ch.toLowerCase() === target) {
      flush();
      const m = document.createElement("mark");
      m.textContent = ch;
      parent.appendChild(m);
    } else {
      buf += ch;
    }
  }
  flush();
}

function describe(text) {
  return text.replace(/ /g, "space ").replace(/\n/g, "newline ").replace(/\t/g, "tab ").trim() || text;
}

/**
 * Render tokens as chips. tokens: [{id, display, bytes_hex?, partial?, special?, rank?}]
 * options: {highlightLetter, emptyText, label}
 */
export function renderTokens(container, tokens, { highlightLetter = null, emptyText = "No tokens yet." } = {}) {
  container.replaceChildren();
  container.setAttribute("role", "list");
  if (!tokens || tokens.length === 0) {
    const p = document.createElement("p");
    p.className = "empty";
    p.textContent = emptyText;
    container.appendChild(p);
    return;
  }
  const frag = document.createDocumentFragment();
  tokens.forEach((t, i) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.setAttribute("role", "listitem");
    chip.tabIndex = i === 0 ? 0 : -1;
    chip.dataset.id = t.id ?? "";
    if (t.bytes_hex) chip.dataset.hex = t.bytes_hex;
    if (t.rank !== null && t.rank !== undefined) chip.dataset.rank = t.rank;
    if (t.partial) {
      chip.classList.add("partial");
      chip.dataset.partial = "1";
    }
    if (t.special) chip.classList.add("special");
    const label = document.createElement("span");
    label.className = "txt";
    appendVisible(label, t.display, highlightLetter);
    chip.appendChild(label);
    if (highlightLetter && t.display.toLowerCase().includes(highlightLetter.toLowerCase())) {
      chip.classList.add("has-letter");
    }
    const id = document.createElement("span");
    id.className = "id";
    id.textContent = t.id ?? "";
    chip.appendChild(id);
    const idPart = t.id !== undefined && t.id !== null ? `, ID ${t.id}` : "";
    chip.setAttribute("aria-label", `Token ${i + 1} of ${tokens.length}: '${describe(t.display)}'${idPart}`);
    if (t.id !== undefined && t.id !== null) chip.setAttribute("aria-describedby", "token-tooltip");
    frag.appendChild(chip);
  });
  container.appendChild(frag);
  wireChips(container);
}

function wireChips(container) {
  if (container.dataset.wired) return;
  container.dataset.wired = "1";
  const hasInfo = (el) => el && el.classList.contains("chip") && el.dataset.id !== "";
  container.addEventListener("mouseover", (e) => {
    const chip = e.target.closest(".chip");
    if (hasInfo(chip)) showTooltip(chip);
  });
  container.addEventListener("mouseout", hideTooltip);
  container.addEventListener("focusin", (e) => {
    if (hasInfo(e.target)) showTooltip(e.target);
  });
  container.addEventListener("focusout", hideTooltip);
  // Roving tabindex: Tab enters the list once; arrows / Home / End move between chips.
  container.addEventListener("keydown", (e) => {
    const chips = [...container.querySelectorAll(".chip")];
    const i = chips.indexOf(document.activeElement);
    if (i < 0) return;
    let next = null;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = Math.min(chips.length - 1, i + 1);
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = Math.max(0, i - 1);
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = chips.length - 1;
    else if (e.key === "Escape") hideTooltip();
    if (next !== null) {
      e.preventDefault();
      chips[i].tabIndex = -1;
      chips[next].tabIndex = 0;
      chips[next].focus();
    }
  });
}

/** Wire a role="radiogroup" of buttons with aria-checked. Calls onChange(value). */
export function segmented(group, onChange) {
  const buttons = () => [...group.querySelectorAll("button")];
  const select = (btn, fire = true) => {
    buttons().forEach((b) => {
      const on = b === btn;
      b.setAttribute("aria-checked", String(on));
      b.tabIndex = on ? 0 : -1;
    });
    if (fire) onChange(btn.dataset.value);
  };
  group.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (btn && !btn.disabled) select(btn);
  });
  group.addEventListener("keydown", (e) => {
    const enabled = buttons().filter((b) => !b.disabled);
    const i = enabled.indexOf(document.activeElement);
    if (i < 0) return;
    let n = null;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") n = (i + 1) % enabled.length;
    if (e.key === "ArrowLeft" || e.key === "ArrowUp") n = (i - 1 + enabled.length) % enabled.length;
    if (n !== null) {
      e.preventDefault();
      enabled[n].focus();
      select(enabled[n]);
    }
  });
  const current = buttons().find((b) => b.getAttribute("aria-checked") === "true") || buttons()[0];
  select(current, false);
  return {
    value: () => (buttons().find((b) => b.getAttribute("aria-checked") === "true") || {}).dataset?.value,
    set: (value, fire = false) => {
      const b = buttons().find((x) => x.dataset.value === String(value));
      if (b) select(b, fire);
    },
  };
}

export const fmt = (n, d = 0) =>
  Number(n).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
