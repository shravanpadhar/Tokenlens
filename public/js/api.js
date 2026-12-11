// Fetch wrapper: JSON in/out, timeouts via AbortController, friendly error messages.

export class ApiError extends Error {
  constructor(message, { code = "NETWORK", status = 0, retryAfter = null, data = null } = {}) {
    super(message);
    this.code = code;
    this.status = status;
    this.retryAfter = retryAfter;
    this.data = data; // extra fields the server returned with the error (e.g. truth, tokens)
  }
}

const FRIENDLY = {
  RATE_LIMITED: "You've hit the demo limit; try again shortly.",
  AI_UNAVAILABLE: "The live model is unavailable right now.",
  BAD_INPUT: "That input isn't valid.",
  SERVER_ERROR: "Something went wrong on our side.",
  TIMEOUT: "The request took too long. Please try again.",
  NETWORK: "Couldn't reach the server. Check your connection and try again.",
};

async function request(path, { method = "GET", body, timeout = 12000, signal } = {}) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort("timeout"), timeout);
  if (signal) {
    if (signal.aborted) ctrl.abort(signal.reason);
    signal.addEventListener("abort", () => ctrl.abort(signal.reason), { once: true });
  }
  let res;
  try {
    res = await fetch(path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: ctrl.signal,
    });
  } catch (err) {
    if (signal && signal.aborted) throw new ApiError("aborted", { code: "ABORTED" });
    const code = ctrl.signal.aborted ? "TIMEOUT" : "NETWORK";
    throw new ApiError(FRIENDLY[code], { code });
  } finally {
    clearTimeout(timer);
  }
  let data = null;
  try {
    data = await res.json();
  } catch {
    data = null;
  }
  if (!res.ok) {
    const err = (data && data.error) || {};
    const code = err.code || (res.status === 429 ? "RATE_LIMITED" : "SERVER_ERROR");
    const { error, ...extra } = data || {};
    throw new ApiError(err.message || FRIENDLY[code] || FRIENDLY.SERVER_ERROR, {
      code,
      status: res.status,
      retryAfter: err.retry_after ?? (Number(res.headers.get("Retry-After")) || null),
      data: extra,
    });
  }
  return data;
}

export const get = (path, opts) => request(path, { ...opts, method: "GET" });
export const post = (path, body, opts) => request(path, { ...opts, method: "POST", body });

let healthPromise = null;
/** Cached /api/health (vocab sizes, placeholder flag). Never throws. */
export function health() {
  if (!healthPromise) {
    healthPromise = get("/api/health", { timeout: 8000 }).catch(() => null);
  }
  return healthPromise;
}

export function debounce(fn, ms) {
  let t;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
}

export const prefersReducedMotion = () =>
  window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
