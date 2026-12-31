/* Cense dashboard (formerly Scrip, originally SentimentTrader): a static page that reads one JSON summary of the nightly run.
   data.enc.json (published) is decrypted here with the Web Crypto API: PBKDF2-SHA256 -> AES-256-GCM,
   the same recipe as backend/src/n_dashboard/export.py. data.json is the local, unencrypted preview.
   ?demo loads demo.json (synthetic numbers) so the layout can be seen before the first real run. */
"use strict";

const PASS_KEY = "st_dash_pass";
const THEME_KEY = "st_dash_theme";
const $ = (s, r = document) => r.querySelector(s);
const app = $("#app");
const tip = $("#tip");
let DATA = null;
let MODE = "live";

// ---------------------------------------------------------------- formatting
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const isNum = (v) => typeof v === "number" && isFinite(v);
const fx = (v, d = 2) => (isNum(v) ? v.toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d }) : "–");
const sgn = (v, d = 2, unit = "%") => (isNum(v) ? (v > 0 ? "+" : v < 0 ? "−" : "") + fx(Math.abs(v), d) + unit : "–");
const money0 = (v) => (isNum(v) ? "$" + Math.round(v).toLocaleString() : "–");
const money = (v) => (isNum(v) ? "$" + fx(v, 2) : "–");
const int = (v) => (isNum(v) ? Math.round(v).toLocaleString() : "–");
const pctOf = (v, d = 0) => (isNum(v) ? fx(100 * v, d) + "%" : "–");
const tone = (v) => (isNum(v) ? (v > 0 ? "up" : v < 0 ? "down" : "") : "");
const shortDate = (s) => { if (!s) return "–"; const d = new Date(String(s).length <= 10 ? s + "T12:00:00" : s); return isNaN(d) ? String(s) : d.toLocaleDateString(undefined, { month: "short", day: "numeric" }); };
const when = (iso) => {
  if (!iso) return "–";
  const d = new Date(iso);
  if (isNaN(d)) return String(iso);
  const mins = (Date.now() - d) / 60000;
  if (mins < 1) return "just now";
  if (mins < 60) return `${Math.round(mins)} min ago`;
  if (mins < 60 * 36) return `${Math.round(mins / 60)} h ago`;
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric" }) + ", " + d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
};
const cssVar = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

// ---------------------------------------------------------------- logos
// Company logos ride inside the encrypted summary (backend/src/n_dashboard/logos.py fetches them at build time), so
// the browser never asks a third party for "AAPL.png": that request would tell it what you hold. Funds, ETFs and
// anything without a logo get a neutral monogram. Logos made for dark screens ("light") sit on a dark tile in the
// light theme so they stay visible.
const monogram = (t) => (String(t).replace(/[^A-Z0-9]/gi, "").toUpperCase() || "?").slice(0, 2);
function logo(t, size = 20) {
  const T = String(t || "").trim().toUpperCase();
  const L = DATA?.logos?.[T];
  const st = size === 20 ? "" : ` style="--lg:${size}px"`;
  // only a complete base64 image data URI is accepted, so nothing from the summary can break out of the attribute
  if (typeof L?.src === "string" && /^data:image\/(webp|png);base64,[A-Za-z0-9+/]+={0,2}$/.test(L.src)) return `<span class="lg${L.light ? " lt" : ""}"${st} aria-hidden="true"><img src="${esc(L.src)}" alt="" decoding="async"></span>`;
  return `<span class="lg mono"${st} aria-hidden="true">${esc(monogram(T))}</span>`;
}

// ---------------------------------------------------------------- motion
// Motion only reveals data or confirms a state change (docs/DESIGN_STANDARDS.md, "Motion"): key numbers fade up and
// lines draw in the first time a page opens in a visit, never on a theme switch, a resize, a re-sort or a range
// change, and never in a loop. A number is never shown at a value it doesn't have (no count-up from zero).
// prefers-reduced-motion turns all of it off.
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)");
const SEEN = new Set();          // pages already opened this visit: their numbers don't count up again
let REVEAL = false;              // true while a page renders for the first time this visit
const FMT = {
  money: (v) => money(v), money0: (v) => money0(v), int: (v) => int(v),
  pct: (v) => sgn(v), pts: (v) => sgn(v, 2, " pts"),
};
/* a key number: shown at its real value from the start; on first view it fades up with its card (CSS .reveal) */
const cnt = (v, f) => (isNum(v) && FMT[f] ? `<span class="num kv-num">${FMT[f](v)}</span>` : (FMT[f] || String)(v));
const SERIES = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6", "--s7", "--s8"];

const STATUS_TONE = {
  ok: "good", success: "good", PASS: "good", ACTIVE: "good", CONFIRMED: "good", HIGH: "good", OK: "good", pick: "good",
  WARMING_UP: "info", MEDIUM: "info", in_progress: "info", queued: "info", NEW: "info",
  WARN: "warn", DOWNWEIGHTED: "warn", LOW: "warn", "avoid: viral peak": "warn", cancelled: "warn", skipped: "",
  FAILED: "bad", FAIL: "bad", failure: "bad", PARKED: "serious", timed_out: "bad",
};
const pill = (s, label) => `<span class="pill ${STATUS_TONE[s] ?? ""}">${esc(label ?? String(s ?? "–").replace(/_/g, " ").toLowerCase())}</span>`;

// ---------------------------------------------------------------- crypto + loading
const b64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
async function decrypt(blob, pass) {
  const base = await crypto.subtle.importKey("raw", new TextEncoder().encode(pass), "PBKDF2", false, ["deriveKey"]);
  const key = await crypto.subtle.deriveKey({ name: "PBKDF2", hash: "SHA-256", salt: b64(blob.salt), iterations: blob.iter },
    base, { name: "AES-GCM", length: 256 }, false, ["decrypt"]);
  const pt = await crypto.subtle.decrypt({ name: "AES-GCM", iv: b64(blob.iv) }, key, b64(blob.ct));
  return JSON.parse(new TextDecoder().decode(pt));
}
async function getJSON(url) {
  const r = await fetch(url + (url.includes("?") ? "&" : "?") + "t=" + Date.now(), { cache: "no-store" });
  if (!r.ok) throw new Error(r.status);
  return r.json();
}

async function boot() {
  initTheme();
  const q = new URLSearchParams(location.search);
  if (q.has("demo")) {
    MODE = "demo";
    try { DATA = await getJSON("demo.json"); } catch { return fatal("demo.json is missing."); }
    return start();
  }
  let blob = null;
  try { blob = await getJSON("data.enc.json"); } catch { /* not published yet, or local preview */ }
  if (!blob) {
    try { DATA = await getJSON("data.json"); MODE = "preview"; return start(); } catch { /* none */ }
    return noData();
  }
  const saved = localStorage.getItem(PASS_KEY) || sessionStorage.getItem(PASS_KEY);
  if (saved) {
    try { DATA = await decrypt(blob, saved); $("#lock").hidden = false; return start(); } catch { localStorage.removeItem(PASS_KEY); sessionStorage.removeItem(PASS_KEY); }
  }
  unlock(blob);
}

function unlock(blob) {
  app.innerHTML = `
    <div class="unlock">
      <img class="logo-dark" src="brand/cense-stacked-dark.svg" alt="Cense" height="132">
      <img class="logo-light" src="brand/cense-stacked-light.svg" alt="Cense" height="132">
      <p>Your numbers are encrypted. Enter the dashboard passphrase (the DASHBOARD_PASSPHRASE secret).</p>
      <form id="uf">
        <input type="password" id="pw" placeholder="Passphrase" autocomplete="current-password" autofocus required>
        <label class="rem"><input type="checkbox" id="rem" checked> Remember on this device</label>
        <div class="err" id="uerr"></div>
        <button class="btn" type="submit">Unlock</button>
        <a class="btn ghost" style="text-align:center;text-decoration:none" href="?demo">View with demo data</a>
      </form>
    </div>`;
  $("#uf").addEventListener("submit", async (e) => {
    e.preventDefault();
    const pw = $("#pw").value;
    $("#uerr").textContent = "Unlocking…";
    try {
      DATA = await decrypt(blob, pw);
      ($("#rem").checked ? localStorage : sessionStorage).setItem(PASS_KEY, pw);
      $("#lock").hidden = false;
      start();
    } catch { $("#uerr").textContent = "That passphrase didn't open it."; }
  });
}

function noData() {
  app.innerHTML = `<div class="unlock"><h1>No data published yet</h1>
    <p>The site fills in after the next nightly run, once the DASHBOARD_PASSPHRASE secret is set and Pages is turned on (see dashboard/README.md).</p>
    <a class="btn" style="display:block;text-decoration:none" href="?demo">View with demo data</a></div>`;
}
/* failed evening steps, plus Reddit/price collection (it runs before the evening steps, so it's in the log, not the step list) */
function runFailures(r) {
  if (!r) return 0;
  const coll = DATA.runs?.collection;
  return r.failed + (coll && coll.status === "FAILED" && r === DATA.runs.recent[0] ? 1 : 0);
}
document.querySelector(".skip")?.addEventListener("click", (ev) => { ev.preventDefault(); app.focus(); });
function fatal(msg) { app.innerHTML = `<div class="loading">${esc(msg)}</div>`; }

function start() {
  const m = DATA.meta || {};
  const lastRun = DATA.runs?.recent?.[0];
  const nBad = runFailures(lastRun);
  $("#fresh").innerHTML = (MODE === "demo" ? `<span class="pill info">demo</span>` : MODE === "preview" ? `<span class="pill info">local preview</span>` : "")
    + (nBad ? `<a class="pill bad" href="#runs" style="text-decoration:none">${nBad} step${nBad > 1 ? "s" : ""} failed</a>` : "")
    + snapshotLine(m);
  window.addEventListener("hashchange", route);
  coachInit();
  route();
}

/* snapshot time and market date, kept apart: when the nightly summary was built, and which close its prices are from */
function stamp(iso) {
  const d = new Date(iso || "");
  return isNaN(d) ? "–" : d.toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" }) + ", " + d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
}
function snapshotLine(m) {
  return `<span class="snap"><span>Nightly snapshot · <b title="${esc(m.generated_at)}">${esc(stamp(m.generated_at))}</b></span>`
    + `<span>${m.prices_through ? `Prices through the ${esc(shortDate(m.prices_through))} close · ` : ""}not live</span></span>`;
}

// ---------------------------------------------------------------- theme
function initTheme() {
  const t = localStorage.getItem(THEME_KEY) || "dark";   // Cense is dark-first (Carbon); the light theme is provisional
  document.documentElement.dataset.theme = t;
  $("#theme").addEventListener("click", () => {
    const n = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = n;
    localStorage.setItem(THEME_KEY, n);
    if (DATA) route();
  });
  $("#lock").addEventListener("click", () => { localStorage.removeItem(PASS_KEY); sessionStorage.removeItem(PASS_KEY); location.reload(); });
}

// ---------------------------------------------------------------- router
const PAGES = { overview: pageOverview, market: pageMarket, flow: pageFlow, inside: pageInside, runs: pageRuns, performance: pagePerformance, signals: pageSignals, hype: pageHype, sources: pageSources, graph: pageGraph, holdings: pageHoldings };
// five top-level sections; Research and System hold several pages behind a small sub-nav (the hash routes are unchanged)
const GROUP = { overview: "overview", market: "market", holdings: "holdings", performance: "performance", signals: "research", hype: "research", sources: "research", graph: "research", flow: "system", inside: "system", runs: "system" };
const SUBNAV = { research: [["signals", "Signals"], ["hype", "Crowd and news"], ["sources", "Sources"], ["graph", "Graph"]], system: [["flow", "Pipeline"], ["runs", "Nightly runs"]] };
let teardown = null;
let LAST_HASH = "";
function route() {
  // #coach or #coach/<item>: open the coach panel over the page you're on, then put that page's address back
  if (location.hash.startsWith("#coach")) {
    const item = decodeURIComponent(location.hash.split("/").slice(1).join("/") || "");
    history.replaceState(null, "", LAST_HASH || "#overview");
    if (LAST_PAGE === null) route();
    coachOpen(item || null);
    return;
  }
  LAST_HASH = location.hash;
  const id = (location.hash.slice(1).split("/")[0] || "overview");
  const page = PAGES[id] ? id : "overview";
  const group = GROUP[page];
  document.querySelectorAll("#tabs a").forEach((a) => {
    const on = a.dataset.group === group;
    a.classList.toggle("on", on);
    if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  if (teardown) { teardown(); teardown = null; }
  hideTip();
  const banner = MODE === "demo" ? `<div class="banner" style="border-left-color:var(--accent)">Demo data: synthetic numbers to show the layout. Nothing here is real.</div>` : "";
  const subOn = page === "inside" ? "flow" : page;   // a source's inside view sits under Pipeline
  const sub = SUBNAV[group] ? `<nav class="subnav" aria-label="${group}">${SUBNAV[group].map(([k, l]) => `<a href="#${k}" class="${k === subOn ? "on" : ""}"${k === subOn ? ' aria-current="page"' : ""}>${l}</a>`).join("")}</nav>` : "";
  // the Overview carries its own "Needs attention" list, so the page-wide banners only show on the detail pages
  let extra = "";
  if (page !== "overview") {
    const errs = Object.entries(DATA.meta?.errors || {});
    extra = healthBanner() + (errs.length ? `<div class="banner">${errs.length} section${errs.length > 1 ? "s" : ""} couldn't be built tonight: ${esc(errs.map(([k]) => k).join(", "))}.</div>` : "");
  }
  const changed = page !== LAST_PAGE;
  REVEAL = !SEEN.has(page) && !REDUCED.matches;
  app.innerHTML = banner + extra + sub + `<div id="page"${changed && !REDUCED.matches ? ' class="enter"' : ""}></div>`;
  const el = $("#page");
  if (REVEAL) el.classList.add("reveal");
  teardown = PAGES[page](el) || null;
  // drop both classes together: removing only .reveal would switch #page's animation and replay the page fade
  if (REVEAL || changed) setTimeout(() => el.classList.remove("enter", "reveal"), 1200);   // a later re-sort doesn't replay
  SEEN.add(page);
  REVEAL = false;
  moveTabMark();
  if (changed) window.scrollTo(0, 0);
  LAST_PAGE = page;
}
let LAST_PAGE = null;
/* the active-tab background slides between the top tabs (a state change, 200 ms) */
function moveTabMark() {
  const nav = $("#tabs"), on = nav.querySelector("a.on");
  let mark = nav.querySelector(".tab-mark");
  if (!mark) { mark = document.createElement("i"); mark.className = "tab-mark"; mark.setAttribute("aria-hidden", "true"); nav.prepend(mark); }
  if (!on) { mark.style.opacity = "0"; return; }
  const first = !mark.dataset.ready;
  if (first) mark.style.transition = "none";
  mark.style.width = on.offsetWidth + "px";
  mark.style.transform = `translateX(${on.offsetLeft}px)`;
  mark.style.opacity = "1";
  if (first) { mark.offsetWidth; mark.style.transition = ""; mark.dataset.ready = "1"; }
}
addEventListener("resize", () => { const m = $("#tabs .tab-mark"); if (m) { m.style.transition = "none"; moveTabMark(); m.offsetWidth; m.style.transition = ""; } });

// Nightly health (backend/src/n_dashboard/health.py): a missed or empty collection, a failed step or a stale feed
// shows on every page. The data itself going stale (no nightly run rebuilt the site) is checked here in the browser.
function healthBanner() {
  if (MODE === "demo") return "";
  const out = [];
  const gen = Date.parse(DATA.meta?.generated_at || "");
  const ageH = isFinite(gen) ? (Date.now() - gen) / 3.6e6 : NaN;
  if (ageH > STALE_HOURS) out.push(`<a class="banner" href="#runs" style="text-decoration:none;color:inherit"><span class="pill bad">stale</span> No nightly run has updated this page for ${Math.floor(ageH / 24)} day${ageH >= 48 ? "s" : ""} ${Math.round(ageH % 24)} h. Check Actions &gt; nightly. →</a>`);
  const H = DATA.health;
  const probs = (H?.problems || []);
  if (H && probs.length) {
    // a data check flagging one input is a heads-up, not a broken night: only crashes and empty feeds read as a problem
    const bad = probs.filter((p) => p.level === "FAIL" && !String(p.check).startsWith("check:") && p.check !== "data checks");
    const shown = (bad.length ? bad : probs).slice(0, 3).map((p) => `${esc(p.check)}: ${esc(p.detail)}`).join(" · ");
    const more = probs.length > 3 ? ` (+${probs.length - 3} more)` : "";
    out.push(`<a class="banner" href="#runs" style="text-decoration:none;color:inherit"><span class="pill ${bad.length ? "bad" : "warn"}">nightly ${bad.length ? "problem" : "warning"}</span> ${shown}${more} →</a>`);
  }
  return out.join("");
}

// ---------------------------------------------------------------- tooltip
function showTip(html, x, y) {
  tip.innerHTML = html;
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  let left = x + 14, top = y + 14;
  if (left + r.width > innerWidth - 8) left = x - r.width - 14;
  if (top + r.height > innerHeight - 8) top = y - r.height - 14;
  tip.style.left = Math.max(8, left) + "px";
  tip.style.top = Math.max(8, top) + "px";
}
function hideTip() { tip.hidden = true; }
document.addEventListener("mouseover", (e) => {
  const t = e.target.closest("[data-tip]");
  if (t) showTip(t.dataset.tip, e.clientX, e.clientY);
});
document.addEventListener("mouseout", (e) => { if (e.target.closest("[data-tip]")) hideTip(); });

// ---------------------------------------------------------------- tables
/* cols: [{k, label, n (numeric), fmt(v,row) -> html, sort: false}] */
function table(cols, rows, opts = {}) {
  if (!rows || !rows.length) return `<div class="empty">${esc(opts.empty || "Nothing yet.")}</div>`;
  const id = "t" + Math.random().toString(36).slice(2, 8);
  const head = cols.map((c, i) => `<th class="${c.n ? "n " : ""}${c.sort === false ? "" : "sortable"}" data-i="${i}">${esc(c.label)}</th>`).join("");
  const body = (rs) => rs.map((r) => `<tr${opts.rowAttr ? " " + opts.rowAttr(r) : ""}>` + cols.map((c) => `<td class="${c.n ? "n" : ""}${c.cls ? " " + c.cls : ""}">${c.fmt ? c.fmt(r[c.k], r) : esc(r[c.k] ?? "–")}</td>`).join("") + "</tr>").join("");
  setTimeout(() => {
    const el = document.getElementById(id);
    if (!el) return;
    let state = { i: -1, dir: 1 };
    el.querySelectorAll("th.sortable").forEach((th) => th.addEventListener("click", () => {
      const i = +th.dataset.i, c = cols[i];
      state = { i, dir: state.i === i ? -state.dir : (c.n ? -1 : 1) };
      const sorted = [...rows].sort((a, b) => {
        const x = c.sortKey ? c.sortKey(a) : a[c.k], y = c.sortKey ? c.sortKey(b) : b[c.k];
        if (x == null) return 1; if (y == null) return -1;
        return (x > y ? 1 : x < y ? -1 : 0) * state.dir;
      });
      el.querySelector("tbody").innerHTML = body(sorted);
      if (opts.onRender) opts.onRender(el);
    }));
    if (opts.onRender) opts.onRender(el);
  });
  return `<div class="tbl-wrap"><table id="${id}"><thead><tr>${head}</tr></thead><tbody>${body(rows)}</tbody></table></div>`;
}

// ---------------------------------------------------------------- charts
/* Line chart with one y-axis, crosshair + tooltip. series: [{name, color, values}] aligned with dates. */
function lineChart(el, { dates, series, height = 240, yFmt = (v) => sgn(v, 1), zero = true, endLabels = true, animate = REVEAL }) {
  if (!dates || dates.length < 2) { el.innerHTML = `<div class="empty">Needs at least two nights of data.</div>`; return; }
  el.classList.add("chart");
  const W = Math.max(320, el.clientWidth || 600), H = height;
  const m = { l: 56, r: endLabels ? 64 : 12, t: 10, b: 26 };
  const all = series.flatMap((s) => s.values).filter(isNum);
  let lo = Math.min(...all, zero ? 0 : Infinity), hi = Math.max(...all, zero ? 0 : -Infinity);
  if (!isFinite(lo)) { el.innerHTML = `<div class="empty">No values yet.</div>`; return; }
  if (hi - lo < 1e-9) { hi += 1; lo -= 1; }
  const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
  const ticks = niceTicks(lo, hi, 5);
  lo = Math.min(lo, ticks[0]); hi = Math.max(hi, ticks[ticks.length - 1]);
  const X = (i) => m.l + (i / (dates.length - 1)) * (W - m.l - m.r);
  const Y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * (H - m.t - m.b);
  const path = (vals) => { let d = "", pen = false; vals.forEach((v, i) => { if (isNum(v)) { d += (pen ? "L" : "M") + X(i).toFixed(1) + " " + Y(v).toFixed(1); pen = true; } else pen = false; }); return d; };
  const xt = [0, Math.round((dates.length - 1) / 3), Math.round(2 * (dates.length - 1) / 3), dates.length - 1].filter((v, i, a) => a.indexOf(v) === i);
  let svg = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="${esc(series.map((s) => s.name).join(", "))} over time">`;
  ticks.forEach((t) => { svg += `<line class="${Math.abs(t) < 1e-9 && zero ? "baseline" : "gridline"}" x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}"/><text class="tick" x="${m.l - 8}" y="${Y(t) + 4}" text-anchor="end">${esc(yFmt(t))}</text>`; });
  xt.forEach((i) => { svg += `<text class="tick" x="${X(i)}" y="${H - 6}" text-anchor="${i === 0 ? "start" : i === dates.length - 1 ? "end" : "middle"}">${esc(shortDate(dates[i]))}</text>`; });
  const anim = animate && !REDUCED.matches;
  series.forEach((s) => { svg += `<path class="line${anim ? " draw" : ""}" d="${path(s.values)}" stroke="${s.color}"${anim ? ' pathLength="1"' : ""}/>`; });
  if (endLabels) {
    const ends = series.map((s) => { let i = s.values.length - 1; while (i >= 0 && !isNum(s.values[i])) i--; return i >= 0 ? { s, y: Y(s.values[i]), v: s.values[i] } : null; }).filter(Boolean).sort((a, b) => a.y - b.y);
    for (let k = 1; k < ends.length; k++) if (ends[k].y - ends[k - 1].y < 14) ends[k].y = ends[k - 1].y + 14;
    ends.forEach((e) => { svg += `<text class="label${anim ? " late" : ""}" x="${W - m.r + 8}" y="${e.y + 4}">${esc(e.s.name)}</text>`; });
  }
  svg += `<line class="cross" id="cx" x1="0" x2="0" y1="${m.t}" y2="${H - m.b}" visibility="hidden"/>`;
  series.forEach((s, k) => { svg += `<circle id="cd${k}" r="4" fill="${s.color}" stroke="${cssVar("--surface")}" stroke-width="2" visibility="hidden"/>`; });
  svg += `<rect x="${m.l}" y="0" width="${W - m.l - m.r}" height="${H}" fill="transparent" id="hit"/></svg>`;
  el.innerHTML = svg;
  const hit = el.querySelector("#hit"), cx = el.querySelector("#cx");
  hit.addEventListener("mousemove", (e) => {
    const r = el.querySelector("svg").getBoundingClientRect();
    const sx = (e.clientX - r.left) * (W / r.width);
    const i = Math.max(0, Math.min(dates.length - 1, Math.round(((sx - m.l) / (W - m.l - m.r)) * (dates.length - 1))));
    cx.setAttribute("x1", X(i)); cx.setAttribute("x2", X(i)); cx.setAttribute("visibility", "visible");
    series.forEach((s, k) => { const c = el.querySelector("#cd" + k); if (isNum(s.values[i])) { c.setAttribute("cx", X(i)); c.setAttribute("cy", Y(s.values[i])); c.setAttribute("visibility", "visible"); } else c.setAttribute("visibility", "hidden"); });
    showTip(`<div class="t">${esc(shortDate(dates[i]))}</div>` + series.map((s) => `<div class="r"><span><i style="background:${s.color}"></i>${esc(s.name)}</span><b>${esc(isNum(s.values[i]) ? yFmt(s.values[i]) : "–")}</b></div>`).join(""), e.clientX, e.clientY);
  });
  hit.addEventListener("mouseleave", () => { cx.setAttribute("visibility", "hidden"); series.forEach((_, k) => el.querySelector("#cd" + k).setAttribute("visibility", "hidden")); hideTip(); });
}
function niceTicks(lo, hi, n) {
  const span = hi - lo, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((f) => f * mag).find((s) => span / s <= n) || 10 * mag;
  const out = [];
  for (let v = Math.floor(lo / step) * step; v <= hi + step * 0.5; v += step) out.push(+v.toFixed(10));
  return out;
}
function legend(series) { return `<div class="legend">${series.map((s) => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("")}</div>`; }
function spark(vals, w = 90, h = 22) {
  if (!vals || vals.length < 2) return "";
  const hi = Math.max(...vals, 1);
  const pts = vals.map((v, i) => `${((i / (vals.length - 1)) * (w - 2) + 1).toFixed(1)},${(h - 2 - (v / hi) * (h - 4)).toFixed(1)}`).join(" ");
  return `<svg class="spark" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true"><polyline points="${pts}" fill="none" stroke="${cssVar("--s1")}" stroke-width="1.5" stroke-linejoin="round"/></svg>`;
}
function tBar(t, bar, max = 5) {
  if (!isNum(t)) return "–";
  const a = Math.min(Math.abs(t), max) / max * 100;
  const b = isNum(bar) ? Math.min(bar, max) / max * 100 : null;
  return `<div class="bar" data-tip="${esc(`t ${fx(t)}${isNum(bar) ? ` vs pass bar ${fx(bar)}` : ""}`)}"><i style="left:0;width:${a}%;background:${isNum(bar) && Math.abs(t) >= bar ? cssVar("--good") : cssVar("--s1")}"></i>${b != null ? `<b style="left:${b}%"></b>` : ""}</div>`;
}
function rangeBar(lo, mid, hiV, span = 2) {
  if (!isNum(mid)) return "–";
  const P = (v) => (Math.max(-span, Math.min(span, v)) + span) / (2 * span) * 100;
  return `<div class="range" data-tip="${esc(`expected ${sgn(mid)} vs SPY / 5 days (80% range ${sgn(lo)} to ${sgn(hiV)})`)}"><div class="axis"></div><div class="zero" style="left:50%"></div>${isNum(lo) && isNum(hiV) ? `<div class="span" style="left:${P(lo)}%;width:${P(hiV) - P(lo)}%"></div>` : ""}<div class="dot" style="left:${P(mid)}%"></div></div>`;
}

// ---------------------------------------------------------------- shared bits
function equitySeries() {
  const eq = DATA.paper?.equity || [];
  return { dates: eq.map((r) => r.date), book: eq.map((r) => r["book_return_%"]), spy: eq.map((r) => r["spy_return_%"]), vs: eq.map((r) => r["book_vs_spy_%"]), last: eq[eq.length - 1] };
}
function statTile(label, value, foot = "", cls = "") { return `<div class="card stat"><div class="label">${label}</div><div class="value ${cls}">${value}</div><div class="foot">${foot}</div></div>`; }
function runsStrip(runs) {
  return `<div class="runs-strip">${[...runs].reverse().map((r) => `<a href="#runs/${esc(r.run_id)}" class="${runFailures(r) ? "bad" : ""}" data-tip="${esc(`<div class='t'>${when(r.when)}</div>${runFailures(r) ? runFailures(r) + " step(s) failed" : "all steps ok"} · ${Math.round(r.secs / 60)} min`)}"></a>`).join("")}</div>`;
}
function head(title, sub, right = "") { return `<div class="page-head"><div><h1>${title}</h1>${sub ? `<p>${sub}</p>` : ""}</div>${right}</div>`; }
const tkCell = (v) => `<span class="tkl">${logo(v)}<span class="tk">${esc(v)}</span></span>`;

// ---------------------------------------------------------------- Pipeline (System > Pipeline)
// The Pipeline Explorer (explorer.js) draws the whole system from dashboard/pipeline.js, the one definition of the
// architecture, and lays last night's step results (export.flow_section, matched by step number) on top. Step numbers
// match docs/ARCHITECTURE.md, so "#flow/2b" opens the NLP judges. A new step goes in pipeline.js, export.FLOW_STEPS
// and the doc, with the same number (a test checks the first two agree).
function pageFlow(root) {
  if (!window.ScripExplorer || !window.SCRIP_PIPELINE) { root.innerHTML = `<div class="empty">Part of the pipeline map did not load (one of its script files is missing or was blocked), so the map cannot be drawn. Reload the page to fetch it again. If it still fails, the site may be mid-update: wait a few minutes and reload.</div>`; return null; }
  app.classList.add("wide");
  root.innerHTML = `<div id="pipe"></div>`;
  const stop = window.ScripExplorer.mount($("#pipe"), { def: window.SCRIP_PIPELINE, flow: DATA?.flow });
  return () => { stop(); app.classList.remove("wide"); };
}

// "Look inside" a source (#inside/reddit): its own sub-map from pipeline.js `insides`, filled by inside.js with the
// newest examples and the walk through a real post from the nightly summary (sources.inside). Display only.
function pageInside(root) {
  if (!window.ScripExplorer || !window.ScripInside || !window.SCRIP_PIPELINE) { root.innerHTML = `<div class="empty">Part of the pipeline map did not load (one of its script files is missing or was blocked), so the map cannot be drawn. Reload the page to fetch it again. If it still fails, the site may be mid-update: wait a few minutes and reload, or open <a href="#flow">the main map</a>.</div>`; return null; }
  app.classList.add("wide");
  root.innerHTML = `<div id="pipe"></div>`;
  const stop = window.ScripInside.page($("#pipe"), DATA, window.ScripExplorer.mount);
  return () => { stop?.(); app.classList.remove("wide"); };
}

// ---------------------------------------------------------------- Overview
// The landing page answers four questions and nothing else: how is my money doing against SPY, does anything need
// me, what changed tonight, and what do I hold. Everything else is one click away (Portfolio, Paper book, Research,
// System). Keep it that way: a new section goes on a drill-down page, and at most one line here.
let OV_RANGE = "all";
const RANGES = [["1m", "1M", 22], ["3m", "3M", 66], ["all", "All", Infinity]];
const ICON = {
  ok: `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 8.5l3 3 6-7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  info: `<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="3" fill="currentColor"/></svg>`,
  warn: `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2l6.5 11.5h-13z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><path d="M8 6.5v3.2M8 11.6v.1" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>`,
  bad: `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.5l6.5 6.5-6.5 6.5-6.5-6.5z" fill="currentColor"/><path d="M8 5v3.6M8 10.6v.1" stroke="var(--surface)" stroke-width="1.6" stroke-linecap="round"/></svg>`,
  trade: `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 6h9l-2.5-2.5M13 10H4l2.5 2.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
};
const CHEV = `<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M6 3.5l4.5 4.5L6 12.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const WORD = { ok: "ok", info: "note", warn: "heads-up", bad: "problem", trade: "trade" };
function itemRow(it) {
  const ic = it.icon || it.tone;
  return `<li><span class="ic ${it.tone}" title="${WORD[it.tone] || ""}">${ICON[ic] || ICON.info}<span class="sr">${WORD[it.tone] || ""}</span></span>
    <span>${it.text}${it.why ? `<span class="why">${it.why}</span>` : ""}</span>
    ${it.href ? `<a href="${it.href}" aria-label="Details">${CHEV}</a>` : "<span></span>"}</li>`;
}
/* buy or sell, from paper_trader.py's action and side: open/buy/would_open/would_buy are buys; sell/would_sell sells;
   close/exit/would_close follow their side (closing a short is a buy) */
// stale = longer than the watchdog allows between two summaries: a daily 23:17 UTC schedule (24 h) that GitHub may
// start up to 14 h late (watchdog.START_GRACE_HOURS), plus up to 2 h of run time
const STALE_HOURS = 24 + 14 + 2;
const isBuy = (d) => /^(would_)?(open|buy)$/.test(d.action || "") || (!/^(would_)?sell$/.test(d.action || "") && d.side === "buy");
const cleanSignal = (id) => esc(String(id || "").replace(/^input\./, "").replace(/_/g, " "));

/* What needs the reader, worst first. Problems with the system and heads-ups on their own money; nothing else. */
function attentionItems() {
  const out = [];
  const gen = Date.parse(DATA.meta?.generated_at || "");
  const ageH = isFinite(gen) ? (Date.now() - gen) / 3.6e6 : NaN;
  if (MODE !== "demo" && ageH > STALE_HOURS) out.push({ tone: "bad", text: `No nightly update for ${Math.floor(ageH / 24)} day${ageH >= 48 ? "s" : ""}`, why: "Numbers below are from the last run that finished. Check Actions › nightly.", href: "#runs" });
  const probs = DATA.health?.problems || [];
  const isDataCheck = (p) => String(p.check).startsWith("check:") || p.check === "data checks";
  // crashes, empty feeds, stale feeds: problems. Health warnings that aren't data checks (fewer posts, a refused
  // subreddit) and failed data checks: heads-ups. Data-check warnings are routine and stay in "Tonight".
  probs.filter((p) => p.level === "FAIL" && !isDataCheck(p)).forEach((p) => out.push({ tone: "bad", text: `Nightly run: ${esc(p.check)}`, why: esc(p.detail), href: "#runs" }));
  probs.filter((p) => p.level !== "FAIL" && p.level !== "OK" && !isDataCheck(p)).forEach((p) => out.push({ tone: "warn", text: `Nightly run: ${esc(p.check)}`, why: esc(p.detail), href: "#runs" }));
  const coll = DATA.runs?.collection;
  if (coll && coll.status === "FAILED" && !probs.some((p) => p.level === "FAIL" && /collect/i.test(p.check))) out.push({ tone: "bad", text: "The 6 PM Reddit and price collection failed", why: esc(coll.log || ""), href: "#runs" });
  const failedChecks = [...(DATA.checks || []).filter((c) => c.level === "FAIL").map((c) => ({ check: c.check, detail: c.detail })),
    ...probs.filter((p) => p.level === "FAIL" && isDataCheck(p))];
  const seenChk = new Set();
  failedChecks.filter((c) => { const k = String(c.check).replace(/^check:\s*/, ""); if (seenChk.has(k)) return false; seenChk.add(k); return true; })
    .slice(0, 3).forEach((c) => out.push({ tone: "warn", text: `Data check failed: ${esc(String(c.check).replace(/^check:\s*/, ""))}`, why: esc(c.detail || ""), href: "#runs" }));
  if (!probs.some((p) => p.level === "FAIL" && !isDataCheck(p))) {
    const nBad = (DATA.runs?.recent?.[0]?.failed) || 0;
    if (nBad) out.push({ tone: "bad", text: `${nBad} nightly step${nBad > 1 ? "s" : ""} failed`, why: "The rest of the run carried on.", href: "#runs" });
  }
  const failedOrders = (DATA.paper?.decisions || []).filter((d) => /_failed$/.test(d.action || ""));
  if (failedOrders.length) out.push({ tone: "bad", text: `${failedOrders.length} paper order${failedOrders.length > 1 ? "s" : ""} failed: ${failedOrders.slice(0, 4).map((d) => `<span class="tk">${esc(d.ticker)}</span>`).join(", ")}`, why: esc(failedOrders[0].reason || ""), href: "#performance" });
  const errs = Object.keys(DATA.meta?.errors || {});
  if (errs.length) out.push({ tone: "warn", text: `${errs.length} section${errs.length > 1 ? "s" : ""} of this page couldn't be built`, why: esc(errs.join(", ")), href: "#runs" });
  const coach = coachAttention();   // coach.js: suggestions with a default, in place of the raw heads-ups
  const alerts = coach ? [] : DATA.holdings?.alerts || [];
  if (coach) out.push(...coach);
  const sorted = [...alerts].sort((x, y) => (y.level === "WARN") - (x.level === "WARN"));
  sorted.slice(0, 4).forEach((al) => out.push({
    tone: al.level === "WARN" ? "warn" : "info",
    text: al.ticker === "ACCOUNT" ? `Your account: ${esc(ALERT_NAME[al.kind] || al.kind)}` : `<span class="tkl">${logo(al.ticker, 18)}<span class="tk">${esc(al.ticker)}</span></span> · ${esc(ALERT_NAME[al.kind] || al.kind)}`,
    why: esc(al.detail), href: "#holdings" }));
  if (sorted.length > 4) out.push({ tone: "info", text: `${sorted.length - 4} more heads-up${sorted.length > 5 ? "s" : ""} on your holdings`, href: "#holdings" });
  const rank = { bad: 0, warn: 1, info: 2 };
  return out.map((x, i) => [x, i]).sort((x, y) => (rank[x[0].tone] - rank[y[0].tone]) || (x[1] - y[1])).map((x) => x[0]);
}

/* What changed tonight, in sentences: trades, the model's call, signals that moved, new leads, the run itself. */
function tonightItems() {
  const out = [];
  const dec = DATA.paper?.decisions || [];
  // only real order actions count (paper_trader.py also logs note / skip / cancel rows); a sent order isn't a fill
  const done = dec.filter((d) => ["open", "buy", "sell", "close", "exit"].includes(d.action));
  const dry = dec.filter((d) => /^would_/.test(d.action || ""));
  const orderLine = (rows) => rows.slice(0, 4).map((d) => `${isBuy(d) ? "buy" : "sell"} <span class="tk">${esc(d.ticker)}</span>`).join(", ") + (rows.length > 4 ? ` +${rows.length - 4} more` : "");
  if (done.length) out.push({ tone: "info", icon: "trade", text: `${done.length} order${done.length > 1 ? "s" : ""} sent: ${orderLine(done)}`, why: "Sent to Alpaca paper trading; fills show on the Paper book page.", href: "#performance" });
  if (dry.length) out.push({ tone: "info", icon: "trade", text: `Dry run, would have placed ${dry.length} order${dry.length > 1 ? "s" : ""}: ${orderLine(dry)}`, why: "No order was sent.", href: "#performance" });
  if (!done.length && !dry.length && (dec.length || DATA.paper?.last_run)) out.push({ tone: "ok", text: "No orders sent from the paper book", why: "Tonight's run placed no trades.", href: "#performance" });
  const P = DATA.picks || {};
  if (!DATA.picks || P.holding_spy === undefined) out.push({ tone: "warn", text: "Tonight's model call is unavailable", why: "The picks file wasn't in this summary.", href: "#signals" });
  else if (P.holding_spy) out.push({ tone: "info", text: "No stock picks tonight, holding SPY", why: "No signal has passed its out-of-sample test yet. Picks start once one does.", href: "#signals" });
  else out.push({ tone: "info", text: `${int((P.picks || []).length)} stock picks: ${(P.picks || []).slice(0, 5).map((p) => `<span class="tk">${esc(p.ticker)}</span>`).join(", ")}`, href: "#signals" });
  // status changes from this run only: ledger.update() stamps each event with the run's last feature date (the
  // session it scored), and the export keeps the last 30, so keep only events dated exactly that session
  const ev = DATA.ledger?.events || [];
  const session = String(DATA.meta?.prices_through || "").slice(0, 10);
  const recent = session ? ev.filter((e) => String(e.date || "").slice(0, 10) === session) : [];
  if (recent.length) {
    const verb = (e) => ({ ACTIVE: "now counts", DOWNWEIGHTED: "turned down", PARKED: "parked", WARMING_UP: "warming up" }[e.to] || esc(String(e.to || "").toLowerCase()));
    out.push({ tone: "info", text: (recent.length === 1 ? `Signal <b>${cleanSignal(recent[0].signal_id)}</b> ${verb(recent[0])}` : `${recent.length} signals changed status`) + ` <span class="muted small">(${esc(shortDate(session))} session)</span>`,
      why: recent.length === 1 ? esc(recent[0].reason || "") : recent.slice(0, 3).map((e) => `${cleanSignal(e.signal_id)} ${verb(e)}`).join("; ") + (recent.length > 3 ? "; …" : ""), href: "#signals" });
  }
  const mk = marketLine();
  if (mk) out.push(mk);
  const W = [...(DATA.leads?.watchlist || [])].sort((a, b) => (b.confidence || 0) - (a.confidence || 0));
  if (W.length) out.push({ tone: "info", text: `${W.length} small-cap lead${W.length > 1 ? "s" : ""} on the watchlist`, why: `Strongest: ${esc(W[0].ticker)} at ${pctOf(W[0].confidence)} confidence. Research only, not bought.`, href: "#hype" });
  const probs = DATA.health?.problems || [];
  const isDataCheck = (p) => String(p.check).startsWith("check:") || p.check === "data checks";
  const quiet = probs.filter((p) => isDataCheck(p) && p.level !== "FAIL");
  if (quiet.length) out.push({ tone: "info", text: `${quiet.length} data note${quiet.length > 1 ? "s" : ""} from tonight's checks`, why: esc(quiet[0].detail ? `${String(quiet[0].check).replace(/^check:\s*/, "")}: ${quiet[0].detail}` : quiet[0].check), href: "#runs" });
  const r0 = DATA.runs?.recent?.[0];
  if (r0) { const nBad = runFailures(r0), n = Object.keys(r0.steps || {}).length; out.push({ run: true, tone: nBad ? "bad" : "ok", text: nBad ? `Nightly run finished with ${nBad} failed step${nBad > 1 ? "s" : ""}` : "Nightly run finished cleanly", why: `${n} steps in ${Math.round((r0.secs || 0) / 60)} min, ${esc(when(r0.when))}`, href: "#runs" }); }
  return out;
}

function rebase(vals, b) {
  return vals.map((v) => (isNum(v) && isNum(b) ? 100 * ((1 + v / 100) / (1 + b / 100) - 1) : null));
}

function pageOverview(root) {
  const e = equitySeries(), last = e.last || {};
  const H = DATA.holdings || {};
  const vs = last["book_vs_spy_%"];
  const dec = DATA.paper?.decisions || [];
  // the summary has tonight's targets, not a position snapshot. Targets come from the order actions only
  // (paper_trader.py: hold / open / buy / sell, or would_* in a dry run); "Holding" only when every row that carries
  // a target (skipped and failed orders too) is a "hold", i.e. the broker's position was already at target
  const TARGET_ACTIONS = new Set(["hold", "open", "buy", "sell", "would_open", "would_buy", "would_sell"]);
  const withTarget = dec.filter((d) => isNum(d.target_usd) && d.target_usd > 0);
  const held = withTarget.filter((d) => TARGET_ACTIONS.has(d.action)).sort((a, b) => b.target_usd - a.target_usd);
  const atTarget = held.length > 0 && withTarget.every((d) => d.action === "hold");
  const bookVal = isNum(last.book_value) ? last.book_value : DATA.paper?.last_run?.book_value;   // $0 is a real value
  const heldTxt = held.length ? held.slice(0, 3).map((d) => `<span class="tkl">${logo(d.ticker, 22)}<span class="tk">${esc(d.ticker)}</span></span>`).join("") + (held.length > 3 ? `<span class="muted">+${held.length - 3}</span>` : "") : "–";
  const heldFoot = !held.length ? "No target in tonight's run" : atTarget ? "at target in tonight's run" : "tonight's target, not confirmed fills";
  const start = e.dates[0];
  const verdict = !isNum(vs) ? "The paper book has no history yet. It starts with the first nightly run that trades."
    : Math.abs(vs) < 0.25 ? `Level with SPY since ${esc(shortDate(start))}.`
    : vs > 0 ? `<b class="up">Ahead of SPY</b> by ${fx(vs)} points since ${esc(shortDate(start))}.`
    : `<b class="down">Behind SPY</b> by ${fx(Math.abs(vs))} points since ${esc(shortDate(start))}.`;
  const att = attentionItems();
  // the run's own line moves to the footer; everything else that changed stays in the list
  const tonAll = tonightItems(), runItem = tonAll.find((x) => x.run), ton = tonAll.filter((x) => !x.run);
  const m = DATA.meta || {};

  const pos = (H.positions || []).slice().sort((a, b) => (b.value || 0) - (a.value || 0));
  const holdTable = pos.length ? `
    <table class="ov-hold"><thead><tr><th scope="col">Name</th><th class="n" scope="col">Value</th><th class="n" scope="col">Share</th><th class="n" scope="col">5d vs SPY</th></tr></thead><tbody>
    ${pos.slice(0, 5).map((p) => `<tr data-href="#holdings"><td><a class="row-link" href="#holdings" aria-label="${esc(p.ticker)} in Portfolio">${tkCell(p.ticker)}</a></td><td class="n">${money0(p.value)}</td><td class="n muted">${fx(p["weight_%"], 1)}%</td><td class="n ${tone(p["ret_5d_vs_spy_%"])}">${sgn(p["ret_5d_vs_spy_%"], 1)}</td></tr>`).join("")}
    </tbody></table>
    <p class="ref"><a class="more" href="#holdings">${pos.length > 5 ? `All ${pos.length} positions, sectors and funds` : "Sectors, funds and heads-ups"} →</a></p>`
    : `<div class="calm"><span class="ic info">${ICON.info}</span><span>No holdings loaded. Paste a Fidelity positions export into the <code>HOLDINGS_CSV</code> secret to see them here.</span></div>`;

  // open metric strip: what you own (watch only) first, then the practice book in context; each links to its page
  const metric = (href, label, val, foot, cls = "") => `<a class="m" href="${href}"><span class="k-label">${label}</span><span class="k-val ${cls}">${val}</span><span class="k-foot">${foot}</span></a>`;
  const strip = [
    metric("#holdings", "Portfolio <span class=\"k-tag\">watch only</span>", pos.length ? cnt(H.total_value, "money0") : "–", pos.length ? `${int(H.n_positions || pos.length)} positions` : "No holdings loaded"),
    metric("#performance", "Paper book <span class=\"k-tag\">practice $1,000</span>", cnt(bookVal, "money"), start ? `<span class="${tone(last["book_return_%"])}">${sgn(last["book_return_%"])}</span> since ${esc(shortDate(start))}` : "No history yet"),
    metric("#performance", "Paper book vs SPY", cnt(vs, "pts"), isNum(last["spy_return_%"]) ? `SPY ${sgn(last["spy_return_%"])} over the same days` : "–", tone(vs)),
    metric("#performance", atTarget ? "Paper book holds" : "Paper book target", `<span class="held">${heldTxt}</span>`, heldFoot),
  ].join("");

  const nBad = runItem ? runFailures(DATA.runs?.recent?.[0]) : 0;
  const foot = runItem ? `<a class="ov-foot" href="#runs"><span class="ic ${runItem.tone}">${ICON[runItem.tone] || ICON.info}<span class="sr">${WORD[runItem.tone] || ""}</span></span><b>${nBad ? "Last nightly run had problems" : "Last nightly run"}</b><span class="muted">${runItem.why}</span><span class="chev" aria-hidden="true">${CHEV}</span></a>` : "";

  root.innerHTML = `<div class="ov">
    <p class="ov-date">${snapshotLine(m)}</p>
    <section class="ov-strip" aria-label="Key numbers">${strip}</section>
    <div class="ov-body">
      <div class="ov-main">
        <section aria-labelledby="ov-att">
          <div class="ov-h"><h1 id="ov-att">Needs attention</h1>${att.length ? `<span class="muted">${att.length}</span>` : ""}</div>
          ${att.length ? `<ul class="items">${att.map(itemRow).join("")}</ul>` : `<div class="calm"><span class="ic ok">${ICON.ok}</span><span>Nothing needs you tonight.</span></div>`}
        </section>
        <section aria-labelledby="ov-ton">
          <div class="ov-h ov-h2"><h2 id="ov-ton">What changed tonight</h2><a class="more" href="#flow">How it works →</a></div>
          <ul class="items">${ton.map(itemRow).join("")}</ul>
        </section>
      </div>
      <aside class="ov-side" aria-label="Paper book and holdings">
        <section aria-labelledby="ov-book">
          <div class="ov-h ov-h3"><h2 id="ov-book">Paper book vs SPY</h2>
            <div class="seg small" role="group" aria-label="Chart range (chart only; the numbers are since the start)" title="Chart range only">${RANGES.map(([k, l]) => `<button data-r="${k}" class="${OV_RANGE === k ? "on" : ""}" aria-pressed="${OV_RANGE === k}">${l}</button>`).join("")}</div></div>
          <p class="verdict">${verdict}</p>
          <div class="legend"><span><i style="background:var(--s1)"></i>Paper book</span><span><i style="background:var(--benchmark)"></i>SPY</span><span class="muted">return since the first day shown</span></div>
          <div class="chart-wrap" id="eq"></div>
          <p class="ref">$1,000 of practice money on Alpaca paper trading, not your account. <a class="more" href="#performance">Trades and exit rules →</a></p>
        </section>
        <section aria-labelledby="ov-hold">
          <div class="ov-h ov-h3"><h2 id="ov-hold">Largest holdings</h2>${pos.length ? `<span class="muted small">your account, watch only</span>` : ""}</div>
          ${holdTable}
        </section>
      </aside>
    </div>
    ${foot}
  </div>`;
  root.querySelectorAll("tr[data-href]").forEach((tr) => tr.addEventListener("click", (ev) => { if (!ev.target.closest("a")) location.hash = tr.dataset.href; }));
  const draw = (animate = false) => {
    const n = e.dates.length, days = RANGES.find((r) => r[0] === OV_RANGE)[2];
    let i0 = Math.max(0, n - 1 - Math.min(days, n - 1));
    // both lines start from the same day: the first day in the range where book and SPY both have a value
    while (i0 < n && !(isNum(e.book[i0]) && isNum(e.spy[i0]) && e.book[i0] > -100 && e.spy[i0] > -100)) i0++;   // -100% can't be a base
    if (n - i0 < 2) { $("#eq").innerHTML = `<div class="empty">Not enough nights with both a book and an SPY value to draw this range.</div>`; return; }
    lineChart($("#eq"), { dates: e.dates.slice(i0), series: [
      { name: "Book", color: cssVar("--s1"), values: rebase(e.book.slice(i0), e.book[i0]) },
      { name: "SPY", color: cssVar("--benchmark"), values: rebase(e.spy.slice(i0), e.spy[i0]) }], height: 210, animate });
  };
  root.querySelectorAll(".seg [data-r]").forEach((btn) => btn.addEventListener("click", () => {
    if (OV_RANGE === btn.dataset.r) return;
    OV_RANGE = btn.dataset.r;
    root.querySelectorAll(".seg [data-r]").forEach((x) => { x.classList.toggle("on", x === btn); x.setAttribute("aria-pressed", x === btn); });
    draw(false);   // a range change redraws in place: the draw-in is for first view only
  }));
  draw(REVEAL);
  const onResize = () => draw(false);
  addEventListener("resize", onResize);
  return () => removeEventListener("resize", onResize);
}

// ---------------------------------------------------------------- Runs
const STEP_INFO = {
  snapshots: "Options chains + earnings calendar (no free history: a missed evening is lost)",
  nlp: "Text judges read new Reddit posts + headlines", altdata: "Insider, Congress, Wikipedia, short interest",
  graph: "Stock relationship graph refresh", model: "Data refresh, feature store, tonight's ranked signals",
  dictionary: "Feature dictionary", checks: "Data checks on tonight's features", segments: "Monthly segment weights",
  ledger: "Every signal's picks recorded and scored vs SPY", discovery: "Lesser-known names with rising attention",
  smallcap: "Russell 2000 list + small-cap prices", leads: "Small-cap leads watchlist", confidence: "Confidence + range per signal",
  paper: "Alpaca paper book", shadow: "Exit-rule shadow books A/B/C", report: "Evening report",
};
function pageRuns(root) {
  const runs = DATA.runs?.recent || [];
  const sel = decodeURIComponent(location.hash.split("/")[1] || "") || runs[0]?.run_id;
  const steps = [];
  runs.forEach((r) => Object.keys(r.steps).forEach((s) => { if (!steps.includes(s)) steps.push(s); }));
  const coll = DATA.runs?.collection;
  root.innerHTML = head("Nightly runs", "The nightly GitHub Actions job and each evening step it ran. Click a row for the step details.") + `
    <div class="card flush"><div class="card-head"><div><h2>GitHub Actions</h2><p class="sub">Live from the public API: the last nightly runs as GitHub saw them</p></div></div><div id="gh"><div class="empty">Loading…</div></div></div>
    <div class="grid g21" style="margin-top:16px">
      <div class="card flush"><h2>Evening steps</h2><p class="sub">✓ ok · ✕ failed · blank = didn't run</p>
        ${runs.length ? `<div class="tbl-wrap"><table class="matrix"><thead><tr><th>Run</th>${steps.map((s) => `<th class="step" title="${esc(STEP_INFO[s] || s)}">${esc(s)}</th>`).join("")}<th class="n">Time</th></tr></thead><tbody>
          ${runs.map((r) => `<tr data-run="${esc(r.run_id)}" class="${r.run_id === sel ? "sel" : ""}" style="cursor:pointer"><td class="small" style="white-space:nowrap">${esc(when(r.when))}</td>${steps.map((s) => { const st = r.steps[s]; if (!st) return `<td class="cell"><span class="sq skip"></span></td>`; const bad = st.status === "FAILED"; return `<td class="cell"><span class="sq ${bad ? "bad" : ""}" data-tip="${esc(`<div class='t'>${s}</div>${st.detail || st.status}${st.secs != null ? ` · ${st.secs}s` : ""}`)}">${bad ? "✕" : "✓"}</span></td>`; }).join("")}<td class="n small">${Math.round(r.secs / 60)}m</td></tr>`).join("")}
        </tbody></table></div>` : `<div class="empty">No evening runs recorded yet.</div>`}
      </div>
      <div class="stack">
        <div class="card" id="rdetail"></div>
        <div class="card"><h2>Tonight's health</h2><p class="sub">Collection, steps and feeds after the run${DATA.health?.posts != null ? ` · ${int(DATA.health.posts)} Reddit posts` : ""}</p>
          ${DATA.health ? ((DATA.health.problems || []).length ? table([{ k: "level", label: "Level", fmt: (v) => pill(v, v) }, { k: "check", label: "Check" }, { k: "detail", label: "Detail", cls: "small muted" }], DATA.health.problems) : `<div class="list-rows"><div class="row"><span>${pill("OK", "all ok")}</span><span class="muted small">posts collected, steps ran, feeds fresh</span></div></div>`) : `<div class="empty">No health check recorded yet.</div>`}
        </div>
        <div class="card"><h2>Data checks</h2><p class="sub">Problems with tonight's inputs; the run carries on</p>
          ${(DATA.checks || []).length ? table([{ k: "level", label: "Level", fmt: (v) => pill(v, v) }, { k: "check", label: "Check" }, { k: "detail", label: "Detail", cls: "small muted" }], DATA.checks) : `<div class="empty">No checks recorded.</div>`}
          ${coll ? `<p class="note">Reddit + price collection (${esc(coll.log)}): ${pill(coll.status, coll.status)}</p>` : ""}
        </div>
      </div>
    </div>`;
  const showDetail = (id) => {
    const r = runs.find((x) => x.run_id === id);
    root.querySelectorAll("tr[data-run]").forEach((tr) => tr.classList.toggle("sel", tr.dataset.run === id));
    $("#rdetail").innerHTML = r ? `<h2>Run ${esc(when(r.when))}</h2><p class="sub">${esc(r.run_id)} · ${Math.round(r.secs / 60)} min</p>
      <div class="detail-list">${Object.entries(r.steps).map(([k, s]) => `<span>${pill(s.status, s.status)}</span><b>${esc(k)}</b><span class="d small">${esc(s.detail || "")}${s.secs != null ? ` <span class="muted">· ${s.secs}s</span>` : ""}</span>`).join("")}</div>` : `<div class="empty">Pick a run.</div>`;
  };
  root.querySelectorAll("tr[data-run]").forEach((tr) => tr.addEventListener("click", () => { history.replaceState(null, "", "#runs/" + tr.dataset.run); showDetail(tr.dataset.run); }));
  showDetail(sel);
  loadGitHubRuns($("#gh"));
}
function repoSlug() {
  const h = location.hostname;
  if (h.endsWith(".github.io")) { const owner = h.split(".")[0]; const repo = location.pathname.split("/").filter(Boolean)[0]; if (repo) return `${owner}/${repo}`; }
  return "KirbysGit/sentimentTrader";
}
async function loadGitHubRuns(el) {
  try {
    const r = await fetch(`https://api.github.com/repos/${repoSlug()}/actions/workflows/nightly.yml/runs?per_page=10`);
    if (!r.ok) throw new Error(r.status);
    const j = await r.json();
    const rows = (j.workflow_runs || []).map((w) => ({ started: w.run_started_at || w.created_at, event: w.event, status: w.status === "completed" ? w.conclusion : w.status, mins: w.updated_at && w.run_started_at ? (new Date(w.updated_at) - new Date(w.run_started_at)) / 60000 : null, url: w.html_url, n: w.run_number }));
    el.innerHTML = table([
      { k: "n", label: "#", n: true, fmt: (v, r) => `<a href="${esc(r.url)}" target="_blank" rel="noopener">${esc(v)}</a>` },
      { k: "started", label: "Started", fmt: (v) => esc(when(v)) },
      { k: "event", label: "Trigger", fmt: (v) => esc(v === "schedule" ? "nightly schedule" : v === "workflow_dispatch" ? "manual" : v) },
      { k: "status", label: "Result", fmt: (v) => pill(v, v) },
      { k: "mins", label: "Duration", n: true, fmt: (v) => (isNum(v) ? Math.round(v) + " min" : "–") },
    ], rows, { empty: "No runs found." });
  } catch (e) {
    el.innerHTML = `<div class="empty">Couldn't reach the GitHub API (${esc(e.message)}). The evening steps below come from tonight's data.</div>`;
  }
}

// ---------------------------------------------------------------- Performance
/* The paper step's status codes (backend/src/h_trade/paper_trader.py, timing.py) in plain words: a short headline
   for the tile and one sentence under it. Unknown codes fall back to the code with underscores turned into spaces. */
const PAPER_STATUS = {
  ok: ["Ran", "The paper step finished."],
  rebalanced: ["Rebalanced", "Orders sent to match tonight's targets."],
  rebalance_incomplete: ["Partly rebalanced", "Some orders went in; the rest are retried next run."],
  hold: ["Holding", "Not a rebalance day and no exits due, so nothing was sent (rebalances are weekly)."],
  exits_only: ["Exits only", "Only closing positions tonight; no new buys."],
  exits_deferred: ["Exits not sent", "Outside the order window, so no closes went in; the exit rules are checked again next run."],
  already_placed: ["Already sent", "Orders for this session were already sent by an earlier run, so nothing new."],
  deferred: ["Waiting for the window", "Too close to (or past) the open; orders retry next run."],
  stale_signals: ["Skipped: old signals", "Tonight's signals were out of date, so nothing was traded."],
  data_check_failed: ["Held back: data checks", "Tonight's data failed its checks, so the book didn't rebalance; exits still run, and the next run retries."],
  loss_limit_tripped: ["Paused: loss limit", "The book's loss brake is on; nothing new until it clears."],
  account_blocked: ["Account blocked", "Alpaca isn't accepting orders on the paper account."],
  killed: ["Stopped", "Paper trading is switched off."], killed_manually: ["Stopped by hand", "Paper trading was switched off by hand."],
};
function paperRunWords(pr) {
  if (!pr) return { head: "–", foot: "" };
  const [head, why] = PAPER_STATUS[pr.status] || [String(pr.status ?? "–").replace(/_/g, " "), ""];
  const mode = pr.mode === "dry_run" ? "Dry run, no orders sent" : pr.mode === "paper" ? "Alpaca paper" : pr.mode === "spy_hold" ? "Holding SPY" : String(pr.mode || "").replace(/_/g, " ");
  const n = int(pr.orders || 0);
  return { head, foot: `${why}${why ? " " : ""}${mode}${mode ? ", " : ""}${n} order${n === "1" ? "" : "s"} this run.` };
}
function yardstickCard(y) {
  if (!y?.rows?.length) return `<div class="card" style="margin-top:16px"><h2>Against four yardsticks</h2><div class="empty">Appears once the paper book has two nights of prices.</div></div>`;
  const r = y.random;
  const note = y.strategy === "baseline" ? "The core book holds SPY because no input passes yet, so a gap near zero to SPY says nothing about picking."
    : y.strategy === "brake" ? "The book is parked in SPY by its loss brake." : "";
  return `<div class="card flush" style="margin-top:16px"><h2>Against four yardsticks</h2><p class="sub">Book ${sgn(y["book_%"])} from the ${esc(shortDate(y.start))} close to the ${esc(shortDate(y.as_of))} close. Yardsticks are bought once and held, before costs. SPY is the official bar.</p>
    ${table([{ k: "name", label: "Compared with" }, { k: "question", label: "What it answers", cls: "small muted" }, { k: "return_%", label: "Return", n: true, fmt: (v) => `<span class="${tone(v)}">${sgn(v)}</span>` }, { k: "book_minus_%", label: "Book minus it", n: true, fmt: (v) => `<span class="${tone(v)}">${sgn(v)}</span>` }], y.rows)}
    ${note || r ? `<p class="ref" style="padding:0 20px 14px">${r ? `Eight in ten random baskets landed between ${sgn(r["low_%"])} and ${sgn(r["high_%"])}; the book beat ${fx(r["book_beats_%"], 0)}% of them. ` : ""}${note}</p>` : ""}</div>`;
}
function pagePerformance(root) {
  const e = equitySeries(), last = e.last || {};
  const sh = DATA.shadow || [];
  const variants = [...new Set(sh.map((r) => r.variant))].sort();
  const shDates = [...new Set(sh.map((r) => r.date))].sort();
  const pr = DATA.paper?.last_run;
  const sl = DATA.discovery?.sleeve || {};
  root.innerHTML = head("Paper book", "The $1,000 Alpaca paper book against simply holding SPY, plus the exit-rule shadow books and the discovery sleeve.") + `
    <div class="grid g4">
      ${statTile("Book value", cnt(last.book_value, "money"), `<span class="${tone(last["book_return_%"])}">${sgn(last["book_return_%"])}</span> total`)}
      ${statTile("SPY, same period", cnt(last["spy_return_%"], "pct"), "the bar to beat")}
      ${statTile("Book minus SPY", cnt(last["book_vs_spy_%"], "pts"), "positive = beating the index", tone(last["book_vs_spy_%"]))}
      ${(() => { const w = paperRunWords(pr); return statTile("Last paper run", esc(w.head), esc(w.foot)); })()}
    </div>
    ${yardstickCard(DATA.paper?.yardsticks)}
    <div class="grid g2" style="margin-top:16px">
      <div class="card"><h2>Return since start</h2><p class="sub">%, book and SPY</p><div id="c1"></div></div>
      <div class="card"><h2>Book minus SPY</h2><p class="sub">Percentage points; above zero = ahead</p><div id="c2"></div></div>
    </div>
    <div class="grid g21" style="margin-top:16px">
      <div class="card"><h2>Exit-rule shadow books</h2><p class="sub">Same picks, simulated at the close. vs SPY, points. B = the live book's rules.</p>${variants.length ? legend(variants.map((v, i) => ({ name: v, color: cssVar(SERIES[i]) }))) : ""}<div id="c3"></div></div>
      <div class="card"><h2>Discovery sleeve</h2><p class="sub">Lesser-known names, kept apart from the core record</p>
        ${sl.n_picks ? `<dl class="kv"><dt>Picks scored</dt><dd>${int(sl.n_picks)}</dd><dt>Days</dt><dd>${int(sl.n_days)}</dd><dt>Avg vs SPY / 5 days</dt><dd class="${tone(sl["mean_excess_5d_%"])}">${sgn(sl["mean_excess_5d_%"])}</dd><dt>Beat SPY</dt><dd>${fx(sl["hit_rate_%"], 0)}%</dd><dt>Paper P&amp;L vs SPY</dt><dd class="${tone(sl["paper_pnl_%"])}">${sgn(sl["paper_pnl_%"])}</dd><dt>t-stat</dt><dd>${fx(sl.t_stat)}</dd></dl>` : `<div class="empty">Nothing resolved yet.</div>`}
      </div>
    </div>
    <div class="card flush" style="margin-top:16px"><h2>Last paper-trading decisions</h2><p class="sub">${esc(pr?.run_id || "")}</p>
      ${table([{ k: "ticker", label: "Ticker", fmt: tkCell }, { k: "action", label: "Action" }, { k: "side", label: "Side" }, { k: "usd", label: "USD", n: true, fmt: (v) => money(v) }, { k: "target_usd", label: "Target", n: true, fmt: (v) => money(v) }, { k: "reason", label: "Reason", cls: "small muted" }], DATA.paper?.decisions, { empty: "No orders on the last run." })}
    </div>`;
  const draw = (animate = false) => {
    lineChart($("#c1"), { dates: e.dates, series: [{ name: "Book", color: cssVar("--s1"), values: e.book }, { name: "SPY", color: cssVar("--neutral"), values: e.spy }], animate });
    lineChart($("#c2"), { dates: e.dates, series: [{ name: "vs SPY", color: cssVar("--s1"), values: e.vs }], yFmt: (v) => sgn(v, 1, ""), endLabels: false, animate });
    lineChart($("#c3"), { dates: shDates, series: variants.map((v, i) => ({ name: v, color: cssVar(SERIES[i]), values: shDates.map((d) => sh.find((r) => r.date === d && r.variant === v)?.["vs_spy_%"] ?? null) })), yFmt: (v) => sgn(v, 1, ""), animate });
  };
  draw(REVEAL);
  const onResize = () => draw(false);
  addEventListener("resize", onResize);
  return () => removeEventListener("resize", onResize);
}

// ---------------------------------------------------------------- Signals
function pageSignals(root) {
  const inp = DATA.inputs || {}, L = DATA.ledger || {}, C = DATA.confidence || {};
  const bar = inp.pass_bar;
  root.innerHTML = head("Signals", "Every input's backtest verdict, its live paper record, and how sure we are. Inputs earn weight only by beating SPY out of sample.") + `
    <div class="grid g4">
      ${["PASS", "FAIL", "PARKED", "NEW"].map((k) => statTile(`Inputs: ${k.toLowerCase()}`, cnt(inp.counts?.[k] || 0, "int"), k === "PASS" && isNum(bar) ? `t ≥ ${fx(bar)} needed` : "")).join("")}
    </div>
    <div class="grid g2" style="margin-top:16px">
      <div class="card flush"><h2>Strongest inputs (backtest)</h2><p class="sub">Out-of-sample t over the last 12 months; the tick marks the pass bar</p>
        ${table([{ k: "feature", label: "Input", fmt: (v) => `<span class="small">${esc(v)}</span>` }, { k: "status", label: "Verdict", fmt: (v) => pill(v) }, { k: "oos_t_12m", label: "t (12m)", n: true, fmt: (v) => fx(v) }, { k: "oos_t_12m", label: "", sort: false, fmt: (v, r) => tBar(v, r.pass_bar ?? bar) }], inp.top)}
      </div>
      <div class="card flush"><h2>Luck tests</h2><p class="sub">${isNum(inp.family_spa_p) ? `Family SPA p = ${fx(inp.family_spa_p)}: chance the best input is pure luck${inp.luck_as_of ? " · " + esc(shortDate(inp.luck_as_of)) : ""}` : "Second opinion on the pass bar"}</p>
        ${table([{ k: "feature", label: "Input", fmt: (v) => `<span class="small">${esc(v)}</span>` }, { k: "oos_t_12m", label: "t", n: true, fmt: (v) => fx(v) }, { k: "q_bh", label: "q (BH)", n: true, fmt: (v) => fx(v) }, { k: "bh_pass", label: "FDR", fmt: (v) => pill(v ? "PASS" : "FAIL", v ? "pass" : "no") }, { k: "stepm_keep", label: "StepM", fmt: (v) => pill(v ? "PASS" : "FAIL", v ? "keep" : "no") }], inp.luck)}
      </div>
    </div>
    <div class="card flush" style="margin-top:16px"><div class="card-head"><div><h2>Signal ledger</h2><p class="sub">Each signal's live picks scored vs SPY. t_recent over the last 60 predictions sets the weight.</p></div><div style="padding-right:20px">${Object.entries(L.counts || {}).map(([k, v]) => `${pill(k, `${k.replace(/_/g, " ").toLowerCase()} ${v}`)}`).join(" ")}</div></div>
      ${table([{ k: "signal_id", label: "Signal", fmt: (v) => `<span class="small">${esc(v)}</span>` }, { k: "status", label: "Status", fmt: (v) => pill(v) }, { k: "weight_mult", label: "Weight", n: true, fmt: (v) => fx(v) }, { k: "n_resolved", label: "Scored", n: true, fmt: int }, { k: "mean_excess_5d_%", label: "Avg vs SPY", n: true, fmt: (v) => `<span class="${tone(v)}">${sgn(v)}</span>` }, { k: "hit_rate_%", label: "Hit", n: true, fmt: (v) => (isNum(v) ? fx(v, 0) + "%" : "–") }, { k: "paper_pnl_%", label: "Paper P&L", n: true, fmt: (v) => `<span class="${tone(v)}">${sgn(v)}</span>` }, { k: "t_recent", label: "t recent", n: true, fmt: (v) => fx(v) }], L.signals)}
    </div>
    <div class="stack" style="margin-top:16px">
      <div class="card flush"><h2>Confidence</h2><p class="sub">${isNum(C.bar_t) ? `${int(C.n_tested)} versions judged, so a record needs t ≥ ${fx(C.bar_t)}. Expected 5-day return vs SPY with an 80% range.` : "Confidence per signal"}</p>
        ${table([{ k: "subject", label: "Signal", fmt: (v) => `<span class="small">${esc(v)}</span>` }, { k: "band", label: "Band", fmt: (v) => pill(v) }, { k: "confidence", label: "Conf.", n: true, fmt: (v) => pctOf(v) }, { k: "edge_mid_%", label: "Expected vs SPY", sort: false, fmt: (v, r) => rangeBar(r["edge_low_%"], v, r["edge_high_%"]) }, { k: "n_results", label: "n", n: true, fmt: int }], C.signals)}
      </div>
      <div class="card flush"><h2>What changed</h2><p class="sub">Recent ledger status changes</p>
        ${table([{ k: "date", label: "Date", fmt: (v) => esc(shortDate(v)) }, { k: "signal_id", label: "Signal", fmt: (v) => `<span class="small">${esc(v)}</span>` }, { k: "to", label: "Now", fmt: (v, r) => `${pill(v)}` }, { k: "reason", label: "Why", cls: "small muted" }], L.events, { empty: "No status changes." })}
      </div>
    </div>`;
}

// ---------------------------------------------------------------- Hype
function pageHype(root) {
  const H = DATA.hype || {}, D = DATA.discovery || {}, LD = DATA.leads || {};
  const series = H.reddit_series?.series || {};
  root.innerHTML = head("Crowd and news", "What the crowd and the news are loud about, the lesser-known names whose attention is accelerating, and the small-cap leads.") + `
    <div class="grid g2">
      <div class="card flush"><h2>Reddit attention</h2><p class="sub">Top tickers by mentions over 7 days${H.reddit_as_of ? " to " + esc(shortDate(H.reddit_as_of)) : ""}; change vs the 7 days before</p>
        ${table([{ k: "ticker", label: "Ticker", fmt: tkCell }, { k: "ticker", label: "30 days", sort: false, fmt: (v) => spark(series[v]) }, { k: "mentions_1d", label: "Today", n: true, fmt: int }, { k: "mentions_7d", label: "7 days", n: true, fmt: int }, { k: "change_%", label: "Change", n: true, fmt: (v) => (isNum(v) ? `<span class="${tone(v)}">${sgn(v, 0)}</span>` : `<span class="muted">new</span>`) }, { k: "subs", label: "Subs", n: true, fmt: int }, { k: "sentiment", label: "Tone", n: true, fmt: (v) => (isNum(v) ? `<span class="${tone(v)}">${sgn(v, 2, "")}</span>` : "–") }], H.reddit)}
      </div>
      <div class="card flush"><h2>In the news</h2><p class="sub">Most headlines per ticker, last 3 days (Alpaca news)</p>
        ${table([{ k: "ticker", label: "Ticker", fmt: tkCell }, { k: "headlines", label: "Headlines", n: true, fmt: int }, { k: "latest", label: "Latest", fmt: (v, r) => `<div class="clip small" data-tip="${esc(esc(v))}">${esc(v)}</div><div class="muted small">${esc(r.source || "")} · ${esc(when(r.latest_at))}</div>` }], H.news)}
      </div>
    </div>
    <div class="grid g2" style="margin-top:16px">
      <div class="card flush"><h2>Small-cap leads watchlist</h2><p class="sub">${LD.date ? esc(shortDate(LD.date)) + " · " : ""}insider clusters, spread to new subreddits, news shrugs; viral peaks are avoided</p>
        ${table([{ k: "ticker", label: "Ticker", fmt: tkCell }, { k: "leads", label: "Why", fmt: (v) => String(v || "").split(/[|,;]/).filter(Boolean).map((x) => `<span class="tag">${esc(x.trim().replace(/_/g, " "))}</span>`).join("") }, { k: "expected_excess_5d_%", label: "Exp. vs SPY", n: true, fmt: (v) => `<span class="${tone(v)}">${sgn(v)}</span>` }, { k: "confidence", label: "Conf.", n: true, fmt: (v) => pctOf(v) }, { k: "status", label: "Status", fmt: (v) => pill(v === "pick" ? "pick" : v, v) }], LD.watchlist, { empty: "No leads tonight." })}
      </div>
      <div class="card flush"><h2>Discovery: attention accelerating</h2><p class="sub">Lesser-known names whose mentions jumped from a quiet base</p>
        ${table([{ k: "ticker", label: "Ticker", fmt: tkCell }, { k: "recent_mentions", label: "Recent", n: true, fmt: int }, { k: "base_rate", label: "Base", n: true, fmt: (v) => fx(v, 1) }, { k: "ratio", label: "× base", n: true, fmt: (v) => fx(v, 1) + "×" }, { k: "sources", label: "Where", cls: "small muted" }], D.candidates?.length ? D.candidates : D.picks, { empty: "No candidates tonight." })}
      </div>
    </div>
    <div class="grid g2" style="margin-top:16px">
      <div class="card flush"><h2>Viral peaks (avoid)</h2><p class="sub">Most popular post in the top 10% that day: historically a short-term top</p>
        ${table([{ k: "ticker", label: "Ticker", fmt: tkCell }, { k: "value", label: "Top post score", n: true, fmt: (v) => fx(v, 2) }, { k: "date", label: "Date", fmt: (v) => esc(shortDate(v)) }], LD.viral_peaks, { empty: "No viral peaks flagged." })}
      </div>
      <div class="card flush"><h2>How each lead is doing</h2><p class="sub">Research prior blended with its own live record</p>
        ${table([{ k: "lead", label: "Lead", fmt: (v) => esc(String(v).replace(/_/g, " ")) }, { k: "status", label: "Status", fmt: (v) => pill(v) }, { k: "n_live", label: "Live n", n: true, fmt: int }, { k: "live_mean_%", label: "Live avg", n: true, fmt: (v) => `<span class="${tone(v)}">${sgn(v)}</span>` }, { k: "est_mean_%", label: "Estimate", n: true, fmt: (v) => sgn(v) }], LD.weights)}
      </div>
    </div>`;
}

// ---------------------------------------------------------------- Market (the market's voice)
// One page instead of one table per platform: where the market and its sub-markets are against SPY, the top stories
// since the previous close paired with how their stocks traded, the names worth attention across Reddit, Stocktwits
// and Bluesky, and the session's biggest moves with what came with them (backend/src/n_dashboard/voice.py).
// Display only: nothing on this page feeds the model or the paper book.
const PLAT = [["reddit", "R", "Reddit"], ["stocktwits", "S", "Stocktwits"], ["bluesky", "B", "Bluesky"]];
const xNormal = (r) => (isNum(r) ? (r >= 10 ? Math.round(r) : fx(r, 1)) + "× normal" : "");
function diverge(v, span = 4) {
  if (!isNum(v)) return `<span class="dv"></span>`;
  const w = Math.min(Math.abs(v) / span, 1) * 50;
  return `<span class="dv" aria-hidden="true"><i class="${v >= 0 ? "p" : "n"}" style="${v >= 0 ? "left:50%" : `left:${50 - w}%`};width:${w.toFixed(1)}%"></i></span>`;
}
const vsCell = (v, d = 1) => `<span class="${tone(v)}">${sgn(v, d)}</span>`;
function platMarks(on, counts) {
  return `<span class="plats">${PLAT.map(([k, l, n]) => { const has = (on || []).includes(k); const c = counts?.[k];
    return `<span class="pm${has ? " on" : ""}" title="${n}: ${has ? "talking about it" : "quiet"}${isNum(c) ? ` (${int(c)} in 3 days)` : ""}">${l}<span class="sr">${n} ${has ? "yes" : "no"}</span></span>`; }).join("")}</span>`;
}
function marketLine() {
  const V = DATA.voice;
  if (!V || !V.spy) return null;
  const loud = (V.attention || []).filter((a) => (a.why || []).includes("loud")).slice(0, 2).map((a) => `<span class="tk">${esc(a.ticker)}</span>`);
  const top = (V.stories || [])[0];
  return { tone: "info", text: `Market: SPY ${sgn(V.spy.ret_1d, 1)} on the day${loud.length ? `, crowd loudest about ${loud.join(" and ")}` : ""}`,
    why: top ? `Top story: ${esc(top.headline)}` : "", href: "#market" };
}
function pageMarket(root) {
  const V = DATA.voice || {};
  const thru = V.prices_through;
  if (!V.spy && !(V.stories || []).length && !(V.attention || []).length) {
    root.innerHTML = head("Market", "What moved, what the crowd and the news are about, and what's worth your attention.") +
      `<div class="card"><div class="empty">The market summary isn't in tonight's data yet. It is built by the nightly run from prices, Reddit, Stocktwits, Bluesky and Alpaca news, and appears after the next run.</div></div>`;
    return null;
  }
  const C = V.coverage || {};
  const covTxt = PLAT.map(([k, , n]) => { const c = C[k]; if (!c) return `${n}: nothing stored yet`;
    return `${n} ${int(c.mentions)} ${k === "reddit" ? "mentions" : "authors"} in 3 days${c.has_normal ? "" : `, history too short for a normal yet`}`; }).join(" · ");
  const spy = V.spy || {};
  const stories = V.stories || [];
  const after = V.after_close || [];
  const storyRow = (s, i) => {
    const ticks = (s.tickers || []).map((t) => `<span class="st-t">${tkCell(t.ticker)}<span class="num">${t.vs_spy_1d == null ? `<span class="muted">–</span>` : vsCell(t.vs_spy_1d)}</span></span>`).join("");
    const react = s.pending ? `<span class="small muted">trades next session</span>`
      : s.macro ? `<span class="muted small">market-wide · SPY ${sgn(s.spy_1d ?? spy.ret_1d, 1)}</span>`
      : s.reaction ? `<span class="small muted">${esc(s.reaction)} vs SPY</span>` : "";
    const meta = `${esc(s.source || "")} · ${esc(when(s.at))}${s.articles > 1 ? ` · ${int(s.articles)} articles` : ""}`;
    const title = `<span class="st-h">${esc(s.headline)}</span><span class="st-meta">${meta}</span>`;
    return `<li><span class="st-n num">${i + 1}</span>
      ${s.summary ? `<details class="st-main"><summary>${title}</summary><p>${esc(s.summary)}</p></details>` : `<div class="st-main">${title}</div>`}
      <div class="st-move">${ticks}${react}</div></li>`;
  };
  const att = V.attention || [];
  const groups = V.groups || [];
  const movers = V.movers || [];
  const say = (V.summary || []).map((x) => `<p>${esc(x)}</p>`).join("");
  root.classList.add("mk");
  root.innerHTML = head("Market", `What moved, what the crowd and the news are about, and what's worth your attention${thru ? `. Prices through the ${esc(shortDate(thru))} close` : ""}.`) + `
    <div class="card mk-day">
      <div class="mk-nums">
        <div><div class="k-label">SPY today</div><div class="k-mid ${tone(spy.ret_1d)}">${cnt(spy.ret_1d, "pct")}</div></div>
        <div><div class="k-label">5 days</div><div class="k-mid ${tone(spy.ret_5d)}">${cnt(spy.ret_5d, "pct")}</div></div>
        <div><div class="k-label">20 days</div><div class="k-mid ${tone(spy.ret_20d)}">${cnt(spy.ret_20d, "pct")}</div></div>
      </div>
      <div class="mk-say">${say || `<p class="muted">No summary tonight.</p>`}</div>
    </div>
    <div class="card flush"><div class="card-head"><div><h2>Top stories</h2><p class="sub">The last session, from the close before it to its close. Headlines about the same thing are counted as one story; each is paired with how its stocks traded against SPY that session, not with the headline's tone.</p></div></div>
      ${stories.length ? `<ol class="stories">${stories.map(storyRow).join("")}</ol>` : `<div class="empty">No headlines in the last session.</div>`}
      ${after.length ? `<h3 class="st-sec">After the close <span class="muted small">not traded yet, so no move to pair</span></h3><ol class="stories">${after.map(storyRow).join("")}</ol>` : ""}
    </div>
    <div class="grid g2">
      <div class="card flush"><h2>Worth attention</h2><p class="sub">Loudest across Reddit, Stocktwits and Bluesky, or talked about at least twice as much as normal. Most platforms first.</p>
        ${table([
          { k: "ticker", label: "Ticker", fmt: tkCell },
          { k: "why", label: "Why", sort: false, fmt: (v, r) => (v || []).map((w) => `<span class="tag">${w === "rising" && isNum(r.ratio) ? xNormal(r.ratio) : esc(w)}</span>`).join("") + (r.small ? `<span class="tag">small cap</span>` : "") },
          { k: "platforms", label: "On", sort: false, fmt: (v, r) => platMarks(v, r.counts) },
          { k: "vs_spy_1d", label: "Today", n: true, fmt: (v) => vsCell(v) },
          { k: "vs_spy_5d", label: "5 days", n: true, fmt: (v) => vsCell(v) },
          { k: "headlines_3d", label: "News", n: true, fmt: (v) => (v ? int(v) : `<span class="muted">0</span>`) },
        ], att, { empty: "No social data tonight." })}
        <p class="ref" style="padding:0 20px">Today and 5 days are the stock's return minus SPY's. News = headlines in 3 days.</p>
      </div>
      <div class="card flush"><h2>Sub-markets</h2><p class="sub">Each fund or basket against SPY, and its share of all the talk</p>
        ${table([
          { k: "name", label: "Market", fmt: (v, r) => `<span>${esc(v)}</span>${r.fund ? ` <span class="muted small mono">${esc(r.fund)}</span>` : ""}` },
          { k: "vs_spy_1d", label: "Today", n: true, fmt: (v) => vsCell(v) },
          { k: "vs_spy_5d", label: "5 days vs SPY", n: true, fmt: (v) => `<span class="dvc">${diverge(v)}${vsCell(v)}</span>` },
          { k: "voice_%", label: "Talk", n: true, fmt: (v, r) => (r.key === "nasdaq" ? `<span class="muted" data-tip="Not tracked: there is no free, reliable Nasdaq-100 member list to count talk against">n/a</span>` : isNum(v) ? `<span data-tip="${esc(`${fx(v, 1)}% of the talk across platforms${isNum(r.talk_vs_normal) ? `, ${fx(r.talk_vs_normal, 1)}× its normal` : ""}${(r.loudest || []).length ? `. Loudest: ${r.loudest.join(", ")}` : ""}`)}">${fx(v, 0)}%</span>` : `<span class="muted">–</span>`) },
        ], groups, { empty: "No fund prices tonight." })}
        <p class="ref" style="padding:0 20px">Crowd favorites = the 10 names Reddit talks about most, equally weighted. Hover a talk share for its loudest names.</p>
      </div>
    </div>
    <div class="card flush"><h2>Biggest moves today</h2><p class="sub">The session's largest moves against SPY among the names we follow, and what came with them</p>
      ${table([
        { k: "ticker", label: "Ticker", fmt: (v, r) => tkCell(v) + (r.small ? ` <span class="tag">small cap</span>` : "") },
        { k: "vs_spy_1d", label: "Today vs SPY", n: true, fmt: (v) => vsCell(v) },
        { k: "vs_spy_5d", label: "5 days", n: true, fmt: (v) => vsCell(v) },
        { k: "came_with", label: "Came with", fmt: (v) => `<span class="tag">${esc(v)}</span>` },
        { k: "latest", label: "Latest headline", sort: false, fmt: (v) => (v ? `<div class="clip small" data-tip="${esc(esc(v))}">${esc(v)}</div>` : `<span class="muted small">none in 3 days</span>`) },
      ], movers, { empty: "No price data tonight." })}
    </div>
    <p class="ref">${esc(covTxt)}. Stocktwits and Bluesky count each author once a day. Display only: nothing on this page feeds the model or the paper book.${V.reused ? " Social numbers are from the last nightly run." : ""}${V.social_missing ? " Stocktwits and Bluesky aren't in this rebuild; they return with the next nightly run." : ""}</p>`;
  return null;
}

// ---------------------------------------------------------------- Sources (one deep view per input source)
// Research > Sources: every subreddit we pull with its activity against its own normal, its voice, what it talks about
// and its most-engaged posts; names quietly spreading across subreddits before they are loud; and the same idea for
// Stocktwits, Bluesky and the news (backend/src/n_dashboard/sources.py). The standard on top: preventative, not
// responsive. Display only: nothing on this page feeds the model or the paper book.
const SRC_TABS = [["reddit", "Reddit"], ["stocktwits", "Stocktwits"], ["bluesky", "Bluesky"], ["news", "News"]];
const VOICE_KEYS = [["meme", "Meme language"], ["hype", "Hype over substance"], ["dd", "Research (DD)"], ["question", "Questions"], ["news", "News links"], ["gain_loss", "Gain and loss screenshots"], ["sarcasm", "Sarcasm"]];
const hrs = (h) => (!isNum(h) ? "" : Math.abs(h) >= 48 ? `${Math.round(Math.abs(h) / 24)} days` : `${Math.round(Math.abs(h))} h`);
function timingTag(r) {
  const t = r.timing;
  if (t === "talk came first") return `<span class="tag src-first" data-tip="${esc(`First real headline (looking back ${int(DATA.sources?.reddit?.news_lookback_days || 7)} days before the talk) came ${hrs(r.lead_h)} after the talk started: ${r.headline || ""}`)}">talk first · news ${esc(hrs(r.lead_h))} later</span>`;
  if (t === "no news yet") return `<span class="tag src-first" title="No real headline from ${int(DATA.sources?.reddit?.news_lookback_days || 7)} days before the talk began until now">talk first · no news yet</span>`;
  if (t === "after news") return `<span class="tag" data-tip="${esc(`The headline came first (${r.headline || ""}): the crowd is reacting`)}">after the news</span>`;
  return `<span class="muted small">no news feed</span>`;
}
function subName(key, subs) { const s = (subs || []).find((x) => x.key === key); return s ? s.name : key; }
function srcVoiceBars(v) {
  const sh = v?.shares || {};
  if (!Object.keys(sh).length) return `<p class="muted small">${esc(v?.sentence || "No posts this week.")}</p>`;
  return `<ul class="src-bars">${VOICE_KEYS.map(([k, l]) => { const x = sh[k]; return `<li><span>${l}</span><span class="bar" aria-hidden="true"><i style="width:${Math.min(100, x || 0).toFixed(0)}%"></i></span><span class="num">${isNum(x) ? fx(x, 0) + "%" : "–"}</span></li>`; }).join("")}</ul>`;
}
// "N posts from M people", honest about posts whose author isn't on file (core posts from before the archive) and
// about a rebuild that doesn't carry the archive at all (then the 15 research subreddits weren't read, not empty).
function srcPeople(s, R) {
  const n = int(s.posts_3d), unk = s.authors_unknown_3d || 0;
  if (R?.archive_missing && s.tier === "archive") return `not loaded in this rebuild`;
  if (s.posts_3d && unk >= s.posts_3d) return `${n} posts · authors not on file`;
  return `${n} posts from ${int(s.authors_3d)} people${unk ? ` <span class="muted small">(+${int(unk)} posts with no author on file)</span>` : ""}`;
}
function srcSubDetail(s, R) {
  if (!s) return `<div class="empty">Select a subreddit.</div>`;
  const pop = s.popular || [], posts = s.top_posts || [];
  const vsN = (isNum(s.vs_normal) ? `posts ${fx(s.vs_normal, 1)}× normal` : s.history_days ? `no normal yet (${int(s.history_days)} of 7 days of history)` : "no history yet")
    + (isNum(s.vs_normal) ? (isNum(s.people_vs_normal) ? `, people ${fx(s.people_vs_normal, 1)}× normal` : ", people: not enough author history yet") : "");
  return `<div class="src-dh"><h3>r/${esc(s.name)}</h3><span class="tag">${s.tier === "core" ? "feeds the Reddit input" : "stored for research"}</span></div>
    <p class="src-say">${esc(s.voice?.sentence || "")}</p>
    <dl class="src-kv"><dt>Last 3 days</dt><dd>${srcPeople(s, R)} · ${esc(vsN)}</dd>
      <dt>Top flairs</dt><dd>${(s.flairs || []).length ? s.flairs.map((f) => `<span class="tag">${esc(f.flair)} ${fx(f.share, 0)}%</span>`).join("") : `<span class="muted">none</span>`}</dd></dl>
    <h4>Mood <span class="muted small">last 3 days, kind of post against its normal (tick)</span></h4>
    ${srcMoodLine(s.mood)}${srcMoodBars(s.mood)}
    <h4>Voice <span class="muted small">last ${int(R.voice_days || 7)} days, ${int(s.voice?.posts || 0)} posts</span></h4>
    ${srcVoiceBars(s.voice)}
    <h4>Talking about <span class="muted small">last 3 days</span></h4>
    ${pop.length ? `<table class="src-mini"><thead><tr><th>Ticker</th><th class="n">People</th><th class="n">Posts</th><th title="Posts against this subreddit's normal; hover for people">Here</th><th class="n">News</th><th class="n">5d vs SPY</th></tr></thead><tbody>${pop.map((p) => `<tr><td>${tkCell(p.ticker)}</td><td class="n">${int(p.authors)}</td><td class="n">${int(p.posts)}</td><td>${p.new_here ? `<span class="tag src-first">new here</span>` : isNum(p.vs_normal) && p.vs_normal >= 2 ? `<span class="tag" data-tip="${esc(`Posts ${fx(p.vs_normal, 1)}× normal here; people ${isNum(p.people_vs_normal) ? fx(p.people_vs_normal, 1) + "× normal" : "n/a (not enough author history yet)"}`)}">${xNormal(p.vs_normal)}</span>` : `<span class="muted small">usual</span>`}</td><td class="n">${p.headlines_3d ? int(p.headlines_3d) : `<span class="muted">0</span>`}</td><td class="n">${vsCell(p.vs_spy_5d)}</td></tr>`).join("")}</tbody></table>` : `<p class="muted small">No ticker mentions in the last 3 days.</p>`}
    <h4>Most engaged posts <span class="muted small">last ${int(R.voice_days || 7)} days</span></h4>
    ${posts.length ? `<ol class="src-posts">${posts.map((p) => `<li>${p.url ? `<a href="${esc(p.url)}" target="_blank" rel="noopener noreferrer">${esc(p.title)}</a>` : `<span>${esc(p.title)}</span>`}
      <span class="st-meta">${int(p.score)} points · ${int(p.comments)} comments${p.flair ? " · " + esc(p.flair) : ""}${(p.tickers || []).length ? " · " + p.tickers.map((t) => `<span class="tk">${esc(t)}</span>`).join(" ") : ""} · ${esc(when(p.at))}</span></li>`).join("")}</ol>` : `<p class="muted small">No posts this week.</p>`}
    <p class="ref">Points and comments are as we stored them, usually within a day of posting, so a post that took off later ranks low.</p>`;
}
// Crowd mood: the KIND of posts (gains, losses, YOLOs, research, questions, memes...) against the normal mix.
const KIND_KEYS = [["gain", "Gains"], ["loss", "Losses"], ["yolo", "YOLOs"], ["dd", "Research"], ["question", "Questions"], ["meme", "Memes"], ["chart", "Charts"], ["news", "News"], ["other", "Other"]];
const signedPts = (v) => (isNum(v) ? (v > 0 ? "+" : v < 0 ? "−" : "") + fx(Math.abs(v), 0) : "–");
function srcMoodBars(m) {
  const k = m?.kinds, n = m?.kinds_normal || {};
  if (!k) return `<p class="muted small">Too few archived posts in the last 3 days to show a mix.</p>`;
  return `<ul class="src-bars src-mood">${KIND_KEYS.map(([key, l]) => { const x = k[key], b = n[key]; return `<li><span>${l}</span><span class="bar" aria-hidden="true"><i style="width:${Math.min(100, x || 0).toFixed(0)}%"></i>${isNum(b) ? `<b class="src-tick" style="left:${Math.min(100, b).toFixed(0)}%"></b>` : ""}</span><span class="num">${isNum(x) ? fx(x, 0) + "%" : "–"}</span><span class="num muted">${isNum(b) ? `<span class="src-u">usually </span>` + fx(b, 0) + "%" : ""}</span></li>`; }).join("")}</ul>`;
}
function srcMoodLine(m) {
  if (!m) return "";
  const bits = [];
  if (isNum(m.euphoria)) bits.push(`Euphoria ${signedPts(m.euphoria)}${isNum(m.euphoria_normal) ? ` (usually ${signedPts(m.euphoria_normal)})` : ""}`);
  if (isNum(m["image_%"])) bits.push(`${fx(m["image_%"], 0)}% images${isNum(m["image_normal_%"]) ? ` (usually ${fx(m["image_normal_%"], 0)}%)` : ""}`);
  bits.push(isNum(m["newcomers_%"]) ? `${fx(m["newcomers_%"], 0)}% of posters are new faces` : `new faces: not enough author history yet`);
  if (m.big_wins_3d) bits.push(`${int(m.big_wins_3d)} posts claiming 10× or more`);
  return `<p class="small src-moodline" data-tip="Euphoria = share points of gains and YOLOs minus losses and questions. A new face has no post in the archive before the last 3 days.">${bits.map(esc).join(" · ")}</p>`;
}
const SHOT_KIND = { gain_screenshot: "gain screenshots", loss_screenshot: "loss screenshots", position: "position screens", chart: "charts", picture: "pictures, little text", text_image: "captioned images" };
const signedUsd = (v) => (isNum(v) ? (v < 0 ? "−$" : "+$") + Math.abs(v).toLocaleString("en-US", { maximumFractionDigits: 0 }) : "");
function srcShot(sh) {
  if (!sh) return "";
  const bits = [];
  if (isNum(sh.pnl_pct)) bits.push((sh.pnl_pct > 0 ? "+" : "−") + Math.abs(sh.pnl_pct).toLocaleString("en-US", { maximumFractionDigits: 0 }) + "%");
  if (isNum(sh.pnl_usd)) bits.push(signedUsd(sh.pnl_usd));
  (sh.options || []).forEach((o) => bits.push(o));
  return bits.length ? ` · <span data-tip="Read off the screenshot by OCR: what the picture says, which can be edited or misread">screenshot says ${esc(bits.join(", "))}</span>` : "";
}
function srcRiding(R) {
  const S = R.screenshots || {};
  if (!S.read_3d) return `<div class="card"><h2>What people are riding</h2><p class="sub">Tickers on the gain, loss and position screenshots people post.</p><p class="muted small">No screenshots read yet. The image reader runs in the nightly social step; it fills in from the next run.</p></div>`;
  const kinds = Object.entries(S.kinds || {}).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${int(v)} ${SHOT_KIND[k] || k}`).join(" · ");
  return `<div class="card flush"><div class="card-head"><div><h2>What people are riding</h2><p class="sub">Tickers on the gain, loss and position screenshots posted in the last 3 days, by how many different people. Read by OCR from ${int(S.read_3d)} images: ${esc(kinds)}.</p></div></div>
    ${table([
      { k: "ticker", label: "Ticker", fmt: tkCell },
      { k: "people", label: "People", n: true, fmt: int },
      { k: "gains", label: "Gain shots", n: true, fmt: int },
      { k: "losses", label: "Loss shots", n: true, fmt: int },
      { k: "median_pnl_%", label: "Typical result", n: true, fmt: (v) => (isNum(v) ? (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toLocaleString("en-US", { maximumFractionDigits: 0 }) + "%" : `<span class="muted">–</span>`) },
    ], S.riding || [], { empty: "No tickers on tonight's screenshots." })}</div>`;
}
function srcMoodCard(R) {
  const m = R.mood || {}, res = R.results || [];
  const kindTag = { gain: "gain", loss: "loss", yolo: "YOLO" };
  return `<div class="grid g2">
    <div class="card"><h2>Crowd mood</h2><p class="sub">What kind of posts, not which tickers: the last 3 days across all 22 subreddits, against the normal mix (tick). Archived posts only.</p>
      ${srcMoodLine(m)}${srcMoodBars(m)}</div>
    <div class="card"><h2>Wins, losses and YOLOs</h2><p class="sub">Most-engaged result posts, last 3 days. Other people's wins pull a crowd in; the multiple comes from the title, and "screenshot says" from reading the picture.</p>
      ${res.length ? `<ol class="src-posts">${res.map((p) => `<li>${p.url ? `<a href="${esc(p.url)}" target="_blank" rel="noopener noreferrer">${esc(p.title)}</a>` : `<span>${esc(p.title)}</span>`}
        <span class="st-meta"><span class="tag">${esc(kindTag[p.kind] || p.kind)}</span>${isNum(p.multiple) ? ` <b>${p.multiple >= 10 ? Math.round(p.multiple) : fx(p.multiple, 1)}×</b>` : ""}${srcShot(p.screenshot)} · r/${esc(p.sub)} · ${int(p.score)} points · ${int(p.comments)} comments${p.image ? ` · ${p.images > 1 ? int(p.images) + " images" : "image"}` : ""}${(p.tickers || []).length ? " · " + p.tickers.map((t) => `<span class="tk">${esc(t)}</span>`).join(" ") : ""} · ${esc(when(p.at))}</span></li>`).join("")}</ol>` : `<p class="muted small">No gain, loss or YOLO posts in the last 3 days.</p>`}</div>
  </div>
  ${srcRiding(R)}
  <div class="card flush"><div class="card-head"><div><h2>Themes</h2><p class="sub">Talk about a theme, with or without a ticker, and the fund it lines up with. The theme list is fixed (${esc(R.themes_version || "")}) so it can't be tuned on hindsight.</p></div></div>
    ${table([
      { k: "label", label: "Theme" },
      { k: "fund", label: "Fund", fmt: (v) => tkCell(v) },
      { k: "authors_3d", label: "People", n: true, fmt: int },
      { k: "posts_3d", label: "Posts", n: true, fmt: int },
      { k: "subs_3d", label: "Subreddits", n: true, fmt: int },
      { k: "vs_normal", label: "vs normal", n: true, fmt: (v) => (isNum(v) ? fx(v, 1) + "×" : `<span class="muted" title="Not enough history for a normal yet">–</span>`) },
      { k: "example", label: "Most engaged", sort: false, fmt: (v) => (v ? `<div class="clip small" data-tip="${esc(esc(v.title))}">${esc(v.title)}</div><div class="muted small">r/${esc(v.sub)}</div>` : "") },
    ], R.themes || [], { empty: "No theme talk in the last 3 days." })}
  </div>`;
}
function srcReddit(R, pick) {
  const subs = R.subs || [];
  if (!subs.length) return `<div class="card"><div class="empty">The subreddit view isn't in tonight's data yet. It is built by the nightly run from the Reddit archive and appears after the next run.</div></div>`;
  const core = subs.filter((s) => s.tier === "core").length;
  const sel = subs.find((s) => s.key === pick) || [...subs].sort((a, b) => b.posts_3d - a.posts_3d)[0];
  const sp = R.spread || [];
  const subTag = (k, isNew) => `<span class="tag${isNew ? " src-first" : ""}"${isNew ? ` title="Hadn't named it in the ${int(R.base_days || 28)} days before"` : ""}>r/${esc(subName(k, subs))}${isNew ? " · new" : ""}</span>`;
  return `
    <div class="card src-strip"><p><b>${int(subs.length)} subreddits.</b> ${int(core)} feed the Reddit input; ${int(subs.length - core)} more are stored for research and shown here. ${srcPeople({ ...R, tier: "all" }, R)} in the last 3 days${R.as_of ? `, through ${esc(shortDate(R.as_of))}` : ""}.</p>
      ${R.archive_missing ? `<p class="src-note"><b>Partial view.</b> This copy of the site was rebuilt during the day, without the social archive (it is only loaded by the nightly run). Only the 7 core subreddits' older posts are shown, without authors; the 15 research subreddits, people counts, image and meme posts and the early spread fill in with the next nightly run.</p>` : ""}
      <p class="muted small">Every subreddit with authors and flairs since ${esc(shortDate(R.archive_from))}; the 7 core ones go back further, so their normal is steadier (but carry no author, and a post with no author on file never counts as a person). "Normal" = the ${int(R.base_days || 28)} days before the last 3.</p></div>
    ${R.archive_missing ? "" : srcMoodCard(R)}
    <div class="card flush"><div class="card-head"><div><h2>Early spread</h2><p class="sub">Names that aren't loud anywhere yet but turned up in ${int(3)} or more subreddits in the last 3 days, ranked by how many different people and how many subreddits are new to them. Low confidence by design: these are things to look into, not signals.</p></div></div>
      ${table([
        { k: "ticker", label: "Ticker", fmt: (v, r) => tkCell(v) + (r.already_moved ? ` <span class="tag" title="Already moved 10% or more against SPY in 5 days">already moved</span>` : "") },
        { k: "subs", label: "Where, in order", sort: false, fmt: (v, r) => `<div class="src-subs">${(v || []).map((k) => subTag(k, (r.new_subs || []).includes(k))).join("")}</div>` },
        { k: "authors", label: "People", n: true, fmt: (v, r) => `<span data-tip="${esc(r.who === "one account" ? "One account posted it everywhere: that's not a crowd" : `${int(v)} different authors, ${int(r.posts)} posts${r.authors_unknown_posts ? `; ${int(r.authors_unknown_posts)} posts with no author on file` : ""}`)}">${r.who === "authors unknown" ? "–" : int(v)}</span>${r.who === "one account" || r.who === "authors unknown" ? `<div class="muted small nowrap">${esc(r.who)}</div>` : r.authors_unknown_posts ? `<div class="muted small nowrap">+${int(r.authors_unknown_posts)} unknown</div>` : ""}` },
        { k: "timing", label: "Before or after the news", sort: false, fmt: (v, r) => timingTag(r) },
        { k: "vs_spy_5d", label: "5d vs SPY", n: true, fmt: (v) => vsCell(v) },
        { k: "examples", label: "What they're saying", sort: false, fmt: (v) => { const e = (v || [])[0]; return e ? `<div class="clip small" data-tip="${esc(esc(e.title))}">${esc(e.title)}</div><div class="muted small">r/${esc(subName(e.sub, subs))}</div>` : ""; } },
      ], sp, { empty: "Nothing spreading quietly tonight: no name outside the loudest 15 turned up in 3 or more subreddits." })}
    </div>
    <div class="src-split">
      <div class="card flush src-list"><h2>Subreddits</h2><p class="sub">Last 3 days against each one's own normal. Select one for its voice, names and posts.</p>
        <div class="tbl-wrap"><table><thead><tr><th>Subreddit</th><th class="n">Posts</th><th class="n">vs normal</th><th>Talking about</th></tr></thead><tbody>
        ${subs.map((s) => `<tr class="src-row${s.key === sel.key ? " on" : ""}" data-sub="${esc(s.key)}" tabindex="0"${s.key === sel.key ? ' aria-current="true"' : ""}><td><span class="src-nm">r/${esc(s.name)}</span>${s.tier === "core" ? ` <span class="muted small" title="Feeds the Reddit input">core</span>` : ""}</td><td class="n">${R.archive_missing && s.tier === "archive" ? `<span class="muted" title="Not loaded in this rebuild; fills in with the next nightly run">–</span>` : int(s.posts_3d)}</td><td class="n">${isNum(s.vs_normal) ? fx(s.vs_normal, 1) + "×" : `<span class="muted" title="Not enough history for a normal yet">–</span>`}</td><td class="small">${(s.popular || []).slice(0, 3).map((p) => `<span class="tk">${esc(p.ticker)}</span>`).join(" ") || `<span class="muted">–</span>`}</td></tr>`).join("")}
        </tbody></table></div></div>
      <div class="card src-detail" id="src-detail" aria-live="polite">${srcSubDetail(sel, R)}</div>
    </div>`;
}
function srcAttTable(rows, extra = []) {
  return table([{ k: "ticker", label: "Ticker", fmt: tkCell }, { k: "authors_3d", label: "People, 3 days", n: true, fmt: int },
    { k: "vs_normal", label: "vs normal", n: true, fmt: (v) => (isNum(v) ? fx(v, 1) + "×" : `<span class="muted">–</span>`) }, ...extra], rows, { empty: "Nothing yet." });
}
function srcStocktwits(T) {
  if (!T || !T.as_of) return `<div class="card"><div class="empty">No Stocktwits messages stored yet. They are collected each night and appear after the next run.</div></div>`;
  const bull = { k: "bull_%", label: "Bullish (self-labelled)", n: true, fmt: (v, r) => (isNum(v) ? `${fx(v, 0)}% <span class="muted small">of ${int(r.labelled)}</span>` : `<span class="muted">too few</span>`) };
  return `<div class="card src-strip"><p><b>${int(T.messages_3d)} messages from ${int(T.authors_3d)} people</b> about ${int(T.names_3d)} names in the last 3 days, through ${esc(shortDate(T.as_of))}. ${isNum(T["labelled_%"]) ? `${fx(T["labelled_%"], 0)}% are labelled bullish or bearish by their author; ${fx(T["bull_%"], 0)}% of those say bullish.` : ""}</p>
      <p class="muted small">What we pull: the public message stream for each name on tonight's watch list (Reddit's most talked about, the small-cap leads, then a rotating slice of the universe). Stocktwits only answers about names we ask for, so it confirms talk more than it discovers it. ${int(T.history_days)} days of history; a normal needs 7.</p></div>
    <div class="grid g2"><div class="card flush"><h2>Loudest</h2><p class="sub">Most different people, last 3 days</p>${srcAttTable(T.loud, [bull])}</div>
      <div class="card flush"><h2>Rising</h2><p class="sub">At least twice their normal, 5 or more people</p>${srcAttTable(T.rising, [bull])}</div></div>`;
}
function srcBluesky(B) {
  if (!B || !B.as_of) return `<div class="card"><div class="empty">No Bluesky posts stored yet. They are collected each night and appear after the next run.</div></div>`;
  return `<div class="card src-strip"><p><b>${int(B.posts_3d)} posts from ${int(B.authors_3d)} people</b> in the last 3 days, through ${esc(shortDate(B.as_of))}.</p>
      <p class="muted small">What we pull: a cashtag search for the ${int(B.asked_about)} names on tonight's watch list, plus broad phrases ("short squeeze", "stock market", "earnings call" and a few more; ${int(B.theme_posts_3d)} posts). Names found only through the phrases are the discovery part: nobody asked about them. ${int(B.history_days)} days of history.</p></div>
    <div class="card flush"><h2>Found by the phrase search</h2><p class="sub">Cashtags in posts that the broad phrases turned up, for names we never searched for</p>
      ${table([{ k: "ticker", label: "Ticker", fmt: tkCell }, { k: "authors_3d", label: "People", n: true, fmt: int }, { k: "posts_3d", label: "Posts", n: true, fmt: int },
        { k: "phrase", label: "Found by", sort: false, fmt: (v) => (v ? `<span class="tag">${esc(v)}</span>` : "") }], B.theme_found, { empty: "The phrase search found no new names in the last 3 days." })}</div>
    <div class="grid g2"><div class="card flush"><h2>Loudest</h2><p class="sub">Most different people, last 3 days</p>${srcAttTable(B.loud)}</div>
      <div class="card flush"><h2>Rising</h2><p class="sub">At least twice their normal, 3 or more people</p>${srcAttTable(B.rising)}</div></div>`;
}
function srcNews(N, subs) {
  if (!N || !N.as_of) return `<div class="card"><div class="empty">No headlines stored yet. They come from Alpaca's free news feed each night.</div></div>`;
  const lead = { k: "crowd_first", label: "Crowd before the news?", sort: false, fmt: (v, r) => (v ? `<span class="tag src-first">yes · ${int(r.posts_before)} posts in ${int(r.subs_before)} subreddits, ${esc(hrs(r.lead_h))} ahead</span>` : r.posts_before ? `<span class="muted small">${int(r.posts_before)} post${r.posts_before > 1 ? "s" : ""} before</span>` : `<span class="muted small">no</span>`) };
  return `<div class="card src-strip"><p><b>${int(N.headlines_3d)} headlines about ${int(N.names_3d)} names</b> in the last 3 days. ${isNum(N["minor_%"]) ? `${fx(N["minor_%"], 0)}% are roundups, analyst notes or movers lists rather than stories.` : ""} The crowd was talking before the first headline for <b>${int(N.crowd_first_n)}</b> of ${int(N.names_with_story)} names with a real story.</p>
      <p class="muted small">What we pull: Alpaca's free feed (headline, publisher, time to the minute and a short summary; no article bodies). Publishers: ${(N.publishers || []).map((p) => `${esc(p.source)} ${fx(p.share, 0)}%`).join(", ")}. News is the responsive side: it's here so we can see who got there first.</p></div>
    <div class="card flush"><h2>The crowd got there first</h2><p class="sub">Names in the news where Reddit had 3 or more posts in 2 or more subreddits in the 5 days before the first headline (first in the ${int(N.first_lookback_days || 0)} days of news on file)</p>
      ${table([{ k: "ticker", label: "Ticker", fmt: tkCell }, lead, { k: "headline", label: "First headline", sort: false, fmt: (v, r) => `<div class="clip small" data-tip="${esc(esc(v))}">${esc(v)}</div><div class="muted small">${esc(when(r.first_headline))}</div>` }], N.crowd_first, { empty: "For every name in the news, the headline came before the crowd talk." })}</div>
    <div class="card flush"><h2>Most covered</h2><p class="sub">Most headlines in the last 3 days, and whether the crowd was ahead</p>
      ${table([{ k: "ticker", label: "Ticker", fmt: tkCell }, { k: "headlines_3d", label: "Headlines", n: true, fmt: int }, lead, { k: "headline", label: "First headline", sort: false, fmt: (v) => `<div class="clip small" data-tip="${esc(esc(v))}">${esc(v)}</div>` }], N.most_covered)}</div>`;
}
function pageSources(root) {
  const S = DATA.sources || {};
  const parts = location.hash.slice(1).split("/");
  const src = SRC_TABS.some(([k]) => k === parts[1]) ? parts[1] : "reddit";
  const R = S.reddit || {};
  const count = { reddit: (R.subs || []).length ? `${(R.subs || []).length} subreddits` : "", stocktwits: S.stocktwits?.as_of ? `${int(S.stocktwits.authors_3d)} people` : "", bluesky: S.bluesky?.as_of ? `${int(S.bluesky.authors_3d)} people` : "", news: S.news?.as_of ? `${int(S.news.headlines_3d)} headlines` : "" };
  root.classList.add("src");
  const body = src === "reddit" ? srcReddit(R, parts[2]) : src === "stocktwits" ? srcStocktwits(S.stocktwits) : src === "bluesky" ? srcBluesky(S.bluesky) : srcNews(S.news, R.subs);
  root.innerHTML = head("Sources", "Each input on its own: where it comes from, what it's saying, and what is building before the news.") + `
    <p class="src-std"><b>Standard</b> Preventative, not responsive. A headline is the market reacting; we look for the talk that builds before it. Each name says whether the crowd got there before the news or after.</p>
    <nav class="seg src-tabs" aria-label="Source">${SRC_TABS.map(([k, l]) => `<a href="#sources/${k}" class="${k === src ? "on" : ""}"${k === src ? ' aria-current="page"' : ""}>${l}${count[k] ? `<span class="muted small"> · ${esc(count[k])}</span>` : ""}</a>`).join("")}</nav>
    ${body}
    <p class="ref">Display only: nothing on this page feeds the model or the paper book. The rules are fixed by hand for reading, not fitted to returns; ideas worth testing wait for the end of the locked test period (June 2027).${S.reused ? " Built by the last nightly run." : ""}${S.archive_missing ? " The social archive isn't in this rebuild, so it returns with the next nightly run." : ""}</p>`;
  const pick = (key) => {
    const s = (R.subs || []).find((x) => x.key === key);
    if (!s) return;
    root.querySelectorAll(".src-row").forEach((tr) => { const on = tr.dataset.sub === key; tr.classList.toggle("on", on); if (on) tr.setAttribute("aria-current", "true"); else tr.removeAttribute("aria-current"); });
    $("#src-detail").innerHTML = srcSubDetail(s, R);
    history.replaceState(null, "", `#sources/reddit/${key}`);
    if (innerWidth <= 980) $("#src-detail").scrollIntoView({ block: "start", behavior: REDUCED.matches ? "auto" : "smooth" });
  };
  root.addEventListener("click", (e) => { const tr = e.target.closest(".src-row"); if (tr) pick(tr.dataset.sub); });
  root.addEventListener("keydown", (e) => {
    const tr = e.target.closest(".src-row");
    if (!tr) return;
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(tr.dataset.sub); }
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); const n = e.key === "ArrowDown" ? tr.nextElementSibling : tr.previousElementSibling; if (n) { n.focus(); pick(n.dataset.sub); } }
  });
  return null;
}

// ---------------------------------------------------------------- Graph
const LAYERS = [
  { id: "corr", name: "Move together", color: "--s1", info: "6-month co-movement after removing SPY" },
  { id: "supply", name: "Supply chain", color: "--s2", info: "customer / supplier named in a 10-K" },
  { id: "people", name: "Shared directors", color: "--s3", info: "same director or officer (SEC Forms 3/4/5)" },
  { id: "competitor", name: "Competitors", color: "--s5", info: "named as a competitor in a 10-K" },
  { id: "mention", name: "10-K mentions", color: "--s7", info: "other company named in a 10-K" },
];
function pageGraph(root) {
  const G = DATA.graph || {};
  const nodes = (G.nodes || []).map((n) => ({ ...n }));
  if (!nodes.length) { root.innerHTML = head("Stock graph", "") + `<div class="card"><div class="empty">The relationship graph hasn't been exported yet.</div></div>`; return; }
  const byT = new Map(nodes.map((n) => [n.ticker, n]));
  const edges = (G.edges || []).filter((e) => byT.has(e.a) && byT.has(e.b)).map((e) => ({ ...e, A: byT.get(e.a), B: byT.get(e.b) }));
  const present = new Set(edges.map((e) => e.layer));
  const layers = LAYERS.filter((l) => present.has(l.id));
  const on = new Set(layers.map((l) => l.id).filter((id) => id !== "mention"));
  const hasHold = nodes.some((n) => isNum(n["held_%"]));
  let holdMode = hasHold && location.hash.split("/")[1] === "holdings";
  const sectors = [...new Set(nodes.map((n) => n.sector || "Other"))].sort();
  nodes.forEach((n) => { n.nb = []; });
  edges.forEach((e) => { e.A.nb.push(e); e.B.nb.push(e); });

  root.innerHTML = head("Stock graph", `${int(nodes.length)} companies grouped by sector and sub-industry, linked by how they relate. Color = last 5 days vs SPY, size = Reddit mentions. Drag to pan, scroll to zoom, click a company.`) + `
    <div class="graph-shell">
      <div class="card graph-card">
        <div class="graph-tools">
          <input class="search" id="gq" placeholder="Find ticker" list="gtk" aria-label="Find ticker"><datalist id="gtk">${nodes.map((n) => `<option value="${esc(n.ticker)}">${esc(n.name || "")}</option>`).join("")}</datalist>
          <select class="select" id="gs" aria-label="Sector"><option value="">All sectors</option>${sectors.map((s) => `<option>${esc(s)}</option>`).join("")}</select>
          ${hasHold ? `<button class="chip ${holdMode ? "on" : ""}" id="ghold" aria-pressed="${holdMode}" title="Highlight what you own, sized by weight"><i style="background:${cssVar("--ink")};height:8px;width:8px;border-radius:50%"></i>My holdings</button>` : ""}
          ${layers.map((l) => `<button class="chip ${on.has(l.id) ? "on" : ""}" data-layer="${l.id}" title="${esc(l.info)}" aria-pressed="${on.has(l.id)}"><i style="background:${cssVar(l.color)}"></i>${esc(l.name)}</button>`).join("")}
        </div>
        <canvas id="graph-canvas" aria-label="Stock relationship graph"></canvas>
        <div class="graph-legend"><div>5 days vs SPY</div><div class="div-ramp"></div><div class="div-ramp-l"><span>−6%</span><span>0</span><span>+6%</span></div></div>
        <div class="zoom-btns"><button id="zi" aria-label="Zoom in">+</button><button id="zo" aria-label="Zoom out">−</button><button id="zr" aria-label="Reset view">⟲</button></div>
      </div>
      <div class="card" id="gpanel"></div>
    </div>`;

  // ---- layout: sectors on a ring, sub-industries around their sector, a force pass to settle overlaps
  const N = nodes.length, R = Math.max(170, Math.sqrt(N) * 19);
  const secAnchor = {};
  sectors.forEach((s, i) => { const a = (i / sectors.length) * Math.PI * 2 - Math.PI / 2; secAnchor[s] = { x: Math.cos(a) * R, y: Math.sin(a) * R }; });
  const subs = {};
  nodes.forEach((n) => { const s = n.sector || "Other"; (subs[s] = subs[s] || new Set()).add(n.sub_industry || "Other"); });
  const subAnchor = {};
  Object.entries(subs).forEach(([s, set]) => {
    const list = [...set].sort(), r = 22 + Math.sqrt(list.length) * 26;
    list.forEach((u, i) => { const a = (i / list.length) * Math.PI * 2; subAnchor[s + "|" + u] = { x: secAnchor[s].x + Math.cos(a) * (list.length > 1 ? r : 0), y: secAnchor[s].y + Math.sin(a) * (list.length > 1 ? r : 0) }; });
  });
  let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  nodes.forEach((n) => {
    const a = subAnchor[(n.sector || "Other") + "|" + (n.sub_industry || "Other")];
    n.ax = a.x; n.ay = a.y; n.x = a.x + (rnd() - 0.5) * 30; n.y = a.y + (rnd() - 0.5) * 30; n.vx = 0; n.vy = 0;
    n.r0 = 3 + Math.min(11, Math.sqrt(n.mentions_7d || 0) * 0.55);
    n.rh = isNum(n["held_%"]) ? 4 + Math.min(14, Math.sqrt(n["held_%"]) * 3.2) : 3;
    n.r = holdMode ? n.rh : n.r0;
  });
  let alpha = 1;
  function tick() {
    const cell = 30, grid = new Map();
    nodes.forEach((n) => { const k = Math.floor(n.x / cell) + "," + Math.floor(n.y / cell); (grid.get(k) || grid.set(k, []).get(k)).push(n); });
    nodes.forEach((n) => {
      const gx = Math.floor(n.x / cell), gy = Math.floor(n.y / cell);
      for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) {
        const g = grid.get(gx + i + "," + (gy + j)); if (!g) continue;
        for (const m of g) { if (m === n) continue; let dx = n.x - m.x, dy = n.y - m.y, d2 = dx * dx + dy * dy; const min = n.r + m.r + 3; if (d2 < min * min * 4) { const d = Math.sqrt(d2) || 0.01; const f = (min * 2 - d) / d * 0.06 * alpha; n.vx += dx * f; n.vy += dy * f; } }
      }
      n.vx += (n.ax - n.x) * 0.012 * alpha; n.vy += (n.ay - n.y) * 0.012 * alpha;
    });
    edges.forEach((e) => { if (e.layer !== "corr" && e.layer !== "supply") return; const dx = e.B.x - e.A.x, dy = e.B.y - e.A.y; e.A.vx += dx * 0.0008 * alpha; e.A.vy += dy * 0.0008 * alpha; e.B.vx -= dx * 0.0008 * alpha; e.B.vy -= dy * 0.0008 * alpha; });
    nodes.forEach((n) => { n.vx *= 0.6; n.vy *= 0.6; n.x += n.vx; n.y += n.vy; });
    alpha *= 0.985;
  }

  // ---- drawing
  const cv = $("#graph-canvas"), ctx = cv.getContext("2d");
  let W = 0, H = 0, dpr = 1, view = { k: 1, x: 0, y: 0 }, hover = null, selected = null, sectorSel = "";
  const C = { pos: hexRgb(cssVar("--pos")), neg: hexRgb(cssVar("--neg")), mid: hexRgb(cssVar("--mid")) };
  const colorOf = (v) => { if (!isNum(v)) return cssVar("--neutral"); const t = Math.max(-1, Math.min(1, v / 6)); const to = t > 0 ? C.pos : C.neg, a = Math.abs(t); return `rgb(${C.mid.map((c, i) => Math.round(c + (to[i] - c) * a)).join(",")})`; };
  const layerColor = Object.fromEntries(LAYERS.map((l) => [l.id, cssVar(l.color)]));
  const ink = cssVar("--ink"), ink2 = cssVar("--ink-2"), surface = cssVar("--surface");
  function fit() {
    const xs = nodes.map((n) => n.x), ys = nodes.map((n) => n.y);
    const minX = Math.min(...xs) - 40, maxX = Math.max(...xs) + 40, minY = Math.min(...ys) - 40, maxY = Math.max(...ys) + 40;
    view.k = Math.min(W / (maxX - minX), H / (maxY - minY));
    view.x = W / 2 - ((minX + maxX) / 2) * view.k; view.y = H / 2 - ((minY + maxY) / 2) * view.k;
  }
  function resize() { const r = cv.getBoundingClientRect(); dpr = devicePixelRatio || 1; W = r.width; H = r.height; cv.width = W * dpr; cv.height = H * dpr; }
  function draw() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.save(); ctx.translate(view.x, view.y); ctx.scale(view.k, view.k);
    const focus = selected || hover;
    const focusSet = focus ? new Set([focus, ...focus.nb.filter((e) => on.has(e.layer)).map((e) => (e.A === focus ? e.B : e.A))]) : null;
    const dimNode = (n) => (sectorSel && (n.sector || "Other") !== sectorSel) || (focusSet && !focusSet.has(n)) || (holdMode && !focusSet && !isNum(n["held_%"]));
    ctx.lineWidth = 1 / view.k;
    for (const e of edges) {
      if (!on.has(e.layer)) continue;
      const lit = focus && (e.A === focus || e.B === focus);
      if (focus && !lit) continue;
      if (!focus && sectorSel && (e.A.sector !== sectorSel && e.B.sector !== sectorSel)) continue;
      if (!focus && holdMode && !isNum(e.A["held_%"]) && !isNum(e.B["held_%"])) continue;
      ctx.globalAlpha = lit ? 0.9 : 0.22;
      ctx.strokeStyle = layerColor[e.layer]; ctx.lineWidth = (lit ? 1.8 : 1) / view.k;
      ctx.beginPath(); ctx.moveTo(e.A.x, e.A.y); ctx.lineTo(e.B.x, e.B.y); ctx.stroke();
    }
    const grow = Math.max(1, Math.pow(1.1 / view.k, 0.7));   // keep small nodes visible when zoomed out
    for (const n of nodes) {
      ctx.globalAlpha = dimNode(n) ? 0.16 : 1;
      ctx.beginPath(); ctx.arc(n.x, n.y, n.r * grow, 0, Math.PI * 2);
      ctx.fillStyle = colorOf(n["ret_5d_vs_spy_%"]); ctx.fill();
      const ring = n.pick || n === focus || (holdMode && isNum(n["held_%"]));
      ctx.lineWidth = (ring ? 2.5 : 1) / view.k; ctx.strokeStyle = ring ? ink : surface; ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    const fs = 11 / view.k;
    for (const n of nodes) {
      const show = (focusSet && focusSet.has(n)) || (view.k > 1.6 && !dimNode(n)) || (n.r > 8 && view.k > 0.7 && !dimNode(n)) || (holdMode && !focusSet && isNum(n["held_%"]) && n["held_%"] >= 1.5);
      if (!show) continue;
      ctx.font = `${n === focus ? 700 : 600} ${fs}px ${getComputedStyle(document.body).fontFamily}`;
      ctx.lineWidth = 3 / view.k; ctx.strokeStyle = surface; ctx.strokeText(n.ticker, n.x, n.y - n.r * grow - fs * 0.8);
      ctx.fillStyle = ink; ctx.fillText(n.ticker, n.x, n.y - n.r * grow - fs * 0.8);
    }
    ctx.restore();
    // sector labels at their cluster centers (screen space, so they stay readable)
    ctx.font = `600 12px ${getComputedStyle(document.body).fontFamily}`; ctx.textAlign = "center";
    sectors.forEach((s) => {
      const m = nodes.filter((n) => (n.sector || "Other") === s);
      const cx = m.reduce((a, n) => a + n.x, 0) / m.length, top = Math.min(...m.map((n) => n.y)) - 18;
      const sx = cx * view.k + view.x, sy = top * view.k + view.y;
      ctx.globalAlpha = sectorSel && sectorSel !== s ? 0.3 : 0.95;
      ctx.lineWidth = 4; ctx.strokeStyle = surface; ctx.strokeText(s, sx, sy); ctx.fillStyle = ink2; ctx.fillText(s, sx, sy);
    });
    ctx.globalAlpha = 1;
  }
  let raf = 0, iter = 0;
  function animate() { for (let i = 0; i < 6; i++) tick(); iter += 6; if (iter < 36) fit(); draw(); if (alpha > 0.02 && iter < 420) raf = requestAnimationFrame(animate); }
  resize(); animate();

  // ---- interaction
  const toWorld = (cx, cy) => ({ x: (cx - view.x) / view.k, y: (cy - view.y) / view.k });
  const pickNode = (cx, cy) => { const p = toWorld(cx, cy); let best = null, bd = Infinity; for (const n of nodes) { const d = Math.hypot(n.x - p.x, n.y - p.y); if (d < Math.max(n.r + 3, 6 / view.k) && d < bd) { bd = d; best = n; } } return best; };
  let drag = null, moved = false;
  cv.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y }; moved = false; cv.setPointerCapture(e.pointerId); cv.classList.add("drag"); });
  cv.addEventListener("pointermove", (e) => {
    const r = cv.getBoundingClientRect();
    if (drag) { const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 3) moved = true; view.x = drag.vx + dx; view.y = drag.vy + dy; draw(); return; }
    const n = pickNode(e.clientX - r.left, e.clientY - r.top);
    if (n !== hover) { hover = n; draw(); }
    if (n) showTip(`<div class="t">${esc(n.sector || "")} › ${esc(n.sub_industry || "")}</div><b>${esc(n.ticker)}</b> ${esc(n.name || "")}<div class="r"><span>5 days vs SPY</span><b>${sgn(n["ret_5d_vs_spy_%"])}</b></div><div class="r"><span>Reddit mentions (7d)</span><b>${int(n.mentions_7d || 0)}</b></div><div class="r"><span>Links shown</span><b>${n.nb.filter((x) => on.has(x.layer)).length}</b></div>`, e.clientX, e.clientY);
    else hideTip();
  });
  cv.addEventListener("pointerup", (e) => {
    cv.classList.remove("drag");
    if (drag && !moved) { const r = cv.getBoundingClientRect(); select(pickNode(e.clientX - r.left, e.clientY - r.top)); }
    drag = null;
  });
  cv.addEventListener("pointerleave", () => { hover = null; hideTip(); draw(); });
  cv.addEventListener("wheel", (e) => { e.preventDefault(); const r = cv.getBoundingClientRect(); zoomAt(e.clientX - r.left, e.clientY - r.top, Math.exp(-e.deltaY * 0.0015)); }, { passive: false });
  function zoomAt(cx, cy, f) { const k = Math.max(0.15, Math.min(8, view.k * f)); view.x = cx - (cx - view.x) * (k / view.k); view.y = cy - (cy - view.y) * (k / view.k); view.k = k; draw(); }
  if (hasHold) $("#ghold").addEventListener("click", (e) => {
    holdMode = !holdMode; e.currentTarget.classList.toggle("on", holdMode); e.currentTarget.setAttribute("aria-pressed", holdMode);
    nodes.forEach((n) => { n.r = holdMode ? n.rh : n.r0; });
    history.replaceState(null, "", holdMode ? "#graph/holdings" : "#graph");
    draw(); panel();
  });
  $("#zi").onclick = () => zoomAt(W / 2, H / 2, 1.4);
  $("#zo").onclick = () => zoomAt(W / 2, H / 2, 1 / 1.4);
  $("#zr").onclick = () => { select(null); sectorSel = ""; $("#gs").value = ""; fit(); draw(); };
  root.querySelectorAll(".chip[data-layer]").forEach((b) => b.addEventListener("click", () => { const id = b.dataset.layer; on.has(id) ? on.delete(id) : on.add(id); b.classList.toggle("on", on.has(id)); b.setAttribute("aria-pressed", on.has(id)); draw(); panel(); }));
  $("#gs").addEventListener("change", (e) => {
    sectorSel = e.target.value; select(null);
    if (sectorSel) { const m = nodes.filter((n) => (n.sector || "Other") === sectorSel); const cx = m.reduce((a, n) => a + n.x, 0) / m.length, cy = m.reduce((a, n) => a + n.y, 0) / m.length; view.k = Math.max(view.k, 1.4); view.x = W / 2 - cx * view.k; view.y = H / 2 - cy * view.k; }
    else fit();
    draw(); panel();
  });
  $("#gq").addEventListener("change", (e) => { const n = byT.get(e.target.value.trim().toUpperCase()); if (n) { select(n, true); } });
  function select(n, center = false) {
    selected = n;
    if (n && center) { view.k = Math.max(view.k, 1.8); view.x = W / 2 - n.x * view.k; view.y = H / 2 - n.y * view.k; }
    draw(); panel();
  }
  function panel() {
    const p = $("#gpanel");
    if (!selected && holdMode) {
      const H = DATA.holdings || {};
      const max = Math.max(...(H.by_sector || []).map((r) => r["weight_%"] || 0), 1);
      p.innerHTML = `<h2>My holdings</h2><p class="sub">${money(H.total_value)} across ${int(H.n_positions)} positions. Ringed = you own it, size = its weight. Funds aren't on the graph.</p>
        <h2 style="margin-top:8px">Exposure by sector</h2>${(H.by_sector || []).map((r) => `<div style="margin:8px 0" data-tip="${esc(`${r.sector}: ${money(r.value)}, ${int(r.names)} positions${isNum(r["move_5d_vs_spy_%"]) ? `, sector ${sgn(r["move_5d_vs_spy_%"])} vs SPY over 5 days` : ""}`)}"><div style="display:flex;justify-content:space-between;font-size:12.5px"><span>${esc(r.sector)}</span><span class="num">${fx(r["weight_%"], 1)}%</span></div><div class="bar" style="margin-top:4px"><i style="left:0;width:${(100 * (r["weight_%"] || 0)) / max}%"></i></div></div>`).join("")}
        <h2 style="margin-top:14px">Biggest positions</h2><ul class="nbr-list">${(H.positions || []).filter((x) => !x.is_fund).slice(0, 8).map((x) => `<li data-t="${esc(x.ticker)}"><span class="tkl">${logo(x.ticker)}<span class="tk">${esc(x.ticker)}</span> ${x.alerts ? pill("WARN", x.alerts + " heads-up") : ""}</span><span class="num">${fx(x["weight_%"], 1)}%</span></li>`).join("")}</ul>`;
    } else if (!selected) {
      const inSec = sectorSel ? nodes.filter((n) => (n.sector || "Other") === sectorSel) : nodes;
      const movers = [...inSec].filter((n) => isNum(n["ret_5d_vs_spy_%"])).sort((a, b) => b["ret_5d_vs_spy_%"] - a["ret_5d_vs_spy_%"]);
      const loud = [...inSec].filter((n) => n.mentions_7d).sort((a, b) => b.mentions_7d - a.mentions_7d).slice(0, 6);
      p.innerHTML = `<h2>${esc(sectorSel || "All sectors")}</h2><p class="sub">${int(inSec.length)} companies · ${layers.filter((l) => on.has(l.id)).map((l) => l.name.toLowerCase()).join(", ") || "no links shown"}</p>
        <h2 style="margin-top:8px">Leading SPY (5 days)</h2><ul class="nbr-list">${movers.slice(0, 5).map((n) => `<li data-t="${esc(n.ticker)}"><span class="tk">${esc(n.ticker)}</span><span class="num up">${sgn(n["ret_5d_vs_spy_%"])}</span></li>`).join("") || `<li class="muted">No price data</li>`}</ul>
        <h2 style="margin-top:14px">Lagging SPY</h2><ul class="nbr-list">${movers.slice(-5).reverse().map((n) => `<li data-t="${esc(n.ticker)}"><span class="tk">${esc(n.ticker)}</span><span class="num down">${sgn(n["ret_5d_vs_spy_%"])}</span></li>`).join("")}</ul>
        ${loud.length ? `<h2 style="margin-top:14px">Loudest on Reddit</h2><ul class="nbr-list">${loud.map((n) => `<li data-t="${esc(n.ticker)}"><span class="tk">${esc(n.ticker)}</span><span class="num">${int(n.mentions_7d)}</span></li>`).join("")}</ul>` : ""}
        <p class="note">Graph as of ${esc(shortDate(G.as_of))}. Links: ${(G.layers || []).map((l) => `${esc(l.layer)} ${int(l.links)}`).join(", ") || "none"}.</p>`;
    } else {
      const n = selected;
      const groups = layers.filter((l) => on.has(l.id)).map((l) => ({ l, list: n.nb.filter((e) => e.layer === l.id).map((e) => ({ o: e.A === n ? e.B : e.A, w: e.w })).sort((a, b) => (b.w || 0) - (a.w || 0)) })).filter((g) => g.list.length);
      p.innerHTML = `<div class="card-head"><div><h2 class="tkl" style="font-size:18px">${logo(n.ticker, 28)}<span class="tk">${esc(n.ticker)}</span></h2><p class="sub">${esc(n.name || "")}</p></div><button class="icon-btn" id="gx" aria-label="Close">✕</button></div>
        <dl class="kv">${isNum(n["held_%"]) ? `<dt>You own</dt><dd>${fx(n["held_%"], 1)}% of your holdings</dd>` : ""}<dt>Sector</dt><dd>${esc(n.sector || "–")}</dd><dt>Sub-industry</dt><dd>${esc(n.sub_industry || "–")}</dd><dt>5 days vs SPY</dt><dd class="${tone(n["ret_5d_vs_spy_%"])}">${sgn(n["ret_5d_vs_spy_%"])}</dd><dt>Reddit mentions (7d)</dt><dd>${int(n.mentions_7d || 0)}</dd><dt>Model pick tonight</dt><dd>${n.pick ? pill("pick", "yes") : "no"}</dd></dl>
        ${groups.map((g) => `<h2 style="margin-top:16px;display:flex;align-items:center;gap:8px"><i style="width:14px;height:2px;background:${cssVar(g.l.color)};display:inline-block"></i>${esc(g.l.name)}</h2><ul class="nbr-list">${g.list.slice(0, 8).map((x) => `<li data-t="${esc(x.o.ticker)}"><span><span class="tk">${esc(x.o.ticker)}</span> <span class="muted small">${esc((x.o.name || "").slice(0, 26))}</span></span><span class="num small ${tone(x.o["ret_5d_vs_spy_%"])}">${sgn(x.o["ret_5d_vs_spy_%"], 1)}</span></li>`).join("")}</ul>`).join("") || `<p class="note">No links on the layers shown.</p>`}`;
      $("#gx").onclick = () => select(null);
    }
    p.querySelectorAll("li[data-t]").forEach((li) => li.addEventListener("click", () => select(byT.get(li.dataset.t), true)));
  }
  panel();
  const onResize = () => { resize(); draw(); };
  addEventListener("resize", onResize);
  return () => { cancelAnimationFrame(raf); removeEventListener("resize", onResize); };
}
// ---------------------------------------------------------------- Holdings
const ALERT_NAME = { concentration: "concentration", reddit_spike: "Reddit spike", viral_peak: "viral peak", news_burst: "news burst", big_move: "big move", sector_swing: "sector swing", earnings_soon: "earnings soon" };
function pageHoldings(root) {
  const H = DATA.holdings || {};
  if (!H.positions) {
    root.innerHTML = head("Portfolio", "Your own long-term positions: watch only, nothing here trades.") + `<div class="card"><div class="empty">No holdings loaded. Paste your Fidelity "Portfolio Positions" CSV into the HOLDINGS_CSV Actions secret (see dashboard/README.md), then run the dashboard workflow.</div></div>` + cryptoCard(H.crypto);
    return;
  }
  const pos = H.positions, alerts = H.alerts || [], secs = H.by_sector || [];
  const top = secs[0] || {};
  const max = Math.max(...secs.map((r) => r["weight_%"] || 0), 1);
  const stocksOnly = pos.filter((p) => !p.is_fund);
  root.innerHTML = head("Portfolio", "Your long-term positions, watch only. What you're exposed to, and heads-ups when one of your names gets loud or moves hard.", `<a class="chip on" href="#graph/holdings" style="text-decoration:none">See them on the graph →</a>`) + `
    <div class="grid g4">
      ${statTile("Total value", cnt(H.total_value, "money"), `${int(H.n_positions)} positions · ${int(stocksOnly.length)} stocks`)}
      ${statTile("Biggest sector", esc(top.sector || "–"), isNum(top["weight_%"]) ? `${fx(top["weight_%"], 1)}% of the total` : "")}
      ${(() => { const top = (H.by_name || []).length ? H.by_name.slice(0, 2) : stocksOnly.slice(0, 2); return statTile("Top 2 names", esc(top.map((p) => p.ticker).join(" + ")), `${fx(top.reduce((a, p) => a + (p["weight_%"] || 0), 0), 1)}% of the total${(H.by_name || []).length ? ", funds included" : ""}`); })()}
      ${statTile("Heads-ups tonight", int(alerts.length), alerts.length ? esc([...new Set(alerts.map((a) => (a.ticker === "ACCOUNT" ? "concentration" : a.ticker)))].slice(0, 5).join(", ")) : "nothing unusual")}
    </div>
    <div class="card flush" style="margin-top:16px"><h2>Positions</h2><p class="sub">All accounts combined. Click a column to sort.</p>
      ${table([{ k: "ticker", label: "Ticker", fmt: (v, r) => `<a href="#graph/holdings" class="tkl" style="text-decoration:none">${logo(v)}<span class="tk">${esc(v)}</span></a>` }, { k: "description", label: "Name", fmt: (v) => `<span class="small muted clip" style="display:inline-block;max-width:240px">${esc(v)}</span>` }, { k: "sector", label: "Sector", cls: "small" }, { k: "value", label: "Value", n: true, fmt: (v) => money(v) }, { k: "weight_%", label: "Weight", n: true, fmt: (v) => fx(v, 1) + "%" }, { k: "gain_%", label: "Gain", n: true, fmt: (v) => `<span class="${tone(v)}">${sgn(v, 0)}</span>` }, { k: "ret_5d_vs_spy_%", label: "5d vs SPY", n: true, fmt: (v) => `<span class="${tone(v)}">${sgn(v, 1)}</span>` }, { k: "alerts", label: "", fmt: (v) => (v ? pill("WARN", String(v)) : "") }], pos)}
    </div>
    ${coachPlanCard()}
    <div class="grid g21" style="margin-top:16px">
      <div class="card flush"><h2>Heads-ups</h2><p class="sub">Loud crowd, viral peaks, big moves vs SPY, sector swings, earnings this week.${coachOk() ? ` What to do about each is in the <a class="more" href="#coach">coach</a>.` : " Info only."}</p>
        ${table([{ k: "ticker", label: "Ticker", fmt: (v) => (v === "ACCOUNT" ? `<span class="muted">account</span>` : tkCell(v)) }, { k: "kind", label: "What", fmt: (v, r) => pill(r.level, ALERT_NAME[v] || v) }, { k: "detail", label: "Detail", cls: "small muted" }], alerts, { empty: "Nothing unusual on your names tonight." })}
      </div>
      <div class="card"><h2>Exposure by sector</h2><p class="sub">Share of everything you own, with your funds looked through${isNum(H["concentration_limit_%"]) ? ` · heads-up above ${fx(H["concentration_limit_%"], 0)}%` : ""}</p>
        <div class="legend"><span><i style="background:${cssVar("--s1")}"></i>direct</span><span><i style="background:${cssVar("--s1")};opacity:.4"></i>through funds</span></div>
        ${secs.map((r) => { const d = r.direct ?? r.value, v = r.via_funds ?? 0, scale = (x) => (100 * (100 * x / (H.total_value || 1))) / max; return `<div style="margin:10px 0" data-tip="${esc(`${r.sector}: ${money(r.value)}<br>direct ${money(d)}, through funds ${money(v)}${isNum(r["move_5d_vs_spy_%"]) ? `<br>sector ${sgn(r["move_5d_vs_spy_%"])} vs SPY, 5 days` : ""}`)}"><div style="display:flex;justify-content:space-between;font-size:13px"><span>${esc(r.sector)}</span><span class="num">${fx(r["weight_%"], 1)}% <span class="muted small">${money(r.value)}</span></span></div><div class="bar" style="margin-top:5px"><i style="left:0;width:${scale(d)}%"></i><i style="left:calc(${scale(d)}% + 2px);width:${scale(v)}%;opacity:.4"></i></div></div>`; }).join("")}
        ${(H.funds_not_looked_through || []).length ? `<p class="note">No breakdown for ${esc(H.funds_not_looked_through.join(", "))}, so they count as "${esc("other funds")}".</p>` : ""}
        ${(H.by_sub_industry || []).length ? `<h2 style="margin-top:18px">Biggest themes</h2><p class="sub">Sub-industries, including the top holdings of your funds</p><div class="list-rows">${H.by_sub_industry.slice(0, 6).map((r) => `<div class="row"><span class="small">${esc(r.sub_industry)}</span><span class="num">${fx(r["weight_%"], 1)}%</span></div>`).join("")}</div>` : ""}
      </div>
    </div>
    <div class="grid g2" style="margin-top:16px">
      <div class="card flush"><h2>Biggest exposures, funds included</h2><p class="sub">What you own directly plus what your funds hold of it (their top holdings)</p>
        ${table([{ k: "ticker", label: "Ticker", fmt: tkCell }, { k: "name", label: "Name", fmt: (v) => `<span class="small muted clip" style="display:inline-block;max-width:180px">${esc(v || "")}</span>` }, { k: "direct", label: "Direct", n: true, fmt: (v) => money(v) }, { k: "via_funds", label: "Via funds", n: true, fmt: (v) => money(v) }, { k: "weight_%", label: "Total", n: true, fmt: (v) => fx(v, 1) + "%" }], (H.by_name || []).slice(0, 15), { empty: "No look-through yet." })}
      </div>
      ${cryptoCard(H.crypto, true)}
    </div>
`;
  root.querySelector("#coach-open-2")?.addEventListener("click", () => coachOpen());
}

function cryptoCard(c, flush = false) {
  if (!c) return flush ? `<div class="card"><h2>Crypto (Coinbase)</h2><p class="sub">Watch only</p><div class="empty">Not connected. Add a View-only Coinbase key (dashboard/README.md).</div></div>` : "";
  if (c.error) return `<div class="card" style="margin-top:16px"><h2>Crypto (Coinbase)</h2><p class="sub">Watch only</p><div class="empty">${esc(c.error)}</div></div>`;
  return `<div class="card flush"${flush ? "" : ` style="margin-top:16px"`}><div class="card-head"><div><h2>Crypto (Coinbase)</h2><p class="sub">Watch only: balances from a View-only key. Not part of the signals or the paper book.</p></div><div style="padding-right:20px;text-align:right"><div class="num" style="font-size:20px;font-weight:600">${money(c.total_value)}</div><div class="small ${tone(c.unrealized_pnl)}">${isNum(c.unrealized_pnl) ? (c.unrealized_pnl < 0 ? "−" : "+") + money(Math.abs(c.unrealized_pnl)) : ""} ${isNum(c["pnl_%"]) ? `(${sgn(c["pnl_%"], 1)})` : ""}</div></div></div>
    ${table([{ k: "asset", label: "Asset", fmt: tkCell }, { k: "amount", label: "Amount", n: true, fmt: (v) => (isNum(v) ? (+v).toLocaleString(undefined, { maximumFractionDigits: 6 }) : "–") }, { k: "value", label: "Value", n: true, fmt: (v) => money(v) }, { k: "cost_basis", label: "Cost", n: true, fmt: (v, r) => (r.is_cash ? "–" : money(v)) }, { k: "pnl_%", label: "P&L", n: true, fmt: (v) => `<span class="${tone(v)}">${sgn(v, 1)}</span>` }], c.positions, { empty: "No balances." })}</div>`;
}

function hexRgb(h) { h = h.replace("#", ""); if (h.length === 3) h = h.split("").map((c) => c + c).join(""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16) || 0); }

boot();
