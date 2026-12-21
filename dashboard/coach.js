/* Coach: a side panel that turns the Portfolio heads-ups into suggestions, with a plan set before a move happens.
   Data: DATA.holdings.coach, built nightly by backend/src/n_dashboard/coach.py and shipped inside the encrypted
   summary (holdings are private). Rules, not a model: every sentence comes from fixed thresholds on real numbers.
   The panel is not a modal: the page stays usable behind it, Esc closes it, and it never trades anything.
   Uses app.js helpers (esc, logo, ICON, WORD, $, isNum, fx, money0, shortDate); called only after app.js loaded. */

const COACH = { open: false, opened: null, log: [], from: null };
const coachData = () => DATA?.holdings?.coach || null;
const coachOk = () => { const c = coachData(); return !!(c && !c.error && (c.items || c.plan)); };

function coachInit() {
  const btn = $("#coach-btn");
  if (!btn) return;
  btn.hidden = !coachOk();
  const c = coachData();
  const nWarn = coachOk() ? (c.items || []).filter((i) => i.tone === "warn").length : 0;
  btn.querySelector(".n").textContent = nWarn ? String(nWarn) : "";
  btn.setAttribute("aria-label", nWarn ? `Open the coach, ${nWarn} worth a decision` : "Open the coach");
  btn.addEventListener("click", () => (COACH.open ? coachClose() : coachOpen()));
  addEventListener("keydown", (e) => { if (e.key === "Escape" && COACH.open) coachClose(); });
}

function coachOpen(itemId = null) {
  if (!coachOk()) return;
  const el = $("#coach");
  if (!COACH.open) COACH.from = document.activeElement;   // focus goes back here on close (the panel never traps it)
  COACH.open = true;
  COACH.opened = itemId || COACH.opened;
  el.hidden = false;
  coachRender();
  requestAnimationFrame(() => el.classList.add("on"));
  $("#coach-btn")?.setAttribute("aria-expanded", "true");
  const focus = itemId ? el.querySelector(`[data-id="${CSS.escape(itemId)}"] summary`) : el.querySelector("h2");
  focus?.focus({ preventScroll: false });
  if (itemId) el.querySelector(`[data-id="${CSS.escape(itemId)}"]`)?.scrollIntoView({ block: "nearest" });
}

function coachClose() {
  const el = $("#coach");
  COACH.open = false;
  el.classList.remove("on");
  $("#coach-btn")?.setAttribute("aria-expanded", "false");
  setTimeout(() => { if (!COACH.open) el.hidden = true; }, REDUCED.matches ? 0 : 200);
  const back = COACH.from && document.contains(COACH.from) && COACH.from !== document.body ? COACH.from : $("#coach-btn");
  back?.focus();
  COACH.from = null;
}

function coachOption(o) {
  return `<li class="${o.default ? "dflt" : ""}">
    <div class="opt-h"><b>${esc(o.label)}</b>${o.default ? `<span class="tag">suggested</span>` : ""}</div>
    <p>${esc(o.what)}</p>
    <dl><dt>Good</dt><dd>${esc(o.upside)}</dd><dt>Cost</dt><dd>${esc(o.downside)}</dd></dl>
  </li>`;
}

function coachItem(it) {
  const who = it.ticker === "ACCOUNT" ? "" : `<span class="tkl">${logo(it.ticker, 18)}</span>`;
  return `<details class="c-item" data-id="${esc(it.id)}"${COACH.opened === it.id ? " open" : ""}>
    <summary><span class="ic ${it.tone}" title="${WORD[it.tone] || ""}">${ICON[it.tone] || ICON.info}<span class="sr">${WORD[it.tone] || ""}</span></span>
      <span class="c-t">${who}<span><b>${esc(it.title)}</b><span class="why">Do: ${esc(it.default.toLowerCase())}</span></span></span></summary>
    <div class="c-body">
      <p>${esc(it.means)}</p>
      <h3>Options</h3>
      <ul class="opts">${(it.options || []).map(coachOption).join("")}</ul>
      ${it.nothing_ok ? `<p class="c-note"><b>When doing nothing is right.</b> ${esc(it.nothing_ok)}</p>` : ""}
      ${it.plan ? `<p class="c-note"><b>Set ahead.</b> ${esc(it.plan)}</p>` : ""}
    </div>
  </details>`;
}

function coachRender() {
  const c = coachData(), el = $("#coach");
  const thru = DATA.meta?.prices_through;
  const items = c.items || [];
  const chips = (c.answers || []);
  // general questions first, then one group per stock
  const groups = [];
  chips.forEach((a, i) => { const g = a.ticker === "ACCOUNT" ? "Your account" : a.ticker; let x = groups.find((y) => y[0] === g); if (!x) groups.push(x = [g, []]); x[1].push([a, i]); });
  groups.sort((a, b) => (b[0] === "Your account") - (a[0] === "Your account"));
  el.innerHTML = `
    <div class="c-head">
      <div><h2 tabindex="-1">Coach</h2><p>${thru ? `Prices through the ${esc(shortDate(thru))} close; weights from your last Fidelity export. ` : ""}Suggestions, not orders. Nothing here trades.</p></div>
      <button class="icon-btn" id="coach-x" aria-label="Close the coach" title="Close (Esc)"><svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg></button>
    </div>
    <div class="c-scroll">
      ${c.today ? `<p class="c-today"><b>Today</b>${esc(c.today)}</p>` : ""}
      <p class="c-lead">${esc(c.note || "")}</p>
      ${items.length ? `<div class="c-list">${items.map(coachItem).join("")}</div>` : `<div class="calm"><span class="ic ok">${ICON.ok}</span><span>Nothing needs a decision today.</span></div>`}
      <h3 class="c-sec">Ask</h3>
      <div class="c-log" aria-live="polite">${COACH.log.map(([q, a]) => `<p class="q">${esc(q)}</p><p class="a">${esc(a)}</p>`).join("")}</div>
      <div class="c-chips">${groups.map(([g, list]) => `<div class="c-grp"><span class="lbl">${esc(g)}</span>${list.map(([a, i]) => `<button class="chip" data-a="${i}">${esc(a.q)}</button>`).join("")}</div>`).join("")}</div>
      <p class="note">Answers come from fixed rules on your own numbers: one stock above ${fx(c.rules?.["name_cap_%"], 0)}% of the account is a trim, above ${fx(c.rules?.["name_target_%"], 0)}% stop adding, a sector above ${fx(c.rules?.["sector_cap_%"], 0)}% is concentrated. <a class="more" href="#holdings">Your plan levels →</a></p>
    </div>`;
  $("#coach-x").addEventListener("click", coachClose);
  el.querySelectorAll("details.c-item").forEach((d) => d.addEventListener("toggle", () => { if (d.open) COACH.opened = d.dataset.id; }));
  el.querySelectorAll(".c-chips [data-a]").forEach((b) => b.addEventListener("click", () => {
    const a = chips[+b.dataset.a];
    COACH.log.push([a.q, a.a]);
    if (COACH.log.length > 6) COACH.log.shift();
    const log = el.querySelector(".c-log");
    log.innerHTML = COACH.log.map(([q, x]) => `<p class="q">${esc(q)}</p><p class="a">${esc(x)}</p>`).join("");
    log.lastElementChild?.scrollIntoView({ block: "nearest", behavior: REDUCED.matches ? "auto" : "smooth" });
  }));
}

/* Overview: at most three coach lines in "Needs attention", worst first, each opening its card. */
function coachAttention() {
  if (!coachOk()) return null;
  const items = coachData().items || [];
  if (!items.length) return null;   // nothing from the coach: the raw heads-ups (if any) still show
  const out = items.filter((i) => i.tone === "warn").slice(0, 3).map((i) => ({
    tone: "warn",
    text: i.ticker === "ACCOUNT" ? esc(i.title) : `<span class="tkl">${logo(i.ticker, 18)}</span> ${esc(i.title)}`,
    why: esc(i.do || `Do: ${i.default.toLowerCase()}. ${i.default_why}`), href: `#coach/${encodeURIComponent(i.id)}` }));
  const rest = items.length - out.length;
  if (rest > 0) out.push({ tone: "info", text: `${rest} more on your holdings in the coach`, why: out.length ? "" : esc(coachData().note || ""), href: "#coach" });
  return out;
}

/* Portfolio: your plan, one row per stock. */
const PLAN_TONE = { "at trim line": "warn", "below review line": "warn", "near trim line": "info", "near review line": "info", "in add zone": "info" };
function coachPlanCard() {
  if (!coachOk()) return "";
  const c = coachData(), rows = c.plan || [];
  if (!rows.length) return "";
  const lvl = (v) => (isNum(v) ? money(v) : `<span class="muted">–</span>`);
  return `<div class="card flush" style="margin-top:16px"><div class="sec-h" style="padding:0 20px"><h2>Your plan</h2><button class="chip" id="coach-open-2">Open the coach</button></div>
    <p class="sub">Levels worked out ahead of time, so a move meets a decision already made. Set them once as price alerts in Fidelity.
      ${c.price_error ? `<b>The price file couldn't be read tonight, so there are no levels.</b> ` : ""}<b>Weight</b> is each stock at its latest close with everything else as in your last Fidelity export, so it crosses ${fx(c.rules?.["name_cap_%"], 0)}% exactly at the trim price; <b>Last</b> is the latest close in the nightly price file${c.no_prices?.length ? ` (none here for ${esc(c.no_prices.join(", "))})` : ""}.
      <b>Add below</b> is the 200-day average (only while a stock is under ${fx(c.rules?.["name_target_%"], 0)}% of the account), <b>trim above</b> is where it would reach ${fx(c.rules?.["name_cap_%"], 0)}%, <b>review below</b> is a drop bigger than its normal swings. Not orders.</p>
    ${table([{ k: "ticker", label: "Ticker", fmt: tkCell }, { k: "price", label: "Last", n: true, fmt: (v) => money(v) }, { k: "weight_%", label: "Weight", n: true, fmt: (v) => fx(v, 1) + "%" },
      { k: "add_below", label: "Add below", n: true, fmt: lvl }, { k: "trim_above", label: "Trim above", n: true, fmt: (v, r) => (isNum(v) ? (isNum(r.price) && v > 2 * r.price ? `<span class="small muted" title="${esc(money(v))}">more than 2× away</span>` : money(v)) : r["weight_%"] >= (c.rules?.["name_cap_%"] ?? 20) ? `<span class="small">over now</span>` : lvl(v)) },
      { k: "review_below", label: "Review below", n: true, fmt: lvl }, { k: "status", label: "Where it is", fmt: (v) => (PLAN_TONE[v] ? pill(PLAN_TONE[v] === "warn" ? "WARN" : "NEW", v) : `<span class="small muted">${esc(v || "")}</span>`) }], rows)}
  </div>`;
}
