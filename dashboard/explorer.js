// Cense Pipeline Explorer (System > Pipeline): a pannable, zoomable map of the whole system, drawn from
// dashboard/pipeline.js. Plain SVG + DOM, no library and no build step (see docs/ARCHITECTURE.md, stage 11, for why).
//
// Three layers, kept apart:
//   canvas      stages, nodes and connections (from pipeline.js; never hand-placed here)
//   inspector   what the selected component does, receives, sends, its history and code
//   execution   last night's status per step (DATA.flow), shown as small lights, and Replay: a labeled
//               reconstruction of that run. Nothing moves unless Replay is on.
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const SIZE = { source: [140, 48], feed: [176, 44], processor: [228, 66], storage: [228, 74], gate: [240, 66], output: [304, 62], stage: [340, 60] };
  const ROW_GAP = 104, STAGE_GAP = 132, PAD_TOP = 92, PAD_BOTTOM = 52, PAD_X = 96, GROUP_PAD = 30;
  const KIND = { source: "Source", feed: "Feed", processor: "Processor", storage: "Storage", gate: "Decision gate", output: "Output", stage: "Stage" };
  const ST_WORD = { ok: "ok", warn: "warning", fail: "failed" };
  const LS_COLLAPSED = "scrip_pipe_collapsed", LS_INSPECTOR = "scrip_pipe_inspector";
  const REPO = "https://github.com/KirbysGit/sentimentTrader";
  const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const el = (tag, attrs = {}, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  };
  const slug = (h) => String(h).toLowerCase().replace(/[^\w\- ]+/g, "").trim().replace(/ /g, "-");
  const fmtDay = (iso) => { const d = new Date(iso + "T12:00:00"); return isNaN(d) ? iso : d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" }); };
  const fmtWhen = (iso) => { const d = new Date(iso); return isNaN(d) ? "" : d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }); };

  // ------------------------------------------------------------------ layout (pure: definition + collapsed -> geometry)
  function layout(def, collapsed) {
    const stageOf = Object.fromEntries(def.stages.map((s) => [s.id, s]));
    const all = def.nodes.map((n) => ({ ...n, w: SIZE[n.type][0], h: SIZE[n.type][1] }));
    // the stage width is fixed by every node (collapsed or not) so collapsing never shifts the canvas sideways
    const minX = Math.min(...all.map((n) => n.x - n.w / 2)) - PAD_X;
    const maxX = Math.max(...all.map((n) => n.x + n.w / 2)) + PAD_X;
    const nodes = [], stages = [], groups = [];
    let y = 0;
    for (const s of def.stages) {
      const top = y;
      const members = all.filter((n) => n.stage === s.id);
      y += collapsed.has(s.id) ? 76 : PAD_TOP;
      if (collapsed.has(s.id)) {
        const [w, h] = SIZE.stage;
        nodes.push({ id: "stage:" + s.id, stage: s.id, type: "stage", name: s.name, sub: `${members.length} components`, x: 0, y: y + h / 2, w, h, members: members.map((m) => m.id) });
        y += h;
      } else {
        const rows = [...new Set(members.map((n) => n.row))].sort((a, b) => a - b);
        rows.forEach((r, i) => {
          const inRow = members.filter((n) => n.row === r);
          const gHere = def.groups.filter((g) => g.stage === s.id && inRow.some((n) => n.group === g.id) &&
            !members.some((n) => n.group === g.id && n.row < r));
          if (gHere.length) y += GROUP_PAD;
          const rh = Math.max(...inRow.map((n) => n.h));
          for (const n of inRow) nodes.push({ ...n, y: y + rh / 2 });
          for (const g of gHere) {
            const gm = members.filter((n) => n.group === g.id);
            groups.push({ ...g, x0: Math.min(...gm.map((n) => n.x - n.w / 2)), x1: Math.max(...gm.map((n) => n.x + n.w / 2)), y: y - 16 });
          }
          // rows of feeds inside one framed group sit close together (a list, not a flow)
          const next = rows[i + 1] !== undefined ? members.filter((n) => n.row === rows[i + 1]) : [];
          const tight = next.length && inRow.every((n) => n.type === "feed") && next.every((n) => n.type === "feed" && inRow.some((m) => m.group === n.group));
          y += rh + (i < rows.length - 1 ? (tight ? 18 : ROW_GAP) : 0);
        });
      }
      y += collapsed.has(s.id) ? 32 : PAD_BOTTOM;
      stages.push({ ...s, top, bottom: y, x0: minX, x1: maxX, collapsed: collapsed.has(s.id), count: members.length });
      y += STAGE_GAP;
    }
    // framed groups (sub-maps): a hairline box around the members; a connection may start at the box ("group:<id>")
    const frames = [];
    for (const g of groups) {
      const gd = def.groups.find((x) => x.id === g.id);
      if (!gd?.frame) continue;
      const gm = nodes.filter((n) => n.group === g.id);
      const x0 = g.x0 - 16, x1 = g.x1 + 16, y0 = g.y - 26, y1 = Math.max(...gm.map((n) => n.y + n.h / 2)) + 16;
      g.frame = { x0, x1, y0, y1 };
      frames.push({ id: "group:" + g.id, stage: g.stage, type: "frame", name: g.label, x: (x0 + x1) / 2, y: (y0 + y1) / 2, w: x1 - x0, h: y1 - y0 });
    }
    const byId = Object.fromEntries([...nodes, ...frames].map((n) => [n.id, n]));
    const visible = (id) => {
      if (String(id).startsWith("group:")) { const g = def.groups.find((x) => "group:" + x.id === id); return !g ? null : collapsed.has(g.stage) ? "stage:" + g.stage : byId[id] ? id : null; }
      const n = all.find((m) => m.id === id); return !n ? null : collapsed.has(n.stage) ? "stage:" + n.stage : id;
    };
    const edges = [], seen = {};
    def.edges.forEach(([from, to, carries, kind = "data"], i) => {
      const a = visible(from), b = visible(to);
      if (!a || !b || a === b) return;
      const key = a + ">" + b;
      if (seen[key]) { seen[key].carries.push(carries); seen[key].raw.push(i); return; }
      seen[key] = { id: "e" + edges.length, from: a, to: b, carries: [carries], kind, raw: [i], stage: byId[a].stage };
      edges.push(seen[key]);
    });
    const bounds = { x0: minX, x1: maxX, y0: 0, y1: y - STAGE_GAP };
    route(edges, [...nodes, ...frames], byId, bounds);
    return { nodes, byId, stages, groups, edges, bounds, stageOf, frames };
  }

  // Edge routing: a smooth curve when its path is clear; otherwise an orthogonal path with rounded corners through
  // the first clear vertical lane (target's x, source's x, halfway, then the outer gutters). Feedback edges return
  // up the left side, dashed.
  function route(edges, nodes, byId, bounds) {
    const boxes = nodes.map((n) => ({ id: n.id, x0: n.x - n.w / 2 - 14, x1: n.x + n.w / 2 + 14, y0: n.y - n.h / 2 - 12, y1: n.y + n.h / 2 + 12 }));
    const hits = (pts, skip) => boxes.some((b) => !skip.includes(b.id) && pts.some(([x, y]) => x > b.x0 && x < b.x1 && y > b.y0 && y < b.y1));
    const segPts = (poly) => { const out = []; for (let i = 1; i < poly.length; i++) { const [ax, ay] = poly[i - 1], [bx, by] = poly[i]; const n = Math.max(2, Math.ceil(Math.hypot(bx - ax, by - ay) / 10)); for (let k = 0; k <= n; k++) out.push([ax + (bx - ax) * k / n, ay + (by - ay) * k / n]); } return out; };
    const bez = (p0, p1, p2, p3) => { const out = []; for (let t = 0; t <= 1.0001; t += 1 / 40) { const u = 1 - t; out.push([u * u * u * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t * t * t * p3[0], u * u * u * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t * t * t * p3[1]]); } return out; };
    const lanes = { left: 0, right: 0, mid: {} };
    // a component that feeds three or more below it gets one trunk and a bus in the gap under it (a conveyor),
    // instead of a fan of crossing curves
    const fan = {};
    for (const e of edges) if (e.kind !== "feedback" && byId[e.to].y - byId[e.from].y > 4) fan[e.from] = (fan[e.from] || 0) + 1;
    for (const e of edges) {
      const a = byId[e.from], b = byId[e.to];
      const skip = [a.id, b.id];
      if (e.kind === "feedback") {
        const sx = a.x - a.w / 2, tx = b.x - b.w / 2;
        const gx = Math.min(sx, tx) - 64 - 10 * lanes.left++;
        const poly = [[sx, a.y], [gx, a.y], [gx, b.y], [tx, b.y]];
        e.d = rounded(poly, 22); e.poly = poly; e.end = [tx, b.y]; e.dir = "right"; e.label = [gx, (a.y + b.y) / 2];
        continue;
      }
      if (Math.abs(a.y - b.y) < 4) {   // same row: side to side
        const dir = b.x > a.x ? 1 : -1;
        const p0 = [a.x + dir * a.w / 2, a.y], p3 = [b.x - dir * b.w / 2, b.y];
        e.d = `M${p0} L${p3}`; e.end = p3; e.dir = dir > 0 ? "right" : "left"; e.label = [(p0[0] + p3[0]) / 2, a.y - 10];
        continue;
      }
      const p0 = [a.x, a.y + a.h / 2], p3 = [b.x, b.y - b.h / 2];
      const dy = Math.max(48, Math.min(180, (p3[1] - p0[1]) * 0.5));
      const c1 = [p0[0], p0[1] + dy], c2 = [p3[0], p3[1] - dy];
      const long = p3[1] - p0[1] > 700;   // long runs read better as straight lanes than as sweeping diagonals
      const bus = fan[a.id] >= 3;
      if (!bus && !long && !hits(bez(p0, c1, c2, p3), skip)) {
        e.d = `M${p0} C${c1} ${c2} ${p3}`; e.end = p3; e.dir = "down"; e.label = [(p0[0] + p3[0]) / 2, (p0[1] + p3[1]) / 2];
        continue;
      }
      // jogs sit in the gap below the source and above the target, staggered so parallel runs never overlap
      const jog = bus ? 0 : (lanes.jog = (lanes.jog ?? -1) + 1) % 4 * 8;
      const ya = p0[1] + 44 + jog, yb = p3[1] - 40 - jog;
      if (bus) {   // straight drop from the bus when the way down is clear
        const p = [p0, [p0[0], ya], [p3[0], ya], p3];
        if (!hits(segPts(p.slice(1)), skip)) {
          e.d = rounded(p, 20); e.poly = p; e.end = p3; e.dir = "down"; e.label = [p3[0], (ya + p3[1]) / 2];
          continue;
        }
      }
      const cands = [p3[0], p0[0], (p0[0] + p3[0]) / 2];
      let poly = null;
      for (const lx of cands) {
        const k = Math.round(lx);
        const off = (lanes.mid[k] ?? 0) * 10;
        const x = lx + off;
        const p = [p0, [p0[0], ya], [x, ya], [x, yb], [p3[0], yb], p3];
        if (!hits(segPts(p.slice(1, -1)), skip)) { poly = p; lanes.mid[k] = (lanes.mid[k] ?? 0) + 1; break; }
      }
      if (!poly) {
        const right = (p0[0] + p3[0]) / 2 > 0;
        const gx = right ? bounds.x1 - 40 - 10 * lanes.right++ : bounds.x0 + 40 + 10 * lanes.left++;
        poly = [p0, [p0[0], ya], [gx, ya], [gx, yb], [p3[0], yb], p3];
      }
      e.d = rounded(poly, 18); e.poly = poly; e.end = p3; e.dir = "down"; e.label = [poly[2][0], (ya + yb) / 2];
    }
  }
  function rounded(pts, r) {
    let d = `M${pts[0][0]},${pts[0][1]}`;
    for (let i = 1; i < pts.length - 1; i++) {
      const [px, py] = pts[i - 1], [x, y] = pts[i], [nx, ny] = pts[i + 1];
      const l1 = Math.hypot(x - px, y - py), l2 = Math.hypot(nx - x, ny - y);
      if (l1 < 0.5 || l2 < 0.5) continue;
      const rr = Math.min(r, l1 / 2, l2 / 2);
      d += ` L${x - (x - px) / l1 * rr},${y - (y - py) / l1 * rr} Q${x},${y} ${x + (nx - x) / l2 * rr},${y + (ny - y) / l2 * rr}`;
    }
    const last = pts[pts.length - 1];
    return d + ` L${last[0]},${last[1]}`;
  }

  // ------------------------------------------------------------------ mount
  // opts: def (pipeline.js or one of its `insides`), flow (last night's steps, main map only), and for a sub-map:
  //   base   hash prefix ("#inside/reddit"; default "#flow")     crumb  {label, href, title}: the way back up
  //   panel(id) -> html at the top of a component's Overview (live examples)    intro -> html for the empty inspector
  //   walk   {examples: [{label}], steps, nodeFor(ex, step) -> ids, render(ex, i) -> html}: "Walk through a post"
  function mount(root, opts) {
    const def = opts.def;
    const flow = opts.flow || {};
    const BASE = opts.base || "#flow";
    const walkDef = opts.walk && opts.walk.examples?.length ? opts.walk : null;
    const live = Object.fromEntries((flow.steps || []).filter((s) => s.num).map((s) => [s.num, s]));
    const hasLive = Object.keys(live).length > 0;
    const defById = Object.fromEntries(def.nodes.map((n) => [n.id, n]));
    // saved preferences are a convenience: a blocked or corrupted storage falls back to the defaults
    const store = { get(k) { try { return localStorage.getItem(k); } catch { return null; } }, set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } } };
    let collapsed = new Set();
    const LS_C = LS_COLLAPSED + (opts.base ? ":" + opts.base : "");
    try { const saved = JSON.parse(store.get(LS_C) || "[]"); if (Array.isArray(saved)) collapsed = new Set(saved.filter((id) => def.stages.some((s) => s.id === id))); } catch { /* defaults */ }
    let L = null;
    let view = { x: 0, y: 0, k: 1 };
    let sel = null;           // {type:'node'|'edge'|'stage', id}
    let tab = "overview";
    let query = "";
    let replay = null;
    let walk = null;          // {ex, i} while walking through a post (sub-maps)
    let raf = 0, tween = 0, focusTip = 0;

    root.innerHTML = `
      <div class="px" id="px">
        <div class="px-canvas" id="px-canvas">
          <div class="px-bar">
            ${opts.crumb ? `<nav class="px-crumbs" aria-label="Breadcrumb"><a href="${esc(opts.crumb.href)}">${esc(opts.crumb.label)}</a><span aria-hidden="true">/</span><b aria-current="page">${esc(opts.crumb.title)}</b></nav>` : ""}
            <div class="px-search">
              <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="4.5" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M10.5 10.5 14 14" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>
              <input id="px-q" type="search" placeholder="Find a component or step (2b)" autocomplete="off" aria-label="Find a component or step number" aria-controls="px-results" aria-expanded="false">
              <kbd>/</kbd>
              <ul class="px-results" id="px-results" role="listbox" hidden></ul>
            </div>
            <div class="px-seg" role="group" aria-label="Zoom">
              <button type="button" data-z="out" title="Zoom out (−)" aria-label="Zoom out">−</button>
              <button type="button" data-z="reset" class="px-zoom" id="px-zoom" title="Reset to 100%">100%</button>
              <button type="button" data-z="in" title="Zoom in (+)" aria-label="Zoom in">+</button>
              <button type="button" data-z="fit" title="Fit the whole pipeline (F)">Fit</button>
            </div>
            <button type="button" class="px-btn" id="px-collapse">Collapse all</button>
            ${opts.base ? (opts.walk ? `<div class="px-seg px-mode" role="radiogroup" aria-label="View">
              <button type="button" role="radio" data-mode="arch" aria-checked="true">Map</button>
              <button type="button" role="radio" data-mode="walk" aria-checked="false" ${walkDef ? "" : 'disabled title="No traced post in this summary yet: it appears after the next nightly run"'}>Walk through a post</button>
            </div>` : "") : `<div class="px-seg px-mode" role="radiogroup" aria-label="View">
              <button type="button" role="radio" data-mode="arch" aria-checked="true">Architecture</button>
              <button type="button" role="radio" data-mode="replay" aria-checked="false" ${hasLive ? "" : 'disabled title="No nightly run in this summary to replay"'}>Replay</button>
            </div>`}
            <button type="button" class="px-toggle" id="px-toggle" aria-controls="px-insp"></button>
          </div>
          <div class="px-stage-area" id="px-area" tabindex="0" aria-label="Pipeline canvas. Drag or scroll to move, Ctrl plus scroll to zoom, Tab to step through components.">
            <svg class="px-svg" id="px-svg" role="group" aria-label="Cense pipeline"></svg>
            <div class="px-replay" id="px-replay" hidden></div>
            <div class="px-replay px-walkbar" id="px-walk" role="region" aria-label="Walk through a post" hidden></div>
            <div class="px-mini" id="px-mini" tabindex="0" role="group" aria-label="Minimap. Arrow keys move the view a screen at a time; click or drag to jump."><svg id="px-mini-svg"></svg></div>
          </div>
        </div>
        <aside class="px-insp" id="px-insp" aria-label="Inspector"><div class="px-insp-body" id="px-insp-body"></div></aside>
      </div>`;
    const $ = (s) => root.querySelector(s);
    const wrap = $("#px"), canvas = $("#px-area"), svg = $("#px-svg"), mini = $("#px-mini-svg"), insp = $("#px-insp-body");
    const qIn = $("#px-q"), results = $("#px-results");

    // size the explorer to the window below the header so the canvas, not the page, scrolls
    function fitHeight() { const top = wrap.getBoundingClientRect().top + scrollY; wrap.style.height = Math.max(520, innerHeight - top - 20) + "px"; }
    fitHeight();

    // inspector open/closed
    let inspOpen = store.get(LS_INSPECTOR) !== "closed";
    const tgl = $("#px-toggle");
    function setInsp(open) {
      inspOpen = open; wrap.classList.toggle("insp-closed", !open);
      tgl.setAttribute("aria-expanded", String(open));
      tgl.title = open ? "Hide inspector" : "Show inspector";
      tgl.setAttribute("aria-label", tgl.title);
      tgl.innerHTML = `<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="${open ? "M6 3l5 5-5 5" : "M10 3 5 8l5 5"}" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
      store.set(LS_INSPECTOR, open ? "open" : "closed");
    }
    setInsp(inspOpen);
    tgl.addEventListener("click", () => setInsp(!inspOpen));

    // ---------------------------------------------------------------- draw
    let world, gEdges, gNodes, gParticles, nodeEls = {}, edgeEls = {}, stageEls = {};
    function draw() {
      L = layout(def, collapsed);
      svg.innerHTML = "";
      const defs = el("defs", {}, svg);
      const grid = el("pattern", { id: "px-grid", width: 24, height: 24, patternUnits: "userSpaceOnUse" }, defs);
      el("circle", { cx: 1, cy: 1, r: 0.9, class: "px-dot" }, grid);
      const grad = el("linearGradient", { id: "px-sel", x1: 0, y1: 0, x2: 1, y2: 1 }, defs);
      el("stop", { offset: "0", class: "px-sel-a" }, grad); el("stop", { offset: "1", class: "px-sel-b" }, grad);
      el("rect", { class: "px-bg", x: -1e5, y: -1e5, width: 2e5, height: 2e5, fill: "url(#px-grid)" }, svg);
      world = el("g", { class: "px-world" }, svg);
      nodeEls = {}; edgeEls = {}; stageEls = {};
      // stages
      for (const s of L.stages) {
        const g = el("g", { class: `px-stage st-${s.id}${s.collapsed ? " is-collapsed" : ""}`, "data-stage": s.id }, world);
        el("rect", { class: "px-region", x: s.x0, y: s.top, width: s.x1 - s.x0, height: s.bottom - s.top, rx: 16 }, g);
        const head = el("g", { class: "px-shead", tabindex: 0, role: "button", "aria-label": `${s.name} stage, ${s.count} components. Enter to inspect.`, "data-stage": s.id }, g);
        el("rect", { class: "px-shead-bg", x: s.x0 + 20, y: s.top + 22, width: 250, height: 44, rx: 6 }, head);
        el("rect", { class: "px-shead-hit", x: s.x0, y: s.top, width: 320, height: 70, fill: "transparent" }, head);
        el("rect", { class: "px-accent", x: s.x0 + 28, y: s.top + 28, width: 2, height: 30, rx: 1 }, head);
        el("text", { class: "px-sbig", x: s.x0 + 48, y: (s.top + s.bottom) / 2, "dominant-baseline": "middle" }, g).textContent = s.name;
        const t = el("text", { class: "px-sname", x: s.x0 + 42, y: s.top + 41 }, head);
        el("tspan", { class: "px-snum" }, t).textContent = s.n + "  ";
        el("tspan", {}, t).textContent = s.name.toUpperCase();
        el("text", { class: "px-swhen", x: s.x0 + 42, y: s.top + 58 }, head).textContent = s.when;
        const btn = el("g", { class: "px-sbtn", tabindex: 0, role: "button", "aria-label": `${s.collapsed ? "Expand" : "Collapse"} ${s.name}`, "data-collapse": s.id }, g);
        el("rect", { x: s.x1 - 124, y: s.top + 24, width: 96, height: 28, rx: 6 }, btn);
        el("path", { d: s.collapsed ? `M${s.x1 - 110},${s.top + 35} l4,4 4,-4` : `M${s.x1 - 110},${s.top + 40} l4,-4 4,4`, class: "px-chev" }, btn);
        el("text", { x: s.x1 - 96, y: s.top + 42 }, btn).textContent = s.collapsed ? "Expand" : "Collapse";
        stageEls[s.id] = { g, head, btn, s };
      }
      for (const gr of L.groups) {
        const g = el("g", { class: `px-group st-${gr.stage}` }, world);
        if (gr.frame) el("rect", { class: "px-gframe", x: gr.frame.x0, y: gr.frame.y0, width: gr.frame.x1 - gr.frame.x0, height: gr.frame.y1 - gr.frame.y0, rx: 10 }, g);
        else el("path", { d: `M${gr.x0},${gr.y + 6} v-6 H${gr.x1} v6`, class: "px-bracket" }, g);
        const t = el("text", { x: gr.frame ? gr.frame.x0 + 14 : gr.x0, y: gr.frame ? gr.frame.y0 + 18 : gr.y - 8, class: "px-glabel" }, g);
        t.textContent = gr.label + (gr.step ? `  ·  step ${gr.step}` : "");
      }
      gEdges = el("g", { class: "px-edges" }, world);
      for (const e of L.edges) {
        const g = el("g", { class: `px-edge st-${e.stage} k-${e.kind}`, "data-edge": e.id, role: "img", "aria-label": `Connection from ${L.byId[e.from].name} to ${L.byId[e.to].name}: ${e.carries.join(", ")}` }, gEdges);
        el("path", { class: "px-ehit", d: e.d }, g);
        const p = el("path", { class: "px-eline", d: e.d }, g);
        const [x, y] = e.end;
        if (e.kind === "feedback") el("path", { class: "px-arrow", d: `M${x - 7},${y - 4} L${x},${y} L${x - 7},${y + 4}` }, g);
        else if (e.dir === "down") el("circle", { class: "px-anchor", cx: x, cy: y, r: 3.2 }, g);
        else el("path", { class: "px-arrow", d: e.dir === "right" ? `M${x - 7},${y - 4} L${x},${y} L${x - 7},${y + 4}` : `M${x + 7},${y - 4} L${x},${y} L${x + 7},${y + 4}` }, g);
        if (e.kind === "feedback") {
          const lt = el("text", { class: "px-elabel", x: e.label[0] - 10, y: e.label[1], "text-anchor": "end" }, g);
          lt.textContent = "feedback";
        }
        edgeEls[e.id] = { g, p };
      }
      gNodes = el("g", { class: "px-nodes" }, world);
      for (const n of L.nodes) nodeEls[n.id] = drawNode(gNodes, n);
      gParticles = el("g", { class: "px-particles" }, world);
      drawMini();
      applyView();
      applySelection();
    }

    function drawNode(parent, n) {
      const st = n.step && live[n.step] && live[n.step].status !== "none" ? live[n.step].status : "";
      const label = n.type === "stage" ? `${n.name} stage, collapsed, ${n.sub}` : `${n.step ? "Step " + n.step + ", " : ""}${n.name}, ${KIND[n.type].toLowerCase()} in ${L.stageOf[n.stage].name}${st ? ", last run " + ST_WORD[st] : ""}`;
      const note = n.type !== "stage" && defById[n.id]?.about;
      const dn = defById[n.id] || {};
      const benched = dn.about?.status?.[0] === "benched";
      const g = el("g", { class: `px-node t-${n.type} st-${n.stage}${dn.inside ? " has-inside" : ""}${benched ? " is-benched" : ""}`, transform: `translate(${n.x},${n.y})`, tabindex: 0, role: "button", "aria-label": label, "data-node": n.id,
        "aria-description": note ? `Why it's here: ${note.why} Status: ${note.status?.[0] || ""}. Enter opens the full note.` : undefined }, parent);
      const w = n.w, h = n.h, x = -w / 2, y = -h / 2;
      // a source with a sub-map behind it reads as a small stack: one offset hairline card under it
      if (dn.inside) el("rect", { class: "px-stack", x: x + 5, y: y + 5, width: w, height: h, rx: 10 }, g);
      if (n.type === "storage") {
        const ry = 7;
        el("path", { class: "px-frame", d: `M${x},${y + ry} A${w / 2},${ry} 0 0 1 ${-x},${y + ry} V${-y - ry} A${w / 2},${ry} 0 0 1 ${x},${-y - ry} Z` }, g);
        el("path", { class: "px-lid", d: `M${x},${y + ry} A${w / 2},${ry} 0 0 0 ${-x},${y + ry}` }, g);
      } else if (n.type === "gate") {
        const c = 12;
        el("path", { class: "px-frame", d: `M${x + c},${y} H${-x - c} L${-x},${y + c} V${-y - c} L${-x - c},${-y} H${x + c} L${x},${-y - c} V${y + c} Z` }, g);
      } else {
        const rx = n.type === "source" || n.type === "feed" ? 10 : n.type === "stage" ? 10 : 5;
        el("rect", { class: "px-frame", x, y, width: w, height: h, rx }, g);
        if (n.type === "processor") el("rect", { class: "px-rail", x: x + 1, y: y + 10, width: 2.5, height: h - 20, rx: 1.25 }, g);
        if (n.type === "output") el("rect", { class: "px-rule", x: x + 10, y: y + 1, width: w - 20, height: 2, rx: 1 }, g);
      }
      el("rect", { class: "px-focus", x: x - 5, y: y - 5, width: w + 10, height: h + 10, rx: 9 }, g);
      const mark = (dn.logo && window.SCRIP_SOURCE_LOGOS?.[dn.logo]) || null;
      const hasMark = !!(mark || dn.mono);
      const feed = n.type === "feed";
      const tx = n.type === "source" ? 0 : feed ? x + (hasMark ? 38 : 14) : x + 18;
      const anchor = n.type === "source" ? "middle" : "start";
      const nameY = n.type === "source" ? -2 : n.type === "storage" ? 2 : feed ? -1 : -3;
      const t = el("text", { class: "px-name", x: tx, y: nameY, "text-anchor": anchor }, g);
      if (n.type !== "source" && n.type !== "stage" && !feed && n.step) el("tspan", { class: "px-num" }, t).textContent = n.step + "  ";
      el("tspan", {}, t).textContent = n.name;
      el("text", { class: "px-sub", x: tx, y: nameY + (feed ? 15 : 17), "text-anchor": anchor }, g).textContent = n.type === "stage" ? n.sub + " · click to expand" : n.sub;
      if (hasMark) {   // the provider's mark (bundled in source-logos.js) or its monogram, left of the name
        let lx = x + 12, ly = nameY - 13;
        if (n.type === "source") {   // keep tile + name centered together
          let tw = 0; try { tw = t.getComputedTextLength(); } catch { tw = n.name.length * 7; }
          if (!tw) tw = n.name.length * 7;
          lx = -(tw + 24) / 2; t.setAttribute("x", lx + 24 + tw / 2);
        }
        if (feed) ly = -9;
        const lg = el("g", { class: "px-mark", transform: `translate(${lx},${ly})`, "aria-hidden": "true" }, g);
        el("rect", { class: "px-mark-tile", width: 18, height: 18, rx: 4 }, lg);
        if (mark) {
          el("path", { d: mark.path, transform: "translate(3,3) scale(0.5)", class: "px-mark-glyph" + (mark.color ? "" : " ink"), fill: mark.color || undefined }, lg);
        } else {
          el("text", { class: "px-mono-mark", x: 9, y: 12.4, "text-anchor": "middle" }, lg).textContent = dn.mono;
        }
      }
      const about = n.type !== "stage" && defById[n.id]?.about;
      if (about) {   // the (i): hover for why it's here, click for the full note in the inspector
        const ix = -x - 13, iy = y + 13;
        const tipHtml = `<div class='t'>Why it's here</div>${esc(about.why)}${about.status ? `<div class='px-tip-st'><b>${esc(about.status[0])}</b> · ${esc(about.status[1])}</div>` : ""}`;
        const ig = el("g", { class: "px-info", "data-tip": tipHtml, "data-info": "1", "aria-hidden": "true" }, g);   // keyboard: the component itself (focus shows this card, Enter opens the note)
        el("circle", { class: "px-info-hit", cx: ix, cy: iy, r: 11 }, ig);
        el("circle", { class: "px-info-ring", cx: ix, cy: iy, r: 6.5 }, ig);
        el("path", { class: "px-info-i", d: `M${ix},${iy - 0.6} V${iy + 3.2} M${ix},${iy - 3.2} v0.1` }, ig);
      }
      if (st && n.type !== "source") {   // sources share their step's light; it shows in the inspector
        const sx = -x - (about ? 31 : 14), sy = y + 13;
        if (st === "warn") el("path", { class: "px-light warn", d: `M${sx},${sy - 4.4} L${sx + 4.6},${sy + 3.6} L${sx - 4.6},${sy + 3.6} Z` }, g);
        else if (st === "fail") el("rect", { class: "px-light fail", x: sx - 3.5, y: sy - 3.5, width: 7, height: 7, transform: `rotate(45 ${sx} ${sy})` }, g);
        else el("circle", { class: `px-light ${st}`, cx: sx, cy: sy, r: 3.6 }, g);
      }
      return g;
    }

    // ---------------------------------------------------------------- view
    function applyView() {
      window.hideTip?.();   // a note card never floats away from its component when the view moves
      world.setAttribute("transform", `translate(${view.x},${view.y}) scale(${view.k})`);
      const bg = svg.querySelector(".px-bg");
      const pat = svg.querySelector("#px-grid");
      pat.setAttribute("patternTransform", `translate(${view.x},${view.y}) scale(${view.k})`);
      bg.setAttribute("x", -1e5);
      svg.classList.toggle("far", view.k < 0.5);
      svg.classList.toggle("very-far", view.k < 0.36);
      // system level: the four stages, named large enough to read at any zoom
      svg.querySelectorAll(".px-sbig").forEach((t) => t.setAttribute("font-size", Math.min(64, 15 / view.k)));
      $("#px-zoom").textContent = Math.round(view.k * 100) + "%";
      // stage headings stay pinned to the canvas edges while you pan sideways, like a frozen column
      const left = -view.x / view.k, right = (vw() - view.x) / view.k;
      for (const { head, btn, s } of Object.values(stageEls)) {
        head.setAttribute("transform", `translate(${Math.max(0, Math.min(left + 4 - s.x0, s.x1 - s.x0 - 560))},0)`);
        btn.setAttribute("transform", `translate(${Math.min(0, Math.max(right - 4 - s.x1, s.x0 - s.x1 + 680))},0)`);
      }
      drawMiniView();
    }
    const vw = () => canvas.clientWidth, vh = () => canvas.clientHeight;
    function animateTo(target, ms = 240) {
      cancelAnimationFrame(tween);
      if (reduced() || ms === 0) { view = target; applyView(); return; }
      const from = { ...view }, t0 = performance.now();
      const step = (now) => {
        const t = Math.min(1, (now - t0) / ms), e = 1 - Math.pow(1 - t, 3);
        view = { x: from.x + (target.x - from.x) * e, y: from.y + (target.y - from.y) * e, k: from.k + (target.k - from.k) * e };
        applyView();
        if (t < 1) tween = requestAnimationFrame(step);
      };
      tween = requestAnimationFrame(step);
    }
    const clampK = (k) => Math.max(0.15, Math.min(2.2, k));
    function zoomAt(cx, cy, f, animate = false) {
      const k = clampK(view.k * f);
      const t = { x: cx - (cx - view.x) * (k / view.k), y: cy - (cy - view.y) * (k / view.k), k };
      animate ? animateTo(t, 160) : (view = t, applyView());
    }
    function fitAll(ms) {
      // fit the components, not the full stage width (stage headings pin themselves to the left edge)
      const pad = 28, x0 = Math.min(...L.nodes.map((n) => n.x - n.w / 2)) - 40, x1 = Math.max(...L.nodes.map((n) => n.x + n.w / 2)) + 40;
      const y0 = L.bounds.y0, y1 = L.bounds.y1;
      const k = clampK(Math.min(1, (vw() - pad * 2) / (x1 - x0), (vh() - pad * 2) / (y1 - y0)));
      animateTo({ k, x: (vw() - (x1 - x0) * k) / 2 - x0 * k, y: (vh() - (y1 - y0) * k) / 2 - y0 * k }, ms);
    }
    function home(ms = 0) {   // the inputs at the top, the main line centered: you start where the data starts
      const b = L.bounds;
      const k = clampK(Math.max(opts.base ? 0.55 : 0.8, Math.min(1, (vw() - 40) / (b.x1 - b.x0))));
      const src = L.nodes.filter((n) => n.type === "source" || (opts.base && n.type === "feed" && n.stage === def.stages[0].id));
      const mid = src.length ? (Math.min(...src.map((n) => n.x)) + Math.max(...src.map((n) => n.x))) / 2 : 0;
      animateTo({ k, x: Math.max(vw() / 2 - mid * k, 12 - b.x0 * k), y: 20 - b.y0 * k }, ms);
    }
    function centerOn(n, ms = 260) {
      const k = Math.max(view.k, 0.75);
      animateTo({ k, x: vw() / 2 - n.x * k, y: vh() / 2 - n.y * k }, ms);
    }

    // ---------------------------------------------------------------- minimap
    let miniScale = 1, miniOff = [0, 0];
    function drawMini() {
      const b = L.bounds, small = vw() < 600, W = small ? 64 : 132, H = small ? 84 : 170;
      miniScale = Math.min(W / (b.x1 - b.x0), H / (b.y1 - b.y0));
      const w = (b.x1 - b.x0) * miniScale, h = (b.y1 - b.y0) * miniScale;
      miniOff = [b.x0, b.y0];
      mini.setAttribute("width", w); mini.setAttribute("height", h);
      mini.parentElement.style.width = w + 12 + "px"; mini.parentElement.style.height = h + 12 + "px";
      mini.innerHTML = "";
      const m = (x, y) => [(x - miniOff[0]) * miniScale, (y - miniOff[1]) * miniScale];
      for (const s of L.stages) { const [x, y] = m(s.x0, s.top); el("rect", { class: `px-mstage st-${s.id}`, x, y, width: (s.x1 - s.x0) * miniScale, height: (s.bottom - s.top) * miniScale, rx: 3 }, mini); }
      for (const n of L.nodes) { const [x, y] = m(n.x - n.w / 2, n.y - n.h / 2); el("rect", { class: `px-mnode st-${n.stage}`, "data-mnode": n.id, x, y, width: Math.max(2, n.w * miniScale), height: Math.max(2, n.h * miniScale), rx: 1 }, mini); }
      el("rect", { class: "px-mview", id: "px-mview" }, mini);
    }
    function drawMiniView() {
      const r = mini.querySelector("#px-mview");
      if (!r) return;
      const x0 = (-view.x / view.k - miniOff[0]) * miniScale, y0 = (-view.y / view.k - miniOff[1]) * miniScale;
      r.setAttribute("x", x0); r.setAttribute("y", y0);
      r.setAttribute("width", vw() / view.k * miniScale); r.setAttribute("height", vh() / view.k * miniScale);
    }
    function miniJump(ev) {
      const r = mini.getBoundingClientRect();
      const wx = (ev.clientX - r.left) / miniScale + miniOff[0], wy = (ev.clientY - r.top) / miniScale + miniOff[1];
      view = { ...view, x: vw() / 2 - wx * view.k, y: vh() / 2 - wy * view.k };
      applyView();
    }
    let miniDrag = false;
    mini.addEventListener("pointerdown", (ev) => { miniDrag = true; mini.setPointerCapture(ev.pointerId); miniJump(ev); ev.stopPropagation(); });
    mini.addEventListener("pointermove", (ev) => { if (miniDrag) miniJump(ev); });
    mini.addEventListener("pointerup", () => { miniDrag = false; });
    $("#px-mini").addEventListener("keydown", (ev) => {
      const d = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[ev.key];
      if (!d) return;
      ev.preventDefault(); ev.stopPropagation();
      animateTo({ ...view, x: view.x + d[0] * vw() * 0.8, y: view.y + d[1] * vh() * 0.8 }, 200);
    });

    // ---------------------------------------------------------------- selection + dimming
    function neighbors(id) {
      const ids = new Set([id]), es = new Set();
      for (const e of L.edges) if (e.from === id || e.to === id) { ids.add(e.from); ids.add(e.to); es.add(e.id); }
      return { ids, es };
    }
    function applySelection() {
      const q = query.trim().toLowerCase();
      const match = q ? new Set(searchNodes(q).map((n) => n.id)) : null;
      let focus = null;
      if (sel?.type === "node" && L.byId[sel.id]) focus = neighbors(sel.id);
      if (sel?.type === "edge") { const e = L.edges.find((x) => x.id === sel.id); if (e) focus = { ids: new Set([e.from, e.to]), es: new Set([e.id]) }; }
      for (const n of L.nodes) {
        const g = nodeEls[n.id];
        const on = sel?.type === "node" && sel.id === n.id;
        g.classList.toggle("is-sel", on);
        g.classList.toggle("is-dim", (focus && !focus.ids.has(n.id)) || (match && !match.has(n.id)) || (sel?.type === "stage" && n.stage !== sel.id));
        g.classList.toggle("is-hit", !!(match && match.has(n.id)));
      }
      for (const e of L.edges) {
        const { g } = edgeEls[e.id];
        g.classList.toggle("is-on", !!(focus && focus.es.has(e.id)));
        g.classList.toggle("is-dim", !!(focus && !focus.es.has(e.id)) || !!match || (sel?.type === "stage" && e.stage !== sel.id && L.byId[e.to].stage !== sel.id));
      }
      for (const [id, { g }] of Object.entries(stageEls)) g.classList.toggle("is-sel", sel?.type === "stage" && sel.id === id);
      renderInspector();
    }
    function select(s, { center = false, hash = true } = {}) {
      if (walk) stopWalk();   // choosing something else ends the tour
      if (JSON.stringify(s) !== JSON.stringify(sel)) $("#px-insp").scrollTop = 0;   // a new selection starts at its top
      sel = s;
      if (s?.type === "node" && L.byId[s.id]?.type === "stage") { sel = { type: "stage", id: L.byId[s.id].stage }; }
      applySelection();
      if (center && sel?.type === "node" && L.byId[sel.id]) centerOn(L.byId[sel.id]);
      if (hash) {
        const n = sel?.type === "node" ? defById[sel.id] : null;
        history.replaceState(null, "", BASE + (n ? "/" + (!opts.base && n.step && def.nodes.filter((m) => m.step === n.step).length === 1 ? n.step : n.id) : ""));
      }
      if (s && !inspOpen && innerWidth > 900) setInsp(true);
    }

    // the (i), or Enter on a component: its note, from the top, even if it was already selected on another tab
    function openNote(id) { tab = "overview"; select({ type: "node", id }); if (!inspOpen) setInsp(true); $("#px-insp").scrollTop = 0; }   // asked for the note: show it on any width

    // ---------------------------------------------------------------- inspector
    const TABS = opts.base ? ["overview", "data", "code"] : ["overview", "data", "history", "code"];
    // "Look inside: 22 subreddits, how a post is read" from the sub-map itself
    const insideLine = (key) => { const d = def.insides[key]; const feeds = d.nodes.filter((m) => m.type === "feed" && m.stage === d.stages[0].id).length; return `${feeds} ${feeds === 1 ? "feed" : key === "reddit" ? "subreddits" : "feeds"}${d.walk ? ", how a post is read" : ", what is read and kept"}`; };
    const nodeRef = (id) => {
      const n = defById[id] || L.byId[id];
      if (!n) return "";
      if (n.type === "frame") return `<span class="px-ref st-${n.stage}"><i></i>${esc(n.name)}</span>`;
      return `<button type="button" class="px-ref st-${n.stage}" data-goto="${esc(n.id)}"><i></i>${n.step && n.type !== "source" ? `<span class="px-mono">${esc(n.step)}</span>` : ""}${esc(n.name)}</button>`;
    };
    function lightPill(st) { return st && ST_WORD[st] ? `<span class="pill ${st === "ok" ? "good" : st === "warn" ? "warn" : "bad"}">${ST_WORD[st]}</span>` : ""; }
    function historyStrip(h) { return h?.length ? `<div class="px-hist" title="Last ${h.length} nights, oldest first">${h.map((x) => `<i class="${esc(x)}"></i>`).join("")}</div>` : ""; }
    function liveBlock(n, full) {
      const s = n.step && live[n.step];
      if (!s) return hasLive ? `<p class="px-muted">No nightly numbers for this component; it is part of ${n.step ? "step " + esc(n.step) + "'s" : "its stage's"} work.</p>`
        : `<p class="px-muted">No nightly run in this summary yet. Last night's status, counts and history show here after the next run.</p>`;
      const v = s.value === null || s.value === undefined ? "" : typeof s.value === "number" ? s.value.toLocaleString() : esc(s.value);
      return `<div class="px-live">
        <div class="px-live-top">${lightPill(s.status)}<span class="px-muted">${esc(fmtWhen(flow.when)) || "last run"}</span></div>
        ${v ? `<div class="px-val">${v}<small>${esc(s.unit || "")}</small></div>` : ""}
        ${s.said ? `<p>${esc(s.said)}</p>` : ""}
        ${s.problems?.length ? `<ul class="px-probs">${s.problems.map((p) => `<li>${esc(p)}</li>`).join("")}</ul>` : ""}
        ${full ? historyStrip(s.history) + (s.history?.length ? `<p class="px-muted px-small">Each mark is one night, oldest first: circle ok, triangle warning, diamond failed, hollow ring = the step didn't run.</p>` : "") : ""}
      </div>`;
    }
    // the plain-language note from pipeline.js `about`: what it is, why it's here, what it can and can't tell us, status
    function aboutBlock(a) {
      if (!a) return "";
      const word = a.status?.[0];
      return `<p class="px-does">${esc(a.what)}</p>
        ${word ? `<div class="px-status"><span class="pill${word === "watching" ? " info" : ""}" title="${esc(def.statusWords?.[word] || "")}">${esc(word)}</span><span>${esc(a.status[1])}${def.notesReviewed ? ` <span class="px-asof">Reviewed by hand ${esc(fmtDay(def.notesReviewed))}.</span>` : ""}</span></div>` : ""}
        ${a.why ? `<h4>Why it's here</h4><p class="px-note">${esc(a.why)}</p>` : ""}
        ${a.tells || a.cant ? `<dl class="px-can">${a.tells ? `<dt>Can tell us</dt><dd>${esc(a.tells)}</dd>` : ""}${a.cant ? `<dt>Can't tell us</dt><dd>${esc(a.cant)}</dd>` : ""}</dl>` : ""}`;
    }
    function renderInspector() {
      if (walk) { insp.innerHTML = walkPanel(); return; }
      if (!sel) { insp.innerHTML = systemPanel(); return; }
      if (sel.type === "stage") { insp.innerHTML = stagePanel(L.stages.find((s) => s.id === sel.id)); return; }
      if (sel.type === "edge") { insp.innerHTML = edgePanel(L.edges.find((e) => e.id === sel.id)); return; }
      const n = defById[sel.id];
      if (!n) { insp.innerHTML = systemPanel(); return; }
      const s = L.stageOf[n.stage];
      const idx = (e) => def.edges.indexOf(e);
      const inE = def.edges.filter((e) => e[1] === n.id), outE = def.edges.filter((e) => e[0] === n.id);
      // each row's description opens that connection in the inspector, so connections are reachable by keyboard too
      const conn = (e, text) => { const v = L.edges.find((x) => x.raw.includes(idx(e))); return v ? `<button type="button" class="px-elink" data-edge-sel="${v.id}" title="Inspect this connection">${esc(text)}</button>` : `<span>${esc(text)}</span>`; };
      const tabs = TABS.map((k) => [k, { overview: "Overview", data: "Data", history: "History", code: "Code" }[k]]);
      let body = "";
      if (tab === "overview") body = `${n.inside && def.insides?.[n.inside] ? `<a class="px-btn px-wide px-inside" href="#inside/${esc(n.inside)}">Look inside: ${esc(insideLine(n.inside))}</a>` : ""}${n.view ? `<a class="px-btn px-wide px-view" href="${esc(n.view)}">Open the source view</a>` : ""}${opts.panel ? opts.panel(n.id) || "" : ""}${aboutBlock(n.about)}
        ${n.does ? `<h4>${n.about ? "How it works" : "What it does"}</h4><p class="px-does px-does-flush">${esc(n.does)}</p>` : ""}
        ${n.parts?.length ? `<h4>Parts</h4><ul class="px-list">${n.parts.map((p) => `<li>${esc(p)}</li>`).join("")}</ul>` : ""}
        ${opts.base ? "" : `<h4>Last night</h4>${liveBlock(n, false)}`}`;
      if (tab === "data") body = `
        <h4>Receives</h4>${inE.length ? `<ul class="px-flows">${inE.map((e) => `<li>${nodeRef(e[0])}${conn(e, e[2])}</li>`).join("")}</ul>` : `<p class="px-muted">Nothing inside Cense: this is where outside data enters.</p>`}
        <h4>Sends</h4>${outE.length ? `<ul class="px-flows">${outE.map((e) => `<li>${nodeRef(e[1])}${conn(e, e[2] + (e[3] === "feedback" ? " (feedback)" : ""))}</li>`).join("")}</ul>` : `<p class="px-muted">Nothing further: an end point.</p>`}
        <h4>Produces</h4><ul class="px-list">${(n.outputs || []).map((p) => `<li>${esc(p)}</li>`).join("")}</ul>`;
      if (tab === "history") body = `<h4>Last ${live[n.step]?.history?.length || 14} nights</h4>${liveBlock(n, true)}`;
      if (tab === "code") body = !(n.code || []).length ? `<p class="px-muted">No code of its own: it is a feed the collectors read.</p>` : `
        <h4>Implementation</h4><ul class="px-code">${(n.code || []).map((c) => `<li><a href="${REPO}/blob/master/${esc(c)}" target="_blank" rel="noopener">${esc(c)}</a></li>`).join("")}</ul>
        ${n.doc ? `<h4>Documentation</h4><ul class="px-code"><li><a href="${REPO}/blob/master/docs/ARCHITECTURE.md#${esc(slug(n.doc))}" target="_blank" rel="noopener">ARCHITECTURE.md · ${esc(n.doc)}</a></li></ul>` : ""}
        <p class="px-muted px-small">Listed in dashboard/pipeline.js and checked by a test, so a renamed file can't leave a dead link.</p>`;
      const st = n.step && live[n.step]?.status;
      insp.innerHTML = `
        <div class="px-ihead">
          <div class="px-crumb st-${n.stage}"><i></i>${esc(s.name)} · ${esc(KIND[n.type])}${n.group ? " · " + esc(def.groups.find((g) => g.id === n.group)?.label || "") : ""}</div>
          <button type="button" class="px-x" data-clear aria-label="Clear selection" title="Clear (Esc)">×</button>
        </div>
        <h2 class="px-ititle">${n.step ? `<span class="px-mono px-step">${esc(n.step)}</span>` : ""}${esc(n.name)}</h2>
        <div class="px-isub">${esc(n.sub)}${st && st !== "none" ? " " + lightPill(st) : ""}</div>
        <div class="px-tabs" role="tablist">${tabs.map(([k, l]) => `<button type="button" role="tab" aria-selected="${k === tab}" data-tab="${k}">${l}</button>`).join("")}</div>
        <div class="px-ipanel" role="tabpanel">${body}</div>`;
    }
    function edgePanel(e) {
      if (!e) return systemPanel();
      const a = L.byId[e.from], b = L.byId[e.to];
      return `<div class="px-ihead"><div class="px-crumb st-${e.stage}"><i></i>Connection${e.kind === "feedback" ? " · feedback" : ""}</div><button type="button" class="px-x" data-clear aria-label="Clear selection">×</button></div>
        <h2 class="px-ititle px-ititle-sm">${esc(a.name)} <span class="px-muted">to</span> ${esc(b.name)}</h2>
        <h4>What passes along it</h4><ul class="px-list">${e.carries.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>
        ${e.kind === "feedback" ? `<p class="px-does">A feedback loop: results from later in the run change how an earlier step weighs things on the next night.</p>` : ""}
        <h4>Ends</h4><ul class="px-flows"><li>${nodeRef(a.id)}<span>from</span></li><li>${nodeRef(b.id)}<span>to</span></li></ul>`;
    }
    function stagePanel(s) {
      if (!s) return systemPanel();
      const members = def.nodes.filter((n) => n.stage === s.id);
      const lights = members.filter((n) => n.step && live[n.step]).map((n) => live[n.step].status);
      const worst = lights.includes("fail") ? "fail" : lights.includes("warn") ? "warn" : lights.length ? "ok" : "";
      return `<div class="px-ihead"><div class="px-crumb st-${s.id}"><i></i>Stage ${esc(s.n)}</div><button type="button" class="px-x" data-clear aria-label="Clear selection">×</button></div>
        <h2 class="px-ititle">${esc(s.name)}</h2>
        <div class="px-isub">${esc(s.when)}${worst ? " " + lightPill(worst) : ""}</div>
        <p class="px-does">${esc(s.purpose)}</p>
        <h4>${members.length} components</h4><ul class="px-flows">${members.map((n) => `<li>${nodeRef(n.id)}<span>${esc(n.sub)}</span></li>`).join("")}</ul>
        <button type="button" class="px-btn px-wide" data-collapse="${esc(s.id)}">${collapsed.has(s.id) ? "Expand this stage" : "Collapse this stage"}</button>`;
    }
    function systemPanel() {
      if (opts.base) return `<div class="px-ihead"><div class="px-crumb"><i></i>Inside a source</div></div>
        <h2 class="px-ititle">${esc(def.name)}</h2>${opts.intro ? opts.intro() : ""}
        <h4>Keys</h4><ul class="px-keys"><li class="px-keys-wide">Drag or scroll to move, Ctrl + scroll or pinch to zoom</li><li><kbd>/</kbd> find</li><li><kbd>F</kbd> fit all</li><li><kbd>Esc</kbd> clear</li></ul>`;
      const b = hasLive ? flow.bottleneck : null;
      const callout = !hasLive ? `<div class="px-call"><span class="pill">map only</span><p>No nightly numbers in this summary yet, so this is the architecture without last night's lights.</p></div>`
        : `<div class="px-call ${b ? (b.why === "broke" ? "bad" : b.why === "warn" ? "warn" : "info") : ""}">${b ? lightPill(b.why === "broke" ? "fail" : b.why === "warn" ? "warn" : "") || `<span class="pill info">bottleneck</span>` : lightPill("ok")}
            <p>${b ? esc(b.note || "") : "Every step ran and passed something along."} <span class="px-muted">Run of ${esc(fmtWhen(flow.when))}.</span></p>
            ${b?.num ? `<button type="button" class="px-link" data-step="${esc(b.num)}">Show step ${esc(b.num)}</button>` : ""}</div>`;
      const glyph = (t) => {
        const p = { source: `<rect x="1" y="4" width="22" height="12" rx="4"/>`, processor: `<rect x="1" y="3" width="22" height="14" rx="2"/><rect class="g-rail" x="3" y="6" width="1.6" height="8"/>`,
          storage: `<path d="M1 6a11 3 0 0 1 22 0v8a11 3 0 0 1-22 0z"/><path d="M1 6a11 3 0 0 0 22 0"/>`, gate: `<path class="g-gate" d="M5 3h14l4 4v6l-4 4H5l-4-4V7z"/>`,
          output: `<rect x="1" y="4" width="22" height="12" rx="2"/><rect class="g-rule" x="3" y="4" width="18" height="1.6"/>` }[t];
        return `<svg viewBox="0 0 24 20" width="24" height="20" aria-hidden="true">${p}</svg>`;
      };
      return `<div class="px-ihead"><div class="px-crumb"><i></i>Cense pipeline</div></div>
        <h2 class="px-ititle">How the system fits together</h2>
        <p class="px-does">Data enters at the top and moves down through four stages. Select any component, connection or stage heading to see what it does, what it receives and sends, and how it did on recent nights.</p>
        ${callout}
        ${(def.standards || []).map((x) => `<h4>Standard</h4><p class="px-note"><b>${esc(x.name)}.</b> ${esc(x.text)}</p>`).join("")}
        <h4>Stages</h4><ul class="px-flows">${def.stages.map((s) => `<li><button type="button" class="px-ref st-${s.id}" data-gostage="${s.id}"><i></i>${esc(s.name)}</button><span>${def.nodes.filter((n) => n.stage === s.id).length} components</span></li>`).join("")}</ul>
        <h4>Shapes</h4><ul class="px-legend">${["source", "processor", "storage", "gate", "output"].map((t) => `<li>${glyph(t)}<span>${KIND[t]}</span></li>`).join("")}
          <li><svg viewBox="0 0 24 20" width="24" height="20" aria-hidden="true"><rect class="g-stack" x="3" y="6" width="20" height="12" rx="4"/><rect x="1" y="3" width="20" height="12" rx="4"/></svg><span>Source with an inside view (double-click it, or "Look inside")</span></li>
          <li><svg viewBox="0 0 24 20" width="24" height="20" aria-hidden="true"><path class="g-fb" d="M2 10h20"/></svg><span>Feedback (dashed)</span></li></ul>
        <h4>Notes</h4><p class="px-muted px-note-intro"><svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><circle class="px-info-ring" cx="8" cy="8" r="6.5"/><path class="px-info-i" d="M8 7.4V11.2M8 4.8v.1"/></svg>
          on a component: hover for why it's in the system, click for the full note (what it is, what it can and can't tell us). Each note ends with an honest status, summed up by hand from the latest research run for that part${def.notesReviewed ? ` (all last reviewed ${esc(fmtDay(def.notesReviewed))})` : ""}; it is not recomputed each night:</p>
        <dl class="px-words">${Object.entries(def.statusWords || {}).map(([w, m]) => `<dt><span class="pill${w === "watching" ? " info" : ""}">${esc(w)}</span></dt><dd>${esc(m)}</dd>`).join("")}</dl>
        <h4>Lights</h4><p class="px-muted">From the last nightly run only, never live.</p>
        <ul class="px-legend px-lights"><li><svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true"><circle class="px-light ok" cx="6" cy="6" r="4"/></svg><span>ok</span></li>
          <li><svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true"><path class="px-light warn" d="M6 1.2 11 10.4H1z"/></svg><span>warning</span></li>
          <li><svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true"><rect class="px-light fail" x="2.5" y="2.5" width="7" height="7" transform="rotate(45 6 6)"/></svg><span>failed</span></li></ul>
        <h4>Keys</h4><ul class="px-keys"><li class="px-keys-wide">Drag or scroll to move, Ctrl + scroll or pinch to zoom</li><li><kbd>/</kbd> find</li><li><kbd>F</kbd> fit all</li><li><kbd>H</kbd> back to the top</li><li><kbd>+</kbd> <kbd>−</kbd> zoom</li><li><kbd>Esc</kbd> clear</li></ul>`;
    }
    insp.addEventListener("click", (ev) => {
      const t = ev.target.closest("button");
      if (!t) return;
      if (t.dataset.tab) { tab = t.dataset.tab; renderInspector(); insp.querySelector(`[data-tab="${tab}"]`)?.focus(); return; }
      if (t.hasAttribute("data-clear")) { select(null); return; }
      if (t.dataset.goto) { goNode(t.dataset.goto); return; }
      if (t.dataset.edgeSel) { select({ type: "edge", id: t.dataset.edgeSel }); insp.querySelector(".px-x")?.focus(); return; }
      if (t.dataset.gostage) { const s = L.stages.find((x) => x.id === t.dataset.gostage); select({ type: "stage", id: s.id }); animateTo({ ...view, y: 64 - s.top * view.k }); return; }
      if (t.dataset.step) { const n = def.nodes.find((m) => m.step === t.dataset.step && m.type !== "source") || def.nodes.find((m) => m.step === t.dataset.step); if (n) goNode(n.id); return; }
      if (t.dataset.collapse) toggleStage(t.dataset.collapse);
    });
    insp.addEventListener("keydown", (ev) => {
      const t = ev.target.closest("[role=tab]");
      if (!t || !["ArrowLeft", "ArrowRight"].includes(ev.key)) return;
      tab = TABS[(TABS.indexOf(tab) + (ev.key === "ArrowRight" ? 1 : TABS.length - 1)) % TABS.length];
      renderInspector(); insp.querySelector(`[data-tab="${tab}"]`)?.focus();
    });
    function goNode(id) {
      const n = defById[id];
      if (n && collapsed.has(n.stage)) { collapsed.delete(n.stage); saveCollapsed(); draw(); }
      select({ type: "node", id }, { center: true });
    }

    // ---------------------------------------------------------------- collapse
    function saveCollapsed() { store.set(LS_C, JSON.stringify([...collapsed])); $("#px-collapse").textContent = collapsed.size === def.stages.length ? "Expand all" : "Collapse all"; }
    function toggleStage(id) {
      stopReplay();
      collapsed.has(id) ? collapsed.delete(id) : collapsed.add(id);
      if (sel?.type === "node" && defById[sel.id]?.stage === id) sel = { type: "stage", id };
      saveCollapsed(); draw();
    }
    $("#px-collapse").addEventListener("click", () => {
      stopReplay();
      collapsed = collapsed.size === def.stages.length ? new Set() : new Set(def.stages.map((s) => s.id));
      if (sel?.type === "node") sel = null;
      saveCollapsed(); draw(); fitAll(260);
    });

    // ---------------------------------------------------------------- search
    function searchNodes(q) {
      q = q.toLowerCase();
      return def.nodes.filter((n) => (n.step || "").toLowerCase() === q || n.name.toLowerCase().includes(q) || (n.sub || "").toLowerCase().includes(q)
        || (n.parts || []).some((p) => p.toLowerCase().includes(q)))
        .sort((a, b) => ((b.step || "").toLowerCase() === q) - ((a.step || "").toLowerCase() === q));
    }
    let hi = 0, found = [];
    function showResults() {
      found = query.trim() ? searchNodes(query.trim()).slice(0, 8) : [];
      hi = 0;
      results.hidden = !query.trim();
      qIn.setAttribute("aria-expanded", String(!results.hidden));
      results.innerHTML = found.length ? found.map((n, i) => `<li role="option" id="px-r${i}" aria-selected="${i === hi}" data-goto="${esc(n.id)}" class="st-${n.stage}"><i></i><span class="px-mono">${esc(n.step && n.type !== "source" ? n.step : "")}</span><b>${esc(n.name)}</b><span class="px-muted">${esc(L.stageOf[n.stage].name)}</span></li>`).join("")
        : `<li class="px-none">No component matches "${esc(query)}".</li>`;
      if (found.length) qIn.setAttribute("aria-activedescendant", "px-r0"); else qIn.removeAttribute("aria-activedescendant");
    }
    function moveHi(d) {
      if (!found.length) return;
      hi = (hi + d + found.length) % found.length;
      results.querySelectorAll("li").forEach((li, i) => li.setAttribute("aria-selected", String(i === hi)));
      qIn.setAttribute("aria-activedescendant", "px-r" + hi);
    }
    qIn.addEventListener("input", () => { query = qIn.value; showResults(); applySelection(); });
    qIn.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowDown") { moveHi(1); ev.preventDefault(); }
      else if (ev.key === "ArrowUp") { moveHi(-1); ev.preventDefault(); }
      else if (ev.key === "Enter" && found[hi]) { const id = found[hi].id; clearSearch(); goNode(id); canvas.focus({ preventScroll: true }); }
      else if (ev.key === "Escape") { clearSearch(); canvas.focus({ preventScroll: true }); }
    });
    results.addEventListener("mousedown", (ev) => { const li = ev.target.closest("[data-goto]"); if (!li) return; ev.preventDefault(); const id = li.dataset.goto; clearSearch(); goNode(id); });
    function clearSearch() { query = ""; qIn.value = ""; results.hidden = true; qIn.setAttribute("aria-expanded", "false"); applySelection(); }
    qIn.addEventListener("blur", () => setTimeout(() => { if (document.activeElement !== qIn) { results.hidden = true; qIn.setAttribute("aria-expanded", "false"); } }, 120));

    // ---------------------------------------------------------------- pointer: pan, pinch, click
    const pointers = new Map();
    let drag = null, moved = false, pinch = null;
    svg.addEventListener("pointerdown", (ev) => {
      window.hideTip?.();   // a note's hover card never follows a drag
      if (ev.button !== 0 && ev.pointerType === "mouse") return;
      pointers.set(ev.pointerId, [ev.clientX, ev.clientY]);
      svg.setPointerCapture(ev.pointerId);
      moved = false;
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), k: view.k };
        drag = null;
      } else drag = { x: ev.clientX, y: ev.clientY, vx: view.x, vy: view.y };
      cancelAnimationFrame(tween);
    });
    svg.addEventListener("pointermove", (ev) => {
      if (!pointers.has(ev.pointerId)) return;
      pointers.set(ev.pointerId, [ev.clientX, ev.clientY]);
      if (pinch && pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        const r = svg.getBoundingClientRect();
        const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
        zoomAt((a[0] + b[0]) / 2 - r.left, (a[1] + b[1]) / 2 - r.top, clampK(pinch.k * d / pinch.d) / view.k);
        moved = true; return;
      }
      if (!drag) return;
      const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
      if (!moved && Math.hypot(dx, dy) < 4) return;
      moved = true; svg.classList.add("grabbing");
      if (replay) replay.userMoved = true;
      view = { ...view, x: drag.vx + dx, y: drag.vy + dy };
      applyView();
    });
    const endPointer = (ev) => {
      pointers.delete(ev.pointerId);
      if (pinch && pointers.size === 1) {   // one finger lifted after a pinch: keep panning with the other
        const [x, y] = [...pointers.values()][0];
        drag = { x, y, vx: view.x, vy: view.y };
        pinch = null;
        return;
      }
      if (pointers.size < 2) pinch = null;
      svg.classList.remove("grabbing");
      if (ev.type === "pointerup" && !moved && drag) click(ev);
      drag = null;
    };
    svg.addEventListener("pointerup", endPointer);
    svg.addEventListener("pointercancel", endPointer);
    function click(ev) {
      const t = document.elementFromPoint(ev.clientX, ev.clientY);
      const c = t?.closest("[data-collapse]");
      if (c) { toggleStage(c.dataset.collapse); return; }
      const n = t?.closest("[data-node]");
      if (walk && n && walkIds().includes(n.dataset.node)) return;   // clicking the step's own component keeps the tour
      if (walk) stopWalk();
      if (n) { if (t.closest("[data-info]")) openNote(n.dataset.node); else select({ type: "node", id: n.dataset.node }); return; }
      const e = t?.closest("[data-edge]");
      if (e) { select({ type: "edge", id: e.dataset.edge }); return; }
      const h = t?.closest(".px-shead");
      if (h) { select({ type: "stage", id: h.dataset.stage }); return; }
      select(null);
    }
    svg.addEventListener("dblclick", (ev) => {
      const dn = ev.target.closest("[data-node]");
      if (dn && defById[dn.dataset.node]?.inside && def.insides?.[defById[dn.dataset.node].inside]) { location.hash = "#inside/" + defById[dn.dataset.node].inside; return; }
      if (ev.target.closest("[data-node],[data-collapse]")) return;
      const r = svg.getBoundingClientRect(); zoomAt(ev.clientX - r.left, ev.clientY - r.top, 1.6, true);
    });
    svg.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const r = svg.getBoundingClientRect();
      if (ev.ctrlKey || ev.metaKey) zoomAt(ev.clientX - r.left, ev.clientY - r.top, Math.exp(-ev.deltaY * (ev.deltaMode ? 0.05 : 0.0022)));
      else { const m = ev.deltaMode === 1 ? 32 : 1; view = { ...view, x: view.x - (ev.shiftKey && !ev.deltaX ? ev.deltaY : ev.deltaX) * m, y: view.y - (ev.shiftKey && !ev.deltaX ? 0 : ev.deltaY) * m }; applyView(); }
    }, { passive: false });
    // hover tooltip-free highlighting: an edge thickens under the pointer
    svg.addEventListener("pointerover", (ev) => { const e = ev.target.closest?.("[data-edge]"); if (e) e.classList.add("is-hover"); });
    svg.addEventListener("pointerout", (ev) => { const e = ev.target.closest?.("[data-edge]"); if (e) e.classList.remove("is-hover"); });

    // ---------------------------------------------------------------- keyboard
    svg.addEventListener("keydown", (ev) => {
      const n = ev.target.closest?.("[data-node]"), c = ev.target.closest?.("[data-collapse]"), h = ev.target.closest?.(".px-shead");
      if (ev.key !== "Enter" && ev.key !== " ") return;
      ev.preventDefault(); ev.stopPropagation();
      if (c) toggleStage(c.dataset.collapse);
      else if (n) openNote(n.dataset.node);   // like clicking the (i)
      else if (h) select({ type: "stage", id: h.dataset.stage });
    });
    svg.addEventListener("focusin", (ev) => {
      const n = ev.target.closest?.("[data-node]");
      if (!n) return;
      const d = L.byId[n.dataset.node];
      const sx = view.x + d.x * view.k, sy = view.y + d.y * view.k;
      if (sx < 40 || sx > vw() - 40 || sy < 40 || sy > vh() - 40) centerOn(d, 200);
      // keyboard users get the same hover card as pointing at the (i): under the focused component
      const tipHtml = n.querySelector("[data-info]")?.dataset.tip;
      clearTimeout(focusTip);
      if (tipHtml && wrap.classList.contains("kbd") && window.showTip) {
        focusTip = setTimeout(() => { if (document.activeElement !== n) return; const r = n.getBoundingClientRect(); window.showTip(tipHtml, r.left - 14, r.bottom - 6); }, 220);
      }
    });
    svg.addEventListener("focusout", () => { clearTimeout(focusTip); window.hideTip?.(); });
    // the canvas focus ring shows only for keyboard users (a click on the canvas also focuses it)
    canvas.addEventListener("pointerdown", () => wrap.classList.remove("kbd"));
    function onKey(ev) {
      if (!root.isConnected) return;
      if (ev.key === "Tab") wrap.classList.add("kbd");
      const typing = /input|textarea|select/i.test(document.activeElement?.tagName || "");
      if (ev.key === "/" && !typing) { ev.preventDefault(); qIn.focus(); return; }
      if (typing || ev.metaKey || ev.ctrlKey || ev.altKey) return;
      const inside = wrap.contains(document.activeElement) || document.activeElement === document.body;
      if (!inside) return;
      const cx = vw() / 2, cy = vh() / 2;
      if (ev.key === "+" || ev.key === "=") zoomAt(cx, cy, 1.25, true);
      else if (ev.key === "-" || ev.key === "_") zoomAt(cx, cy, 0.8, true);
      else if (ev.key === "f" || ev.key === "F") fitAll(260);
      else if (ev.key === "h" || ev.key === "H") home(260);
      else if (ev.key === "Escape") { if (walk) stopWalk(); else if (replay) stopReplay(); else select(null); }
      else if (ev.key.startsWith("Arrow") && document.activeElement === canvas) {
        const s = 60; ev.preventDefault();
        view = { ...view, x: view.x + (ev.key === "ArrowLeft" ? s : ev.key === "ArrowRight" ? -s : 0), y: view.y + (ev.key === "ArrowUp" ? s : ev.key === "ArrowDown" ? -s : 0) };
        applyView();
      } else return;
    }
    document.addEventListener("keydown", onKey);

    // toolbar
    root.querySelector(".px-bar").addEventListener("click", (ev) => {
      const b = ev.target.closest("button");
      if (!b) return;
      const cx = vw() / 2, cy = vh() / 2;
      if (b.dataset.z === "in") zoomAt(cx, cy, 1.25, true);
      if (b.dataset.z === "out") zoomAt(cx, cy, 0.8, true);
      if (b.dataset.z === "reset") zoomAt(cx, cy, 1 / view.k, true);
      if (b.dataset.z === "fit") fitAll(260);
      if (b.dataset.mode) { b.dataset.mode === "replay" ? startReplay() : b.dataset.mode === "walk" ? startWalk() : (stopReplay(), stopWalk()); }
    });
    function setModeButtons(mode) { root.querySelectorAll("[data-mode]").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.mode === mode))); }

    // ---------------------------------------------------------------- replay (the only place anything moves)
    // A reconstruction of the last nightly run from its step results: components light up in dependency order and
    // dots travel along the connections that carried data that night. Steps that failed stop their dots. Real
    // timings aren't recorded, so every wave takes the same time, and the banner says so.
    function ranks() {
      const r = {}, ids = L.nodes.map((n) => n.id), inc = {};
      for (const id of ids) inc[id] = [];
      for (const e of L.edges) if (e.kind !== "feedback") inc[e.to].push(e.from);
      const get = (id, seen = new Set()) => { if (r[id] !== undefined) return r[id]; if (seen.has(id)) return 0; seen.add(id); return (r[id] = inc[id].length ? 1 + Math.max(...inc[id].map((x) => get(x, seen))) : 0); };
      ids.forEach((id) => get(id));
      return r;
    }
    function statusOf(n) {
      if (n.type === "stage") { const st = n.members.map((m) => defById[m].step && live[defById[m].step]?.status).filter(Boolean); return st.includes("fail") ? "fail" : st.includes("warn") ? "warn" : st.length ? "ok" : ""; }
      return n.step && live[n.step] ? live[n.step].status : "";
    }
    function startReplay() {
      if (!hasLive || replay) return;
      if (sel) select(null);
      clearSearch();
      setModeButtons("replay");
      const R = ranks(), max = Math.max(...Object.values(R));
      replay = { wave: -1, max, R, t0: 0, dots: [], paused: false, done: false };
      wrap.classList.add("replaying");
      for (const n of L.nodes) nodeEls[n.id].classList.add("rp-wait");
      for (const e of L.edges) edgeEls[e.id].g.classList.add("rp-wait");
      banner();
      if (reduced()) { for (let w = 0; w <= max; w++) lightWave(w); replay.done = true; banner(); return; }
      nextWave();
    }
    function lightWave(w) {
      replay.wave = w;
      for (const n of L.nodes) if (replay.R[n.id] === w) {
        const g = nodeEls[n.id]; g.classList.remove("rp-wait"); g.classList.add("rp-done");
        const st = statusOf(n); if (st) g.classList.add("rp-" + st);
      }
      for (const e of L.edges) if (replay.R[e.to] === w || (e.kind === "feedback" && replay.R[e.from] === w)) edgeEls[e.id].g.classList.remove("rp-wait");
    }
    function nextWave() {
      if (!replay) return;
      const w = replay.wave + 1;
      if (w > replay.max) { replay.done = true; banner(); return; }
      lightWave(w);
      banner();
      if (!replay.userMoved) {   // the camera follows the run down the belt until you take over
        const ys = L.nodes.filter((n) => replay.R[n.id] === w).map((n) => n.y);
        if (ys.length) animateTo({ ...view, y: vh() * 0.42 - (ys.reduce((a, b) => a + b, 0) / ys.length) * view.k }, 500);
      }
      // dots leave every component of this wave that didn't fail, toward the next ones
      const out = L.edges.filter((e) => replay.R[e.from] === w && e.kind !== "feedback" && statusOf(L.byId[e.from]) !== "fail");
      replay.dots = [];
      for (const e of out) {
        const path = edgeEls[e.id].p, len = path.getTotalLength();
        for (let i = 0; i < 3; i++) replay.dots.push({ path, len, delay: i * 120, c: el("circle", { r: 2.6, class: `px-particle st-${e.stage}` }, gParticles) });
      }
      replay.t0 = performance.now();
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(tick);
    }
    const WAVE_MS = 1100;
    function tick(now) {
      if (!replay || replay.paused) return;
      const t = now - replay.t0;
      for (const d of replay.dots) {
        const f = Math.max(0, Math.min(1, (t - d.delay) / (WAVE_MS - 260)));
        const p = d.path.getPointAtLength(f * d.len);
        d.c.setAttribute("cx", p.x); d.c.setAttribute("cy", p.y);
        d.c.setAttribute("opacity", f <= 0 || f >= 1 ? 0 : 1);
      }
      if (t < WAVE_MS) raf = requestAnimationFrame(tick);
      else { gParticles.innerHTML = ""; nextWave(); }
    }
    function banner() {
      const b = $("#px-replay");
      if (!replay) { b.hidden = true; return; }
      const names = L.nodes.filter((n) => replay.R[n.id] === replay.wave).map((n) => (n.step && n.type !== "source" ? n.step + " " : "") + n.name);
      const fails = L.nodes.filter((n) => statusOf(n) === "fail").length;
      b.hidden = false;
      b.innerHTML = `<div><b>Replay of the ${esc(fmtWhen(flow.when))} run</b>
          <span>${replay.done ? `Finished.${fails ? ` ${fails} component${fails > 1 ? "s" : ""} failed and passed nothing on.` : ""}` : `Wave ${replay.wave + 1} of ${replay.max + 1}: ${esc(names.slice(0, 3).join(", "))}${names.length > 3 ? ` and ${names.length - 3} more` : ""}`}</span>
          <span class="px-muted">Order reconstructed from step results; real timings aren't recorded.</span></div>
        <div class="px-replay-btns">${replay.done ? `<button type="button" class="px-btn" data-rp="again">Replay again</button>` : `<button type="button" class="px-btn" data-rp="pause">${replay.paused ? "Resume" : "Pause"}</button>`}<button type="button" class="px-btn" data-rp="stop">Exit replay</button></div>`;
    }
    $("#px-replay").addEventListener("click", (ev) => {
      const k = ev.target.closest("[data-rp]")?.dataset.rp;
      if (k === "stop") stopReplay();
      if (k === "again") { stopReplay(); startReplay(); }
      if (k === "pause" && replay) { replay.paused = !replay.paused; if (!replay.paused) { replay.t0 = performance.now() - 0; raf = requestAnimationFrame(tick); } banner(); }
    });
    function stopReplay() {
      if (!replay) return;
      cancelAnimationFrame(raf);
      replay = null;
      gParticles && (gParticles.innerHTML = "");
      wrap.classList.remove("replaying");
      for (const g of Object.values(nodeEls)) g.classList.remove("rp-wait", "rp-done", "rp-ok", "rp-warn", "rp-fail");
      for (const { g } of Object.values(edgeEls)) g.classList.remove("rp-wait");
      setModeButtons("arch");
      banner();
    }

    // ---------------------------------------------------------------- walk through a post (sub-maps)
    // A guided tour of real posts from the nightly summary: each step selects the component that did the work and the
    // inspector shows what that step found in this post. Nothing moves except the camera, and only on a step change.
    function walkIds() { return walk ? walkDef.nodeFor(walk.ex, walk.i).filter((id) => L.byId[id]) : []; }
    function startWalk(ex = 0) {
      if (!walkDef) return;
      stopReplay(); clearSearch();
      walk = { ex: Math.min(ex, walkDef.examples.length - 1), i: walk?.i ?? 0 };
      setModeButtons("walk");
      wrap.classList.add("walking");
      showStep(true);
    }
    function showStep(focusBar = false) {
      let ids = walkIds();
      const fold = ids.filter((id) => collapsed.has(defById[id]?.stage));
      if (fold.length) { fold.forEach((id) => collapsed.delete(defById[id].stage)); saveCollapsed(); draw(); ids = walkIds(); }
      const past = new Set();
      for (let k = 0; k < walk.i; k++) walkDef.nodeFor(walk.ex, k).forEach((id) => past.add(id));
      for (const [id, g] of Object.entries(nodeEls)) { g.classList.toggle("wk-on", ids.includes(id)); g.classList.toggle("wk-past", !ids.includes(id) && past.has(id)); }
      sel = ids[0] ? { type: "node", id: ids[0] } : null;
      applySelection();
      if (ids.length) { const ns = ids.map((id) => L.byId[id]); centerOn({ x: ns.reduce((a, n) => a + n.x, 0) / ns.length, y: ns.reduce((a, n) => a + n.y, 0) / ns.length }); }
      history.replaceState(null, "", BASE + "/walk");
      if (!inspOpen && innerWidth > 900) setInsp(true);
      $("#px-insp").scrollTop = 0;
      walkBar();
      if (focusBar) $("#px-walk").querySelector('[data-wk="next"]')?.focus({ preventScroll: true });
    }
    function walkBar() {
      const b = $("#px-walk");
      if (!walk) { b.hidden = true; b.innerHTML = ""; return; }
      const n = walkDef.steps.length;
      b.hidden = false;
      b.innerHTML = `<div><b>Walk through a post</b>
          <span>Step ${walk.i + 1} of ${n}: ${esc(walkDef.steps[walk.i].title)}</span>
          <div class="px-seg px-wk-ex" role="radiogroup" aria-label="Example post">${walkDef.examples.map((x, k) => `<button type="button" role="radio" aria-checked="${k === walk.ex}" data-wk="ex" data-ex="${k}">${esc(x.label)}</button>`).join("")}</div></div>
        <div class="px-replay-btns"><button type="button" class="px-btn" data-wk="prev" ${walk.i ? "" : "disabled"}>Back</button><button type="button" class="px-btn px-primary" data-wk="next" ${walk.i < n - 1 ? "" : "disabled"}>Next</button><button type="button" class="px-btn" data-wk="stop">Exit</button></div>`;
    }
    function walkPanel() {
      const n = walkDef.steps.length, st = walkDef.steps[walk.i];
      return `<div class="px-ihead"><div class="px-crumb st-${esc(defById[walkIds()[0]]?.stage || "")}"><i></i>Step ${walk.i + 1} of ${n} · ${esc(walkDef.examples[walk.ex].label)}</div>
          <button type="button" class="px-x" data-wk="stop" aria-label="Exit the walk" title="Exit (Esc)">×</button></div>
        <h2 class="px-ititle px-ititle-sm">${esc(st.title)}</h2>
        <div class="px-walk">${walkDef.render(walk.ex, walk.i)}</div>
        <div class="px-walk-nav"><button type="button" class="px-btn" data-wk="prev" ${walk.i ? "" : "disabled"}>Back</button><button type="button" class="px-btn px-primary" data-wk="next" ${walk.i < n - 1 ? "" : "disabled"}>Next: ${esc(walkDef.steps[walk.i + 1]?.title || "")}</button></div>`;
    }
    function stopWalk() {
      if (!walk) return;
      walk = null;
      wrap.classList.remove("walking");
      for (const g of Object.values(nodeEls)) g.classList.remove("wk-on", "wk-past");
      setModeButtons("arch");
      walkBar();
      select(null);
    }
    wrap.addEventListener("click", (ev) => {
      const b = ev.target.closest("[data-wk]");
      if (!b || !walk) return;
      const k = b.dataset.wk;
      if (k === "stop") { stopWalk(); return; }
      if (k === "ex") { walk.ex = +b.dataset.ex; showStep(); $("#px-walk").querySelector(`[data-ex="${walk.ex}"]`)?.focus({ preventScroll: true }); return; }
      if (k === "prev" && walk.i > 0) walk.i--;
      if (k === "next" && walk.i < walkDef.steps.length - 1) walk.i++;
      const inPanel = insp.contains(b);
      showStep();
      (inPanel ? insp : $("#px-walk")).querySelector(`[data-wk="${k}"]:not([disabled])`)?.focus({ preventScroll: true });
    });

    // ---------------------------------------------------------------- start
    const onResize = () => { fitHeight(); drawMini(); applyView(); };
    addEventListener("resize", onResize);
    draw();
    saveCollapsed();
    home(0);
    const want = decodeURIComponent(location.hash.slice(BASE.length + 1).split("/")[0] || "").trim();
    if (want === "walk" && walkDef) startWalk();
    else if (want) {
      const n = defById[want] || def.nodes.find((m) => m.step === want && m.type !== "source") || def.nodes.find((m) => m.step === want);
      if (n) goNode(n.id);
    }
    return () => {
      document.removeEventListener("keydown", onKey);
      removeEventListener("resize", onResize);
      cancelAnimationFrame(raf); cancelAnimationFrame(tween);
      clearTimeout(focusTip); window.hideTip?.();
    };
  }

  window.ScripExplorer = { mount, layout };
})();
