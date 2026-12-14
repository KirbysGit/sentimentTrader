// Scrip: inside a source (System > Pipeline > "Look inside" on Reddit, Alpaca news or the social archive).
//
// The sub-map itself is data in dashboard/pipeline.js (`insides`), drawn by the same explorer as the main map. This file
// fills it from the nightly summary: live counts on each feed, the newest posts, comments and headlines in the
// inspector, and the "Walk through a post" tour: real posts from the last few days, each step showing what the code
// found in that post (sources.inside.trace, built by backend/src/n_dashboard/inside.py with the nightly's own code).
// Everything here is a nightly snapshot, never live, and display only.
(function () {
  "use strict";
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const int = (v) => (v === null || v === undefined || isNaN(v) ? "–" : Math.round(v).toLocaleString());
  const sign = (v, d = 2) => (v === null || v === undefined ? "–" : (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d));
  const when = (iso) => { const d = new Date(iso); return isNaN(d) ? "" : d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }); };
  const day = (iso) => { const d = new Date(String(iso).length <= 10 ? iso + "T12:00:00" : iso); return isNaN(d) ? "" : d.toLocaleDateString(undefined, { month: "short", day: "numeric" }); };
  const tk = (t) => `<span class="px-tk">${esc(t)}</span>`;
  const list = (xs) => xs.length <= 1 ? xs.join("") : xs.slice(0, -1).join(", ") + " and " + xs[xs.length - 1];

  // a value on a fixed scale (tone -1..+1 or an amount 0..1): a hairline bar with a tick, plus the number in words
  function scale(v, lo, hi, left, right) {
    if (v === null || v === undefined) return `<p class="px-muted">No score.</p>`;
    const f = Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
    return `<div class="px-scale" role="img" aria-label="${esc(sign(v))} on a scale from ${lo} (${left}) to ${hi} (${right})">
      <div class="bar${lo < 0 ? " mid" : ""}"><i style="left:calc(${(f * 100).toFixed(1)}% - 1px)"></i></div>
      <div class="ends"><span>${lo} ${esc(left)}</span><span>${hi} ${esc(right)}</span></div></div>`;
  }
  const toneWord = (v) => v === null || v === undefined ? "" : v >= 0.3 ? "positive" : v <= -0.3 ? "negative" : "close to neutral";
  const amountWord = (v) => v === null || v === undefined ? "" : v >= 0.6 ? "high" : v >= 0.3 ? "some" : "low";

  function postCard(p, sub) {
    return `<div class="px-post">
      <div class="px-post-meta"><span>r/${esc(sub)}</span><span>·</span><span>${esc(when(p.at))}</span><span>·</span><span>${int(p.score)} points</span><span>·</span><span>${int(p.comments)} comments</span>${p.flair ? `<span>·</span><span>${esc(p.flair)}</span>` : ""}</div>
      <div class="px-post-title">${esc(p.title)}</div>
      ${p.body ? `<div class="px-post-body">${esc(p.body)}</div>` : ""}
      ${p.url ? `<a href="${esc(p.url)}" target="_blank" rel="noopener noreferrer">Open on Reddit</a>` : ""}</div>`;
  }
  function feedList(rows, f) {
    return rows?.length ? `<ul class="px-feedlist">${rows.map(f).join("")}</ul>` : `<p class="px-muted">Nothing in last night's summary.</p>`;
  }

  // ------------------------------------------------------------------ the walk: one renderer per step key
  function renderStep(t, key, D, def) {
    const tks = t.tickers || {}, kept = tks.kept || [];
    const reader = (j) => (t.readers || []).find((r) => r.judge === j) || {};
    const stateLine = (r) => r.state === "stored" ? "Score as stored by the nightly." : r.state === "recomputed" ? "Recomputed with the same rules the nightly uses (plain rules give the same answer)." : "Not read yet: the model readers work through new posts newest-first within 20 minutes a night, so a post can wait a night or two.";
    switch (key) {
      case "where": {
        const core = t.tier === "core";
        return `<p>${esc(t.why || "")}</p>${postCard(t, t.sub)}
          <p>r/${esc(t.sub)} is ${core ? "one of the 7 subreddits read at 6 PM for the live inputs, so this post goes through every step below." : "one of the 15 stored-only subreddits, so it is kept for research and shown on Sources, not read for the live inputs."}</p>`;
      }
      case "collected":
        return `<p>The 6 PM collector asked Reddit for new posts since the last run and got this one with up to 20 of its comments. The wider archive collector stored it too, whole, and comes back the next night for up to 60 comments.</p>
          <dl class="px-kv"><dt>Posted</dt><dd>${esc(when(t.at))}</dd><dt>Score</dt><dd>${int(t.score)} points, ${int(t.comments)} comments</dd>
            <dt>Body</dt><dd>${int(t.body_chars)} characters</dd><dt>Read by the readers</dt><dd>title + the first ${int(t.read_chars)} characters</dd></dl>
          <p class="px-muted">Score and comments here are what the archive saw that night. The posts table keeps the highest score seen later, one reason engagement can't yet be measured as it grew.</p>`;
      case "finder": {
        function scopeNote(k) {
          const kept = k.kept || [], night = k.nightly;
          const same = night && night.length === kept.length && night.every((x) => kept.includes(x));
          return `<p class="px-muted">This walk reads the title and body. The nightly also reads the top comments collected with the post, so a stock named only in the comments shows up there, not here.${
            night ? (same ? " The nightly kept the same names." : ` The nightly kept: ${night.length ? list(night.map(tk)) : "none"}.`) : ""}</p>`;
        }
        const found = tks.found || [];
        return `<p>${tks.method === "live" ? "The same finder the nightly runs, step by step on this post." : "The full finder wasn't available when this summary was built, so this uses the lighter reader from the Sources page ($cashtags and capitals only)."}</p>
          <h4>Candidates</h4>${found.length ? `<ul class="px-chips">${found.map((f) => `<li>${tk(f.sym)}<span class="px-muted">${esc(f.how)}</span></li>`).join("")}</ul>` : `<p class="px-muted">No listed symbol or company name in this post.</p>`}
          ${scopeNote(tks)}
          ${tks.stopped?.length ? `<h4>On the stop list</h4><ul class="px-chips">${tks.stopped.map((s) => `<li class="drop">${tk(s)}</li>`).join("")}</ul>` : ""}
          ${Object.keys(tks.boost || {}).length ? `<h4>How strongly it is about each</h4><dl class="px-kv">${Object.entries(tks.boost).map(([s, v]) => `<dt>${tk(s)}</dt><dd>${esc(v)}${(tks.weak || []).includes(s) ? ' <span class="px-muted">too weak next to the others, dropped</span>' : ""}</dd>`).join("")}</dl>
            <p class="px-muted">Strength grows with each mention, a mention in the title, a $cashtag and stock words nearby. A candidate is kept at 2 or more, or within 70% of the strongest.</p>` : ""}`;
      }
      case "gate": {
        const g = tks.gate || [];
        const out = g.filter((x) => !x.kept).map((x) => x.sym);
        return `<p>Every surviving candidate is checked once more: is the post really about the stock, or is it a word that looks like one?</p>
          ${g.length ? `<ul class="px-verdicts">${g.map((x) => `<li>${tk(x.sym)}<span class="v ${x.kept ? "kept" : "drop"}">${x.kept ? "kept" : "thrown out"}</span><span>${esc(x.why)}</span></li>`).join("")}</ul>` : `<p class="px-muted">Nothing reached the check.</p>`}
          <p>${kept.length ? `This post counts for ${list(kept.map(tk))}.` : "This post counts for no stock, so it adds to no number."}${out.length ? ` ${list(out.map(tk))} ${out.length > 1 ? "were" : "was"} thrown out.` : ""}</p>`;
      }
      case "oldsent": {
        const o = t.old_sentiment || {}, rows = Object.entries(o.per_ticker || {});
        return `<p>This was the whole analysis in the first SentimentTrader: the words around each mention, scored by one model chosen per subreddit. For r/${esc(t.sub)} that is <b>${esc(o.model || "the default model")}</b>.</p>
          ${rows.length ? rows.map(([s, v]) => `<h4>${tk(s)}: ${esc(sign(v))} (${toneWord(v)})</h4>${scale(v, -1, 1, "negative", "positive")}`).join("")
            : `<p class="px-muted">No stored score for this post yet: the 6 PM run scores posts as it collects them, and this one ${kept.length ? "may have arrived through the archive fill" : "names no stock"}.</p>`}
          <p>It still runs and still feeds the Reddit input (sentiment weighted by engagement), but it is now one reader among six, graded like the rest.</p>`;
      }
      case "vader": {
        const r = reader("vader");
        return `<p>A fixed list of positive and negative words, with rules for "not" and "very". The cheapest reader, and the yardstick: a model that can't beat it isn't worth running.</p>
          ${r.tone !== null && r.tone !== undefined ? `<h4>Tone ${esc(sign(r.tone))} (${toneWord(r.tone)})</h4>${scale(r.tone, -1, 1, "negative", "positive")}` : `<p class="px-muted">No VADER score for this post in the summary.</p>`}
          <p class="px-muted">${esc(stateLine(r))} It reads "short" or "puts" as plain words, not as bets.</p>`;
      }
      case "hype": {
        const h = t.hype_rules || {};
        return `<p>Counts hype against substance and gives the hype share, 0 (all substance) to 1 (all hype). The thesis: hype and real information move the crowd differently.</p>
          ${h.hype !== null && h.hype !== undefined ? `<h4>Hype ${esc(h.hype.toFixed(2))} (${amountWord(h.hype)})</h4>${scale(h.hype, 0, 1, "substance", "hype")}` : `<p class="px-muted">Neither hype nor substance words: no opinion.</p>`}
          <h4>Counted as hype</h4>${h.hype_words?.length ? `<ul class="px-chips">${h.hype_words.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>` : `<p class="px-muted">None.</p>`}
          <h4>Counted as substance</h4>${h.substance_words?.length ? `<ul class="px-chips">${h.substance_words.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>` : `<p class="px-muted">None.</p>`}`;
      }
      case "slang": {
        const s = t.slang || {};
        const names = { bull: "bullish memes", bear: "bearish memes", loss: "loss memes", meme: "crowd identity", sarcasm: "sarcasm", dd: "research words", lean_bull: "plain bullish words", lean_bear: "plain bearish words" };
        const fired = Object.entries(s.fired || {});
        return `<p>First it rewrites the post the way the crowd means it: emoji become words, stretched letters are squashed, crowd spellings are fixed, and $tickers are masked so a ticker can't read as a meme. This is what it actually reads:</p>
          <div class="px-post"><div class="px-post-body">${esc(s.normalized || "")}</div></div>
          <h4>What fired</h4>${fired.length ? `<dl class="px-kv">${fired.map(([c, ws]) => `<dt>${esc(names[c] || c)}</dt><dd>${ws.map(esc).join(", ")}</dd>`).join("")}</dl>` : `<p class="px-muted">No meme language.</p>`}
          <h4>Meme amount ${s.intensity === null || s.intensity === undefined ? "–" : esc(s.intensity.toFixed(2))} (${amountWord(s.intensity)})</h4>${scale(s.intensity, 0, 1, "none", "emoji wall")}
          <h4>Meme direction ${esc(sign(s.direction))}</h4>${s.direction === null || s.direction === undefined ? `<p class="px-muted">Too few directional memes to call.</p>` : scale(s.direction, -1, 1, "bearish", "bullish")}
          <dl class="px-kv"><dt>Sarcasm</dt><dd>${s.sarcasm ? "yes: the direction is halved" : "no marker"}</dd><dt>Reads as research</dt><dd>${s.dd ? "yes" : "no"}</dd></dl>`;
      }
      case "models": {
        const f = reader("finbert"), w = reader("wsb");
        const one = (r, about) => `<h4>${esc(r.name || "")}${r.tone !== null && r.tone !== undefined ? `: ${esc(sign(r.tone))} (${toneWord(r.tone)})` : ""}</h4>
          <p class="px-muted" style="margin-top:0">${esc(about)}</p>${r.tone !== null && r.tone !== undefined ? scale(r.tone, -1, 1, "negative", "positive") : ""}<p class="px-muted">${esc(stateLine(r))}</p>`;
        return `<p>Two language models read the same title and body. Tone is the chance of positive minus the chance of negative.</p>
          ${one(f, "Trained on financial news.")}${one(w, "Trained on financial tweets, then on wallstreetbets posts.")}
          <p class="px-muted">Three more readers (a conviction model, a zero-shot model and a small LLM) were tried and benched for misreading posts; they don't read anything now.</p>`;
      }
      case "numbers": {
        const eng = (t.score || 0) + 3 * (t.comments || 0);
        if (!kept.length) return `<p>This post named no stock that passed the check, so it adds to no number. It is still stored whole in the archive.</p>`;
        const s = t.slang || {};
        return `<p>A post only matters once it is a number per stock per day, lined up with what the price did next. For ${list(kept.map(tk))} on ${esc(day(t.at))}, this post adds:</p>
          <h4>Reddit input</h4><ul class="px-list"><li>1 more post mentioning it, against its own 20-day normal</li><li>engagement ${int(eng)} (score + 3 × comments)</li>
            <li>${Object.keys(t.old_sentiment?.per_ticker || {}).length ? "its old-model sentiment, weighted by that engagement" : "no sentiment (no stored score)"}</li><li>r/${esc(t.sub)} toward how many subreddits talk about it</li></ul>
          <h4>Reader inputs</h4><p style="margin-top:0">Each reader's tone or hype joins the stock's 5-day average, weighted by engagement, and the same times its unusual attention.</p>
          <h4>Crowd inputs</h4><ul class="px-list"><li>speed-up of posts and subreddit spread${t.tier === "core" ? "" : ""}</li><li>viral meme: meme amount ${s.intensity === null || s.intensity === undefined ? "–" : esc(s.intensity.toFixed(2))} × engagement</li>
            <li>${s.dd ? "counts toward the research share" : "not a research post"}${s.sarcasm ? "; counts toward the sarcasm share" : ""}</li></ul>`;
      }
      case "used": {
        const I = D?.inputs || {}, P = D?.picks || {};
        const pass = I.counts ? (I.counts.PASS || 0) : null;
        const total = I.counts ? Object.values(I.counts).reduce((a, b) => a + b, 0) : null;
        const passing = (I.top || []).filter((r) => r.status === "PASS").map((r) => r.feature);
        // nlp_<judge> sources carry news-only numbers too (news_tone_5d...): those say nothing about Reddit posts
        const social = passing.filter((f) => /^(reddit|nlp_|crowd)/.test(f) && !/^nlp_[^.]*\.news_/.test(f));
        const verdict = pass === null ? "Tonight's test results weren't in this summary."
          : pass === 0 ? `No input passes the test tonight (0 of ${int(total)}), so ${P.holding_spy === false ? "nothing from Reddit votes" : "the book holds SPY"} and this post changed no trade.`
          : social.length ? `${int(pass)} of ${int(total)} inputs pass, including ${list(social.map(tk))}, so numbers built from posts like this one vote on tonight's picks.`
          : `${int(pass)} of ${int(total)} inputs pass, none of them from Reddit, so this post changed no trade.`;
        return `<p>Every number above is tested each night: does a higher value line up with the stock beating SPY over the next 5 trading days, on months the test never saw? Only a number that clears the bar gets a vote.</p>
          <div class="px-use"><b>${esc(verdict)}</b></div>
          <h4>What happened to this post</h4>
          <dl class="px-kv"><dt>Used for a trade</dt><dd>${social.length ? "through the passing inputs above" : "no, not tonight"}</dd>
            <dt>Tested every night</dt><dd>its mention, engagement, sentiment, tone, hype and spread, as part of each stock's numbers</dd>
            <dt>Stored only</dt><dd>the whole text, its comments and the author id, for research after June 2027</dd>
            <dt>Shown only</dt><dd>its subreddit's voice and names on the Sources page</dd>
            <dt>Thrown out</dt><dd>${(tks.gate || []).filter((x) => !x.kept).length ? list((tks.gate || []).filter((x) => !x.kept).map((x) => tk(x.sym))) + ": words that only looked like tickers" : "nothing"}</dd></dl>`;
      }
      case "stored":
        return `<p>Beyond the numbers, the archive keeps the whole post, its comments (fetched the next night) and the author id (never the name), so later research can ask who is talking and how a story spreads. It feeds nothing until the locked test period ends in June 2027.</p>
          <h4>Theme tags on this post</h4>${t.tags?.length ? `<ul class="px-chips">${t.tags.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : `<p class="px-muted">None.</p>`}
          <p class="px-muted">Tags describe style, not truth: meme, dd (research), hype, sarcasm, news, question, loss, gain.</p>
          <p>That is the whole path. <a class="px-link" href="#sources/reddit/${esc(t.sub)}">See r/${esc(t.sub)} on the Sources page</a></p>`;
    }
    return "";
  }

  // ------------------------------------------------------------------ the page
  function page(root, D, mount) {
    const key = (location.hash.slice(1).split("/")[1] || "").trim();
    const P = window.SCRIP_PIPELINE;
    const base = P?.insides?.[key];
    if (!base) { root.innerHTML = `<div class="loading">No inside view called "${esc(key)}". <a href="#flow">Back to the pipeline</a></div>`; return null; }
    const S = D?.sources || {}, IN = S.inside || {}, R = S.reddit || {};
    const subs = Object.fromEntries((R.subs || []).map((s) => [s.key, s]));
    const def = JSON.parse(JSON.stringify(base));
    def.statusWords = P.statusWords; def.notesReviewed = P.notesReviewed;
    // live counts on the feeds (the definition's own `sub` stays when the summary has none)
    for (const n of def.nodes) {
      if (key === "reddit" && n.type === "feed" && subs[n.key]) n.sub = `${int(subs[n.key].posts_3d)} posts in 3 days`;
      if (key === "social" && n.key === "reddit" && R.posts_3d !== undefined) n.sub = `${int(R.posts_3d)} posts in 3 days`;
      if (key === "social" && n.key === "stocktwits" && S.stocktwits?.messages_3d !== undefined) n.sub = `${int(S.stocktwits.messages_3d)} messages in 3 days`;
      if (key === "social" && n.key === "bluesky" && S.bluesky?.posts_3d !== undefined) n.sub = `${int(S.bluesky.posts_3d)} posts in 3 days`;
      if (key === "news" && n.key === "alpaca" && S.news?.headlines_3d !== undefined) n.sub = `${int(S.news.headlines_3d)} headlines in 3 days`;
    }
    const asOf = R.as_of || S.prices_through;
    const snap = `<p class="px-asof-line">From the nightly summary${asOf ? ` (through ${esc(day(asOf))})` : ""}. Not live: Scrip updates once a night.</p>`;

    function panel(id) {
      const n = def.nodes.find((m) => m.id === id);
      if (!n) return "";
      if (key === "reddit" && n.type === "feed") {
        const s = subs[n.key];
        const posts = IN.reddit_posts?.[n.key] || [], coms = IN.reddit_comments?.[n.key] || [];
        if (!s && !posts.length) return `<p class="px-does">No numbers for r/${esc(n.name.slice(2))} in this summary yet.</p>`;
        return `${s ? `<dl class="px-kv"><dt>Last 3 days</dt><dd>${int(s.posts_3d)} posts by ${int(s.authors_3d)} people${s.vs_normal ? `, ${esc(s.vs_normal.toFixed(1))}× its normal` : ""}</dd>
            ${s.voice?.sentence ? `<dt>Voice</dt><dd>${esc(s.voice.sentence)}</dd>` : ""}
            ${s.popular?.length ? `<dt>Talking about</dt><dd>${s.popular.map((p) => tk(p.ticker)).join(", ")}</dd>` : ""}</dl>` : ""}
          <a class="px-btn px-wide px-view" href="#sources/reddit/${esc(n.key)}">Open r/${esc(n.name.slice(2))} on Sources</a>
          <h4>Newest posts</h4>${feedList(posts, (p) => `<li><div class="t">${p.url ? `<a href="${esc(p.url)}" target="_blank" rel="noopener noreferrer">${esc(p.title)}</a>` : esc(p.title)}</div>${p.excerpt ? `<div class="x">${esc(p.excerpt)}</div>` : ""}
            <div class="m"><span>${esc(when(p.at))}</span><span>${int(p.score)} points · ${int(p.comments)} comments</span>${p.tickers?.length ? `<span>${p.tickers.map(tk).join(" ")}</span>` : ""}</div></li>`)}
          <h4>Newest comments</h4>${feedList(coms, (c) => `<li><div class="t">${esc(c.text)}</div><div class="m"><span>${esc(when(c.at))}</span><span>${int(c.score)} points</span></div></li>`)}
          ${snap}`;
      }
      if (key === "news" && n.key === "alpaca") {
        return `<h4>Newest headlines</h4>${feedList(IN.headlines, (h) => `<li><div class="t">${esc(h.headline)}</div><div class="m"><span>${esc(when(h.at))}</span>${h.source ? `<span>${esc(h.source)}</span>` : ""}${h.tickers?.length ? `<span>${h.tickers.map(tk).join(" ")}</span>` : ""}</div></li>`)}${snap}`;
      }
      if (key === "social" && (n.key === "stocktwits" || n.key === "bluesky")) {
        const rows = IN[n.key] || [];
        return `<h4>Newest ${n.key === "stocktwits" ? "messages" : "posts"}</h4>${feedList(rows, (r) => `<li><div class="t">${esc(r.text)}</div><div class="m"><span>${esc(when(r.at))}</span>${r.label ? `<span>labelled ${esc(r.label)} by its author</span>` : ""}${r.tickers?.length ? `<span>${r.tickers.map(tk).join(" ")}</span>` : ""}</div></li>`)}
          <p class="px-muted">Text and tickers only: no names or handles are shipped.</p>${snap}`;
      }
      if (key === "social" && n.key === "reddit") return `<a class="px-btn px-wide px-inside" href="#inside/reddit">See the 22 subreddits and how a post is read</a>`;
      if (n.id === "picks" || n.id === "scoring" || n.id === "nscoring") {
        const I = D?.inputs || {};
        if (!I.counts) return "";
        const pass = I.counts.PASS || 0, total = Object.values(I.counts).reduce((a, b) => a + b, 0);
        return `<div class="px-use"><b>Tonight: ${int(pass)} of ${int(total)} inputs pass.</b> ${D?.picks?.holding_spy ? "The book holds SPY." : ""}</div>`;
      }
      return "";
    }
    function intro() {
      const t = key === "reddit" ? IN.trace || [] : [];
      return `<p class="px-does">${esc(def.intro)}</p>
        ${key === "reddit" ? (t.length ? `<a class="px-btn px-wide px-inside" href="#inside/reddit/walk">Walk through a real post, step by step</a>`
          : `<p class="px-muted">The walk through a real post appears after the next nightly run.</p>`) : ""}
        ${base.sources ? `<a class="px-btn px-wide px-view" href="${esc(base.sources)}">Open the Sources page</a>` : ""}
        ${def.then ? `<h4>What changed from the first SentimentTrader</h4>
          <table class="px-then"><thead><tr><th scope="col"></th><th scope="col">Then</th><th scope="col">Now</th></tr></thead>
          <tbody>${def.then.map(([k, a, b]) => `<tr><td>${esc(k)}</td><td>${esc(a)}</td><td>${esc(b)}</td></tr>`).join("")}</tbody></table>` : ""}
        <h4>How to read it</h4><p class="px-muted" style="margin-top:0">${key === "reddit" ? "Select a subreddit or step" : key === "news" ? "Select the feed or a step" : "Select a platform or step"} to see what it is, its newest ${key === "news" ? "headlines" : "posts"} and its honest status. ${snap}</p>`;
    }
    const trace = key === "reddit" ? (IN.trace || []) : [];
    const walk = base.walk ? {
      examples: trace.map((x) => ({ label: x.label })), steps: base.walk,
      nodeFor: (ex, i) => (base.walk[i].nodes || [base.walk[i].node]).map((id) => id === "$sub" ? "r_" + trace[ex].sub : id),
      render: (ex, i) => renderStep(trace[ex], base.walk[i].key, D, def),
    } : null;
    const parent = P.nodes.find((m) => m.id === base.parent);
    return mount(root, { def, base: "#inside/" + key, crumb: { label: "Pipeline", href: "#flow/" + (parent?.step && P.nodes.filter((m) => m.step === parent.step).length === 1 ? parent.step : base.parent), title: base.name },
      panel, intro, walk });
  }

  window.ScripInside = { page, renderStep };
})();
