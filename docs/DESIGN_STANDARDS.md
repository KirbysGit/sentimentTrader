# Cense design standards

The visible product is **Cense** (formerly Scrip; dashboard in `dashboard/`, brand kit in `dashboard/brand/`). Cense
should feel like a simplified financial terminal a research desk keeps open all day: quiet, dense where it matters,
and honest about what it knows. It is a research workspace, not a trading app pretending to know the future. This page is the checklist every interface change is held to. The design review panel
(`backend/scripts/review/panel.py`) gives it to the reviewers whenever a pull request touches `dashboard/`.

Last updated: 2026-12-21 (Cense identity and Carbon theme from the Cense brand handoff v0.1, which replaces Scrip Glacier; 2026-12-14 Emails section; 2026-12-13 Motion and Company logos sections; first version 2026-12-11, written with the Pipeline Explorer).

## Principles

1. **Complexity lives inside components, not in the interface.** At a distance the screen is simple; detail appears
   when you select, open or zoom into something.
2. **Every pixel carries information.** Decoration that says nothing (a glow, a gradient, an icon next to a word that
   already says it) is removed.
3. **Never imply what isn't true.** Nothing animates as if it were running unless it is (or it is an explicitly
   labeled replay). Nothing looks live when it is a nightly snapshot. Illustrative or proposed parts are labeled so.
4. **Color has a job, and only one.** Antique brass is the brand, the selection and the primary series. Green and red
   mean outcomes (returns) or, in operational views, failure; zero is neutral. Amber is a warning, not a failure.
   Benchmark lines are steel. Stage colors identify where something sits in the pipeline. Nothing else gets a hue.
5. **The brand kit is the source of truth.** Tokens from `brand/carbon.css`, logos from the supplied SVGs, the
   "Cense" casing (capital C). Never redraw the logo or invent new brand colors.
6. **One dominant task per page.** Design the workflow first, then the layout. Vary composition by task; don't
   stamp the same card grid on every page.

## Anti-patterns ("AI slop") to reject

A change that adds any of these should be sent back, unless the pull request explains why this case is different.

| Anti-pattern | Why it fails | Do instead |
|---|---|---|
| Glows, neon outlines, blurred colored shadows | Reads as a template, lowers contrast, hides real status | 1px hairline borders; a selected item gets a 1.5px accent border |
| Gradients on everything (buttons, cards, text, backgrounds) | Noise | Flat surfaces. Depth comes from surface contrast (recessed / page / surface / elevated); a soft shadow only on overlays |
| Metallic textures, shine or drop shadows on the brass mark | Turns a calm brand into a casino | Flat brass from the token; the mark is never decorated |
| Giant icons, icon-in-a-circle feature tiles | Wastes space, says nothing the label doesn't | 14-18px line icons only where they speed scanning; usually just a word |
| Emoji in the interface | Inconsistent rendering, unserious | Words, or a small drawn shape (dot, diamond) with a label |
| Generic card grids (three equal cards with an icon, title and blurb), panels nested in panels | Hides hierarchy, everything weighs the same | Open regions with hairline dividers, an open metric strip, tables and lists; group by meaning |
| Invented insights, fictional explanations, charts for decoration, unexplained badges | Breaks trust | Real numbers and source-backed observations; mockup figures are never data |
| Decorative animation (floating, pulsing, shimmering, parallax, looping particles, count-ups) | Implies activity that isn't happening; distracting | Motion only for a state change (150-200 ms), the one-time data reveal listed under "Motion" (first view of a page, never looping, real values only), or a labeled replay; respect `prefers-reduced-motion` |
| Fake "live" signals (pulsing dots, tickers, "real-time" badges on nightly data) | Untrue: Cense updates once a night | State the data's time: "Prices through the Dec 10 close" |
| Glassmorphism, heavy blur, frosted panels | Low contrast, slow, dated | Opaque surfaces from the token scale |
| Oversized rounded corners and pill-shaped everything | Toy-like | 4-10px radius; pills only for status |
| Hero banners, marketing copy, exclamation marks, "Unlock insights" | This is a tool, not a landing page | Plain, specific sentences; numbers first |
| Alarmist wording and red for anything unusual | Colin dislikes it; desensitizes real problems | "warning" for one bad input, "failed" only for a crash or empty feed |
| Color as the only signal | Fails color-blind users and grayscale | Every status has a word or a shape as well |
| Rainbow categorical palettes for more than ~6 groups | Unreadable | Position, labels, or one hue with lightness steps |
| Placeholder or invented numbers shown as real | Breaks trust | Empty state that says what will appear and when; demo mode is bannered |
| Lorem-ipsum-style filler text and generic labels ("Data", "Info", "Details") | Says nothing | Name the actual thing: "Receives", "Sends", "Last 14 nights" |
| Modals for reading detail | Lose your place | A persistent side inspector or an inline expand |
| Centered everything, huge whitespace with tiny content | Template look, low density | Left-aligned text, a consistent 4/8 px spacing scale, content-led widths |
| Multiple competing accent colors in one view | No hierarchy | One accent (brass) for interaction and selection; stage tints only inside the pipeline view |
| Ivory text on a brass button | Low contrast, looks cheap | Dark text on brass (`--on-accent`, 7.1:1) |

## Rules of thumb

- **Type.** One sans (Inter / system), one mono for step numbers, tickers and code paths. Body 13-14 px, data labels
  12 px, section headings 16-18 px, page headings 24-28 px, key metrics 28-36 px by importance. Tabular, aligned,
  signed numbers for any figure that changes. No serif (the handoff mockups drift into one; ignore it).
- **Layout.** 24-36 px desktop gutters (28 by default); overview-style pages max 1400 px, research and system pages
  full width. Panels 6-8 px radius, controls 6 px.
- **Spacing.** Multiples of 4 px. Hairlines (`--hair`, `--border`) separate; shadows are rare and soft.
- **Contrast.** Body text at least 4.5:1 on its surface, in both dark and light themes. Stage colors are for
  accents and tints; text on them uses the ink tokens.
- **Status.** ok / warning / failed only, with a word or shape. "ok" reads calm (a brass check or neutral), not
  celebratory.
- **Selection.** A brass underline or a subtle brass tint (`--selection`) plus a non-color cue (bold text,
  `aria-current`). Keyboard focus is a 2 px champagne ring (`--focus`).
- **Motion.** 150-200 ms ease for state changes. Longer motion is allowed only as a one-time *reveal* of data
  (see "Motion" below) or when user-started (replay) and stoppable. All of it stops under `prefers-reduced-motion`.
- **Empty and error states** say what is missing, why, and when it will appear. Never a blank panel.
- **Keyboard.** Everything clickable is reachable with Tab and has a visible focus ring; Esc closes or clears.
- **Light theme** is checked for every change, not only dark.
- **Explaining a component.** Plain-language notes live behind a small line (i) (hover for one sentence, click for
  the full note in the inspector), never as paragraphs on the canvas. Notes are written for a non-quant: no
  t-stats or jargon, and the status is honest ("no edge yet", not "promising").

## Cense brand (from the Cense brand and product handoff v0.1, 2026-12-20)

- **Name.** Cense, pronounced like "sense": making sense of markets. Sibling of Centi (money) under Cero. Tone:
  curious, precise, calm, personable; no fintech hype, generic AI language or promises of returns. The paired lines
  ("Make sense of the markets", "Centi counts. Cense connects.") are proposed, not a required lockup, and never on
  every screen.
- **Mark.** The thinking coin: a brass ring with two solid brain hemispheres and a straight gap between them. Use the
  supplied SVGs only: `cense-horizontal-dark.svg` in the dark nav (brass mark, ivory lettering), `-light` for light
  (brass + graphite), `cense-symbol-*` under 720 px, `cense-stacked-*` on the unlock screen, `app-*` for icons,
  mono and all-brass only for constrained or special uses. Horizontal logo 28-32 px tall, mark at least 24 px,
  clear space at least a quarter of the mark's diameter. No tile around the mark in the nav, no crop, stretch,
  metal effect or shadow. The clay mascot is a possible later extension, not used now.
- **Carbon tokens** (`brand/carbon.css`, mapped in `style.css`): canvas `#151719`, nav `#191C1E`, panel `#1C1F21`,
  elevated `#232628`, recessed `#121416`; border `#34383A`, strong `#555B5E`; text `#F0EDE6`, secondary `#B1B3AF`,
  muted `#939995`; brass `#BBA060`, champagne `#D8C6A0`; positive `#79BF9B`, negative `#D78282`, warning `#E3B56F`,
  benchmark `#949FA7`. All text pairs pass 4.5:1 (`brand/carbon-contrast.md`).
- **Light theme is provisional.** The kit approves parchment `#F6F1E7` + ink `#20252C` + brass for the logo only.
  The site's light switch uses parchment surfaces, ink text and a darker brass `#7D6428` for links (5.0:1); brass
  `#BBA060` on parchment is 2.2:1, so it is never text. Revisit when a light application is approved.
- **Charts.** Primary line brass, benchmark steel, then distinct muted hues (`--s3`..`--s8`) only when a chart truly
  has more series. Every chart names its units, time range and benchmark window; no invented sparklines.
- **Interconnection.** Every meaningful ticker, event, signal or decision links to its context (Overview warning to
  Portfolio, research line to Research, any row to its detail). No dead ends; back keeps the reader's place.
- **References.** The handoff's mockup images are direction, not specs or data: their figures, labels and chart
  paths are often wrong, and some hold private holdings, so they are never published or committed.

## Motion

Motion in Cense either **reveals data that just arrived** or **confirms a state change**. It never suggests activity.

| Allowed | Where | Timing |
|---|---|---|
| Page fade + 4 px rise on a tab change | `#page` | 220 ms |
| Sections arrive in reading order | first visit of a page | 50 ms apart, 320 ms each |
| Key numbers fade up (at their real value; never counted up from zero) | first visit of a page (hero, stat tiles) | 400 ms |
| Chart lines draw left to right, end labels follow | first visit of a page only (a range change redraws in place) | 800 ms |
| Bars grow from their left edge | first visit | 600 ms |
| Active-tab marker slides to the new tab | top navigation | 200 ms |
| Hover: row tint, arrow nudges 2 px | rows, "→" links | 120-150 ms |

- A reveal plays **once per page per visit**. A theme switch, resize, re-sort or re-render never replays it.
- Nothing loops, pulses or shimmers. The loading skeleton is static: it shows the page's shape, not activity.
- A number is only ever shown at its real value: no count-ups through values the data never had. The value is in
  the HTML from the start, so reduced motion, no JavaScript and screen readers get it too.
- The Pipeline Explorer keeps its own rule: dots move only in Replay.

## Company logos

- A logo appears only **beside a ticker**, in a 20 px tile (18 px inline in a sentence, 24-28 px as a heading),
  with the ticker text always next to it. It never replaces the ticker.
- Logos are the one place brand colors other than Cense's appear: they identify a company, so they are not
  recolored. Everything around them stays neutral (the tile is `--surface-2` in dark, white in light).
- Missing logo (funds, ETFs, crypto, small names): a two-letter monogram in the mono font, `--ink-2` on the same
  tile. Never a colored or generated avatar.
- Logos drawn white for dark screens get a dark tile in the light theme.
- **Privacy:** the browser never fetches a logo from a third party (that would reveal holdings). Logos come inside
  the encrypted summary (`backend/src/n_dashboard/logos.py`).

## Emails

- One layout for every email (`backend/src/n_dashboard/email_html.py`): Cense mark + wordmark, a date line, one white
  card (1 px border, 8 px radius) with status, a one-sentence title, an optional one-line lead, labeled row lists and
  at most one accent link; footer in muted text. No hero images, gradients, emoji or buttons with fills.
- Status is a word with a shape: ● All fine (brass), ▲ Needs a look (amber), ■ Failed (red). Green and red on a value
  mean a return only; tickers in mono; numbers right-aligned and tabular.
- Table layout with inline styles (Gmail drops most `<style>` rules); a `prefers-color-scheme: dark` block gives the
  dark palette where clients honor it. Always a plain-text twin with the same content.
- An email exists only when something needs Colin (see ARCHITECTURE stage 10); detail belongs on the dashboard or in
  the agent log, so an email stays under ~8 rows.

## Pipeline Explorer specifics (System > Pipeline)

- Stage identity is a **subtle** regional tint (about 4-6% opacity), a 2 px accent on the stage heading, and the
  connector color. Stage colors (Carbon): Collect steel `#8FAFC2`, Process sage `#9DB59A`, Decide brass `#BBA060`, Act and learn mauve `#B89BB4`.
- Node shape tells the type: source = small rounded rectangle; processor = standard rectangle; storage = cylinder;
  decision gate = outlined (no fill) with a cut corner; output = wide rectangle with a top rule; feedback = dashed
  return connection.
- Particles move only in **Replay** (a labeled reconstruction of a real nightly run). The architecture view is static.
- The graph is drawn from one definition file (`dashboard/pipeline.js`). Changing the system means changing that
  file, not redrawing the page.
- **Source marks.** A Collect box may carry its service's mark in an 18 px tile left of the name: the real mark only
  where a free (CC0) one exists, bundled as an inline path in `dashboard/source-logos.js`, brand color kept (null =
  drawn in ink, for black marks); otherwise a 2-3 letter monogram in the mono font, `--ink-2`. Same privacy rule as
  company logos: never fetched by the browser.
- **Inside views.** A box with a sub-map shows a second card offset behind it (the stack glyph in the legend) and a
  "Look inside" button in its inspector; double-click also opens it. A sub-map uses the same stages, shapes and
  inspector as the main map, a breadcrumb (Pipeline / Reddit) and no History tab. Feeds inside a frame (one box per
  subreddit) are compact boxes in a labeled group frame; benched parts are dimmed, not hidden.
- **Walk through a post** is the one guided mode: Back/Next/Exit in a bar at the bottom, the inspector shows the
  step, the step's boxes are lit and the rest dimmed. The camera moves only when the step changes (no auto-play,
  none under reduced motion), and Esc or clicking an unrelated box leaves the walk.
