"""Design review panel: Claude proposes, two reviewers look for flaws, a GPT judge decides.

Runs in .github/workflows/design-review.yml, stdlib only (no pip install needed).

    pr <number>   review one pull request (its description is the design note, plus the diff) and post one
                  comment with both reviews and the judge's verdict
    weekly        review the whole design (ARCHITECTURE.md + the open bottlenecks) and open an issue with a
                  ranked list of flaws

Seats, each filled by the first one that has a key (keys are GitHub Actions secrets; none of them is required):
    reviewer A    Gemini API (GEMINI_API_KEY, free tier)
    reviewer B    Cursor / Grok Build CLI (CURSOR_API_KEY, only if the CLI is installed: the workflow no longer
                  installs it, see design-review.yml) -> else a second free model on Groq
                  (GROQ_API_KEY) -> else Gemini again, briefed as the skeptic
    judge         OpenAI API (OPENAI_API_KEY, paid per use, ~1 cent a round) -> else gpt-oss-120b, OpenAI's
                  open-weight model, on Groq's free tier (GROQ_API_KEY)

What is sent: the PR text, its diff (code and docs, which are public anyway) and the project rules. Never data,
secrets or holdings. The models advise only: nothing here can merge, push or change settings.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]
MARKER = "<!-- design-review-panel -->"
MAX_ROUNDS = 3
GEMINI_MODELS = [m for m in [os.environ.get("GEMINI_MODEL"), "gemini-flash-latest", "gemini-2.5-flash"] if m]
GROQ_REVIEW_MODEL = os.environ.get("GROQ_REVIEW_MODEL", "llama-3.3-70b-versatile")
GROQ_JUDGE_MODEL = os.environ.get("GROQ_JUDGE_MODEL", "openai/gpt-oss-120b")
# first model the key can use wins (names checked on OpenAI's pricing page 2026-12-11; ~1 cent per judged round)
OPENAI_MODELS = [m for m in [os.environ.get("OPENAI_MODEL"), "gpt-6.2-sol", "gpt-6.1-sol", "gpt-6.1-terra"] if m]
# Groq's free tier allows ~8,000 tokens a minute per model, so what goes to Groq is cut harder than Gemini's share.
LIMITS = {"gemini": 400_000, "groq": 14_000, "cursor": 200_000, "judge_review": 5_000, "judge_note": 3_000,
          "judge_diff": 60_000}   # the diff goes to the judge only on OpenAI (no tight per-minute cap there)

HARD_RULES = """Project rules that beat any reviewer or judge:
1. Everything must stay FREE: no paid data or APIs (a reviewer suggesting a paid service is out of scope).
   Exception Colin chose on 2026-12-10: this review panel may use his own OpenAI API key (capped) as the judge.
   It is not part of the trading system and nothing in the system depends on it.
2. Feature freeze since 2026-12-09: no new inputs (signals). Reliability, plumbing, docs, tests and bug fixes are fine.
3. Locked holdout 2026-12-07 to 2027-06-07: nothing may be tuned on that window; the final test runs once, from 2027-06-17.
4. Evening steps must never be able to break the 6 PM data collection (wrap them with _step).
5. docs/ARCHITECTURE.md is updated in the same pull request as any change to a stage.
6. Tests use synthetic data only, no network."""

REVIEWER_BRIEF = """You are a senior engineer reviewing a design change for SentimentTrader, a one-person, free-only
automated investing research system (nightly GitHub Actions run, paper trading on Alpaca, static dashboard).
Judge it against what a professional, real trading service would need: reliability and recovery, data leakage and
point-in-time correctness, evaluation rigor (overfitting, multiple testing), testing, security of secrets,
monitoring, and clear structure. Be concrete: cite files or lines from the diff. Do not praise. If the change is
fine, say so in one line.

Answer in markdown with exactly these headings:
### Must fix
(bugs, leaks, rule breaks; empty list if none)
### Should consider
### Questions
Keep it under 400 words."""

SKEPTIC_BRIEF = REVIEWER_BRIEF + """
Your role is the skeptic: look hardest for what silently fails, what lies in the numbers, and what the author
assumed without checking."""

JUDGE_BRIEF = """You are the decision maker of a design review. Claude wrote the change; two reviewers commented.
Weigh the reviews against the design note and the project rules. Reject reviewer points that break a project rule
or that are taste rather than substance. When the diff is included, check each claimed defect against it and dismiss
claims the code contradicts (reviewers sometimes invent missing imports or lines). Only real defects go into must_fix.

Reply with one JSON object and nothing else:
{"verdict": "approve" | "revise" | "reject",
 "must_fix": ["short, concrete item", ...],
 "nice_to_have": ["...", ...],
 "dismissed": ["reviewer point you rejected, and why", ...],
 "reason": "two sentences at most"}"""


# ---------------- small helpers ----------------

def cut(text: str, limit: int) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + f"\n\n[... cut, {len(text) - limit:,} more characters]"


def _post(url: str, payload: dict, headers: Dict[str, str], timeout: int = 180) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _gh(path: str, method: str = "GET", body: Optional[dict] = None, accept: str = "application/vnd.github+json"):
    repo = os.environ["GITHUB_REPOSITORY"]
    url = f"https://api.github.com/repos/{repo}/{path}"
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "Accept": accept,
                                          "X-GitHub-Api-Version": "2022-11-28"})
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read().decode()
    return raw if "diff" in accept else (json.loads(raw) if raw else {})


def parse_verdict(text: str) -> dict:
    """The judge's JSON, tolerant of code fences or text around it. Unreadable -> verdict 'unclear'."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        v = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        v = {}
    verdict = str(v.get("verdict", "")).lower()
    if verdict not in ("approve", "revise", "reject"):
        return {"verdict": "unclear", "must_fix": [], "nice_to_have": [], "dismissed": [],
                "reason": "The judge's answer could not be read.", "raw": cut(text or "", 1500)}
    for k in ("must_fix", "nice_to_have", "dismissed"):
        v[k] = [str(x) for x in (v.get(k) or [])]
    if verdict == "approve" and v["must_fix"]:
        verdict = "revise"   # an approval with must-fix items is a revise
    v["verdict"] = verdict
    v["reason"] = str(v.get("reason", ""))
    return v


# ---------------- the seats ----------------

def ask_gemini(prompt: str) -> Optional[str]:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    last = ""
    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            js = _post(url, {"contents": [{"parts": [{"text": cut(prompt, LIMITS["gemini"])}]}]},
                       {"x-goog-api-key": key})
            parts = js["candidates"][0]["content"]["parts"]
            return f"*(Gemini, {model})*\n\n" + "".join(p.get("text", "") for p in parts)
        except urllib.error.HTTPError as ex:
            last = f"{model}: HTTP {ex.code}"
            if ex.code not in (404, 400):   # a missing model name: try the next one; anything else: stop
                break
        except Exception as ex:   # network, unexpected shape
            last = f"{model}: {type(ex).__name__}"
            break
    return f"*(Gemini unavailable: {last})*"


def ask_groq(prompt: str, model: str, json_mode: bool = False) -> Optional[str]:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return None
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    try:
        js = _post("https://api.groq.com/openai/v1/chat/completions", body, {"Authorization": f"Bearer {key}"})
        return js["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as ex:
        return f"*(Groq {model} unavailable: HTTP {ex.code})*"
    except Exception as ex:
        return f"*(Groq {model} unavailable: {type(ex).__name__})*"


def ask_openai(prompt: str) -> Optional[str]:
    """The judge on Colin's OpenAI API key (paid per use; set a monthly budget cap in the OpenAI dashboard)."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return None
    last = ""
    for model in OPENAI_MODELS:
        try:
            js = _post("https://api.openai.com/v1/chat/completions",
                       {"model": model, "messages": [{"role": "user", "content": prompt}],
                        "response_format": {"type": "json_object"}}, {"Authorization": f"Bearer {key}"})
            ask_openai.model = model
            return js["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as ex:
            try:   # OpenAI says why: insufficient_quota (no credit / cap hit), rate_limit_exceeded, model_not_found
                err = json.loads(ex.read().decode()).get("error", {})
                why = err.get("code") or err.get("type") or ""
            except Exception:
                why = ""
            last = f"{model}: HTTP {ex.code}" + (f" {why}" if why else "")
            if ex.code not in (400, 404):   # unknown model: try the next; auth, quota or budget cap: stop
                break
        except Exception as ex:
            last = f"{model}: {type(ex).__name__}"
            break
    return f"*(OpenAI unavailable: {last})*"


def ask_cursor(prompt: str) -> Optional[str]:
    """Cursor (now Grok Build) CLI in headless print mode, on Colin's own plan. Installed by the workflow."""
    if not os.environ.get("CURSOR_API_KEY"):
        return None
    exe = next((shutil.which(n) for n in ("agent", "cursor-agent", "grok") if shutil.which(n)), None)
    if not exe:
        return "*(Cursor CLI not installed on the runner)*"
    try:
        r = subprocess.run([exe, "-p", "--output-format", "text", cut(prompt, LIMITS["cursor"])],
                           capture_output=True, text=True, timeout=600, cwd=ROOT)
        out = (r.stdout or "").strip()
        return f"*(Cursor CLI)*\n\n{out}" if r.returncode == 0 and out else \
            f"*(Cursor CLI failed: exit {r.returncode}: {cut(r.stderr, 300)})*"
    except Exception as ex:
        return f"*(Cursor CLI failed: {type(ex).__name__})*"


def _usable(answer: Optional[str]) -> bool:
    """A real answer, not a one-line "unavailable" or "failed" note (real answers always carry a blank line)."""
    return bool(answer) and "\n\n" in answer


def run_panel(note: str, diff: str, context: str) -> dict:
    base = f"{HARD_RULES}\n\n## Design note (from the pull request)\n{note}\n\n## Project context\n{context}\n\n"
    a = ask_gemini(f"{REVIEWER_BRIEF}\n\n{base}## Diff\n{diff}")
    b = ask_cursor(f"{SKEPTIC_BRIEF}\n\n{base}## Diff\n{diff}")
    if not _usable(b):
        g = ask_groq(f"{SKEPTIC_BRIEF}\n\n{cut(base, 6000)}## Diff\n{cut(diff, LIMITS['groq'])}", GROQ_REVIEW_MODEL)
        if g and not g.startswith("*(Groq"):
            b = f"*(second reviewer: {GROQ_REVIEW_MODEL} on Groq" + (", Cursor failed" if b else "") + ")*\n\n" + g
        elif os.environ.get("GEMINI_API_KEY"):   # no Cursor or Groq: Gemini again, briefed as the skeptic
            gs = ask_gemini(f"{SKEPTIC_BRIEF}\n\n{base}## Diff\n{diff}")
            b = gs.replace("*(Gemini", "*(second reviewer: Gemini as skeptic", 1) if _usable(gs) else (g or b or gs)
        else:
            b = g or b
    reviews = [r for r in (a, b) if _usable(r)]
    if not reviews:
        return {"reviewer_a": a, "reviewer_b": b, "judge": "none",
                "verdict": {"verdict": "unclear", "must_fix": [], "nice_to_have": [], "dismissed": [],
                            "reason": "No reviewer answered, so there was nothing to judge."}}
    jp = (f"{JUDGE_BRIEF}\n\n{HARD_RULES}\n\n## Design note\n{cut(note, LIMITS['judge_note'])}\n\n" +
          "\n\n".join(f"## Review {i + 1}\n{cut(r, LIMITS['judge_review'])}" for i, r in enumerate(reviews)))
    i = context.find("## Design standards (docs/DESIGN_STANDARDS.md)")
    if i >= 0:   # a UI change: breaking the written design standards is substance, not taste
        jp += ("\n\nThis change touches the dashboard. A reviewer point that cites an anti-pattern from the design "
               "standards below is substance, not taste, if the diff really shows it.\n" + cut(context[i:], 6_000))
    raw = ask_openai(jp + f"\n\n## Diff (to verify the reviewers' claims)\n{cut(diff, LIMITS['judge_diff'])}") \
        if os.environ.get("OPENAI_API_KEY") else None
    judge = f"OpenAI {getattr(ask_openai, 'model', '')}".strip()
    if (raw is None or raw.startswith("*(")) and os.environ.get("GROQ_API_KEY"):
        note = f" (OpenAI failed: {raw.strip('*()')})" if raw else ""
        raw, judge = ask_groq(jp, GROQ_JUDGE_MODEL, json_mode=True), f"{GROQ_JUDGE_MODEL} on Groq{note}"
    elif raw and raw.startswith("*("):
        judge, raw = raw.strip("*()"), raw
    verdict = parse_verdict(raw) if raw else {"verdict": "unclear", "must_fix": [], "nice_to_have": [],
                                              "dismissed": [], "reason": "No judge key is set (OPENAI_API_KEY or GROQ_API_KEY)."}
    return {"reviewer_a": a, "reviewer_b": b, "verdict": verdict, "judge": judge if raw else "none"}


# ---------------- formatting ----------------

def render(result: dict, round_no: int) -> str:
    v = result["verdict"]
    icon = {"approve": "✅", "revise": "🛠️", "reject": "⛔"}.get(v["verdict"], "❔")
    lines = [MARKER, f"## Design review, round {round_no} of {MAX_ROUNDS}: {icon} **{v['verdict']}**", "",
             f"Judge: {result['judge']}. {v.get('reason', '')}", ""]
    if v.get("must_fix"):
        lines += ["**Must fix**", ""] + [f"- [ ] {x}" for x in v["must_fix"]] + [""]
    if v.get("nice_to_have"):
        lines += ["**Nice to have**", ""] + [f"- {x}" for x in v["nice_to_have"]] + [""]
    if v.get("dismissed"):
        lines += ["<details><summary>Reviewer points the judge dismissed</summary>", ""] + \
                 [f"- {x}" for x in v["dismissed"]] + ["", "</details>", ""]
    if v.get("raw"):
        lines += ["<details><summary>Judge's raw answer</summary>", "", v["raw"], "", "</details>", ""]
    for title, key in (("Reviewer A (Gemini)", "reviewer_a"), ("Reviewer B (skeptic)", "reviewer_b")):
        body = result.get(key) or "*(seat empty: no key set)*"
        lines += [f"<details><summary>{title}</summary>", "", body, "", "</details>", ""]
    if v["verdict"] != "approve" and round_no >= MAX_ROUNDS:
        lines += [f"**Round {MAX_ROUNDS} reached without approval: Colin decides.**", ""]
    lines += ["<sub>The models advise only. Project rules (free only, feature freeze, locked holdout) beat any "
              "verdict. Add the label `design-review` to run again; it also reruns on every push.</sub>"]
    return "\n".join(lines)


def project_context(sections: List[str] = ("Biggest bottlenecks",)) -> str:
    out = []
    agents = ROOT / "AGENTS.md"
    if agents.exists():
        out.append(cut(agents.read_text(encoding="utf-8"), 4000))
    arch = (ROOT / "docs" / "ARCHITECTURE.md")
    if arch.exists():
        text = arch.read_text(encoding="utf-8")
        for s in sections:
            i = text.find(s)
            if i >= 0:
                out.append(cut(text[i:], 6000))
    return "\n\n".join(out)


# ---------------- entry points ----------------

UI_BRIEF = """This change touches the Cense dashboard (dashboard/). Also review it as a senior product designer
against the design standards below: name every anti-pattern from the table you find in the diff (glows, gradients
everywhere, giant icons, emoji, generic card grids, decorative or fake-live animation, color-only status, and the
rest) under "Must fix" with the file and line, and check that motion is user-started and respects reduced motion."""


def touches_ui(diff: str) -> bool:
    return bool(re.search(r"^diff --git a/dashboard/", diff or "", flags=re.M))


def design_context(diff: str) -> str:
    """The design standards go to the reviewers only when the diff touches the dashboard."""
    std = ROOT / "docs" / "DESIGN_STANDARDS.md"
    if not touches_ui(diff) or not std.exists():
        return ""
    return f"{UI_BRIEF}\n\n## Design standards (docs/DESIGN_STANDARDS.md)\n{cut(std.read_text(encoding='utf-8'), 12_000)}"


def count_rounds(comments: List[dict]) -> int:
    """Only the panel's own comments count (posted by the Actions bot with the marker), not anyone quoting it."""
    return sum(1 for c in comments
               if MARKER in (c.get("body") or "") and (c.get("user") or {}).get("login") == "github-actions[bot]")


def panel_rounds_so_far(number: int) -> int:
    n, page = 0, 1
    while True:
        batch = _gh(f"issues/{number}/comments?per_page=100&page={page}")
        n += count_rounds(batch)
        if len(batch) < 100:
            return n
        page += 1


def review_pr(number: int) -> int:
    pr = _gh(f"pulls/{number}")
    diff = _gh(f"pulls/{number}", accept="application/vnd.github.v3.diff")
    note = f"# {pr.get('title', '')}\n\n{pr.get('body') or '(no description)'}"
    note = re.sub(r"<!--.*?-->", "", note, flags=re.S)
    round_no = 1 + panel_rounds_so_far(number)
    if round_no > MAX_ROUNDS:   # hard stop: after round 3 Colin decides (remove the old panel comments to reset)
        print(f"round {round_no}: past the {MAX_ROUNDS}-round limit, not reviewing again")
        return 0
    context = "\n\n".join(x for x in (project_context(), design_context(diff)) if x)
    result = run_panel(note, diff, context)
    if not any(_usable(result[k]) for k in ("reviewer_a", "reviewer_b")) and result["judge"] == "none":
        print("no reviewer keys set (GEMINI_API_KEY / GROQ_API_KEY / CURSOR_API_KEY / OPENAI_API_KEY); nothing to do")
        return 0
    _gh(f"issues/{number}/comments", "POST", {"body": render(result, round_no)})
    if result["verdict"]["verdict"] != "approve" and round_no >= MAX_ROUNDS:
        _gh(f"issues/{number}/labels", "POST", {"labels": ["needs-colin"]})
    print(f"round {round_no}: {result['verdict']['verdict']}")
    return 0


def review_weekly() -> int:
    arch = ROOT / "docs" / "ARCHITECTURE.md"
    note = ("Weekly whole-design review. There is no diff: review the architecture below and list the most "
            "important flaws or missing pieces for a professional, real service, ranked, each with the smallest fix "
            "that respects the project rules.")
    result = run_panel(note, cut(arch.read_text(encoding="utf-8"), 120_000), project_context())
    if not any(_usable(result[k]) for k in ("reviewer_a", "reviewer_b")):
        # red on purpose: on 2026-12-27 nobody answered, nothing was posted, and the run still showed green
        print("::error::no reviewer answered (keys missing or services down): this week has no design review")
        return 1
    body = render(result, 1).replace(f"round 1 of {MAX_ROUNDS}", "weekly whole-design pass")
    from datetime import date
    _gh("issues", "POST", {"title": f"Weekly design review {date.today().isoformat()}", "body": body,
                           "labels": ["design-review"]})
    return 0


def main(argv: List[str]) -> int:
    if len(argv) >= 2 and argv[0] == "pr":
        return review_pr(int(argv[1]))
    if argv[:1] == ["weekly"]:
        return review_weekly()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
