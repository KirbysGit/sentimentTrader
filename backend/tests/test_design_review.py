"""Design review panel (scripts/review/panel.py): verdict parsing, seat fallbacks, rendering. No network."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("panel", Path(__file__).resolve().parents[1] / "scripts" / "review" / "panel.py")
panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel)


def test_parse_verdict_tolerates_fences_and_downgrades_approve_with_must_fix():
    v = panel.parse_verdict('```json\n{"verdict": "approve", "must_fix": ["add a test"], "reason": "ok"}\n```')
    assert v["verdict"] == "revise" and v["must_fix"] == ["add a test"]
    assert panel.parse_verdict("no json here")["verdict"] == "unclear"
    assert panel.parse_verdict('{"verdict": "Reject", "reason": "breaks the freeze"}')["verdict"] == "reject"


def test_no_keys_means_no_panel(monkeypatch):
    for k in ("GEMINI_API_KEY", "GROQ_API_KEY", "CURSOR_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    r = panel.run_panel("note", "diff", "ctx")
    assert r["judge"] == "none" and r["reviewer_a"] is None and r["reviewer_b"] is None


def test_free_seats_gemini_plus_groq_judge(monkeypatch):
    monkeypatch.delenv("CURSOR_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setenv("GROQ_API_KEY", "y")
    monkeypatch.setattr(panel, "ask_gemini", lambda p: "*(Gemini, m)*\n\n### Must fix\n- none")
    seen = {}

    def fake_groq(prompt, model, json_mode=False):
        seen.setdefault(model, prompt)
        if json_mode:
            return '{"verdict": "approve", "must_fix": [], "reason": "fine"}'
        return "### Must fix\n- the cutoff is wrong"

    monkeypatch.setattr(panel, "ask_groq", fake_groq)
    r = panel.run_panel("note", "d" * 100_000, "ctx")
    assert r["verdict"]["verdict"] == "approve" and "Groq" in r["judge"]
    assert "Groq" in r["reviewer_b"]
    # the judge never sees the diff, and Groq's reviewer gets a cut one (free tier: ~8k tokens a minute)
    assert "ddddd" not in seen[panel.GROQ_JUDGE_MODEL]
    assert len(seen[panel.GROQ_REVIEW_MODEL]) < 30_000


def test_render_flags_last_round():
    r = {"reviewer_a": "a\n\nok", "reviewer_b": None, "judge": "j",
         "verdict": {"verdict": "revise", "must_fix": ["x"], "nice_to_have": [], "dismissed": [], "reason": "r"}}
    out = panel.render(r, panel.MAX_ROUNDS)
    assert panel.MARKER in out and "- [ ] x" in out and "Colin decides" in out
    assert "Colin decides" not in panel.render(r, 1)


def test_gemini_plus_openai_without_groq(monkeypatch):
    """Colin's setup: Gemini + OpenAI keys, no Groq, no Cursor."""
    for k in ("GROQ_API_KEY", "CURSOR_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setenv("OPENAI_API_KEY", "z")
    briefs = []

    def fake_gemini(prompt):
        briefs.append("skeptic" if "Your role is the skeptic" in prompt else "plain")
        return "*(Gemini, m)*\n\n### Must fix\n- none"

    def fake_openai(prompt):
        fake_openai.model = "gpt-test"
        return '{"verdict": "revise", "must_fix": ["x"], "reason": "r"}'

    monkeypatch.setattr(panel, "ask_gemini", fake_gemini)
    monkeypatch.setattr(panel, "ask_openai", fake_openai)
    r = panel.run_panel("note", "diff", "ctx")
    assert briefs == ["plain", "skeptic"]
    assert "skeptic" in r["reviewer_b"] and r["judge"] == "OpenAI gpt-test"
    assert r["verdict"]["verdict"] == "revise"


def test_openai_failure_is_reported_not_silent(monkeypatch):
    for k in ("GROQ_API_KEY", "CURSOR_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setenv("OPENAI_API_KEY", "z")
    monkeypatch.setattr(panel, "ask_gemini", lambda p: "*(Gemini, m)*\n\nok")
    monkeypatch.setattr(panel, "ask_openai", lambda p: "*(OpenAI unavailable: gpt: HTTP 429)*")
    r = panel.run_panel("note", "diff", "ctx")
    assert r["verdict"]["verdict"] == "unclear" and "429" in r["judge"]


def test_only_the_panels_own_comments_count_as_rounds():
    bot = {"login": "github-actions[bot]"}
    comments = [{"body": panel.MARKER + " round", "user": bot},
                {"body": "quoting " + panel.MARKER, "user": {"login": "someone"}},
                {"body": "unrelated", "user": bot}]
    assert panel.count_rounds(comments) == 1


def test_design_standards_go_to_the_panel_only_for_dashboard_changes(monkeypatch):
    ui = "diff --git a/dashboard/app.js b/dashboard/app.js\n+glow"
    assert panel.touches_ui(ui) and not panel.touches_ui("diff --git a/backend/x.py b/backend/x.py\n+dashboard/")
    ctx = panel.design_context(ui)
    assert "Anti-patterns" in ctx and "Glows" in ctx
    assert panel.design_context("diff --git a/backend/x.py b/backend/x.py") == ""
    for k in ("GROQ_API_KEY", "CURSOR_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setenv("OPENAI_API_KEY", "z")
    seen = []
    monkeypatch.setattr(panel, "ask_gemini", lambda p: seen.append(p) or "*(Gemini, m)*\n\n### Must fix\n- glow")
    monkeypatch.setattr(panel, "ask_openai", lambda p: seen.append(p) or '{"verdict": "revise", "must_fix": ["glow"]}')
    panel.run_panel("note", ui, ctx)
    assert all("Anti-patterns" in p for p in seen)   # both reviewers and the judge see the standards
