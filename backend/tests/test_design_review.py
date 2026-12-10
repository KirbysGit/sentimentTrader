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
