"""The judges. Every one is free and runs on a CPU (GitHub's free runner or Colin's PC).

Each judge returns, per text, two numbers (NaN where a judge has no opinion on that axis):
    tone   -1 (bearish) .. +1 (bullish)
    hype    0 (substance: numbers, filings, business facts) .. 1 (pure hype / meme / panic, no information)

    meme        WSB slang reader (slang.py): emoji/spelling normalizer + meme lexicon. hype = meme intensity
                (how much crowd language, not whether it is BS), tone = which way the memes lean. No model.
    vader       word-list sentiment (VADER). The "no model" baseline every other judge must beat. tone only.
    hype_rules  hand-written hype vs substance counter (rockets, YOLO, squeeze, ALL CAPS vs revenue, EPS, %,
                $ figures, filings). No model. hype only.
    finbert     ProsusAI/finbert, finance-tuned BERT (~440 MB). P(positive) - P(negative). tone only.
    wsb         FinTwitBERT fine-tuned on WallStreetBets posts (StephanAkkerman, MIT, FinBERT-sized).
                P(bullish) - P(bearish). tone only. Reads crowd slang that FinBERT (news-trained) misses.
    conviction  "intent to buy/hold" and "buys the story" learned from 5,000 human-labelled WSB comments
                (Zenodo, CC BY 4.0) on small sentence embeddings (conviction.py). tone = for vs against the
                crowd's story; hype = cheering without a position.
    zeroshot    small NLI model (deberta-v3-xsmall, ~140 MB) asked the five-way question below. tone + hype.
    llm         small local instruct LLM (Qwen2.5-0.5B-Instruct, ~1 GB) asked the same five-way question;
                the answer is read from the probabilities of the five letters, so one forward pass per text
                and no sampling noise. RTSA_NLP_LLM_MODEL can swap in a bigger model on a PC.
    llm_api     optional: any OpenAI-compatible chat API with a free tier (e.g. Groq). Off unless
                RTSA_NLP_API_KEY, RTSA_NLP_API_URL and RTSA_NLP_API_MODEL are set. One letter back, no probabilities.

The five-way question (zeroshot, llm, llm_api) is built around Colin's thesis: is this crowd noise or real
information, and which way would it push the stock?
    A hype/meme bullish   B hype/meme bearish (panic, doom)   C substantive bullish   D substantive bearish
    E neutral / not about a stock
tone = P(A)+P(C)-P(B)-P(D);  hype = (P(A)+P(B)) / (P(A)+P(B)+P(C)+P(D)).
"""
from __future__ import annotations

import os
import re
import time
from typing import Dict, List, Optional, Type

import numpy as np
import pandas as pd

LABELS = ["A", "B", "C", "D", "E"]
LABEL_TEXT = {
    "A": "hype or meme: bullish crowd excitement without real information",
    "B": "hype or meme: bearish panic or doom without real information",
    "C": "substantive and bullish: real facts likely to push the stock up",
    "D": "substantive and bearish: real facts likely to push the stock down",
    "E": "neutral, unclear, or not about a specific stock",
}


def probs_to_scores(p: np.ndarray) -> np.ndarray:
    """(n, 5) label probabilities -> (n, 2) [tone, hype]."""
    p = np.asarray(p, dtype=float)
    p = p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
    tone = p[:, 0] + p[:, 2] - p[:, 1] - p[:, 3]
    opinion = p[:, :4].sum(axis=1)
    hype = np.where(opinion > 1e-6, (p[:, 0] + p[:, 1]) / np.clip(opinion, 1e-12, None), np.nan)
    return np.column_stack([tone, hype])


class Judge:
    name: str = ""
    model: str = ""
    axes: tuple = ("tone", "hype")
    heavy: bool = False          # needs a downloaded model; gets a share of the nightly time budget
    batch_size: int = 32
    # rows of the last score() call that failed (API error, quota): left unscored so a later run retries them.
    last_failed: Optional[np.ndarray] = None

    def available(self) -> bool:
        return True

    def score(self, texts: List[str]) -> np.ndarray:
        """(n, 2) array of [tone, hype]."""
        raise NotImplementedError


JUDGES: Dict[str, Type[Judge]] = {}


def register(cls):
    JUDGES[cls.name] = cls
    return cls


def _has(module: str) -> bool:
    try:
        __import__(module)
        return True
    except Exception:
        return False


# ---- no-model judges --------------------------------------------------------------------------

@register
class VaderJudge(Judge):
    name = "vader"
    model = "vaderSentiment"
    axes = ("tone",)
    batch_size = 1000

    def available(self) -> bool:
        return _has("vaderSentiment")

    def score(self, texts):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        a = getattr(self, "_a", None) or SentimentIntensityAnalyzer()
        self._a = a
        tone = [a.polarity_scores(t)["compound"] for t in texts]
        return np.column_stack([tone, np.full(len(texts), np.nan)])


HYPE_PATTERNS = [
    r"🚀", r"🌙", r"💎", r"🙌", r"🦍", r"📈", r"🔥", r"💰", r"🤑",
    r"\bto the moon\b", r"\bmoon(ing)?\b", r"\btendies\b", r"\byolo\b", r"\bsqueez", r"\bgamma\b",
    r"\bdiamond hands?\b", r"\bpaper hands?\b", r"\bapes?\b", r"\blambo\b", r"\b\d{2,3}x\b", r"\bten ?bagger\b",
    r"\bfree money\b", r"\beasy money\b", r"\bcan'?t (go tits up|lose)\b", r"\bprinting\b", r"\blfg\b",
    r"\bnext (tesla|nvda|nvidia|amazon|gme)\b", r"\bexplode\b", r"\bfomo\b", r"\bpump\b",
    r"\bbag ?holders?\b", r"\bguh\b", r"\bloss porn\b", r"\bgain porn\b", r"\bcalls? (on|for)\b.*\bfriday\b",
    r"\bcrash(ing)?\b", r"\bdoom\b", r"\bit'?s over\b", r"\bbubble\b", r"\bgoing to zero\b", r"\bpanic\b",
    r"\ball in\b", r"\bmargin call\b", r"\b0 ?dte\b", r"\bshort sellers? (are|r) (fuk|fucked|screwed)\b",
]
SUBSTANCE_PATTERNS = [
    r"\d+(\.\d+)?\s?%", r"\$\d[\d,\.]*\s?(m|mm|b|bn|k|million|billion)?\b", r"\brevenue\b", r"\bearnings\b", r"\beps\b",
    r"\bguidance\b", r"\bmargins?\b", r"\bcash flow\b", r"\bfcf\b", r"\bdebt\b", r"\bvaluation\b", r"\bp/?e\b",
    r"\b10-?[kq]\b", r"\b8-?k\b", r"\bsec\b", r"\bfiling\b", r"\bfda\b", r"\bapproval\b", r"\bcontract\b",
    r"\bbacklog\b", r"\bbuyback\b", r"\bdividend\b", r"\banalysts?\b", r"\b(up|down)grade[sd]?\b",
    r"\bq[1-4]\b", r"\byoy\b", r"\byear[- ]over[- ]year\b", r"\bbalance sheet\b", r"\bacquisition\b",
    r"\bmerger\b", r"\blawsuit\b", r"\bsettlement\b", r"\bdcf\b", r"\bmoat\b", r"\bsegment\b",
    r"\bprice target\b", r"\bbeats?\b", r"\bmiss(es|ed)?\b", r"\braises?\b", r"\bcuts?\b", r"\blayoffs?\b",
]
_HYPE = [re.compile(p, re.I) for p in HYPE_PATTERNS]
_SUB = [re.compile(p, re.I) for p in SUBSTANCE_PATTERNS]


def hype_rule_score(text: str) -> float:
    t = text or ""
    h = sum(len(rx.findall(t)) for rx in _HYPE)
    s = sum(1 for rx in _SUB if rx.search(t))
    # SHOUTING: share of long words in capitals (6+ letters, so ticker lists like "VOO QQQ SCHD" don't count).
    words = re.findall(r"[A-Za-z]{6,}", t)
    caps = sum(1 for w in words if w.isupper()) / max(len(words), 1) if len(words) >= 3 else 0.0
    h += 8.0 * max(caps - 0.25, 0) + min(t.count("!"), 6) * 0.5
    if h + s == 0:
        return np.nan            # nothing either way: no opinion
    # the +1 keeps one stray word ("moon") from reading as pure hype: one hit = 0.5, a real meme post ~0.9.
    return float(h / (h + s + 1.0))


@register
class HypeRulesJudge(Judge):
    name = "hype_rules"
    model = "rules-v2"
    axes = ("hype",)
    batch_size = 1000

    def score(self, texts):
        return np.column_stack([np.full(len(texts), np.nan), [hype_rule_score(t) for t in texts]])


@register
class MemeJudge(Judge):
    """WSB slang reader (src/l_nlp/slang.py): normalizes emoji, stretched letters and crowd spellings first.
    Unlike hype_rules it does not ask "is this BS?": hype = how much meme language (0 none .. 1 emoji wall),
    tone = which way the memes lean (calls/moon/diamond hands vs puts/guh/bagholder; halved when sarcastic)."""
    name = "meme"
    axes = ("tone", "hype")
    batch_size = 2000

    def __init__(self):
        from .slang import LEXICON_VERSION
        self.model = LEXICON_VERSION      # editing the lexicon bumps the version and re-scores everything

    def score(self, texts):
        from .slang import score_many
        m = score_many(list(texts))
        return np.column_stack([m[:, 1], m[:, 0]])


# ---- downloaded-model judges ------------------------------------------------------------------

def _torch_threads():
    try:
        import torch
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    except Exception:
        pass


@register
class FinbertJudge(Judge):
    name = "finbert"
    model = "ProsusAI/finbert"
    axes = ("tone",)
    heavy = True
    batch_size = 32

    def available(self) -> bool:
        return _has("transformers") and _has("torch")

    def _load(self):
        if getattr(self, "_pipe", None) is None:
            from transformers import pipeline
            _torch_threads()
            self._pipe = pipeline("text-classification", model=self.model, tokenizer=self.model, top_k=None, device=-1)
        return self._pipe

    def score(self, texts):
        pipe = self._load()
        out = pipe(list(texts), truncation=True, max_length=256, batch_size=self.batch_size)
        tone = []
        for r in out:
            d = {x["label"].lower(): x["score"] for x in r}
            tone.append(d.get("positive", 0.0) - d.get("negative", 0.0))
        return np.column_stack([tone, np.full(len(texts), np.nan)])


def _tone_from_labels(rows) -> list:
    """Pipeline output (list of {label, score} per text) -> P(bullish/positive) - P(bearish/negative)."""
    tone = []
    for r in rows:
        pos = sum(x["score"] for x in r if any(k in x["label"].lower() for k in ("bull", "pos")))
        neg = sum(x["score"] for x in r if any(k in x["label"].lower() for k in ("bear", "neg")))
        tone.append(pos - neg)
    return tone


@register
class WsbJudge(FinbertJudge):
    """FinBERT-sized model fine-tuned on financial tweets, then on WallStreetBets posts (StephanAkkerman,
    MIT). Labels bullish / bearish / neutral; tone = P(bullish) - P(bearish). RTSA_NLP_WSB_MODEL swaps in the
    larger, slower StephanAkkerman/FinTwitRoBERTa-wsb-sentiment (best published WSB score)."""
    name = "wsb"
    model = "StephanAkkerman/FinTwitBERT-wsb-sentiment"
    axes = ("tone",)

    def __init__(self):
        self.model = os.getenv("RTSA_NLP_WSB_MODEL", type(self).model)

    def score(self, texts):
        out = self._load()(list(texts), truncation=True, max_length=256, batch_size=self.batch_size)
        return np.column_stack([_tone_from_labels(out), np.full(len(texts), np.nan)])


@register
class ConvictionJudge(Judge):
    """Conviction vs hype learned from 5,000 human-labelled WSB comments (conviction.py): small sentence
    embeddings + two logistic heads. tone = buys into the crowd's story vs sceptical; hype = cheering without
    a position (no intent to buy or hold)."""
    name = "conviction"
    heavy = True
    batch_size = 64

    def __init__(self):
        from .conviction import EMBED_MODEL, HEADS_VERSION
        self.model = f"{EMBED_MODEL}+wsb2021-heads-v{HEADS_VERSION}"

    def available(self) -> bool:
        return _has("transformers") and _has("torch") and _has("sklearn")

    def score(self, texts):
        from . import conviction as C
        if getattr(self, "_heads", None) is None:
            _torch_threads()
            self._emb = C.Embedder()
            self._heads = C.ensure_heads(self._emb)
        sc, _ = C.apply_heads(self._emb.encode(list(texts), self.batch_size), self._heads)
        return sc


@register
class ZeroShotJudge(Judge):
    name = "zeroshot"
    model = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"
    heavy = True
    batch_size = 16

    def __init__(self):
        # the effective model is the judge's cache identity: an override starts its own score file.
        self.model = os.getenv("RTSA_NLP_ZS_MODEL", type(self).model)

    def available(self) -> bool:
        return _has("transformers") and _has("torch")

    def _load(self):
        if getattr(self, "_pipe", None) is None:
            from transformers import pipeline
            _torch_threads()
            self._pipe = pipeline("zero-shot-classification", model=self.model, device=-1)
        return self._pipe

    def score(self, texts):
        pipe = self._load()
        cands = [LABEL_TEXT[k] for k in LABELS]
        out = pipe([t[:1000] for t in texts], candidate_labels=cands, multi_label=False,
                   hypothesis_template="This text is {}.", batch_size=self.batch_size)
        if isinstance(out, dict):
            out = [out]
        P = np.array([[dict(zip(r["labels"], r["scores"]))[c] for c in cands] for r in out])
        return probs_to_scores(P)


def llm_prompt(text: str) -> str:
    opts = "\n".join(f"{k}) {LABEL_TEXT[k]}" for k in LABELS)
    return ("Here is a post or headline about the stock market:\n<<<\n" + text[:700] + "\n>>>\n\n"
            "Ignore how excited or gloomy it sounds. Ask: does it carry real information, and which way would "
            "it push the stock? Pick the one best label:\n" + opts + "\nAnswer with one letter.")


@register
class LocalLLMJudge(Judge):
    name = "llm"
    model = "Qwen/Qwen2.5-0.5B-Instruct"
    heavy = True
    batch_size = 8

    def __init__(self):
        self.model = os.getenv("RTSA_NLP_LLM_MODEL", type(self).model)

    def available(self) -> bool:
        return _has("transformers") and _has("torch")

    def _load(self):
        if getattr(self, "_m", None) is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            _torch_threads()
            name = self.model
            tok = AutoTokenizer.from_pretrained(name)
            tok.padding_side = "left"
            tok.truncation_side = "left"   # if a prompt is ever too long, lose the start, never the question
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            m = AutoModelForCausalLM.from_pretrained(name)   # float32 on CPU by default
            m.eval()
            # token ids for each answer letter, with and without a leading space.
            ids = []
            for k in LABELS:
                cand = {tok.encode(k, add_special_tokens=False)[0], tok.encode(" " + k, add_special_tokens=False)[0]}
                ids.append(sorted(cand))
            self._tok, self._m, self._ids = tok, m, ids
        return self._tok, self._m, self._ids

    def score(self, texts):
        import torch
        tok, m, ids = self._load()
        prompts = []
        for t in texts:
            msgs = [{"role": "system", "content": "You are a careful stock market analyst. Answer with a single letter."},
                    {"role": "user", "content": llm_prompt(t)}]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            logits = m(**enc).logits[:, -1, :].float()
        lp = torch.log_softmax(logits, dim=-1)
        P = np.column_stack([torch.logsumexp(lp[:, i], dim=-1).exp().numpy() for i in ids])
        return probs_to_scores(P)


@register
class ApiLLMJudge(Judge):
    name = "llm_api"
    model = "api"
    heavy = True
    batch_size = 1

    def __init__(self):
        self.model = "api:" + os.getenv("RTSA_NLP_API_MODEL", "")
        self.pause = float(os.getenv("RTSA_NLP_API_PAUSE", "2.0"))   # stay well inside free-tier rate limits

    def available(self) -> bool:
        return all(os.getenv(k) for k in ("RTSA_NLP_API_KEY", "RTSA_NLP_API_URL", "RTSA_NLP_API_MODEL"))

    def score(self, texts):
        import requests
        url = os.environ["RTSA_NLP_API_URL"].rstrip("/") + "/chat/completions"
        hdr = {"Authorization": f"Bearer {os.environ['RTSA_NLP_API_KEY']}"}
        rows, failed = [], []
        for t in texts:
            body = {"model": os.environ["RTSA_NLP_API_MODEL"], "temperature": 0, "max_tokens": 2,
                    "messages": [{"role": "user", "content": llm_prompt(t)}]}
            p = np.full(5, np.nan)
            ok = False
            try:
                r = requests.post(url, json=body, headers=hdr, timeout=30)
                if r.status_code == 429:
                    time.sleep(30)
                r.raise_for_status()
                ans = r.json()["choices"][0]["message"]["content"].strip().upper()[:1]
                if ans in LABELS:
                    p = np.eye(5)[LABELS.index(ans)]
                ok = True                  # an answer that isn't a letter is a real "no opinion", not a failure
            except Exception:
                pass
            rows.append(p)
            failed.append(not ok)
            time.sleep(self.pause)
        self.last_failed = np.array(failed, dtype=bool)
        P = np.array(rows)
        out = np.full((len(texts), 2), np.nan)
        ok = ~np.isnan(P).any(axis=1)
        if ok.any():
            out[ok] = probs_to_scores(P[ok])
        return out


def get(name: str) -> Judge:
    return JUDGES[name]()


# Benched after the first cloud run (2026-12-07): on a free 4-core runner zeroshot read 0.6 texts/s and the 0.5B LLM
# 0.3 texts/s, slower than new texts arrive (~470 a day), and both failed the no-prices sanity check (zeroshot rated
# headlines more hype than r/wallstreetbets; the LLM called 89% of headlines hype). Their code and scores stay:
# RTSA_NLP_JUDGES=...,zeroshot,llm brings them back (e.g. on a PC with a GPU or a bigger model).
# conviction benched 2026-12-09 (feature freeze): learned from GME comments of early 2021, it fails the no-prices
# check on today's posts (rates r/SecurityAnalysis MORE hype, 0.23, than r/wallstreetbets, 0.18), so its 8 inputs
# only raised everyone's multiple-testing bar. Code, trained heads and old scores stay; it no longer runs nightly.
# RTSA_NLP_JUDGES=...,conviction brings it back. Logged in data/holdout/changes.csv (holdout.KNOWN_CHANGES).
BENCHED = ("zeroshot", "llm", "conviction")


def default_judges() -> List[str]:
    """Judges the nightly step runs and the feature store includes. RTSA_NLP_JUDGES=vader,finbert,... overrides."""
    env = os.getenv("RTSA_NLP_JUDGES", "").strip()
    if env:
        return [j.strip() for j in env.split(",") if j.strip() in JUDGES]
    return [j for j in ("vader", "hype_rules", "meme", "finbert", "wsb", "conviction", "zeroshot", "llm", "llm_api")
            if j not in BENCHED]
