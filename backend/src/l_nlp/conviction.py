"""Conviction vs hype, learned from real WallStreetBets labels (the `conviction` judge).

Training data: "Reddit WSB Annotated Dataset 2021" (Zenodo record 5851847, CC BY 4.0; ICWSM 2022 paper
"Turning Stocks into Memes"). 5,000 WSB comments mentioning GME (Jan-Mar 2021), each labelled by people for
    Intent   does the writer plan to buy, or already hold?   (Yes / Maybe / Informative / Unknown / No)
    Support  does the writer buy into the crowd's story (hype, "us vs them")?   (Yes / Informative / Unknown / No)
Annotator agreement kappa 0.81 (Intent) and 0.72 (Support).

Model (SetFit-style, frozen body): a small sentence-embedding model (sentence-transformers/all-MiniLM-L6-v2,
Apache-2.0, ~90 MB, fast on CPU) turns each text into 384 numbers; two logistic regressions (scikit-learn)
learn P(intent = yes or maybe) and P(support = yes) / P(support = no) from those numbers. Only the two small
heads are saved (data/nlp/models/conviction_heads.npz, a few KB); the embedding model comes from the HF cache.
The first run downloads the dataset and trains (~2-4 minutes on a free runner); later runs just load.

Scores (per text):
    tone = P(support yes) - P(support no)          for vs against the crowd's story (bullish vs sceptical)
    hype = P(support yes) * (1 - P(intent))        cheering without a position: hype, not conviction
Caveat: the labels are GME-only and early 2021. Whether they carry over to today's posts is exactly what
scoring the judge as an input tests; nothing about the labels' era is assumed to hold.
"""
from __future__ import annotations

import io
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .texts import nlp_dir

ZENODO_RECORD = "5851847"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
HEADS_VERSION = "1"
models_dir = nlp_dir / "models"
heads_path = models_dir / "conviction_heads.npz"
data_path = nlp_dir / "wsb_annotated_2021.csv"


# ---- data ----------------------------------------------------------------------------------------------

def download_dataset(session=None) -> pd.DataFrame:
    """The labelled CSV from Zenodo (public API, no key). Cached next to the scores."""
    import requests
    if data_path.exists():
        return pd.read_csv(data_path)
    s = session or requests.Session()
    rec = s.get(f"https://zenodo.org/api/records/{ZENODO_RECORD}", timeout=30)
    rec.raise_for_status()
    files = rec.json().get("files") or []
    csvs = [f for f in files if str(f.get("key", "")).lower().endswith(".csv")]
    if not csvs:
        raise RuntimeError(f"no CSV in Zenodo record {ZENODO_RECORD}: {[f.get('key') for f in files]}")
    url = (csvs[0].get("links") or {}).get("self") or (csvs[0].get("links") or {}).get("download")
    r = s.get(url, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.content.decode("utf-8", errors="replace")))
    nlp_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(data_path, index=False)
    return df


def _find(df: pd.DataFrame, *keys: str) -> Optional[str]:
    for k in keys:
        for c in df.columns:
            if k in str(c).lower():
                return c
    return None


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """-> text, intent (1 = yes/maybe, 0 = no/unknown/informative), support (yes / no / other).
    The Zenodo CSV uses single letters (y / m / i / u / n); spelled-out labels work too.
    Column names are matched loosely (body / text / comment; intent; support) so a renamed header still works."""
    tcol = _find(df, "body", "text", "comment", "content")
    icol, scol = _find(df, "intent"), _find(df, "support")
    if not (tcol and icol and scol):
        raise ValueError(f"unexpected columns in the WSB labels file: {list(df.columns)}")
    lab = lambda s: s.astype(str).str.strip().str.lower()  # noqa: E731
    out = pd.DataFrame({"text": df[tcol].astype(str), "intent_raw": lab(df[icol]), "support_raw": lab(df[scol])})
    out = out[out["text"].str.strip().str.len() > 0]
    out["intent"] = out["intent_raw"].isin(["yes", "maybe", "y", "m", "1"]).astype(int)
    out["support"] = np.where(out["support_raw"].isin(["yes", "y", "1"]), "yes",
                              np.where(out["support_raw"].isin(["no", "n", "0"]), "no", "other"))
    return out.reset_index(drop=True)


# ---- embedding body ------------------------------------------------------------------------------------

class Embedder:
    """Mean-pooled sentence embeddings with plain transformers (no extra package)."""

    def __init__(self, model: str = EMBED_MODEL):
        self.model_name = model
        self._tok = self._model = None

    def _load(self):
        if self._model is None:
            from transformers import AutoModel, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name).eval()
        return self._tok, self._model

    def encode(self, texts, batch_size: int = 64) -> np.ndarray:
        import torch
        tok, mdl = self._load()
        out = []
        for i in range(0, len(texts), batch_size):
            b = tok([str(t)[:2000] for t in texts[i:i + batch_size]], padding=True, truncation=True, max_length=256,
                    return_tensors="pt")
            with torch.no_grad():
                h = mdl(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(e, dim=1).numpy())
        return np.vstack(out) if out else np.zeros((0, 384))


# ---- heads ---------------------------------------------------------------------------------------------

def fit_heads(X: np.ndarray, labels: pd.DataFrame, C: float = 1.0) -> Dict[str, np.ndarray]:
    """Two logistic heads on embeddings: intent (binary) and support (yes / no / other, multinomial)."""
    from sklearn.linear_model import LogisticRegression
    hi = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(X, labels["intent"].to_numpy())
    hs = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(X, labels["support"].to_numpy())
    return {"intent_coef": hi.coef_, "intent_b": hi.intercept_, "support_coef": hs.coef_, "support_b": hs.intercept_,
            "support_classes": np.array(hs.classes_, dtype=str), "version": np.array([HEADS_VERSION])}


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def apply_heads(X: np.ndarray, h: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """(n, 384) embeddings -> (n, 2) [tone, hype] and the (n,) intent probability."""
    p_int = 1 / (1 + np.exp(-(X @ h["intent_coef"].T + h["intent_b"]).ravel()))
    cls = [str(c) for c in h["support_classes"]]
    z = X @ h["support_coef"].T + h["support_b"]
    if len(cls) == 2:   # sklearn stores one row for a binary problem: P(class 1)
        p1 = 1 / (1 + np.exp(-z.ravel()))
        P = np.column_stack([1 - p1, p1])
    else:
        P = _softmax(z)
    p_yes = P[:, cls.index("yes")] if "yes" in cls else np.zeros(len(X))
    p_no = P[:, cls.index("no")] if "no" in cls else np.zeros(len(X))
    return np.column_stack([p_yes - p_no, p_yes * (1 - p_int)]), p_int


def save_heads(h: Dict[str, np.ndarray]) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    np.savez(heads_path, **h)


def load_heads() -> Optional[Dict[str, np.ndarray]]:
    if not heads_path.exists():
        return None
    z = np.load(heads_path, allow_pickle=False)
    h = {k: z[k] for k in z.files}
    return h if str(h.get("version", [""])[0]) == HEADS_VERSION else None


def train(embedder: Optional[Embedder] = None, verbose: bool = True) -> Dict[str, object]:
    """Download (once), embed, fit, save. Returns held-out accuracy so the report can show the judge's quality."""
    from sklearn.model_selection import train_test_split
    df = prepare(download_dataset())
    emb = embedder or Embedder()
    X = emb.encode(list(df["text"]))
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=7, stratify=df["support"])
    h = fit_heads(X[tr], df.iloc[tr])
    sc, p_int = apply_heads(X[te], h)
    t = df.iloc[te]
    acc_int = float(((p_int > 0.5).astype(int) == t["intent"].to_numpy()).mean())
    pred_sup = np.where(sc[:, 0] > 0.33, "yes", np.where(sc[:, 0] < -0.33, "no", "other"))
    acc_sup = float((pred_sup == t["support"].to_numpy()).mean())
    h = fit_heads(X, df)              # final heads use every label
    save_heads(h)
    res = {"n": len(df), "intent_yes_share": float(df["intent"].mean()), "heldout_intent_acc": round(acc_int, 3),
           "heldout_support_acc": round(acc_sup, 3)}
    if verbose:
        print(f"  conviction judge trained on {len(df)} WSB labels: {res}")
    return res


def ensure_heads(embedder: Optional[Embedder] = None) -> Dict[str, np.ndarray]:
    h = load_heads()
    if h is None:
        if os.getenv("RTSA_NLP_CONVICTION_TRAIN", "1").strip().lower() in ("0", "false", "no", "off"):
            raise RuntimeError("conviction heads not trained yet (RTSA_NLP_CONVICTION_TRAIN=0)")
        train(embedder)
        h = load_heads()
    return h
