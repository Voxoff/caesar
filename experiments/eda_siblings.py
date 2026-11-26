"""Step 2 EDA: what separates the 18 models, and especially siblings from the same lab."""

import re
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ntl.cv import OOF_DIR, run_cv
from ntl.data import LABELS, load_train
from ntl.style import style_features, style_matrix

GROUPS = {
    "Gemini": ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "GPT": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "Claude": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    "GLM corner": ["glm-5.3", "glm-5.3-flash", "claude-fable-5", "claude-opus-5"],
}
TOKEN = re.compile(r"\w+|[^\w\s]")

style_model = make_pipeline(
    FunctionTransformer(style_matrix), StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)
)


def lab(label: str) -> str:
    return re.match(r"[a-z]+", label).group()


def lab_accuracy(df: pd.DataFrame) -> None:
    oof = pd.read_parquet(OOF_DIR / "baseline_tfidf_lr.parquet")
    assert (oof["id"] == df["id"]).all()
    pred = np.array(LABELS)[oof[LABELS].to_numpy().argmax(axis=1)]
    true = df["model"].to_numpy()
    right_lab = np.array([lab(p) == lab(t) for p, t in zip(pred, true)])
    print(f"Baseline: right lab {right_lab.mean():.0%} of the time; "
          f"right model when the lab is right {(pred == true)[right_lab].mean():.0%}")


def style_table(df: pd.DataFrame, feats: pd.DataFrame) -> None:
    for group, models in GROUPS.items():
        mask = df["model"].isin(models)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f_stat = np.nan_to_num(f_classif(feats[mask], df.loc[mask, "model"])[0])
        top = list(feats.columns[np.argsort(f_stat)[::-1][:6]])
        means = feats[mask].groupby(df.loc[mask, "model"])[top].mean().round(2)
        print(f"\n{group}: style features that differ most (per 100 words unless obvious)\n{means.to_string()}")


def _log_odds(a: Counter, b: Counter, background: Counter, min_count: int, prior: float = 1000.0):
    """Monroe et al. log-odds with an informative Dirichlet prior: z-score of a over-using a token vs b."""
    na, nb, total = sum(a.values()), sum(b.values()), sum(background.values())
    scores = []
    for tok, bg in background.items():
        if a[tok] + b[tok] < min_count:
            continue
        alpha = prior * bg / total
        da = np.log((a[tok] + alpha) / (na + prior - a[tok] - alpha))
        db = np.log((b[tok] + alpha) / (nb + prior - b[tok] - alpha))
        scores.append((tok, (da - db) / np.sqrt(1 / (a[tok] + alpha) + 1 / (b[tok] + alpha))))
    return sorted(scores, key=lambda s: -s[1])


def distinctive_tokens(df: pd.DataFrame, top_n: int = 8, min_count: int = 15) -> None:
    counts = {m: Counter(tok for t in df.loc[df["model"] == m, "text"] for tok in TOKEN.findall(t)) for m in LABELS}
    background = sum(counts.values(), Counter())
    for group, models in GROUPS.items():
        print(f"\n{group}: tokens each model over-uses vs its siblings (z-score)")
        for m in models:
            rest = sum((counts[o] for o in models if o != m), Counter())
            top = _log_odds(counts[m], rest, background, min_count)[:top_n]
            print(f"  {m}: " + ", ".join(f"{tok!r} {z:.1f}" for tok, z in top))


if __name__ == "__main__":
    df = load_train()
    lab_accuracy(df)
    style_table(df, style_features(df["text"]))
    distinctive_tokens(df)
    print()
    run_cv(style_model, df, "style_lr")
