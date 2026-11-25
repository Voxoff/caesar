"""Cross-validation that mirrors the leaderboard: held-out prompts, scored by balanced accuracy."""

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold

from .data import LABELS

OOF_DIR = Path(__file__).resolve().parents[1] / "oof"


def _fit_and_score(model, X, y, train_idx, valid_idx):
    fitted = clone(model).fit(X.iloc[train_idx], y[train_idx])
    assert list(fitted.classes_) == LABELS, "label order must match ntl.data.LABELS"
    X_valid = X.iloc[valid_idx]
    if hasattr(fitted, "predict_proba"):
        return fitted.predict_proba(X_valid)
    return fitted.decision_function(X_valid)


def run_cv(model, df: pd.DataFrame, name: str, n_splits: int = 5, n_jobs: int = -1) -> np.ndarray:
    """Score a text -> label model with K-fold CV where each prompt sits in exactly one fold.

    Test prompts never appear in train, so grouping by prompt_id is what keeps the CV honest.
    Prints the score, per-label recall and the most common confusions, and saves out-of-fold
    scores to oof/<name>.parquet (one column per label, in LABELS order) for ensembling later.
    """
    X, y = df["text"], df["model"].to_numpy()
    folds = list(GroupKFold(n_splits=n_splits).split(X, y, groups=df["prompt_id"]))
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_and_score)(model, X, y, train_idx, valid_idx) for train_idx, valid_idx in folds
    )
    oof = np.zeros((len(df), len(LABELS)))
    for (_, valid_idx), scores in zip(folds, results):
        oof[valid_idx] = scores

    pred = np.array(LABELS)[oof.argmax(axis=1)]
    fold_scores = [balanced_accuracy_score(y[valid_idx], pred[valid_idx]) for _, valid_idx in folds]
    print(f"{name}: balanced accuracy {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f} over {n_splits} folds")

    cm = confusion_matrix(y, pred, labels=LABELS)
    recall = cm.diagonal() / cm.sum(axis=1)
    print("recall, worst first:", ", ".join(f"{LABELS[i]} {recall[i]:.2f}" for i in np.argsort(recall)))
    np.fill_diagonal(cm, 0)
    worst = np.argsort(cm, axis=None)[::-1][:8]
    print("top confusions (true -> predicted):", "; ".join(
        f"{LABELS[t]} -> {LABELS[p]} ({cm[t, p]})" for t, p in zip(*np.unravel_index(worst, cm.shape))
    ))

    OOF_DIR.mkdir(exist_ok=True)
    out = pd.DataFrame(oof, columns=LABELS)
    out.insert(0, "id", df["id"].to_numpy())
    out.to_parquet(OOF_DIR / f"{name}.parquet", index=False)
    return oof
