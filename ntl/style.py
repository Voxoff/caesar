"""Hand-made writing-style features: punctuation habits, typography and sentence rhythm."""

import re

import numpy as np
import pandas as pd

# Regex patterns, each counted per 100 words.
PATTERNS = {
    "em_dash": "—",
    "em_dash_spaced": " — ",
    "em_dash_closed": r"\w—\w",
    "en_dash": "–",
    "spaced_hyphen": " - ",
    "curly_apostrophe": "’",
    "straight_apostrophe": "'",
    "curly_quote": "[“”]",
    "straight_quote": '"',
    "semicolon": ";",
    "colon": ":",
    "comma": ",",
    "parenthesis": r"\(",
    "question": r"\?",
    "exclamation": "!",
    "ellipsis": r"…|\.\.\.",
    "digit": r"\d",
    "math_symbol": "[=+×÷≈≤≥√π∞−]",
    "super_subscript": "[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻₀₁₂₃₄₅₆₇₈₉]",
    "accented": "[À-ÖØ-öø-ÿĀ-ž]",
    "contraction": r"\w[’'](?:t|s|re|ve|ll|d|m)\b",
    "eg_ie": r"\b(?:e\.g\.|i\.e\.)",
    "midsentence_capital": r"(?<=[a-z,;:] )[A-Z][a-z]+",
    "first_person": r"\b(?:I|me|my|we|our|us)\b",
    "second_person": r"\b(?:you|your|yours)\b",
}

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _sentence_stats(text: str) -> tuple[float, float, float]:
    lengths = [len(s.split()) for s in _SENTENCE_END.split(text) if s.strip()] or [0]
    return float(np.mean(lengths)), float(np.std(lengths)), float(max(lengths))


def style_features(texts) -> pd.DataFrame:
    """One row of style features per text."""
    texts = pd.Series(list(texts), dtype=str)
    n_words = texts.str.split().str.len().clip(lower=1)
    out = pd.DataFrame({name: texts.str.count(pattern) * 100 / n_words for name, pattern in PATTERNS.items()})
    out["log_words"] = np.log(n_words)
    out["mean_word_len"] = texts.str.count(r"\w") / n_words
    stats = np.array([_sentence_stats(t) for t in texts])
    out["words_per_sentence"], out["sentence_len_std"], out["longest_sentence"] = stats.T
    return out


def style_matrix(texts) -> np.ndarray:
    """style_features as an array, for sklearn's FunctionTransformer."""
    return style_features(texts).to_numpy()
