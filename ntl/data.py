"""Load the Name That LLM data, locally (./data) or inside a Kaggle notebook."""

from pathlib import Path

import pandas as pd

# The 18 valid labels, sorted so they match the column order of sklearn's predict_proba.
LABELS = sorted([
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
])

_DATA_DIRS = [
    Path(__file__).resolve().parents[1] / "data",
    Path("/kaggle/input/competitions/name-that-llm"),
    Path("/kaggle/input/name-that-llm"),
]


def data_dir() -> Path:
    for path in _DATA_DIRS:
        if (path / "train.csv").exists():
            return path
    raise FileNotFoundError(
        "train.csv not found; run: uvx --with six kaggle competitions download name-that-llm -p data"
    )


def load_train() -> pd.DataFrame:
    df = pd.read_csv(data_dir() / "train.csv")
    df["text"] = df["text"].fillna("")
    assert set(df["model"]) == set(LABELS), "train labels differ from the 18 valid labels"
    return df


def load_test() -> pd.DataFrame:
    df = pd.read_csv(data_dir() / "test.csv")
    df["text"] = df["text"].fillna("")
    return df
