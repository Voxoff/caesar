"""The starter notebook's baseline: word + char TF-IDF into logistic regression (expect ~0.31)."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from ntl.cv import run_cv
from ntl.data import load_train

model = Pipeline([
    ("features", FeatureUnion([
        ("word_tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True)),
        ("char_tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=35000, sublinear_tf=True)),
    ])),
    ("clf", LogisticRegression(C=2.0, max_iter=1000)),
])

if __name__ == "__main__":
    run_cv(model, load_train(), "baseline_tfidf_lr")
