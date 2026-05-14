"""Classical TF-IDF baselines: Logistic Regression, Linear SVM, Multinomial NB."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def make_vectorizer(vc_cfg: dict) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(vc_cfg["ngram_min"], vc_cfg["ngram_max"]),
        max_features=vc_cfg["max_features"],
        min_df=vc_cfg["min_df"],
        sublinear_tf=vc_cfg["sublinear_tf"],
        strip_accents="unicode",
    )


def build(name: str, vc_cfg: dict) -> Pipeline:
    vec = make_vectorizer(vc_cfg)
    if name == "logistic_regression":
        clf = LogisticRegression(max_iter=2000, n_jobs=-1, C=4.0)
    elif name == "linear_svm":
        clf = LinearSVC(C=1.0)
    elif name == "multinomial_nb":
        clf = MultinomialNB()
    else:
        raise ValueError(f"Unknown baseline model: {name}")
    return Pipeline([("tfidf", vec), ("clf", clf)])
