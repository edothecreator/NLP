"""
Phase 4 - Text representation: Bag of Words and TF-IDF.

How preprocessing connects to vectorization
--------------------------------------------
Phase 3 already produced, per document, a space-separated string of final
tokens (column `cleaned_text` / `tokens` in data/processed_comments.csv):
normalized Arabic, negation preserved, stopwords removed. So here the
vectorizers must NOT re-tokenize or re-lowercase - doing so would diverge from
Phase 3 and could, for example, re-split or alter Arabic tokens.

We therefore configure both CountVectorizer and TfidfVectorizer with:
    * analyzer="word"
    * token_pattern = one-or-more non-whitespace (whitespace split) so each
      already-clean token maps 1:1 to a feature - a regex string, so the
      vectorizers stay picklable
    * lowercase=False  (Phase 3 already lowercased Latin; Arabic has no case)
    * preprocessor=None

This guarantees the feature space is exactly the Phase 3 vocabulary.

Outputs (data/features/)
------------------------
    bow_matrix.npz        sparse CountVectorizer matrix
    tfidf_matrix.npz      sparse TfidfVectorizer matrix
    count_vectorizer.pkl  fitted CountVectorizer
    tfidf_vectorizer.pkl  fitted TfidfVectorizer
    feature_names.txt     vocabulary, one term per line (UTF-8)
    labels.csv            document_id, sentiment_label (row order of matrices)

Run:
    python src/vectorization.py
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

sys.path.append(str(Path(__file__).resolve().parent))
import config  # noqa: E402

PROCESSED_CSV = config.DATA_DIR / "processed_comments.csv"
FEATURES_DIR = config.DATA_DIR / "features"


def load_corpus() -> pd.DataFrame:
    """Load processed corpus; guarantee no empty docs reach the vectorizer."""
    df = pd.read_csv(PROCESSED_CSV, encoding="utf-8")
    df["cleaned_text"] = df["cleaned_text"].fillna("").astype(str)
    before = len(df)
    # Drop docs that became empty after preprocessing (would break IDF / add
    # all-zero rows). Report how many were dropped for transparency.
    df = df[df["cleaned_text"].str.strip() != ""].reset_index(drop=True)
    dropped = before - len(df)
    print(f"[load] {len(df):,} documents (dropped {dropped} empty)")
    return df


def build_vectorizers(corpus: list[str]):
    """Fit BoW and TF-IDF on the SAME preprocessed corpus."""
    # token_pattern=r"\S+" means "a token is any run of non-whitespace", i.e.
    # pure whitespace splitting. Using a regex string (not a function) keeps the
    # fitted vectorizers fully picklable and portable across processes - no
    # custom function reference is baked into the pickle.
    common = dict(
        analyzer="word",
        preprocessor=None,
        lowercase=False,          # Phase 3 handled casing
        token_pattern=r"\S+",     # whitespace split, picklable
    )
    bow_vec = CountVectorizer(**common)
    bow = bow_vec.fit_transform(corpus)

    tfidf_vec = TfidfVectorizer(**common)   # default: l2 norm, smooth idf
    tfidf = tfidf_vec.fit_transform(corpus)
    return bow_vec, bow, tfidf_vec, tfidf


def top_terms_per_class(
    tfidf, tfidf_vec, labels: pd.Series, k: int = 20
) -> dict[str, list[tuple[str, float]]]:
    """Mean TF-IDF weight per term within each class -> top-k terms."""
    features = np.array(tfidf_vec.get_feature_names_out())
    out: dict[str, list[tuple[str, float]]] = {}
    for cls in sorted(labels.unique()):
        rows = np.where(labels.values == cls)[0]
        class_mean = np.asarray(tfidf[rows].mean(axis=0)).ravel()
        top_idx = class_mean.argsort()[::-1][:k]
        out[cls] = [(features[i], float(class_mean[i])) for i in top_idx]
    return out


def save_artifacts(bow_vec, bow, tfidf_vec, tfidf, df) -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(FEATURES_DIR / "bow_matrix.npz", bow)
    sparse.save_npz(FEATURES_DIR / "tfidf_matrix.npz", tfidf)
    with open(FEATURES_DIR / "count_vectorizer.pkl", "wb") as f:
        pickle.dump(bow_vec, f)
    with open(FEATURES_DIR / "tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(tfidf_vec, f)
    (FEATURES_DIR / "feature_names.txt").write_text(
        "\n".join(bow_vec.get_feature_names_out()), encoding="utf-8"
    )
    df[["document_id", "sentiment_label"]].to_csv(
        FEATURES_DIR / "labels.csv", index=False, encoding="utf-8"
    )
    print(f"[save] Artifacts written to {FEATURES_DIR}")


def main() -> None:
    config.ensure_dirs()
    df = load_corpus()
    corpus = df["cleaned_text"].tolist()
    labels = df["sentiment_label"]

    bow_vec, bow, tfidf_vec, tfidf = build_vectorizers(corpus)

    print("\n" + "=" * 70)
    print("MATRIX SHAPES & VOCABULARY")
    print("=" * 70)
    vocab_size = len(bow_vec.get_feature_names_out())
    print(f"Documents (rows)      : {bow.shape[0]:,}")
    print(f"Vocabulary size (cols): {vocab_size:,}")
    print(f"BoW matrix shape      : {bow.shape}  (sparse {bow.nnz:,} nonzeros)")
    print(f"TF-IDF matrix shape   : {tfidf.shape}  (sparse {tfidf.nnz:,} nonzeros)")
    density = bow.nnz / (bow.shape[0] * bow.shape[1]) * 100
    print(f"Matrix density        : {density:.4f}%  (sparse storage justified)")

    # ---- consistency: vocabularies identical ----
    same_vocab = list(bow_vec.get_feature_names_out()) == list(
        tfidf_vec.get_feature_names_out()
    )
    print(f"BoW & TF-IDF share identical vocabulary: {same_vocab}")

    # ---- top terms per class ----
    print("\n" + "=" * 70)
    print("TOP 20 TERMS PER CLASS (by mean TF-IDF weight)")
    print("=" * 70)
    tops = top_terms_per_class(tfidf, tfidf_vec, labels, k=20)
    for cls, terms in tops.items():
        print(f"\n--- {cls} ---")
        line = "  ".join(f"{t}({w:.3f})" for t, w in terms)
        print(line)

    # ---- example document vectors (BoW vs TF-IDF) ----
    print("\n" + "=" * 70)
    print("EXAMPLE DOCUMENT VECTORS (first non-empty doc)")
    print("=" * 70)
    feats = np.array(bow_vec.get_feature_names_out())
    doc0_bow = bow[0].toarray().ravel()
    doc0_tfidf = tfidf[0].toarray().ravel()
    nz = np.where(doc0_bow > 0)[0]
    print(f"document_id : {df.loc[0, 'document_id']}  label={df.loc[0, 'sentiment_label']}")
    print(f"text        : {corpus[0]}")
    print(f"{'term':<18}{'BoW count':>10}{'TF-IDF':>12}")
    for i in nz:
        print(f"{feats[i]:<18}{int(doc0_bow[i]):>10}{doc0_tfidf[i]:>12.4f}")

    save_artifacts(bow_vec, bow, tfidf_vec, tfidf, df)

    # ---- BoW vs TF-IDF comparison summary ----
    print("\n" + "=" * 70)
    print("BoW vs TF-IDF COMPARISON")
    print("=" * 70)
    print(
        "BoW   : raw term counts. Frequent-everywhere words (even after "
        "stopword removal) dominate; all terms weighted equally by frequency.\n"
        "TF-IDF: term frequency x inverse document frequency, L2-normalised. "
        "Down-weights terms common across many documents and boosts terms that "
        "are distinctive to few documents - better for finding class-specific, "
        "discriminative vocabulary (as the per-class top terms above show)."
    )


if __name__ == "__main__":
    main()
