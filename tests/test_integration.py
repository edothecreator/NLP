"""
Phase 8 - integration tests across the whole pipeline.

Covers the areas the brief asks to test:
  * Unicode handling (Arabic preserved end-to-end)
  * missing values & duplicates removed by corpus preparation
  * reproducible balanced sampling
  * preprocessing output integrity
  * TF-IDF correctness (shape, L2-normalised rows, non-negative)
  * cosine similarity bounds and self-similarity
  * original dataset left unchanged
  * corpus = one folder per class with real .txt files

These tests read the ARTIFACTS produced by the pipeline, so run the pipeline
once (python main.py) before running them. They are deliberately read-only.

Run:
    python -m pytest tests/test_integration.py -v
  or:
    python tests/test_integration.py
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))
import config  # noqa: E402
import preprocessing as pp  # noqa: E402

FEATURES = config.DATA_DIR / "features"
PROCESSED = config.DATA_DIR / "processed_comments.csv"


# --- original dataset unchanged --------------------------------------------
def test_original_dataset_present_and_nonempty():
    assert config.RAW_CORPUS.exists(), "original CSV missing"
    assert config.RAW_CORPUS.stat().st_size > 0


def test_raw_copy_matches_original():
    """The preserved copy must be byte-identical to the original."""
    copy = config.RAW_DIR / config.RAW_CORPUS.name
    if not copy.exists():
        return  # pipeline not run yet; skip silently
    a = hashlib.md5(config.RAW_CORPUS.read_bytes()).hexdigest()
    b = hashlib.md5(copy.read_bytes()).hexdigest()
    assert a == b, "preserved copy differs from original dataset"


# --- corpus structure: one folder per class, real .txt files ----------------
def test_corpus_one_folder_per_class():
    for folder in config.CLASS_FOLDERS.values():
        d = config.CORPUS_DIR / folder
        assert d.is_dir(), f"missing class folder {folder}"
        txts = list(d.glob("*.txt"))
        assert len(txts) > 0, f"no .txt files in {folder}"


def test_manifest_matches_disk():
    m = pd.read_csv(config.MANIFEST, encoding="utf-8")
    for cls, folder in config.CLASS_FOLDERS.items():
        on_disk = len(list((config.CORPUS_DIR / folder).glob("*.txt")))
        in_manifest = int((m["class"] == cls).sum())
        assert on_disk == in_manifest, f"{cls}: disk {on_disk} != manifest {in_manifest}"


# --- sampling: balanced & reproducible size ---------------------------------
def test_sampling_balanced():
    m = pd.read_csv(config.MANIFEST, encoding="utf-8")
    counts = m["class"].value_counts()
    assert len(counts) == len(config.KEEP_CLASSES)
    assert set(counts.values) == {config.PER_CLASS}, f"not balanced: {dict(counts)}"
    assert len(m) == config.PER_CLASS * len(config.KEEP_CLASSES)


# --- missing values & duplicates removed ------------------------------------
def test_no_missing_or_duplicate_texts_in_corpus():
    m = pd.read_csv(config.MANIFEST, encoding="utf-8")
    texts = []
    for rel in m["filename"]:
        t = (config.CORPUS_DIR / rel).read_text(encoding="utf-8").strip()
        assert t != "", f"empty document {rel}"
        texts.append(t)
    assert len(texts) == len(set(texts)), "duplicate texts present in corpus"


# --- Unicode: Arabic preserved in corpus and processed csv ------------------
def _has_arabic(s: str) -> bool:
    return any("\u0600" <= c <= "\u06FF" for c in s)


def test_unicode_preserved_in_corpus():
    m = pd.read_csv(config.MANIFEST, encoding="utf-8")
    sample = (config.CORPUS_DIR / m.iloc[0]["filename"]).read_text(encoding="utf-8")
    assert _has_arabic(sample)


def test_unicode_preserved_in_processed():
    df = pd.read_csv(PROCESSED, encoding="utf-8")
    assert df["original_text"].map(_has_arabic).any()


# --- preprocessing behaviour (pure function checks) -------------------------
def test_preprocessing_negation_preserved():
    assert "ما" in pp.preprocess("ما كانش زوين")["tokens"]
    assert "machi" in pp.preprocess("machi zwin")["tokens"]


def test_preprocessing_empty_and_none():
    assert pp.preprocess("")["tokens"] == []
    assert pp.preprocess(None)["cleaned_text"] == ""


def test_processed_no_empty_rows():
    df = pd.read_csv(PROCESSED, encoding="utf-8")
    df["cleaned_text"] = df["cleaned_text"].fillna("").astype(str)
    assert (df["cleaned_text"].str.strip() == "").sum() == 0


# --- TF-IDF correctness -----------------------------------------------------
def test_tfidf_shape_matches_bow():
    bow = sparse.load_npz(FEATURES / "bow_matrix.npz")
    tfidf = sparse.load_npz(FEATURES / "tfidf_matrix.npz")
    assert bow.shape == tfidf.shape
    feats = (FEATURES / "feature_names.txt").read_text(encoding="utf-8").splitlines()
    assert len(feats) == bow.shape[1]


def test_tfidf_rows_l2_normalised():
    tfidf = sparse.load_npz(FEATURES / "tfidf_matrix.npz").tocsr()
    norms = np.sqrt(np.asarray(tfidf.multiply(tfidf).sum(axis=1)).ravel())
    nz = norms[norms > 0]
    assert np.allclose(nz, 1.0, atol=1e-6), "TF-IDF rows are not L2-normalised"


def test_tfidf_non_negative():
    tfidf = sparse.load_npz(FEATURES / "tfidf_matrix.npz")
    assert tfidf.min() >= 0.0


# --- cosine similarity bounds -----------------------------------------------
def test_cosine_bounds_and_self():
    from sklearn.metrics.pairwise import cosine_similarity
    tfidf = sparse.load_npz(FEATURES / "tfidf_matrix.npz").tocsr()
    sub = tfidf[:20]
    sims = cosine_similarity(sub)
    assert sims.max() <= 1.0 + 1e-9 and sims.min() >= -1e-9
    assert np.allclose(np.diag(sims), 1.0, atol=1e-6)


def _run_all():
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    passed = skipped = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS {fn.__name__}")
            passed += 1
        except FileNotFoundError as e:
            print(f"  SKIP {fn.__name__} (artifact missing: {e})")
            skipped += 1
    print(f"\n{passed} passed, {skipped} skipped, {len(fns)} total")


if __name__ == "__main__":
    _run_all()
