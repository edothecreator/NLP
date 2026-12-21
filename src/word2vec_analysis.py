"""
Phase 6 - Word2Vec analysis with gensim.

ENVIRONMENT NOTE
----------------
gensim does not build on Python 3.14 (its bundled Cython C extension uses
CPython long-integer internals removed in 3.14; see gensim issue #3640). This
script is therefore run with a dedicated Python 3.12 virtual environment
(.venv-w2v) where gensim 4.x has a prebuilt wheel. The rest of the project
still runs on Python 3.14. Run it via the venv interpreter:

    .venv-w2v/Scripts/python.exe src/word2vec_analysis.py

SCOPE / HONESTY
---------------
* This uses gensim's Word2Vec. It is NOT a from-scratch implementation. If your
  course requires implementing Word2Vec by hand, this does not satisfy that
  requirement and should not be presented as if it does.
* No pretrained embeddings are used - the model is trained ONLY on the MAC
  sample corpus (3,000 short tweets).
* Nearest neighbours reflect distributional co-occurrence, NOT sentiment
  labels. We do not interpret neighbours as positive/negative.

Outputs (results/ and data/features/)
--------------------------------------
    data/features/word2vec.model        trained gensim model
    results/w2v_similar_words.csv        most-similar words for probe terms
    results/w2v_pair_similarities.csv    pairwise word similarity scores
    results/word2vec_pca.png             2-D PCA projection of selected words
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure Arabic prints correctly even when the console default is cp1252 (Windows).
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover - older/odd stream objects
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from gensim.models import Word2Vec  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parent))
import config  # noqa: E402

PROCESSED_CSV = config.DATA_DIR / "processed_comments.csv"
FEATURES_DIR = config.DATA_DIR / "features"
MODEL_PATH = FEATURES_DIR / "word2vec.model"

# Reproducible training configuration
W2V_PARAMS = dict(
    vector_size=100,   # embedding dimension
    window=5,          # context window
    min_count=5,       # ignore words seen < 5 times (small corpus -> prune noise)
    epochs=50,         # more epochs compensate for a small corpus
    sg=1,              # 1 = Skip-gram (better for small data / rare words)
    seed=config.RANDOM_SEED,
    workers=1,         # workers=1 is REQUIRED for full reproducibility with seed
)


def load_sentences() -> list[list[str]]:
    """Load tokenized docs (space-separated tokens from Phase 3)."""
    df = pd.read_csv(PROCESSED_CSV, encoding="utf-8")
    df["tokens"] = df["tokens"].fillna("").astype(str)
    sentences = [t.split() for t in df["tokens"] if t.strip()]
    return sentences


def train(sentences: list[list[str]]) -> Word2Vec:
    model = Word2Vec(sentences=sentences, **W2V_PARAMS)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_PATH))
    return model


def main() -> None:
    config.ensure_dirs()
    sentences = load_sentences()
    n_tokens = sum(len(s) for s in sentences)
    print(f"[data] {len(sentences):,} sentences, {n_tokens:,} tokens total")

    model = train(sentences)
    vocab = model.wv.index_to_key
    print(f"[train] Vocabulary (min_count={W2V_PARAMS['min_count']}): "
          f"{len(vocab):,} words")
    print(f"[train] vector_size={W2V_PARAMS['vector_size']} "
          f"window={W2V_PARAMS['window']} epochs={W2V_PARAMS['epochs']} "
          f"sg={W2V_PARAMS['sg']} seed={W2V_PARAMS['seed']}")
    print(f"[save] Model -> {MODEL_PATH}")

    # Most frequent words actually in the model (data-driven probes)
    print("\n" + "=" * 70)
    print("TOP 15 MOST FREQUENT WORDS IN MODEL VOCAB")
    print("=" * 70)
    freq_top = vocab[:15]
    print("  ".join(freq_top))

    # --- 4 & 6: most similar words for frequent / sentiment-ish probes ------
    probes = ["الله", "المغرب", "شكرا", "الخير", "لا", "ما", "زوين", "حرام"]
    probes = [p for p in probes if p in model.wv] or freq_top[:5]
    print("\n" + "=" * 70)
    print("MOST SIMILAR WORDS (distributional, NOT sentiment)")
    print("=" * 70)
    sim_rows = []
    for w in probes:
        neigh = model.wv.most_similar(w, topn=6)
        pretty = ", ".join(f"{t}({s:.2f})" for t, s in neigh)
        print(f"\n{w}:\n   {pretty}")
        for rank, (t, s) in enumerate(neigh, 1):
            sim_rows.append({"word": w, "rank": rank,
                             "neighbour": t, "cosine": round(float(s), 4)})
    pd.DataFrame(sim_rows).to_csv(
        config.RESULTS_DIR / "w2v_similar_words.csv", index=False, encoding="utf-8"
    )

    # --- 5: explicit pairwise similarity scores -----------------------------
    print("\n" + "=" * 70)
    print("WORD-PAIR SIMILARITY SCORES")
    print("=" * 70)
    candidate_pairs = [
        ("الله", "اللهم"), ("الله", "ربي"), ("شكرا", "الخير"),
        ("المغرب", "البلد"), ("لا", "ما"), ("الخير", "حرام"),
    ]
    pair_rows = []
    for a, b in candidate_pairs:
        if a in model.wv and b in model.wv:
            s = float(model.wv.similarity(a, b))
            print(f"  sim({a}, {b}) = {s:.4f}")
            pair_rows.append({"word_a": a, "word_b": b, "cosine": round(s, 4)})
        else:
            miss = a if a not in model.wv else b
            print(f"  sim({a}, {b}) = N/A (OOV: {miss})")
    pd.DataFrame(pair_rows).to_csv(
        config.RESULTS_DIR / "w2v_pair_similarities.csv", index=False, encoding="utf-8"
    )

    # --- 9: PCA visualisation of selected words -----------------------------
    # Build a richer, de-duplicated set: each probe plus its top neighbours.
    viz_set: list[str] = []
    seen: set[str] = set()

    def add(word: str) -> None:
        if word in model.wv and word not in seen:
            seen.add(word)
            viz_set.append(word)

    for p in probes:
        add(p)
        for t, _ in model.wv.most_similar(p, topn=4):
            add(t)
    viz_words = viz_set[:30]
    vectors = [model.wv[w] for w in viz_words]
    coords = PCA(n_components=2, random_state=config.RANDOM_SEED).fit_transform(vectors)

    plt.figure(figsize=(11, 9))
    plt.scatter(coords[:, 0], coords[:, 1], s=40, color="steelblue")
    for i, w in enumerate(viz_words):
        # reverse Arabic for display only (matplotlib doesn't shape RTL)
        label = w[::-1]
        plt.annotate(label, (coords[i, 0], coords[i, 1]), fontsize=11,
                     xytext=(4, 3), textcoords="offset points")
    plt.title("Word2Vec embeddings (PCA to 2-D) - selected words\n"
              "(Arabic labels reversed for display; positions are real)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    out = config.RESULTS_DIR / "word2vec_pca.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"\n[plot] PCA figure -> {out}")


if __name__ == "__main__":
    main()
