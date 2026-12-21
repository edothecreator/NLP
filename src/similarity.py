"""
Phase 5 - Cosine similarity analysis on the TF-IDF representation.

Efficiency
----------
TF-IDF rows are already L2-normalised by TfidfVectorizer, so cosine similarity
between rows i and j is simply their dot product. We therefore NEVER build a
dense 3000x3000 matrix. Instead:
  * nearest neighbours: one sparse vector  x  full sparse matrix  -> 1xN row
  * class statistics  : sampled pairs only (reproducible RNG)
  * heatmap           : a small reproducible sample (default 15 docs)

Reproducibility: all sampling uses numpy's Generator seeded with RANDOM_SEED.

Outputs (results/)
------------------
    nearest_neighbours.csv     5 most similar docs for several query docs
    class_similarity_stats.csv intra/inter-class mean/std/min/max
    similar_pairs.csv          most-similar and most-dissimilar example pairs
    cosine_heatmap.png         heatmap on a small reproducible sample

Run:
    python src/similarity.py
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless, no GUI
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy import sparse  # noqa: E402
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parent))
import config  # noqa: E402

FEATURES_DIR = config.DATA_DIR / "features"
PROCESSED_CSV = config.DATA_DIR / "processed_comments.csv"


def load() -> tuple[sparse.csr_matrix, pd.DataFrame]:
    """Load the TF-IDF matrix and align it with document metadata."""
    tfidf = sparse.load_npz(FEATURES_DIR / "tfidf_matrix.npz").tocsr()
    labels = pd.read_csv(FEATURES_DIR / "labels.csv", encoding="utf-8")
    processed = pd.read_csv(PROCESSED_CSV, encoding="utf-8")
    # labels.csv row order == matrix row order (both from vectorization.py)
    meta = labels.merge(
        processed[["document_id", "original_text", "cleaned_text"]],
        on="document_id",
        how="left",
    )
    assert len(meta) == tfidf.shape[0], "metadata/matrix row mismatch"
    return tfidf, meta


def nearest_neighbours(
    tfidf: sparse.csr_matrix, idx: int, k: int = 5
) -> list[tuple[int, float]]:
    """
    Top-k most similar docs to `idx`, EXCLUDING the doc itself.
    Sparse row x matrix -> dense 1xN similarity row (N floats only).
    """
    sims = cosine_similarity(tfidf[idx], tfidf).ravel()
    sims[idx] = -1.0  # exclude self
    top = np.argpartition(sims, -k)[-k:]
    top = top[np.argsort(sims[top])[::-1]]
    return [(int(j), float(sims[j])) for j in top]


def sampled_pair_sims(
    tfidf: sparse.csr_matrix,
    rows_a: np.ndarray,
    rows_b: np.ndarray,
    rng: np.random.Generator,
    n_pairs: int,
    same_group: bool,
) -> np.ndarray:
    """
    Draw n_pairs random (i, j) pairs and return their cosine similarities.
    Avoids any full dense matrix; computes one similarity per sampled pair.
    """
    sims = []
    attempts = 0
    max_attempts = n_pairs * 20
    while len(sims) < n_pairs and attempts < max_attempts:
        i = rng.choice(rows_a)
        j = rng.choice(rows_b)
        attempts += 1
        if same_group and i == j:
            continue
        s = float(tfidf[i].multiply(tfidf[j]).sum())  # dot of L2-normed rows
        sims.append(s)
    return np.array(sims)


def class_statistics(
    tfidf: sparse.csr_matrix, meta: pd.DataFrame, rng, n_pairs: int = 2000
) -> pd.DataFrame:
    """Intra-class and inter-class similarity stats from sampled pairs."""
    classes = sorted(meta["sentiment_label"].unique())
    idx_by_class = {
        c: meta.index[meta["sentiment_label"] == c].to_numpy() for c in classes
    }
    rows = []

    # Intra-class
    for c in classes:
        s = sampled_pair_sims(
            tfidf, idx_by_class[c], idx_by_class[c], rng, n_pairs, same_group=True
        )
        rows.append(
            {
                "comparison": f"{c} vs {c} (intra)",
                "type": "intra",
                "mean": s.mean(),
                "std": s.std(),
                "min": s.min(),
                "max": s.max(),
                "n_pairs": len(s),
            }
        )

    # Inter-class (unordered pairs)
    for a in range(len(classes)):
        for b in range(a + 1, len(classes)):
            ca, cb = classes[a], classes[b]
            s = sampled_pair_sims(
                tfidf, idx_by_class[ca], idx_by_class[cb], rng, n_pairs,
                same_group=False,
            )
            rows.append(
                {
                    "comparison": f"{ca} vs {cb} (inter)",
                    "type": "inter",
                    "mean": s.mean(),
                    "std": s.std(),
                    "min": s.min(),
                    "max": s.max(),
                    "n_pairs": len(s),
                }
            )
    return pd.DataFrame(rows)


def extreme_pairs(
    tfidf: sparse.csr_matrix, meta: pd.DataFrame, rng, n_sample: int = 60
):
    """
    From a reproducible sample, find the most-similar and most-dissimilar
    (but non-zero) document pairs for display.
    """
    sample = rng.choice(tfidf.shape[0], size=n_sample, replace=False)
    sub = tfidf[sample]
    sims = cosine_similarity(sub)  # n_sample x n_sample (small)
    np.fill_diagonal(sims, -1.0)

    # most similar pair
    i, j = np.unravel_index(np.argmax(sims), sims.shape)
    most_sim = (sample[i], sample[j], sims[i, j])

    # most dissimilar NON-zero pair (zero overlap is trivially 0 and common)
    masked = np.where(sims > 0, sims, np.inf)
    mi, mj = np.unravel_index(np.argmin(masked), masked.shape)
    least_sim = (sample[mi], sample[mj], sims[mi, mj])
    return most_sim, least_sim


def build_heatmap(tfidf, meta, rng, n: int = 15) -> Path:
    """Cosine heatmap on a small reproducible sample (ID labels, not Arabic)."""
    # Balanced small sample: n//classes per class for a readable block structure
    classes = sorted(meta["sentiment_label"].unique())
    per = max(1, n // len(classes))
    picks = []
    for c in classes:
        pool = meta.index[meta["sentiment_label"] == c].to_numpy()
        picks.extend(rng.choice(pool, size=per, replace=False).tolist())
    picks = np.array(picks)

    sims = cosine_similarity(tfidf[picks])
    labels = [
        f"{meta.loc[p, 'sentiment_label'][:3]}_{meta.loc[p, 'document_id'].split('_')[-1]}"
        for p in picks
    ]

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        sims, xticklabels=labels, yticklabels=labels, cmap="viridis",
        vmin=0, vmax=1, square=True, cbar_kws={"label": "cosine similarity"},
    )
    plt.title(f"Cosine similarity heatmap ({len(picks)} docs, grouped by class)")
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    out = config.RESULTS_DIR / "cosine_heatmap.png"
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def short(text: str, n: int = 50) -> str:
    text = str(text)
    return text if len(text) <= n else text[:n] + "..."


def main() -> None:
    config.ensure_dirs()
    rng = np.random.default_rng(config.RANDOM_SEED)
    tfidf, meta = load()
    print(f"[load] TF-IDF {tfidf.shape}, {len(meta):,} docs")

    # --- 1 & 2: nearest neighbours for a few reproducible query docs --------
    print("\n" + "=" * 72)
    print("5 MOST SIMILAR COMMENTS (self excluded)")
    print("=" * 72)
    queries = rng.choice(tfidf.shape[0], size=3, replace=False)
    nn_rows = []
    for q in queries:
        neighbours = nearest_neighbours(tfidf, int(q), k=5)
        print(f"\nQUERY [{meta.loc[q, 'document_id']}] "
              f"({meta.loc[q, 'sentiment_label']}): "
              f"{short(meta.loc[q, 'original_text'])}")
        for rank, (j, s) in enumerate(neighbours, 1):
            print(f"   {rank}. sim={s:.3f} [{meta.loc[j, 'document_id']}] "
                  f"({meta.loc[j, 'sentiment_label']}) "
                  f"{short(meta.loc[j, 'original_text'])}")
            nn_rows.append({
                "query_id": meta.loc[q, "document_id"],
                "query_label": meta.loc[q, "sentiment_label"],
                "query_text": meta.loc[q, "original_text"],
                "rank": rank,
                "neighbour_id": meta.loc[j, "document_id"],
                "neighbour_label": meta.loc[j, "sentiment_label"],
                "neighbour_text": meta.loc[j, "original_text"],
                "cosine": s,
                "same_class": meta.loc[q, "sentiment_label"] == meta.loc[j, "sentiment_label"],
            })
    pd.DataFrame(nn_rows).to_csv(
        config.RESULTS_DIR / "nearest_neighbours.csv", index=False, encoding="utf-8"
    )

    # --- 3,4,5: class similarity statistics ---------------------------------
    print("\n" + "=" * 72)
    print("CLASS SIMILARITY STATISTICS (sampled pairs)")
    print("=" * 72)
    stats = class_statistics(tfidf, meta, rng, n_pairs=2000)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print(stats.to_string(index=False))
    stats.to_csv(
        config.RESULTS_DIR / "class_similarity_stats.csv", index=False, encoding="utf-8"
    )

    intra_mean = stats.loc[stats["type"] == "intra", "mean"].mean()
    inter_mean = stats.loc[stats["type"] == "inter", "mean"].mean()

    # --- 7: extreme example pairs -------------------------------------------
    print("\n" + "=" * 72)
    print("HIGHLY SIMILAR vs DISSIMILAR EXAMPLES")
    print("=" * 72)
    most_sim, least_sim = extreme_pairs(tfidf, meta, rng, n_sample=60)
    ex_rows = []
    for tag, (i, j, s) in [("most_similar", most_sim), ("most_dissimilar_nonzero", least_sim)]:
        print(f"\n{tag}: cosine={s:.3f}")
        print(f"  A [{meta.loc[i,'document_id']}] ({meta.loc[i,'sentiment_label']}): {short(meta.loc[i,'original_text'],60)}")
        print(f"  B [{meta.loc[j,'document_id']}] ({meta.loc[j,'sentiment_label']}): {short(meta.loc[j,'original_text'],60)}")
        ex_rows.append({
            "pair_type": tag, "cosine": s,
            "a_id": meta.loc[i, "document_id"], "a_label": meta.loc[i, "sentiment_label"],
            "a_text": meta.loc[i, "original_text"],
            "b_id": meta.loc[j, "document_id"], "b_label": meta.loc[j, "sentiment_label"],
            "b_text": meta.loc[j, "original_text"],
        })
    pd.DataFrame(ex_rows).to_csv(
        config.RESULTS_DIR / "similar_pairs.csv", index=False, encoding="utf-8"
    )

    # --- 6: heatmap ----------------------------------------------------------
    hm = build_heatmap(tfidf, meta, rng, n=15)
    print(f"\n[plot] Heatmap saved -> {hm}")

    # --- answers to the required questions ----------------------------------
    print("\n" + "=" * 72)
    print("ANSWERS")
    print("=" * 72)
    print(f"Average intra-class similarity: {intra_mean:.4f}")
    print(f"Average inter-class similarity: {inter_mean:.4f}")
    verdict = ("slightly MORE" if intra_mean > inter_mean else "NOT clearly more")
    print(f"=> Same-class comments are {verdict} textually similar on average.")


if __name__ == "__main__":
    main()
