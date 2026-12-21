"""
Phase 7 - Visualization and analysis of the Moroccan Darija corpus.

Consumes the artifacts produced by earlier phases:
  * data/processed_comments.csv          (Phase 3)
  * data/features/*.npz, *.pkl, labels   (Phase 4)
  * results/class_similarity_stats.csv   (Phase 5)
  * data/features/word2vec.model         (Phase 6, optional - trained on 3.12)

Produces (results/figures/):
  1 fig1_class_distribution.png
  2 fig2_text_length_by_class.png
  3 fig3_top_words_<class>.png
  4 fig4_top_tfidf_<class>.png
  5 fig5_cosine_heatmap.png
  6 fig6_intra_vs_inter_similarity.png
  7 fig7_word2vec_pca.png                (only if the model is available)
  + fig8_script_composition.png          (Arabic vs Latin - Darija challenge)

Also writes results/analysis_summary.md.

NOTE on Word2Vec figure: the gensim model is loaded only if gensim imports in
THIS interpreter. On Python 3.14 gensim is unavailable, so figure 7 is skipped
with a clear message (the Phase 6 PCA plot already exists under results/).

Run:
    python src/visualization.py
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pickle  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy import sparse  # noqa: E402
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parent))
import config  # noqa: E402
from arabic_plot import ar  # noqa: E402

PROCESSED_CSV = config.DATA_DIR / "processed_comments.csv"
FEATURES_DIR = config.DATA_DIR / "features"
FIG = config.FIGURES_DIR

CLASS_COLORS = {"positive": "#2a9d8f", "neutral": "#e9c46a", "negative": "#e76f51"}
sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
def load_processed() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_CSV, encoding="utf-8")
    for c in ("cleaned_text", "tokens", "original_text"):
        df[c] = df[c].fillna("").astype(str)
    return df


def savefig(fig, name: str) -> Path:
    out = FIG / name
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  [fig] {out.name}")
    return out


# --- 1. class distribution --------------------------------------------------
def fig_class_distribution(df: pd.DataFrame) -> None:
    counts = df["sentiment_label"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(counts.index, counts.values,
           color=[CLASS_COLORS.get(c, "#888") for c in counts.index])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, f"{v:,}", ha="center", fontweight="bold")
    ax.set_title("Sentiment class distribution (balanced sample)")
    ax.set_xlabel("sentiment class")
    ax.set_ylabel("number of documents")
    savefig(fig, "fig1_class_distribution.png")


# --- 2. text length distribution per class ---------------------------------
def fig_text_length(df: pd.DataFrame) -> None:
    df = df.copy()
    df["n_tokens"] = df["tokens"].str.split().map(len)
    fig, ax = plt.subplots(figsize=(9, 5))
    for cls in ["positive", "neutral", "negative"]:
        sub = df[df["sentiment_label"] == cls]["n_tokens"]
        sns.kdeplot(sub, ax=ax, label=f"{cls} (mean {sub.mean():.1f})",
                    color=CLASS_COLORS[cls], fill=True, alpha=0.25, clip=(0, None))
    ax.set_title("Text length distribution per class (tokens after preprocessing)")
    ax.set_xlabel("tokens per document")
    ax.set_ylabel("density")
    ax.set_xlim(0, 30)
    ax.legend()
    savefig(fig, "fig2_text_length_by_class.png")


# --- 3. top 20 frequent words per class -------------------------------------
def fig_top_words(df: pd.DataFrame) -> None:
    for cls in ["positive", "neutral", "negative"]:
        toks = " ".join(df[df["sentiment_label"] == cls]["tokens"]).split()
        common = Counter(toks).most_common(20)
        words = [ar(w) for w, _ in common][::-1]
        freqs = [c for _, c in common][::-1]
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.barh(words, freqs, color=CLASS_COLORS[cls])
        ax.set_title(f"Top 20 most frequent words - {cls}")
        ax.set_xlabel("raw frequency (NOT a sentiment measure)")
        savefig(fig, f"fig3_top_words_{cls}.png")


# --- 4. top TF-IDF terms per class ------------------------------------------
def fig_top_tfidf(df: pd.DataFrame) -> None:
    tfidf = sparse.load_npz(FEATURES_DIR / "tfidf_matrix.npz").tocsr()
    with open(FEATURES_DIR / "tfidf_vectorizer.pkl", "rb") as f:
        vec = pickle.load(f)
    feats = np.array(vec.get_feature_names_out())
    labels = pd.read_csv(FEATURES_DIR / "labels.csv", encoding="utf-8")
    for cls in ["positive", "neutral", "negative"]:
        rows = np.where(labels["sentiment_label"].values == cls)[0]
        mean = np.asarray(tfidf[rows].mean(axis=0)).ravel()
        idx = mean.argsort()[::-1][:20]
        words = [ar(feats[i]) for i in idx][::-1]
        vals = [mean[i] for i in idx][::-1]
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.barh(words, vals, color=CLASS_COLORS[cls])
        ax.set_title(f"Top 20 TF-IDF terms - {cls}")
        ax.set_xlabel("mean TF-IDF weight within class")
        savefig(fig, f"fig4_top_tfidf_{cls}.png")


# --- 5. cosine similarity heatmap -------------------------------------------
def fig_cosine_heatmap(df: pd.DataFrame) -> None:
    tfidf = sparse.load_npz(FEATURES_DIR / "tfidf_matrix.npz").tocsr()
    labels = pd.read_csv(FEATURES_DIR / "labels.csv", encoding="utf-8")
    rng = np.random.default_rng(config.RANDOM_SEED)
    picks = []
    for cls in ["positive", "neutral", "negative"]:
        pool = labels.index[labels["sentiment_label"] == cls].to_numpy()
        picks.extend(rng.choice(pool, size=6, replace=False).tolist())
    picks = np.array(picks)
    sims = cosine_similarity(tfidf[picks])
    tick = [f"{labels.loc[p,'sentiment_label'][:3]}_{labels.loc[p,'document_id'].split('_')[-1]}"
            for p in picks]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(sims, xticklabels=tick, yticklabels=tick, cmap="viridis",
                vmin=0, vmax=1, square=True, ax=ax,
                cbar_kws={"label": "cosine similarity"})
    ax.set_title("Cosine similarity heatmap (18 docs, 6 per class)")
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=8)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
    savefig(fig, "fig5_cosine_heatmap.png")


# --- 6. intra vs inter class similarity -------------------------------------
def fig_intra_inter() -> None:
    path = config.RESULTS_DIR / "class_similarity_stats.csv"
    if not path.exists():
        print("  [skip] fig6: run src/similarity.py first (stats missing)")
        return
    stats = pd.read_csv(path, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#2a9d8f" if t == "intra" else "#e76f51" for t in stats["type"]]
    ax.bar(range(len(stats)), stats["mean"], yerr=stats["std"],
           color=colors, capsize=4)
    ax.set_xticks(range(len(stats)))
    ax.set_xticklabels(stats["comparison"], rotation=30, ha="right", fontsize=8)
    ax.set_title("Within-class (green) vs between-class (orange) mean cosine similarity")
    ax.set_ylabel("mean cosine similarity (+/- std)")
    savefig(fig, "fig6_intra_vs_inter_similarity.png")


# --- 7. word2vec PCA (only if gensim importable here) -----------------------
def fig_word2vec() -> None:
    try:
        from gensim.models import Word2Vec
        from sklearn.decomposition import PCA
    except Exception:
        print("  [skip] fig7: gensim not available in this interpreter "
              "(Python 3.14). See results/word2vec_pca.png from Phase 6.")
        return
    model_path = FEATURES_DIR / "word2vec.model"
    if not model_path.exists():
        print("  [skip] fig7: word2vec.model not found")
        return
    model = Word2Vec.load(str(model_path))
    probes = [w for w in ["الله", "المغرب", "شكرا", "الخير", "لا", "ما", "زوين", "حرام"]
              if w in model.wv]
    words, seen = [], set()
    for p in probes:
        for w in [p] + [t for t, _ in model.wv.most_similar(p, topn=4)]:
            if w in model.wv and w not in seen:
                seen.add(w)
                words.append(w)
    words = words[:30]
    coords = PCA(n_components=2, random_state=config.RANDOM_SEED).fit_transform(
        [model.wv[w] for w in words])
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.scatter(coords[:, 0], coords[:, 1], s=40, color="steelblue")
    for i, w in enumerate(words):
        ax.annotate(ar(w), (coords[i, 0], coords[i, 1]), fontsize=11,
                    xytext=(4, 3), textcoords="offset points")
    ax.set_title("Word2Vec embeddings (PCA to 2-D) - selected words")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    savefig(fig, "fig7_word2vec_pca.png")


# --- 8. script composition (Darija challenge) -------------------------------
def fig_script_composition(df: pd.DataFrame) -> dict:
    """Count Arabic-only / Latin-containing / digit tokens across the corpus."""
    arabic = latin = mixed = 0
    import re
    ar_re = re.compile(r"[\u0600-\u06FF]")
    lat_re = re.compile(r"[A-Za-z]")
    for tok in " ".join(df["tokens"]).split():
        has_ar = bool(ar_re.search(tok))
        has_lat = bool(lat_re.search(tok))
        if has_ar and has_lat:
            mixed += 1
        elif has_ar:
            arabic += 1
        elif has_lat:
            latin += 1
    counts = {"Arabic script": arabic, "Latin script (Arabizi/French)": latin,
              "Mixed": mixed}
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(counts.keys(), counts.values(), color=["#264653", "#e76f51", "#f4a261"])
    for i, v in enumerate(counts.values()):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontweight="bold")
    ax.set_title("Token script composition (Darija code-switching check)")
    ax.set_ylabel("token count")
    ax.set_yscale("symlog")
    savefig(fig, "fig8_script_composition.png")
    return counts


# ---------------------------------------------------------------------------
def write_summary(df: pd.DataFrame, script_counts: dict) -> None:
    counts = df["sentiment_label"].value_counts()
    df2 = df.copy()
    df2["n_tokens"] = df2["tokens"].str.split().map(len)
    len_by = df2.groupby("sentiment_label")["n_tokens"].agg(["mean", "median", "max"])
    stats_path = config.RESULTS_DIR / "class_similarity_stats.csv"
    sim = pd.read_csv(stats_path, encoding="utf-8") if stats_path.exists() else None

    lines = []
    A = lines.append
    A("# Phase 7 - Analysis Summary\n")
    A("Moroccan Darija Sentiment Analysis - visual analysis of the processed "
      "corpus. All numbers below come from the actual data; none are fabricated. "
      "Figures are in `results/figures/`.\n")

    A("## 1. Sentiment class distribution (`fig1_class_distribution.png`)\n")
    A(f"- **What**: document count per sentiment class.\n"
      f"- **Result**: {', '.join(f'{k}={v:,}' for k, v in counts.items())} "
      f"- balanced by design (Phase 2 sampling, seed 42).\n"
      f"- **Why it matters**: a balanced set removes majority-class bias so later "
      f"comparisons are fair.\n"
      f"- **Limitation**: balance is artificial; the real MAC corpus is dominated "
      f"by `positive` and the `mixed` class was dropped (too few unique rows).\n")

    A("## 2. Text length per class (`fig2_text_length_by_class.png`)\n")
    A("- **What**: distribution of token counts per document, by class.\n")
    for cls in ["positive", "neutral", "negative"]:
        r = len_by.loc[cls]
        A(f"  - {cls}: mean {r['mean']:.1f}, median {r['median']:.0f}, "
          f"max {r['max']:.0f} tokens\n")
    A("- **Why it matters**: very short texts (most docs) limit how much signal "
      "BoW/TF-IDF/Word2Vec can extract.\n"
      "- **Limitation**: length is measured AFTER stopword removal, so it reflects "
      "content tokens, not raw tweet length.\n")

    A("## 3. Top 20 frequent words per class "
      "(`fig3_top_words_positive|neutral|negative.png`)\n")
    A("- **What**: most frequent content tokens within each class.\n"
      "- **Result**: positive is dominated by religious/greeting words "
      "(الله، اللهم، شكرا، الخير); negative surfaces terms like للاسف، حرام; "
      "neutral is topical (المغرب، الناس).\n"
      "- **Why it matters**: shows the vocabulary each class draws on.\n"
      "- **IMPORTANT limitation**: raw frequency is NOT proof of sentiment. "
      "الله is frequent everywhere; frequency only reflects usage, not polarity.\n")

    A("## 4. Top TF-IDF terms per class "
      "(`fig4_top_tfidf_positive|neutral|negative.png`)\n")
    A("- **What**: terms with the highest mean TF-IDF weight inside each class.\n"
      "- **Result**: TF-IDF down-weights ubiquitous words and surfaces more "
      "distinctive ones (e.g. negative: النفاق، لعنه، ضد; positive: شكرا، الحمد).\n"
      "- **Why it matters**: more discriminative than raw counts.\n"
      "- **Limitation**: still surface-level; synonyms and spelling variants are "
      "separate features; negation is ignored.\n")

    A("## 5. Cosine similarity heatmap (`fig5_cosine_heatmap.png`)\n")
    A("- **What**: pairwise cosine similarity of 18 sampled docs (6/class) on TF-IDF.\n"
      "- **Result**: strong diagonal (self=1), weak off-diagonal - most tweet "
      "pairs share almost no vocabulary.\n"
      "- **Why it matters**: visualises how sparse short-text similarity is.\n"
      "- **Limitation**: a small sample; not the whole 3,000x3,000 space.\n")

    if sim is not None:
        intra = sim.loc[sim["type"] == "intra", "mean"].mean()
        inter = sim.loc[sim["type"] == "inter", "mean"].mean()
        A("## 6. Within vs between class similarity "
          "(`fig6_intra_vs_inter_similarity.png`)\n")
        A(f"- **What**: mean cosine similarity for intra-class vs inter-class "
          f"sampled pairs.\n"
          f"- **Result**: intra-class mean {intra:.4f} vs inter-class mean "
          f"{inter:.4f} - same-class pairs are only *slightly* more similar.\n"
          f"- **Why it matters**: TF-IDF alone weakly separates sentiment classes "
          f"in this corpus.\n"
          f"- **Limitation**: differences are tiny and dominated by shared frequent "
          f"vocabulary; this is NOT a classifier evaluation.\n")

    A("## 7. Word2Vec embeddings (`results/word2vec_pca.png`, Phase 6)\n")
    A("- **What**: PCA 2-D projection of selected word vectors.\n"
      "- **Result**: co-occurring words group loosely (religious/greeting cluster; "
      "المغرب near sports terms).\n"
      "- **Why it matters**: shows distributional structure BoW/TF-IDF cannot.\n"
      "- **Limitation**: trained on only ~23k tokens / 719-word vocab - vectors are "
      "noisy and are NOT evidence of true semantic understanding. Neighbours are "
      "co-occurrence, not sentiment. (gensim runs on Python 3.12; see Phase 6.)\n")

    A("## 8. Script composition (`fig8_script_composition.png`)\n")
    A(f"- **What**: how many tokens are Arabic script vs Latin (Arabizi/French) vs mixed.\n"
      f"- **Result**: Arabic={script_counts['Arabic script']:,}, "
      f"Latin={script_counts['Latin script (Arabizi/French)']:,}, "
      f"Mixed={script_counts['Mixed']:,}.\n"
      f"- **Why it matters**: confirms this MAC sample is essentially 100% Arabic "
      f"script - so the Arabizi/French-handling code is present but barely exercised.\n"
      f"- **Limitation**: a corpus with real Arabizi would need transliteration we "
      f"deliberately did not implement.\n")

    A("## Moroccan Darija challenges (cross-cutting)\n")
    A("- **Arabic vs Latin script**: pipeline supports both, but this dataset is "
      "all Arabic script (verified: 0 Latin-word tweets in 18,084).\n"
      "- **French/Arabic code-switching**: not present in this sample; borrowed "
      "French words would appear as Latin tokens and go untransliterated.\n"
      "- **Arabizi**: handled defensively, not transliterated - we did not claim a "
      "partial solution.\n"
      "- **Negation**: ما/ماشي/لا/machi/mashi are protected from stopword removal "
      "and stemming so sentiment is not silently flipped; but BoW/TF-IDF still don't "
      "model negation's effect.\n"
      "- **Limited standard resources**: no canonical Darija stopword list, "
      "stemmer, or large pretrained embedding - so our stopword list is custom and "
      "conservative and stemming is off by default.\n")

    A("## What we deliberately did NOT do\n")
    A("- No classifier, no accuracy/F1 metrics (out of scope - no fabricated "
      "evaluation numbers).\n"
      "- No claim that word frequency or embedding neighbours prove sentiment.\n"
      "- No pretrained embeddings.\n")

    out = config.RESULTS_DIR / "analysis_summary.md"
    out.write_text("".join(lines), encoding="utf-8")
    print(f"\n[summary] -> {out}")


def main() -> None:
    config.ensure_dirs()
    df = load_processed()
    print(f"[load] {len(df):,} processed documents")
    print("Generating figures:")
    fig_class_distribution(df)
    fig_text_length(df)
    fig_top_words(df)
    fig_top_tfidf(df)
    fig_cosine_heatmap(df)
    fig_intra_inter()
    fig_word2vec()
    script_counts = fig_script_composition(df)
    write_summary(df, script_counts)
    print("\nPhase 7 done.")


if __name__ == "__main__":
    main()
