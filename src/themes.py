"""Discover themes in submitted batches and compare corpus clustering methods."""

from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from src.config import RANDOM_SEED
from src.datasets import load_dataset, split_dataset
from src.experiment import OUTPUT, token_split
from src.preprocessing import preprocess, strip_mentions, strip_urls_html
from src.review_language import aspects
# Residue of HTML anchors in MYC comments (<a href=...>), the only markup token found in train tokens.
MARKUP = frozenset({"href"})
FOREIGN_FUNCTION_WORDS = frozenset(
    "le la les de des du et est un une en pour que qui dans ce pas "
    "the this you of and to is it in a i my".split()
)


def vectorize(texts, min_df=1):
    encoder = TfidfVectorizer(
        tokenizer=token_split, token_pattern=None, lowercase=False, min_df=min_df,
        sublinear_tf=True, max_features=9000,
    )
    return encoder, encoder.fit_transform(texts)


def describe(ids, labels, matrix, terms, top=6):
    topics = []
    for label in sorted(set(labels), key=lambda label: list(labels).index(label)):
        mask = labels == label
        average = np.asarray(matrix[mask].mean(axis=0)).ravel()
        top_indices = average.argsort()[-top:][::-1]
        topics.append({
            "theme_id": f"T{len(topics) + 1}",
            "terms": [str(terms[index]) for index in top_indices if average[index] > 0],
            "comment_ids": [str(doc) for doc, included in zip(ids, mask) if included],
            "count": int(mask.sum()),
        })
    return topics


def cluster_batch(comments):
    """Return themes and evidence references for one small, already validated batch."""
    groups, texts, ids = {}, [], []
    for i, text in enumerate(comments, 1):
        topics = aspects(text)
        for name in topics:
            groups.setdefault(name, []).append(f"C{i}")
        if not topics:
            texts.append(preprocess(text)["cleaned_text"])
            ids.append(f"C{i}")
    topics = [{"theme_id": name, "terms": [name], "comment_ids": members, "count": len(members)}
              for name, members in groups.items()]
    if not texts:
        return topics
    encoder, matrix = vectorize(texts)
    unique_count = len(set(texts))
    n_clusters = min(unique_count - 1, max(1, round(len(texts) ** 0.5)), 5)
    labels = np.zeros(len(texts), dtype=int)
    if n_clusters >= 2:
        with threadpool_limits(limits=2):
            labels = KMeans(n_clusters=n_clusters, n_init=10, random_state=RANDOM_SEED).fit_predict(matrix)
    return topics + describe(ids, labels, matrix, encoder.get_feature_names_out())


def run(use_myc=True, output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    docs = load_dataset(use_myc=use_myc)
    train, _, _ = split_dataset(docs)
    removed = MARKUP | FOREIGN_FUNCTION_WORDS
    train = train.assign(cluster_text=[" ".join(token for token in token_split(text) if token not in removed)
                                       for text in train["tokens"]])
    train = train[train["cluster_text"].ne("")]
    sample = train.sample(n=min(900, len(train)), random_state=RANDOM_SEED)
    encoder, matrix = vectorize(sample["cluster_text"], min_df=2)
    with threadpool_limits(limits=2):
        reduced = normalize(TruncatedSVD(n_components=40, random_state=RANDOM_SEED).fit_transform(matrix))
        rows, candidates = [], {}
        for k in (4, 6, 8, 10):
            for name, algorithm in (
                ("K-means", KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED)),
                ("CAH (Ward)", AgglomerativeClustering(n_clusters=k, linkage="ward")),
            ):
                labels = algorithm.fit_predict(reduced)
                rows.append({"algorithm": name, "k": k, "silhouette": silhouette_score(reduced, labels)})
                candidates[name, k] = labels
        summary = pd.DataFrame(rows)
        selected_k = int(summary.groupby("k")["silhouette"].mean().idxmax())
        coordinates = PCA(n_components=2, random_state=RANDOM_SEED).fit_transform(reduced)
        tree = linkage(reduced, method="ward")
    topics = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for name, ax in zip(("K-means", "CAH (Ward)"), axes):
        labels = candidates[name, selected_k]
        order = sorted(set(labels), key=lambda label: list(labels).index(label))
        for label, topic in zip(order, describe(sample.index, labels, matrix, encoder.get_feature_names_out()),
                                strict=True):
            members = np.flatnonzero(labels == label)
            closest = members[np.argsort(-(reduced[members] @ reduced[members].mean(axis=0)))[:3]]
            texts = [" ".join(strip_mentions(strip_urls_html(text)).split())[:100]
                     for text in sample["text"].iloc[closest]]
            topics.append({
                "algorithm": name, "theme": topic["theme_id"], "count": topic["count"],
                "top_terms": ", ".join(topic["terms"]),
                "example_ids": ", ".join(str(doc) for doc in sample.index[closest]),
                "example_texts": " | ".join(texts),
            })
        ax.scatter(*coordinates.T, c=labels, cmap="tab10", s=15, alpha=0.65)
        ax.set(title=f"{name}, k={selected_k}", xlabel="PC1", ylabel="PC2")
    fig.savefig(output / "theme_clusters.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    dendrogram(tree, ax=ax, truncate_mode="lastp", p=24, show_leaf_counts=True)
    ax.axhline((tree[-selected_k, 2] + tree[-selected_k + 1, 2]) / 2, color="black", linestyle="--")
    ax.set(title=f"Ward dendrogram (last 24 merges), dashed line = cut at k={selected_k}", ylabel="Merge distance")
    fig.savefig(output / "ward_dendrogram.png", dpi=150)
    plt.close(fig)
    summary["selected_k"] = summary["k"].eq(selected_k)
    summary.to_csv(output / "cluster_comparison.csv", index=False)
    pd.DataFrame(topics).to_csv(output / "cluster_terms.csv", index=False)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mac-only", action="store_true")
    args = parser.parse_args()
    print(run(use_myc=not args.mac_only).round(4).to_string(index=False))
