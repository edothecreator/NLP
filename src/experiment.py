"""Train and compare classical sentiment models on one held-out split."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from scipy.sparse import hstack
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix,
)
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

from src.config import RESULTS_DIR, RANDOM_SEED
from src.darija_stopwords import NEGATION_KEEP
from src.datasets import LABELS, load_dataset, script_of, split_dataset
from src.preprocessing import preprocess, stem_token
from src.review_model import SYMBOLS, classify, fit_review_model

OUTPUT = RESULTS_DIR / "group8"
MODEL_PATH = OUTPUT / "sentiment.joblib"
light_stem = lru_cache(maxsize=50_000)(stem_token)


def token_split(text):
    return text.split()


def fit_representation(name, texts):
    words = dict(tokenizer=token_split, token_pattern=None, lowercase=False, min_df=2)
    if name == "Word2Vec":
        return (Word2Vec(
            sentences=[text.split() for text in texts], vector_size=80,
            min_count=3, window=5, epochs=20, sg=1, seed=RANDOM_SEED, workers=1,
        ).wv,)
    if name == "BoW":
        return (CountVectorizer(**words).fit(texts),)
    if name == "TF-IDF + characters":
        return (
            TfidfVectorizer(**words, sublinear_tf=True).fit(texts),
            TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3,
                            max_features=35_000, sublinear_tf=True).fit(texts),
        )
    if name == "TF-IDF + light stemming":
        texts = [stem_text(text) for text in texts]
    return (TfidfVectorizer(**words, sublinear_tf=True).fit(texts),)


def stem_text(text):
    return " ".join(token if token in NEGATION_KEEP else light_stem(token) for token in text.split())


def transform(name, encoders, texts):
    if name == "Word2Vec":
        vectors = encoders[0]
        documents = np.zeros((len(texts), vectors.vector_size), dtype=np.float32)
        for index, text in enumerate(texts):
            known = [vectors[token] for token in text.split() if token in vectors]
            if known:
                documents[index] = np.mean(known, axis=0)
        return documents
    if name == "TF-IDF + light stemming":
        texts = [stem_text(text) for text in texts]
    matrices = [encoder.transform(texts) for encoder in encoders]
    return matrices[0] if len(matrices) == 1 else hstack(matrices, format="csr")


def metrics(actual, predicted):
    report = classification_report(
        actual, predicted, labels=list(LABELS), zero_division=0, output_dict=True
    )
    macro = report["macro avg"]
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision_macro": macro["precision"],
        "recall_macro": macro["recall"],
        "f1_macro": macro["f1-score"],
    }


def by_group(actual, predicted, groups, group_name):
    rows = []
    for group in sorted(set(groups)):
        mask = groups.eq(group)
        classes = sorted(set(actual[mask]))
        report = classification_report(
            actual[mask], predicted[mask], labels=classes, zero_division=0, output_dict=True
        )
        rows.append({
            "group_type": group_name, "group": group, "support": int(mask.sum()),
            "classes": ", ".join(classes), "accuracy": float(accuracy_score(actual[mask], predicted[mask])),
            "f1_macro": report["macro avg"]["f1-score"],
        })
    return rows


def load_model(path=MODEL_PATH):
    if not path.is_file():
        raise FileNotFoundError("Train the local model first with python -m src.experiment")
    return joblib.load(path)


def predict(model, comments):
    if "plain" in model:
        return [dict(row, script=script_of(text))
                for row, text in zip(classify(model, comments), comments, strict=True)]
    texts = [preprocess(text)["cleaned_text"] for text in comments]
    features = transform(model["representation"], model["encoders"], texts)
    estimator = model["classifier"]
    probabilities = estimator.predict_proba(features)
    labels = estimator.predict(features)
    return [
        {"label": str(label), "score": float(max(scores)), "script": script}
        for label, scores, script in zip(labels, probabilities, map(script_of, comments))
    ]


def save_confusion(model_name, matrix, destination):
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ConfusionMatrixDisplay(np.asarray(matrix), display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(model_name)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def run(use_myc=True, output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    docs = load_dataset(use_myc=use_myc)
    train, validation, test = split_dataset(docs)
    rows, matrices = [], {}
    best_validation, best = -1.0, None
    names = ("BoW", "TF-IDF", "TF-IDF + characters", "TF-IDF + light stemming", "Word2Vec")
    texts = [part["tokens"].tolist() for part in (train, validation, test)]
    counts = train["label"].value_counts()
    class_weights = (len(train) / train["label"].map(counts)) ** 0.5
    with threadpool_limits(limits=2):
        for representation in names:
            encoders = fit_representation(representation, texts[0])
            x_train, x_validation, x_test = [transform(representation, encoders, block) for block in texts]
            estimators = {
                "Gaussian Naïve Bayes" if representation == "Word2Vec" else "Multinomial Naïve Bayes":
                    GaussianNB() if representation == "Word2Vec" else MultinomialNB(alpha=0.5),
                "KNN": KNeighborsClassifier(n_neighbors=9, metric="cosine", algorithm="brute"),
            }
            if representation in {"BoW", "TF-IDF"}:
                estimators["Weighted Multinomial Naïve Bayes"] = MultinomialNB(alpha=0.5)
            if representation == "BoW":
                estimators["Majority baseline"] = DummyClassifier(strategy="most_frequent")
            for name, model in estimators.items():
                fit_options = {"sample_weight": class_weights} if name.startswith("Weighted") else {}
                model.fit(x_train, train["label"], **fit_options)
                val_score = metrics(validation["label"], model.predict(x_validation))["f1_macro"]
                predictions = model.predict(x_test)
                row = {
                    "model": name, "representation": representation, "validation_f1_macro": val_score,
                    **metrics(test["label"], predictions),
                }
                rows.append(row)
                key = f"{name} / {representation}"
                matrices[key] = confusion_matrix(test["label"], predictions, labels=LABELS).tolist()
                if name != "Majority baseline" and val_score > best_validation:
                    best_validation = val_score
                    best = {
                        "name": name, "representation": representation, "encoders": encoders,
                        "classifier": model, "test_predictions": predictions,
                    }
                print(f"{key}   validation macro F1 {val_score:.3f}", flush=True)
        candidate = fit_review_model(train)
        def review_labels(texts):
            return np.array([row["label"] for row in classify(candidate, texts)])

        val_score = metrics(validation.label, review_labels(validation.text.tolist()))["f1_macro"]
        predictions = review_labels(test.text.tolist())
        key = f"{candidate['name']} / {candidate['representation']}"
        rows.append({"model": candidate["name"], "representation": candidate["representation"],
                     "validation_f1_macro": val_score, **metrics(test.label, predictions)})
        matrices[key] = confusion_matrix(test.label, predictions, labels=LABELS).tolist()
        if val_score > best_validation:
            best = {**candidate, "test_predictions": predictions}
    selected = best.pop("test_predictions")
    best_key = f"{best['name']} / {best['representation']}"
    destination = output / MODEL_PATH.name
    staging = destination.with_suffix(".tmp")
    joblib.dump(best, staging, compress=3)
    staging.replace(destination)
    for row in rows:
        row["selected"] = (row["model"], row["representation"]) == (best["name"], best["representation"])
    results = pd.DataFrame(rows).sort_values("validation_f1_macro", ascending=False)
    results.to_csv(output / "model_comparison.csv", index=False)
    test[["label", "source", "script"]].assign(predicted=selected).to_csv(output / "held_out_predictions.csv")
    pd.DataFrame(
        by_group(test["label"], selected, test["source"], "source")
        + by_group(test["label"], selected, test["script"], "script")
    ).to_csv(output / "performance_by_group.csv", index=False)
    train[["source", "script", "label"]].groupby(["source", "script", "label"]).size().rename("count").to_csv(
        output / "training_distribution.csv"
    )
    (output / "confusion_matrices.json").write_text(
        json.dumps({"labels": LABELS, "matrices": matrices}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_confusion(best_key, matrices[best_key], output / "selected_confusion_matrix.png")
    stripped = [SYMBOLS.sub(" ", text) for text in test.text]
    stripped_labels = [row["label"] for row in predict(best, stripped)]
    (output / "experiment.json").write_text(
        json.dumps({
            "train": len(train), "validation": len(validation), "test": len(test),
            "use_myc": use_myc, "selected": best_key,
            "seed": RANDOM_SEED, "test_metrics": metrics(test["label"], selected),
            "without_emoji": metrics(test.label, stripped_labels),
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mac-only", action="store_true")
    args = parser.parse_args()
    print(run(use_myc=not args.mac_only).round(3).to_string(index=False))


if __name__ == "__main__":
    # Keep the serialized tokenizer importable by the web process.
    import src.experiment
    src.experiment.main()
