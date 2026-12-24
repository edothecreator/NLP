"""Audit the hand-written review lexicon against the train, validation and test splits."""

from __future__ import annotations

import json

import pandas as pd

from src.datasets import load_dataset, split_dataset
from src.experiment import OUTPUT, load_model, metrics
from src.preprocessing import clean_text
from src.review_language import CONTRAST, NEGATORS, POLARITY, review_signal
from src.review_model import SYMBOLS, classify
from src.scenarios import SCENARIOS


def split_row(name, part, model):
    texts = part.text.tolist()
    plain = part[[not SYMBOLS.search(text) for text in texts]]
    signals = [review_signal(text) for text in plain.text]
    covered = [(signal, label) for signal, label in zip(signals, plain.label, strict=True) if signal]
    with_rules = [row["label"] for row in classify(model, texts)]
    without_rules = [row["label"] for row in classify(model, texts, use_rules=False)]
    scores = metrics(part.label, with_rules), metrics(part.label, without_rules)
    return {
        "split": name, "n": len(part), "n_plain": len(plain),
        "rule_coverage": len(covered) / len(plain) if len(plain) else 0,
        "rule_accuracy": sum(signal == label for signal, label in covered) / len(covered) if covered else None,
        "accuracy_with_rules": scores[0]["accuracy"], "f1_macro_with_rules": scores[0]["f1_macro"],
        "accuracy_without_rules": scores[1]["accuracy"], "f1_macro_without_rules": scores[1]["f1_macro"],
    }


def document_frequency(texts):
    counts = {}
    for text in texts:
        for word in set(clean_text(text).split()):
            counts[word] = counts.get(word, 0) + 1
    return counts


def run(output=OUTPUT):
    use_myc = json.loads((output / "experiment.json").read_text(encoding="utf-8"))["use_myc"]
    splits = dict(zip(("train", "validation", "test"), split_dataset(load_dataset(use_myc=use_myc)), strict=True))
    model = load_model()
    audit = pd.DataFrame([split_row(name, part, model) for name, part in splits.items()])
    audit.to_csv(output / "lexicon_audit.csv", index=False)
    frequencies = {name: document_frequency(part.text) for name, part in splits.items()}
    scenario_words = {word for _, _, reviews in SCENARIOS for text, _ in reviews for word in clean_text(text).split()}
    lists = ([(word, "positive" if sign > 0 else "negative") for word, sign in POLARITY.items()]
             + [(word, "negator") for word in sorted(NEGATORS)] + [(word, "contrast") for word in sorted(CONTRAST)])
    terms = pd.DataFrame([{
        "word": word, "list": kind, **{f"df_{name}": counts.get(word, 0) for name, counts in frequencies.items()},
        "in_scenarios": word in scenario_words,
    } for word, kind in lists])
    terms.to_csv(output / "lexicon_terms_audit.csv", index=False)
    return audit, terms


def main():
    audit, terms = run()
    print(audit.round(4).to_string(index=False))
    unseen = terms[terms.df_train.eq(0)]
    print(f"\nLexicon entries: {len(terms)}")
    print(f"df_train == 0 and df_test > 0: {int(unseen.df_test.gt(0).sum())} "
          f"{unseen[unseen.df_test.gt(0)].word.tolist()}")
    absent = unseen[unseen.df_validation.eq(0) & unseen.df_test.eq(0)]
    print(f"df == 0 in every split: {len(absent)}")
    print(f"Share of lexicon words found in scenario texts: {terms.in_scenarios.mean():.3f}")


if __name__ == "__main__":
    main()
