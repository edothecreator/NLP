"""
Phase 3 runner - apply the preprocessing pipeline to the whole corpus.

Reads the Phase 2 manifest, loads every .txt document, runs preprocess(), and
writes data/processed_comments.csv with:
    document_id, original_text, cleaned_text, tokens, sentiment_label

It then prints >=10 real before/after examples spanning labels and scripts.

Run:
    python src/run_preprocessing.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import config  # noqa: E402
import preprocessing as pp  # noqa: E402

PROCESSED_CSV = config.DATA_DIR / "processed_comments.csv"


def build() -> pd.DataFrame:
    manifest = pd.read_csv(config.MANIFEST, encoding="utf-8")
    rows = []
    for rec in manifest.to_dict(orient="records"):
        path = config.CORPUS_DIR / rec["filename"]
        original = path.read_text(encoding="utf-8")
        result = pp.preprocess(original, remove_stops=True, stem=False)
        rows.append(
            {
                "document_id": rec["doc_id"],
                "original_text": original,
                "cleaned_text": result["cleaned_text"],
                "tokens": " ".join(result["tokens"]),  # space-joined for CSV
                "sentiment_label": rec["class"],
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(PROCESSED_CSV, index=False, encoding="utf-8")
    return df


def has_latin(s: str) -> bool:
    return any("a" <= c.lower() <= "z" for c in s)


def show_examples(df: pd.DataFrame, n: int = 12) -> None:
    print("\n" + "=" * 78)
    print("BEFORE / AFTER EXAMPLES")
    print("=" * 78)

    picks: list[int] = []
    # a few from each label
    for label in df["sentiment_label"].unique():
        idx = df.index[df["sentiment_label"] == label][:3].tolist()
        picks.extend(idx)
    # add any Arabizi (Latin-containing) rows to cover both scripts
    latin_rows = df.index[df["original_text"].map(has_latin)][:3].tolist()
    picks.extend(latin_rows)
    # dedupe preserving order, cap at n
    seen = set()
    picks = [i for i in picks if not (i in seen or seen.add(i))][:n]

    for i in picks:
        r = df.loc[i]
        print(f"\n[{r['document_id']}] label={r['sentiment_label']}")
        print(f"  BEFORE: {r['original_text']}")
        print(f"  AFTER : {r['cleaned_text']}")
        print(f"  TOKENS: {r['tokens']}")


def main() -> None:
    config.ensure_dirs()
    df = build()
    print(f"[ok] Wrote {len(df):,} rows -> {PROCESSED_CSV}")

    # quick integrity stats
    empty_after = int((df["cleaned_text"].str.strip() == "").sum())
    print(f"[stats] Documents empty AFTER cleaning: {empty_after}")
    print(f"[stats] Mean tokens/doc: "
          f"{df['tokens'].str.split().map(len).mean():.2f}")

    show_examples(df, n=12)


if __name__ == "__main__":
    main()
