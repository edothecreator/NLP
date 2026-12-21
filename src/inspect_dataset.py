"""
Phase 1 - Dataset inspection for the MAC (Moroccan Arabic Corpus).

This script reads the ORIGINAL CSV without modifying it and reports:
  * encoding used to read the file
  * columns and dtypes
  * number of rows
  * distinct labels and per-class counts (no assumption on class count)
  * missing values per column
  * duplicate rows / duplicate texts
  * a short preview

It also computes a reproducible balanced sampling proposal targeting ~3000 rows.

Run:
    python src/inspect_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import config  # noqa: E402


def load_csv(path: Path) -> tuple[pd.DataFrame, str]:
    """Load the CSV trying a few encodings. Returns (df, encoding_used)."""
    encodings = ["utf-8", "utf-8-sig", "cp1256", "latin-1"]
    last_err: Exception | None = None
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc)
            return df, enc
        except (UnicodeDecodeError, UnicodeError) as exc:
            last_err = exc
            continue
    raise RuntimeError(f"Could not decode {path} with {encodings}: {last_err}")


def section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def propose_sampling(class_counts: pd.Series, target: int) -> dict[str, int]:
    """
    Propose a balanced per-class sample size.

    Takes min(target // n_classes, smallest_class) per class so the sample is
    balanced and never asks for more rows than a class actually has.
    """
    n_classes = len(class_counts)
    per_class_ideal = target // n_classes
    smallest = int(class_counts.min())
    per_class = min(per_class_ideal, smallest)
    return {str(cls): per_class for cls in class_counts.index}


def main() -> None:
    path = config.RAW_CORPUS
    section("FILE CHECK")
    if not path.exists():
        print(f"[MISSING] Expected dataset at: {path}")
        print(
            "\nDownload instructions:\n"
            "  1. Open https://github.com/LeMGarouani/MAC\n"
            "  2. Download the MAC corpus CSV file.\n"
            f"  3. Save it as: {path}\n"
            "Then re-run this script."
        )
        sys.exit(1)
    size_kb = path.stat().st_size / 1024
    print(f"[OK] Found dataset: {path}")
    print(f"     Size: {size_kb:,.1f} KB")

    df, enc = load_csv(path)

    section("ENCODING")
    print(f"Successfully read with encoding: {enc}")

    section("SHAPE & COLUMNS")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print("\nColumn dtypes:")
    print(df.dtypes.to_string())

    section("PREVIEW (first 5 rows)")
    with pd.option_context("display.max_colwidth", 60, "display.width", 120):
        print(df.head().to_string())

    section("MISSING VALUES (per column)")
    print(df.isna().sum().to_string())

    section("DUPLICATES")
    dup_rows = df.duplicated().sum()
    print(f"Fully duplicated rows: {dup_rows:,}")
    if config.TEXT_COL in df.columns:
        dup_text = df.duplicated(subset=[config.TEXT_COL]).sum()
        print(f"Duplicated '{config.TEXT_COL}' values: {dup_text:,}")

    # ---- Label analysis (no assumption about number of classes) ----
    section("SENTIMENT LABEL DISTRIBUTION")
    if config.LABEL_COL not in df.columns:
        print(f"[WARN] Expected label column '{config.LABEL_COL}' not found.")
        print(f"Available columns: {list(df.columns)}")
        return
    label_counts = df[config.LABEL_COL].value_counts(dropna=False)
    n_classes = label_counts.shape[0]
    print(f"Number of distinct sentiment classes: {n_classes}")
    print("\nPer-class counts:")
    for cls, cnt in label_counts.items():
        pct = cnt / len(df) * 100
        print(f"  {str(cls):<12} {cnt:>7,}  ({pct:5.2f}%)")

    # ---- Variety column (standard / dialectal), if present ----
    if config.VARIETY_COL in df.columns:
        section(f"ARABIC VARIETY DISTRIBUTION ('{config.VARIETY_COL}')")
        var_counts = df[config.VARIETY_COL].value_counts(dropna=False)
        for cls, cnt in var_counts.items():
            pct = cnt / len(df) * 100
            print(f"  {str(cls):<12} {cnt:>7,}  ({pct:5.2f}%)")

    # ---- Sampling proposal ----
    section("REPRODUCIBLE SAMPLING PROPOSAL (~3000, balanced)")
    valid = label_counts[label_counts.index.notna()]
    proposal = propose_sampling(valid, config.SAMPLE_TARGET)
    total = sum(proposal.values())
    print(f"Target: ~{config.SAMPLE_TARGET} rows, balanced across {len(proposal)} classes")
    print(f"Random seed: {config.RANDOM_SEED}")
    print("\nProposed per-class sample size:")
    for cls, n in proposal.items():
        print(f"  {cls:<12} {n:>6,}")
    print(f"\nTotal sampled: {total:,}")


if __name__ == "__main__":
    main()
