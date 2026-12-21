"""
Phase 2 - Corpus organization for the MAC (Moroccan Arabic Corpus).

Pipeline (the ORIGINAL CSV is never modified):

  1. Preserve a COPY of the original CSV at data/raw/MAC corpus.csv.
  2. Clean: drop rows with empty/whitespace-only text, drop exact duplicate texts.
  3. Fix the 'diatectal' -> 'dialectal' typo in the variety column.
  4. Keep the sentiment classes decided in Phase 1 (positive/negative/neutral).
  5. Reproducible stratified sampling: PER_CLASS rows per class (seed=42).
  6. Create one folder per sentiment class (Dossier 1..N).
  7. Export every comment to an individual UTF-8 .txt file.
  8. Write manifest.csv mapping: doc_id, filename, class (+ variety, char_count).

Run:
    python src/prepare_corpus.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import config  # noqa: E402


def log(msg: str) -> None:
    print(msg, flush=True)


def preserve_original() -> None:
    """Copy the original CSV into data/raw/ without touching the source."""
    dst = config.RAW_DIR / config.RAW_CORPUS.name
    if not dst.exists():
        shutil.copy2(config.RAW_CORPUS, dst)
        log(f"[preserve] Copied original -> {dst}")
    else:
        log(f"[preserve] Copy already present -> {dst}")


def load_clean() -> pd.DataFrame:
    """Load the original CSV and apply cleaning. Returns a cleaned DataFrame."""
    df = pd.read_csv(config.RAW_CORPUS, encoding=config.ENCODING)
    n0 = len(df)
    log(f"[clean] Loaded {n0:,} raw rows")

    # 1. Drop rows with missing or whitespace-only text
    df = df.dropna(subset=[config.TEXT_COL]).copy()
    df[config.TEXT_COL] = df[config.TEXT_COL].astype(str).str.strip()
    df = df[df[config.TEXT_COL] != ""]
    log(f"[clean] After removing empty text: {len(df):,} "
        f"(-{n0 - len(df):,})")

    # 2. Drop exact duplicate texts (keep first occurrence)
    before = len(df)
    df = df.drop_duplicates(subset=[config.TEXT_COL], keep="first")
    log(f"[clean] After removing duplicate texts: {len(df):,} "
        f"(-{before - len(df):,})")

    # 3. Normalise the variety-column typo
    if config.VARIETY_COL in df.columns:
        df[config.VARIETY_COL] = df[config.VARIETY_COL].replace(
            {"diatectal": "dialectal"}
        )

    # 4. Normalise labels and keep only the chosen classes
    df[config.LABEL_COL] = df[config.LABEL_COL].astype(str).str.strip().str.lower()
    df = df[df[config.LABEL_COL].isin(config.KEEP_CLASSES)]
    log(f"[clean] After keeping {config.KEEP_CLASSES}: {len(df):,}")

    return df.reset_index(drop=True)


def stratified_sample(df: pd.DataFrame) -> pd.DataFrame:
    """Reproducible balanced sample: PER_CLASS rows per class (seed=42)."""
    parts = []
    for cls in config.KEEP_CLASSES:
        pool = df[df[config.LABEL_COL] == cls]
        n = min(config.PER_CLASS, len(pool))
        if n < config.PER_CLASS:
            log(f"[sample] WARNING: class '{cls}' has only {len(pool):,} "
                f"rows; sampling {n:,} instead of {config.PER_CLASS:,}")
        parts.append(pool.sample(n=n, random_state=config.RANDOM_SEED))

    sampled = pd.concat(parts, ignore_index=True)
    # Deterministic shuffle of the combined sample
    sampled = sampled.sample(frac=1.0, random_state=config.RANDOM_SEED).reset_index(
        drop=True
    )
    log(f"[sample] Total sampled: {len(sampled):,}")
    return sampled


def export_corpus(sampled: pd.DataFrame) -> pd.DataFrame:
    """
    Write one .txt per comment into its class folder and build the manifest.
    Returns the manifest DataFrame.
    """
    # Fresh corpus directory so re-runs are clean and reproducible
    if config.CORPUS_DIR.exists():
        shutil.rmtree(config.CORPUS_DIR)
    config.CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    for folder in config.CLASS_FOLDERS.values():
        (config.CORPUS_DIR / folder).mkdir(parents=True, exist_ok=True)

    rows = []
    # Per-class running counter for file numbering
    counters = {cls: 0 for cls in config.KEEP_CLASSES}

    # Use dict records: the original column 'class' is a Python keyword and
    # gets renamed by itertuples, so attribute access would silently fail.
    for rec in sampled.to_dict(orient="records"):
        text = rec[config.TEXT_COL]
        label = rec[config.LABEL_COL]
        variety = rec.get(config.VARIETY_COL, "")
        folder = config.CLASS_FOLDERS[label]

        counters[label] += 1
        doc_id = f"{label}_{counters[label]:05d}"
        filename = f"comment_{counters[label]:05d}.txt"
        rel_path = f"{folder}/{filename}"

        out_path = config.CORPUS_DIR / folder / filename
        out_path.write_text(text, encoding="utf-8")

        rows.append(
            {
                "doc_id": doc_id,
                "filename": rel_path,
                "class": label,
                "variety": variety,
                "char_count": len(text),
            }
        )

    manifest = pd.DataFrame(rows)
    manifest.to_csv(config.MANIFEST, index=False, encoding="utf-8")
    log(f"[export] Wrote {len(manifest):,} documents + manifest -> {config.MANIFEST}")
    return manifest


def verify(manifest: pd.DataFrame) -> None:
    """Self-checks: counts match, no empties, Arabic preserved."""
    log("\n" + "=" * 70)
    log("VERIFICATION")
    log("=" * 70)

    ok = True

    # 1. File count per folder vs manifest
    for cls, folder in config.CLASS_FOLDERS.items():
        on_disk = len(list((config.CORPUS_DIR / folder).glob("*.txt")))
        in_manifest = int((manifest["class"] == cls).sum())
        status = "OK" if on_disk == in_manifest else "MISMATCH"
        if on_disk != in_manifest:
            ok = False
        log(f"  [{status}] {folder:<10} disk={on_disk:<5} manifest={in_manifest}")

    total_disk = sum(
        len(list((config.CORPUS_DIR / f).glob("*.txt")))
        for f in config.CLASS_FOLDERS.values()
    )
    log(f"  Total files on disk: {total_disk:,} | manifest rows: {len(manifest):,}")
    if total_disk != len(manifest):
        ok = False

    # 2. No empty files + Arabic preserved
    empty = 0
    non_arabic = 0
    for rel in manifest["filename"]:
        p = config.CORPUS_DIR / rel
        content = p.read_text(encoding="utf-8")
        if not content.strip():
            empty += 1
        if not any("\u0600" <= ch <= "\u06ff" for ch in content):
            non_arabic += 1
    log(f"  Empty documents: {empty}")
    log(f"  Documents with NO Arabic characters: {non_arabic}")
    if empty > 0:
        ok = False

    log("\nRESULT: " + ("ALL CHECKS PASSED" if ok else "CHECKS FAILED"))


def main() -> None:
    config.ensure_dirs()
    preserve_original()
    df = load_clean()
    sampled = stratified_sample(df)
    manifest = export_corpus(sampled)

    log("\n" + "=" * 70)
    log("FINAL CLASS COUNTS")
    log("=" * 70)
    print(manifest["class"].value_counts().to_string())

    verify(manifest)


if __name__ == "__main__":
    main()
