"""Load the two Group 8 corpora and produce a reproducible, clean split."""

from __future__ import annotations

import argparse
import csv
import re
from urllib.request import urlopen

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_DIR, RAW_CORPUS, RANDOM_SEED
from src.preprocessing import clean_text, preprocess

MYC_PATH = DATA_DIR / "external" / "MYC_DATA_RAW.csv"
MYC_REVISION = "645d51af6dce7bae3f27ffc3005e4d788d5ee2e4"
MYC_URL = f"https://raw.githubusercontent.com/MouadJb/MYC/{MYC_REVISION}/DATA_RAW.csv"
LABELS = ("negative", "neutral", "positive", "mixed")
ARABIC = re.compile(r"[\u0621-\u063A\u0641-\u064A\u066E-\u06D3\u0750-\u077F]")
LATIN = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ſ]")


def download_myc():
    MYC_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MYC_PATH.exists():
        return
    with urlopen(MYC_URL, timeout=45) as response:
        content = response.read(8_000_001)
    if len(content) > 8_000_000 or not content.startswith(b"\xff\xfe"):
        raise ValueError("Unexpected MYC file size or encoding")
    staging = MYC_PATH.with_suffix(".tmp")
    staging.write_bytes(content)
    staging.replace(MYC_PATH)


def script_of(text: str) -> str:
    text = clean_text(text)
    arabic, latin = bool(ARABIC.search(text)), bool(LATIN.search(text))
    if arabic and latin:
        return "Arabic + Latin"
    if arabic:
        return "Arabic"
    return "Latin" if latin else "Other"


def read_myc() -> pd.DataFrame:
    """The public UTF-16 export wraps each sentence/label pair in one field."""
    rows = []
    with MYC_PATH.open(encoding="utf-16", newline="") as handle:
        for fields in csv.reader(handle):
            if not fields:
                continue
            if len(fields) == 1:
                text, separator, polarity = fields[0].rpartition(",")
                if not separator:
                    continue
            else:
                text, polarity = ",".join(fields[:-1]), fields[-1]
            label = {"1": "positive", "-1": "negative", "1-": "negative"}.get(polarity.strip())
            if label:
                rows.append((text, label, "MYC", "dialectal"))
    return pd.DataFrame(rows, columns=["text", "label", "source", "variety"])


def load_dataset(*, use_myc: bool = True) -> pd.DataFrame:
    mac = pd.read_csv(RAW_CORPUS, usecols=["tweets", "type", "class"])
    mac.columns = ["text", "label", "variety"]
    mac["source"] = "MAC"
    mac["variety"] = mac["variety"].replace({"diatectal": "dialectal"})
    # Retain MAC's dialectal subset and all four available sentiment classes.
    mac = mac[mac["variety"].eq("dialectal")]
    if use_myc:
        if not MYC_PATH.exists():
            raise FileNotFoundError("Run python -m src.datasets --download-myc first, or pass --mac-only")
        mac = pd.concat([mac, read_myc()], ignore_index=True)
    docs = mac.dropna(subset=["text", "label"]).copy()
    docs["label"] = docs["label"].str.strip().str.lower()
    docs = docs[docs["label"].isin(LABELS)].copy()
    docs["text"] = docs["text"].str.strip()
    docs["script"] = docs["text"].map(script_of)
    docs["tokens"] = docs["text"].map(lambda text: preprocess(text)["cleaned_text"])
    docs = docs[docs["tokens"].ne("") & docs["script"].ne("Other")].copy()
    label_counts = docs.groupby("tokens")["label"].transform("nunique")
    docs = docs[label_counts.eq(1)].drop_duplicates("tokens").reset_index(drop=True)
    docs.index.name = "document_id"
    return docs


def split_dataset(docs: pd.DataFrame):
    """Stratify by source, label and script where support permits it."""
    by_script = docs["source"] + "/" + docs["label"] + "/" + docs["script"]
    by_source = docs["source"] + "/" + docs["label"]
    counts = by_script.value_counts()
    strata = by_script.where(by_script.map(counts).ge(12), by_source + "/Other")
    rare = strata.map(strata.value_counts()).lt(12)
    # Pool the full source/label group when its residual script stratum is tiny.
    strata = strata.where(~by_source.isin(by_source[rare]), by_source)
    train, held = train_test_split(docs, test_size=0.30, stratify=strata, random_state=RANDOM_SEED)
    validation, test = train_test_split(
        held, test_size=0.5, stratify=strata.loc[held.index], random_state=RANDOM_SEED
    )
    return train, validation, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-myc", action="store_true")
    parser.add_argument("--mac-only", action="store_true")
    args = parser.parse_args()
    if args.download_myc:
        download_myc()
    docs = load_dataset(use_myc=not args.mac_only)
    print(docs.groupby(["source", "script", "label"]).size().to_string())


if __name__ == "__main__":
    main()
