"""
Central configuration for the Moroccan Darija Sentiment Analysis project.

All paths are resolved relative to the project root so scripts work together
regardless of the current working directory.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Original dataset (DO NOT MODIFY - preserved as delivered)
RAW_CORPUS = PROJECT_ROOT / "MAC corpus.csv"

# Generated artifacts
DATA_DIR = PROJECT_ROOT / "data"          # all generated data lives here
RAW_DIR = DATA_DIR / "raw"                # a preserved COPY of the original CSV
CORPUS_DIR = DATA_DIR / "corpus"          # one folder per class (Dossier 1..N)
REPORT_DIR = PROJECT_ROOT / "reports"     # text/markdown reports
RESULTS_DIR = PROJECT_ROOT / "results"    # similarity tables, heatmaps
FIGURES_DIR = RESULTS_DIR / "figures"     # all Phase 7 charts

# Manifest mapping every exported document to its class
MANIFEST = CORPUS_DIR / "manifest.csv"

# Default local Ollama model: single source of truth shared with the PowerShell launchers
DEFAULT_OLLAMA_MODEL = (PROJECT_ROOT / "src" / "ollama_model.txt").read_text(encoding="utf-8").strip()

# ---------------------------------------------------------------------------
# Dataset schema (confirmed during Phase 1 inspection)
# ---------------------------------------------------------------------------
TEXT_COL = "tweets"      # the raw tweet text
LABEL_COL = "type"       # sentiment label (positive / negative / neutral / mixed)
VARIETY_COL = "class"    # Arabic variety (standard / dialectal)

ENCODING = "utf-8"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# Sampling target for the coursework corpus
SAMPLE_TARGET = 3000

# Sentiment classes kept for the balanced corpus (Phase 1 decision).
# 'mixed' is excluded: only 463 unique examples, too few to balance to 1000.
KEEP_CLASSES = ["positive", "negative", "neutral"]
PER_CLASS = 1000  # balanced sample size per kept class

# Human-friendly folder names (one Dossier per class)
CLASS_FOLDERS = {
    "positive": "Positive",
    "negative": "Negative",
    "neutral": "Neutral",
}


def ensure_dirs() -> None:
    """Create all generated-artifact directories if they do not exist."""
    for d in (DATA_DIR, RAW_DIR, CORPUS_DIR, REPORT_DIR,
              RESULTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
