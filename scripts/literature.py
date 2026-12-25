"""Build the comparative table and the numbered reference list from the group's extraction grid.

Grid rows keep their article_id as reference number, so the citations [1]-[n] in Section 2 match
submission/literature_extraction.csv. The project's data and tool references follow the grid.
Grid fields are copied as written; nothing is summarized or completed here.
"""

from __future__ import annotations

import csv
from pathlib import Path

GRID = Path(__file__).resolve().parents[1] / "submission" / "literature_extraction.csv"
TABLE_COLUMNS = (
    ("journal", "Journal"), ("quartile", "Quartile"), ("publication_year", "Year"),
    ("corpus_source", "Corpus"), ("corpus_size", "Size"), ("language_and_script", "Language and script"),
    ("algorithms", "Methods"),
)
PROJECT_REFERENCES = {
    "ref_mac": "Garouani, M. and Kharroubi, J. (2021). *MAC: An Open and Free Moroccan Arabic Corpus for "
               "Sentiment Analysis*. [Dataset and source citation](https://github.com/LeMGarouani/MAC).",
    "ref_myc": "Jbel, M., Jabrane, M., Hafidi, I. and Metrane, A. (2023). *Sentiment Analysis Dataset in Moroccan "
               "Dialect: Bridging the Gap Between Arabic and Latin Scripted Dialect*. "
               "[arXiv:2303.15987](https://arxiv.org/abs/2303.15987). [Dataset](https://github.com/MouadJb/MYC).",
    "ref_word2vec": "Mikolov, T., Chen, K., Corrado, G. and Dean, J. (2013). *Efficient Estimation of Word "
                    "Representations in Vector Space*. [arXiv:1301.3781](https://arxiv.org/abs/1301.3781).",
    "ref_ollama": "Ollama. *Tool calling*. [API guidance](https://docs.ollama.com/capabilities/tool-calling). "
                  "[{model} model card](https://ollama.com/library/{model}).",
}


def read_grid(path=GRID):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["reference"].strip()]
    numbers = [int(row["article_id"]) for row in rows]
    if numbers != list(range(1, len(rows) + 1)):
        raise ValueError("Grid article_id values must run 01..n without gaps for numeric citations.")
    return rows


def cell(value):
    return " ".join(value.split()).replace("|", "\\|")


def literature_table(rows):
    header = ["Ref.", *(label for _, label in TABLE_COLUMNS)]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    lines += ["| " + " | ".join([f"[{int(row['article_id'])}]", *(cell(row[key]) for key, _ in TABLE_COLUMNS)])
              + " |" for row in rows]
    return "\n".join(lines)


def link(value):
    value = value.strip()
    if not value:
        return ""
    url = value if value.startswith("http") else f"https://doi.org/{value}"
    return f" [{value}]({url})."


def references(rows, model):
    """Return the numbered reference list and the citation numbers of the project references."""
    entries = [f"{cell(row['reference']).rstrip('.')}. *{cell(row['journal'])}*.{link(row['doi_or_url'])}" for row in rows]
    numbers = {}
    for key, text in PROJECT_REFERENCES.items():
        entries.append(text.format(model=model))
        numbers[key] = str(len(entries))
    return "\n".join(f"{index}. {entry}" for index, entry in enumerate(entries, 1)), numbers
