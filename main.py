"""
Moroccan Darija Sentiment Analysis - reproducible pipeline orchestrator.

Runs the full Text-Mining pipeline in the correct order:

    1. inspect_dataset      inspect the raw MAC corpus (read-only)
    2. prepare_corpus       clean + stratified sample -> data/corpus/ (Dossiers)
    3. run_preprocessing    Darija preprocessing -> processed_comments.csv
    4. vectorization        Bag of Words + TF-IDF -> data/features/
    5. similarity           cosine similarity analysis -> results/
    6. word2vec_analysis    gensim Word2Vec -> model + results/   (needs gensim)
    7. visualization        all figures + analysis_summary.md

WORD2VEC / PYTHON 3.14 NOTE
---------------------------
gensim does not build on Python 3.14 (CPython 3.14 removed long-integer
internals its Cython extension relies on - gensim issue #3640). If gensim is
NOT importable in the current interpreter, steps 6 and 7 are automatically
re-executed with the Python 3.12 virtual environment at .venv-w2v (created
once with:  py -3.12 -m venv .venv-w2v  and  pip install -r requirements.txt).
If that venv is missing, those two steps are skipped with a clear message and
the rest of the pipeline still completes.

Usage:
    python main.py                 # run everything
    python main.py --skip-w2v      # skip Word2Vec + its figure
    python main.py --only 4 5      # run only steps 4 and 5
"""

from __future__ import annotations

import argparse
import runpy
import subprocess
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

VENV_W2V_PY = ROOT / ".venv-w2v" / "Scripts" / "python.exe"

# (step number, module file, needs_gensim)
STEPS = [
    (1, "inspect_dataset.py", False),
    (2, "prepare_corpus.py", False),
    (3, "run_preprocessing.py", False),
    (4, "vectorization.py", False),
    (5, "similarity.py", False),
    (6, "word2vec_analysis.py", True),
    (7, "visualization.py", True),  # fig7 needs gensim; degrades gracefully
]


def banner(text: str) -> None:
    print("\n" + "#" * 72)
    print(f"# {text}")
    print("#" * 72, flush=True)


def gensim_available() -> bool:
    try:
        import gensim  # noqa: F401
        return True
    except Exception:
        return False


def run_in_current(module_file: str) -> None:
    """Execute a src/ module as __main__ in this interpreter."""
    runpy.run_path(str(SRC / module_file), run_name="__main__")


def run_in_venv(module_file: str) -> int:
    """Execute a src/ module with the 3.12 Word2Vec venv interpreter."""
    rel = f"src/{module_file}"
    print(f"[delegate] {VENV_W2V_PY.name} {rel}")
    return subprocess.call([str(VENV_W2V_PY), rel], cwd=str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the Darija NLP pipeline.")
    ap.add_argument("--skip-w2v", action="store_true",
                    help="skip Word2Vec (step 6) and its figure dependency")
    ap.add_argument("--only", nargs="*", type=int, default=None,
                    help="run only these step numbers")
    args = ap.parse_args()

    has_gensim = gensim_available()
    has_venv = VENV_W2V_PY.exists()
    print(f"[env] python={sys.version.split()[0]}  gensim={'yes' if has_gensim else 'no'}"
          f"  w2v_venv={'yes' if has_venv else 'no'}")

    for num, module, needs_gensim in STEPS:
        if args.only and num not in args.only:
            continue
        if args.skip_w2v and num == 6:
            banner(f"STEP {num}: {module}  (SKIPPED via --skip-w2v)")
            continue

        banner(f"STEP {num}: {module}")

        if needs_gensim and not has_gensim:
            if has_venv:
                code = run_in_venv(module)
                if code != 0:
                    print(f"[warn] step {num} ({module}) exited with code {code}")
                continue
            else:
                print(f"[skip] step {num} needs gensim and no .venv-w2v found.\n"
                      f"       Create it:  py -3.12 -m venv .venv-w2v\n"
                      f"       then:        .venv-w2v\\Scripts\\pip install -r requirements.txt")
                continue

        run_in_current(module)

    banner("PIPELINE COMPLETE")
    print("Artifacts:")
    print("  data/corpus/            one folder per sentiment class (Dossiers)")
    print("  data/processed_comments.csv")
    print("  data/features/          BoW + TF-IDF matrices, vectorizers, w2v model")
    print("  results/                similarity tables + figures")
    print("  results/figures/        all charts")
    print("  results/analysis_summary.md")


if __name__ == "__main__":
    main()
