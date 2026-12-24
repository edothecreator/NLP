# Darija Sentiment Intelligence

**Group 8 · MODNIBI MOUAD and MOHAMED ELKHANFAF · FST Marrakech**

The application analyzes batches of Moroccan Darija reviews. It predicts four
sentiments, groups themes, produces an Ollama opinion report with source IDs,
answers questions from the active batch, and tracks anonymous usage and
corrections in SQLite.

## Run the Group 8 project

On Windows, double-click **Lancer.cmd** from the project root. The launcher
uses the existing environment or creates one with Python 3.12 (py or uv).
The first run downloads MYC and trains the models. Install Ollama for local
generation. The launcher starts it and downloads Qwen if needed.
If Ollama is unavailable, classification, theme counts and review search
still work. The first setup requires an internet connection.

Open **Agent et assistant** and choose **Analyser les 6 exemples** or submit
your own anonymized reviews. **Lancer l’agent Ollama** generates a report.
Use **Poser une question** to search across Arabic, Arabizi and French,
including “Que disent les avis sur le prix ?”. Refreshing the browser
starts a fresh session. The SQLite database does not save review text.

### Manual setup

The project uses one Python 3.12 virtual environment (`.venv`) for the app,
the experiments, the notebooks and the tests. Python 3.11 and 3.13 also work;
Gensim does not build on Python 3.14. `requirements.txt` includes Streamlit,
Gensim and pytest, so a single install is enough.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.datasets --download-myc
.\.venv\Scripts\python.exe -m src.experiment
.\.venv\Scripts\python.exe -m src.themes
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Run the tests with the same environment. `tests/test_integration.py` reads the
historical MAC artifacts, so run `python main.py` once before it.

```powershell
.\.venv\Scripts\python.exe -X utf8 main.py
.\.venv\Scripts\python.exe -m pytest tests -v
```

Open the app at http://127.0.0.1:8501. The classical analysis and analytics
run locally with the model saved by `src.experiment`. For the assistant and
agent, start Ollama on loopback and pull the tool-capable model.

```powershell
ollama pull qwen3:1.7b
# Or start the workspace-local runtime and pull the same model
powershell -ExecutionPolicy Bypass -File scripts/ollama-local.ps1
```

The local helper uses `.ollama/runtime/ollama.exe` when present, or the installed
Ollama CLI. `DARIJA_OLLAMA_MODEL` and `DARIJA_OLLAMA_PORT` configure the app's
model tag and loopback port. If using a nondefault port, pass the same port to
the server helper with `-Port`. The model and training artifacts should be
generated locally. The app does not accept uploaded model files.

## Reproduce the experiments and submission

```powershell
.\.venv\Scripts\python.exe -m src.evaluate_agent
.\.venv\Scripts\python.exe scripts/build_notebooks.py
.\.venv\Scripts\python.exe scripts/build_submission.py
```

- `src.experiment` compares BoW, TF-IDF, character n-grams, light stemming,
  and Word2Vec with Naïve Bayes, KNN and a linear SVM with review cues. It writes validation and held-out
  metrics, confusion matrices, script-level metrics and the selected model.
- `src.themes` compares K-means and Ward CAH using a shared training sample.
- `src.evaluate_agent` runs ten fictional scenarios with and without tools, two
  scope checks, and a shared held-out comparison of classical, LLM and hybrid
  classification. The evaluation includes two prompt variants and temperatures.
- `notebooks/` holds the executed, commented notebooks. `submission/` holds
  the article draft, literature extraction grid, verified experiment outputs
  and defense materials. The literature selection, evidence extraction and
  comparative synthesis are the group's work.

Open [the PDF article draft](submission/article_draft.pdf),
[the PowerPoint](submission/Soutenance_Groupe_8.pptx), or
[the demo walkthrough](submission/demo.md). Use
[`article_source.md`](submission/article_source.md) to edit the article and run
`scripts/build_submission.py` to regenerate the draft with measured results.
Print the resulting HTML in A4 format for a new PDF.

The training corpus uses **dialectal MAC** and the public **MYC** raw export.
MYC adds real Latin-script and mixed-script opinions but provides two labels.
MAC provides the additional neutral and mixed labels. The MYC download is
pinned and remains in the local, ignored `data/external/` directory.
[MAC source](https://github.com/LeMGarouani/MAC)
[MYC source](https://github.com/MouadJb/MYC).

### Interpreting the benchmark

On the same 2,894 held-out comments, accuracy increased from 74.1% to 90.6%
and four-class macro F1 from 0.475 to 0.640. With emoji removed from these
inputs, accuracy is 76.1% and macro F1 is 0.530. Only 3 of 20 mixed comments
were recognized. These are corpus results. Product reviews still require
independent evaluation. The ten fictional scenarios are regression examples
known during development. Their scores cannot estimate real-world accuracy.

The linear SVM uses character and word TF-IDF plus writing-style features.
Separate views are trained with and without emoji. Plain text uses the
second view with validation-tuned offsets for rare classes. On short plain
reviews a bilingual lexicon can override the model when it detects clear
sentiment, negation or a factual statement. The method is shown for each
prediction. The agent uses any user corrections, and changing one clears
the old report. A review can mention multiple topics. Unknown topics are
grouped by TF-IDF and K-means when enough distinct comments remain.

The benchmark reports outcomes by source and script. Script groups differ in
class coverage. The agent benchmark measures a structured task contract,
reference IDs and label accuracy. The generated opinions require human review
for semantic fidelity. The dashboard distinguishes demo submissions from live
submissions and stores labels and event metadata in `data/analytics/`.

## Historical MAC-only exploration

A separate exploratory pipeline applies classic NLP techniques to Moroccan
Arabic (Darija) tweets: corpus organization, preprocessing, Bag of Words,
TF-IDF, cosine similarity, and Word2Vec, with analysis and visualization.

## Introduction

Moroccan Darija is a low-resource Arabic dialect written mostly in Arabic
script, with frequent dialectal spellings and occasional French / Latin-script
(Arabizi) borrowings. This project builds a complete, reproducible pipeline over
the **MAC** (Moroccan Arabic Corpus) dataset and demonstrates each technique
studied in class on real data — without training a classifier or fabricating
any evaluation metrics.

## Objectives

- Organize a sentiment corpus into one folder per class (the professor's
  "Dossier 1..N" requirement).
- Build a Darija-aware preprocessing pipeline (normalization, tokenization,
  stopwords, negation preservation).
- Represent documents with Bag of Words and TF-IDF.
- Measure document/class similarity with cosine similarity.
- Train and inspect a Word2Vec model.
- Analyze and visualize the results honestly, including limitations.

## Dataset source

- **MAC — Moroccan Arabic Corpus**: https://github.com/LeMGarouani/MAC
- File used: `MAC corpus.csv` (18,087 rows; columns `tweets`, `type`, `class`).
- `type` is the sentiment label (`positive`, `negative`, `neutral`, `mixed`);
  `class` is the Arabic variety (`standard` / `dialectal`).
- The original CSV is **never modified**. A byte-identical copy is preserved at
  `data/raw/MAC corpus.csv` (verified by an MD5 integration test).

## Corpus organization

The pipeline produces a balanced, reproducible sample of **3,000** documents
(1,000 per class) exported as individual UTF-8 `.txt` files, one folder per
sentiment class:

```
data/corpus/
├── manifest.csv            # doc_id, filename, class, variety, char_count
├── Positive/   comment_00001.txt ... comment_01000.txt
├── Negative/   comment_00001.txt ... comment_01000.txt
└── Neutral/    comment_00001.txt ... comment_01000.txt
```

The `mixed` class was dropped: after removing duplicates it had only 463 unique
rows — too few to balance to 1,000.

## Installation

Use the same single Python 3.12 `.venv` described in
[Manual setup](#manual-setup); it includes **gensim** for Word2Vec. Gensim does
**not** build on Python 3.14 (gensim issue #3640). `main.py` delegates the
Word2Vec steps to a separate `.venv-w2v` only when gensim is missing from the
interpreter that runs it.

## Execution

Run the whole pipeline in order:

```powershell
python main.py
```

Useful options:

```powershell
python main.py --skip-w2v        # skip Word2Vec and its figure
python main.py --only 4 5        # run only vectorization + similarity
```

Run individual phases:

```powershell
python src/inspect_dataset.py        # 1. inspect raw dataset
python src/prepare_corpus.py         # 2. build the class-folder corpus
python src/run_preprocessing.py      # 3. preprocess -> processed_comments.csv
python src/vectorization.py          # 4. BoW + TF-IDF
python src/similarity.py             # 5. cosine similarity
.venv-w2v\Scripts\python src/word2vec_analysis.py   # 6. Word2Vec (gensim)
python src/visualization.py          # 7. figures + summary
```

Tests:

```powershell
python tests/test_preprocessing.py   # unit tests (preprocessing)
python tests/test_integration.py     # integration tests (whole pipeline)
# or, with pytest installed:
python -m pytest tests/ -v
```

## NLP methodology

1. **Inspection** — encoding, columns, label counts, missing values,
   duplicates; a reproducible sampling proposal.
2. **Corpus organization** — drop empty/duplicate texts, fix a `diatectal`
   typo, stratified balanced sampling (`random_state=42`), export per-class
   `.txt` + manifest.
3. **Preprocessing** — remove URLs/mentions/HTML, unwrap hashtags, strip Arabic
   diacritics and tatweel, normalize Arabic letter variants, squeeze
   elongation, drop punctuation/emoji, whitespace tokenize, remove a custom
   Darija stopword list **while protecting negation words** (ما، ماشي، لا،
   machi، mashi). Stemming is available (Tashaphyne) but **off by default**
   because MSA stemmers over-stem Darija.
4. **Representation** — `CountVectorizer` (BoW) and `TfidfVectorizer` (TF-IDF)
   over the already-tokenized text; sparse matrices saved to disk.
5. **Cosine similarity** — nearest neighbours, intra/inter-class statistics
   from sampled pairs (no dense 3000×3000 matrix), a heatmap.
6. **Word2Vec** — gensim Skip-gram (`vector_size=100, window=5, min_count=5,
   epochs=50, sg=1, seed=42`); nearest words, pair similarities, PCA plot.
7. **Visualization** — class distribution, text length, top words, top TF-IDF
   terms, cosine heatmap, intra/inter similarity, Word2Vec PCA, script
   composition; plus `results/analysis_summary.md`.

## Results

- Balanced corpus: 1,000 positive / 1,000 negative / 1,000 neutral.
- Vocabulary (BoW/TF-IDF): **10,867** terms; matrix density ≈ 0.068% (sparse).
- Documents are short (≈ 7–8 content tokens on average), so TF-IDF similarity is
  low: **intra-class mean 0.0045** vs **inter-class mean 0.0027** — same-class
  comments are only *slightly* more similar.
- Word2Vec (719-word vocab) groups co-occurring words (religious/greeting
  cluster; المغرب near sports terms) — distributional, **not** sentiment.
- Figures in `results/figures/`; written analysis in
  `results/analysis_summary.md`.

> Raw word frequency is **not** evidence of sentiment, and nearest-neighbour
> words are **not** sentiment labels. No classifier was trained and no
> accuracy/F1 numbers are reported.

## Limitations

- **Small corpus / short texts** limit TF-IDF and especially Word2Vec quality.
- **No Arabizi transliteration** — the pipeline handles Latin-script text
  defensively but does not convert it; this MAC sample is ~100% Arabic script
  anyway (0 Latin-word tweets in 18,084).
- **Negation modelling** — negation words are preserved, but BoW/TF-IDF still do
  not model their effect on polarity.
- **Lossy normalization** — e.g. ة→ه, ئ→ي reduce sparsity but merge some
  distinct forms.
- **gensim / Python 3.14** incompatibility requires the separate 3.12 venv.

## Project structure

```
NLP-FINAL-PROJECT/
├── MAC corpus.csv              # ORIGINAL dataset (never modified)
├── main.py                     # pipeline orchestrator
├── requirements.txt
├── README.md
├── src/
│   ├── config.py               # paths, schema, seed, class config
│   ├── inspect_dataset.py      # phase 1
│   ├── prepare_corpus.py       # phase 2
│   ├── preprocessing.py        # phase 3 pipeline
│   ├── darija_stopwords.py     # custom stopwords + protected negation
│   ├── run_preprocessing.py    # phase 3 runner
│   ├── vectorization.py        # phase 4 BoW + TF-IDF
│   ├── similarity.py           # phase 5 cosine similarity
│   ├── word2vec_analysis.py    # phase 6 Word2Vec (gensim)
│   ├── visualization.py        # phase 7 figures + summary
│   └── arabic_plot.py          # Arabic RTL shaping helper
├── tests/
│   ├── test_preprocessing.py   # unit tests
│   └── test_integration.py     # pipeline integration tests
├── data/                       # GENERATED
│   ├── raw/MAC corpus.csv      # preserved copy
│   ├── corpus/                 # one folder per class + manifest.csv
│   ├── processed_comments.csv
│   └── features/               # BoW/TF-IDF matrices, vectorizers, w2v model
├── results/                    # GENERATED
│   ├── *.csv                   # similarity tables
│   ├── analysis_summary.md
│   ├── word2vec_pca.png
│   └── figures/                # all phase-7 charts
└── reports/                    # phase-1 report + final French report
```

## License / academic honesty

This is coursework. All numbers and figures are generated from the actual MAC
dataset by the scripts in `src/`. No results, references, or statistics were
fabricated.
