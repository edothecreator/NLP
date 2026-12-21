# Moroccan Darija Sentiment Analysis — Text Mining Project

A university Text-Mining project applying classic NLP techniques to Moroccan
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

Main pipeline (Python 3.11–3.14):

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Word2Vec needs **gensim**, which does **not** build on Python 3.14
(gensim issue #3640). Create a dedicated Python 3.12 environment for it:

```powershell
py -3.12 -m venv .venv-w2v
.venv-w2v\Scripts\pip install -r requirements.txt gensim
```

`main.py` auto-detects `.venv-w2v` and delegates the Word2Vec steps to it. If
you are already on Python ≤ 3.13, a single environment is enough.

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
