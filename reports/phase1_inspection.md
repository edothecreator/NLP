# Phase 1 — Dataset Inspection Report

**Dataset:** MAC corpus (Moroccan Arabic Corpus) — `MAC corpus.csv`
**Source:** https://github.com/LeMGarouani/MAC
**Encoding:** UTF-8 (read cleanly, Arabic preserved)
**File size:** ~1.76 MB

## Schema

| Column   | Meaning                                  | dtype |
|----------|------------------------------------------|-------|
| `tweets` | Raw tweet text (Arabic / Darija)         | str   |
| `type`   | Sentiment label (the target class)       | str   |
| `class`  | Arabic variety: standard vs. dialectal   | str   |

## Raw counts

- **Total rows:** 18,087
- **Sentiment classes:** 4 (not 3)

| Sentiment | Count | %      |
|-----------|-------|--------|
| positive  | 9,897 | 54.72% |
| neutral   | 4,039 | 22.33% |
| negative  | 3,508 | 19.40% |
| mixed     | 643   | 3.56%  |

## Data quality issues

- **Missing text:** 3 rows have an empty `tweets` field.
- **Duplicates:** 5,371 fully duplicated rows; 5,453 duplicated tweet texts.
- **Label typo in variety column:** `class` contains `standard` (12,611), `dialectal` (5,464), and `diatectal` (12) — the last is a misspelling of `dialectal`.
- **Class imbalance:** positive dominates (~55%); mixed is tiny (~3.6%).

### After dropping null + duplicate tweets (12,633 unique rows)

| Sentiment | Count |
|-----------|-------|
| positive  | 6,443 |
| neutral   | 3,015 |
| negative  | 2,712 |
| mixed     | 463   |

The `mixed` class is the hard constraint: only 463 unique examples exist.

## Recommended sampling strategy (reproducible, ~3,000)

Because this is a text-mining coursework (BoW, TF-IDF, cosine similarity, Word2Vec),
clean and balanced data matters more than hitting exactly 3,000.

**Recommended: 3-class balanced, ~3,000 rows**

1. Preserve the original CSV untouched.
2. Drop rows with empty `tweets`; drop duplicate tweets.
3. Fix the `diatectal` -> `dialectal` typo in the variety column.
4. Drop `mixed` (only 463 unique rows — too few to balance to 1,000 and the
   weakest/most ambiguous sentiment category).
5. Sample 1,000 rows per class from {positive, neutral, negative} using
   `random_state=42` -> **3,000 balanced rows**, fully reproducible.

**Alternative: 4-class balanced, ~1,852 rows** — keep `mixed`, cap every class at
463 (the smallest). Balanced but smaller and noisier.

Recommendation: go with the **3-class balanced 3,000** option. It matches the ~3,000
target exactly, is balanced, and avoids the under-populated `mixed` class.
