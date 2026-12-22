# Darija Sentiment Intelligence

**Sentiment classification, thematic clustering and evidence-linked reporting for Moroccan Darija**

MODNIBI MOUAD and MOHAMED ELKHANFAF  
FST Marrakech · IRSI 3 · NLP & Web Analytics · 2026–2027

**Working draft. The group’s literature review and comparative discussion are pending.**

## Abstract

We implemented a platform for exploring short Moroccan Darija opinions in Arabic, Latin and mixed script. The experimental corpus combines dialectal records from the Moroccan Arabic Corpus (MAC) with the Moroccan YouTube Corpus (MYC). It retains negative, neutral, positive and mixed sentiment labels. We compare Naïve Bayes and K-nearest neighbors across sparse and dense representations and use K-means and hierarchical clustering to explore themes. The test split contains **2,894** opinions. The classical model selected on validation reaches **90.6% accuracy** and **0.640 macro F1**. An Ollama agent calls classification and clustering tools to generate reports linked to original comments. A Streamlit interface logs anonymous interaction and correction events. Coverage varies by source, script and sentiment.

**Keywords** — Moroccan Darija, sentiment analysis, Arabizi, code-switching, topic discovery, tool calling, online reputation

## 1. Introduction

Moroccan Darija can be written in Arabic, Latin characters and Arabic–Latin mixtures. Arabizi also uses digits to represent some sounds. Spelling variation and code-switching affect which words and character patterns a statistical model encounters. Short opinions may include approval and criticism together, which calls for keeping the mixed label where the corpus provides one.

The application answers three questions. How well do classical representations classify sentiment across sources and scripts? Which themes emerge when comments are clustered without sentiment labels? Can a local language model turn classification and clustering outputs into a report the reader can trace to submitted comments?

The work joins preprocessing, held-out classification, unsupervised clustering, a local agent and web usage analysis. Sections 2–5 cover the literature, experimental design, measured results and remaining limitations.

<div class="page-break"></div>

## 2. State of the Art

**Section for the authors’ synthesis of 20 verified Q1–Q3 journal articles.** The companion extraction grid records the research question, corpus, methods, measured outcomes, contributions and limitations for each chosen paper. The research protocol records the search query and selection criteria. The final section should compare corpus and evaluation conditions before interpreting differences in scores, and identify how the present project addresses a specific gap.

The experiments use MAC and MYC as data sources [1, 2]. The MYC dataset publication describes annotated Arabic- and Latin-script Moroccan comments [2]. The journal review uses its own inclusion criteria and evidence table.

## 3. Experimental Study

### 3.1 Corpus and partitions

MAC contains labeled Moroccan Arabic tweets and includes standard and dialectal variety labels [1]. We retain its dialectal records. MYC contributes labeled comments from Moroccan YouTube channels and provides both Arabic and Latin text [2]. MAC contributes four sentiment labels. MYC contributes positive and negative labels. This asymmetry limits interpretation of script-level results.

We exclude empty text and comments with no remaining analyzable tokens. Duplicate documents are identified by their normalized, stopword-filtered token sequence. If equivalent sequences have conflicting labels, we exclude that group. Other repeated sequences occur once. The deterministic partition uses 70% for training, 15% for validation and 15% for testing, with stratification by source, label and script when support allows. Sparse script strata are pooled within source and label.

| Training | Validation | Test | Total |
| --- | --- | --- | --- |
| 13,501 | 2,893 | 2,894 | 19,288 |

*Table 1. Partition sizes after cleaning and deduplication.*

### 3.2 Preprocessing and representations

We normalize common Arabic letter variants and remove diacritics, elongation, punctuation and links. Script-specific casing and repetition handling preserves Latin text, accented letters and digits used in Arabizi. We keep Darija negation words through stopword filtering. Transliteration is outside the implemented preprocessing. The experiment tests an Arabic light stemmer as a separate TF-IDF variant because stemming tools designed for standard Arabic may alter useful dialect forms.

Representations include bag-of-words counts, word TF-IDF, word and character TF-IDF, stemmed TF-IDF, and mean Word2Vec embeddings. The Word2Vec model uses Skip-gram [3]. Vocabulary, inverse document frequencies and embeddings are fitted on training documents. Near-neighbor analysis uses cosine similarity. The additional PCA and pairwise examples for the historical MAC-only sample can be regenerated with `main.py`.

<div class="page-break"></div>

### 3.3 Model training and clustering

We compare Multinomial Naïve Bayes on nonnegative vectors, Gaussian Naïve Bayes on Word2Vec averages and cosine K-nearest neighbors. The majority class is the reference baseline. Weighted Multinomial Naïve Bayes uses weights proportional to the inverse square root of each label’s training frequency. Validation macro F1 selects the application model. We report test accuracy, macro precision, recall, F1 and confusion matrices.

We also train class-weighted linear SVMs on word and character TF-IDF with writing-style features. One view retains emoji and one excludes them. For plain text, validation-based margin offsets favor mixed and neutral classes. A short-review lexicon can override predictions for explicit sentiment, negation and factual updates. We measure this complete pipeline and repeat inference after removing emoji from the test inputs.

We project TF-IDF for 900 training documents with truncated SVD and compare K-means and Ward clustering at 4, 6, 8 and 10 clusters by mean silhouette. Mean TF-IDF ranks the terms in each cluster. Submitted reviews can match several multilingual topic groups, also used in retrieval. K-means groups unmatched reviews when enough distinct texts remain.

### 3.4 Agent, retrieval and evaluation

Ollama serves the local Qwen3 model [4]. The agent receives a batch-analysis task and selects calls to a trained sentiment classifier and a thematic clustering tool. The application validates tool names and references. A report draws on excerpts and tool results, links observations to comment IDs and logs the tool execution. The assistant retrieves candidate comments from the active batch using TF-IDF cosine similarity and passes matching evidence to Ollama. The application handles anonymized or fictional product and service opinions.

Ten fictional scenarios known during development test delivery, retail, food, apps and services. They serve as regression checks. Structural success requires valid evidence IDs, label coverage and, for the agent, both tools. We also measure label accuracy and runtime. A separate check submits out-of-scope tasks to the application boundary. Semantic correctness requires manual inspection.

We sample up to three test records per script–label pair and compare direct and definition prompts at temperatures 0.1 and 0.6. The hybrid uses the definition prompt at 0.1 for SVM predictions with maximum softmax margin score under 0.62. This routing score is uncalibrated. Explicit lexical decisions and classical labels for invalid LLM outputs are retained.

### 3.5 Web application and instrumentation

The app accepts a product or service and a batch of anonymized reviews. It displays sentiment labels, cluster terms and evidence references. The user can change a predicted label, launch the agent, rate the report or ask a question about the batch. SQLite records interaction events, original labels and the current correction without storing review bodies. Demo and live submissions are distinct. The dashboard uses submitted opinions as the denominator for the correction rate. The distribution uses the corrected label when one is present.

<div class="page-break"></div>

## 4. Results and Discussion

### 4.1 Classification and representation comparison

| Model | Representation | Val. F1 | Test accuracy | Test precision | Test recall | Test F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Linear SVM + review cues | Word + char TF-IDF | 0.632 | 0.906 | 0.667 | 0.629 | 0.640 |
| Weighted Multinomial Naïve Bayes | BoW | 0.482 | 0.741 | 0.470 | 0.486 | 0.475 |
| Weighted Multinomial Naïve Bayes | TF-IDF | 0.454 | 0.765 | 0.486 | 0.463 | 0.471 |
| Multinomial Naïve Bayes | BoW | 0.432 | 0.752 | 0.455 | 0.427 | 0.433 |
| KNN | TF-IDF + characters | 0.419 | 0.747 | 0.469 | 0.412 | 0.417 |
| KNN | TF-IDF | 0.415 | 0.730 | 0.448 | 0.400 | 0.403 |
| KNN | TF-IDF + light stemming | 0.409 | 0.732 | 0.490 | 0.401 | 0.406 |
| KNN | Word2Vec | 0.400 | 0.717 | 0.452 | 0.390 | 0.391 |
| Multinomial Naïve Bayes | TF-IDF + characters | 0.394 | 0.755 | 0.503 | 0.403 | 0.397 |
| Multinomial Naïve Bayes | TF-IDF | 0.392 | 0.763 | 0.384 | 0.401 | 0.391 |
| Multinomial Naïve Bayes | TF-IDF + light stemming | 0.386 | 0.745 | 0.373 | 0.392 | 0.382 |
| KNN | BoW | 0.383 | 0.692 | 0.432 | 0.378 | 0.380 |
| Gaussian Naïve Bayes | Word2Vec | 0.325 | 0.423 | 0.385 | 0.462 | 0.312 |
| Majority baseline | BoW | 0.166 | 0.496 | 0.124 | 0.250 | 0.166 |

*Table 2. Held-out performance with validation F1 used for model selection.*

Validation selected **Linear SVM + review cues / Word + char TF-IDF**. On the held-out set its macro F1 was 0.640, compared with 0.166 for the majority baseline. The selected model recovered 3 of 20 mixed opinions. Removing emoji from the same test inputs yields 76.1% accuracy and 0.530 macro F1. The original score depends strongly on emoji.

![Confusion matrix for the selected model](figures/selected_confusion_matrix.png)

*Figure 1. Confusion matrix of the application model on the complete held-out set.*

<div class="page-break"></div>

| Group type | Group | Count | Classes | Accuracy | Macro F1 |
| --- | --- | --- | --- | --- | --- |
| source | MAC | 544 | mixed, negative, neutral, positive | 0.618 | 0.483 |
| source | MYC | 2350 | negative, positive | 0.972 | 0.974 |
| script | Arabic | 2208 | mixed, negative, neutral, positive | 0.884 | 0.632 |
| script | Arabic + Latin | 73 | negative, positive | 0.959 | 0.948 |
| script | Latin | 613 | negative, positive | 0.977 | 0.974 |

*Table 3. Results for the selected model by source and by script. Group macro F1 averages the labels observed within that group.*

Performance comparisons across groups require attention to label coverage and class prevalence. Latin records support binary evaluation in the combined corpus. Arabic records include the four sentiment classes. The Twitter and YouTube sources also differ in content and annotation procedures. The single held-out split does not isolate the effect of language or script from those differences.

### 4.2 Thematic structure

The shared selection used **10 clusters**. The silhouette was 0.118 for K-means and 0.088 for CAH (Ward). These weak values indicate overlapping groups. Cluster keywords can suggest topics, and the term and example-ID table supports manual interpretation.

Both methods isolate groups marked by religious expressions such as “الله” and “ربي”. A small cluster is characterized by music vocabulary such as “song” and “love”. One K-means cluster also foregrounds French words, including “chanson”. Language choice and repeated expressions can drive these groups alongside topics. The largest groups contain varied vocabulary and occasional markup residue such as “href”, which limits their interpretability as single themes.

![Two-dimensional projection of corpus clusters](figures/theme_clusters.png)

*Figure 2. PCA view of K-means and Ward clusters. Silhouette is computed in the higher-dimensional representation.*

<div class="page-break"></div>

### 4.3 LLM and agent experiments

| Method | Prompt | Temperature | N | Coverage | Accuracy | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Classical | — | — | 24 | 1.000 | 0.833 | 0.651 |
| LLM only | definitions | 0.1 | 24 | 1.000 | 0.292 | 0.293 |
| Hybrid | definitions | 0.1 | 24 | 1.000 | 0.833 | 0.761 |
| LLM only | definitions | 0.6 | 24 | 1.000 | 0.250 | 0.251 |
| LLM only | direct | 0.1 | 24 | 1.000 | 0.333 | 0.242 |
| LLM only | direct | 0.6 | 24 | 1.000 | 0.333 | 0.242 |

*Table 4. Classical, LLM and hybrid classification on the same held-out subset.*

| Mode | Task success | Valid IDs | Label accuracy | Correct tools | Seconds |
| --- | --- | --- | --- | --- | --- |
| agent | 1.000 | 1.000 | 0.767 | 1.000 | 24.966 |
| no agent | 1.000 | 1.000 | 0.500 | — | 11.094 |

*Table 5. Mean outcomes over the ten fictional scenarios for each mode. A structured report may still contain an inaccurate paraphrase.*

Across the fictional scenarios, the agent’s labels matched 77% of reference labels. The direct LLM baseline matched 50%. Mean runtime was 25.0 s for the agent and 11.1 s for the direct baseline. The agent uses the classical classifier for labels. The direct baseline generates labels itself. The execution log preserves the reference labels, generated reports and tool events for review.

### 4.4 Usage analytics

The local demonstration recorded 5 batches and 30 opinions. At capture, 3 opinions had a correction, giving a 10.0% correction rate in demo mode.

The distribution describes submitted opinions only. Feature events are counts of observed actions. A correction is a user action and should not be interpreted as an independent ground-truth label. Demo activity validates the instrumentation without estimating real usage or user satisfaction.

### 4.5 Limits of the study

The mixed class has low support. Labels and scripts are also partly confounded by data source. The YouTube corpus covers general social commentary, while the demonstration uses fictional product and service reviews. Domain transfer requires a separately annotated test set. Appropriate next evaluations include audit of evidence paraphrases and evaluation by Darija speakers on genuine, anonymized product reviews.

<div class="page-break"></div>

## 5. Conclusion and Perspectives

The platform integrates feature extraction, classification, theme discovery, evidence-linked generation and application analytics. The held-out and simulated evaluations quantify different outcomes, so we report them separately. The implemented pipeline makes it possible to repeat each experiment and inspect the journal of tool calls.

Follow-up work should assess the consistency of labels across corpora, collect more examples of mixed and neutral Arabizi, and evaluate the semantics of each generated report with independent reviewers. The final article will connect the experimental findings to the group’s reviewed journal literature.

## References

1. Garouani, M. and Kharroubi, J. (2021). *MAC: An Open and Free Moroccan Arabic Corpus for Sentiment Analysis*. [Dataset and source citation](https://github.com/LeMGarouani/MAC).
2. Jbel, M., Jabrane, M., Hafidi, I. and Metrane, A. (2023). *Sentiment Analysis Dataset in Moroccan Dialect: Bridging the Gap Between Arabic and Latin Scripted Dialect*. [arXiv:2303.15987](https://arxiv.org/abs/2303.15987). [Dataset](https://github.com/MouadJb/MYC).
3. Mikolov, T., Chen, K., Corrado, G. and Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. [arXiv:1301.3781](https://arxiv.org/abs/1301.3781).
4. Ollama. *Tool calling*. [API guidance](https://docs.ollama.com/capabilities/tool-calling). [Qwen3 1.7B model card](https://ollama.com/library/qwen3:1.7b).

The authors should add the verified state-of-the-art references and their AI and collaboration disclosure before submission.
