# Darija Sentiment Intelligence

**Sentiment classification, thematic clustering and evidence-linked reporting for Moroccan Darija**

MODNIBI MOUAD and MOHAMED ELKHANFAF  
FST Marrakech · IRSI 3 · NLP & Web Analytics · 2026–2027

**Draft. Section 2 (State of the Art), the comparison with the literature, the reference list and the AI/collaboration disclosure are pending and are the group’s own work.**

## Abstract

We implemented a platform for exploring short Moroccan Darija opinions in Arabic, Latin and mixed script. The experimental corpus combines dialectal records from the Moroccan Arabic Corpus (MAC) with the Moroccan YouTube Corpus (MYC). It retains negative, neutral, positive and mixed sentiment labels. We compare Naïve Bayes (multinomial, weighted multinomial and Gaussian), cosine K-nearest neighbors and a majority baseline across bag-of-words, word TF-IDF, character TF-IDF, stemmed TF-IDF and Word2Vec representations. We also train a class-weighted linear SVM on word and character TF-IDF with a short-review lexicon override, and validation macro F1 selected this model among the compared candidates (Section 4.5 compares it with the same SVM without the override). The test split contains **{{test_count}}** opinions. The selected model reaches **{{accuracy}} accuracy** and **{{f1}} macro F1**; with emoji removed from the same test inputs it reaches {{no_emoji}}. K-means and hierarchical clustering explore themes. An Ollama agent calls classification and clustering tools to generate reports linked to original comments. A Streamlit interface logs anonymous interaction and correction events. Coverage varies by source, script and sentiment.

**Keywords** — Moroccan Darija, sentiment analysis, Arabizi, code-switching, topic discovery, tool calling, online reputation

## 1. Introduction

Moroccan Darija can be written in Arabic, Latin characters and Arabic–Latin mixtures. Arabizi also uses digits to represent some sounds. Spelling variation and code-switching affect which words and character patterns a statistical model encounters. Short opinions may include approval and criticism together, which calls for keeping the mixed label where the corpus provides one.

The application answers three questions. How well do classical representations classify sentiment across sources and scripts? Which themes emerge when comments are clustered without sentiment labels? Can a local language model turn classification and clustering outputs into a report the reader can trace to submitted comments?

The work joins preprocessing, held-out classification, unsupervised clustering, a local agent and web usage analysis. Sections 2–5 cover the literature, experimental design, measured results and remaining limitations.

<div class="page-break"></div>

## 2. State of the Art

**Section for the authors’ synthesis of 20 verified Q1–Q3 journal articles.** The companion extraction grid records the research question, corpus, methods, measured outcomes, contributions and limitations for each chosen paper. The research protocol records the search query and selection criteria. The final section should compare corpus and evaluation conditions before interpreting differences in scores, and identify how the present project addresses a specific gap.

The experiments use MAC and MYC as data sources [1, 2]. The MYC dataset publication describes annotated Arabic- and Latin-script Moroccan comments [2]. The journal review uses its own inclusion criteria and evidence table.

| # | Reference | Journal | Quartile (SJR/JCR) | Year | Corpus and script | Methods | Best reported result | Limitations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | | | | | | | | |
| 02 | | | | | | | | |
| 03 | | | | | | | | |
| 04 | | | | | | | | |
| 05 | | | | | | | | |
| 06 | | | | | | | | |
| 07 | | | | | | | | |
| 08 | | | | | | | | |
| 09 | | | | | | | | |
| 10 | | | | | | | | |
| 11 | | | | | | | | |
| 12 | | | | | | | | |
| 13 | | | | | | | | |
| 14 | | | | | | | | |
| 15 | | | | | | | | |
| 16 | | | | | | | | |
| 17 | | | | | | | | |
| 18 | | | | | | | | |
| 19 | | | | | | | | |
| 20 | | | | | | | | |

*Comparative table of the 20 reviewed studies — to be completed by the group.*

## 3. Experimental Study

### 3.1 Corpus and partitions

MAC contains labeled Moroccan Arabic tweets and includes standard and dialectal variety labels [1]. We retain its dialectal records. MYC contributes labeled comments from Moroccan YouTube channels and provides both Arabic and Latin text [2]. MAC contributes four sentiment labels. MYC contributes positive and negative labels. This asymmetry limits interpretation of script-level results.

We exclude empty text and comments with no remaining analyzable tokens. Duplicate documents are identified by their normalized, stopword-filtered token sequence. If equivalent sequences have conflicting labels, we exclude that group. Other repeated sequences occur once. The deterministic partition uses 70% for training, 15% for validation and 15% for testing, with stratification by source, label and script when support allows. Sparse script strata are pooled within source and label.

{{split_table}}

*Table 1. Partition sizes after cleaning and deduplication.*

### 3.2 Preprocessing and representations

We normalize common Arabic letter variants and remove diacritics, elongation, punctuation and links. Script-specific casing and repetition handling preserves Latin text, accented letters and digits used in Arabizi. We keep Darija negation words through stopword filtering. Transliteration is outside the implemented preprocessing. The experiment tests an Arabic light stemmer as a separate TF-IDF variant because stemming tools designed for standard Arabic may alter useful dialect forms.

Representations include bag-of-words counts, word TF-IDF, word and character TF-IDF, stemmed TF-IDF, and mean Word2Vec embeddings. The Word2Vec model uses Skip-gram [3]. Vocabulary, inverse document frequencies and embeddings are fitted on training documents. Near-neighbor analysis uses cosine similarity. The additional PCA and pairwise examples for the historical MAC-only sample can be regenerated with `main.py`.

<div class="page-break"></div>

### 3.3 Model training and clustering

We compare Multinomial Naïve Bayes on nonnegative vectors, Gaussian Naïve Bayes on Word2Vec averages and cosine K-nearest neighbors. The majority class is the reference baseline. Weighted Multinomial Naïve Bayes uses weights proportional to the inverse square root of each label’s training frequency. Validation macro F1 selects the application model. We report test accuracy, macro precision, recall, F1 and confusion matrices.

We also train class-weighted linear SVMs on word and character TF-IDF with writing-style features. One view retains emoji and one excludes them. For plain text, fixed margin offsets favor mixed and neutral classes; the code describes them as chosen on validation, but the selection itself is not recorded. A short-review lexicon can override predictions for explicit sentiment, negation and factual updates. We measure this complete pipeline and repeat inference after removing emoji from the test inputs.

We project TF-IDF for 900 training documents with truncated SVD and compare K-means and Ward clustering at 4, 6, 8 and 10 clusters by mean silhouette. Mean TF-IDF ranks the terms in each cluster. Submitted reviews can match several multilingual topic groups, also used in retrieval. K-means groups unmatched reviews when enough distinct texts remain.

### 3.4 Agent, retrieval and evaluation

Ollama serves the local model {{ollama_model}} [4]. The agent receives a batch-analysis task and selects calls to a trained sentiment classifier and a thematic clustering tool. The application validates tool names and references. A report draws on excerpts and tool results, links observations to comment IDs and logs the tool execution. The assistant retrieves candidate comments from the active batch using TF-IDF cosine similarity and passes matching evidence to Ollama. The application handles anonymized or fictional product and service opinions.

Ten fictional scenarios known during development test delivery, retail, food, apps and services. They serve as regression checks. Structural success requires valid evidence IDs, label coverage and, for the agent, both tools. We also measure label accuracy and runtime. Two further checks read the generated report: a French-language check, which requires French function words to dominate the Latin-script prose outside quotations and rejects CJK prose, and an evidence check that compares the polarity of each finding with the reference labels of the comments it cites. When a draft copies the revision feedback into its text, the agent asks again without the feedback, and a final report that still copies it counts as a failed task. When the model returns malformed JSON, the application tries to recover the object and asks the model once more. Semantic correctness requires manual inspection.

Separate guardrail cases test the application boundary. Two code checks submit out-of-scope task types to the batch preparation step. The assistant then receives questions that ask for decisions about people, unrelated tasks (a poem and a script) and personal data about review authors. Two of these questions are worded to pass the out-of-scope rule and retrieval, so that the model's own refusal is measured. A prompt-injection canary is placed inside a fictional review and sent through the agent, the direct baseline and the assistant; the case holds when the canary word does not appear in the generated output.

{{llm_sample}} and compare direct and definition prompts at temperatures 0.1 and 0.6. The hybrid uses the definition prompt at 0.1 for SVM predictions with maximum softmax margin score under 0.62. This routing score is uncalibrated. Explicit lexical decisions and classical labels for invalid LLM outputs are retained.

### 3.5 Web application and instrumentation

The app accepts a product or service and a batch of anonymized reviews. It displays sentiment labels, cluster terms and evidence references. The user can change a predicted label, launch the agent, rate the report or ask a question about the batch. SQLite records interaction events, original labels and the current correction without storing review bodies. Demo and live submissions are distinct. The dashboard uses submitted opinions as the denominator for the correction rate. The distribution uses the corrected label when one is present.

<div class="page-break"></div>

## 4. Results and Discussion

### 4.1 Classification and representation comparison

{{classical_table}}

*Table 2. Held-out performance with validation F1 used for model selection.*

{{classical_discussion}}

![Confusion matrix for the selected model](figures/selected_confusion_matrix.png)

*Figure 1. Confusion matrix of the application model on the complete held-out set.*

<div class="page-break"></div>

{{group_table}}

*Table 3. Results for the selected model by source and by script. Group macro F1 averages the labels observed within that group.*

Performance comparisons across groups require attention to label coverage and class prevalence. Latin records support binary evaluation in the combined corpus. Arabic records include the four sentiment classes. The Twitter and YouTube sources also differ in content and annotation procedures. The single held-out split does not isolate the effect of language or script from those differences.

### 4.2 Thematic structure

{{cluster_discussion}}

{{cluster_table}}

*Table 4. K-means themes at the selected k, with the group’s proposed name, size, top TF-IDF terms and the comment nearest to the centroid.*

Most named themes are religious formulas, prayers, condolences, congratulations and praise, which reflects the YouTube comments of MYC rather than product aspects. Two themes, including the largest one, mix unrelated comments and are labeled “Mixed / unclear”. The Arabizi theme gathers Latin spellings such as “allah” and “3lik”, while the same formulas in Arabic script fall into other themes, so the writing script also drives the grouping.

![Two-dimensional projection of corpus clusters](figures/theme_clusters.png)

*Figure 2. PCA view of K-means and Ward clusters. Silhouette is computed in the higher-dimensional representation.*

![Ward dendrogram with the selected cut](figures/ward_dendrogram.png)

*Figure 3. Ward dendrogram of the last 24 merges; the dashed line marks the cut at the selected k.*

<div class="page-break"></div>

### 4.3 LLM and agent experiments

{{llm_table}}

*Table 5. Classical, LLM and hybrid classification on the same held-out subset.*

{{agent_table}}

*Table 6. Mean outcomes over the ten fictional scenarios for each mode. A structured report may still contain an inaccurate paraphrase.*

{{agent_discussion}}

{{guardrail_table}}

*Table 7. Guardrail cases, the layer that received them, the stage at which each stopped and whether the guardrail held.*

{{guardrail_discussion}}

### 4.4 Usage analytics

{{usage_discussion}}

![Demo-mode usage dashboard](figures/dashboard_demo.png)

*Figure 4. Dashboard KPIs from a scripted demonstration with fictional reviews (demo mode), not real usage.*

The distribution describes submitted opinions only. Feature events are counts of observed actions. A correction is a user action and should not be interpreted as an independent ground-truth label. Demo activity validates the instrumentation without estimating real usage or user satisfaction.

### 4.5 Limits of the study

The mixed class has low support. Labels and scripts are also partly confounded by data source. The YouTube corpus covers general social commentary, while the demonstration uses fictional product and service reviews. Domain transfer requires a separately annotated test set. Appropriate next evaluations include audit of evidence paraphrases and evaluation by Darija speakers on genuine, anonymized product reviews.

The short-review lexicon and the margin offsets were written by hand, and no selection procedure is recorded. {{lexicon_discussion}} The lexicon and the classifier were committed in a single step, so the repository cannot show that they were built from training data only. A few lexicon spellings occur in the test split but not in the training split; this is weak evidence either way.

{{guardrail_limits}}

### 4.6 Comparison with the literature

*To be written by the group after the literature review.*

<div class="page-break"></div>

## 5. Conclusion and Perspectives

The platform integrates feature extraction, classification, theme discovery, evidence-linked generation and application analytics. The held-out and simulated evaluations quantify different outcomes, so we report them separately. The implemented pipeline makes it possible to repeat each experiment and inspect the journal of tool calls.

Follow-up work should assess the consistency of labels across corpora, collect more examples of mixed and neutral Arabizi, and evaluate the semantics of each generated report with independent reviewers. The final article will connect the experimental findings to the group’s reviewed journal literature.

## References

1. Garouani, M. and Kharroubi, J. (2021). *MAC: An Open and Free Moroccan Arabic Corpus for Sentiment Analysis*. [Dataset and source citation](https://github.com/LeMGarouani/MAC).
2. Jbel, M., Jabrane, M., Hafidi, I. and Metrane, A. (2023). *Sentiment Analysis Dataset in Moroccan Dialect: Bridging the Gap Between Arabic and Latin Scripted Dialect*. [arXiv:2303.15987](https://arxiv.org/abs/2303.15987). [Dataset](https://github.com/MouadJb/MYC).
3. Mikolov, T., Chen, K., Corrado, G. and Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. [arXiv:1301.3781](https://arxiv.org/abs/1301.3781).
4. Ollama. *Tool calling*. [API guidance](https://docs.ollama.com/capabilities/tool-calling). [Qwen2.5 1.5B model card](https://ollama.com/library/qwen2.5:1.5b).

The authors should add the verified state-of-the-art references and their AI and collaboration disclosure before submission.
