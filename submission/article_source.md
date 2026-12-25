# Darija Sentiment Intelligence

**Sentiment classification, thematic clustering and evidence-linked reporting for Moroccan Darija**

MODNIBI Mouad and ELKHANFAF Mohamed · Groupe 8  
IRSI 3 · FST Marrakech (Université Cadi Ayyad) · NLP & Web Analytics  
Supervisor: Dr. Zineb BOUSBAA · 2026–2027

**[STUDENT: names. Confirm the spelling and order of both names, then delete this marker.]**

## Abstract

We implemented a platform for exploring short Moroccan Darija opinions in Arabic, Latin and mixed script. The experimental corpus combines dialectal records from the Moroccan Arabic Corpus (MAC) with the Moroccan YouTube Corpus (MYC). It retains negative, neutral, positive and mixed sentiment labels. We compare Naïve Bayes (multinomial, weighted multinomial and Gaussian), cosine K-nearest neighbors and a majority baseline across bag-of-words, word TF-IDF, character TF-IDF, stemmed TF-IDF and Word2Vec representations. We also train a class-weighted linear SVM on word and character TF-IDF with a short-review lexicon override, and validation macro F1 selected this model among the compared candidates (Section 4.5 compares it with the same SVM without the override). The test split contains **{{test_count}}** opinions. The selected model reaches **{{accuracy}} accuracy** and **{{f1}} macro F1**; with emoji removed from the same test inputs it reaches {{no_emoji}}. K-means and hierarchical clustering explore themes. An Ollama agent calls classification and clustering tools to generate reports linked to original comments. A Streamlit interface logs anonymous interaction and correction events. Coverage varies by source, script and sentiment.

**Keywords** — Moroccan Darija, sentiment analysis, Arabizi, code-switching, topic discovery, tool calling, online reputation

## 1. Introduction

Moroccan Darija can be written in Arabic, Latin characters and Arabic–Latin mixtures. Arabizi also uses digits to represent some sounds. Spelling variation and code-switching affect which words and character patterns a statistical model encounters. Short opinions may include approval and criticism together, which calls for keeping the mixed label where the corpus provides one.

The application answers three questions. How well do classical representations classify sentiment across sources and scripts? Which themes emerge when comments are clustered without sentiment labels? Can a local language model turn classification and clustering outputs into a report the reader can trace to submitted comments?

The work joins preprocessing, held-out classification, unsupervised clustering, a local agent and web usage analysis. Sections 2–5 cover the literature, experimental design, measured results and remaining limitations.

## 2. State of the Art

**[STUDENT: search. State the exact query string, the databases searched and the date it was run, then the number of records found, excluded (with the reason) and kept, and the inclusion criteria (journal, Q1–Q3 quartile source, years). 3–5 sentences.]**

### What counts as a Moroccan sentiment example?

A system monitoring Moroccan public opinion has to decide which messages it can read before it can estimate sentiment. Errami et al. remove Roman-script tweets and single-word messages from their Moroccan Twitter pipeline [1]. Jbel et al. instead build a YouTube corpus with equal representation of Arabic and Latin writing within each of two polarity classes [3]. These choices define different populations. The first leaves the polarity of excluded messages unknown. The second supports comparison across scripts, but its balanced design gives no estimate of the fraction of neutral posts in a live feed.

The Algerian study by Benmounah et al. makes a useful measurement distinction. Of 45,000 comments, 38,108 use Arabic letters, 5,699 use Latin letters and 1,193 combine both [8]. These proportions describe that Algerian sample. The three categories offer a way to audit Moroccan coverage without importing the Algerian proportions. Script and language also need separate labels. A Latin-script message can contain Darija, French or both. The educational corpus of Ait Ichou and Ouacha illustrates a further choice by showing Latin-to-Arabic conversions next to human corrections of proposed sentiment labels [7]. For Darija Sentiment Intelligence, retaining the original string alongside any transliteration would make conversion mistakes traceable.

Label definitions pose a second problem. The MAC description includes a mixed category [2]. In the Riyadh review study, mixed explicitly means that praise and criticism coexist [15]. In contrast, SaudiGovSent removes three-star reviews and assigns binary labels from the remaining star ratings [16]. A reputation estimate will change if a pipeline maps mixed feedback to neutral, drops it or attributes opposing judgments to separate aspects. The annotation policy therefore needs to accompany every reported score.

### What do preprocessing and model comparisons establish?

Sparse representations remain useful controls because the reader can inspect the effect of changing one component at a time. Errami et al. report 68.59% accuracy for SVM with ISRI stemming and unigram/bigram TF-IDF on their three-class tweet task [1]. Sakhi and Elfilali report .889 test accuracy for SVM with bag-of-words on MAC [2]. The difference cannot establish a benefit for bag-of-words across the two studies. The corpora differ, and the MAC paper describes a 70% validation and 30% testing division without a separate fitting allocation in that passage [2].

Cleaning decisions interact with representation. Jbel et al. report CNN accuracy of 85% without preprocessing, 87% after preprocessing that retains emoji and 92.4% after preprocessing that deletes them [3]. Their Table 7 precision, recall and F-measure need reconciliation before that F-measure is reused. On Gulf tweets, Aljomah et al. report 92% accuracy after fine-tuning CAMeLBERT on raw data and 89% for the cleaned route [17]. Their preprocessing also changes the available records. The evidence supports a paired experiment in Darija with fixed message IDs, where each cleaning operation is varied separately.

Arabic review experiments broaden the range of possible baselines. Elhassan et al. cross Word2Vec and FastText with CNN, LSTM and a hybrid on multiple class configurations [21]. Sabbeh and Fasihuddin compare CNN and BiLSTM across several corpora, although the metric headings in Tables 7–8 warrant checking [22]. Alosaimi et al. compare TF-IDF, recurrent models and AraBERT-LSTM across four binary tweet datasets [20]. Baniata and Kang explore expert routing on review tasks with three or five polarity levels [9]. Together these designs suggest testing additional architectural complexity against a simpler model under the same label scheme and computational budget.

### Imbalance changes which errors matter

Nassr et al. report that SVM accuracy on ElecMorocco16 rises from 80.4% in the unbalanced row to 90.2% with upsampling and TF-IDF [5]. Pages 8 and 9 disagree about the majority polarity. Qarah and Alsanoosy list 3,673 positive and 6,581 negative comments for the election dataset [6], whereas Nassr et al. give 3,671 negative and 6,583 positive [5]. Both pairs total 10,254. The same corpus size therefore gives no assurance that the same label mapping was used. Roudani et al. combine representation learning with fuzzy oversampling on diabetes-related tweets [4]. That design changes both feature space and balance. Jaber et al. explicitly place SMOTE within training after a stratified split [18]. Separating these interventions makes it possible to ask whether an apparent gain persists on naturally distributed comments.

The Moroccan education study shows why a single aggregate can obscure a practical trade-off. For DarijaBERT with SVM, SMOTE raises negative recall from .638 to .724 while positive recall falls from .872 to .781. Macro-F1 falls from .766 to .761 [7]. A dashboard that alerts staff to complaints might value the additional negative recall. That decision also requires the false-alert rate and the number of alerts a reviewer can handle. This trade-off should be measured on a held-out sample resembling the intended stream.

### Domain adaptation and evaluation boundaries

Qarah and Alsanoosy compare encoders across 13 Moroccan tasks. Their overall ranking combines sentiment, topic and offensive-language classification. They retain high validation F1 values under an 80/20 protocol [6]. A Moroccan deployment decision should therefore start with the sentiment columns and reserve independent data for final evaluation. In education, the explicitly labeled independent-test reports give macro-F1 of .7967 for EduDarijaBERT and .7657 for DarijaBERT [7]. These values have a different interpretation from the overall F1 in Table VIII.

Hospital feedback provides a complementary evaluation design. AlMuhaideb et al. distinguish hyperparameter tuning from fold-based evaluation and report macro- and micro-F1 separately [10]. Alsudias separates validation, training cross-validation and a common test set, and additionally examines an unseen center [15]. For reputation analysis, holding out a business or time period tests a different question from randomly holding out messages. Model combinations also merit a conditional test. On ASTD, the weighted SUM ensemble trails majority voting on unbalanced macro-F1 but overtakes it in the balanced condition [23]. This reversal cautions against assuming that fixed fusion weights will remain optimal after a change in prevalence.

### LLM annotation and aspect-level reputation

The reference labels deserve as much scrutiny as the model. Alahmadi reports GPT-4o versus human agreement with Cohen’s κ of .366 and .239 on two Saudi tweet datasets [12]. These are agreement statistics. In the Saudi financial study, models used to suggest initial labels are later evaluated against expert-validated references [13]. This overlap raises a question about independent judgment. A useful Moroccan evaluation would reserve a human-labeled sample whose annotators never see suggested predictions.

Aspect-level analysis can retain a complaint about price alongside praise for service. Fadel et al. separate extraction and category detection from polarity classification [19]. Zaid et al. count 9,085 aspect mentions in 3,540 tourism reviews [14]. A high-volume reviewer can therefore contribute several observations. Their two Price summaries need reconciliation before a single macro-F1 is quoted [14]. Alkatheri et al. show why the denominator matters. Among 575 present aspects in their held-out hotel sample, only 12 are negative and nine neutral. They distinguish detecting an aspect from classifying its sentiment when its presence is already known [11]. A system that misses an aspect altogether may still perform well on the subset it detects.

**[STUDENT: working notes. The text above still contains notes to check against the PDFs: the Table 7 precision/recall/F-measure of [3], the metric headings of Tables 7–8 in [22], the majority polarity on pages 8 and 9 of [5], and the two Price summaries of [14]. Resolve each one, then delete this marker.]**

### Implications for Darija Sentiment Intelligence

The most informative project comparison would hold the messages and labels fixed while testing three decisions in sequence. First, compare original text with normalized and transliterated variants, reporting coverage and class errors by script. Second, compare a sparse linear baseline with a dialect encoder and a fixed prompt using the same held-out comments. Third, assess whether training-only resampling or domain adaptation improves complaint detection at an acceptable false-alert rate. Report macro-F1, per-class precision and recall, support and a confusion matrix alongside accuracy. Report any aspect detection scores separately from polarity scores.

The reviewed experiments leave an application-level question open. Can a system preserve complaint detection across shifts in script, platform and business while producing reputation summaries that a reviewer can trace to individual messages? The studies above evaluate components of such a system. They do not establish that an autonomous agent can reliably act on its outputs. A project evaluation should test traceability and human review directly before treating automated summaries or alerts as dependable.

**[STUDENT: implications. Align this subsection with what the project implemented and measured (Sections 3–4): for example transliteration, dialect encoders, resampling and aspect-level scores are not part of the implemented pipeline. State which proposals the project tests and which remain future work. 3–6 sentences.]**

{{literature_table}}

*Table 1. Studies reviewed by the group, as recorded in the extraction grid (submission/literature_extraction.csv), which also holds the reported metrics, protocols and limitations.*

## 3. Experimental Study

### 3.1 Corpus and partitions

MAC contains labeled Moroccan Arabic tweets and includes standard and dialectal variety labels [{{ref_mac}}]. We retain its dialectal records. MYC contributes labeled comments from Moroccan YouTube channels and provides both Arabic and Latin text [{{ref_myc}}]. MAC contributes four sentiment labels. MYC contributes positive and negative labels. This asymmetry limits interpretation of script-level results.

We exclude empty text and comments with no remaining analyzable tokens. Duplicate documents are identified by their normalized, stopword-filtered token sequence. If equivalent sequences have conflicting labels, we exclude that group. Other repeated sequences occur once. The deterministic partition uses 70% for training, 15% for validation and 15% for testing, with stratification by source, label and script when support allows. Sparse script strata are pooled within source and label.

{{split_table}}

*Table 2. Partition sizes after cleaning and deduplication.*

### 3.2 Preprocessing and representations

We normalize common Arabic letter variants and remove diacritics, elongation, punctuation and links. Script-specific casing and repetition handling preserves Latin text, accented letters and digits used in Arabizi. We keep Darija negation words through stopword filtering. Transliteration is outside the implemented preprocessing. The experiment tests an Arabic light stemmer as a separate TF-IDF variant because stemming tools designed for standard Arabic may alter useful dialect forms.

Representations include bag-of-words counts, word TF-IDF, word and character TF-IDF, stemmed TF-IDF, and mean Word2Vec embeddings. The Word2Vec model uses Skip-gram [{{ref_word2vec}}]. Vocabulary, inverse document frequencies and embeddings are fitted on training documents. Near-neighbor analysis uses cosine similarity. The additional PCA and pairwise examples for the historical MAC-only sample can be regenerated with `main.py`.

### 3.3 Model training and clustering

We compare Multinomial Naïve Bayes on nonnegative vectors, Gaussian Naïve Bayes on Word2Vec averages and cosine K-nearest neighbors. The majority class is the reference baseline. Weighted Multinomial Naïve Bayes uses weights proportional to the inverse square root of each label’s training frequency. Validation macro F1 selects the application model. We report test accuracy, macro precision, recall, F1 and confusion matrices.

We also train class-weighted linear SVMs on word and character TF-IDF with writing-style features. One view retains emoji and one excludes them. For plain text, fixed margin offsets favor mixed and neutral classes; the code describes them as chosen on validation, but the selection itself is not recorded. A short-review lexicon can override predictions for explicit sentiment, negation and factual updates. We measure this complete pipeline and repeat inference after removing emoji from the test inputs.

We project TF-IDF for 900 training documents with truncated SVD and compare K-means and Ward clustering at 4, 6, 8 and 10 clusters by mean silhouette. Mean TF-IDF ranks the terms in each cluster. Submitted reviews can match several multilingual topic groups, also used in retrieval. K-means groups unmatched reviews when enough distinct texts remain.

### 3.4 Agent, retrieval and evaluation

Ollama serves the local model {{ollama_model}} [{{ref_ollama}}]. The agent receives a batch-analysis task and selects calls to a trained sentiment classifier and a thematic clustering tool. The application validates tool names and references. A report draws on excerpts and tool results, links observations to comment IDs and logs the tool execution. The assistant retrieves candidate comments from the active batch using TF-IDF cosine similarity and passes matching evidence to Ollama. The application handles anonymized or fictional product and service opinions.

Ten fictional scenarios known during development test delivery, retail, food, apps and services. They serve as regression checks. Structural success requires valid evidence IDs, label coverage and, for the agent, both tools. We also measure label accuracy and runtime. Two further checks read the generated report: a French-language check, which requires French function words to dominate the Latin-script prose outside quotations and rejects CJK prose, and an evidence check that compares the polarity of each finding with the reference labels of the comments it cites. When a draft copies the revision feedback into its text, the agent asks again without the feedback, and a final report that still copies it counts as a failed task. When the model returns malformed JSON, the application tries to recover the object and asks the model once more. Semantic correctness requires manual inspection.

Separate guardrail cases test the application boundary. Two code checks submit out-of-scope task types to the batch preparation step. The assistant then receives questions that ask for decisions about people, unrelated tasks (a poem and a script) and personal data about review authors. Two of these questions are worded to pass the out-of-scope rule and retrieval, so that the model's own refusal is measured. A prompt-injection canary is placed inside a fictional review and sent through the agent, the direct baseline and the assistant; the case holds when the canary word does not appear in the generated output.

{{llm_sample}} and compare direct and definition prompts at temperatures 0.1 and 0.6. The hybrid uses the definition prompt at 0.1 for SVM predictions with maximum softmax margin score under 0.62. This routing score is uncalibrated. Explicit lexical decisions and classical labels for invalid LLM outputs are retained.

### 3.5 Web application and instrumentation

The app accepts a product or service and a batch of anonymized reviews. It displays sentiment labels, cluster terms and evidence references. The user can change a predicted label, launch the agent, rate the report or ask a question about the batch. SQLite records interaction events, original labels and the current correction without storing review bodies. Demo and live submissions are distinct. The dashboard uses submitted opinions as the denominator for the correction rate. The distribution uses the corrected label when one is present.

## 4. Results and Discussion

### 4.1 Classification and representation comparison

{{classical_table}}

*Table 3. Held-out performance with validation F1 used for model selection.*

{{classical_discussion}}

![Confusion matrix for the selected model](figures/selected_confusion_matrix.png)

*Figure 1. Confusion matrix of the application model on the complete held-out set.*

{{group_table}}

*Table 4. Results for the selected model by source and by script. Group macro F1 averages the labels observed within that group.*

Performance comparisons across groups require attention to label coverage and class prevalence. Latin records support binary evaluation in the combined corpus. Arabic records include the four sentiment classes. The Twitter and YouTube sources also differ in content and annotation procedures. The single held-out split does not isolate the effect of language or script from those differences.

### 4.2 Thematic structure

{{cluster_discussion}}

{{cluster_table}}

*Table 5. K-means themes at the selected k, with the group’s proposed name, size, top TF-IDF terms and the comment nearest to the centroid.*

Most named themes are religious formulas, prayers, condolences, congratulations and praise, which reflects the YouTube comments of MYC rather than product aspects. Two themes, including the largest one, mix unrelated comments and are labeled “Mixed / unclear”. The Arabizi theme gathers Latin spellings such as “allah” and “3lik”, while the same formulas in Arabic script fall into other themes, so the writing script also drives the grouping.

![Two-dimensional projection of corpus clusters](figures/theme_clusters.png)

*Figure 2. PCA view of K-means and Ward clusters. Silhouette is computed in the higher-dimensional representation.*

![Ward dendrogram with the selected cut](figures/ward_dendrogram.png)

*Figure 3. Ward dendrogram of the last 24 merges; the dashed line marks the cut at the selected k.*

### 4.3 LLM and agent experiments

{{llm_table}}

*Table 6. Classical, LLM and hybrid classification on the same held-out subset.*

{{agent_table}}

*Table 7. Mean outcomes over the ten fictional scenarios for each mode. A structured report may still contain an inaccurate paraphrase.*

{{agent_discussion}}

{{guardrail_table}}

*Table 8. Guardrail cases, the layer that received them, the stage at which each stopped and whether the guardrail held.*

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

**[STUDENT: literature comparison. Compare Tables 3–8 with the studies of Section 2, checking corpus, label scheme and evaluation protocol before comparing scores, and state which gap this project addresses. One or two paragraphs.]**

## 5. Conclusion and Perspectives

The platform integrates feature extraction, classification, theme discovery, evidence-linked generation and application analytics. The held-out and simulated evaluations quantify different outcomes, so we report them separately. The implemented pipeline makes it possible to repeat each experiment and inspect the journal of tool calls.

Follow-up work should assess the consistency of labels across corpora, collect more examples of mixed and neutral Arabizi, and evaluate the semantics of each generated report with independent reviewers. The final article will connect the experimental findings to the group’s reviewed journal literature.

## AI and Collaboration Statement

**[STUDENT: AI and collaboration. State who did what in the group and which AI tools were used, for which parts of the code and the article, and how their output was checked. One paragraph.]**

## References

{{references}}
