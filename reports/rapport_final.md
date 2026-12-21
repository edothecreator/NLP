# Analyse de Sentiments en Darija Marocaine
## Projet de Text Mining — Rapport final

---

## Table des matières

1. Introduction générale
2. Problématique
3. Objectifs du projet
4. Présentation du corpus MAC
5. Organisation des données en classes
6. Prétraitement des textes Darija
7. Représentation Bag of Words et TF-IDF
8. Analyse de similarité cosinus
9. Étude de Word2Vec
10. Visualisation et interprétation des résultats
11. Difficultés spécifiques à la Darija marocaine
12. Limites et perspectives
13. Conclusion
14. Références bibliographiques

---

## 1. Introduction générale

Le présent projet s'inscrit dans le cadre du module de *Text Mining*. Il vise à
appliquer, de manière concrète et reproductible, les techniques de traitement
automatique du langage naturel (TALN) étudiées en cours à un corpus réel de
tweets rédigés en **darija marocaine** (arabe dialectal du Maroc).

La darija est une langue à faibles ressources : elle s'écrit majoritairement en
caractères arabes, mais avec une orthographe non standardisée, de nombreuses
variantes dialectales et des emprunts occasionnels au français. Ces
caractéristiques rendent son traitement sensiblement différent de celui de
l'arabe standard moderne (ASM).

L'ensemble du travail a été réalisé en Python, avec `pandas`, `scikit-learn`,
`gensim`, `matplotlib` et `seaborn`, en suivant une démarche par phases
successives et validées.

## 2. Problématique

Comment organiser, prétraiter et représenter numériquement un corpus de tweets
en darija afin d'en explorer la structure lexicale par classe de sentiment, tout
en tenant compte des contraintes propres à une langue dialectale peu dotée en
outils TALN ?

Plus précisément :

- Comment constituer un corpus équilibré et reproductible à partir d'un jeu de
  données déséquilibré et comportant des doublons ?
- Quel prétraitement appliquer sans détruire l'information de sentiment
  (notamment la négation) ?
- Que révèlent les représentations classiques (sac de mots, TF-IDF) et les
  plongements lexicaux (Word2Vec) sur ce corpus ?
- Quelles sont les limites de ces méthodes pour la darija ?

## 3. Objectifs du projet

1. Organiser le corpus en **un dossier par classe de sentiment** contenant des
   documents texte individuels.
2. Construire une chaîne de prétraitement adaptée à la darija.
3. Produire les représentations **Bag of Words** et **TF-IDF**.
4. Mesurer la **similarité cosinus** entre documents et entre classes.
5. Entraîner et analyser un modèle **Word2Vec**.
6. Visualiser et interpréter les résultats de façon rigoureuse et honnête.

Il est précisé qu'**aucun classifieur n'a été entraîné** et qu'**aucune mesure
d'évaluation (exactitude, F1) n'est rapportée** : cela sort du périmètre défini
et aucune métrique n'a été inventée.

## 4. Présentation du corpus MAC

Le corpus utilisé est le **MAC — Moroccan Arabic Corpus**
(https://github.com/LeMGarouani/MAC), fourni sous forme d'un fichier
`MAC corpus.csv` encodé en UTF-8.

**Caractéristiques réelles observées lors de l'inspection :**

| Élément | Valeur |
|---|---|
| Nombre de lignes | 18 087 |
| Colonnes | `tweets`, `type`, `class` |
| Encodage | UTF-8 |

La colonne `type` porte le sentiment ; la colonne `class` indique la variété
(`standard` ou `dialectal`).

**Distribution réelle des sentiments (données brutes) :**

| Classe | Effectif | Part |
|---|---|---|
| positive | 9 897 | 54,7 % |
| neutral | 4 039 | 22,3 % |
| negative | 3 508 | 19,4 % |
| mixed | 643 | 3,6 % |

**Problèmes de qualité identifiés :**

- 3 tweets vides ;
- 5 371 lignes entièrement dupliquées (12 633 tweets uniques après
  déduplication) ;
- une faute d'orthographe dans la colonne de variété (`diatectal` au lieu de
  `dialectal`, 12 occurrences) ;
- un fort déséquilibre des classes, la classe `mixed` étant très minoritaire
  (seulement 463 exemples uniques).

## 5. Organisation des données en classes

Conformément à la consigne (« un dossier par classe »), un échantillon
**équilibré et reproductible** de **3 000 documents** a été constitué, puis
exporté en fichiers `.txt` individuels encodés en UTF-8.

**Décisions méthodologiques :**

1. Le fichier original n'est **jamais modifié** ; une copie conservée est placée
   dans `data/raw/` (identité vérifiée par empreinte MD5 lors des tests).
2. Suppression des textes vides et des doublons exacts.
3. Correction de la faute `diatectal` → `dialectal`.
4. Exclusion de la classe `mixed` (trop peu d'exemples uniques pour atteindre un
   effectif de 1 000).
5. **Échantillonnage stratifié** de 1 000 documents par classe
   (`random_state = 42`), soit 3 000 au total.

**Structure produite :**

```
data/corpus/
├── manifest.csv
├── Positive/   (1 000 fichiers)
├── Negative/   (1 000 fichiers)
└── Neutral/    (1 000 fichiers)
```

Le `manifest.csv` associe à chaque document un identifiant, son chemin, sa
classe, sa variété et sa longueur. Dans l'échantillon : 2 158 textes en variété
standard et 842 en variété dialectale.

![Distribution des classes](../results/figures/fig1_class_distribution.png)

## 6. Prétraitement des textes Darija

La chaîne de prétraitement (`src/preprocessing.py`) applique, dans l'ordre :

1. suppression des URL, balises HTML et entités ;
2. suppression des mentions `@utilisateur` ;
3. extraction du mot des hashtags (le `#` est retiré, le mot conservé) ;
4. suppression des diacritiques (harakat) et de l'allongement *tatweel* ;
5. **normalisation des variantes de lettres arabes** (أإآ → ا, ى → ي, ة → ه,
   etc.), car la darija les écrit de façon interchangeable ;
6. réduction des allongements (« راااائع » → « رائع ») ;
7. suppression de la ponctuation, des symboles et des émojis ;
8. mise en minuscules (sans effet sur l'arabe) et normalisation des espaces ;
9. **tokenisation** par séparation sur les espaces ;
10. suppression d'une liste de **mots vides darija personnalisée**, avec
    **préservation explicite des mots de négation** (ما، ماشي، لا، machi،
    mashi), car les supprimer inverserait le sentiment.

Le **racinisation (stemming)** est disponible (Tashaphyne) mais **désactivée par
défaut** : les raciniseurs conçus pour l'ASM sur-racinisent la darija et
fusionnent des mots sans rapport. Ce choix est documenté comme une limite
assumée plutôt que présenté comme une solution.

Le résultat est consigné dans `data/processed_comments.csv`
(`document_id, original_text, cleaned_text, tokens, sentiment_label`). Aucun
document n'est vide après prétraitement ; la longueur moyenne est de **7,68
tokens de contenu** par document.

## 7. Représentation Bag of Words et TF-IDF

Les deux représentations (`src/vectorization.py`) sont construites sur le texte
**déjà tokenisé** à la phase précédente, afin de garantir la cohérence du
vocabulaire. Les vectoriseurs n'effectuent donc ni nouvelle tokenisation ni mise
en minuscules.

**Résultats réels :**

| Indicateur | Valeur |
|---|---|
| Documents | 3 000 |
| Taille du vocabulaire | 10 867 |
| Forme des matrices (BoW et TF-IDF) | (3 000 × 10 867) |
| Éléments non nuls | 22 246 |
| Densité | ≈ 0,068 % |

La très faible densité justifie l'emploi de **matrices creuses**. Les deux
vectoriseurs partagent exactement le même vocabulaire.

**Principe du TF-IDF.** Le poids d'un terme combine sa fréquence dans le document
(TF) et l'inverse de sa fréquence documentaire (IDF), le vecteur étant ensuite
normalisé (norme L2). Les termes très répandus sont pénalisés, les termes
distinctifs sont valorisés. Ainsi, pour la classe négative, le TF-IDF fait
remonter des termes comme النفاق، لعنه، ضد, alors que le simple comptage est
dominé par des mots ubiquitaires comme الله.

![Termes TF-IDF — classe positive](../results/figures/fig4_top_tfidf_positive.png)

## 8. Analyse de similarité cosinus

La similarité cosinus (`src/similarity.py`) est calculée directement sur la
matrice TF-IDF. Les lignes étant normalisées L2, le cosinus se réduit à un
produit scalaire ; **aucune matrice dense 3 000 × 3 000 n'est construite**. Les
statistiques reposent sur un **échantillonnage reproductible** de 2 000 paires
par comparaison.

**Statistiques réelles (moyennes) :**

| Comparaison | Type | Moyenne | Écart-type | Max |
|---|---|---|---|---|
| negative / negative | intra | 0,0026 | 0,0139 | 0,306 |
| neutral / neutral | intra | 0,0028 | 0,0163 | 0,263 |
| positive / positive | intra | 0,0081 | 0,0316 | 0,585 |
| negative / neutral | inter | 0,0022 | 0,0121 | 0,186 |
| negative / positive | inter | 0,0027 | 0,0150 | 0,272 |
| neutral / positive | inter | 0,0032 | 0,0177 | 0,323 |

- **Similarité intra-classe moyenne : 0,0045** ; **inter-classe : 0,0027**.

**Réponses aux questions posées :**

- *Les commentaires d'une même classe sont-ils plus similaires ?* Oui, mais
  **faiblement**. La classe positive est la plus homogène (0,0081), en raison
  d'un vocabulaire religieux et de salutations partagé (الله، شكرا، صباح الخير).
- *Des sentiments opposés peuvent-ils partager un vocabulaire proche ?* Oui :
  les paires négatif/positif atteignent un cosinus de 0,272. **Une forte
  similarité textuelle n'implique donc pas un sentiment identique.**

![Similarité intra vs inter classe](../results/figures/fig6_intra_vs_inter_similarity.png)

## 9. Étude de Word2Vec

Un modèle **Word2Vec** a été entraîné avec `gensim` (`src/word2vec_analysis.py`)
sur le corpus tokenisé, avec les paramètres : `vector_size = 100`,
`window = 5`, `min_count = 5`, `epochs = 50`, `sg = 1` (Skip-gram),
`seed = 42`, `workers = 1` (pour la reproductibilité).

Le vocabulaire retenu (seuil `min_count = 5`) comprend **719 mots** pour
23 028 tokens au total.

**Exemples réels de mots proches (relation distributionnelle, non de
sentiment) :**

- الله → قريب (0,65), باس (0,63), حرام (0,62) ;
- المغرب → مباراه (0,75), كاس (0,74), افريقيا (0,72) ;
- الخير → النور (0,92), صباح (0,81).

**CBOW vs Skip-gram.** CBOW prédit le mot central à partir du contexte (rapide,
adapté aux grands corpus) ; Skip-gram prédit le contexte à partir du mot central
(meilleur sur les petits corpus et les mots rares). Skip-gram a donc été retenu
ici, le corpus étant petit.

**Word2Vec vs TF-IDF.** TF-IDF produit des vecteurs creux de grande dimension
sans notion de sens ; Word2Vec produit des vecteurs denses où les mots
co-occurrents sont proches. Les deux sont complémentaires : discrimination au
niveau du document pour TF-IDF, relations lexicales pour Word2Vec.

**Note technique.** `gensim` ne se compile pas sous Python 3.14 (incompatibilité
documentée, *issue* #3640). Cette phase est exécutée dans un environnement
dédié Python 3.12 ; le reste du projet fonctionne sous Python 3.14.

![Projection PCA des plongements](../results/figures/fig7_word2vec_pca.png)

## 10. Visualisation et interprétation des résultats

Huit familles de graphiques sont générées (`src/visualization.py`) et un
résumé analytique est produit dans `results/analysis_summary.md`. Les étiquettes
arabes sont correctement mises en forme (ligature et sens droite-à-gauche) grâce
à `arabic-reshaper` et `python-bidi`.

Enseignements principaux :

- les documents sont **courts** (≈ 7–8 tokens), ce qui limite le signal
  disponible pour toutes les méthodes ;
- les fréquences brutes de mots **ne constituent pas** une preuve de sentiment
  (le mot الله est fréquent dans toutes les classes) ;
- le TF-IDF fait ressortir un vocabulaire plus discriminant que le comptage ;
- la séparation des classes par similarité TF-IDF reste faible.

![Composition par script](../results/figures/fig8_script_composition.png)

## 11. Difficultés spécifiques à la Darija marocaine

- **Script arabe vs latin.** La chaîne gère les deux, mais ce corpus est
  **à 100 % en caractères arabes** (0 tweet contenant un mot latin sur
  18 084 vérifiés).
- **Alternance codique français/arabe.** Absente de cet échantillon ; les
  emprunts français apparaîtraient comme des tokens latins non translittérés.
- **Arabizi (darija en caractères latins).** Traité de manière défensive mais
  **non translittéré** : une translittération partielle corromprait le texte,
  nous ne prétendons donc pas la résoudre.
- **Négation.** Les marqueurs (ما، ماشي، لا، machi، mashi) sont protégés de la
  suppression et de la racinisation ; néanmoins BoW et TF-IDF ne modélisent pas
  l'effet de la négation sur la polarité.
- **Ressources standard limitées.** Absence de liste de mots vides, de
  raciniseur fiable et de plongements pré-entraînés de référence pour la
  darija ; d'où une liste de mots vides maison et conservatrice.

## 12. Limites et perspectives

**Limites :**

- corpus réduit et textes très courts ;
- normalisation volontairement « avec perte » (ة → ه, ئ → ي) ;
- Word2Vec entraîné sur un vocabulaire de 719 mots : vecteurs bruités, **sans
  preuve de compréhension sémantique** ;
- aucune évaluation quantitative de classification (hors périmètre).

**Perspectives :**

- intégrer la gestion des émojis comme signaux de sentiment ;
- expérimenter une translittération Arabizi dédiée ;
- modéliser explicitement la négation ;
- comparer avec des plongements pré-entraînés pour l'arabe dialectal.

## 13. Conclusion

Ce projet met en œuvre, de bout en bout et de façon reproductible, les
techniques classiques de Text Mining sur un corpus réel de darija marocaine :
organisation en classes, prétraitement adapté, représentations BoW et TF-IDF,
similarité cosinus et Word2Vec, le tout accompagné de visualisations et d'une
analyse critique. L'accent a été mis sur l'honnêteté méthodologique : les
résultats, les chiffres et les figures proviennent exclusivement des données
réelles, et les limites — notamment celles propres à une langue dialectale peu
dotée — sont explicitement reconnues.

## 14. Références bibliographiques

- Garouani, M. et al., *MAC — Moroccan Arabic Corpus*,
  https://github.com/LeMGarouani/MAC
- Mikolov, T. et al. (2013), *Efficient Estimation of Word Representations in
  Vector Space* (Word2Vec).
- Pedregosa, F. et al. (2011), *Scikit-learn: Machine Learning in Python*,
  Journal of Machine Learning Research.
- Řehůřek, R. & Sojka, P. (2010), *Software Framework for Topic Modelling with
  Large Corpora* (Gensim).
- Documentation : scikit-learn (https://scikit-learn.org),
  gensim (https://radimrehurek.com/gensim),
  NLTK (https://www.nltk.org), Tashaphyne.

---

*Rapport généré à partir des artefacts réels du projet. Aucune donnée, figure ou
statistique n'a été inventée.*
