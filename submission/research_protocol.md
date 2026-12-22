# Protocole bibliographique du Groupe 8

La grille accompagne la recherche sur la classification des sentiments, l’Arabizi et les applications d’analyse d’opinions. Le groupe renseigne la grille à partir des articles qu’il a lus, puis confronte leurs résultats dans l’état de l’art.

| Axe | Mots-clés et variantes anglaises |
|---|---|
| Tâche | sentiment analysis, sentiment classification, polarity classification, opinion mining, aspect-based sentiment analysis |
| Données | Moroccan Arabic, Moroccan Darija, Moroccan dialect, Arabizi, Romanized Arabic, code-switching, code mixing |
| Méthodes | Naive Bayes, k-nearest neighbors, KNN, K-means, hierarchical clustering, TF-IDF, Word2Vec, large language model, retrieval-augmented generation, tool calling |
| Application | online reputation, e-reputation, customer feedback, product reviews, service reviews, opinion summarization, usage analytics |

## Requête de départ

```text
("Moroccan Darija" OR "Moroccan Arabic" OR "Moroccan dialect"
 OR Arabizi OR "Romanized Arabic" OR "code-switching")
AND ("sentiment analysis" OR "sentiment classification" OR "opinion mining"
     OR "aspect-based sentiment analysis")
AND ("Naive Bayes" OR KNN OR "K-means" OR "hierarchical clustering"
     OR "TF-IDF" OR Word2Vec OR "large language model" OR "tool calling"
     OR "product reviews" OR "online reputation")
NOT ("speech emotion recognition" OR "audio-only sentiment")
```

Relever la syntaxe exacte et les filtres par base, ainsi que la date de recherche, le nombre de résultats et les exclusions avec leurs motifs. Vérifier la revue, le quartile Q1–Q3, l’année et la catégorie avec SJR ou JCR. Privilégier 2022–2026. Élargir à 2017–2026 si nécessaire et signaler l’élargissement. Dédupliquer par DOI ou par titre et auteurs avant d’extraire les résultats.

Pour chaque étude, relever le script, la taille, les classes, le protocole de test et la définition des métriques dans le texte de l’article. Utiliser « non rapporté » quand une donnée manque. Comparer des résultats sur des corpus compatibles et expliquer les écarts de protocole. Chaque source doit aussi apparaître dans les références de l’article.

Le préprint MYC introduit un corpus utilisé dans l’expérience. Le groupe doit vérifier séparément l’éligibilité d’une version publiée en revue avant de la compter dans les 20 études. [Source MYC](https://arxiv.org/abs/2303.15987)
