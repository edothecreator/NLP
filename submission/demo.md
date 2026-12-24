# Démonstration de soutenance

1. Ouvrir **Lancer.cmd** depuis la racine du projet. Vérifier que la page locale s’ouvre et que le modèle Qwen est disponible.
2. Dans **Agent et assistant**, cliquer sur **Analyser les 6 exemples**. Montrer les quatre classes et les références sous **Avis et thèmes**. Chaque avis peut relever de plusieurs thèmes.
3. Dans **Agent et assistant**, lancer l’agent sur le lot actif. Montrer le rapport d’opinion et ouvrir les avis cités. Dans le journal, montrer les appels à `classify_sentiments` et `group_themes`. Envoyer une évaluation.
4. Sous **Poser une question**, saisir « Que disent les avis sur le prix ? ». Examiner l’avis C3 en arabe pour vérifier le résultat. Une question qui demande une décision sur une personne ou des données personnelles est refusée par une règle, sans appel au modèle.
5. Revenir à **Analyser les avis** et enregistrer une correction. Ouvrir **Tableau de bord**, choisir **Démonstration** et montrer le taux, la note moyenne des rapports évalués, la distribution et les événements. Le taux utilise le nombre de prédictions actuellement corrigées comme numérateur.
6. Dans **Résultats des modèles**, présenter le F1 macro, la matrice de confusion, les résultats par script, la silhouette et la comparaison LLM. Expliquer la différence avec et sans emoji et la faible détection des avis mitigés.

Le cas de démonstration est fictif. Le tableau de bord permet d’afficher séparément les soumissions réelles. La base SQLite contient des métadonnées de navigation, des labels et les résultats des corrections.
