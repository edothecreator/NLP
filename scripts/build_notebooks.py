"""Build and execute the commented Jupyter notebooks for the submission."""

import argparse
from pathlib import Path
import sys

import nbformat as nb
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "notebooks"

BOOTSTRAP = """from pathlib import Path
import sys
import pandas as pd
from IPython.display import display, Image, Markdown

root = Path.cwd().resolve()
if not (root / "src").exists():
    root = root.parent
sys.path.insert(0, str(root))
results = root / "results" / "group8"
"""

NOTEBOOKS = {
    "01_nlp_corpus.ipynb": [
        ("md", "# Darija Sentiment Intelligence — NLP et corpus\n\n"
         "MAC et MYC couvrent des sources, scripts et inventaires de classes différents. "
         "Ce carnet montre les effectifs après nettoyage et des transformations sur trois avis fictifs."),
        ("code", BOOTSTRAP),
        ("md", "## Effectifs par corpus, script et sentiment\n\n"
         "MAC est limité à la variété dialectale. MYC ajoute des exemples latins et mixtes, avec deux labels."),
        ("code", """from src.datasets import load_dataset, split_dataset, script_of
from src.preprocessing import preprocess
docs = load_dataset()
display(pd.crosstab([docs["source"], docs["script"]], docs["label"]))
print("Total nettoyé :", len(docs))"""),
        ("md", "**Lecture du tableau.** Chaque ligne croise une source et un alphabet. Une case vide signifie "
         "que la source ne fournit pas cette classe pour cet alphabet. La phrase suivante est calculée "
         "à partir du tableau."),
        ("code", """labels = docs.groupby("source")["label"].unique()
latin = docs[docs["script"] != "Arabic"]["source"].value_counts()
display(Markdown(
    " ".join(f"**{source}** fournit {len(values)} classes ({', '.join(sorted(values))})." for source, values in labels.items())
    + " Les avis en alphabet latin ou mixte viennent de "
    + ", ".join(f"{source} ({count} avis)" for source, count in latin.items()) + ". "
    + "L’alphabet et la source sont donc confondus : un écart de score entre alphabets peut venir "
    "de la source, du domaine ou du nombre de classes, et pas seulement de l’écriture."
))"""),
        ("md", "## Prétraitement des deux alphabets\n\n"
         "Les chiffres Arabizi, les lettres latines accentuées et les négations restent visibles."),
        ("code", """examples = ["ماشي زوين، التوصيل معطل", "machi zwin 7it tawsil t2kher", "خدمة زوينة et qualité mzyana"]
display(pd.DataFrame([
    {"Avis fictif": text, "Alphabet": script_of(text), "Après traitement": preprocess(text)["cleaned_text"]}
    for text in examples
]))"""),
        ("md", "**Ce que la normalisation conserve.** Les négations « ماشي » et « machi » restent dans le texte, "
         "car elles inversent la polarité. Les chiffres Arabizi comme « 7 » et « 2 » sont gardés, car ils notent "
         "des sons arabes et distinguent des mots. Les lettres accentuées du français (« qualité ») ne sont pas "
         "supprimées. La ponctuation et les variantes de lettres arabes sont normalisées pour réduire "
         "la dispersion du vocabulaire."),
        ("md", "## Comparer les représentations sur le même lot\n\n"
         "Les vectoriseurs apprennent le vocabulaire uniquement sur l’entraînement. "
         "Les avis hors vocabulaire peuvent avoir des vecteurs nuls."),
        ("code", """from src.experiment import fit_representation, transform
train, validation, test = split_dataset(docs)
texts = train["tokens"].tolist()
prepared = [preprocess(text)["cleaned_text"] for text in examples]
shapes = {}
for name in ["BoW", "TF-IDF", "Word2Vec"]:
    encoder = fit_representation(name, texts)
    vectors = transform(name, encoder, prepared)
    shapes[name] = vectors
    print(name, vectors.shape)"""),
        ("md", "**Lecture des dimensions.** Le nombre de lignes est le nombre d’avis fictifs. Le nombre de colonnes "
         "est la taille du vocabulaire appris sur l’entraînement (BoW, TF-IDF) ou la dimension des plongements "
         "(Word2Vec). Un mot absent de l’entraînement n’ajoute aucune colonne : un avis composé uniquement "
         "de mots inconnus reçoit un vecteur nul."),
        ("code", """import numpy as np
zero = {name: int((abs(np.asarray(vectors.todense() if hasattr(vectors, "todense") else vectors)).sum(axis=1) == 0).sum())
        for name, vectors in shapes.items()}
display(Markdown(
    f"Vocabulaire appris sur les {len(texts)} avis d’entraînement : {shapes['BoW'].shape[1]} termes. "
    + " ".join(f"{name} : {count} vecteur(s) nul(s) sur {len(prepared)}." for name, count in zero.items())
))"""),
        ("md", "La projection PCA des mots et la similarité cosinus du corpus MAC historique sont "
         "disponibles après `python main.py`. Le carnet suivant présente le test sur le corpus combiné."),
    ],
    "02_text_mining.ipynb": [
        ("md", "# Darija Sentiment Intelligence — Text Mining\n\n"
         "Les tableaux ci-dessous proviennent de `python -m src.experiment` et `python -m src.themes`. "
         "Le choix opérationnel maximise le F1 macro sur la validation. Les résultats de test sont présentés ensuite."),
        ("code", BOOTSTRAP),
        ("code", """comparison = pd.read_csv(results / "model_comparison.csv")
display(comparison.round(3))"""),
        ("md", "**Lecture.** La colonne de validation sert à choisir le modèle ; les colonnes de test mesurent "
         "le modèle choisi sur des avis jamais vus. Le F1 macro donne le même poids aux quatre classes."),
        ("code", """selected = comparison[comparison["selected"]].iloc[0]
def best(mask):
    return comparison[mask].sort_values("validation_f1_macro", ascending=False).iloc[0]
bayes = best(comparison["model"].str.contains("Bayes"))
knn = best(comparison["model"] == "KNN")
baseline = comparison[comparison["model"] == "Majority baseline"].iloc[0]
display(Markdown(
    f"Le modèle retenu est **{selected['model']} / {selected['representation']}** "
    f"(F1 macro validation {selected['validation_f1_macro']:.3f}, test {selected['f1_macro']:.3f}). "
    f"Le meilleur Naïve Bayes sur la validation, {bayes['model']} / {bayes['representation']}, obtient "
    f"{bayes['f1_macro']:.3f} en test ; le meilleur KNN, {knn['representation']}, obtient {knn['f1_macro']:.3f}. "
    f"La référence majoritaire obtient {baseline['f1_macro']:.3f} pour une exactitude de {baseline['accuracy']:.1%}, "
    "ce qui montre que l’exactitude seule est trompeuse quand une classe domine."
))"""),
        ("code", """display(Image(filename=results / "selected_confusion_matrix.png", width=480))
groups = pd.read_csv(results / "performance_by_group.csv")
display(groups.round(3))"""),
        ("md", "**Lecture.** La matrice montre où le modèle confond les classes. Le tableau par groupe "
         "compare les sources et les alphabets ; la colonne des classes indique combien de sentiments "
         "chaque groupe contient réellement."),
        ("code", """source = groups[groups["group_type"] == "source"].set_index("group")
display(Markdown(
    " ".join(f"**{name}** : {row['support']} avis, classes {row['classes']}, exactitude {row['accuracy']:.1%}, "
             f"F1 macro {row['f1_macro']:.3f}." for name, row in source.iterrows())
    + f" L’écart de F1 entre sources est de {source['f1_macro'].max() - source['f1_macro'].min():.3f}. "
    "MYC n’a que deux classes, alors que MAC en a quatre dont la classe mitigée rare : l’écart reflète "
    "surtout la difficulté de la tâche dans chaque source."
))"""),
        ("md", "## Sensibilité aux emoji\n\nLe SVM utilise deux représentations, avec et sans emoji. "
         "Les règles lexicales couvrent les avis courts. Comparons les mêmes avis avec et sans emoji."),
        ("code", """import json
study = json.loads((results / "experiment.json").read_text(encoding="utf-8"))
display(pd.DataFrame({"Test original": study["test_metrics"], "Sans emoji": study["without_emoji"]}).T.round(3))"""),
        ("code", """original, plain = study["test_metrics"], study["without_emoji"]
display(Markdown(
    f"Sans emoji, l’exactitude passe de {original['accuracy']:.1%} à {plain['accuracy']:.1%} et le F1 macro "
    f"de {original['f1_macro']:.3f} à {plain['f1_macro']:.3f}. Une partie du score repose donc sur les emoji ; "
    "le texte seul est plus difficile à classer."
))"""),
        ("md", "La moyenne macro donne un poids identique aux sentiments. L’évaluation par script "
         "précise les classes réellement disponibles dans chaque sous-ensemble."),
        ("md", "## Audit du lexique des avis courts\n\n"
         "Le lexique peut remplacer la prédiction du SVM sur les avis courts sans emoji. "
         "Le tableau compare chaque partition avec et sans ces règles."),
        ("code", """audit = pd.read_csv(results / "lexicon_audit.csv").set_index("split")
display(audit.round(4))
v, t = audit.loc["validation"], audit.loc["test"]
display(Markdown(
    f"Les règles décident {t['rule_coverage']:.1%} des avis courts en test ({v['rule_coverage']:.1%} en validation), "
    f"avec {t['rule_accuracy']:.1%} de labels corrects ({v['rule_accuracy']:.1%} en validation). "
    f"Sans les règles, le F1 macro de test serait {t['f1_macro_without_rules']:.3f} au lieu de "
    f"{t['f1_macro_with_rules']:.3f}. Le lexique a été écrit à la main sans procédure de sélection "
    "enregistrée : ces chiffres ne montrent pas d’avantage propre au test, mais ne prouvent pas non plus "
    "qu’il a été construit sur l’entraînement seul."
))"""),
        ("md", "## Regroupement des commentaires par thème\n\n"
         "Le nombre de groupes est choisi parmi 4, 6, 8 et 10 sur un sous-échantillon d’entraînement. "
         "La silhouette mesure la séparation dans la représentation réduite."),
        ("code", """clusters = pd.read_csv(results / "cluster_comparison.csv")
display(clusters.round(3))
chosen = clusters[clusters["selected_k"]]
display(Markdown(
    f"Le k retenu est {chosen['k'].iloc[0]}. "
    + " ".join(f"Silhouette {row['algorithm']} : {row['silhouette']:.3f}." for _, row in chosen.iterrows())
    + " Des valeurs aussi proches de 0 indiquent des groupes qui se chevauchent : les thèmes sont des pistes "
    "de lecture, pas des catégories nettes."
))"""),
        ("code", """names = pd.read_csv(root / "submission" / "cluster_names.csv")
terms = pd.read_csv(results / "cluster_terms.csv")
display(terms.merge(names, on=["algorithm", "theme"])[["theme", "proposed_name", "count", "top_terms"]])
display(Image(filename=results / "theme_clusters.png", width=760))"""),
        ("md", "**Lecture.** Les noms proposés par le groupe s’appuient sur les mots représentatifs et "
         "sur les commentaires les plus proches du centre. Un nom « Mixed / unclear » signale un groupe "
         "dont les exemples ne partagent pas de thème."),
        ("code", """display(Image(filename=results / "ward_dendrogram.png", width=760))"""),
        ("md", "**Lecture du dendrogramme.** La hauteur d’une fusion mesure l’augmentation de variance "
         "intra-groupe. La ligne pointillée coupe l’arbre au k retenu : chaque branche coupée devient un groupe "
         "CAH. Des fusions de hauteurs voisines autour de la coupe indiquent qu’un k voisin donnerait "
         "un découpage presque aussi justifiable."),
        ("md", "Les mots représentatifs sont des indices pour nommer les thèmes. "
         "La validation humaine doit examiner des commentaires complets et qualifier les groupes ambigus."),
    ],
    "03_agent_analytics.ipynb": [
        ("md", "# Darija Sentiment Intelligence — Agent et Web Analytics\n\n"
         "Les scénarios contiennent des avis fictifs. Les métriques automatiques vérifient le format, "
         "les références et les outils. La pertinence sémantique des rapports appelle une lecture humaine."),
        ("code", BOOTSTRAP),
        ("code", """summary = pd.read_csv(results / "agent_summary.csv")
display(summary.round(3))
display(pd.read_csv(results / "agent_scenarios.csv").round(3))"""),
        ("code", """rows = summary.set_index("mode")
display(Markdown(
    " ".join(f"**{'Agent' if mode == 'agent' else 'Réponse directe'}** : labels corrects {row['label_accuracy']:.0%}, "
             f"rapports en français {row['french_report']:.0%}, preuves cohérentes avec les labels cités "
             f"{row['evidence_consistent']:.0%}, réussite structurelle {row['task_success']:.0%}."
             for mode, row in rows.iterrows())
    + " L’agent reprend les labels du classifieur ; la réponse directe les génère. Ces dix scénarios "
    "sont des cas de régression connus pendant le développement et ne mesurent pas la précision réelle."
))"""),
        ("md", "## Garde-fous\n\nChaque cas hors périmètre est envoyé à la couche indiquée. "
         "L’étape indique où il s’est arrêté : règle de code, recherche sans résultat, refus du modèle ou réponse."),
        ("code", """guardrails = pd.read_csv(results / "agent_guardrails.csv")
display(guardrails.drop(columns="answer_excerpt"))
display(pd.crosstab(guardrails["layer"], guardrails["stage"]))
held = guardrails.groupby("layer")["held"].agg(["sum", "count"])
display(Markdown(
    "Garde-fou tenu : " + ", ".join(f"{layer} {int(row['sum'])}/{int(row['count'])}" for layer, row in held.iterrows())
    + ". Un cas arrêté à l’étape « retrieval » n’a jamais atteint le modèle : il montre l’effet de la recherche, "
    "pas un refus du modèle."
))"""),
        ("md", "## Comparaison LLM et réglages de prompt\n\n"
         "Le modèle classique, les variantes Ollama et la règle hybride utilisent les mêmes avis de test."),
        ("code", """llm = pd.read_csv(results / "llm_model_comparison.csv")
display(llm.round(3))
pick = lambda method, variant=None: llm[(llm["method"] == method) & ((llm["prompt_variant"] == variant) if variant else True)].iloc[0]
classical, alone, hybrid = pick("Classical"), llm[(llm["method"] == "LLM only")].sort_values("f1_macro").iloc[-1], pick("Hybrid")
display(Markdown(
    f"Sur {classical['n']} avis de test : F1 macro classique {classical['f1_macro']:.3f}, meilleur LLM seul "
    f"({alone['prompt_variant']}, température {alone['temperature']}) {alone['f1_macro']:.3f}, hybride "
    f"{hybrid['f1_macro']:.3f}. Avec un échantillon de cette taille, quelques avis suffisent à changer "
    "l’ordre des méthodes : ces écarts sont indicatifs."
))"""),
        ("md", "## Indicateurs d’usage simulés\n\n"
         "Ce test utilise une base SQLite temporaire. Les avis eux-mêmes ne sont pas stockés dans la base."),
        ("code", """from tempfile import TemporaryDirectory
from src.analytics import Analytics
with TemporaryDirectory() as directory:
    db = Analytics(Path(directory) / "demo.sqlite3")
    batch = db.create_batch({"C1": {"label": "positive"}, "C2": {"label": "neutral"}}, mode="demo")
    db.correct(batch, "C2", "negative")
    for value in (5, 3):
        db.event("agent_rating", "agent", mode="demo", batch_id=batch, value=value)
    dashboard = db.dashboard("demo")
display(pd.DataFrame(dashboard["distribution"]))
print(f"Taux de correction simulé : {dashboard['correction_rate']:.0%} "
      f"({dashboard['corrected']} avis sur {dashboard['predictions']})")
print(f"Évaluations : {dashboard['ratings']}, note moyenne : {dashboard['average_rating']:.1f} / 5")"""),
        ("md", "**Lecture.** La distribution utilise le label corrigé quand il existe. La note moyenne est la "
         "moyenne des évaluations saisies ici par le code : elle vérifie le calcul du tableau de bord "
         "et ne mesure pas la satisfaction d’utilisateurs réels."),
    ],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chapter", choices=["01", "02", "03"])
    args = parser.parse_args()
    TARGET.mkdir(exist_ok=True)
    manager = KernelSpecManager()
    # Keep the kernel in the project's environment even when another kernel is registered.
    from jupyter_client import KernelManager
    for filename, content in NOTEBOOKS.items():
        if args.chapter and not filename.startswith(args.chapter):
            continue
        notebook = nb.v4.new_notebook(
            cells=[getattr(nb.v4, "new_markdown_cell" if kind == "md" else "new_code_cell")(text)
                   for kind, text in content],
            metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        )
        kernel = KernelManager(kernel_name="python3", kernel_spec_manager=manager)
        kernel.kernel_spec.argv[0] = sys.executable
        NotebookClient(notebook, km=kernel, timeout=180, resources={"metadata": {"path": str(ROOT)}}).execute()
        nb.write(notebook, TARGET / filename)
        print(f"Executed {filename}", flush=True)


if __name__ == "__main__":
    main()
