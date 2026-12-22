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
from IPython.display import display, Image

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
        ("md", "## Prétraitement des deux alphabets\n\n"
         "Les chiffres Arabizi, les lettres latines accentuées et les négations restent visibles."),
        ("code", """examples = ["ماشي زوين، التوصيل معطل", "machi zwin 7it tawsil t2kher", "خدمة زوينة et qualité mzyana"]
display(pd.DataFrame([
    {"Avis fictif": text, "Alphabet": script_of(text), "Après traitement": preprocess(text)["cleaned_text"]}
    for text in examples
]))"""),
        ("md", "## Comparer les représentations sur le même lot\n\n"
         "Les vectoriseurs apprennent le vocabulaire uniquement sur l’entraînement. "
         "Les avis hors vocabulaire peuvent avoir des vecteurs nuls."),
        ("code", """from src.experiment import fit_representation, transform
train, validation, test = split_dataset(docs)
texts = train["tokens"].tolist()
prepared = [preprocess(text)["cleaned_text"] for text in examples]
for name in ["BoW", "TF-IDF", "Word2Vec"]:
    encoder = fit_representation(name, texts)
    vectors = transform(name, encoder, prepared)
    print(name, vectors.shape)"""),
        ("md", "La projection PCA des mots et la similarité cosinus du corpus MAC historique sont "
         "disponibles après `python main.py`. Le carnet suivant présente le test sur le corpus combiné."),
    ],
    "02_text_mining.ipynb": [
        ("md", "# Darija Sentiment Intelligence — Text Mining\n\n"
         "Les tableaux ci-dessous proviennent de `python -m src.experiment` et `python -m src.themes`. "
         "Le choix opérationnel maximise le F1 macro sur la validation. Les résultats de test sont présentés ensuite."),
        ("code", BOOTSTRAP),
        ("code", """display(pd.read_csv(results / "model_comparison.csv").round(3))
display(Image(filename=results / "selected_confusion_matrix.png", width=480))
display(pd.read_csv(results / "performance_by_group.csv").round(3))"""),
        ("md", "## Sensibilité aux emoji\n\nLe SVM utilise deux représentations, avec et sans emoji. "
         "Les règles lexicales couvrent les avis courts. Comparons les mêmes avis avec et sans emoji."),
        ("code", """import json
study = json.loads((results / "experiment.json").read_text(encoding="utf-8"))
display(pd.DataFrame({"Test original": study["test_metrics"], "Sans emoji": study["without_emoji"]}).T.round(3))"""),
        ("md", "La moyenne macro donne un poids identique aux sentiments. L’évaluation par script "
         "précise les classes réellement disponibles dans chaque sous-ensemble."),
        ("md", "## Regroupement des commentaires par thème\n\n"
         "Le nombre de groupes est choisi parmi 4, 6, 8 et 10 sur un sous-échantillon d’entraînement. "
         "La silhouette mesure la séparation dans la représentation réduite."),
        ("code", """display(pd.read_csv(results / "cluster_comparison.csv").round(3))
display(pd.read_csv(results / "cluster_terms.csv").head(6))
display(Image(filename=results / "theme_clusters.png", width=760))"""),
        ("md", "Les mots représentatifs sont des indices pour nommer les thèmes. "
         "La validation humaine doit examiner des commentaires complets et qualifier les groupes ambigus."),
    ],
    "03_agent_analytics.ipynb": [
        ("md", "# Darija Sentiment Intelligence — Agent et Web Analytics\n\n"
         "Les scénarios contiennent des avis fictifs. Les métriques automatiques vérifient le format, "
         "les références et les outils. La pertinence sémantique des rapports appelle une lecture humaine."),
        ("code", BOOTSTRAP),
        ("code", """display(pd.read_csv(results / "agent_summary.csv").round(3))
display(pd.read_csv(results / "agent_scenarios.csv").round(3))
display(pd.read_csv(results / "agent_guardrails.csv"))"""),
        ("md", "## Comparaison LLM et réglages de prompt\n\n"
         "Le modèle classique, les variantes Ollama et la règle hybride utilisent les mêmes avis de test."),
        ("code", """display(pd.read_csv(results / "llm_model_comparison.csv").round(3))"""),
        ("md", "## Indicateurs d’usage simulés\n\n"
         "Ce test utilise une base SQLite temporaire. Les avis eux-mêmes ne sont pas stockés dans la base."),
        ("code", """from tempfile import TemporaryDirectory
from src.analytics import Analytics
with TemporaryDirectory() as directory:
    db = Analytics(Path(directory) / "demo.sqlite3")
    batch = db.create_batch({"C1": {"label": "positive"}, "C2": {"label": "neutral"}}, mode="demo")
    db.correct(batch, "C2", "negative")
    dashboard = db.dashboard("demo")
display(pd.DataFrame(dashboard["distribution"]))
print(f"Taux de correction simulé : {dashboard['correction_rate']:.0%} (1 avis sur 2)")"""),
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
