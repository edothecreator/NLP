"""Record a scripted demo walkthrough of the app with its six fictional reviews.

The script drives app.py with Streamlit's AppTest against live Ollama, three times, writing only to
data/analytics/demo_capture.sqlite3 in demo mode. The report ratings and corrections are entered by
the script, not by users. It then draws results/group8/dashboard_demo.png from that database.
"""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.analytics import DEMO_CAPTURE, Analytics  # noqa: E402
from src.experiment import OUTPUT  # noqa: E402
from src.opinion_agent import OLLAMA_MODEL, ollama_ready  # noqa: E402

# Expected sentiment of the six app DEMO_REVIEWS, in order.
DEMO_REFERENCE = ["positive", "negative", "mixed", "positive", "neutral", "positive"]
RATINGS = [5, 4, 3]


def find(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def run(app, widget):
    widget.run()
    if app.exception:
        raise RuntimeError(f"App exception: {app.exception}")
    return app


def correct_predictions(app):
    run(app, find(app.button, "Voir et corriger les prédictions").click())
    predictions = app.session_state["analysis"]["result"]["predictions"]
    for key, expected in zip(predictions, DEMO_REFERENCE, strict=True):
        if predictions[key]["label"] == expected:
            continue
        run(app, find(app.selectbox, "Avis à corriger").set_value(key))
        run(app, find(app.radio, "Sentiment retenu").set_value(expected))
        run(app, find(app.button, "Enregistrer la correction").click())
        print(f"Corrected {key}: {predictions[key]['label']} -> {expected}")


def walkthrough(app, index):
    run(app, app.sidebar.radio[0].set_value("Agent et assistant"))
    run(app, find(app.button, "Analyser les 6 exemples").click())
    app.text_input[0].set_value("Que disent les avis sur le prix ?")
    run(app, find(app.button, "Chercher dans le lot").click())
    run(app, find(app.button, "Lancer l’agent Ollama").click())
    if "agent_report" not in app.session_state:
        raise RuntimeError("The agent did not produce a report")
    run(app, find(app.radio, "Utilité du rapport").set_value(RATINGS[index]))
    run(app, find(app.button, "Envoyer l’évaluation").click())
    if index == 0:
        correct_predictions(app)
    run(app, find(app.button, "Nouveau lot").click())


def draw(dashboard, destination):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1.6]})
    fig.suptitle("Usage dashboard - DEMO MODE (scripted walkthrough, fictional reviews)", fontweight="bold")
    rating = (f"{dashboard['average_rating']:.1f} / 5 ({dashboard['ratings']} ratings)"
              if dashboard["ratings"] else "none")
    kpis = [("Batches analysed", dashboard["batches"]), ("Opinions submitted", dashboard["predictions"]),
            ("Correction rate", f"{dashboard['correction_rate']:.1%}"), ("Average report rating", rating)]
    axes[0].axis("off")
    for row, (name, value) in enumerate(kpis):
        axes[0].text(0, 0.9 - row * 0.2, name, fontsize=11, color="#555555")
        axes[0].text(0, 0.82 - row * 0.2, str(value), fontsize=16, fontweight="bold")
    axes[0].text(0, 0.02, f"Ratings and corrections were entered by the script.\nModel: {OLLAMA_MODEL}",
                 fontsize=9, style="italic")
    distribution = sorted(dashboard["distribution"], key=lambda row: row["sentiment"])
    axes[1].bar([row["sentiment"] for row in distribution], [row["count"] for row in distribution],
                color="#146D5B")
    axes[1].set(title="Sentiment distribution (after corrections)", ylabel="Opinions")
    usage = dashboard["usage"][::-1]
    axes[2].barh([f"{row['feature']} / {row['name']}" for row in usage], [row["count"] for row in usage],
                 color="#4C72B0")
    axes[2].set(title="Feature usage (events)", xlabel="Count")
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def main():
    if not ollama_ready():
        sys.exit(f"Ollama is not ready with {OLLAMA_MODEL}. Start it and pull the model first.")
    DEMO_CAPTURE.unlink(missing_ok=True)
    db = Analytics(DEMO_CAPTURE)
    with patch("src.analytics.Analytics", return_value=db):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
        run(app, app)
        for index in range(len(RATINGS)):
            walkthrough(app, index)
            print(f"Batch {index + 1} recorded", flush=True)
        run(app, app.sidebar.radio[0].set_value("Tableau de bord"))
        run(app, find(app.selectbox, "Données d’usage").set_value("Démonstration"))
        run(app, app.sidebar.radio[0].set_value("Résultats des modèles"))
    dashboard = Analytics(DEMO_CAPTURE).dashboard("demo")
    draw(dashboard, OUTPUT / "dashboard_demo.png")
    print({key: value for key, value in dashboard.items() if key != "recent"})


if __name__ == "__main__":
    main()
