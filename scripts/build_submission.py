"""Assemble the draft article and copy shareable benchmark evidence."""

from __future__ import annotations

import csv
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys

import markdown

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = ROOT / "submission"
RESULTS = ROOT / "results" / "group8"
sys.path.insert(0, str(ROOT))

from src.analytics import Analytics
from src.scenarios import SCENARIOS

FILES = (
    "experiment.json", "model_comparison.csv", "performance_by_group.csv", "training_distribution.csv",
    "confusion_matrices.json", "cluster_comparison.csv", "cluster_terms.csv",
    "agent_scenarios.csv", "agent_summary.csv", "agent_guardrails.csv", "agent_execution_log.json",
    "llm_model_comparison.csv",
)
FIGURES = ("selected_confusion_matrix.png", "theme_clusters.png", "ward_dendrogram.png")


def read_csv(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def score(value):
    return f"{float(value):.3f}" if value not in ("", None) else "—"


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(value).replace("|", "\\|") for value in values) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def numbers():
    study = json.loads((RESULTS / "experiment.json").read_text(encoding="utf-8"))
    comparison = read_csv("model_comparison.csv")
    selected = next(row for row in comparison if row["selected"] == "True")
    baseline = next(row for row in comparison if row["model"] == "Majority baseline")
    matrices = json.loads((RESULTS / "confusion_matrices.json").read_text(encoding="utf-8"))
    labels = matrices["labels"]
    matrix = matrices["matrices"][study["selected"]]
    mix = labels.index("mixed")
    mixed_correct, mixed_total = matrix[mix][mix], sum(matrix[mix])
    cluster_rows = read_csv("cluster_comparison.csv")
    clusters = [row for row in cluster_rows if row["selected_k"] == "True"]
    llm = read_csv("llm_model_comparison.csv")
    agents = read_csv("agent_summary.csv")
    dashboard = Analytics().dashboard("demo")
    (SUBMISSION / "results" / "dashboard_demo.json").write_text(json.dumps({
        key: value for key, value in dashboard.items() if key != "recent"
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "study": study, "comparison": comparison, "selected": selected, "baseline": baseline,
        "mixed_correct": mixed_correct, "mixed_total": mixed_total, "clusters": clusters, "llm": llm,
        "agents": agents, "dashboard": dashboard,
    }


def render_article(data):
    study, selected, baseline = data["study"], data["selected"], data["baseline"]
    agents, llm, clusters, dashboard = data["agents"], data["llm"], data["clusters"], data["dashboard"]
    agent, direct = [next(row for row in agents if row["mode"] == mode) for mode in ("agent", "no_agent")]
    values = {
        "test_count": f"{study['test']:,}",
        "accuracy": f"{study['test_metrics']['accuracy']:.1%}",
        "f1": score(study["test_metrics"]["f1_macro"]),
        "split_table": table(["Training", "Validation", "Test", "Total"], [[
            f"{study['train']:,}", f"{study['validation']:,}", f"{study['test']:,}",
            f"{sum(study[key] for key in ('train', 'validation', 'test')):,}",
        ]]),
        "classical_table": table(
            ["Model", "Representation", "Val. F1", "Test accuracy", "Test precision", "Test recall", "Test F1"],
            [[row["model"], row["representation"], *[score(row[key]) for key in
              ("validation_f1_macro", "accuracy", "precision_macro", "recall_macro", "f1_macro")]]
             for row in data["comparison"]],
        ),
        "classical_discussion": (
            f"Validation selected **{study['selected']}**. On the held-out set its macro F1 was "
            f"{score(selected['f1_macro'])}, compared with {score(baseline['f1_macro'])} for the majority baseline. "
            f"The selected model recovered {data['mixed_correct']} of {data['mixed_total']} mixed opinions. "
            f"Removing emoji from the same test inputs yields {study['without_emoji']['accuracy']:.1%} "
            f"accuracy and {score(study['without_emoji']['f1_macro'])} macro F1. "
            "The original score depends strongly on emoji."
        ),
        "group_table": table(
            ["Group type", "Group", "Count", "Classes", "Accuracy", "Macro F1"],
            [[row["group_type"], row["group"], row["support"], row["classes"], score(row["accuracy"]),
              score(row["f1_macro"])] for row in read_csv("performance_by_group.csv")],
        ),
        "cluster_discussion": (
            f"The shared selection used **{clusters[0]['k']} clusters**. The silhouette was "
            f"{score(clusters[0]['silhouette'])} for {clusters[0]['algorithm']} and "
            f"{score(clusters[1]['silhouette'])} for {clusters[1]['algorithm']}. "
            "These weak values indicate overlapping groups. Cluster keywords can suggest topics, and "
            "the term and example-ID table supports manual interpretation."
        ),
        "llm_table": table(
            ["Method", "Prompt", "Temperature", "N", "Coverage", "Accuracy", "Macro F1"],
            [[row["method"], row["prompt_variant"] or "—", row["temperature"] or "—", row["n"],
              score(row["coverage"]), score(row["accuracy"]), score(row["f1_macro"])] for row in llm],
        ),
        "agent_table": table(
            ["Mode", "Task success", "Valid IDs", "Label accuracy", "Correct tools", "Seconds"],
            [[row["mode"].replace("_", " "), score(row["task_success"]), score(row["valid_evidence_ids"]),
              score(row["label_accuracy"]), score(row["correct_tool_choice"]), score(row["elapsed_seconds"])]
             for row in agents],
        ),
        "agent_discussion": (
            f"Across the fictional scenarios, the agent’s labels matched "
            f"{float(agent['label_accuracy']):.0%} of reference labels. The direct LLM baseline matched "
            f"{float(direct['label_accuracy']):.0%}. Mean runtime was {float(agent['elapsed_seconds']):.1f} s "
            f"for the agent and {float(direct['elapsed_seconds']):.1f} s for the direct baseline. "
            "The agent uses the classical classifier for labels. The direct baseline generates labels itself. "
            "The execution log preserves the reference labels, generated reports and tool events for review."
        ),
        "usage_discussion": (
            f"The local demonstration recorded {dashboard['batches']} batches and {dashboard['predictions']} "
            f"opinions. At capture, {dashboard['corrected']} opinions had a correction, giving a "
            f"{dashboard['correction_rate']:.1%} correction rate in demo mode."
        ),
    }
    article = (SUBMISSION / "article_source.md").read_text(encoding="utf-8")
    for key, value in values.items():
        article = article.replace("{{" + key + "}}", value)
    (SUBMISSION / "article_draft.md").write_text(article, encoding="utf-8")
    html = markdown.markdown(article, extensions=["tables", "fenced_code", "md_in_html"])
    css = """
    @page {
        size: A4; margin: 15mm 16mm;
        @bottom-right { content: counter(page) " / " counter(pages); color: #4f675e; font: 8pt Arial, sans-serif; }
    }
    * { box-sizing: border-box; }
    body { color: #172c29; font: 10.5pt/1.52 "Segoe UI", Arial, sans-serif; max-width: 780px; margin: 28px auto; }
    h1 { font-size: 32pt; letter-spacing: -1pt; line-height: 1.05; margin: 22px 0 12px; }
    h2 { font-size: 17pt; line-height: 1.12; border-bottom: 1px solid #a8bcb5; padding-bottom: 5px; }
    h3 { font-size: 12pt; margin-bottom: 4px; }
    h1, h2, h3 { color: #17483e; break-after: avoid; }
    p { margin: 7px 0 12px; }
    a { color: #146d5b; }
    table { border-collapse: collapse; font-size: 8.2pt; width: 100%; margin: 9px 0 5px; break-inside: avoid; }
    th { background: #e9f0ec; font-weight: 650; }
    td, th { text-align: left; vertical-align: top; border-bottom: 1px solid #cbd8d2; padding: 3px 5px; }
    img { display: block; max-width: 88%; max-height: 82mm; margin: 12px auto 4px; }
    img[alt^="Confusion matrix"] { max-height: 65mm; }
    em { color: #3c5952; }
    @media print { body { margin: 0; } .page-break { break-before: page; } }
    """
    (SUBMISSION / "article_draft.html").write_text(
        f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Darija Sentiment Intelligence</title>'
        f'<style>{css}</style><body>{html}</body></html>', encoding="utf-8"
    )


def verify_benchmark():
    scenarios = read_csv("agent_scenarios.csv")
    expected = {(name, mode) for name, _, _ in SCENARIOS for mode in ("agent", "no_agent")}
    cases = {(row["scenario"], row["mode"]) for row in scenarios}
    if cases != expected or len(scenarios) != len(expected):
        raise ValueError("Incomplete agent benchmark. Finish python -m src.evaluate_agent first.")
    llm_rows = read_csv("llm_model_comparison.csv")
    comparisons = {(row["method"], row["prompt_variant"], row["temperature"]) for row in llm_rows}
    reference = {("Classical", "", ""), ("Hybrid", "definitions", "0.1")}
    reference.update(("LLM only", prompt, temp) for prompt in ("definitions", "direct") for temp in ("0.1", "0.6"))
    if comparisons != reference or len(llm_rows) != len(reference):
        raise ValueError("Incomplete LLM model comparison. Finish python -m src.evaluate_agent first.")


def main():
    verify_benchmark()
    (SUBMISSION / "results").mkdir(exist_ok=True)
    (SUBMISSION / "figures").mkdir(exist_ok=True)
    for filename in FILES:
        shutil.copy2(RESULTS / filename, SUBMISSION / "results" / filename)
    for filename in FIGURES:
        shutil.copy2(RESULTS / filename, SUBMISSION / "figures" / filename)
    data = numbers()
    render_article(data)
    (SUBMISSION / "results" / "slide_evidence.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    environment = {
        "python": sys.version.split()[0],
        "packages": {name: version(name) for name in ("gensim", "numpy", "pandas", "scikit-learn", "scipy", "streamlit")},
        "ollama_model": read_csv("agent_scenarios.csv")[0]["ollama_model"],
    }
    (SUBMISSION / "results" / "environment.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8"
    )
    print("Submission evidence and article draft ready")


if __name__ == "__main__":
    main()
