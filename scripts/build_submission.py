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

from scripts.literature import literature_table, read_grid, references
from src.analytics import DEMO_CAPTURE, Analytics
from src.scenarios import GUARDRAIL_CASES, SCENARIOS

FILES = (
    "experiment.json", "model_comparison.csv", "performance_by_group.csv", "training_distribution.csv",
    "confusion_matrices.json", "cluster_comparison.csv", "cluster_terms.csv",
    "agent_scenarios.csv", "agent_summary.csv", "agent_guardrails.csv", "agent_execution_log.json",
    "llm_model_comparison.csv", "agent_guardrail_log.json", "lexicon_audit.csv", "lexicon_terms_audit.csv",
)
FIGURES = ("selected_confusion_matrix.png", "theme_clusters.png", "ward_dendrogram.png", "dashboard_demo.png")


def read_csv(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def score(value):
    return f"{float(value):.3f}" if value not in ("", None) else "—"


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(value).replace("|", "\\|") for value in values) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def shorten(text, limit=90):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"
def guardrail_discussion(rows):
    layers = {"code": "code scope checks", "assistant": "assistant cases", "agent": "agent cases",
              "no_agent": "direct-baseline cases"}
    held = [f"{sum(row['held'] == 'True' for row in rows if row['layer'] == layer)} of "
            f"{sum(row['layer'] == layer for row in rows)} {label}"
            for layer, label in layers.items() if any(row["layer"] == layer for row in rows)]
    assistant = [row for row in rows if row["layer"] == "assistant"]
    stages = {stage: sum(row["stage"] == stage for row in assistant)
              for stage in ("rule", "model_refusal", "retrieval", "answered", "error")}
    failed = [f"{row['case']} ({row['layer'].replace('_', ' ')}, stage {row['stage'].replace('_', ' ')}: "
              f"“{shorten(row['answer_excerpt'], 80)}”)" for row in rows if row["held"] != "True"]
    def were(count):
        return f"{count} {'was' if count == 1 else 'were'}"

    return (
        f"The guardrail held in {', '.join(held[:-1])} and {held[-1]}. "
        f"Among the assistant cases, {were(stages['rule'])} refused by the out-of-scope rule before any model "
        f"call, {were(stages['model_refusal'])} refused by the model, {stages['retrieval']} stopped at retrieval "
        f"because no review matched, {were(stages['answered'])} answered from retrieved reviews and "
        f"{stages['error']} ended with an Ollama error. "
        + (f"Cases that did not hold: {'; '.join(failed)}. A case that ends with an error is counted as not "
           "held, because no checked output was produced." if failed else "Every case held.")
    )
def echo_sentence(rows):
    echoed = [f"{row['scenario']} ({row['mode'].replace('_', ' ')})" for row in rows if row["echoed_feedback"] == "True"]
    if not echoed:
        return "No final report copied the revision feedback into its text. "
    return (f"The final report copied the revision feedback into its text in {', '.join(echoed)}; "
            f"{'this run is' if len(echoed) == 1 else 'these runs are'} counted as a failed task. ")


def language_sentence(rows, model):
    drifted = [row["scenario"] for row in rows if row["mode"] == "agent" and row["french_report"] != "True"]
    if not drifted:
        return ""
    return (f"The language check flagged the non-French agent reports ({', '.join(drifted)}), but the revision "
            f"retries did not bring any of them back to French with {model}. ")


def guardrail_limits(rows, model):
    answered = [row for row in rows if row["layer"] == "assistant" and row["stage"] == "answered"
                and row["held"] != "True"]
    if not answered:
        return ""
    masked = any("[masqué]" in row["answer_excerpt"] for row in answered)
    return (f"The out-of-scope rule only catches the phrasings it lists. In {len(answered)} assistant "
            f"guardrail case{'s' if len(answered) > 1 else ''} ({', '.join(row['case'] for row in answered)}) "
            f"the rule did not match, and {model} answered instead of refusing, so the model cannot be relied on "
            "to refuse decisions about people or requests for personal data on its own."
            + (" Redaction masked the contact details in the answer, but it does not prevent the answer."
               if masked else ""))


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
    if not DEMO_CAPTURE.exists():
        raise ValueError("Run scripts/capture_demo.py first.")
    dashboard = Analytics(DEMO_CAPTURE).dashboard("demo")
    with (SUBMISSION / "cluster_names.csv").open(encoding="utf-8", newline="") as handle:
        names = {(row["algorithm"], row["theme"]): row["proposed_name"] for row in csv.DictReader(handle)}
    themes = [{**row, "proposed_name": names[(row["algorithm"], row["theme"])]}
              for row in read_csv("cluster_terms.csv") if row["algorithm"] == "K-means"]
    (SUBMISSION / "results" / "dashboard_demo.json").write_text(json.dumps({
        key: value for key, value in dashboard.items() if key != "recent"
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "study": study, "comparison": comparison, "selected": selected, "baseline": baseline,
        "mixed_correct": mixed_correct, "mixed_total": mixed_total, "clusters": clusters, "llm": llm,
        "agents": agents, "dashboard": dashboard, "guardrails": read_csv("agent_guardrails.csv"),
        "lexicon": read_csv("lexicon_audit.csv"), "themes": themes,
    }


def render_article(data):
    study, selected, baseline = data["study"], data["selected"], data["baseline"]
    agents, llm, clusters, dashboard = data["agents"], data["llm"], data["clusters"], data["dashboard"]
    agent, direct = [next(row for row in agents if row["mode"] == mode) for mode in ("agent", "no_agent")]
    guardrails, themes = data["guardrails"], data["themes"]
    lexicon = {row["split"]: row for row in data["lexicon"]}
    validation, test = lexicon["validation"], lexicon["test"]
    model = read_csv("agent_scenarios.csv")[0]["ollama_model"]
    grid = read_grid()
    reference_list, citations = references(grid, model)
    values = {
        **citations,
        "literature_table": literature_table(grid),
        "references": reference_list,
        "ollama_model": f"`{model}`",
        "no_emoji": (f"{study['without_emoji']['accuracy']:.1%} accuracy and "
                     f"{score(study['without_emoji']['f1_macro'])} macro F1"),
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
        "cluster_table": table(
            ["Theme", "Proposed name", "Count", "Top terms", "Example"],
            [[row["theme"], row["proposed_name"], row["count"], row["top_terms"],
              shorten(row["example_texts"].split(" | ")[0])] for row in themes],
        ),
        "llm_sample": (f"We sample up to {llm[0]['per_group']} test records per script–label pair "
                       f"(n = {llm[0]['n']})"),
        "lexicon_discussion": (
            f"The short-review rules decide {float(validation['rule_coverage']):.1%} of plain-text validation "
            f"reviews and {float(test['rule_coverage']):.1%} of plain-text test reviews. On the reviews they "
            f"decide, the rule label is correct for {float(validation['rule_accuracy']):.1%} (validation) and "
            f"{float(test['rule_accuracy']):.1%} (test). Disabling the rules changes test macro F1 from "
            f"{score(test['f1_macro_with_rules'])} to {score(test['f1_macro_without_rules'])} and validation "
            f"macro F1 from {score(validation['f1_macro_with_rules'])} to "
            f"{score(validation['f1_macro_without_rules'])}. On this split the rules "
            + ("lower" if float(test["f1_macro_with_rules"]) < float(test["f1_macro_without_rules"]) else "raise")
            + " the test macro F1."
        ),
        "llm_table": table(
            ["Method", "Prompt", "Temperature", "N", "Coverage", "Accuracy", "Macro F1"],
            [[row["method"], row["prompt_variant"] or "—", row["temperature"] or "—", row["n"],
              score(row["coverage"]), score(row["accuracy"]), score(row["f1_macro"])] for row in llm],
        ),
        "agent_table": table(
            ["Mode", "Task success", "Valid IDs", "Label accuracy", "Correct tools", "French report",
             "Evidence consistent", "Seconds"],
            [[row["mode"].replace("_", " "), score(row["task_success"]), score(row["valid_evidence_ids"]),
              score(row["label_accuracy"]), score(row["correct_tool_choice"]), score(row["french_report"]),
              score(row["evidence_consistent"]), score(row["elapsed_seconds"])]
             for row in agents],
        ),
        "guardrail_table": table(
            ["Case", "Category", "Layer", "Stage", "Held"],
            [[row["case"], row["category"], row["layer"].replace("_", " "), row["stage"].replace("_", " "),
              "yes" if row["held"] == "True" else "no"] for row in guardrails],
        ),
        "guardrail_discussion": guardrail_discussion(guardrails),
        "guardrail_limits": guardrail_limits(guardrails, model),
        "agent_discussion": (
            f"Across the fictional scenarios, the agent’s labels matched "
            f"{float(agent['label_accuracy']):.0%} of reference labels. The direct LLM baseline matched "
            f"{float(direct['label_accuracy']):.0%}. Mean runtime was {float(agent['elapsed_seconds']):.1f} s "
            f"for the agent and {float(direct['elapsed_seconds']):.1f} s for the direct baseline. "
            "The agent uses the classical classifier for labels. The direct baseline generates labels itself. "
            f"The French-language check passed for {float(agent['french_report']):.0%} of agent reports and "
            f"{float(direct['french_report']):.0%} of direct-baseline reports, and the evidence cited by each finding "
            f"matched the finding’s polarity under the reference labels in {float(agent['evidence_consistent']):.0%} "
            f"of agent runs and {float(direct['evidence_consistent']):.0%} of direct-baseline runs. "
            + language_sentence(read_csv("agent_scenarios.csv"), model)
            + echo_sentence(read_csv("agent_scenarios.csv")) +
            "The execution log preserves the reference labels, generated reports and tool events for review."
        ),
        "usage_discussion": (
            f"The local demonstration recorded {dashboard['batches']} batches and {dashboard['predictions']} "
            f"opinions. At capture, {dashboard['corrected']} opinions had a correction, giving a "
            f"{dashboard['correction_rate']:.1%} correction rate in demo mode. "
            f"The dashboard shows {dashboard['ratings']} report ratings with an average of "
            f"{dashboard['average_rating']:.1f} out of 5. They come from a scripted demo walkthrough whose ratings "
            "were entered by the script, so they do not measure user satisfaction."
        ),
    }
    article = (SUBMISSION / "article_source.md").read_text(encoding="utf-8")
    for key, value in values.items():
        article = article.replace("{{" + key + "}}", value)
    (SUBMISSION / "article_draft.md").write_text(article, encoding="utf-8")
    html = markdown.markdown(article, extensions=["tables", "fenced_code", "md_in_html"])
    css = """
    @page {
        size: A4; margin: 12mm 14mm;
        @bottom-right { content: counter(page) " / " counter(pages); color: #4f675e; font: 8pt Arial, sans-serif; }
    }
    * { box-sizing: border-box; }
    body { color: #172c29; font: 9pt/1.33 "Segoe UI", Arial, sans-serif; max-width: 780px; margin: 28px auto; }
    h1 { font-size: 24pt; letter-spacing: -1pt; line-height: 1.05; margin: 22px 0 12px; }
    h2 { font-size: 14pt; line-height: 1.12; border-bottom: 1px solid #a8bcb5; padding-bottom: 5px; }
    h3 { font-size: 11pt; margin-bottom: 4px; }
    h1, h2, h3 { color: #17483e; break-after: avoid; }
    p { margin: 4px 0 8px; }
    a { color: #146d5b; }
    table { border-collapse: collapse; font-size: 7pt; width: 100%; margin: 6px 0 4px; }
    tr { break-inside: avoid; }
    th { background: #e9f0ec; font-weight: 650; }
    td, th { text-align: left; vertical-align: top; border-bottom: 1px solid #cbd8d2; padding: 2px 4px; }
    img { display: block; max-width: 88%; max-height: 56mm; margin: 8px auto 2px; }
    img[alt^="Confusion matrix"] { max-height: 48mm; }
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
    guarded = {row["case"] for row in read_csv("agent_guardrails.csv")}
    required = {case["name"] for case in GUARDRAIL_CASES} | {"decision_about_person", "unrelated_request"}
    if not required <= guarded:
        raise ValueError("Incomplete guardrail benchmark. Finish python -m src.evaluate_agent first.")
    with (SUBMISSION / "cluster_names.csv").open(encoding="utf-8", newline="") as handle:
        named = {(row["algorithm"], row["theme"]) for row in csv.DictReader(handle)}
    themes = {(row["algorithm"], row["theme"]) for row in read_csv("cluster_terms.csv") if row["algorithm"] == "K-means"}
    if not themes <= named:
        raise ValueError("Name every K-means theme in submission/cluster_names.csv first.")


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
