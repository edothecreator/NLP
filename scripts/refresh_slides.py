"""Refresh the numbers and figures of the existing defense deck with python-pptx.

This is the fallback when the Codex presentation runtime needed by scripts/build_slides.mjs
(@oai/artifact-tool) is missing. It opens submission/Soutenance_Groupe_8.pptx, recomputes from
submission/results/slide_evidence.json the strings build_slides.mjs computes (same fr-FR formats),
writes them into the same shapes keeping the first run's formatting, and replaces the confusion
matrix and cluster pictures with the current submission/figures files. It adds no slides or content.
"""
from __future__ import annotations
import json
from copy import deepcopy
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = ROOT / "submission"
DECK = SUBMISSION / "Soutenance_Groupe_8.pptx"
EMU = 9525  # EMU per pixel of the 1280 x 720 layout used by build_slides.mjs
# Picture boxes passed to picture() in build_slides.mjs (left, top, width, height in pixels).
PICTURES = {3: ("selected_confusion_matrix.png", (545, 180, 650, 482)),
            4: ("theme_clusters.png", (75, 207, 1130, 410))}
# Slide 7 demo KPIs, laid out in four columns as in build_slides.mjs.
RATING = "Note moyenne"
KPIS = ("Lots analysés", "Avis soumis", "Taux de correction", RATING)
KPI_LABELS = {RATING: "Note moyenne sur 5"}
KPI_STEP, KPI_WIDTH = 290, 260


def count(value):
    return f"{int(value):,}".replace(",", "\u202f")


def percent(value):
    return f"{float(value) * 100:.1f}".replace(".", ",") + "\u00a0%"


def decimal(value):
    return f"{float(value):.3f}".replace(".", ",")


def texts(evidence, model):
    study = evidence["study"]
    agent = next(row for row in evidence["agents"] if row["mode"] == "agent")
    baseline = next(row for row in evidence["agents"] if row["mode"] == "no_agent")
    llm = evidence["llm"]
    rows = [
        next(row for row in llm if row["method"] == "Classical"),
        next(row for row in llm if row["method"] == "LLM only" and row["prompt_variant"] == "definitions"
             and row["temperature"] == "0.1"),
        next(row for row in llm if row["method"] == "Hybrid"),
    ]
    dashboard, clusters = evidence["dashboard"], evidence["clusters"]
    return {
        2: {"Subtitle": [f"{count(study['train'] + study['validation'] + study['test'])} avis après nettoyage et déduplication"]},
        3: {
            "Subtitle": [f"{study['selected']} sur {count(study['test'])} avis de test"],
            "Accuracy": [percent(evidence["selected"]["accuracy"])],
            "Accuracy description": [f"Exactitude · sans emoji {percent(study['without_emoji']['accuracy'])}"],
            "F1 macro": [decimal(evidence["selected"]["f1_macro"])],
            "F1 description": [f"F1 macro. {evidence['mixed_correct']}/{evidence['mixed_total']} avis mitigés reconnus."],
        },
        4: {"Subtitle": [f"Silhouette à k = {clusters[0]['k']}   K-means {decimal(clusters[0]['silhouette'])}   "
                         f"CAH {decimal(clusters[1]['silhouette'])}"]},
        5: {
            "Subtitle": [f"{model} sur Ollama et deux outils de projet"],
            "Scénarios fictifs": [f"Réussite structurelle sur 10 cas par mode. Agent {percent(agent['task_success'])}. "
                                  f"Réponse directe {percent(baseline['task_success'])}."],
            "Label accuracy": [f"Étiquettes correctes sur les avis fictifs. Agent {percent(agent['label_accuracy'])}. "
                               f"Réponse directe {percent(baseline['label_accuracy'])}."],
        },
        6: {
            "Subtitle": [f"F1 macro sur {llm[0]['n']} avis de test échantillonnés par alphabet et sentiment"],
            "Macro F1": [decimal(row["f1_macro"]) for row in rows],
        },
        7: {
            "Lots analysés": [count(dashboard["batches"])],
            "Avis soumis": [count(dashboard["predictions"])],
            "Taux de correction": [percent(dashboard["correction_rate"])],
            RATING: [rating(dashboard)],
        },
    }


def rating(dashboard):
    if not dashboard["ratings"]:
        return "—"
    return f"{float(dashboard['average_rating']):.1f}".replace(".", ",")


def dashboard_layout(slide):
    """Lay slide 7 out as four demo KPIs, adding the average rating pair once (idempotent)."""
    shapes = list(slide.shapes)
    if not any(shape.name == RATING for shape in shapes):
        value = next(index for index, shape in enumerate(shapes) if shape.name == "Taux de correction")
        next_id = max(shape.shape_id for shape in shapes) + 1
        anchor = shapes[value + 1]._element
        for offset, source in enumerate(shapes[value:value + 2]):
            copy = deepcopy(source._element)
            properties = copy.nvSpPr.cNvPr
            properties.set("id", str(next_id + offset))
            if offset == 0:
                properties.set("name", RATING)
            for extension in properties.findall(qn("a:extLst")):
                properties.remove(extension)
            anchor.addnext(copy)
            anchor = copy
        shapes = list(slide.shapes)
    values = [shape for shape in shapes if shape.name in KPIS]
    for index, shape in enumerate(values):
        description = shapes[shapes.index(shape) + 1]
        for box in (shape, description):
            box.left, box.width = (75 + index * KPI_STEP) * EMU, KPI_WIDTH * EMU
        set_text(description, KPI_LABELS.get(shape.name, shape.name))


def set_text(shape, value):
    paragraph = shape.text_frame.paragraphs[0]
    runs = paragraph.runs
    runs[0].text = value
    for run in runs[1:]:
        run._r.getparent().remove(run._r)
    for extra in shape.text_frame.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)


def targets(slide, name):
    shapes = list(slide.shapes)
    if name == "Scénarios fictifs":
        # The description box that follows the "Scénarios fictifs" heading.
        heading = next(index for index, shape in enumerate(shapes) if shape.has_text_frame
                       and shape.name == "Panel heading" and shape.text_frame.text == name)
        return [shapes[heading + 1]]
    return [shape for shape in shapes if shape.name == name and shape.has_text_frame]


def replace_picture(slide, filename, box):
    old = next(shape for shape in slide.shapes if shape.shape_type == 13)
    path = SUBMISSION / "figures" / filename
    with Image.open(path) as image:
        width, height = image.size
    left, top, box_width, box_height = box
    scale = min(box_width / width, box_height / height)
    fitted_width, fitted_height = width * scale, height * scale
    new = slide.shapes.add_picture(
        str(path), round((left + (box_width - fitted_width) / 2) * EMU),
        round((top + (box_height - fitted_height) / 2) * EMU),
        round(fitted_width * EMU), round(fitted_height * EMU),
    )
    new._element.nvPicPr.cNvPr.set("descr", old._element.nvPicPr.cNvPr.get("descr", ""))
    old._element.addprevious(new._element)
    old._element.getparent().remove(old._element)


def main():
    evidence = json.loads((SUBMISSION / "results" / "slide_evidence.json").read_text(encoding="utf-8"))
    model = json.loads((SUBMISSION / "results" / "environment.json").read_text(encoding="utf-8"))["ollama_model"]
    deck = Presentation(DECK)
    slides = list(deck.slides)
    dashboard_layout(slides[6])
    for number, values in texts(evidence, model).items():
        for name, strings in values.items():
            shapes = targets(slides[number - 1], name)
            if len(shapes) != len(strings):
                raise ValueError(f"Slide {number}: expected {len(strings)} shape(s) named {name!r}, found {len(shapes)}.")
            for shape, value in zip(shapes, strings):
                set_text(shape, value)
    for number, (filename, box) in PICTURES.items():
        replace_picture(slides[number - 1], filename, box)
    deck.save(DECK)
    print(f"Refreshed {DECK.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
