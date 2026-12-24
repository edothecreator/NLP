"""Streamlit entry point for Darija Sentiment Intelligence."""

from __future__ import annotations

import json
from time import perf_counter

import pandas as pd
import streamlit as st

from src.analytics import Analytics
from src.config import PROJECT_ROOT
from src.datasets import LABELS
from src.experiment import MODEL_PATH, OUTPUT, load_model
from src.opinion_agent import (
    OLLAMA_MODEL, OUT_OF_SCOPE_ANSWER, OllamaError, answer_question, classical_analysis, ollama_ready,
    prepare_batch, redact, retrieve, run_agent, scope_check,
)

SENTIMENTS = {"negative": "Négatif", "neutral": "Neutre", "positive": "Positif", "mixed": "Mitigé"}
PAGES = {
    "Analyser les avis": "analysis", "Agent et assistant": "agent",
    "Tableau de bord": "dashboard", "Résultats des modèles": "models",
}
FEATURE_LABELS = {
    "analysis": "Analyse", "agent": "Agent", "assistant": "Assistant",
    "dashboard": "Tableau de bord", "models": "Résultats des modèles",
}
EVENT_LABELS = {
    "page_view": "Page consultée", "analysis_submit": "Lot analysé", "agent_start": "Agent lancé",
    "agent_step": "Étape de l’agent", "agent_success": "Rapport produit", "agent_error": "Erreur de l’agent",
    "agent_rating": "Rapport évalué", "assistant_query": "Question posée",
    "report_download": "Rapport téléchargé", "prediction_correction": "Prédiction corrigée",
}
DEMO_REVIEWS = (
    "الخدمة زوينة والتوصيل كان سريع بزاف\n"
    "tawsil t2kher bzzaf w service client ma jawbch\n"
    "الثمن مزيان ولكن التغليف كان مخسر\n"
    "produit zwine, qualité mzyana bzzaf\n"
    "وصل الطلب نهار الاثنين\n"
    "التوصيل سريع و emballage مزيان"
)


@st.cache_resource
def cached_model(model_version):
    return load_model()


def sentiment_model():
    version = MODEL_PATH.stat().st_mtime_ns if MODEL_PATH.exists() else 0
    return cached_model(version)


def navigate(page):
    st.session_state.navigation = page


def clear_report():
    for key in ("agent_report", "assistant_response"):
        st.session_state.pop(key, None)


def create_analysis(db, product, text, mode):
    try:
        batch = prepare_batch(product, text.splitlines())
        with st.spinner("Classification et recherche des thèmes…"):
            result = classical_analysis(sentiment_model(), batch)
    except ValueError as exc:
        st.error(str(exc))
        return
    except FileNotFoundError:
        st.error("Modèle absent. Relancez le projet avec Lancer.cmd pour préparer les données.")
        return
    batch_id = db.create_batch(result["predictions"], mode=mode)
    st.session_state.analysis = {"batch": batch, "result": result, "id": batch_id, "mode": mode}
    st.session_state.corrections = {}
    clear_report()
    st.rerun()


def batch_form(db):
    left, right = st.columns([1.65, 1], gap="large")
    with left, st.container(border=True):
        st.subheader("Vos avis")
        with st.form("batch_form", border=False):
            product = st.text_input("Produit ou service", placeholder="Ex. Boutique en ligne", max_chars=80)
            text = st.text_area("Un avis par ligne", height=145,
                                placeholder="khdma zwina bzaf\nالتوصيل تأخر بزاف\nprix مناسب ولكن الخدمة خايبة")
            st.caption("1 à 30 avis · 400 caractères maximum par avis")
            mode = st.radio("Données", ["Usage réel", "Démonstration"], horizontal=True)
            consent = st.checkbox("Les avis sont fictifs ou anonymisés.")
            if st.form_submit_button("Analyser le lot", type="primary", width="stretch"):
                if consent:
                    create_analysis(db, product, text, "live" if mode == "Usage réel" else "demo")
                else:
                    st.warning("Confirmez que les avis sont anonymisés ou fictifs.")
    with right, st.container(border=True):
        st.caption("DÉMONSTRATION  /  6 AVIS")
        st.subheader("Service de livraison")
        st.write("Essayez le parcours complet avec des avis fictifs en darija, Arabizi et français.")
        if st.button("Analyser les 6 exemples", icon=":material/play_arrow:", width="stretch"):
            create_analysis(db, "Service de livraison fictif", DEMO_REVIEWS, "demo")
        st.divider()
        for text in DEMO_REVIEWS.splitlines()[:3]:
            st.text(text)
        st.caption("Les exemples restent séparés des données réelles.")


def show_analysis(db):
    st.title("Analyser les avis")
    current = st.session_state.get("analysis")
    if not current:
        st.write("Identifiez les sentiments et les thèmes, puis préparez un rapport d’opinion.")
        batch_form(db)
        return
    batch_header(current)
    show_predictions(db, current)


def batch_header(current):
    batch = current["batch"]
    left, right = st.columns([3, 1], vertical_alignment="center")
    left.text(batch["product"])
    left.caption(f"{len(batch['reviews'])} avis  ·  {mode_label(current['mode'])}  ·  "
                 f"{len(st.session_state.corrections)} correction(s)")
    if right.button("Nouveau lot", icon=":material/add:", width="stretch"):
        st.session_state.pop("analysis")
        clear_report()
        st.rerun()


def mode_label(mode):
    return "Démonstration" if mode == "demo" else "Usage réel"


def adjusted_labels(current):
    return {key: st.session_state.corrections.get(key, row["label"])
            for key, row in current["result"]["predictions"].items()}


def metrics(current):
    labels = list(adjusted_labels(current).values())
    for col, label in zip(st.columns(4), ("positive", "negative", "mixed", "neutral")):
        col.metric(SENTIMENTS[label], labels.count(label), border=True)


def show_predictions(db, current):
    result = current["result"]
    st.header("Sentiments du lot")
    metrics(current)
    st.button("Ouvrir le rapport et l’assistant", type="primary", on_click=navigate,
              args=("Agent et assistant",), icon=":material/arrow_forward:")
    adjusted = adjusted_labels(current)
    methods = {"plain": "SVM texte", "symbols": "SVM avec emoji", "rules": "Indices lexicaux"}
    scripts = {"Arabic": "Arabe", "Latin": "Latin", "Arabic + Latin": "Mixte"}
    records = [{
        "Avis": key, "Texte": current["batch"]["reviews"][key], "Sentiment": SENTIMENTS[adjusted[key]],
        "Alphabet": scripts.get(row["script"], "Autre"), "Prédiction": SENTIMENTS[row["label"]],
        "Méthode": methods.get(row.get("method"), "Classifieur"),
    } for key, row in result["predictions"].items()]
    st.dataframe(pd.DataFrame(records), hide_index=True, width="stretch")
    with st.expander("Corriger une prédiction"):
        comment = st.selectbox("Avis à corriger", list(adjusted), key="item_" + current["id"])
        st.text(current["batch"]["reviews"][comment])
        corrected = st.radio("Sentiment retenu", LABELS, index=LABELS.index(adjusted[comment]),
                             format_func=SENTIMENTS.get, horizontal=True, key=current["id"] + comment)
        if st.button("Enregistrer la correction"):
            if db.correct(current["id"], comment, corrected):
                if corrected == result["predictions"][comment]["label"]:
                    st.session_state.corrections.pop(comment, None)
                else:
                    st.session_state.corrections[comment] = corrected
                clear_report()
                st.session_state.saved = True
                st.rerun()
            st.info("Le sentiment est déjà enregistré.")
    if st.session_state.pop("saved", False):
        st.success("Correction enregistrée. Le prochain rapport utilisera ce sentiment.")
    show_themes(current)


def show_themes(current):
    st.subheader("Thèmes du lot")
    st.caption("Un avis peut aborder plusieurs sujets. Ouvrez un thème pour lire les avis associés.")
    labels = adjusted_labels(current)
    for row in current["result"]["themes"]:
        name = ", ".join(row["terms"][:3])
        with st.expander(f"{name}  ·  {row['count']} avis"):
            for key in row["comment_ids"]:
                st.text(f"{key} · {SENTIMENTS[labels[key]]}   {current['batch']['reviews'][key]}")


def show_agent(db):
    st.title("Agent et assistant")
    current = st.session_state.get("analysis")
    if not current:
        st.write("Ajoutez vos avis ou essayez l’exemple pour obtenir un rapport et interroger le lot.")
        batch_form(db)
        return
    batch, batch_id, mode = current["batch"], current["id"], current["mode"]
    batch_header(current)
    metrics(current)
    ready = ollama_ready()
    if not ready:
        st.warning("Ollama est hors ligne. La synthèse chiffrée et la recherche locale restent disponibles. "
                   "Lancez Lancer.cmd pour activer la rédaction par Qwen.")
        st.button("Vérifier la connexion")
    report_tab, question_tab, reviews_tab = st.tabs(["Rapport d’opinion", "Poser une question", "Avis et thèmes"])
    with reviews_tab:
        st.button("Voir et corriger les prédictions", on_click=navigate, args=("Analyser les avis",))
        show_themes(current)
    with question_tab:
        show_questions(db, current, ready)
    with report_tab:
        labels = adjusted_labels(current)
        st.subheader("Synthèse du lot")
        st.caption("Décompte automatique par thème, corrections comprises.")
        st.dataframe(pd.DataFrame([
            {"Thème": ", ".join(row["terms"][:3]),
             **{SENTIMENTS[label]: sum(labels[k] == label for k in row["comment_ids"])
                for label in ("positive", "negative", "mixed", "neutral")},
             "Avis": ", ".join(row["comment_ids"])}
            for row in current["result"]["themes"]
        ]), hide_index=True, width="stretch")
        if ready:
            st.caption(f"Ollama connecté · {OLLAMA_MODEL} · Le rapport peut prendre une minute.")
        if st.button("Lancer l’agent Ollama", type="primary", disabled=not ready, icon=":material/auto_awesome:"):
            db.event("agent_start", "agent", mode=mode, batch_id=batch_id)
            started = perf_counter()
            st.session_state.pop("agent_report", None)
            with st.status("Planification du rapport…", expanded=True) as progress:
                def record(step, status, time_ms):
                    db.event("agent_step", "agent", mode=mode, batch_id=batch_id, step=step,
                             status=status, value=time_ms)
                    if status == "success":
                        st.write({"classify_sentiments": "Sentiments classés",
                                  "group_themes": "Thèmes regroupés",
                                  "verification": "Références vérifiées"}.get(step, step))
                try:
                    output = run_agent(sentiment_model(), batch, record=record,
                                       corrections=st.session_state.corrections)
                except (OllamaError, FileNotFoundError) as exc:
                    db.event("agent_error", "agent", mode=mode, batch_id=batch_id)
                    progress.update(label="Rapport indisponible", state="error")
                    st.error(str(exc))
                else:
                    st.session_state.agent_report = output
                    db.event("agent_success", "agent", mode=mode, batch_id=batch_id, value=perf_counter() - started)
                    progress.update(label="Rapport prêt", state="complete", expanded=False)
        if output := st.session_state.get("agent_report"):
            show_report(db, output, batch_id, mode)


def show_questions(db, current, ready):
    batch = current["batch"]
    with st.form("assistant"):
        question = st.text_input("Question sur le lot", placeholder="Que disent les avis sur le prix ?",
                                 max_chars=300, key="question_" + current["id"])
        ask = st.form_submit_button("Chercher dans le lot", type="primary")
    if ask:
        db.event("assistant_query", "assistant", mode=current["mode"], batch_id=current["id"])
        st.session_state.pop("assistant_response", None)
        if not question.strip():
            st.warning("Saisissez une question.")
            return
        if category := scope_check(redact(question)):
            response = {"answer": OUT_OF_SCOPE_ANSWER, "evidence": [], "refused": "rule", "category": category}
        else:
            matches = retrieve(batch, redact(question))
            response = {"answer": "Aucun avis pertinent trouvé.", "evidence": []}
            if matches:
                response = {"answer": "Avis trouvés dans le lot", "evidence": list(matches)}
                if ready:
                    with st.spinner("Lecture des avis correspondants…"):
                        try:
                            generated = answer_question(batch, question)
                            # A refusal from the answer checks replaces the raw matches.
                            if generated.get("refused") or generated["evidence"]:
                                response = generated
                        except OllamaError:
                            st.info("La génération a échoué. Voici les avis correspondants.")
        st.session_state.assistant_response = response
    if response := st.session_state.get("assistant_response"):
        st.text(response["answer"])
        render_evidence(batch, response["evidence"], expanded=True)


def render_evidence(batch, keys, expanded=False):
    if keys:
        with st.expander("Voir les avis cités", expanded=expanded):
            for key in dict.fromkeys(keys):
                st.text(f"{key}  {batch['reviews'][key]}")


def show_report(db, output, batch_id, mode):
    report = output["report"]
    st.text(report["summary"])
    if report.get("french_source") == "template":
        st.caption("Rapport rédigé automatiquement à partir des outils : le modèle n’a pas produit un texte en français.")
    for warning in report.get("warnings", []):
        st.warning(warning)
    evidence = []
    for finding in report["findings"]:
        st.text(f"{finding['observation']}  [{', '.join(finding['evidence'])}]")
        evidence.extend(finding["evidence"])
    if report.get("recommendation"):
        st.markdown("**Suggestion**")
        st.text(report["recommendation"])
    render_evidence(st.session_state.analysis["batch"], evidence)
    with st.expander("Journal des appels d’outils"):
        st.dataframe(pd.DataFrame(output["trace"]), hide_index=True, width="stretch")
    st.download_button(
        "Télécharger le rapport", json.dumps(output, ensure_ascii=False, indent=2),
        file_name="rapport-opinion.json", mime="application/json",
        on_click=lambda: db.event("report_download", "agent", mode=mode, batch_id=batch_id),
    )
    rating = st.radio("Utilité du rapport", [1, 2, 3, 4, 5], index=4, horizontal=True)
    if st.button("Envoyer l’évaluation"):
        db.event("agent_rating", "agent", mode=mode, batch_id=batch_id, value=rating)
        st.success("Évaluation enregistrée.")


def show_dashboard(db):
    st.title("Tableau de bord")
    st.write("Consultez l’utilisation de l’application et les corrections faites sur les avis soumis.")
    dataset, period = st.columns(2)
    default = st.session_state.get("analysis", {}).get("mode", "live")
    mode = dataset.selectbox("Données d’usage", ["Usage réel", "Démonstration"], index=int(default == "demo"))
    days = period.selectbox("Période", [7, 30, 90], index=1, format_func=lambda n: f"{n} derniers jours")
    dashboard = db.dashboard("demo" if mode == "Démonstration" else "live", days)
    a, b, c, d = st.columns(4)
    a.metric("Lots analysés", dashboard["batches"])
    b.metric("Avis soumis", dashboard["predictions"])
    c.metric("Taux de correction", f"{dashboard['correction_rate']:.1%}",
             help="Prédictions actuellement corrigées / avis soumis pendant la période.")
    d.metric("Note moyenne des rapports",
             f"{dashboard['average_rating']:.1f} / 5" if dashboard["ratings"] else "—",
             help=f"Moyenne des {dashboard['ratings']} évaluation(s) envoyées pendant la période.")
    st.subheader("Répartition des opinions soumises")
    if dashboard["distribution"]:
        frame = pd.DataFrame(dashboard["distribution"])
        frame["sentiment"] = frame["sentiment"].map(SENTIMENTS)
        st.bar_chart(frame, x="sentiment", y="count", x_label="Sentiment retenu", y_label="Avis", color="#146D5B")
    else:
        st.info("Aucun avis enregistré pour cette période.")
    st.subheader("Utilisation des fonctionnalités")
    if dashboard["usage"]:
        usage = pd.DataFrame(dashboard["usage"])
        usage["feature"] = usage["feature"].map(FEATURE_LABELS)
        usage["name"] = usage["name"].map(EVENT_LABELS)
        st.dataframe(usage.rename(columns={
            "feature": "Fonctionnalité", "name": "Événement", "count": "Occurrences",
        }), hide_index=True, width="stretch")
    with st.expander("Journal des événements"):
        st.dataframe(pd.DataFrame(dashboard["recent"]), hide_index=True, width="stretch")


def show_models():
    st.title("Résultats des modèles")
    st.write("Évaluation sur le corpus annoté des expériences. Les événements d’usage figurent dans le tableau de bord.")
    archive = PROJECT_ROOT / "submission"
    results = OUTPUT if (OUTPUT / "experiment.json").is_file() else archive / "results"
    figures = OUTPUT if results == OUTPUT else archive / "figures"
    if results != OUTPUT:
        st.caption("Résultats de la soutenance. Lancez Lancer.cmd pour entraîner votre modèle local.")
    study = json.loads((results / "experiment.json").read_text(encoding="utf-8"))
    st.subheader("Classification et représentations")
    st.text(study["selected"])
    first, second, third = st.columns(3)
    first.metric("Avis de test", study["test"], border=True)
    second.metric("Exactitude", f"{study['test_metrics']['accuracy']:.1%}", border=True)
    third.metric("F1 macro", f"{study['test_metrics']['f1_macro']:.3f}", border=True)
    if "without_emoji" in study:
        st.info(f"Sur les mêmes avis sans emoji, l’exactitude passe à {study['without_emoji']['accuracy']:.1%}. "
                "Les avis mitigés sont rares. Vérifiez les prédictions avant diffusion.")
    st.dataframe(pd.read_csv(results / "model_comparison.csv").round(3), hide_index=True, width="stretch")
    st.image(str(figures / "selected_confusion_matrix.png"), width=520)
    st.subheader("Performance selon l’alphabet et la source")
    st.dataframe(pd.read_csv(results / "performance_by_group.csv").round(3), hide_index=True, width="stretch")
    cluster_comparison = results / "cluster_comparison.csv"
    if cluster_comparison.is_file():
        st.subheader("Regroupement thématique")
        st.dataframe(pd.read_csv(cluster_comparison).round(3), hide_index=True, width="stretch")
        st.image(str(figures / "theme_clusters.png"))
    def benchmark_file(filename):
        return OUTPUT / filename if (OUTPUT / filename).is_file() else archive / "results" / filename

    benchmark = benchmark_file("llm_model_comparison.csv")
    if benchmark.is_file():
        st.subheader("Classique, LLM et hybride sur le même sous-échantillon")
        if benchmark.parent != OUTPUT:
            st.caption("Comparaison archivée du Groupe 8")
        st.dataframe(pd.read_csv(benchmark).round(3), hide_index=True, width="stretch")
    summary = benchmark_file("agent_summary.csv")
    if summary.is_file():
        st.subheader("Agent sur dix scénarios fictifs")
        if summary.parent != OUTPUT:
            st.caption("Évaluation archivée du Groupe 8")
        st.caption("La réussite technique mesure les références, la couverture et les appels d’outils. "
                   "La colonne label_accuracy mesure les sentiments corrects.")
        st.dataframe(pd.read_csv(summary).round(3), hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="Darija Sentiment Intelligence", layout="wide", page_icon=":material/forum:")
    st.html("""<style>
        .block-container {max-width: 1190px; padding-top: 3.6rem; padding-bottom: 3rem}
        [data-testid="stHeader"] {background: transparent}
        [data-testid="stSidebar"] {background: #e5f0eb}
        [data-testid="stSidebar"] [role="radiogroup"] {gap: .4rem}
        [data-testid="stSidebar"] [role="radiogroup"] label {
            margin: 0; border-radius: 10px; padding: .68rem .75rem; width: 100%}
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background: #fff}
        [data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stExpander"] {border-radius: 14px}
        [data-testid="stMetric"], [data-testid="stVerticalBlock"][class*="st-emotion-cache-"]:has(> div > div > div > [data-testid="stForm"]) {background: #fff}
        h1 {font-size: clamp(1.8rem, 3vw, 2.45rem); letter-spacing: -.03em}
        button[kind="primary"],button[kind="secondary"] {border-radius: 10px}
        [data-testid="stText"] {white-space: pre-wrap; unicode-bidi: plaintext; overflow-wrap: anywhere}
        </style>""")
    with st.sidebar:
        st.caption("GROUPE 08   /   FST MARRAKECH")
        st.header("Darija Sentiment Intelligence")
        st.divider()
        page = st.radio("Navigation", list(PAGES), key="navigation", label_visibility="collapsed")
        st.divider()
        if current := st.session_state.get("analysis"):
            st.caption("LOT ACTIF")
            st.text(current["batch"]["product"])
            st.caption(f"{len(current['batch']['reviews'])} avis · {mode_label(current['mode'])}")
        st.caption("Les textes du lot restent dans la session. Actualiser la page ouvre une nouvelle session.")
    db = Analytics()
    if st.session_state.get("page") != page:
        mode = st.session_state.get("analysis", {}).get("mode", "live")
        db.event("page_view", PAGES[page], mode=mode)
        st.session_state.page = page
    sections = {
        "analysis": lambda: show_analysis(db),
        "agent": lambda: show_agent(db),
        "dashboard": lambda: show_dashboard(db),
        "models": show_models,
    }
    sections[PAGES[page]]()


if __name__ == "__main__":
    main()
