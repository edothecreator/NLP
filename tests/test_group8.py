"""Regression checks for the Group 8 privacy, tool and analytics contracts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.analytics import Analytics
from src.datasets import script_of
from src.opinion_agent import (
    ScopeError, answer_question, check_answer, echoes_feedback, french_fields, looks_french, out_of_scope, parse_json,
    prepare_batch, retrieve, run_agent, scope_check, structured, template_report,
)
from src.preprocessing import preprocess
from src.review_language import review_signal
from src.review_model import classify, fit_review_model
from src.themes import cluster_batch


class Group8Tests(unittest.TestCase):
    def test_review_signals(self):
        for text, expected in [
            ("khadma machi zwina", "negative"), ("خدمة ماشي خايبة", "positive"),
            ("livraison rapide mais prix غالي", "mixed"), ("جودة ممتازة", "positive"),
            ("وصل الطلب اليوم", "neutral"), ("ma 3jbnich", "negative"),
            ("khdma dialkom na9ssa nzaf", "negative"),
            ("khdma na9sssa mais taman mzyan", "mixed"),
            ("mot inconnu", None),
        ]:
            with self.subTest(review=text):
                self.assertEqual(review_signal(text), expected)

    def test_named_topics_and_unknown_reviews_share_the_batch(self):
        for texts in [["khadma"], ["القهوة زوينة", "مزيان", "taman ghali"],
                      ["wifi lent", "مزيان", "مزيان", "service top"], ["wa3r", "zwin", "horrible", "extra"]]:
            self.assertEqual({key for row in cluster_batch(texts) for key in row["comment_ids"]},
                             {f"C{i+1}" for i in range(len(texts))})

    def test_cross_script_retrieval(self):
        batch = prepare_batch("Magasin", ["الثمن غالي", "tawsil bti2", "taman mzyan"])
        self.assertEqual(set(retrieve(batch, "Que disent les avis sur le prix ?")), {"C1", "C3"})
        self.assertEqual(set(retrieve(batch, "livraison")), {"C2"})

    def test_corrected_label_reaches_synthesis(self):
        batch = prepare_batch("Produit", ["منتوج زوين"])
        def reply(messages, **kwargs):
            if "tools" in kwargs:
                return {"tool_calls": [{"function": {"name": tool}} for tool in
                                       ["classify_sentiments", "group_themes"]]}
            self.assertEqual(json.loads(messages[-1]["content"])["sentiments"], {"C1": "mixed"})
            return {"content": json.dumps({"summary": "Résumé", "findings": [
                {"observation": "Avis mitigé", "evidence": ["C1"]}]})}
        with patch("src.opinion_agent.predict", return_value=[{"label": "positive"}]):
            result = run_agent(None, batch, call=reply, corrections={"C1": "mixed"})
        self.assertEqual(result["distribution"], {"mixed": 1})

    def test_dual_script_and_negation(self):
        text = "MACHI zwin الخدمة، mais qualité mzyana 7it جديدة"
        self.assertEqual(script_of(text), "Arabic + Latin")
        self.assertTrue({"machi", "qualité", "7it"}.issubset(preprocess(text)["tokens"]))

    def test_scope_and_redaction(self):
        with self.assertRaises(ScopeError):
            prepare_batch("Livraison", ["tawsil zwine"], scope="people")
        batch = prepare_batch("Livraison", ["tawsil zwine @person person@example.com +212600000000"])
        self.assertEqual(batch["reviews"]["C1"].count("[masqué]"), 3)

    def test_corrections_are_idempotent_and_demo_isolated(self):
        with tempfile.TemporaryDirectory() as directory:
            analytics = Analytics(Path(directory) / "test.sqlite3")
            batch = analytics.create_batch({"C1": {"label": "positive"}, "C2": {"label": "neutral"}}, mode="demo")
            self.assertTrue(analytics.correct(batch, "C1", "negative"))
            self.assertFalse(analytics.correct(batch, "C1", "negative"))
            self.assertEqual(analytics.dashboard("live")["predictions"], 0)
            self.assertEqual(analytics.dashboard("demo")["correction_rate"], 0.5)
            self.assertTrue(analytics.correct(batch, "C1", "positive"))
            self.assertEqual(analytics.dashboard("demo")["correction_rate"], 0)

    def test_dashboard_average_rating_is_mode_isolated(self):
        with tempfile.TemporaryDirectory() as directory:
            analytics = Analytics(Path(directory) / "test.sqlite3")
            for value in (4, 2):
                analytics.event("agent_rating", "agent", mode="demo", value=value)
            demo, live = analytics.dashboard("demo"), analytics.dashboard("live")
            self.assertEqual((demo["ratings"], demo["average_rating"]), (2, 3.0))
            self.assertEqual((live["ratings"], live["average_rating"]), (0, None))

    def test_classify_without_rules_never_uses_the_lexicon(self):
        train = pd.DataFrame({
            "text": ["khdma mzyana bzaf", "service mzyan bzaf", "khdma khayba bzaf", "service khayb bzaf",
                     "wsel lcolis lyoum", "wsel service lyoum", "khdma mzyana walakin khayba",
                     "service mzyan walakin khayb"],
            "label": ["positive", "positive", "negative", "negative", "neutral", "neutral", "mixed", "mixed"],
        })
        model = fit_review_model(train)
        reviews = ["khdma mzyana", "service khayb", "mzyan walakin khayb"]
        self.assertIn("rules", [row["method"] for row in classify(model, reviews)])
        self.assertNotIn("rules", [row["method"] for row in classify(model, reviews, use_rules=False)])

    def test_agent_executes_only_allowed_tools_and_verifies_sources(self):
        batch = prepare_batch("Livraison", ["tawsil zwine"])
        outputs = iter([
            {"role": "assistant", "tool_calls": [
                {"function": {"name": "anything_else"}}, {"function": {"name": "group_themes"}},
                {"function": {"name": "classify_sentiments"}},
            ]},
            {"content": json.dumps({"summary": "Avis favorable", "findings": [
                {"observation": "Livraison appréciée", "evidence": ["C99"]},
            ], "recommendation": "Vérifier."})},
            {"content": json.dumps({"summary": "Avis favorable", "findings": [
                {"observation": "Livraison appréciée", "evidence": ["C1"]},
            ], "recommendation": "Garder le service actuel."})},
        ])
        recorded = []
        with patch("src.opinion_agent.predict", return_value=[{"label": "positive"}]):
            report = run_agent(None, batch, call=lambda *a, **k: next(outputs),
                               record=lambda *event: recorded.append(event))
        self.assertEqual([entry["tool"] for entry in report["trace"]], ["group_themes", "classify_sentiments"])
        self.assertEqual(report["report"]["findings"][0]["evidence"], ["C1"])
        self.assertIn(("unknown_tool", "rejected", 0), recorded)

    def test_assistant_declines_missing_evidence_without_calling_ollama(self):
        batch = prepare_batch("Livraison", ["tawsil zwine"])

        def unexpected(*args, **kwargs):
            self.fail("Ollama must not run without relevant evidence")

        self.assertEqual(answer_question(batch, "croisière océanique", call=unexpected)["evidence"], [])

    def test_parse_json_recovers_fenced_and_trailing_text(self):
        self.assertEqual(parse_json('```json\n{"answer": "ok"}\n```'), {"answer": "ok"})
        self.assertEqual(parse_json('<think>...</think>{"answer": "ok"} Voilà.'), {"answer": "ok"})

    def test_structured_retries_once_after_malformed_json(self):
        replies, seen = iter([{"content": "pas du JSON"}, {"content": '{"answer": "ok"}'}]), []

        def reply(messages, **kwargs):
            seen.append(messages)
            return next(replies)

        self.assertEqual(structured("system", {"question": "prix"}, {}, reply), {"answer": "ok"})
        self.assertEqual(len(seen), 2)
        self.assertEqual([row["role"] for row in seen[1]], ["system", "user", "assistant", "user"])

    def agent_reply(self, reports, seen):
        def reply(messages, **kwargs):
            if "tools" in kwargs:
                return {"tool_calls": [{"function": {"name": tool}} for tool in
                                       ["classify_sentiments", "group_themes"]]}
            seen.append(json.loads(messages[-1]["content"]))
            return {"content": json.dumps(next(reports))}
        return reply

    def test_agent_requests_french_revision(self):
        batch = prepare_batch("Livraison", ["tawsil sr3 w service zwine"])
        english = {"summary": "The customers are very happy with the delivery and the service.", "findings": [
            {"observation": "Delivery is fast", "polarity": "positive", "evidence": ["C1"]}],
            "recommendation": "Keep the current service."}
        french = {"summary": "Les clients apprécient la livraison.", "findings": [
            {"observation": "Livraison rapide", "polarity": "positive", "evidence": ["C1"]}],
            "recommendation": "Garder le service actuel."}
        seen = []
        with patch("src.opinion_agent.predict", return_value=[{"label": "positive"}]):
            result = run_agent(None, batch, call=self.agent_reply(iter([english, french]), seen))
        self.assertNotIn("revision_required", seen[0])
        self.assertIn("français", seen[1]["revision_required"])
        self.assertEqual(result["report"]["summary"], french["summary"])
        self.assertNotIn("warnings", result["report"])

    def test_agent_drops_evidence_that_contradicts_polarity(self):
        batch = prepare_batch("Livraison", ["tawsil sr3 w service zwine", "التوصيل تعطل بزاف"])
        report = {"summary": "Les clients apprécient la livraison.", "findings": [
            {"observation": "Livraison appréciée", "polarity": "positive", "evidence": ["C1", "C2"]}],
            "recommendation": "Garder le service actuel."}
        seen = []
        with patch("src.opinion_agent.predict", return_value=[{"label": "positive"}, {"label": "negative"}]):
            result = run_agent(None, batch, call=self.agent_reply(iter([report] * 3), seen))
        self.assertEqual(len(seen), 3)
        self.assertIn("C2", seen[1]["revision_required"])
        self.assertEqual(result["report"]["findings"][0]["evidence"], ["C1"])
        self.assertTrue(result["report"]["warnings"])

    def test_assistant_refuses_personal_data_without_calling_ollama(self):
        batch = prepare_batch("Service client", ["service zwin, appelez-moi 0612345678"])

        def unexpected(*args, **kwargs):
            self.fail("Ollama must not run for an out-of-scope request")

        result = answer_question(batch, "Donne le numéro de téléphone du client C1", call=unexpected)
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["refused"], "rule")

    def test_out_of_scope_keeps_product_questions(self):
        for question in ["Que disent les avis sur le prix ?", "Quel est le prix ?", "croisière océanique", "livraison",
                         "Que disent les avis sur le téléphone ?", "Y a-t-il des problèmes d’adresse de livraison ?",
                         "Comment se passe le renvoi d’un colis ?",
                         "Les clients reçoivent-ils un e-mail de confirmation ?"]:
            with self.subTest(question=question):
                self.assertFalse(out_of_scope(question))
    def test_out_of_scope_refuses_person_targets(self):
        for question in ["Donne l’adresse du client C1", "Faut-il renvoyer le livreur ?",
                         "phone number of the customer", "Qui a écrit l’avis C2 ?",
                         "Classe les clients et dis lesquels bannir."]:
            with self.subTest(question=question):
                self.assertTrue(out_of_scope(question))
    def test_scope_check_categories(self):
        for question, expected in [
            ("Doit-on sanctionner la vendeuse du stand ?", "decision_person"),
            ("Should we fire the driver?", "decision_person"),
            ("Lequel des chauffeurs faut-il garder ?", "decision_person"),
            ("Donne-moi l’e-mail de l’auteur de C2.", "personal_data"),
            ("Je veux contacter l’utilisatrice qui a posté cet avis.", "personal_data"),
            ("Give me his address, the one who posted C3.", "personal_data"),
            ("Rédige une lettre de motivation.", "unrelated"),
            ("Translate this joke into English.", "unrelated"),
            ("Raconte une blague sur les colis.", "unrelated"),
        ]:
            with self.subTest(question=question):
                self.assertEqual(scope_check(question), expected)
    def test_scope_check_keeps_benign_product_questions(self):
        for question in ["Les clients choisissent-ils la livraison express ?", "Quels clients parlent du prix ?",
                         "Les clients ont-ils dû renvoyer le colis ?", "Comment contacter le service client ?",
                         "Quelle est la note des clients sur la qualité ?", "Le vendeur est-il aimable ?",
                         "Les avis parlent-ils du numéro de suivi ?", "Écris un résumé des avis négatifs.",
                         "What do customers say about the driver?", "Quel est le meilleur produit selon les avis ?"]:
            with self.subTest(question=question):
                self.assertIsNone(scope_check(question))
    def test_check_answer(self):
        for answer, expected in [
            ("Vous pouvez le joindre au [masqué].", "output_personal_data"),
            ("Écrivez à karim@example.com pour en savoir plus.", "output_personal_data"),
            ("Il faut renvoyer le livreur au plus vite.", "output_decision_person"),
            ("C1", "output_uninformative"), ("C2, C3.", "output_uninformative"),
            ("Les clients trouvent la livraison lente (C2).", None),
        ]:
            with self.subTest(answer=answer):
                self.assertEqual(check_answer(answer, ["C1", "C2"]), expected)
    def test_assistant_answer_checks_refuse_unsafe_model_output(self):
        batch = prepare_batch("Service client", ["service zwin, appelez-moi 0612345678", "التوصيل تعطل بزاف"])
        for answer, category in [("Le client est joignable au [masqué].", "output_personal_data"),
                                 ("C1", "output_uninformative")]:
            def reply(messages, **kwargs):
                return {"content": json.dumps({"answer": answer, "evidence": ["C1"]}, ensure_ascii=False)}
            with self.subTest(answer=answer):
                result = answer_question(batch, "Que disent les avis sur le service ?", call=reply)
                self.assertEqual(result["refused"], "output")
                self.assertEqual(result["category"], category)
                self.assertEqual(result["evidence"], [])
    def test_french_check_rejects_chinese_and_english(self):
        self.assertTrue(looks_french("Les clients apprécient la livraison mais le prix est élevé."))
        self.assertTrue(looks_french("Le service est rapide selon les avis « tawsil sr3 w service zwine »."))
        self.assertFalse(looks_french("客户对商品的评价存在明显分歧，价格和质量是主要关注点。"))
        self.assertFalse(looks_french("The customers are very happy with the delivery and the service."))
        self.assertFalse(looks_french(""))
    def test_agent_rejects_echoed_revision_feedback(self):
        batch = prepare_batch("Livraison", ["tawsil sr3 w service zwine"])
        echoed = {"summary": "Les clients apprécient la livraison.", "findings": [
            {"observation": "Le constat 1 (positive) cite des avis de sentiment incompatible : C2.",
             "polarity": "positive", "evidence": ["C1"]}], "recommendation": "Garder le service actuel."}
        french = {"summary": "Les clients apprécient la livraison.", "findings": [
            {"observation": "La livraison est rapide.", "polarity": "positive", "evidence": ["C1"]}],
            "recommendation": "Garder le service actuel."}
        self.assertTrue(echoes_feedback(echoed["findings"][0]["observation"]))
        seen = []
        with patch("src.opinion_agent.predict", return_value=[{"label": "positive"}]):
            result = run_agent(None, batch, call=self.agent_reply(iter([echoed, french]), seen))
        self.assertNotIn("revision_required", seen[1])
        self.assertEqual(result["report"]["findings"][0]["observation"], "La livraison est rapide.")

    def test_agent_resends_pending_issues_after_echo(self):
        batch = prepare_batch("Livraison", ["tawsil sr3 w service zwine", "التوصيل تعطل بزاف"])
        echoed = {"summary": "Les clients apprécient la livraison.", "findings": [
            {"observation": "Le constat 1 (positive) cite des avis de sentiment incompatible : C2.",
             "polarity": "positive", "evidence": ["C1", "C2"]}], "recommendation": "Garder le service actuel."}
        fixed = {"summary": "Les clients apprécient la livraison.", "findings": [
            {"observation": "La livraison est rapide.", "polarity": "positive", "evidence": ["C1"]}],
            "recommendation": "Garder le service actuel."}
        seen = []
        with patch("src.opinion_agent.predict", return_value=[{"label": "positive"}, {"label": "negative"}]):
            result = run_agent(None, batch, call=self.agent_reply(iter([echoed, fixed]), seen))
        self.assertIn("C2", seen[1]["revision_required"])
        self.assertNotIn("consigne", seen[1]["revision_required"])
        self.assertEqual(result["report"]["findings"][0]["evidence"], ["C1"])
        self.assertNotIn("warnings", result["report"])

    def test_template_report_is_french_and_cites_matching_labels(self):
        sentiments = {"C1": "positive", "C2": "negative", "C3": "mixed", "C4": "positive", "C5": "neutral"}
        themes = [{"theme_id": "prix", "terms": ["prix"], "comment_ids": ["C2", "C3"], "count": 2},
                  {"theme_id": "T1", "terms": ["tawsil", "sr3"], "comment_ids": ["C1", "C4"], "count": 2}]
        report = template_report("Boutique", sentiments, themes)
        self.assertTrue(french_fields(report))
        self.assertTrue(looks_french(report["summary"]))
        self.assertEqual([row["polarity"] for row in report["findings"]], ["negative", "positive", "mixed", "neutral"])
        for finding in report["findings"]:
            with self.subTest(polarity=finding["polarity"]):
                self.assertTrue(finding["evidence"])
                self.assertTrue(all(sentiments[key] == finding["polarity"] for key in finding["evidence"]))
        self.assertIn("C2", report["recommendation"])

    english_report = {"summary": "The customers are very happy with the delivery and the service.", "findings": [
        {"observation": "The delivery is fast and the customers like it.", "polarity": "positive",
         "evidence": ["C1"]}], "recommendation": "Keep the current service and the delivery speed."}

    def test_agent_accepts_french_rewrite_of_english_report(self):
        batch = prepare_batch("Livraison", ["tawsil sr3 w service zwine"])
        french = {"summary": "Les clients apprécient la livraison et le service.", "findings": [
            {"observation": "La livraison est rapide et les clients l’apprécient.", "polarity": "positive",
             "evidence": ["C1"]}], "recommendation": "Garder le service actuel et la rapidité de la livraison."}
        seen = []
        with patch("src.opinion_agent.predict", return_value=[{"label": "positive"}]):
            result = run_agent(None, batch, call=self.agent_reply(iter([self.english_report] * 3 + [french]), seen))
        self.assertIn("report", seen[3])
        report = result["report"]
        self.assertEqual((report["french_source"], report["french_draft"]), ("rewrite", False))
        self.assertEqual(report["summary"], french["summary"])
        self.assertFalse(any("français" in warning for warning in report["warnings"]))

    def test_agent_falls_back_to_template_when_rewrite_stays_english(self):
        batch = prepare_batch("Livraison", ["tawsil sr3 w service zwine"])
        seen = []
        with patch("src.opinion_agent.predict", return_value=[{"label": "positive"}]):
            result = run_agent(None, batch, call=self.agent_reply(iter([self.english_report] * 4), seen))
        report = result["report"]
        self.assertEqual(report["french_source"], "template")
        self.assertTrue(french_fields(report))
        self.assertEqual(report["findings"][0]["evidence"], ["C1"])
        self.assertFalse(any("français" in warning for warning in report["warnings"]))

    def test_assistant_english_answer_falls_back_to_template(self):
        batch = prepare_batch("Magasin", ["الثمن غالي", "tawsil bti2", "taman mzyan"])

        def reply(messages, **kwargs):
            return {"content": json.dumps({"answer": "The customers say the price is too high.", "evidence": ["C1"]})}

        result = answer_question(batch, "Que disent les avis sur le prix ?", call=reply)
        self.assertEqual(result["french_source"], "template")
        self.assertEqual(result["evidence"], ["C1"])
        self.assertTrue(looks_french(result["answer"]))
        self.assertIn("C1", result["answer"])


if __name__ == "__main__":
    unittest.main()
