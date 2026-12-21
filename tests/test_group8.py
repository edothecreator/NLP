"""Regression checks for the Group 8 privacy, tool and analytics contracts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.analytics import Analytics
from src.datasets import script_of
from src.opinion_agent import ScopeError, answer_question, prepare_batch, retrieve, run_agent
from src.preprocessing import preprocess
from src.review_language import review_signal
from src.themes import cluster_batch


class Group8Tests(unittest.TestCase):
    def test_review_signals(self):
        for text, expected in [
            ("khadma machi zwina", "negative"), ("خدمة ماشي خايبة", "positive"),
            ("livraison rapide mais prix غالي", "mixed"), ("جودة ممتازة", "positive"),
            ("وصل الطلب اليوم", "neutral"), ("ma 3jbnich", "negative"),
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


if __name__ == "__main__":
    unittest.main()
