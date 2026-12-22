"""A fresh visitor can use the agent page even when Ollama is offline."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.analytics import Analytics


class AppTests(unittest.TestCase):
    def test_results_on_a_fresh_clone(self):
        with TemporaryDirectory() as tmp:
            db = Analytics(Path(tmp) / "test.sqlite3")
            with (patch("src.analytics.Analytics", return_value=db),
                  patch("src.experiment.OUTPUT", Path(tmp))):
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
                app.sidebar.radio[0].set_value("Résultats des modèles").run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.metric), 3)
                self.assertEqual(len(app.dataframe), 5)

    def test_custom_reviews_from_agent_page(self):
        with TemporaryDirectory() as tmp:
            db = Analytics(Path(tmp) / "test.sqlite3")
            with (patch("src.analytics.Analytics", return_value=db),
                  patch("src.opinion_agent.ollama_ready", return_value=False),
                  patch("src.experiment.load_model", return_value=None),
                  patch("src.opinion_agent.predict", return_value=[
                      {"label": "positive", "script": "Arabic"}, {"label": "negative", "script": "Latin"}
                  ])):
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
                app.sidebar.radio[0].set_value("Agent et assistant").run()
                app.text_input[0].set_value("Boutique")
                app.text_area[0].set_value("الخدمة مزيانة\nprix cher")
                app.checkbox[0].check()
                next(b for b in app.button if b.label == "Analyser le lot").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(db.dashboard("live")["predictions"], 2)
                self.assertEqual(app.session_state["analysis"]["batch"]["product"], "Boutique")

    def test_agent_first_offline(self):
        with TemporaryDirectory() as tmp:
            db = Analytics(Path(tmp) / "test.sqlite3")
            with (patch("src.analytics.Analytics", return_value=db),
                  patch("src.opinion_agent.ollama_ready", return_value=False),
                  patch("src.experiment.load_model", return_value=None),
                  patch("src.opinion_agent.predict", return_value=[
                      {"label": "mixed", "script": "Arabic"} for _ in range(6)
                  ])):
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
                app.sidebar.radio[0].set_value("Agent et assistant").run()
                self.assertFalse(app.exception)
                def button(label):
                    return next(item for item in app.button if item.label == label)
                button("Analyser les 6 exemples").click().run()
                self.assertFalse(app.exception)
                self.assertTrue(button("Lancer l’agent Ollama").disabled)
                self.assertEqual(db.dashboard("demo")["predictions"], 6)
                app.text_input[0].set_value("Quel est le prix ?")
                button("Chercher dans le lot").click().run()
                self.assertEqual(app.session_state["assistant_response"]["evidence"], ["C3"])
                button("Voir et corriger les prédictions").click().run()
                self.assertFalse(app.exception)
                app.radio[0].set_value("positive").run()
                button("Enregistrer la correction").click().run()
                self.assertEqual(db.dashboard("demo")["corrected"], 1)
                button("Ouvrir le rapport et l’assistant").click().run()
                self.assertNotIn("assistant_response", app.session_state)
                button("Nouveau lot").click().run()
                self.assertNotIn("analysis", app.session_state)
                self.assertEqual(db.dashboard("live")["predictions"], 0)
