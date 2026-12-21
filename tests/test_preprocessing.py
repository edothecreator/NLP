"""
Unit tests for the Phase 3 preprocessing pipeline.

Covered requirements:
  * normalization (Arabic variants, diacritics, elongation, URLs/mentions)
  * negation preservation (Arabic + Arabizi)
  * empty / whitespace / None text
  * Unicode integrity (Arabic preserved; emoji/punct removed)

Run:
    python -m pytest tests/ -v
  or:
    python tests/test_preprocessing.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

import preprocessing as pp          # noqa: E402
import darija_stopwords as sw       # noqa: E402


# --- Normalization ---------------------------------------------------------
def test_url_html_mention_removed():
    t = "شوف هاد الرابط http://x.co و <b>وسم</b> @user3"
    out = pp.clean_text(t)
    assert "http" not in out
    assert "<b>" not in out and "وسم" in out
    assert "@user3" not in out


def test_arabic_variant_normalization():
    # alef variants -> ا ; ta marbuta -> ه ; ya maqsura -> ي
    assert pp.clean_text("أحمد") == "احمد"
    assert pp.clean_text("مدرسة") == "مدرسه"
    assert pp.clean_text("مصطفى") == "مصطفي"


def test_diacritics_and_elongation():
    # Diacritics are stripped; note ئ -> ي is applied by normalize_arabic,
    # so "رَائِع" and "رائع" both normalize to the SAME form "رايع".
    assert pp.clean_text("رَائِع") == pp.clean_text("رائع")
    assert pp.clean_text("رَائِع") == "رايع"
    assert pp.clean_text("راااائع") == "رايع"          # AR elongation -> 1
    assert pp.clean_text("goooal") == "gooal"          # LAT elongation -> 2


def test_hashtag_unwrapped():
    out = pp.clean_text("#فرحان_بزاف")
    assert "#" not in out
    assert "فرحان" in out and "بزاف" in out


# --- Negation preservation -------------------------------------------------
def test_negation_arabic_preserved():
    res = pp.preprocess("ما كانش زوين", remove_stops=True)
    assert "ما" in res["tokens"]            # negation kept despite stopwording


def test_negation_arabizi_preserved():
    res = pp.preprocess("machi zwin", remove_stops=True)
    assert "machi" in res["tokens"]
    assert sw.is_stopword("machi") is False


def test_mashi_and_mashi_variants_not_stopwords():
    for w in ("mashi", "machi", "ماشي"):
        assert sw.is_stopword(w) is False


# --- Empty / None / whitespace ---------------------------------------------
def test_empty_text():
    assert pp.clean_text("") == ""
    assert pp.preprocess("")["tokens"] == []


def test_none_text():
    assert pp.clean_text(None) == ""
    assert pp.preprocess(None)["cleaned_text"] == ""


def test_whitespace_only():
    assert pp.clean_text("    \n\t  ") == ""
    assert pp.preprocess("   ")["tokens"] == []


# --- Unicode integrity -----------------------------------------------------
def test_emoji_and_punct_removed_arabic_kept():
    out = pp.clean_text("رائع 😍!!! ،،،")
    assert "رايع" in out        # normalized form of رائع
    assert "😍" not in out
    assert "!" not in out


def test_mixed_script_preserved():
    out = pp.clean_text("hna f lmaghrib المغرب")
    assert "hna" in out and "lmaghrib" in out   # Arabizi kept (not transliterated)
    assert "المغرب" in out                       # Arabic kept


def _run_all():
    fns = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        fn()
        passed += 1
        print(f"  PASS {fn.__name__}")
    print(f"\n{passed}/{len(fns)} tests passed")


if __name__ == "__main__":
    _run_all()
