"""
Customizable Moroccan Darija stopword list.

Design principles
-----------------
* This is a *function-word* list (pronouns, prepositions, conjunctions,
  determiners, generic verbs) in both Arabic script and common Arabizi forms.
* We deliberately DO NOT include negation or sentiment-bearing words. Removing
  negation ("ما", "ماشي", "machi", "mashi", "لا", ...) would flip sentiment, so
  those live in NEGATION_KEEP and are protected from removal.
* The list is intentionally conservative. Over-aggressive stopword removal on
  short tweets destroys signal, so we keep it small and auditable.
* Edit STOPWORDS freely for your experiments; it is just a Python set.

Limitations
-----------
* There is no canonical, standardized Darija stopword list. Darija is written
  inconsistently (same word spelled many ways), so no finite list is complete.
* Arabizi spelling varies by writer; we cover frequent forms only.
"""

# Words that must NEVER be removed because they carry/flip sentiment.
# Checked before stopword removal and before any stemming.
NEGATION_KEEP = {
    # Arabic-script negation
    "ما", "ماشي", "لا", "لم", "لن", "ليس", "بلا", "مش", "ماكاين", "ماكاينش",
    # Arabizi negation
    "machi", "mashi", "ma", "la", "walou", "walo", "makanch", "makaynch",
}

# Core Darija / Arabic function-word stopwords (Arabic script).
_STOP_AR = {
    # pronouns
    "انا", "انت", "انتي", "هو", "هي", "حنا", "نتوما", "هوما", "هم", "هن",
    "انا", "احنا", "إحنا",
    # prepositions / particles
    "في", "فى", "من", "الى", "إلى", "على", "عن", "مع", "ب", "بـ", "ل", "لـ",
    "ديال", "ديالي", "ديالك", "ديالو", "ديالها", "ديالنا", "ديالهم",
    "د", "ف", "فـ", "عند", "بين", "حتى", "حتا", "باش", "علاش", "لي", "اللي",
    "الي", "هاد", "هادي", "هادو", "ذلك", "هذا", "هذه", "هاذ",
    # conjunctions
    "و", "او", "أو", "ثم", "لكن", "ولكن", "يعني", "إذا", "اذا", "ايلا", "ولا",
    "كان", "كاين", "راه", "را", "واش", "اش", "شنو", "فين", "كيفاش", "امتى",
    # generic high-frequency
    "هنا", "هناك", "كل", "بعض", "غير", "برك", "بزاف", "شوية", "دابا", "ديما",
}

# Common Arabizi (Latin-script Darija) function words.
_STOP_LAT = {
    "ana", "nta", "nti", "howa", "hiya", "hna", "ntouma", "houma",
    "f", "fi", "men", "min", "l", "3la", "3and", "m3a", "dial", "dyal",
    "o", "ou", "w", "wa", "li", "lli", "had", "hadi", "hado",
    "wash", "ach", "chno", "chnou", "fin", "kifash", "imta",
    "kol", "ba3d", "ghir", "bzaf", "chwiya", "daba", "dima", "hna", "hnaya",
}

STOPWORDS = (_STOP_AR | _STOP_LAT) - NEGATION_KEEP


def is_stopword(token: str) -> bool:
    """True if token is a stopword AND not a protected negation word."""
    if token in NEGATION_KEEP:
        return False
    return token in STOPWORDS
