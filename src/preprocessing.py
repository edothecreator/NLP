"""
Phase 3 - Moroccan Darija text preprocessing pipeline.

A reusable, documented, step-by-step cleaner for the MAC corpus. Every
transformation is a small named function so it can be tested, reordered, or
disabled independently.

Design notes (why this is NOT plain MSA preprocessing)
------------------------------------------------------
* Darija mixes Arabic script and Latin script (Arabizi) and borrows French.
  The pipeline handles BOTH scripts in one pass and never assumes MSA.
* We NORMALISE Arabic letter variants (alef/ya/ta-marbuta) because in Darija
  these are written inconsistently, so collapsing them reduces sparsity.
* We KEEP negation and sentiment cues. MSA stopword lists often drop "ما"/"لا";
  doing that here would destroy sentiment, so negation words are protected.
* Diacritics and tatweel (ـ elongation) are removed; letter elongation like
  "راااائع" is squeezed to a single letter.
* Latin letter runs ("goooal") are squeezed to a max of 2 to preserve emphasis
  without exploding vocabulary.

Honest limitations
-------------------
* We do NOT transliterate Arabizi into Arabic. That is a hard, unsolved problem
  for Darija; a partial converter would corrupt text. Arabizi tokens are cleaned
  and kept as-is in Latin script.
* Stemming is OPTIONAL and OFF by default. Available stemmers (ISRI, Tashaphyne)
  are built for MSA; on Darija they over-stem and can merge unrelated words.
  Use with caution; see `stem_token` docstring.
* Emoji are removed in the default config. They are strong sentiment signals;
  a future phase could map them to tokens instead.

Public API
----------
    clean_text(text)      -> cleaned string
    tokenize(text)        -> list[str]
    preprocess(text, ...) -> dict(cleaned_text, tokens)
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
import darija_stopwords as sw  # noqa: E402

# ---------------------------------------------------------------------------
# Regex building blocks (compiled once)
# ---------------------------------------------------------------------------
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
_HTML_RE = re.compile(r"<[^>]+>")
_HTML_ENTITY_RE = re.compile(r"&[a-zA-Z]+;|&#\d+;")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")

# Arabic diacritics (harakat) + tatweel/kashida
_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")

# Keep only: Arabic letters, Latin letters, digits, whitespace.
# Everything else (punctuation, emoji, symbols) becomes a space.
_KEEP_RE = re.compile(r"[^\u0600-\u06FF\u0750-\u077FA-Za-zÀ-ÖØ-öø-ÿĀ-ſ0-9\s]")

_MULTISPACE_RE = re.compile(r"\s+")

# Elongation: 3+ identical chars -> squeeze. Handled separately for AR vs LAT.
_AR_ELONG_RE = re.compile(r"([\u0600-\u06FF])\1{2,}")   # 3+ -> 1 (Arabic)
_LAT_ELONG_RE = re.compile(r"([A-Za-z])\1{2,}")          # 3+ -> 2 (Latin)


# ---------------------------------------------------------------------------
# Individual transformation steps
# ---------------------------------------------------------------------------
def strip_urls_html(text: str) -> str:
    """Remove URLs, HTML tags, and HTML entities (no sentiment value)."""
    text = _URL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    text = _HTML_ENTITY_RE.sub(" ", text)
    return text


def strip_mentions(text: str) -> str:
    """Remove @mentions entirely (usernames carry no sentiment)."""
    return _MENTION_RE.sub(" ", text)


def unwrap_hashtags(text: str) -> str:
    """
    Keep the hashtag's WORD, drop the '#'. Hashtags often carry the topic/mood
    (e.g. #فرحان). Underscores in multi-word tags become spaces.
    """
    def repl(m: re.Match) -> str:
        return " " + m.group(1).replace("_", " ") + " "
    return _HASHTAG_RE.sub(repl, text)


def normalize_arabic(text: str) -> str:
    """
    Collapse Arabic letter variants that Darija writers use interchangeably.
    This reduces vocabulary sparsity without changing meaning.

      alef variants (أ إ آ ا ٱ) -> ا
      ya / alef-maqsura (ى)     -> ي
      ta marbuta (ة)            -> ه
      waw with hamza (ؤ)        -> و
      ya with hamza (ئ)         -> ي
      standalone hamza (ء)      -> removed
    """
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")
    text = text.replace("ؤ", "و")
    text = text.replace("ئ", "ي")
    text = text.replace("ء", "")
    return text


def strip_diacritics_tatweel(text: str) -> str:
    """Remove harakat (short-vowel marks) and tatweel elongation character."""
    return _DIACRITICS_RE.sub("", text)


def squeeze_elongation(text: str) -> str:
    """
    Fix character elongation used for emphasis.
      Arabic: 3+ repeats -> 1  (راااائع -> رائع)
      Latin : 3+ repeats -> 2  (goooal  -> gooal, keeps mild emphasis)
    """
    text = _AR_ELONG_RE.sub(r"\1", text)
    text = _LAT_ELONG_RE.sub(r"\1\1", text)
    return text


def normalize_punct_symbols(text: str) -> str:
    """Replace punctuation/emoji/symbols with spaces (keep AR+LAT+digits)."""
    text = _KEEP_RE.sub(" ", text)
    return "".join(
        char if char.isspace() or char.isalnum() else " " for char in text
    )


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace to a single space and trim."""
    return _MULTISPACE_RE.sub(" ", text).strip()


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """
    Run the full cleaning pipeline (order matters) and return a cleaned string.
    The ORIGINAL input is never mutated.
    """
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", str(text))

    text = strip_urls_html(text)
    text = strip_mentions(text)
    text = unwrap_hashtags(text)
    text = strip_diacritics_tatweel(text)   # before squeeze so marks don't block
    text = normalize_arabic(text)
    text = squeeze_elongation(text)
    text = normalize_punct_symbols(text)
    text = text.lower()                     # affects only Latin/Arabizi
    text = normalize_whitespace(text)
    return text


def tokenize(text: str) -> list[str]:
    """
    Whitespace tokenization on cleaned text. (The cleaner already turned every
    separator/punctuation into a space, so a simple split is correct here.)
    Single-character tokens are dropped UNLESS they are protected negation words.
    """
    toks = text.split()
    out = []
    for t in toks:
        if len(t) == 1 and t not in sw.NEGATION_KEEP:
            continue
        out.append(t)
    return out


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Drop Darija/Arabizi stopwords, protecting negation words."""
    return [t for t in tokens if not sw.is_stopword(t)]


# --- Optional stemming (OFF by default) ------------------------------------
_isri = None
_light = None


def stem_token(token: str) -> str:
    """
    Light stem a single token. OPTIONAL and imperfect.

    Limitation: ISRI and Tashaphyne are MSA-oriented root/light stemmers. On
    Darija they frequently over-stem (strip real stems) and cannot handle
    Arabizi at all (Latin tokens are returned unchanged). Enable only if your
    downstream task benefits empirically.
    """
    global _isri, _light
    # Arabizi / non-Arabic: leave untouched
    if not re.search(r"[\u0600-\u06FF]", token):
        return token
    if _light is None:
        from tashaphyne.stemming import ArabicLightStemmer
        _light = ArabicLightStemmer()
    _light.light_stem(token)
    return _light.get_stem() or token


def preprocess(
    text: str,
    *,
    remove_stops: bool = True,
    stem: bool = False,
) -> dict:
    """
    Full pipeline for one document.

    Returns dict with:
      cleaned_text : str  (space-joined final tokens)
      tokens       : list[str]
    """
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    if remove_stops:
        tokens = remove_stopwords(tokens)
    if stem:
        tokens = [stem_token(t) for t in tokens]
        tokens = [t for t in tokens if t]
    return {"cleaned_text": " ".join(tokens), "tokens": tokens}
