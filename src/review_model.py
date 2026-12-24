"""Two text views prevent the lack of emoji from deciding plain-text reviews."""

import re
import unicodedata

import numpy as np
from scipy.sparse import hstack
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from src.config import RANDOM_SEED
from src.preprocessing import (
    clean_text, normalize_arabic, strip_diacritics_tatweel, strip_mentions, strip_urls_html,
)
from src.review_language import CONTRAST, review_signal

SYMBOLS = re.compile("[\U0001f000-\U0001faff\u2600-\u27ff\ufe0f\u200d]")
REPRESENTATION = "Word + char TF-IDF"


def normalize(text):
    text = unicodedata.normalize("NFC", text).lower()
    text = normalize_arabic(strip_diacritics_tatweel(strip_mentions(strip_urls_html(text))))
    return " ".join(text.split())


def style(text):
    return [bool(re.search(r"[^\w\s]", text)), bool(re.search("[a-z]", text)),
            bool(re.search(r"(.)\1\1", text)), min(len(text), 150) / 150,
            len(text) < 30, len(text) > 90, bool(re.search(r"لكن|لاكن|walakin|mais", text))]


def features(encoders, texts):
    return hstack([encoder.transform(texts) for encoder in encoders] +
                  [np.asarray([style(text) for text in texts])], format="csr")


def fit_review_model(train):
    model = {"name": "Linear SVM + review cues", "representation": REPRESENTATION}
    counts = train.label.value_counts()
    weights = (counts.max() / counts).to_dict()
    for view in ("plain", "symbols"):
        texts = [normalize(s if view == "symbols" else SYMBOLS.sub(" ", s)) for s in train.text]
        encoders = (
            TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
            TfidfVectorizer(token_pattern=r"(?u)\w+|[^\w\s]", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        )
        for encoder in encoders:
            encoder.fit(texts)
        clf = LinearSVC(C=0.25, dual=True, class_weight=weights, max_iter=2000, random_state=RANDOM_SEED)
        clf.fit(features(encoders, texts), train.label)
        model[view] = (encoders, clf)
    return model


def classify(model, comments, *, use_rules=True):
    rows = [None] * len(comments)
    for view in ("plain", "symbols"):
        indexes = [i for i, text in enumerate(comments) if bool(SYMBOLS.search(text)) == (view == "symbols")]
        if not indexes:
            continue
        texts = [normalize(comments[i]) for i in indexes]
        encoders, classifier = model[view]
        margins = classifier.decision_function(features(encoders, texts))
        if view == "plain":
            # Offsets selected by macro F1 on emoji-free validation examples.
            contrast = np.array([bool(CONTRAST.intersection(clean_text(t).split())) for t in texts])
            classes = list(classifier.classes_)
            margins[:, classes.index("neutral")] += 0.3
            margins[:, classes.index("mixed")] += 0.2 + 0.6 * contrast
        # Relative margin scores are used for routing, never as calibrated probabilities.
        for i, scores in zip(indexes, softmax(margins, axis=1), strict=True):
            signal = review_signal(comments[i]) if use_rules and view == "plain" else None
            label = signal or str(classifier.classes_[scores.argmax()])
            rows[i] = {"label": label, "score": float(scores.max()), "method": "rules" if signal else view}
    return rows
