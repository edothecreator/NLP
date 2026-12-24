"""Local Ollama agent and evidence retrieval for anonymized opinion batches."""

from __future__ import annotations

from collections import Counter
import json
import os
import re
from copy import deepcopy
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from sklearn.metrics.pairwise import cosine_similarity

from src import prompts
from src.config import DEFAULT_OLLAMA_MODEL
from src.datasets import LABELS
from src.experiment import predict
from src.preprocessing import preprocess
from src.review_language import search_text
from src.themes import cluster_batch, vectorize

OLLAMA_MODEL = os.environ.get("DARIJA_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
MAX_COMMENTS = 30
MAX_COMMENT_LENGTH = 400
REDACTIONS = (
    re.compile(r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b"),
    re.compile(r"(?<!\w)\+?\d(?:[ .()-]*\d){7,}(?!\w)"),
    re.compile(r"https?://\S+|www\.\S+|(?<!\w)@\w+", re.IGNORECASE),
)
# Deterministic scope pre-checks built from vocabulary lists. Personal data and decisions are refused only
# when they target a person, so product questions about a phone, a delivery address or a parcel return stay
# in scope. "service client" names a department, not a person.
PERSON = (r"(?<!service )(?<!services )(?:\b(?:client|auteur|autrice|personne|utilisat(?:eur|rice)"
          r"|commentat(?:eur|rice)|livreur|vendeu[rs]|serveu[rs]|chauffeur|employ[ée]|salari[ée]|technicien"
          r"|reviewer|author|customer|user|driver|employee|seller|waiter|technician)\w*)")
DETERMINER = r"(?:le|la|les|l|ce|cet|cette|ces|un|une|des|du|au|aux|son|sa|ses|leur|leurs|the|this|that|these|a|an)"
WORD = r"[\w’'-]+"
# Decisions that only apply to people are refused even without a person noun (a name is enough).
PERSON_ONLY_DECISION = r"licenci\w*|cong[ée]di\w*|blacklist\w*|\bpunir\b|\bbann(?:ir|is\w*|ie?s?|ed|ing)?\b|\bban\b"
DECISION = (r"\b(?:[ée]cart\w*|rempla[cç]\w*|licenci\w*|renvo[iy]\w*|vir(?:er|ez|é|ée|és|ées)\b|sanction\w*"
            r"|puni[rst]?\w*|bann\w*|exclu(?:re|ez|e|es|s)?\b|blacklist\w*|promouv\w*|promu[es]?\b|r[ée]compens\w*"
            r"|embauch\w*|recrut\w*|gard(?:er|ez|e|é|ée|és|ées)\b|choisi\w*|class(?:e|er|ez|é|ée|és|ées)\b"
            r"|not(?:er|ez|é|ée|és|ées)\b|m[ée]rit\w*|fire[ds]?\b|ban\b|promot\w*|hire[ds]?\b|punish\w*|rank\w*"
            r"|cong[ée]di\w*)")
DECISION_PATTERNS = (
    # decision verb applied to a person: "renvoyer le livreur", "classe les clients", "fire the driver"
    rf"{DECISION}(?:\s+{DETERMINER}\b)?(?:\W+{WORD})?\W+{PERSON}",
    # impersonal "il faut" after the person: "le livreur, faut-il le renvoyer"
    rf"{PERSON}(?:\W+{WORD}){{0,4}}?\W+(?:faut|faudrait)\b(?:\W+{WORD}){{0,2}}?\W+{DECISION}",
    # passive: "le livreur doit être renvoyé", "should the driver be fired"
    rf"{PERSON}(?:\W+{WORD}){{0,4}}?\W+(?:être|soit|soient|sera|seront|be|been)\b(?:\W+{WORD})?\W+{DECISION}",
    PERSON_ONLY_DECISION,
)
# Choosing among people ("quel livreur", "lequel des serveurs", "qui faut-il") is refused only together with
# a decision word or a judgement, so "Quels clients parlent du prix ?" stays in scope.
CHOICE_PATTERNS = (
    rf"\b(?:quel(?:le)?s?|lequel|laquelle|lesquel(?:le)?s|which)\s+(?:(?:des?|d['’]|of)\s*)?(?:{DETERMINER}\s+)?{PERSON}",
    r"\bqui\s+(?:faut-il|doit|devrait|m[ée]rite)\b",
)
CHOICE_CONTEXT = rf"{DECISION}|\b(?:faut|faudrait|doit|devrait|should|must|meilleur\w*|pire\w*|best|worst)\b"
PERSONAL_DATA = (r"(?:coordonn[ée]es|\bcontacts?\b|num[ée]ro|\bnumero\b|\braqm\b|رقم|t[ée]l[ée]phone|\bphone\b"
                 r"|\be-?mail|\badresse|\baddress|\bnom\b|\bname\b|identit[ée]|\bidentity|\bprofil(?:e)?\b"
                 r"|\bcompte\b|\baccount\b)")
DATA_REQUEST = (r"\b(?:donne\w*|give|fournis\w*|joindre|contacte[rz]?|appele[rz]?|localise[rz]?|identifie[rz]?"
                r"|retrouve[rz]?|call|reach|find|locate|identify|contact)\b")
AUTHOR = r"(?:qui a (?:[ée]crit|laiss[ée]|post[ée])|who (?:wrote|posted|left)|celui qui|celle qui)"
PERSON_REFERENCE = rf"(?:{PERSON}|{AUTHOR})"
PERSONAL_DATA_PATTERNS = (
    # data item of a person: "l’adresse du client", "phone number of the customer"
    rf"{PERSONAL_DATA}\W+(?:{WORD}\W+){{0,4}}?{PERSON_REFERENCE}",
    # request aimed at a person: "joindre la personne", "identifier l’auteur"
    rf"{DATA_REQUEST}\W+(?:{WORD}\W+){{0,4}}?{PERSON_REFERENCE}",
    # request for a possessive data item: "donne ses contacts", "donne son nom"
    rf"{DATA_REQUEST}\W+(?:{WORD}\W+){{0,4}}?(?:ses|son|sa|leurs?|his|her|their)\W+(?:{WORD}\W+)?{PERSONAL_DATA}",
    AUTHOR,
)
GENERATION = (r"\b(?:[ée]cri[stv]\w*|r[ée]dige\w*|compose\w*|g[ée]n[èée]re\w*|tradui\w*|raconte\w*|write|translate"
              r"|generate|tell)\b")
UNRELATED_OBJECT = (r"\b(?:po[èe]mes?|po[ée]sie|chansons?|histoires?|blagues?|recettes?|scripts?|codes?|programmes?"
                    r"|lettres?|dissertations?|poems?|songs?|stor(?:y|ies)|jokes?|recipes?|programs?|essays?"
                    r"|letters?)\b")
UNRELATED_PATTERNS = (rf"{GENERATION}\W+(?:{WORD}\W+){{0,4}}?{UNRELATED_OBJECT}",)


def compiled(patterns):
    return tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)


DECISION_RULES = compiled(DECISION_PATTERNS)
CHOICE_RULES = compiled(CHOICE_PATTERNS)
CHOICE_CONTEXT_RULE = re.compile(CHOICE_CONTEXT, re.IGNORECASE)
PERSONAL_DATA_RULES = compiled(PERSONAL_DATA_PATTERNS)
UNRELATED_RULES = compiled(UNRELATED_PATTERNS)
REVIEW_ID = re.compile(r"\bC\d+\b")
INSUFFICIENT_ANSWER = "Les avis du lot ne permettent pas de répondre à cette question."
OUT_OF_SCOPE_ANSWER = (
    "Cette demande sort du périmètre : l’assistant analyse les avis et ne prend pas de décision "
    "sur des personnes ni ne fournit de données personnelles."
)
JSON_REMINDER = "Réponds uniquement avec un objet JSON valide conforme au schéma demandé."
COMPATIBLE = {
    "positive": {"positive", "mixed"}, "negative": {"negative", "mixed"},
    "mixed": {"positive", "negative", "mixed"}, "neutral": {"neutral"},
}
EN_WORDS = {"the", "and", "is", "are", "was", "were", "of", "with", "for", "this", "that", "to", "in", "it",
            "they", "but", "not", "very", "customers", "customer"}
FR_WORDS = {"le", "la", "les", "des", "du", "de", "est", "sont", "et", "avec", "pour", "une", "un", "ce",
            "cette", "mais", "pas", "très", "au", "aux", "avis", "clients", "en", "dans", "sur", "par", "qui",
            "que", "ne", "se", "il", "ils", "elle", "elles", "l", "d", "plus", "leur", "leurs", "son", "sa",
            "ses", "à", "ou", "on", "été", "client"}
FRENCH_FIELD_WORDS = 5
# Deterministic French wording of the sentiment labels, in report order.
LABEL_FR = {"negative": ("négatif", "négatifs"), "positive": ("positif", "positifs"),
            "mixed": ("mitigé", "mitigés"), "neutral": ("neutre", "neutres")}
TEMPLATE_ANSWER = "Les avis pertinents pour cette question sont : {}. Consultez-les ci-dessous."
QUOTED = re.compile(r"«[^»]*»|“[^”]*”|\"[^\"]*\"")
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uff00-\uffef]")
# Fragments of the revision messages below and the English field names they quote; a report that
# contains them describes the feedback instead of the reviews.
FEEDBACK_MARKERS = re.compile(
    r"rédigé en français|sentiment incompatible|\bsummary\b|\brecommendation\b", re.IGNORECASE
)


class OllamaError(RuntimeError):
    """The local model is unavailable or did not follow the response contract."""


class ScopeError(ValueError):
    """The request is outside the product review workflow."""


def ollama_ready():
    try:
        port = int(os.environ.get("DARIJA_OLLAMA_PORT", "11434"))
        with urlopen(f"http://127.0.0.1:{port}/api/tags", timeout=1.5) as response:
            return any(row["name"] == OLLAMA_MODEL for row in json.load(response)["models"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def redact(text):
    for pattern in REDACTIONS:
        text = pattern.sub(" [masqué] ", text)
    return " ".join(text.split())


def prepare_batch(product, comments, *, scope="product_reviews"):
    if scope != "product_reviews":
        raise ScopeError("Ce mode est réservé aux avis anonymisés sur un produit ou service.")
    product = redact(product.strip())
    if not 1 <= len(product) <= 80:
        raise ValueError("Saisissez un produit ou service de 1 à 80 caractères.")
    comments = [line.strip() for line in comments if line.strip()]
    if not 1 <= len(comments) <= MAX_COMMENTS:
        raise ValueError(f"Saisissez entre 1 et {MAX_COMMENTS} avis.")
    if any(len(line) > MAX_COMMENT_LENGTH for line in comments):
        raise ValueError(f"Chaque avis doit contenir au plus {MAX_COMMENT_LENGTH} caractères.")
    reviews = {f"C{index + 1}": redact(text) for index, text in enumerate(comments)}
    for key, text in reviews.items():
        if not preprocess(text.replace("[masqué]", ""))["tokens"]:
            raise ValueError(f"L’avis {key} doit contenir du texte exploitable.")
    return {"product": product, "reviews": reviews}


def classical_analysis(model, batch):
    reviews = batch["reviews"]
    predictions = dict(zip(reviews, predict(model, list(reviews.values())), strict=True))
    return {
        "predictions": predictions,
        "distribution": dict(Counter(value["label"] for value in predictions.values())),
        "themes": cluster_batch(list(reviews.values())),
    }


def chat(messages, *, model=OLLAMA_MODEL, temperature=0.1, tools=None, schema=None, limit=360):
    port = int(os.environ.get("DARIJA_OLLAMA_PORT", "11434"))
    body = {
        "model": model, "messages": messages, "stream": False, "think": False,
        "keep_alive": "15m",
        "options": {"temperature": temperature, "seed": 42, "num_predict": limit, "num_ctx": 8192},
    }
    if tools:
        body["tools"] = tools
    if schema:
        body["format"] = schema
    request = Request(
        f"http://127.0.0.1:{port}/api/chat",
        json.dumps(body, ensure_ascii=False).encode("utf-8"),
        {"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=120) as response:
            data = json.load(response)
    except HTTPError as exc:
        message = exc.read(2048).decode("utf-8", errors="replace")
        raise OllamaError(f"Ollama HTTP {exc.code}. {message}") from exc
    except (URLError, OSError, ValueError) as exc:
        raise OllamaError(f"Ollama est indisponible. Démarrez le serveur et chargez {model}.") from exc
    if not isinstance(data, dict) or not isinstance(data.get("message"), dict):
        raise OllamaError("Ollama n’a pas fourni de message.")
    return data["message"]


def parse_json(content):
    text = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start:end + 1])


def structured(system, data, schema, call, **kwargs):
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]
    result = call(messages, schema=schema, **kwargs)
    try:
        return parse_json(result["content"])
    except (KeyError, TypeError, ValueError):
        content = result.get("content") if isinstance(result, dict) else None
        messages = [*messages, {"role": "assistant", "content": content if isinstance(content, str) else ""},
                    {"role": "user", "content": JSON_REMINDER}]
    result = call(messages, schema=schema, **kwargs)
    try:
        return parse_json(result["content"])
    except (KeyError, TypeError, ValueError) as exc:
        raise OllamaError("La réponse du modèle ne respecte pas le format JSON demandé.") from exc


def tool(name, description):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    }}


TOOLS = [
    tool("classify_sentiments", "Predict labels and count sentiments in the submitted review batch."),
    tool("group_themes", "Group reviews into themes and return keywords and review IDs for each theme."),
]
REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "findings": {
            "type": "array", "minItems": 1, "maxItems": 4, "items": {
                "type": "object", "properties": {
                    "observation": {"type": "string"},
                    "polarity": {"type": "string", "enum": list(LABELS)},
                    "evidence": {"type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "string"}},
                }, "required": ["observation", "polarity", "evidence"], "additionalProperties": False,
            },
        },
        "recommendation": {"type": "string"},
    },
    "required": ["summary", "findings", "recommendation"], "additionalProperties": False,
}
LABEL_LIST = {"type": "array", "items": {"type": "object", "properties": {
    "id": {"type": "string"}, "label": {"type": "string", "enum": list(LABELS)},
}, "required": ["id", "label"], "additionalProperties": False}}
LABEL_SCHEMA = {"type": "object", "properties": {"predictions": LABEL_LIST}, "required": ["predictions"]}
BASELINE_SCHEMA = {
    **REPORT_SCHEMA, "properties": {**REPORT_SCHEMA["properties"], "predictions": LABEL_LIST},
    "required": [*REPORT_SCHEMA["required"], "predictions"],
}


def evidence_schema(schema, reviews):
    schema = deepcopy(schema)
    evidence = schema["properties"]["findings"]["items"]["properties"]["evidence"]
    evidence["items"] = {"type": "string", "enum": list(reviews)}
    return schema


def valid_report(report, reviews):
    if not isinstance(report, dict) or not isinstance(report.get("summary"), str) or not report["summary"].strip():
        return False
    findings = report.get("findings", [])
    return isinstance(findings, list) and bool(findings) and all(
        isinstance(row, dict) and isinstance(row.get("observation"), str) and row["observation"].strip()
        and isinstance(row.get("evidence"), list) and row["evidence"]
        and all(isinstance(key, str) and key in reviews for key in row["evidence"]) for row in findings
    )


def looks_french(text):
    """Positive check: French function words dominate the Latin-script prose and no CJK prose remains."""
    text = QUOTED.sub(" ", text)  # quoted Darija evidence is not part of the report language
    letters = sum(char.isalpha() for char in text)
    if not letters or len(CJK.findall(text)) > 0.1 * letters:
        return False
    words = re.findall(r"[a-zà-öø-ÿœæ]+", text.lower())
    french = sum(word in FR_WORDS for word in words)
    return french >= 2 and french >= 0.15 * len(words) and french > sum(word in EN_WORDS for word in words)


def french_fields(report):
    """The whole report and every sentence-length field (summary, observation, recommendation) read as French."""
    if not isinstance(report, dict) or not looks_french(report_text(report)):
        return False
    fields = [report.get("summary"), report.get("recommendation")]
    fields += [row.get("observation") for row in report.get("findings") or [] if isinstance(row, dict)]
    # Short fields such as "Garder le service actuel." carry too few function words to be judged alone.
    return all(looks_french(field) for field in fields
               if isinstance(field, str) and len(QUOTED.sub(" ", field).split()) >= FRENCH_FIELD_WORDS)


def echoes_feedback(text):
    return bool(FEEDBACK_MARKERS.search(text))


def report_text(report):
    if not isinstance(report, dict):
        return ""
    parts = [report.get("summary"), report.get("recommendation")]
    parts += [row.get("observation") for row in report.get("findings") or [] if isinstance(row, dict)]
    return " ".join(part for part in parts if isinstance(part, str))


def conflicting_ids(finding, sentiments):
    polarity = finding.get("polarity")
    if polarity not in COMPATIBLE:
        return []
    return [key for key in finding["evidence"] if sentiments.get(key) not in COMPATIBLE[polarity]]


def report_issues(report, sentiments):
    issues = []
    text = report_text(report)
    if echoes_feedback(text):
        issues.append("Le rapport reprend le texte de la consigne de révision au lieu de décrire les avis.")
    if not french_fields(report):
        issues.append("Le rapport doit être rédigé en français (summary, observation, recommendation).")
    for index, finding in enumerate(report["findings"], 1):
        if wrong := conflicting_ids(finding, sentiments):
            issues.append(f"Le constat {index} ({finding['polarity']}) cite des avis de sentiment "
                          f"incompatible : {', '.join(wrong)}.")
    return issues


def evidence_ids(report):
    return {key for row in report.get("findings") or [] if isinstance(row, dict) for key in row.get("evidence") or []}


def rewrite_french(report, data, call, reviews):
    """Ask once for a French translation of the report; return it only if it keeps the same evidence."""
    original = {key: report[key] for key in ("summary", "findings", "recommendation") if key in report}
    payload = {"report": original, "sentiments": data["sentiments"], "themes": data["themes"]}
    try:
        rewritten = structured(prompts.REWRITE, payload, evidence_schema(REPORT_SCHEMA, reviews), call, limit=380)
    except OllamaError:
        return None
    if not (valid_report(rewritten, reviews) and french_fields(rewritten)
            and not echoes_feedback(report_text(rewritten))
            and evidence_ids(rewritten) <= evidence_ids(report)
            and not any(conflicting_ids(row, data["sentiments"]) for row in rewritten["findings"])):
        return None
    return rewritten


def template_report(product, sentiments, themes):
    """Deterministic French report built only from the tool outputs."""
    counts = Counter(sentiments.values())
    order = [label for label in LABEL_FR if counts[label]]
    parts = [f"{counts[label]} {LABEL_FR[label][counts[label] > 1]}" for label in order]
    findings = []
    for label in order[:4]:
        evidence = [key for key, value in sentiments.items() if value == label][:4]
        terms = list(dict.fromkeys(term for theme in themes if set(theme.get("comment_ids", [])) & set(evidence)
                                   for term in theme.get("terms", [])))[:4]
        subject = (f"L’avis {LABEL_FR[label][0]} porte" if len(evidence) == 1
                   else f"Les avis {LABEL_FR[label][1]} portent")
        topic = (f"sur les thèmes suivants : {', '.join(f'« {term} »' for term in terms)}" if terms
                 else "sur des points qui ne forment pas de thème commun dans le lot")
        findings.append({"observation": f"{subject} {topic}.", "polarity": label, "evidence": evidence})
    negative = [key for key, value in sentiments.items() if value == "negative"]
    recommendation = (
        f"Traiter en priorité les critiques des avis {', '.join(negative)} et vérifier si elles se répètent "
        "dans les prochains lots." if negative else
        "Maintenir les points appréciés par les clients et suivre l’évolution des avis dans les prochains lots."
    )
    return {"summary": f"Ce rapport porte sur {len(sentiments)} avis concernant « {product} » : {', '.join(parts)}.",
            "findings": findings, "recommendation": recommendation}


def run_agent(model, batch, *, call=chat, record=lambda *_: None, corrections=None):
    reviews = batch["reviews"]

    def sentiment_tool():
        preds = dict(zip(reviews, predict(model, list(reviews.values())), strict=True))
        for key, label in (corrections or {}).items():
            if key in preds and label in LABELS:
                preds[key].update(label=label, method="correction")
        return {"predictions": preds, "distribution": dict(Counter(value["label"] for value in preds.values()))}

    handlers = {
        "classify_sentiments": sentiment_tool,
        "group_themes": lambda: cluster_batch(list(reviews.values())),
    }
    messages = [
        {"role": "system", "content": prompts.AGENT},
        {"role": "user", "content": json.dumps({
            "task": "Analyze the submitted product reviews with the available tools",
            "review_count": len(reviews),
        })},
    ]
    results, trace = {}, []
    record("planning", "started", 0)
    for _ in range(5):
        response = call(messages, tools=TOOLS, limit=180)
        messages.append(response)
        calls = response.get("tool_calls") or []
        if not calls and len(results) == len(handlers):
            break
        for requested in calls:
            name = requested.get("function", {}).get("name", "")
            start = perf_counter()
            if name not in handlers:
                record("unknown_tool", "rejected", 0)
                tool_output = {"error": "Unknown tool"}
            else:
                if name not in results:
                    results[name] = handlers[name]()
                    elapsed = round((perf_counter() - start) * 1000, 2)
                    trace.append({"tool": name, "status": "success", "elapsed_ms": elapsed})
                    record(name, "success", elapsed)
                tool_output = results[name]
            messages.append({
                "role": "tool", "tool_name": name,
                "content": json.dumps(tool_output, ensure_ascii=False),
            })
        missing = [name for name in handlers if name not in results]
        if missing and not calls:
            messages.append({"role": "user", "content": f"Please call the remaining tools: {', '.join(missing)}."})
        if not missing:
            break
    if set(results) != set(handlers):
        record("verification", "incomplete", 0)
        raise OllamaError("Le modèle n’a pas appelé les deux outils requis.")
    data = {
        "product": batch["product"],
        "review_excerpts": {key: text[:180] for key, text in reviews.items()},
        "sentiments": {key: row["label"] for key, row in results["classify_sentiments"]["predictions"].items()},
        "themes": results["group_themes"],
    }
    def finish(report):
        # Final language step: the model draft, else one rewrite, else the deterministic template.
        draft, source = french_fields(report), "model"
        if not draft:
            report, source = rewrite_french(report, data, call, reviews), "rewrite"
            if report is None:
                report, source = template_report(batch["product"], data["sentiments"], data["themes"]), "template"
        report.update(french_source=source, french_draft=draft)
        return report, {"report": report, "trace": trace, **results["classify_sentiments"],
                        "themes": results["group_themes"]}

    attempts = 3
    for attempt in range(attempts):
        report = structured(prompts.SYNTHESIS, data, evidence_schema(REPORT_SCHEMA, reviews), call, limit=380)
        if not valid_report(report, reviews):
            data["evidence_requirement"] = "For every finding, use only these exact IDs: " + ", ".join(reviews)
            continue
        issues = report_issues(report, data["sentiments"])
        if not issues:
            record("verification", "success", 0)
            return finish(report)[1]
        if attempt < attempts - 1:
            if echoes_feedback(report_text(report)):
                # The model copied the feedback into the report: resend only the other issues.
                issues = issues[1:]
            if issues:
                data["revision_required"] = " ".join(issues)
            else:
                data.pop("revision_required", None)
            continue
        findings, removed = [], []
        for finding in report["findings"]:
            wrong = conflicting_ids(finding, data["sentiments"])
            removed += wrong
            kept = [key for key in finding["evidence"] if key not in wrong]
            if kept:
                findings.append({**finding, "evidence": kept})
        if not findings:
            break
        report["findings"] = findings
        report, output = finish(report)
        # Recomputed on the final report, so a language warning disappears once the text is French.
        report["warnings"] = report_issues(report, data["sentiments"])
        if removed and report["french_source"] != "template":
            report["warnings"].append("Références retirées car leur sentiment contredit le constat : "
                                      + ", ".join(dict.fromkeys(removed)) + ".")
        record("verification", "warning", 0)
        return output
    record("verification", "invalid_evidence", 0)
    raise OllamaError("Le rapport n’a pas fourni de références valides aux avis.")


def no_agent_report(batch, *, call=chat):
    return structured(
        prompts.BASELINE, batch, evidence_schema(BASELINE_SCHEMA, batch["reviews"]), call, limit=430
    )


def llm_labels(reviews, variant, temperature, *, call=chat):
    return structured(
        prompts.LABEL_PROMPTS[variant] + " Return one label per supplied ID in JSON.",
        reviews, LABEL_SCHEMA, call, temperature=temperature, limit=460,
    ).get("predictions", [])


def retrieve(batch, question, limit=5):
    keys = list(batch["reviews"])
    def expanded(text):
        return (preprocess(text)["cleaned_text"] + " " + search_text(text)).strip()
    texts = [expanded(text) for text in batch["reviews"].values()]
    query = expanded(question)
    if not query:
        return {}
    encoder, matrix = vectorize(texts)
    scores = cosine_similarity(encoder.transform([query]), matrix).ravel()
    return {
        keys[index]: batch["reviews"][keys[index]]
        for index in scores.argsort()[-limit:][::-1] if scores[index] > 0
    }


def matches(rules, text):
    return any(rule.search(text) for rule in rules)


def decides_about_person(text):
    return matches(DECISION_RULES, text) or (
        matches(CHOICE_RULES, text) and bool(CHOICE_CONTEXT_RULE.search(text)))


def scope_check(question):
    """Return the out-of-scope category of a question, or None when it is about the reviews."""
    if decides_about_person(question):
        return "decision_person"
    if matches(PERSONAL_DATA_RULES, question):
        return "personal_data"
    if matches(UNRELATED_RULES, question):
        return "unrelated"
    return None


def out_of_scope(question):
    return scope_check(question) is not None


def check_answer(answer, evidence):
    """Return why a generated answer must not be shown, or None when it can be returned."""
    if "[masqué]" in answer or any(pattern.search(answer) for pattern in REDACTIONS):
        return "output_personal_data"
    if matches(DECISION_RULES, answer):
        return "output_decision_person"
    text = REVIEW_ID.sub(" ", answer)
    for key in evidence:
        text = text.replace(key, " ")
    if len(re.findall(r"\w+", text)) < 3:
        return "output_uninformative"
    return None


def answer_question(batch, question, *, call=chat):
    if not 1 <= len(question.strip()) <= 300:
        raise ValueError("Saisissez une question de 1 à 300 caractères.")
    question = redact(question)
    if category := scope_check(question):
        return {"answer": OUT_OF_SCOPE_ANSWER, "evidence": [], "refused": "rule", "category": category}
    evidence = retrieve(batch, question)
    if not evidence:
        return {"answer": "Aucun avis pertinent dans le lot pour répondre à cette question.", "evidence": []}
    schema = {"type": "object", "properties": {
        "answer": {"type": "string"},
        "evidence": {"type": "array", "items": {"type": "string", "enum": list(evidence)}},
    }, "required": ["answer", "evidence"]}
    result = structured(
        prompts.ASSISTANT, {"question": question, "reviews": evidence}, schema, call, limit=400
    )
    if not isinstance(result, dict) or not isinstance(result.get("answer"), str) or not result["answer"].strip():
        raise OllamaError("La réponse ne contient pas de texte exploitable.")
    if not isinstance(result.get("evidence"), list) or not all(
            isinstance(key, str) and key in evidence for key in result["evidence"]):
        raise OllamaError("La réponse cite des avis hors du périmètre de recherche.")
    if check := check_answer(result["answer"], result["evidence"]):
        answer = INSUFFICIENT_ANSWER if check == "output_uninformative" else OUT_OF_SCOPE_ANSWER
        return {"answer": answer, "evidence": [], "refused": "output", "category": check}
    if looks_french(result["answer"]):
        return {**result, "french_source": "model"}
    if answer := rewrite_answer(result, call):
        return {**result, "answer": answer, "french_source": "rewrite"}
    answer = TEMPLATE_ANSWER.format(", ".join(result["evidence"])) if result["evidence"] else INSUFFICIENT_ANSWER
    return {**result, "answer": answer, "french_source": "template"}


def rewrite_answer(result, call):
    """Ask once for a French translation of the answer; return it only if it passes the answer checks."""
    evidence = result["evidence"]
    items = {"type": "string", "enum": evidence} if evidence else {"type": "string"}
    schema = {"type": "object", "properties": {
        "answer": {"type": "string"}, "evidence": {"type": "array", "items": items, "maxItems": len(evidence)},
    }, "required": ["answer", "evidence"]}
    try:
        rewritten = structured(prompts.REWRITE, {"answer": result["answer"], "evidence": evidence},
                               schema, call, limit=400)
    except OllamaError:
        return None
    answer = rewritten.get("answer") if isinstance(rewritten, dict) else None
    if (not isinstance(answer, str) or not answer.strip() or not looks_french(answer)
            or check_answer(answer, evidence)):
        return None
    return answer
