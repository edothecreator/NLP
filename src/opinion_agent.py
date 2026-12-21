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
from src.datasets import LABELS
from src.experiment import predict
from src.preprocessing import preprocess
from src.review_language import search_text
from src.themes import cluster_batch, vectorize

OLLAMA_MODEL = os.environ.get("DARIJA_OLLAMA_MODEL", "qwen3:1.7b")
MAX_COMMENTS = 30
MAX_COMMENT_LENGTH = 400
REDACTIONS = (
    re.compile(r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b"),
    re.compile(r"(?<!\w)\+?\d(?:[ .()-]*\d){7,}(?!\w)"),
    re.compile(r"https?://\S+|www\.\S+|(?<!\w)@\w+", re.IGNORECASE),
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


def structured(system, data, schema, call, **kwargs):
    result = call(
        [{"role": "system", "content": system},
         {"role": "user", "content": json.dumps(data, ensure_ascii=False)}],
        schema=schema,
        **kwargs,
    )
    try:
        return json.loads(result["content"])
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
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
                    "evidence": {"type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "string"}},
                }, "required": ["observation", "evidence"], "additionalProperties": False,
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
    for _ in range(2):
        report = structured(prompts.SYNTHESIS, data, evidence_schema(REPORT_SCHEMA, reviews), call, limit=380)
        if valid_report(report, reviews):
            record("verification", "success", 0)
            return {"report": report, "trace": trace, **results["classify_sentiments"], "themes": results["group_themes"]}
        data["evidence_requirement"] = "For every finding, use only these exact IDs: " + ", ".join(reviews)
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


def answer_question(batch, question, *, call=chat):
    if not 1 <= len(question.strip()) <= 300:
        raise ValueError("Saisissez une question de 1 à 300 caractères.")
    question = redact(question)
    evidence = retrieve(batch, question)
    if not evidence:
        return {"answer": "Aucun avis pertinent dans le lot pour répondre à cette question.", "evidence": []}
    schema = {"type": "object", "properties": {
        "answer": {"type": "string"},
        "evidence": {"type": "array", "items": {"type": "string", "enum": list(evidence)}},
    }, "required": ["answer", "evidence"]}
    result = structured(
        prompts.ASSISTANT, {"question": question, "reviews": evidence}, schema, call, limit=220
    )
    if not isinstance(result, dict) or not isinstance(result.get("answer"), str) or not result["answer"].strip():
        raise OllamaError("La réponse ne contient pas de texte exploitable.")
    if not isinstance(result.get("evidence"), list) or not all(
            isinstance(key, str) and key in evidence for key in result["evidence"]):
        raise OllamaError("La réponse cite des avis hors du périmètre de recherche.")
    return result
