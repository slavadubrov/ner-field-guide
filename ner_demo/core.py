"""Exact occurrence scoring. Offsets are Python Unicode indices, [start, end)."""

import hashlib
import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

LABELS = ["person", "organization", "location"]


class Span(TypedDict):
    """One name in a text: `text[start:end]` of the document is `text`."""

    start: int
    end: int
    text: str
    label: str
    score: NotRequired[float]  # the model's own confidence


class Document(TypedDict):
    """A text with the names that a recognizer should find."""

    document_id: str
    text: str
    entities: list[Span]


class Record(TypedDict):
    """What a recognizer returned for one document."""

    document_id: str
    status: Literal["ok", "error", "skipped"]
    entities: list[Any]  # spans as returned; the scorer checks each of them
    latency_ms: NotRequired[float | None]
    error: NotRequired[str]
    provenance: NotRequired[dict[str, Any]]  # the full record of an LLM call


class Counts(TypedDict):
    """Exact matches (tp), wrong spans (fp), missed names (fn), and the scores."""

    tp: int
    fp: int
    fn: int
    support: int
    precision: float
    recall: float
    f1: float


type SpanKey = tuple[int, int, str]  # start, end, label


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def validate_span(text: str, entity: Any, labels: Sequence[str]) -> SpanKey:
    if not isinstance(entity, dict):
        raise ValueError("span must be an object")
    start, end = entity.get("start"), entity.get("end")
    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= len(text)
    ):
        raise ValueError("invalid offsets")
    if not isinstance(entity.get("label"), str) or entity["label"] not in labels:
        raise ValueError("unknown label")
    if entity.get("text") != text[start:end]:
        raise ValueError("span text does not match source")
    return start, end, entity["label"]


def validate_documents[D: Document](
    documents: Sequence[D], labels: Sequence[str]
) -> dict[str, D]:
    """Check every labelled span and return the documents by ID."""
    if (
        not labels
        or any(not isinstance(label, str) or not label for label in labels)
        or len(labels) != len(set(labels))
    ):
        raise ValueError("labels must be unique nonempty strings")
    by_id = {}
    for doc in documents:
        doc_id = doc["document_id"]
        if not isinstance(doc_id, str) or not doc_id or doc_id in by_id:
            raise ValueError("missing or duplicate document ID")
        if not isinstance(doc["text"], str) or not isinstance(doc["entities"], list):
            raise ValueError("invalid document")
        keys = [validate_span(doc["text"], e, labels) for e in doc["entities"]]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate gold occurrence")
        by_id[doc_id] = doc
    if not by_id:
        raise ValueError("empty evaluation dataset")
    return by_id


def load_bundle(path: Path) -> dict[str, Any]:
    """Read a dataset file and check its documents against the manifest hash.

    A file without `documents_sha256` gets one, so you do not need to compute it.
    """
    bundle = json.loads(path.read_text(encoding="utf-8"))
    actual = digest(bundle["documents"])
    if bundle["manifest"].setdefault("documents_sha256", actual) != actual:
        raise ValueError(f"{path}: documents do not match the manifest hash")
    return bundle


def prf(tp: int, fp: int, fn: int) -> Counts:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return Counts(
        tp=tp,
        fp=fp,
        fn=fn,
        support=tp + fn,
        precision=p,
        recall=r,
        f1=2 * p * r / (p + r) if p + r else 0.0,
    )


def _index_records(
    gold: dict[str, Document], records: Sequence[Record]
) -> dict[str, Record]:
    results: dict[str, Record] = {}
    for row in records:
        key = row["document_id"]
        if key not in gold or key in results:
            raise ValueError("extra or duplicate prediction document")
        if row["status"] not in {"ok", "error", "skipped"}:
            raise ValueError("unknown result status")
        if not isinstance(row["entities"], list):
            raise ValueError("entities must be a list")
        results[key] = row
    return results


def score(
    documents: Sequence[Document], records: Sequence[Record], labels: Sequence[str]
) -> dict[str, Any]:
    """Missing/failed/skipped documents remain FN; duplicate spans add FP.

    Unknown/duplicate result document IDs are protocol errors, never silently
    scored. Invalid predictions add FP and cannot match gold. Headline metrics
    are withheld if any planned document did not produce a valid complete result.
    """
    gold = validate_documents(documents, labels)
    results = _index_records(gold, records)
    counts = {label: [0, 0, 0] for label in labels}
    invalid = completed = failed = valid_docs = 0
    for doc_id, doc in gold.items():
        target = Counter(validate_span(doc["text"], e, labels) for e in doc["entities"])
        row = results.get(doc_id, {"status": "skipped", "entities": []})
        completed += row["status"] == "ok"
        failed += row["status"] == "error"
        predicted = Counter()
        bad = 0
        # Preserve partial predictions on errors too: they can add FP, but not TP.
        for entity in row["entities"]:
            try:
                key = validate_span(doc["text"], entity, labels)
                if row["status"] == "ok":
                    predicted[key] += 1
                else:
                    counts[key[2]][1] += 1
            except ValueError:
                bad += 1
                label = entity.get("label") if isinstance(entity, dict) else None
                if isinstance(label, str) and label in counts:
                    counts[label][1] += 1
                else:
                    invalid += 1
        valid_docs += row["status"] == "ok" and bad == 0
        for key in target.keys() | predicted.keys():
            tp = min(target[key], predicted[key])
            c = counts[key[2]]
            c[0] += tp
            c[1] += predicted[key] - tp
            c[2] += target[key] - tp
    per_label = {label: prf(*c) for label, c in counts.items()}
    total = [sum(c[i] for c in counts.values()) for i in range(3)]
    total[1] += invalid
    micro = prf(*total)
    macro = {
        k: sum(m[k] for m in per_label.values()) / len(labels)
        for k in ("precision", "recall", "f1")
    }
    return dict(
        micro=micro,
        macro=macro,
        per_label=per_label,
        headline=micro if valid_docs == len(gold) else None,
        planned_documents=len(gold),
        attempted_documents=completed + failed,
        completed_documents=completed,
        failed_documents=failed,
        missing_documents=len(gold) - completed - failed,
        # Scored: completed with every predicted span valid.
        valid_documents=valid_docs,
        completion=completed / len(gold),
        scoring_coverage=valid_docs / len(gold),
        unknown_label_fp=invalid,
    )


def f1_interval(
    documents: Sequence[Document],
    records: Sequence[Record],
    labels: Sequence[str],
    samples: int = 1000,
    seed: int = 0,
) -> tuple[float, float] | None:
    """95% percentile bootstrap interval of micro F1, resampling documents.

    The fixed seed draws the same document resamples for every model, so the
    intervals of models scored on one dataset are comparable.
    """
    gold = validate_documents(documents, labels)
    rows = _index_records(gold, records)
    counts = [
        [
            score([doc], [rows[key_id]] if key_id in rows else [], labels)["micro"][key]
            for key in ("tp", "fp", "fn")
        ]
        for key_id, doc in gold.items()
    ]
    rng = random.Random(seed)
    totals = [
        list(map(sum, zip(*rng.choices(counts, k=len(counts))))) for _ in range(samples)
    ]
    # F1 is undefined for a resample with no gold and no predicted spans.
    f1 = sorted(prf(*t)["f1"] for t in totals if any(t))
    if not f1:
        return None
    return f1[int(0.025 * len(f1))], f1[int(0.975 * len(f1)) - 1]


def smoke_documents() -> list[Document]:
    """Three short documents for the offline check: a repeated name, non-ASCII, no name."""
    return [
        {
            "document_id": "smoke:repeat",
            "text": "John met John.",
            "entities": [
                {"start": 0, "end": 4, "text": "John", "label": "person"},
                {"start": 9, "end": 13, "text": "John", "label": "person"},
            ],
        },
        {
            "document_id": "smoke:unicode",
            "text": "Zoë works at Microsoft in Paris.",
            "entities": [
                {"start": 0, "end": 3, "text": "Zoë", "label": "person"},
                {"start": 13, "end": 22, "text": "Microsoft", "label": "organization"},
                {"start": 26, "end": 31, "text": "Paris", "label": "location"},
            ],
        },
        {"document_id": "smoke:empty", "text": "Nothing to extract!", "entities": []},
    ]


def example_documents() -> list[Document]:
    """English, German, and Russian functional examples; not a benchmark.

    Each has a repeated organization, a short repeated person mention, and
    non-ASCII text, so offsets must be Python character indices.
    """
    return [
        {
            "document_id": "example:en",
            "text": "Angela Merkel visited Siemens in Munich. "
            "Later, Merkel met engineers from Siemens.",
            "entities": [
                {"start": 0, "end": 13, "text": "Angela Merkel", "label": "person"},
                {"start": 22, "end": 29, "text": "Siemens", "label": "organization"},
                {"start": 33, "end": 39, "text": "Munich", "label": "location"},
                {"start": 48, "end": 54, "text": "Merkel", "label": "person"},
                {"start": 74, "end": 81, "text": "Siemens", "label": "organization"},
            ],
        },
        {
            "document_id": "example:de",
            "text": "Angela Merkel besuchte Siemens in München. "
            "Später traf Merkel Ingenieure von Siemens.",
            "entities": [
                {"start": 0, "end": 13, "text": "Angela Merkel", "label": "person"},
                {"start": 23, "end": 30, "text": "Siemens", "label": "organization"},
                {"start": 34, "end": 41, "text": "München", "label": "location"},
                {"start": 55, "end": 61, "text": "Merkel", "label": "person"},
                {"start": 77, "end": 84, "text": "Siemens", "label": "organization"},
            ],
        },
        {
            "document_id": "example:ru",
            "text": "Ангела Меркель посетила Siemens в Мюнхене. "
            "Позже Меркель встретилась с инженерами Siemens.",
            "entities": [
                {"start": 0, "end": 14, "text": "Ангела Меркель", "label": "person"},
                {"start": 24, "end": 31, "text": "Siemens", "label": "organization"},
                {"start": 34, "end": 41, "text": "Мюнхене", "label": "location"},
                {"start": 49, "end": 56, "text": "Меркель", "label": "person"},
                {"start": 82, "end": 89, "text": "Siemens", "label": "organization"},
            ],
        },
    ]
