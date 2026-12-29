"""Score adapters on the same pinned documents, labels, and scoring rules."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ner_demo.core import (
    LABELS,
    Document,
    Record,
    digest,
    f1_interval,
    load_bundle,
    score,
    smoke_documents,
    validate_documents,
)
from ner_demo.models import RULES, Recognizer, load_advice, make_runner
from ner_demo.registry import MODELS
from ner_demo.report import table

# Adapters whose output depends on a span-score threshold.
THRESHOLDED = {"gliner", "gliner-bi", "gliner2"}
PACKAGES = [
    "ner-field-guide",
    "gliner",
    "gliner2",
    "torch",
    "transformers",
    "huggingface-hub",
    "onnx",
    "onnxruntime",
    "openai",
]


class Refused(Exception):
    """The options would break a rule of the comparison."""


def predict(recognizer: Recognizer, document: Document) -> Record:
    """Run the recognizer on one document. An error fails the document, not the run."""
    record: Record = dict(
        document_id=document["document_id"],
        status="error",
        entities=[],
        latency_ms=None,
    )
    start = time.perf_counter()
    try:
        found = recognizer(document["text"])
        if isinstance(found, dict):
            # An LLM record that finished but had bad spans is scored like any
            # adapter output: the rejected spans reach the scorer as false
            # positives. Refusals, truncated output, and API errors (no span
            # attached) fail the document.
            record["provenance"] = found
            rejected = [r["entity"] for r in found["rejected"] if "entity" in r]
            finished = found["status"] == "ok" or (
                found["status"] == "invalid" and len(rejected) == len(found["rejected"])
            )
            record["entities"] = found["entities"] + rejected
            record["status"] = "ok" if finished else "error"
        else:
            record["entities"] = found
            record["status"] = "ok"
    except Exception as exc:
        # Provider errors may contain request text or credentials.
        record["error"] = type(exc).__name__
    record["latency_ms"] = 1000 * (time.perf_counter() - start)
    return record


def evaluate(
    documents: Sequence[Document],
    labels: Sequence[str],
    factory: Callable[[], Recognizer],
    repeats: int = 3,
    warmups: int = 1,
) -> dict[str, Any]:
    """Load one recognizer, run it on every document `repeats` times, and score it."""
    if repeats < 1 or warmups < 0:
        raise ValueError("repeats must be positive; warmups nonnegative")
    validate_documents(documents, labels)
    started = time.perf_counter()
    try:
        recognizer, init_error = factory(), None
    except Exception as exc:
        recognizer, init_error = None, type(exc).__name__
    initialization_ms = 1000 * (time.perf_counter() - started)
    # Warmup calls are the cold start: timed, but kept out of p50/p95.
    cold = [predict(recognizer, documents[0]) for _ in range(warmups) if recognizer]
    runs = []
    for repeat in range(repeats):
        if recognizer:
            records = [predict(recognizer, doc) for doc in documents]
        else:
            # The adapter never ran on these documents: missing, not failed.
            records = [
                Record(
                    document_id=doc["document_id"],
                    status="skipped",
                    entities=[],
                    latency_ms=None,
                    error=f"initialization:{init_error}",
                )
                for doc in documents
            ]
        metrics = score(documents, records, labels)
        runs.append(dict(repeat=repeat, records=records, metrics=metrics))
    timings = sorted(
        r["latency_ms"] for run in runs for r in run["records"] if r["status"] == "ok"
    )
    p95 = max(0, math.ceil(0.95 * len(timings)) - 1)
    return dict(
        initialization_ms=initialization_ms,
        initialization_error=init_error,
        label_cache_ms=getattr(recognizer, "label_cache_ms", None),
        warmup_ms=[record.get("latency_ms") for record in cold],
        warmup_errors=[record["error"] for record in cold if "error" in record],
        runs=runs,
        # Summaries use the first run; flag repeats that disagree with it.
        metrics_vary_across_repeats=len(
            {json.dumps(run["metrics"]["micro"], sort_keys=True) for run in runs}
        )
        > 1,
        latency_ms=dict(
            p50=statistics.median(timings) if timings else None,
            p95=timings[p95] if timings else None,
            successful_calls=len(timings),
        ),
    )


def cpu_model() -> str | None:
    try:
        if sys.platform == "darwin":
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
            ).stdout.strip()
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        return None


def git_state() -> dict[str, Any]:
    """Commit of this source tree; None when it is not a git checkout.

    An installed copy often sits inside another repository (a project's
    .venv), and that repository's commit says nothing about this code.
    """

    def git(*command: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *command],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent,
        )

    unknown = dict(git_commit=None, git_dirty=None)
    try:
        if git("ls-files", "--error-unmatch", Path(__file__).name).returncode:
            return unknown
        commit = git("rev-parse", "HEAD").stdout.strip()
        status = git("status", "--porcelain", "--untracked-files=no").stdout
    except OSError:  # git is not installed
        return unknown
    return dict(git_commit=commit, git_dirty=bool(status.strip()))


def environment() -> dict[str, Any]:
    env: dict[str, Any] = dict(
        platform=platform.platform(),
        machine=platform.machine(),
        cpu=cpu_model(),
        logical_cpus=os.cpu_count(),
        python=platform.python_version(),
    )
    torch = sys.modules.get("torch")
    if torch:
        env["torch_threads"] = torch.get_num_threads()
    env["packages"] = {}
    for package in PACKAGES:
        try:
            env["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    env["source_sha256"] = digest(
        {p.name: p.read_text() for p in Path(__file__).parent.glob("*.py")}
    )
    return env | git_state()


def model_config(name: str, threshold: float) -> dict[str, Any]:
    entry = MODELS[name]
    config = {
        key: entry[key]
        for key in ("family", "role", "checkpoint", "revision", "adapter", "labels")
    }
    for key in ("backbone", "labels_tokenizer", "label_cache"):
        if key in entry:
            config[key] = entry[key]
    if name == "rules":
        config["rules"] = RULES
    config["threshold"] = threshold if entry["adapter"] in THRESHOLDED else None
    return config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=[name for name, entry in MODELS.items() if entry["task"] == "NER"],
        default=["rules"],
    )
    parser.add_argument(
        "--download", action="store_true", help="Explicitly allow model downloads"
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="span-score threshold for GLiNER-family adapters",
    )
    parser.add_argument(
        "--sweep",
        type=float,
        nargs="+",
        metavar="T",
        help="development data only: score each threshold and select the best "
        "micro F1 per model (ties go to the first listed)",
    )
    parser.add_argument(
        "--thresholds-from",
        type=Path,
        metavar="SWEEP_JSON",
        help="per-model thresholds selected by a --sweep run on other documents",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/evaluation.json")
    )
    return parser


def check_options(args: argparse.Namespace) -> None:
    if args.models != list(dict.fromkeys(args.models)):
        raise Refused("models must be unique")
    if not all(0 <= t <= 1 for t in [args.threshold, *(args.sweep or [])]):
        raise Refused("thresholds must be in [0,1]")
    if args.sweep and args.thresholds_from:
        raise Refused("use --sweep on development data or --thresholds-from, not both")


@dataclass(frozen=True)
class Data:
    """The documents of a run, the labels to find, and where the documents are from."""

    manifest: dict[str, Any]
    documents: list[Document]
    labels: list[str]


def load_data(path: Path | None) -> Data:
    """Read a dataset file. Without a path, use the small offline check."""
    if path is None:
        kind = "synthetic regression smoke; not a model ranking"
        return Data(dict(kind=kind), smoke_documents(), LABELS)
    bundle = load_bundle(path)
    return Data(bundle["manifest"], bundle["documents"], bundle["manifest"]["labels"])


def check_data(args: argparse.Namespace, data: Data) -> None:
    """Refuse a threshold choice on test data, and a paid run that is not limited."""
    if args.sweep and data.manifest.get("split") == "test":
        raise Refused("choose thresholds on development data, not the test split")
    if "llm" not in args.models:
        return
    limited = args.repeats == 1 and args.warmups == 0 and len(data.documents) <= 32
    if not args.allow_paid or not limited:
        raise Refused(
            "LLM requires --allow-paid --repeats 1 --warmups 0 and at most 32 documents"
        )
    if any(len(doc["text"]) > 4000 for doc in data.documents):
        raise Refused("LLM demo caps each document at 4000 characters")


def text_hashes(documents: Sequence[Document]) -> list[str]:
    return sorted({digest(doc["text"]) for doc in documents})


def load_thresholds(
    path: Path, models: Sequence[str], documents: Sequence[Document]
) -> dict[str, Any]:
    """Read the thresholds of a --sweep run. It must have used other documents."""
    source = json.loads(path.read_text(encoding="utf-8"))
    if set(source["manifest"]["text_sha256"]) & set(text_hashes(documents)):
        raise Refused("threshold-selection documents overlap these documents")
    selected = source["selected_thresholds"]
    missing = [
        name
        for name in models
        if MODELS[name]["adapter"] in THRESHOLDED and name not in selected
    ]
    if missing:
        raise Refused(f"no development threshold for: {', '.join(missing)}")
    return dict(
        file=str(path),
        file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        dataset=source["manifest"]["dataset"],
        thresholds=selected,
    )


def run_model(
    name: str,
    thresholds: Sequence[float],
    data: Data,
    args: argparse.Namespace,
    problems: dict[str, str],
) -> tuple[float, bool, dict[str, Any]]:
    """Run one model at each threshold.

    Returns the threshold with the best micro F1, whether a run with it scored every
    document, and the result. `problems` gets one line if the model did not load.
    """

    def load(threshold: float) -> Recognizer:
        try:
            return make_runner(name, data.labels, args.download, args.device, threshold)
        except Exception as error:
            problems[name] = load_advice(error, args.download)
            raise

    runs = {
        t: evaluate(
            data.documents,
            data.labels,
            lambda t=t: load(t),
            args.repeats,
            args.warmups,
        )
        for t in thresholds
    }
    metrics = {t: run["runs"][0]["metrics"] for t, run in runs.items()}
    # Only a run that scored every document can choose a threshold; a model
    # that failed to load or rejected documents exports none.
    complete = [t for t in runs if metrics[t]["headline"]]
    best = max(complete or runs, key=lambda t: metrics[t]["micro"]["f1"])
    result = runs[best]
    records = result["runs"][0]["records"]
    result["micro_f1_ci95"] = f1_interval(data.documents, records, data.labels)
    if len(runs) > 1:
        result["sweep"] = {str(t): metrics[t]["micro"] for t in runs}
    return best, bool(complete), result


def build_manifest(
    args: argparse.Namespace,
    data: Data,
    selection: dict[str, Any] | None,
    models: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Everything that somebody needs to repeat the run."""
    if args.sweep:
        thresholds = "development sweep: " + ", ".join(map(str, args.sweep))
    else:
        thresholds = selection or f"fixed {args.threshold}"
    return (
        dict(
            dataset=data.manifest,
            document_ids=[d["document_id"] for d in data.documents],
            document_hashes={d["document_id"]: digest(d) for d in data.documents},
            text_sha256=text_hashes(data.documents),
            character_lengths=[len(d["text"]) for d in data.documents],
            labels=data.labels,
            label_count=len(data.labels),
            batch_size=1,
            device=args.device,
            repeats=args.repeats,
            warmups=args.warmups,
            truncation="reject, retain failed documents in denominator",
            threshold_selection=thresholds,
            models=models,
        )
        | environment()
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    selection = None
    try:
        check_options(args)
        data = load_data(args.dataset)
        check_data(args, data)
        if args.thresholds_from:
            selection = load_thresholds(
                args.thresholds_from, args.models, data.documents
            )
    except Refused as reason:
        parser.error(str(reason))
    except FileNotFoundError as missing:
        sys.exit(
            f"{missing.filename} does not exist. `make data` downloads sentences, "
            "and `make sweep` chooses the thresholds."
        )

    results, models, chosen, problems = {}, {}, {}, {}
    for name in args.models:
        sweep = args.sweep and MODELS[name]["adapter"] in THRESHOLDED
        selected = selection["thresholds"] if selection else {}
        thresholds = args.sweep if sweep else [selected.get(name, args.threshold)]
        best, complete, results[name] = run_model(
            name, thresholds, data, args, problems
        )
        if sweep and complete:
            chosen[name] = best
        models[name] = model_config(name, best)

    manifest = build_manifest(args, data, selection, models)
    output: dict[str, Any] = dict(manifest=manifest, results=results)
    if args.sweep:
        output["selected_thresholds"] = chosen
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    print(table(output))
    print(args.output)
    if problems:
        sys.exit(
            "\n".join(f"{name} did not load. {problems[name]}" for name in problems)
        )


if __name__ == "__main__":
    main()
