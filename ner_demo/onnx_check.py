"""Export complete packages and measure PyTorch/ONNX FP32/INT8 separately.

Validated only for the `gliner` registry entry (urchade/gliner_medium-v2.1,
DeBERTa-v3). Other checkpoints need their own parity and recall check.
"""

import argparse
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from ner_demo.core import LABELS, digest, load_bundle, smoke_documents
from ner_demo.evaluate import environment, evaluate
from ner_demo.models import gliner_predict, load_gliner, load_or_exit
from ner_demo.registry import MODELS

# INT8 may lose at most this much micro recall against PyTorch (one span in 50).
INT8_MAX_RECALL_DROP = 0.02


def validate_package(path: str | Path) -> int:
    """Check that an ONNX folder is complete and loads offline. Return its bytes."""
    import onnx

    path = Path(path)
    for name in (
        "model.onnx",
        "gliner_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
    ):
        if not (path / name).is_file():
            raise ValueError(f"incomplete ONNX package: missing {name}")
    graph = onnx.load(str(path / "model.onnx"), load_external_data=False)
    for tensor in onnx.external_data_helper._get_all_tensors(graph):
        for item in tensor.external_data:
            if item.key == "location":
                external = (path / item.value).resolve()
                if (
                    not external.is_relative_to(path.resolve())
                    or not external.is_file()
                ):
                    raise ValueError("missing or unsafe ONNX external weights")
    onnx.checker.check_model(str(path / "model.onnx"))
    from transformers import AutoTokenizer

    AutoTokenizer.from_pretrained(path, local_files_only=True)
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def sort_graph(graph: Any) -> set[str]:
    """Include subgraph captures when ordering nodes.

    The pinned ORT quantizer can place a node before values captured by its `If`
    subgraphs. Reordering fixes the dependency order without changing the math.
    """
    from graphlib import TopologicalSorter

    from onnx import AttributeProto

    dependencies = []
    local = {value.name for value in graph.input} | {
        value.name for value in graph.initializer
    }
    producers = {name: i for i, node in enumerate(graph.node) for name in node.output}
    for node in graph.node:
        inputs = set(node.input) - {""}
        for attribute in node.attribute:
            subgraphs = (
                [attribute.g]
                if attribute.type == AttributeProto.GRAPH
                else attribute.graphs
                if attribute.type == AttributeProto.GRAPHS
                else []
            )
            for subgraph in subgraphs:
                inputs.update(sort_graph(subgraph))
        dependencies.append(inputs)
    order = TopologicalSorter(
        {
            i: {producers[name] for name in names if name in producers}
            for i, names in enumerate(dependencies)
        }
    ).static_order()
    nodes = [graph.node[i] for i in order]
    del graph.node[:]
    graph.node.extend(nodes)
    return (
        set().union(*dependencies, {value.name for value in graph.output})
        - local
        - producers.keys()
    )


def ffn_output_nodes(graph: Any) -> list[str]:
    """DeBERTa FFN down-projections (`layer.N/output/dense`), kept in FP32.

    Measured on gliner_medium-v2.1: dynamically quantizing only these twelve
    layers pushes every logit below zero, so the model returns no entities.
    All other MatMul/Gemm/Gather layers quantize without that loss.
    """
    return [
        node.name
        for node in graph.node
        if node.op_type == "MatMul"
        and re.search(r"/layer\.\d+/output/dense/", node.name)
    ]


def quantize_package(fp32: Path, int8: Path) -> None:
    """Write INT8 weights into `int8`, a copy of the `fp32` folder."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    source = onnx.load(str(fp32 / "model.onnx"), load_external_data=False)
    quantize_dynamic(
        str(fp32 / "model.onnx"),
        str(int8 / "model.onnx"),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
        nodes_to_exclude=ffn_output_nodes(source.graph),
    )
    graph = onnx.load(str(int8 / "model.onnx"))
    sort_graph(graph.graph)
    onnx.save(graph, str(int8 / "model.onnx"))
    validate_package(int8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/onnx-comparison")
    )
    parser.add_argument("--dataset", type=Path)
    parser.add_argument(
        "--reuse", action="store_true", help="Validate existing complete packages"
    )
    parser.add_argument(
        "--download", action="store_true", help="allow the download of the model"
    )
    args = parser.parse_args()
    from gliner import GLiNER

    initialized = time.perf_counter()
    model = load_or_exit(
        "gliner", args.download, lambda: load_gliner(download=args.download)
    )
    initialization_ms = 1000 * (time.perf_counter() - initialized)
    fp32, int8 = args.output / "fp32", args.output / "int8"
    if not args.reuse:
        if args.output.exists():
            raise ValueError("output exists; use a new directory or --reuse")
        args.output.mkdir(parents=True)
        model.export_to_onnx(str(fp32))
        validate_package(fp32)
        shutil.copytree(fp32, int8)
        quantize_package(fp32, int8)
    sizes = {
        name: validate_package(path) for name, path in [("fp32", fp32), ("int8", int8)]
    }
    docs, labels = smoke_documents(), LABELS
    dataset_manifest = {"kind": "synthetic smoke only"}
    if args.dataset:
        bundle = load_bundle(args.dataset)
        docs, labels = bundle["documents"], bundle["manifest"]["labels"]
        dataset_manifest = bundle["manifest"]
    results = {
        "pytorch": evaluate(
            docs, labels, lambda: lambda text: gliner_predict(model, text, labels)
        )
    }
    for name, path in [("fp32", fp32), ("int8", int8)]:

        def factory(path=path):
            runtime = GLiNER.from_pretrained(
                str(path),
                load_onnx_model=True,
                local_files_only=True,
                map_location="cpu",
            )
            return lambda text: gliner_predict(runtime, text, labels)

        results[name] = evaluate(docs, labels, factory)
    results["pytorch"]["initialization_ms"] = initialization_ms

    def spans(record):
        return sorted((e["start"], e["end"], e["label"]) for e in record["entities"])

    parity = {}
    for name in ("fp32", "int8"):
        differences = set()
        for run in results[name]["runs"]:
            reference = results["pytorch"]["runs"][run["repeat"]]["records"]
            for i, row in enumerate(run["records"]):
                if (
                    row["status"] != "ok"
                    or reference[i]["status"] != "ok"
                    or spans(row) != spans(reference[i])
                ):
                    differences.add(row["document_id"])
        parity[name] = sorted(differences)
    recall = {
        name: min(run["metrics"]["micro"]["recall"] for run in result["runs"])
        for name, result in results.items()
    }
    report = (
        dict(
            model=(MODELS["gliner"]["checkpoint"], MODELS["gliner"]["revision"]),
            dataset=dataset_manifest,
            documents_sha256=digest(docs),
            labels=labels,
            device="cpu",
            batch_size=1,
            threshold=0.5,
            warmups=1,
            repeats=3,
            package_bytes=sizes,
            differing_documents=parity,
            micro_recall=recall,
            int8_max_recall_drop=INT8_MAX_RECALL_DROP,
            results=results,
        )
        | environment()
    )
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                package_bytes=sizes,
                micro_recall=recall,
                differing_documents={k: len(v) for k, v in parity.items()},
            )
        )
    )
    # FP32 must reproduce PyTorch exactly; INT8 may differ within the recall budget.
    if parity["fp32"]:
        raise SystemExit("FP32 ONNX spans differ from PyTorch; see comparison.json")
    if recall["int8"] < recall["pytorch"] - INT8_MAX_RECALL_DROP:
        raise SystemExit("INT8 recall loss exceeds budget; see comparison.json")


if __name__ == "__main__":
    main()
