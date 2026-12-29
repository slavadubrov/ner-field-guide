# NER field guide

Runs GLiNER, BERT and an LLM on the same sentences and shows which names each of them finds, misses or gets wrong.

Named entity recognition (NER) finds the people, organizations and places in a text. GLiNER is a family of small models that look for any
label you write, without training. This repository is for engineers who must choose a model, or check the one they have. It belongs to the
article [NER Guide 2026: GLiNER, spaCy, Transformers, and LLMs](https://slavadubrov.com/blog/2026/04/02/ner-guide/).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/three-recognizers.dark.svg">
  <img alt="Three recognizers read a German text with five names. BERT gets 3 right and 3 wrong, and returns Später, the word for later, as a person with a score of 1.00. GLiNER v2.1 finds 4 and misses the second Merkel. GLiNER v2.5 finds all 5." src="docs/diagrams/three-recognizers.svg" width="840">
</picture>

A few sentences show the kind of errors that a model makes. They do not measure its accuracy. The [results](#results) use 2,000 sentences.

## Run it

You need [uv](https://docs.astral.sh/uv/). Start without a model. This command scores a list of four names on three short texts:

```bash
git clone https://github.com/slavadubrov/ner-field-guide.git
cd ner-field-guide
uv sync                               # 50 MB of packages
uv run python -m ner_demo.evaluate    # no model and no key
```

The models need PyTorch and other packages: 280 MB on a Mac and 3.3 GB on Linux, because PyTorch brings its NVIDIA libraries there.
The model `gliner25` is another 0.7 GB. You do not need a GPU.

```bash
uv sync --all-extras
uv run python -m ner_demo.quickstart --model gliner25 --examples --download
```

This prints the names in an English, a German and a Russian text, with their character positions, labels and scores. Without
`--download` it uses only the models that are already on your computer.

```
example:de: 5/5 gold spans found
  [0:13] 'Angela Merkel' person 1.00
  [23:30] 'Siemens' organization 1.00
  [34:41] 'München' location 1.00
  [55:61] 'Merkel' person 0.61
  [77:84] 'Siemens' organization 0.99
```

## Choose a model

| Run name | Model | Labels | Language | Download |
| --- | --- | --- | --- | --- |
| `gliner-bi-cached` | GLiNER bi-encoder v2.0, small | any | English | 0.4 GB |
| `gliner25` | GLiNER v2.5, small | any | English | 0.7 GB |
| `gliner` | GLiNER v2.1, medium | any | English | 0.8 GB |
| `gliner-multi` | GLiNER v2.1, multilingual | any | many | 1.2 GB |
| `gliner2` | GLiNER2.5 from Fastino, base | any | English | 0.8 GB |
| `encoder` | BERT, trained on English news | three | English | 0.4 GB |
| `llm` | `gpt-6-luna` from OpenAI | any | many | paid API |

The run name is the value of `--model` above. Only `llm` has [another command](docs/models.md#all-run-names). BERT knows person,
organization and location. The other models accept your own labels, for example `product`. [docs/models.md](docs/models.md) has the exact
revision and the license of each model, and says which models are left out.

## How a comparison works

`make data`, `make sweep` and `make compare` repeat the comparison below. The first run downloads 4.3 GB of models.

1. `make data` downloads sentences from [Few-NERD](https://huggingface.co/datasets/DFKI-SLT/few-nerd), which is English Wikipedia
   text with labelled names: 500 validation sentences and 2,000 test sentences.
2. `make sweep` runs each GLiNER model on the 500 sentences with nine thresholds and keeps the best one. These models give every name a
   score, and names below the threshold are dropped. BERT and the LLM have no threshold.
3. `make compare` runs each model on the 2,000 test sentences with the threshold from step 2. It stops if a sentence is in both files.
4. [`score`](ner_demo/core.py) counts a name only if the start, the end and the label are right. A wrong position or label is one wrong
   result and one missed name. A sentence on which a model fails still counts, with all its names missed.

Each run writes one JSON file with every answer, the model revisions, the thresholds, the package versions and the computer. On an
Apple M4, step 2 takes about 15 minutes and step 3 about 6, calculated from the recorded times.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/f1-and-time.dark.svg">
  <img alt="F1 and median time per sentence. GLiNER bi-encoder 0.701 in 11.9 ms, BERT 0.687 in 16.7 ms, GLiNER v2.5 0.695 in 24.8 ms, GLiNER2.5 0.668 in 35.1 ms: the intervals of these four overlap between 0.681 and 0.686. GLiNER v2.1 0.638 in 37.1 ms, multilingual v2.1 0.639 in 39.7 ms. gpt-6-luna 0.656 in 1,573 ms, on only 32 sentences." src="docs/diagrams/f1-and-time.svg" width="840">
</picture>

- The intervals of the four models on the left overlap, so this test does not show which of them is the most accurate. Try the bi-encoder
  first, because it is the fastest.
- Both GLiNER v2.1 models score lower than the bi-encoder and GLiNER v2.5.
- `gpt-6-luna` read only 32 sentences, for $0.0015. Its interval includes the scores of all other models.

The runs are from 22 October 2026. [docs/results.md](docs/results.md) has the full tables: precision, recall, the scores per label and
per threshold, and the smaller tests.

## Use your own sentences

Write two JSON files in this form, one to choose the thresholds and one for the test. They must not share a sentence. `start` and
`end` are Python character positions, so `text[start:end]` is the name.

```json
{
  "manifest": {"labels": ["product", "city"]},
  "documents": [
    {"document_id": "1", "text": "Ship two ZenFone 6 to Berlin.", "entities": [
      {"start": 9, "end": 18, "text": "ZenFone 6", "label": "product"},
      {"start": 22, "end": 28, "text": "Berlin", "label": "city"}
    ]}
  ]
}
```

```bash
make sweep DEV=dev.json MODELS="gliner gliner25"
make compare TEST=test.json MODELS="gliner gliner25"
```

Both commands print the scores and write them to `artifacts/`. [docs/evaluation.md](docs/evaluation.md) explains each column.

## Other parts of the article

| Task | Command |
| --- | --- |
| [Let an LLM propose labels](docs/workflows.md#llm-annotations-and-training-input-paid-opt-in) | `uv run python -m ner_demo.teacher --allow-paid` |
| [Turn reviewed labels into GLiNER training files](docs/workflows.md#llm-annotations-and-training-input-paid-opt-in) | `uv run python -m ner_demo.training reviewed.jsonl` |
| [Export GLiNER to ONNX](docs/workflows.md#onnx-fp32-and-int8-validated-for-gliner-only), 1.1 GB | `uv run python -m ner_demo.onnx_check` |
| [Mask personal data in a text stream](docs/workflows.md#streaming-pii-buffering) | `uv run python -m ner_demo.streaming` |

Add `--download` when a model is not on your computer yet. Only commands with `--allow-paid` call a paid API. They read
`OPENAI_API_KEY` from `.env`; [.env.example](.env.example) shows the form.

## Limits

- The results come from one computer, one sentence at a time, and from three labels in one English dataset.
- A text that is too long for a model is rejected. The limit is 384 words for `gliner` and 2,048 for the bi-encoder.
- The streaming command returns nothing before the text ends, and the model can miss personal data.
- The repository prepares training files, but it does not train a model.

## Development

`make check` runs Ruff, Pyrefly, Skylos and the tests, which use stand-ins for the models and the API. `make help` lists all commands.
[CONTRIBUTING.md](CONTRIBUTING.md) explains how to add a model and how to run the tests with real models.

[Changelog](CHANGELOG.md) · [MIT License](LICENSE), for the code. Few-NERD and the models have their own licenses.
