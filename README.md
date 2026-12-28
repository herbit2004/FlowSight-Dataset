# FlowSight Dataset

FlowSight is a benchmark for answering questions about flowcharts and software
architecture diagrams. It includes **1,000 diagrams and 6,000 multiple-choice
questions**. Each record pairs a PNG image with its Mermaid source, an English
description and six questions.

The [March 2026 evaluation](https://github.com/herbit2004/FlowSight-Dataset/commit/77dbcb8b4c8fadb7a5f4b50590ffb769910b4bad)
used a stratified sample of **500 diagrams and 3,000 questions**. Eleven models
answered the same questions, giving 33,000 recorded answers. The models received
the image, questions and answer options. The source, description, tags and answer
key were withheld.

## Quick Start

From the repository root, reproduce the archived scores with Python 3.9 or later.
This step uses the standard library and makes no API calls.

```bash
python3 tools/report.py
```

The report checks the [selection manifest](benchmark_run/selection_manifest.json)
against the [saved run](benchmark_run/state.json) and scores the parsed model
answers against the released question files. The pooled result is **26,516 /
33,000 (80.35%)**. The report includes per-model results, breakdowns by diagram
group, question type and difficulty, and reasoning-token summaries.

For unrounded values and counts, run `python3 tools/report.py --json`.
The script also reads the separate [single-question](pilots/pilot_v3/out/eval_results.json)
and [six-question](pilots/pilot_v4/out/eval_results.json) pilots. Pilot responses
are excluded from the main scores.

## Dataset Overview

| Group | Directory pattern | Released | Evaluated | Description |
|---|---|---:|---:|---|
| Real | `dataset/000` to `dataset/499` | 500 | 250 | Diagrams from documentation in 324 GitHub repositories |
| Meaningful | `dataset/meaningful_000` to `dataset/meaningful_199` | 200 | 100 | Fictional but plausible technical and business processes |
| Chaos | `dataset/nonsense_chaos_000` to `dataset/nonsense_chaos_149` | 150 | 75 | Processes with invented component names |
| Misleading | `dataset/nonsense_misleading_000` to `dataset/nonsense_misleading_149` | 150 | 75 | Familiar terminology with unexpected branches or sequences |
| **Total** | | **1,000** | **500** | **Six questions per diagram** |

Browse an example from each group — [Real](dataset/000/),
[Meaningful](dataset/meaningful_060/), [Chaos](dataset/nonsense_chaos_000/) and
[Misleading](dataset/nonsense_misleading_085/). See the
[repository metadata](dataset/metadata.json) for source projects and document
paths, and the [synthetic metadata](dataset/synthetic_metadata.json) for group
labels and the generator's notes on unusual transitions.

### Files per sample

| File | Contents |
|---|---|
| `diagram.mmd` | Mermaid source in graph or flowchart syntax |
| `diagram.png` | Image rendered with [Mermaid Ink](https://mermaid.ink/) |
| `description.txt` | English description of the diagram and its context |
| `qa.json` | Array of six questions, options, answer indices and tags |

The description prompt covers diagram purpose, layout, subgraphs or stages,
nodes, edges and convergence, terminology, and a summary for question writing.
Source-document excerpts used during annotation are not required to compute the
scores.

### Question format

Here is one item from [the order-processing example](dataset/nonsense_misleading_085/qa.json).

```json
{
  "question": "If the payment is not successful, what is the next step?",
  "options": ["A. Ship Order", "B. Cancel Order", "C. Process Refund", "D. Update Inventory"],
  "correct_index": 1,
  "type": "factual",
  "difficulty": "medium"
}
```

`correct_index` is zero-based, so `1` selects option B. The question types
are `factual` (lookup), `reasoning` (path or condition), and `negation`
(exclusion). Difficulty tags are `easy`, `medium` and `hard`. The tags describe
the intended demands of each question. Counts vary across diagrams.

## Running a new evaluation

Only new model calls require an OpenRouter key and may incur charges. To keep
the archived run intact, set a separate output directory **before** running
`benchmark init`. Initialization writes a fresh manifest and state file.

```bash
uv sync
# If needed, copy .env.example to .env and set OPENROUTER_API_KEY.
export FLOWSIGHT_BENCHMARK_DIR="$PWD/benchmark_new"
uv run python main.py benchmark init
uv run python main.py benchmark run --qa-mode batch
uv run python main.py benchmark status
```

The default sampling counts are 250, 100, 75 and 75 in the order shown above.
Use `--count-real`, `--count-meaningful`, `--count-chaos` and `--count-misleading`
with `init` to change them. Use `--qa-mode single` to send one question per call
or `--workers N` to set concurrency. Run `benchmark run` again to resume.
The archived model IDs are in `benchmark_run/state.json`. The current defaults
and the availability of hosted endpoints can differ from the March run.

## Building another dataset

Use a separate base directory for generation. The following stages call
external services and can be resumed independently.

```bash
uv run python main.py --base-dir data_new crawl
uv run python main.py --base-dir data_new synth
uv run python main.py --base-dir data_new describe
uv run python main.py --base-dir data_new qa
```

The [crawler](flowsight/crawl.py) searches documentation, applies rule-based
filters, checks source and edge signatures, and screens candidates for technical
content. It limits each repository to three records. The
[synthetic generator](flowsight/synth.py) draws target source lengths from the
repository diagrams. The [description](flowsight/describe.py) and
[question](flowsight/qa.py) modules contain the annotation prompts.
The [evaluation code](flowsight/benchmark.py) contains the request, parser
and scoring logic. Use `uv run python main.py <command> --help` for options.

| Setting | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | Model access for generation and new evaluations |
| `GITHUB_TOKEN` | Optional authenticated access for repository search |
| `GENERATION_MODEL` | Model ID for screening, synthesis and annotation |
| `BENCHMARK_MODELS` | Comma-separated model IDs for a new evaluation |
| `FLOWSIGHT_BENCHMARK_DIR` | Output directory for a new run on the released data |

See [.env.example](.env.example) and [configuration defaults](flowsight/config.py).
