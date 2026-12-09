# RAG Context Lab

**When does another retrieval step beat a larger context window?** This portfolio project compares eight evidence-selection strategies on the same fictional operations handbook and 18 labeled questions. The useful result is a failure: more single-shot context recovers direct answers but not the missing links in cross-document questions.

## Results

Deterministic reader, NumPy on CPU. “Grounded” means the expected answer **and** exactly the annotated source IDs. Context units count regex words and citation IDs, not model tokens. The full-context run is an uncapped reference, not a budget-matched competitor.

| Strategy | Direct (8) | Cross-document (6) | Guardrails (4) | Median units |
|---|---:|---:|---:|---:|
| Full corpus | 8 | 6 | 4 | 1,081 |
| Corpus prefix under budget | 3 | 0 | 3 | 65 |
| BM25 | 6 | 0 | 4 | 22 |
| Dense LSA | 6 | 0 | 4 | 27 |
| Hybrid (RRF) | 6 | 0 | 4 | 25 |
| Hybrid + rerank | 6 | 0 | 4 | 25 |
| Hybrid + rerank, wider budget and top-k | 8 | 0 | 4 | 85 |
| Typed evidence graph | 8 | 6 | 4 | 8 |
| Adaptive, up to three retrieval rounds | 8 | 6 | 4 | 12 |

- **No free reranking win.** The reranker reshuffles evidence but doesn't change the grounded totals here. The two paraphrases are still lost at the default cutoff. The small LSA model learns from the fixture, not from a pretrained semantic encoder.
- **Evidence distribution drives the choice.** For “escalation channel for the dependency of Mint,” the required chain is Mint → Kestrel → Topaz → channel. A wider one-shot query still doesn't name the unknown bridge entities; the adaptive loop uses each newly observed value in its next query.
- **Less context can hide a contradiction.** With adaptive top-k=1, the system sees only one live Quill policy and confidently answers “18 minutes.” At top-k=3 it sees both incompatible current values and abstains with both citations. Citation validity alone does not establish completeness.
- **Graph numbers are favorable by construction.** The handbook uses typed, regular relations and the offline reader understands the same relation schema. A two-node cap grounds just 2/6 multi-hop cases. This is not a general GraphRAG or LLM benchmark.

See [the architecture decisions](docs/architecture.md), [full table](results/summary.txt), and [per-query traces](results/benchmark.json). Ablations include sentence vs. overlapping windows vs. full documents, extractive compaction, graph node budget, and adaptive turn and candidate limits.

## Evaluation and observability

The [evaluation report and runbook](docs/evaluation.md) isolate retrieval, packing, generation, end-to-end grounded accuracy, and agent trajectory errors. CI gates the deterministic baseline and tests two known regressions. Use `python evalops.py evaluate --gate` and inspect the [per-case report](results/layered-evaluation.json). The runbook also covers the blinded judge pilot against human RAGTruth labels and request telemetry for latency, tokens and cost.

## Run

Python 3.11–3.13 and NumPy. No LLM, account, or network needed at runtime for the benchmark.

```sh
python -m pip install -r requirements.txt
python run.py bench
python run.py ask "What is the escalation channel for the dependency of Mint?" --strategy adaptive
python run.py ask "What is the release code for it?" --strategy graph --remember Atlas
python -m unittest discover -s tests -v
```

The `ask` command returns selected evidence, citations, the answer or abstention, context size, and tool/cache traces. To inspect one failure, run the Mint question with `--strategy rerank --k 8 --budget 150`; compare the selected sources to the adaptive output.

### Optional: a real local generator

With [Ollama](https://docs.ollama.com/api/chat) already running and a local model installed:

```sh
python run.py ask "What is the escalation channel for the dependency of Mint?" --strategy adaptive --ollama YOUR_LOCAL_MODEL
python run.py position d3 --ollama YOUR_LOCAL_MODEL
```

The position experiment holds the full evidence and distractors constant and moves the gold block to the start, middle, and end. It reports answer, cited IDs, prompt-token counts (when supplied by the backend), and time. The labels are used only for the controlled positioning and scoring, never for retrieval. The first call may include a model load, so don't read these raw timings as a position effect. Only the transport contract was tested with a stub; **no local model results are included**.

## Layout

- `corpus.py`: fictional documents and annotated question slices.
- `lab.py`: chunkers, retrieval and ranking, bounded graph/loop, context packing, scoped cache and session memory, offline reader.
- `model.py`: optional loopback generation adapter; refuses citations not in the supplied context.
- `run.py`: CLI, controlled position experiment, metrics and structured traces.
- `tests/`: CLI, provenance, budgets, conflicts, access scope, expiration and model adapter tests.

This is a small controlled engineering experiment, not evidence of production accuracy. There is no separate training/evaluation sample for rule development, confidence interval, or measured model inference cost in the published benchmark.
