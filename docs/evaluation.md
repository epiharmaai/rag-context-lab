# Evaluation and observability

The release question here is not “did the final score move?” It is “what changed, which stage owns it, and can it ship?”

## Layers and counterfactuals

| Layer | Measurement | Diagnostic |
|---|---|---|
| Retrieval | Candidate evidence recall and MRR, measured on sentence IDs before packing | High MRR can coexist with missing hops. Compare candidate recall with packed recall to isolate budget loss. Report answers with no gold separately. |
| Generation | Exact value, citation set, conflict handling and abstention; run the *same* reader with only annotated evidence | Oracle is a localization control, not a feature or a deployable score. If the oracle is also wrong, inspect the reader and annotation before blaming retrieval. |
| End-to-end | Grounded exact match by direct, distributed and guardrail slice; missed conflicts count separately from unanswered questions | A correct value without complete supporting sources fails. Never trade guardrails for an overall average. |
| Agent trajectory | Observed tool sequence, duplicate searches, hop transitions supported by actual retrieved passages, early stop and hard round limit | Grade tool actions and evidence, not private reasoning or verbatim agreement with a gold chain. This path has a typed schema; a general agent can have multiple valid paths. |

Baseline: rerank grounds **10/18**; the same reader with oracle context grounds **18/18**. All eight failures miss candidates before packing (six distributed and two paraphrases). Adaptive grounds **18/18**, with **28** lookups and no detected trajectory violation. Removing rounds grounds **0/6** distributed cases; reducing per-round top-k to one gives a misleading **17/18** while it misses a live contradiction. Both mutations fail CI with an actionable slice metric. Unit tests also isolate a reader error, packing loss and a duplicate/wrong hop.

The gate protects this fixed fixture, not a universal SLO. On real releases, freeze a held-out set by source and time, keep incident regressions separate from representative traffic, use paired group-bootstrap intervals for candidate-vs-control, monitor slice floors, and rerun when corpus, prompt, model or tool version changes. Do not silently regenerate thresholds to make a PR pass.

## Calibrating an LLM judge against people

Use [RAGTruth](https://github.com/ParticleMedia/RAGTruth) from the pinned upstream commit below. Human span labels are collapsed to “any marked unsupported claim” at response level. This includes `implicit_true` because grounding means support **from supplied evidence**, not truth in the world. The sample is QA with upstream quality `good`; conclusions do not include incorrect refusals or truncated responses. No source text is redistributed in this repo.

1. Blind the judge to labels, originating model and data split. Use a fixed evidence-only rubric; confidence is a risk score, not a calibrated probability. The optional CLI uses a local model. For the committed small pilot the conversation LLM assigned scores on blind records; exact model ID is unavailable, so replay recalculates metrics but does not reproduce inference.
2. Keep the official train/test partition; assert no source ID crosses it. Select a threshold on train only by positive-class F1 over a fixed grid. Compare default and selected rules on holdout. Report precision, recall, confusion matrix, Cohen's κ, Brier and reliability bins/ECE, plus a review band **with coverage**. Classification threshold selection does not calibrate probabilities; use label-disjoint calibration for that goal.
3. Review disagreements with humans. A false positive in the pilot was a FIFA answer with a supported controller command and a generic suggestion to consult tutorials. The judge flagged the wording as overgeneralization and the official-site claim as unsupported; the human span annotation marked no hallucination. This is a rubric-boundary disagreement to adjudicate, not a reason to relabel after observing results.

| Run | Calibration / holdout | Held-out result |
|---|---|---|
| Blinded conversation-LLM pilot | 8 / 12, one short example per source, only 2 holdout positives | F1 **0.80**, κ **0.75**, 2 TP / 1 FP / 9 TN / 0 FN. Chosen threshold stayed 0.50. |
| Numeric mismatch proxy (not an LLM) | 4,892 / 875 eligible QA responses | Lower threshold moved F1 **0.23 → 0.45**, at the cost of **35 → 137** false positives. |

Different samples: **do not compare these figures as a model leaderboard**. The proxy’s review band raises covered-set F1 but covers only about 22% and misses many positives on the full denominator. The pilot is too small to qualify a judge for use as a gate. For a real deployment, double-label a stratified sample and measure human agreement; freeze rubric and judge version; audit response length/style, judge-family preference, reruns and evidence-order perturbations. In pairwise judging, swap answer order and route inconsistent decisions to humans. See [Zheng et al. on judge biases](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html).

```sh
git clone https://github.com/ParticleMedia/RAGTruth.git /tmp/RAGTruth
git -C /tmp/RAGTruth checkout c103204b9ce28d6bbad859304bf30de72b8ed8fe
python judge_eval.py /tmp/RAGTruth/dataset replay --scores results/judge-assistant-pilot-scores.json
python judge_eval.py /tmp/RAGTruth/dataset proxy
# Optional: an installed model served locally. Run this outside deterministic CI.
python judge_eval.py /tmp/RAGTruth/dataset local --model YOUR_LOCAL_MODEL
```

## Observe production without mistaking telemetry for eval

```sh
python evalops.py evaluate --gate
python evalops.py evaluate --gate --mutation narrow      # expected exit 1
python evalops.py probe --out /tmp/requests.jsonl
python evalops.py monitor /tmp/requests.jsonl --window-minutes 15 --p95-ms 100
# Optional real backend usage; the example rates here are illustrative only.
python evalops.py probe --out /tmp/model.jsonl --ollama YOUR_LOCAL_MODEL --usd-per-million 2 4
python evalops.py monitor /tmp/model.jsonl --input-p95-cap 3000 --mean-cost-cap .01
```

The versioned JSONL event has a unique request ID, UTC epoch time, build label, slice, backend and traffic class; wall and stage timing, searches, cache hits, context proxy units, status and actual provider token counters when available. It excludes prompts, source IDs, generated text and exception messages. The rollup groups by strategy/backend/traffic/build, exposes sample size, p50/p95, stage p95, cache hits, abstentions, errors, token/cost totals and coverage, and suppresses alerts below the minimum sample count. Missing usage is null, never zero. Costs are estimates using explicit rates; production needs provider-specific cached/tool/reasoning rates and reconciliation to billing. The checked-in sample contains 54 real CPU probe requests; no LLM tokens or spend are claimed. Model-usage instrumentation and alerts are unit-tested with supplied fixture values.

For service deployment, export latency and token histograms and error/cost counters through [OpenTelemetry GenAI conventions](https://github.com/open-telemetry/semantic-conventions-genai). Use bounded attributes and put unique request IDs only in traces. Compare matched control and canary windows; alert on sustained breaches with adequate denominators and a usage-completeness check. Trace retries, timeouts, streaming time-to-first-token and tail latency separately. Log source text only with explicit controls, short retention and redaction. Pair capacity metrics with delayed human-reviewed quality samples: operational health is not proof of answer faithfulness. This repo has an instrumented probe and rollup, not a live collector or alert delivery service.
