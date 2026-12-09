# RAG regression → CI gate → MCP triage

**Start here:** open **Actions → RAG regression to MCP** and select a run. The job summary shows the gate for each variant and the exact affected questions in the MCP job. The three `rag-demo-*` artifacts contain the input metric envelopes and the *separate* gate verdicts; `mcp-triage` contains the resulting archive, typed comparisons and a readable triage table. Artifacts expire after seven days; rerun the workflow to regenerate them.

| Variant | Grounded overall | Relevant slice | Expected CI gate |
|---|---:|---:|---|
| Control | 18/18 | 4/4 guardrails, 6/6 distributed | Pass |
| `narrow`: top-k = 1 | 17/18 | 3/4 guardrails | Reject: Quill has two conflicting current records; one was missed |
| `one-round`: at most one lookup | 12/18 | 0/6 distributed | Reject: all six multi-hop cases lose evidence |

## Trace the handoffs

1. **RAG Context Lab** runs its existing deterministic adaptive pipeline and scored fixtures. The adapter exports overall/slice metrics and one binary grounded result per synthetic case, so a good-looking overall figure cannot hide the lost conflict. No prompts, traces or responses appear in the metric envelope. The summary maps IDs to the already checked-in fictional questions.
2. **Eval Actions Kit** runs as an actual local composite action. It enforces frozen baselines, slice floors, and sample counts, uploading the artifacts even when the candidate is rejected. The workflow explicitly requires negative steps to fail *for the intended metric*, not for an evaluator crash or missing artifact. Expected rejections leave the demonstration green; unexpected passes fail the run.
3. **Eval Archive MCP** runs in a separate Actions job as a real local stdio server. An SDK client discovers its tools and invokes `compare_runs`. This job downloads the original artifacts, checks their contents against a deterministic replay, and passes the metric JSON through byte-for-byte. The existing MCP schema needs no special RAG endpoint. It returns the failed case IDs alongside aggregate deltas. The human-readable root-cause note is joined from the offline evaluator, not inferred by MCP or a model.

The suite ID hashes cases (questions, labels, slices and evidence IDs) and the ordered corpus. A same-count edited annotation has a different hash, so both gate and MCP refuse to compare it. This tests compatibility, not authenticity. The scoring recipe version is explicit: bump it when metric semantics change and review the new baseline deliberately. CI never refreezes it.

## Reproduce locally

Python 3.12 and no secrets, LLM or network service are needed after installing dependencies.

```bash
python -m pip install -r demo-requirements.txt
set -e
mkdir -p .eval-output/artifacts
for variant in control narrow one-round; do
  status=0
  RAG_DEMO_VARIANT="$variant" python gate.py local \
    --entry rag_to_mcp.py --baseline rag-demo-baseline.json \
    --policy rag-demo-policy.json \
    --report-dir ".eval-output/artifacts/rag-demo-$variant" || status=$?
  [[ $variant == control && $status == 0 || $variant != control && $status == 1 ]]
done
python rag_to_mcp.py --inspect .eval-output/artifacts --archive .eval-output/mcp
```

To explore from a local MCP host, start `python eval_mcp.py --archive /absolute/path/to/.eval-output/mcp` and call `compare_runs` with `baseline_id=control` and `candidate_id=narrow`. Point a host only at an approved local archive. Case-level rows are useful in this fictional demo; aggregate or redact them for production according to the reader's access.

## Source and operating boundary

`action.yml` and `gate.py` are unchanged snapshots of [Eval Actions Kit](https://github.com/epiharmaai/eval-actions-kit/tree/02b24b485135fdb729b6131ce400a29efe62b90c). `eval_archive.py` and `eval_mcp.py` are unchanged snapshots of [Eval Archive MCP](https://github.com/epiharmaai/eval-archive-mcp/tree/a97e7c6b34444bafff559a3c44ddc52898e1ac92). Vendoring keeps the proof inspectable without PATs, access expansions, private cross-repo Actions sharing, or a second checkout. Upstream updates are not automatic. The workflow uses read-only repository permissions and pushes nothing. These fixed cases demonstrate a regression path, not statistically representative release evidence.
