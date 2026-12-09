"""Generate real RAG metrics; replay Eval Actions Kit artifacts over MCP stdio."""
import argparse
import asyncio
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import sys

from corpus import CASES, corpus
from evalops import MUTANTS, evaluate

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "rag-demo-baseline.json"
POLICY = ROOT / "rag-demo-policy.json"
NEGATIVE = {"narrow": {"n3"}, "one-round": {"d1", "d2", "d3", "d4", "d5", "d6"}}
CONTRACT = {
    "all.grounded": ("higher", 18, 1),
    "distributed.grounded": ("higher", 6, 1),
    "guardrail.grounded": ("higher", 4, 1),
    "all.trajectory_valid": ("higher", 18, 1),
    "all.mean_search_calls": ("lower", 18, None),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def dataset(cases=None):
    """Fingerprint actual labels and corpus, plus the evaluation definition."""
    if cases is None:
        cases = CASES
    suite = {
        "recipe": "adaptive-layered-grounded-v1",
        "cases": [asdict(c) for c in sorted(cases, key=lambda x: x.id)],
        "corpus_in_retrieval_order": [asdict(doc) for doc in corpus()],
    }
    packed = json.dumps(suite, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "rag-demo-v1-" + hashlib.sha256(packed.encode("ascii")).hexdigest()


def emit(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def collect(mutation=None):
    result = evaluate(mutation)["systems"]["adaptive"]
    rows = result["rows"]
    require(len(rows) == len(CASES) and {r["case"] for r in rows} == {c.id for c in CASES},
            "evaluator did not produce exactly one result per case")

    def ratio(count, n):
        return {"value": count / n, "n": n}

    metrics = {}
    for key in ("all", "distributed", "guardrail"):
        selected = rows if key == "all" else [r for r in rows if r["slice"] == key]
        metrics[f"{key}.grounded"] = ratio(sum(r["grounded"] for r in selected), len(selected))
    metrics["all.trajectory_valid"] = ratio(len(rows) - result["trajectory_invalid"], len(rows))
    metrics["all.mean_search_calls"] = ratio(result["search_calls"], len(rows))
    for row in rows:
        metrics[f'case.{row["case"]}.grounded'] = ratio(int(row["grounded"]), 1)
    return {"schema_version": 1, "dataset": dataset(), "metrics": metrics}, rows


def freeze(destination):
    """Explicit local operation. CI never regenerates the policy or comparator."""
    destination.mkdir(parents=True, exist_ok=True)
    baseline, _ = collect()
    rules = {}
    for name, (direction, n, limit) in CONTRACT.items():
        rules[name] = {"direction": direction, "min_n": n, "max_regression": 0}
        if limit is not None:
            rules[name]["limit"] = limit
            require(baseline["metrics"][name]["value"] >= limit, f"invalid baseline: {name}")
    emit(destination / FROZEN.name, baseline)
    emit(destination / POLICY.name, {"schema_version": 1, "dataset": dataset(), "rules": rules})


def verify_artifact(variant, artifact_dir):
    from gate import load, validate_metrics
    path = artifact_dir
    execution = load(path / "execution.json")
    verdict = load(path / "gate.json")
    metrics = validate_metrics(load(path / "metrics.json"))
    require(execution["status"] == "ok", f"{variant}: evaluator did not succeed")
    require(verdict["passed"] is (variant == "control") and verdict["errors"] == [],
            f"{variant}: absent/wrong verdict, or an infrastructure failure")
    require(metrics == collect(None if variant == "control" else variant)[0],
            f"{variant}: downloaded metrics differ from deterministic replay")
    if variant != "control":
        expected = "guardrail.grounded" if variant == "narrow" else "distributed.grounded"
        check = next(c for c in verdict["checks"] if c["metric"] == expected)
        require({"regression budget", "absolute limit"} <= set(check["reasons"]),
                f"{variant}: did not fail the intended slice")
    return metrics


async def inspect(artifacts, output):
    from gate import gate, load
    from mcp import Client, StdioServerParameters

    output.mkdir(parents=True, exist_ok=True)
    runs = ("control", *NEGATIVE)
    for variant in runs:
        verify_artifact(variant, artifacts / f"rag-demo-{variant}")
        # The archive receives only the strict metric envelope, not verdicts, rows,
        # or raw answers. Copy the original downloaded JSON without translating it.
        (output / f"{variant}.json").write_bytes(
            (artifacts / f"rag-demo-{variant}" / "metrics.json").read_bytes()
        )

    # Same row count, same IDs and metric values, but a different annotation.
    swapped = (*CASES[:-1], replace(CASES[-1], answer="changed annotation"))
    drift = load(output / "control.json") | {"dataset": dataset(swapped)}
    frozen = load(FROZEN)
    require(drift["dataset"] != frozen["dataset"], "same-count suite edit was not fingerprinted")
    require(not gate(drift, load(POLICY), frozen)["passed"], "gate accepted mismatched suite")
    emit(output / "suite-drift.json", drift)
    directions = {name: v[0] for name, v in CONTRACT.items()} | {
        f"case.{case.id}.grounded": "higher" for case in CASES
    }
    emit(output / "index.json", {
        "schema_version": 1,
        "runs": {name: f"{name}.json" for name in (*runs, "suite-drift")},
        "directions": directions,
    })

    command = StdioServerParameters(command=sys.executable, args=[
        str(ROOT / "eval_mcp.py"), "--archive", str(output.resolve())
    ])
    report = {}
    markdown = [
        "## Real CI artifacts → MCP", "",
        "| Candidate | Case | Fictional question | Offline failure diagnosis |",
        "|---|---|---|---|",
    ]
    async with Client(command, read_timeout_seconds=12) as client:
        tools = await client.list_tools()
        require(any(tool.name == "compare_runs" for tool in tools.tools), "compare tool not discovered")
        for variant in (*NEGATIVE, "suite-drift"):
            response = await client.call_tool("compare_runs", {
                "baseline_id": "control", "candidate_id": variant,
            })
            require(not response.is_error and response.structured_content is not None,
                    f"{variant}: MCP compare failed")
            r = response.structured_content
            report[variant] = r
            if variant == "suite-drift":
                require(r["status"] == "dataset-mismatch" and not r["changes"],
                        "MCP compared incompatible suites")
                continue
            changed = {x["metric"].split(".")[1] for x in r["changes"]
                       if x["status"] == "regressed" and x["metric"].startswith("case.")}
            require(r["status"] == "compared" and changed == NEGATIVE[variant],
                    f"{variant}: unexpected MCP case regressions: {changed}")
            _, rows = collect(variant)
            for row in rows:
                if row["case"] in changed:
                    case = next(c for c in CASES if c.id == row["case"])
                    if variant == "narrow":
                        require(row["failure"] == "missed_conflict" and row["oracle_grounded"],
                                "narrow mutation did not miss a conflict")
                    markdown.append(f'| {variant} | `{case.id}` | {case.question} | {row["failure"]} |')
    emit(output / "mcp-comparison.json", report)
    markdown += ["", "A same-count annotation change was refused by both the gate and MCP.", "",
                 "No raw prompts, responses, or customer data were passed to MCP."]
    (output / "triage.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print("\n".join(markdown))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Eval Actions Kit evaluator entry point")
    mode.add_argument("--freeze-to", type=Path, help="Explicit baseline/policy review output")
    mode.add_argument("--inspect", type=Path, help="Directory holding downloaded CI artifacts")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.output:
        mutation = os.getenv("RAG_DEMO_VARIANT", "control")
        require(mutation == "control" or mutation in MUTANTS, "unknown RAG_DEMO_VARIANT")
        emit(args.output, collect(None if mutation == "control" else mutation)[0])
    elif args.freeze_to:
        freeze(args.freeze_to)
    elif args.archive:
        asyncio.run(inspect(args.inspect, args.archive))
    else:
        parser.error("--inspect requires --archive")


if __name__ == "__main__":
    main()
