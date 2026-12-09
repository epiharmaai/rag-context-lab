"""CLI: benchmark, inspect a query, or control evidence position with a local LLM."""
import argparse
from dataclasses import asdict
import json
import statistics
import time

from corpus import CASES, corpus
from lab import Lab, STRATEGIES
from model import generate


def score(case, result):
    context_ids = {line["id"] for line in result["context"]}
    gold = set(case.gold)
    cited = set(result["citations"])
    valid = result["status"] != "invalid-model-output"
    raw = result["answer"]
    exact = valid and (raw == case.answer if raw is None or case.answer is None
                       else raw.strip().casefold() == case.answer.casefold())
    cited_exact = exact and cited == gold
    return {"case":case.id, "slice":case.slice, "gold":list(case.gold), "expected":case.answer,
            "exact":bool(exact), "evidence_complete":bool(gold <= context_ids) if gold else None,
            "grounded_exact":bool(cited_exact), "units":result["context_units"],
            "searches":sum(step["step"] == "search" for step in result["trace"]), "result":result}


def summarize(rows):
    return {"cases":len(rows), "exact":sum(r["exact"] for r in rows),
            "grounded":sum(r["grounded_exact"] for r in rows),
            "complete":sum(r["evidence_complete"] is True for r in rows),
            "evidence_cases":sum(r["evidence_complete"] is not None for r in rows),
            "median_units":statistics.median(r["units"] for r in rows),
            "search_calls":sum(r["searches"] for r in rows)}


def evaluate():
    lab = Lab(corpus())
    configs = {s:{} for s in STRATEGIES}
    configs.update({
        "rerank/sliding":dict(strategy="rerank",chunker="sliding"),
        "rerank/doc-whole":dict(strategy="rerank",chunker="doc",mode="whole"),
        "rerank/doc-compact":dict(strategy="rerank",chunker="doc",mode="compact"),
        "rerank/wider":dict(strategy="rerank",k=8,budget=150),
        "adaptive/one-round":dict(strategy="adaptive",max_rounds=1),
        "adaptive/top-one":dict(strategy="adaptive",k=1),
        "graph/two-nodes":dict(strategy="graph",max_nodes=2),
    })
    all_rows = {}
    for name, cfg in configs.items():
        strategy = cfg.get("strategy", name)
        all_rows[name] = [score(c, lab.run(c.question, **({"strategy":strategy} | cfg))) for c in CASES]
    agg = {}
    for name, rows in all_rows.items():
        agg[name] = {"all":summarize(rows)} | {
            s:summarize([r for r in rows if r["slice"] == s])
            for s in ("concentrated", "distributed", "guardrail")
        }
    return {"config":{"default_budget":65, "default_k":3, "metric_unit":"regex words + citation IDs",
                      "reader":"deterministic", "corpus_documents":len(corpus()),
                      "note":"Full context is an uncapped reference, not budget-matched."},
            "summary":agg, "cases":all_rows}


def positions(lab, case, model, port, num_ctx):
    if not case.gold or case.answer is None:
        raise ValueError("Choose an answerable case with gold evidence.")
    full = lab.run(case.question, "long")
    evidence = [line for line in full["context"] if line["id"] in case.gold]
    filler = [line for line in full["context"] if line["id"] not in case.gold]
    rows = []
    for pos, index in (("start",0), ("middle",len(filler)//2), ("end",len(filler))):
        item = full | {"context":filler[:index] + evidence + filler[index:]}
        t0 = time.perf_counter()
        response = item | generate(item, model, port=port, num_ctx=num_ctx)
        rows.append({"position":pos, "wall_seconds":round(time.perf_counter()-t0, 3),
                     "score":score(case, response) | {"result":None},
                     "answer":response["answer"], "citations":response["citations"],
                     "status":response["status"], "prompt_tokens":response.get("prompt_tokens")})
    return {"case":asdict(case), "model":model, "num_ctx":num_ctx,
            "design":"Same evidence and distractors; move gold block only (oracle experiment).",
            "results":rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    bench = subs.add_parser("bench")
    bench.add_argument("--json", metavar="PATH")
    ask = subs.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--strategy", choices=STRATEGIES, default="rerank")
    ask.add_argument("--budget", type=int, default=65)
    ask.add_argument("--chunks", choices=["sentence","sliding","doc"], default="sentence")
    ask.add_argument("--k", type=int, default=3)
    ask.add_argument("--scope", default="*")
    ask.add_argument("--remember", help="Explicitly confirm a referent in this CLI session only")
    pos = subs.add_parser("position")
    pos.add_argument("case", choices=[c.id for c in CASES if c.answer is not None])
    for command in (ask, pos):
        command.add_argument("--ollama", metavar="MODEL", required=command is pos)
        command.add_argument("--port", type=int, default=11434)
        command.add_argument("--num-ctx", type=int, default=8192)
    args = parser.parse_args()
    if args.command == "bench":
        report = evaluate()
        if args.json:
            with open(args.json, "w", encoding="utf-8") as file:
                json.dump(report, file, indent=2)
                file.write("\n")
        print(f"{'pipeline':22} {'grounded':>8} {'direct':>6} {'multi':>5} {'guard':>5} {'evidence':>8} {'units':>6} {'calls':>5}")
        for name, groups in report["summary"].items():
            all_ = groups["all"]
            count = lambda g: f"{groups[g]['grounded']}/{groups[g]['cases']}"
            ev = f"{all_['complete']}/{all_['evidence_cases']}"
            print(f"{name:22} {count('all'):>8} {count('concentrated'):>6} {count('distributed'):>5}"
                  f" {count('guardrail'):>5} {ev:>8} {all_['median_units']:>6} {all_['search_calls']:>5}")
        return
    lab = Lab(corpus())
    if args.command == "position":
        result = positions(lab, next(c for c in CASES if c.id == args.case),
                           args.ollama, args.port, args.num_ctx)
    else:
        if args.remember:
            lab.memory.confirm("public", "local", args.remember)
        result = lab.run(args.question, args.strategy, chunker=args.chunks, scope=args.scope,
                         budget=args.budget, k=args.k, session="local")
        if args.ollama:
            result["llm"] = generate(result, args.ollama, port=args.port, num_ctx=args.num_ctx)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
