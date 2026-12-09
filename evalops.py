"""Layered paired evaluation, a deterministic quality gate, and a telemetry CLI."""
from collections import Counter
import argparse
import json
import math
from pathlib import Path
import statistics
import time
from uuid import uuid4

from corpus import CASES, corpus
from lab import Lab, STRATEGIES, TERMS, extract, plan, read, Line
from model import generate
from run import score

SCHEMA = "rag-context-telemetry/v1"
LIMITS = {"grounded":18, "distributed":6, "guardrails":4, "trajectory_invalid":0,
          "max_search_calls":28, "max_median_units":12}
MUTANTS = {"narrow":{"k":1}, "one-round":{"max_rounds":1}}


def trajectory(question, steps, sources, *, max_rounds=3):
    """Validate visible tool behavior, not hidden reasoning or reference text."""
    searches = [s for s in steps if s["step"] == "search"]
    spec = plan(question)
    errors, duplicate = [], 0
    if not spec:
        return {"calls":len(searches), "errors":["unsupported-plan"], "duplicate":0}
    entity, relations = spec
    seen = set()
    for i, step in enumerate(searches):
        q = step["query"]
        if q in seen:
            errors.append("duplicate-search")
            duplicate += 1
        seen.add(q)
        if entity is None or i >= len(relations) or i >= max_rounds:
            errors.append("unnecessary-or-over-budget")
            continue
        rel = relations[i]
        obs = step.get("observation", {})
        if q != f"{entity} {TERMS[rel]}" or (obs.get("entity"),obs.get("relation")) != (entity,rel):
            errors.append("wrong-hop")
        candidates = step.get("candidate_ids", ())
        actual = []
        for source in candidates:
            fact = extract(sources.get(source,""))
            if fact and fact[:2] == (entity,rel):
                actual.append((source,fact[2]))
        values = {v.casefold() for _,v in actual}
        next_entity = next(iter(values)) if len(values) == 1 else None
        if obs.get("next_entity") != next_entity or set(obs.get("sources",())) != {s for s,_ in actual}:
            errors.append("observation-not-supported")
        entity = next_entity
    if not searches or (len(searches)<min(max_rounds,len(relations)) and entity is not None):
        errors.append("stopped-too-early")
    return {"calls":len(searches), "errors":errors, "duplicate":duplicate}


def assess(case, result, full_context, *, max_rounds=3):
    expected = set(case.gold)
    context = [l["id"] for l in result["context"]]
    trace = result["trace"]
    candidate_sets = [step["candidate_ids"] for step in trace if step["step"] == "search"]
    if candidate_sets:
        ranked = list(dict.fromkeys(x for stage in candidate_sets for x in stage))
    elif result["strategy"]=="graph":
        ranked = list(dict.fromkeys(trace[0]["sources"]))
    else:
        ranked = context
    candidate_recall = len(expected.intersection(ranked))/len(expected) if expected else None
    context_recall = len(expected.intersection(context))/len(expected) if expected else None
    rr = next((1/i for i, item in enumerate(ranked, 1) if item in expected), 0.0) if expected else None
    base = score(case, result)
    by_id = {l["id"]:l["text"] for l in full_context}
    oracle_lines = tuple(Line(id, "", by_id[id]) for id in case.gold)
    a, cites, status = read(oracle_lines, case.question)
    oracle = score(case, result | {"answer":a,"citations":list(cites),"status":status,
                                   "context":[{"id":l.id,"text":l.text} for l in oracle_lines]})
    t = trajectory(case.question, trace, by_id, max_rounds=max_rounds) if result["strategy"]=="adaptive" else None
    if base["grounded_exact"]:
        failure = None
    elif case.answer is None and result["answer"] is not None:
        failure = ("missed_conflict" if expected and context_recall != 1
                   else "false_accept")
    elif candidate_recall is not None and candidate_recall < 1:
        failure = "candidate_miss"
    elif context_recall is not None and context_recall < 1:
        failure = "packing_loss"
    elif base["exact"]:
        failure = "citation_error"
    else:
        failure = "reader_error"
    return {"case":case.id,"slice":case.slice,"candidate_recall":candidate_recall,
            "context_recall":context_recall,"candidate_rr":rr,
            "oracle_grounded":oracle["grounded_exact"],"exact":base["exact"],
            "grounded":base["grounded_exact"],"failure":failure,
            "search_calls":base["searches"],"units":base["units"],
            "trajectory":t,"gold":case.gold,"candidate_ids":ranked,"context_ids":context,
            "answer_status":result["status"],"citations":result["citations"]}


def mean(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return statistics.mean(values) if values else None


def evaluate(mutation=None):
    lab = Lab(corpus())
    report = {}
    for name in ("rerank", "adaptive", "graph"):
        kwargs = MUTANTS[mutation] if mutation and name=="adaptive" else {}
        rows = [assess(c, lab.run(c.question,name,**kwargs), lab.run(c.question,"long")["context"],
                       max_rounds=kwargs.get("max_rounds",3)) for c in CASES]
        report[name] = {
            "grounded":sum(r["grounded"] for r in rows),
            "distributed":sum(r["grounded"] for r in rows if r["slice"]=="distributed"),
            "guardrails":sum(r["grounded"] for r in rows if r["slice"]=="guardrail"),
            "answer_exact":sum(r["exact"] for r in rows),
            "oracle_grounded":sum(r["oracle_grounded"] for r in rows),
            "trajectory_invalid":sum(bool(r["trajectory"]["errors"]) for r in rows) if name=="adaptive" else None,
            "candidate_mrr":mean(rows,"candidate_rr"),
            "candidate_recall":mean(rows,"candidate_recall"),
            "context_recall":mean(rows,"context_recall"),
            "search_calls":sum(r["search_calls"] for r in rows),
            "median_units":statistics.median(r["units"] for r in rows),
            "errors":dict(Counter(r["failure"] for r in rows if r["failure"])),
            "rows":rows,
        }
    return {"fixture_cases":len(CASES),"diagnostic":"oracle is same reader with annotated evidence only",
            "systems":report,"mutation":mutation}


def gate(report):
    result = report["systems"]["adaptive"]
    errors = [f"{k}: {result[k]} < required {LIMITS[k]}" for k in ("grounded","distributed","guardrails")
              if result[k]<LIMITS[k]]
    errors += [f"{k}: {result[k]} > cap {LIMITS[limit]}" for k,limit in
               (("trajectory_invalid","trajectory_invalid"),("search_calls","max_search_calls"),
                ("median_units","max_median_units")) if result[k]>LIMITS[limit]]
    return errors


def measure(lab, case, strategy, *, ollama=None, rates=None, generator=generate):
    """One event per request; never exports prompts, answers, IDs of sources, or raw exceptions."""
    begin = time.perf_counter_ns()
    durations, result = {}, {}
    failed = False
    try:
        result = lab.run(case.question,strategy,measurements=durations)
        if ollama:
            gbegin = time.perf_counter_ns()
            try:
                generation = generator(result,ollama)
                result |= generation
                if result["status"]=="model" and result["answer"] is None:
                    result["status"]="model-abstain"
            finally:
                durations["model_ms"] = (time.perf_counter_ns()-gbegin)/1e6
    except Exception:
        failed = True
    in_tokens, out_tokens = result.get("prompt_tokens"), result.get("completion_tokens")
    # Rates are injected experimental USD per million values, never hard-coded provider prices.
    usage_valid = all(type(x) is int and x>=0 for x in (in_tokens, out_tokens))
    if rates is not None and (len(rates)!=2 or not all(math.isfinite(x) and x>=0 for x in rates)):
        raise ValueError("Supply finite nonnegative input/output prices.")
    cost = sum(x*r for x,r in zip((in_tokens,out_tokens),rates))/1e6 if rates and usage_valid else None
    calls = [x for x in result.get("trace",[]) if x["step"]=="search"]
    return {"schema":SCHEMA,"request_id":str(uuid4()),"traffic":"local-probe",
            "build":"evalops-v1","ts_unix":time.time(),"strategy":strategy,"slice":case.slice,
            "backend":result.get("model",ollama) if ollama else "offline",
            "status":"error" if failed else result.get("status","error"),
            "wall_ms":(time.perf_counter_ns()-begin)/1e6,
            "stage_ms":durations,"search_calls":len(calls),
            "cache_hits":sum(bool(x["cached"]) for x in calls),
            "context_units":result.get("context_units"),"input_tokens":in_tokens,
            "output_tokens":out_tokens,"cost_usd_estimate":cost}


def percentile95(values):
    ordered=sorted(values)
    return ordered[math.ceil(len(ordered)*.95)-1] if ordered else None


def aggregate(events, *, p95_slo_ms=250, max_error_rate=.02, min_samples=10,
              input_p95_cap=None, mean_cost_cap=None, since=None):
    groups = {}
    for e in events:
        if e["schema"]!=SCHEMA:
            raise ValueError("Unknown schema")
        if since is not None and e["ts_unix"]<since:
            continue
        key = (e["strategy"],e["backend"],e["traffic"],e["build"])
        groups.setdefault(key,[]).append(e)
    rollups = []
    for key, rows in sorted(groups.items()):
        n=len(rows)
        lat=sorted(e["wall_ms"] for e in rows)
        p95=percentile95(lat)
        errors=sum(e["status"] in ("error","invalid-model-output") for e in rows)
        calls=sum(e["search_calls"] for e in rows)
        hits=sum(e["cache_hits"] for e in rows)
        fields=("input_tokens","output_tokens","cost_usd_estimate")
        sums={f:[e[f] for e in rows if e[f] is not None] for f in fields}
        alerts=(["p95_latency"] if p95>p95_slo_ms else []) + (["error_rate"] if errors/n>max_error_rate else [])
        input_p95=percentile95(sums["input_tokens"])
        cost_values=sums["cost_usd_estimate"]
        mean_cost=statistics.mean(cost_values) if cost_values else None
        if input_p95_cap is not None and input_p95 is not None and input_p95>input_p95_cap:
            alerts.append("input_tokens_p95")
        if mean_cost_cap is not None and mean_cost is not None and mean_cost>mean_cost_cap:
            alerts.append("mean_cost")
        stages={k:percentile95([e["stage_ms"][k] for e in rows if k in e["stage_ms"]])
                for k in sorted({k for e in rows for k in e["stage_ms"]})}
        rollups.append(dict(zip(("strategy","backend","traffic","build"),key)) |
                       {"n":n,"p50_ms":statistics.median(lat),"p95_ms":p95,"error_rate":errors/n,
                        "cache_hit_rate":hits/calls if calls else None,
                        "stage_p95_ms":stages,"input_tokens_p95":input_p95,
                        "mean_cost_usd_estimate":mean_cost,
                        "partial_usage":any(0<len(v)<n for v in sums.values()),
                        "usage":{f:{"sum":sum(sums[f]) if sums[f] else None,
                                    "observed":len(sums[f]),"total":n} for f in fields},
                        "abstention_rate":sum(e["status"] in ("insufficient-evidence","conflict",
                                                             "unsupported-question","model-abstain") for e in rows)/n,
                        "alerts":alerts if n>=min_samples else [],"low_sample":n<min_samples})
    return rollups


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="cmd",required=True)
    e=subs.add_parser("evaluate")
    e.add_argument("--out",type=Path)
    e.add_argument("--gate",action="store_true")
    e.add_argument("--mutation",choices=MUTANTS)
    p=subs.add_parser("probe")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--strategy",default="adaptive",choices=STRATEGIES)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--ollama")
    p.add_argument("--usd-per-million",nargs=2,type=float)
    m=subs.add_parser("monitor")
    m.add_argument("events",type=Path)
    m.add_argument("--p95-ms",type=float,default=250)
    m.add_argument("--input-p95-cap",type=float)
    m.add_argument("--mean-cost-cap",type=float)
    m.add_argument("--window-minutes",type=float)
    args=parser.parse_args()
    if args.cmd=="evaluate":
        report=evaluate(args.mutation)
        errors=gate(report) if args.gate else []
        report["gate_failures"]=errors
        if args.out:
            args.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        print(json.dumps({k:{a:b for a,b in v.items() if a!="rows"}
                          for k,v in report["systems"].items()} | {"gate_failures":errors},indent=2))
        return 1 if errors else 0
    if args.cmd=="probe":
        if args.repeats<1:
            parser.error("--repeats must be at least one")
        lab=Lab(corpus())
        with args.out.open("w",encoding="utf-8") as file:
            for _ in range(args.repeats):
                for case in CASES:
                    event=measure(lab,case,args.strategy,ollama=args.ollama,rates=args.usd_per_million)
                    file.write(json.dumps(event)+"\n")
        return 0
    with args.events.open(encoding="utf-8") as file:
        since=time.time()-60*args.window_minutes if args.window_minutes is not None else None
        print(json.dumps(aggregate([json.loads(l) for l in file],p95_slo_ms=args.p95_ms,
                                   input_p95_cap=args.input_p95_cap,mean_cost_cap=args.mean_cost_cap,
                                   since=since),indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
