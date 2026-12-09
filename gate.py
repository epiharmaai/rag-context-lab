"""A dependency-free v1 evaluation contract and CI regression gate."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
MAX_BYTES = 1_000_000


class ContractError(ValueError):
    pass


def strict_object(items):
    output = {}
    for key, value in items:
        if key in output:
            raise ContractError("duplicate JSON key")
        output[key] = value
    return output


def load(path):
    try:
        if not path.is_file() or path.is_symlink() or path.stat().st_size>MAX_BYTES:
            raise ContractError("file missing, symlink, or over 1 MB")
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=strict_object)
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise ContractError("cannot read JSON") from None


def dump(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n", encoding="utf-8")


def number(x):
    return type(x) in (float,int) and abs(x)<=1e100 and math.isfinite(x)


def count(x):
    return type(x) is int and 0<x<=10**12


def header(raw, key):
    if (not isinstance(raw,dict) or set(raw)!={"schema_version","dataset",key}
            or type(raw.get("schema_version")) is not int or raw["schema_version"]!=1
            or not isinstance(raw.get("dataset"),str) or not NAME.fullmatch(raw["dataset"])
            or not isinstance(raw.get(key),dict) or not 1<=len(raw[key])<=100):
        raise ContractError(f"invalid v1 {key} envelope")
    return raw


def validate_metrics(raw):
    raw=header(raw,"metrics")
    for name,row in raw["metrics"].items():
        if (not NAME.fullmatch(name) or not isinstance(row,dict) or set(row)!={"value","n"}
                or not number(row["value"]) or not count(row["n"])):
            raise ContractError("invalid metric name, value, or denominator")
    return raw


def validate_policy(raw):
    raw=header(raw,"rules")
    for name,row in raw["rules"].items():
        if (not NAME.fullmatch(name) or not isinstance(row,dict)
                or set(row)-{"direction","min_n","limit","max_regression"}
                or row.get("direction") not in ("higher","lower") or not count(row.get("min_n"))
                or not ({"limit","max_regression"} & set(row))
                or ("limit" in row and not number(row["limit"]))
                or ("max_regression" in row and
                    (not number(row["max_regression"]) or row["max_regression"]<0))):
            raise ContractError("invalid rule name, threshold, direction, or denominator")
    return raw


def within(workspace, path):
    if not path:
        raise ContractError("workspace-relative file path required")
    relative=Path(path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ContractError("absolute or parent path rejected")
    resolved=(workspace/relative).resolve()
    if not resolved.is_relative_to(workspace):
        raise ContractError("file escapes workspace")
    return resolved


def run_eval(workspace, entry, report, timeout):
    start=time.monotonic()
    report.mkdir(parents=True,exist_ok=True)
    state={"status":"retry_required"}
    try:
        source=within(workspace,entry)
        if not source.is_file() or source.suffix!=".py":
            raise ContractError("evaluator must be a workspace Python file")
        if not 1<=timeout<=3600:
            raise ContractError("timeout must be between 1 and 3600 seconds")
        # No shell interpolation. Do not pipe evaluator output into CI logs or patch files.
        for key in ("metrics.json","execution.json","gate.json","summary.md"):
            (report/key).unlink(missing_ok=True)
        with tempfile.TemporaryDirectory(prefix="eval-raw-") as raw_dir:
            raw=Path(raw_dir)/"metrics.json"
            blocked={"GITHUB_OUTPUT","GITHUB_ENV","GITHUB_PATH","GITHUB_STEP_SUMMARY",
                     "GITHUB_STATE","GITHUB_TOKEN","GH_TOKEN"}
            env={k:v for k,v in os.environ.items() if k not in blocked}
            completed=subprocess.run([sys.executable,str(source),"--output",str(raw)],
                                     cwd=workspace,timeout=timeout,env=env,
                                     stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
            if completed.returncode:
                state={"status":"evaluator_exit","exit_code":completed.returncode}
            else:
                metrics=validate_metrics(load(raw))
                dump(report/"metrics.json",metrics)
                state={"status":"ok"}
    except subprocess.TimeoutExpired:
        state={"status":"timeout"}
    except ContractError as error:
        state={"status":"invalid_evaluation","reason":str(error)}
    except OSError:
        state={"status":"runner_io_error"}
    state["seconds"]=round(time.monotonic()-start,3)
    dump(report/"execution.json",state)
    return state


def gate(candidate, policy, baseline):
    result={"dataset":policy["dataset"],"checks":[],"errors":[]}
    if candidate["dataset"]!=policy["dataset"] or (baseline and baseline["dataset"]!=policy["dataset"]):
        result["errors"].append("dataset version mismatch between policy, candidate, or baseline")
        return result | {"passed":False}
    required=policy["rules"]
    for name, rule in sorted(required.items()):
        c=candidate["metrics"].get(name)
        b=baseline["metrics"].get(name) if baseline else None
        reasons=[]
        if c is None:
            reasons.append("missing candidate metric")
        elif c["n"]<rule["min_n"]:
            reasons.append("candidate sample below minimum")
        if "max_regression" in rule:
            if b is None:
                reasons.append("missing baseline metric")
            elif b["n"]<rule["min_n"]:
                reasons.append("baseline sample below minimum")
            if c is not None and b is not None and c["n"]!=b["n"]:
                reasons.append("candidate/baseline sample counts differ")
        sign=1 if rule["direction"]=="higher" else -1
        if c is not None and "limit" in rule and sign*(c["value"]-rule["limit"]) < -1e-12:
            reasons.append("absolute limit")
        loss=0.0 if c and b and c["value"]==b["value"] else (
            sign*(b["value"]-c["value"]) if c and b else None)
        if loss is not None and "max_regression" in rule and loss-rule["max_regression"]>1e-12:
            reasons.append("regression budget")
        result["checks"].append({"metric":name,"candidate":c,"baseline":b,"loss":loss,
                                 "rule":rule,"reasons":reasons})
    return result | {"passed":not any(x["reasons"] for x in result["checks"])}


def render(result):
    rows=["## Evaluation gate: "+("PASS" if result["passed"] else "FAIL"),""]
    rows.extend("- "+error for error in result["errors"])
    if result["checks"]:
        rows+=["","| Metric | Candidate (n) | Baseline (n) | Result |","|---|---:|---:|---|"]
        def fmt(m): return f"{m['value']:.6g} ({m['n']})" if m else "–"
        for c in result["checks"]:
            status=", ".join(c["reasons"]) or "pass"
            rows.append(f"| `{c['metric']}` | {fmt(c['candidate'])} | {fmt(c['baseline'])} | {status} |")
    return "\n".join(rows)+"\n"


def evaluate_gate(workspace, report, policy_path, baseline_path):
    try:
        execution=load(report/"execution.json")
        if execution["status"]!="ok":
            message=f"evaluation did not produce valid metrics ({execution['status']})"
            if "reason" in execution:
                message+=": "+execution["reason"]
            result={"passed":False,"errors":[message],"checks":[]}
        else:
            c=validate_metrics(load(report/"metrics.json"))
            p=validate_policy(load(within(workspace,policy_path)))
            b=validate_metrics(load(within(workspace,baseline_path))) if baseline_path else None
            result=gate(c,p,b)
    except ContractError as error:
        result={"passed":False,"errors":[str(error)],"checks":[]}
    dump(report/"gate.json",result)
    (report/"summary.md").write_text(render(result),encoding="utf-8")
    return result


def emit_path(key,value):
    if os.getenv("GITHUB_OUTPUT"):
        if "\n" in str(value) or "\r" in str(value):
            raise ContractError("invalid workflow output")
        with Path(os.environ["GITHUB_OUTPUT"]).open("a",encoding="utf-8") as file:
            file.write(f"{key}={value}\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("run","gate","local"))
    parser.add_argument("--entry",default=os.getenv("EVAL_ENTRY"))
    parser.add_argument("--policy",default=os.getenv("EVAL_POLICY"))
    parser.add_argument("--baseline",default=os.getenv("EVAL_BASELINE"))
    parser.add_argument("--timeout",type=int,default=os.getenv("EVAL_TIMEOUT","120"))
    parser.add_argument("--report-dir",type=Path,default=os.getenv("EVAL_REPORT_DIR"))
    args=parser.parse_args()
    ws=Path(os.environ.get("GITHUB_WORKSPACE",Path.cwd())).resolve()
    report=args.report_dir
    if args.phase=="run":
        report=Path(tempfile.mkdtemp(prefix="eval-report-",dir=os.getenv("RUNNER_TEMP")))
        emit_path("report_dir",report)
    elif report is None:
        parser.error("--report-dir is required")
    if args.phase in ("run","local"):
        run_eval(ws,args.entry,report,args.timeout)
    if args.phase=="run":
        return 0  # Gate renders and fails separately even if evaluation timed out.
    result=evaluate_gate(ws,report,args.policy,args.baseline)
    summary=render(result)
    print(summary)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a",encoding="utf-8") as file:
            file.write(summary)
    emit_path("passed",str(result["passed"]).lower())
    return 0 if result["passed"] else 1


if __name__=="__main__":
    sys.exit(main())
