"""Read-only, bounded startup snapshot for Eval Actions Kit metric artifacts."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import stat
from types import MappingProxyType
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$"
FILE_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,90}\.json$"
ID = Annotated[str, Field(min_length=1, max_length=96, pattern=ID_PATTERN)]
LIMIT = Annotated[int, Field(ge=1, le=16)]
MAX_BYTES = 262_144
MAX_RUNS = 32
MAX_METRICS = 100
Direction = Literal["higher", "lower"]


class ArchiveError(ValueError):
    """Safe diagnostic: never includes document contents or host paths."""


class Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Metric(Model):
    name: str
    value: float
    n: int
    direction: Direction | None


class RunSummary(Model):
    run_id: str
    dataset: str
    metric_count: int
    resource_uri: str


class RunPage(Model):
    runs: tuple[RunSummary, ...]
    next_after: str | None


class RunDetail(Model):
    run: RunSummary
    metrics: tuple[Metric, ...]


class Change(Model):
    metric: str
    baseline: float | None
    candidate: float | None
    baseline_n: int | None
    candidate_n: int | None
    delta: float | None
    direction: Direction | None
    status: Literal[
        "improved", "regressed", "unchanged", "unclassified",
        "sample-size-changed", "missing-baseline", "missing-candidate",
    ]


class Comparison(Model):
    baseline: RunSummary
    candidate: RunSummary
    status: Literal["compared", "dataset-mismatch"]
    changes: tuple[Change, ...]
    regression_count: int
    noncomparable_count: int


def safe_id(value):
    return isinstance(value, str) and re.fullmatch(ID_PATTERN, value) is not None


def strict_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ArchiveError("duplicate JSON field")
        result[key] = value
    return result


def numeric_constant(_):
    raise ArchiveError("nonfinite JSON value")


def load_json(directory: Path, name: str):
    """Do not follow file symlinks. Catalog contains file basenames only."""
    if not isinstance(name, str) or not re.fullmatch(FILE_PATTERN, name):
        raise ArchiveError("archive entries must be plain JSON basenames")
    path = directory / name
    fd = None
    try:
        if path.is_symlink() or not path.is_file():
            raise ArchiveError("archive entries must be regular files")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(path, flags | getattr(os, "O_BINARY", 0))
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ArchiveError("archive entries must be regular files")
        with os.fdopen(fd, "rb") as f:
            fd = None
            raw = f.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ArchiveError("archive file exceeds 256 KiB")
        return json.loads(raw, object_pairs_hook=strict_object, parse_constant=numeric_constant)
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError, ValueError) as error:
        if isinstance(error, ArchiveError):
            raise
        raise ArchiveError("cannot read archive JSON") from None
    finally:
        if fd is not None:
            os.close(fd)


def exact(obj, fields):
    if not isinstance(obj, dict) or set(obj) != set(fields):
        raise ArchiveError("invalid archive object fields")


def version(obj):
    if type(obj.get("schema_version")) is not int or obj["schema_version"] != 1:
        raise ArchiveError("unsupported schema version")


class Archive:
    """Transport-independent query logic over immutable tenanted-by-process data."""

    def __init__(self, directory: Path):
        root = directory.resolve()
        manifest = load_json(root, "index.json")
        exact(manifest, ("schema_version", "runs", "directions"))
        version(manifest)
        indexes, directions = manifest["runs"], manifest["directions"]
        if not isinstance(indexes, dict) or not 1 <= len(indexes) <= MAX_RUNS:
            raise ArchiveError("archive must list 1 to 32 runs")
        if not isinstance(directions, dict) or len(directions) > MAX_METRICS:
            raise ArchiveError("invalid metric directions")
        if any(not safe_id(key) or value not in ("higher", "lower") for key, value in directions.items()):
            raise ArchiveError("invalid metric direction")
        runs = {}
        for run_id, filename in sorted(indexes.items()):
            if not safe_id(run_id) or filename == "index.json":
                raise ArchiveError("invalid run ID or manifest self-reference")
            file = load_json(root, filename)
            exact(file, ("schema_version", "dataset", "metrics"))
            version(file)
            if not safe_id(file["dataset"]) or not isinstance(file["metrics"], dict):
                raise ArchiveError("invalid dataset or metrics")
            if not 1 <= len(file["metrics"]) <= MAX_METRICS:
                raise ArchiveError("run must report 1 to 100 metrics")
            metrics = []
            for name, row in sorted(file["metrics"].items()):
                exact(row, ("value", "n"))
                x, n = row["value"], row["n"]
                if (not safe_id(name) or type(x) not in (int, float) or not abs(x) <= 1e100
                        or not math.isfinite(x) or type(n) is not int or not 1 <= n <= 10**12):
                    raise ArchiveError("invalid metric value, name, or sample count")
                metrics.append(Metric(name=name, value=x, n=n, direction=directions.get(name)))
            summary = RunSummary(run_id=run_id, dataset=file["dataset"], metric_count=len(metrics),
                                 resource_uri=f"eval://run/{run_id}/summary")
            runs[run_id] = RunDetail(run=summary, metrics=tuple(metrics))
        self._runs = MappingProxyType(runs)

    def get(self, run_id):
        if not safe_id(run_id) or run_id not in self._runs:
            raise ArchiveError("unknown run ID")
        return self._runs[run_id]

    def list(self, limit=8, after=None, dataset=None):
        if type(limit) is not int or not 1 <= limit <= 16:
            raise ArchiveError("invalid page size")
        if dataset is not None and not safe_id(dataset):
            raise ArchiveError("invalid dataset filter")
        ids = [key for key, value in self._runs.items() if dataset is None or value.run.dataset == dataset]
        if after is not None:
            if after not in ids:
                raise ArchiveError("cursor does not belong to this filtered archive")
            ids = ids[ids.index(after) + 1:]
        return RunPage(runs=tuple(self._runs[i].run for i in ids[:limit]),
                       next_after=ids[limit - 1] if len(ids) > limit else None)

    def compare(self, baseline_id, candidate_id):
        baseline, candidate = self.get(baseline_id), self.get(candidate_id)
        head = {"baseline":baseline.run, "candidate":candidate.run}
        if baseline.run.dataset != candidate.run.dataset:
            return Comparison(**head, status="dataset-mismatch", changes=(),
                              regression_count=0, noncomparable_count=0)
        before = {m.name:m for m in baseline.metrics}
        after = {m.name:m for m in candidate.metrics}
        changes = []
        for name in sorted(before.keys() | after.keys()):
            left, right = before.get(name), after.get(name)
            direction = (left or right).direction
            delta = None
            if left is None:
                status = "missing-baseline"
            elif right is None:
                status = "missing-candidate"
            elif left.n != right.n:
                status = "sample-size-changed"
            else:
                delta = right.value - left.value
                if math.isclose(left.value, right.value, abs_tol=1e-12, rel_tol=1e-12):
                    status = "unchanged"
                elif direction is None:
                    status = "unclassified"
                else:
                    status = "improved" if (delta > 0) == (direction == "higher") else "regressed"
            changes.append(Change(metric=name, baseline=left.value if left else None,
                                  candidate=right.value if right else None,
                                  baseline_n=left.n if left else None, candidate_n=right.n if right else None,
                                  delta=delta, direction=direction, status=status))
        return Comparison(**head, status="compared", changes=tuple(changes),
                          regression_count=sum(c.status == "regressed" for c in changes),
                          noncomparable_count=sum(c.delta is None for c in changes))
