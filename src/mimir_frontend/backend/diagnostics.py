"""Compilation timings, debug manifests, profiling dumps, and partition auditing."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
import uuid

import torch
from torch import fx

from .cache import shared_lib_suffix, target_repr

_last_compile_timings: dict[str, float] | None = None


def last_compile_timings() -> dict[str, float] | None:
    """Wall-clock seconds per stage of the most recent compile, or None after a cache hit."""
    return dict(_last_compile_timings) if _last_compile_timings is not None else None


def record_last_compile_timings(timings: dict[str, float] | None) -> None:
    global _last_compile_timings
    _last_compile_timings = timings


def timed(timings: dict[str, float], stage: str, function):
    started = time.perf_counter()
    try:
        return function()
    finally:
        timings[stage] = time.perf_counter() - started


def write_debug_manifest(path: Path, payload: dict) -> None:
    """Atomically publish compilation state without recording tensor values."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def tensor_manifest(shapes, dtypes) -> list[dict]:
    return [
        {"shape": [d if isinstance(d, int) else str(d) for d in shape], "dtype": str(dtype)}
        for shape, dtype in zip(shapes, dtypes, strict=True)
    ]


def decomposition_manifest(policy) -> dict[str, list[str]]:
    return {
        field_name: [target_repr(operator) for operator in getattr(policy, field_name)]
        for field_name in ("fallback", "preserve", "triggers")
    }


def artifact_names(build_dir: Path, name: str) -> list[str]:
    candidates = (
        f"{name}_pre.mim",
        f"{name}_post.mim",
        f"{name}_failed.mim",
        f"{name}.ll",
        f"{name}{shared_lib_suffix()}",
        f"{name}_profile.txt",
        f"{name}_profile.json",
    )
    return [candidate for candidate in candidates if (build_dir / candidate).exists()]


def emit_profile(driver, profile: str, build_dir: Path, name: str, debug_dir) -> None:
    """Publish all completed phase spans, including those from failed compiles."""
    report = {
        "summary": driver.profile_summary,
        "tree": driver.profile_tree,
        "trace": driver.profile_trace,
    }[profile]()
    if profile == "trace" or debug_dir:
        dest = build_dir / f"{name}_profile.{'json' if profile == 'trace' else 'txt'}"
        dest.write_text(report)
        print(f"[mimir] {name}: phase profile written to {dest}", file=sys.stderr)
    else:
        print(f"[mimir] {name}: phase profile\n{report}", file=sys.stderr)


def _tensor_spec(tensor: torch.Tensor) -> dict[str, Any]:
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}


@dataclass
class PartitionAudit:
    index: int
    node_count: int
    operators: dict[str, int]
    inputs: list[dict[str, Any]]
    compile_seconds: float
    execution_seconds: list[float] = field(default_factory=list)


class AuditedMimirBackend:
    """Wrap ``mimir_backend`` and retain one deterministic record per partition."""

    def __init__(self, *, options: dict[str, Any] | None = None):
        self.options = dict(options or {})
        self.partitions: list[PartitionAudit] = []

    def __call__(self, gm: fx.GraphModule, example_inputs, **kwargs):
        from .compiler import mimir_backend

        options = dict(self.options)
        options.update(kwargs.pop("options", None) or {})
        if kwargs:
            raise TypeError(f"unknown audited backend arguments: {sorted(kwargs)}")

        operators = Counter(
            str(node.target) for node in gm.graph.nodes if node.op == "call_function"
        )
        start = time.perf_counter()
        compiled = mimir_backend(gm, example_inputs, options=options)
        compile_seconds = time.perf_counter() - start
        record = PartitionAudit(
            index=len(self.partitions),
            node_count=len(list(gm.graph.nodes)),
            operators=dict(sorted(operators.items())),
            inputs=[_tensor_spec(tensor) for tensor in example_inputs],
            compile_seconds=compile_seconds,
        )
        self.partitions.append(record)

        def measured(*args):
            start = time.perf_counter()
            result = compiled(*args)
            record.execution_seconds.append(time.perf_counter() - start)
            return result

        return measured

    def report(self, *, model: str, metadata: dict[str, Any] | None = None):
        graph_breaks = {
            str(reason): count
            for reason, count in torch._dynamo.utils.counters["graph_break"].items()
        }
        return {
            "model": model,
            "metadata": dict(metadata or {}),
            "graph_breaks": dict(sorted(graph_breaks.items())),
            "partitions": [asdict(partition) for partition in self.partitions],
        }

    def write_json(
        self,
        path: str | Path,
        *,
        model: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        Path(path).write_text(
            json.dumps(self.report(model=model, metadata=metadata), indent=2, sort_keys=True)
            + "\n"
        )
