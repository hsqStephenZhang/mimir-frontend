"""Core `torch.compile` backend entry point (`mimir_backend`) and Dynamo registration."""

from __future__ import annotations

from collections.abc import Callable
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import threading
import time

import mim
import torch
from torch import fx

from ..decomposition import apply_decomposition_policy, resolve_decomposition_policy
from ..io import build_model_function
from ..ir import (
    EXEC_PLUGINS,
    install_execution_compile_phase,
    is_sym_placeholder,
    placeholder_value,
    symbol_dim,
    symbol_names,
)
from .cache import (
    cache_key,
    cache_store,
    default_cache_dir,
    load_cached_library,
    mim_fingerprint,
    shared_lib_suffix,
)
from .diagnostics import (
    artifact_names,
    decomposition_manifest,
    emit_profile,
    record_last_compile_timings,
    tensor_manifest,
    timed,
    write_debug_manifest,
)
from .runtime import build_native_runner

# Dynamo intentionally keeps recurrent modules opaque unless this is enabled.
torch._dynamo.config.allow_rnn = True

# %ll.emit and mim.JIT write LLVM/shared-library artifacts relative to cwd.
_compile_lock = threading.Lock()


def make_temporary_build_dir(name: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=f"{name}-"))


def _check_tensors(
    tensors, what: str, *, allowed_dtypes=(torch.float32,), allow_scalar=False
) -> None:
    for i, t in enumerate(tensors):
        if not isinstance(t, torch.Tensor):
            raise NotImplementedError(
                f"mimir backend supports tensor {what} only, {what} {i} is {type(t).__name__}"
            )
        if t.dtype not in allowed_dtypes:
            supported = ", ".join(str(dtype) for dtype in allowed_dtypes)
            raise NotImplementedError(
                f"mimir backend supports {supported} {what}s, "
                f"{what} {i} has dtype {t.dtype}"
            )
        if t.dim() == 0 and not allow_scalar:
            raise NotImplementedError(f"mimir backend does not support 0-d tensor {what}s")


def _pack_outputs(gm: fx.GraphModule, out_shapes: list[tuple], symbolic: bool = False) -> None:
    """Rewrite the graph so it returns a single flat owned tensor."""
    output = next(n for n in gm.graph.nodes if n.op == "output")
    nodes = output.args[0]
    if len(nodes) == 1:
        if out_shapes[0]:
            with gm.graph.inserting_before(output):
                packed = gm.graph.call_function(
                    torch.ops.aten.clone.default, (nodes[0],)
                )
            output.args = (packed,)
        else:
            output.args = (nodes[0],)
    else:
        with gm.graph.inserting_before(output):
            flats = [
                gm.graph.call_function(
                    torch.reshape, (node, (-1 if symbolic else math.prod(shape),))
                )
                for node, shape in zip(nodes, out_shapes)
            ]
            packed = gm.graph.call_function(torch.cat, (flats, 0))
        output.args = (packed,)
    gm.graph.lint()
    gm.recompile()


def _output_tensors_from_metadata(container) -> list[torch.Tensor]:
    """Return Dynamo's FakeTensor output examples without executing the graph."""
    if not isinstance(container, (tuple, list)) or not all(
        isinstance(node, fx.Node) for node in container
    ):
        raise NotImplementedError(f"unsupported output structure: {container!r}")

    outputs = []
    for i, node in enumerate(container):
        value = node.meta.get("example_value", node.meta.get("val"))
        if not isinstance(value, torch.Tensor):
            raise NotImplementedError(
                "mimir backend requires tensor metadata for every output; "
                f"output {i} ({node.name}) has {type(value).__name__}"
            )
        outputs.append(value)
    return outputs


def _compile_world(driver, world, build_dir: Path, name: str, debug_dir, profile, timings):
    """Optimize, emit, and load one graph while cwd points at its build dir."""
    try:
        with _compile_lock:
            old_cwd = os.getcwd()
            os.chdir(build_dir)
            try:
                if debug_dir:
                    world.set(f"{name}_pre")
                    world.write()
                world.set(name)
                try:
                    timed(timings, "optimize", world.optimize)
                except Exception:
                    if debug_dir:
                        world.set(f"{name}_failed")
                        world.write()
                    raise
                if debug_dir:
                    world.set(f"{name}_post")
                    world.write()
                jit = mim.JIT(name, [name])
                lib = timed(timings, "jit", jit.compile_and_load)
                built_lib = Path(jit._get_so_path()).resolve()
            finally:
                os.chdir(old_cwd)
    finally:
        if profile:
            emit_profile(driver, profile, build_dir, name, debug_dir)
    return lib, built_lib


def mimir_backend(
    gm: fx.GraphModule,
    example_inputs: list[torch.Tensor],
    *,
    options: dict | None = None,
) -> Callable[..., tuple[torch.Tensor, ...]]:
    """Compile a Dynamo FX graph to native code through MimIR."""
    backend_started = time.perf_counter()
    timings: dict[str, float] = {}
    opts = dict(options or {})
    debug_dir = opts.pop("debug_dir", None) or os.environ.get("MIMIR_DEBUG_DIR")
    profile = opts.pop("profile", None) or os.environ.get("MIMIR_PROFILE")
    max_fp_iters = opts.pop("max_fp_iters", None) or os.environ.get("MIMIR_MAX_FP_ITERS")
    decomposition_policy = resolve_decomposition_policy(
        opts.pop("decomposition_policy", None)
    )
    cache_enabled = opts.pop("cache", True)
    cache_dir = Path(
        opts.pop("cache_dir", None)
        or os.environ.get("MIMIR_CACHE_DIR")
        or default_cache_dir()
    )
    if opts:
        raise TypeError(f"unknown mimir backend options: {sorted(opts)}")
    if profile is not None and profile not in ("summary", "tree", "trace"):
        raise ValueError(f"profile must be 'summary', 'tree', or 'trace', got {profile!r}")
    if max_fp_iters is not None:
        max_fp_iters = int(max_fp_iters)
        if max_fp_iters <= 0:
            raise ValueError("max_fp_iters must be positive")

    arg_is_sym = [isinstance(x, torch.SymInt) for x in example_inputs]
    tensor_inputs = [x for x, is_sym in zip(example_inputs, arg_is_sym) if not is_sym]
    _check_tensors(
        tensor_inputs,
        "input",
        allowed_dtypes=(torch.float32, torch.int64),
        allow_scalar=True,
    )
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    sym_inputs = [n.name for n in placeholders if is_sym_placeholder(n)]
    input_shapes = [
        tuple(
            symbol_dim(d)
            for d in (placeholder_value(n) if placeholder_value(n) is not None else x).shape
        )
        for n, x in zip(placeholders, example_inputs)
        if not is_sym_placeholder(n)
    ]
    symbolic = bool(sym_inputs) or any(
        isinstance(d, str) for shape in input_shapes for d in shape
    )
    sym_order = symbol_names(sym_inputs, input_shapes)
    if any(n.op == "get_attr" for n in gm.graph.nodes):
        raise NotImplementedError("mimir backend does not support get_attr nodes")

    decomposed = timed(
        timings,
        "decompose",
        lambda: apply_decomposition_policy(gm, example_inputs, decomposition_policy),
    )
    if decomposed is not gm and symbolic:
        raise NotImplementedError(
            "dynamic shapes are not supported together with fallback decompositions"
        )
    gm = decomposed

    output_node = next(n for n in gm.graph.nodes if n.op == "output")
    container = output_node.args[0]
    example_outs = _output_tensors_from_metadata(container)
    restore = type(container)

    input_dtypes = [t.dtype for t in tensor_inputs]
    _check_tensors(
        example_outs,
        "output",
        allowed_dtypes=(torch.float32, torch.int64),
        allow_scalar=True,
    )
    out_shapes = [tuple(t.shape) for t in example_outs]
    out_dtypes = [t.dtype for t in example_outs]
    if len(set(out_dtypes)) != 1:
        raise NotImplementedError(
            "mimir backend requires homogeneous output dtypes for its flat-buffer ABI"
        )
    output_dtype = out_dtypes[0]

    _pack_outputs(gm, out_shapes, symbolic)

    name = f"mimir_graph_{cache_key(gm, list(zip(input_shapes, input_dtypes)))}"
    cached_so = cache_dir / f"{name}{shared_lib_suffix()}"

    lib = keep_alive = None
    if cache_enabled and not debug_dir and not profile and cached_so.exists():
        lib = load_cached_library(cached_so)
        record_last_compile_timings(None)

    if lib is None:
        transient_build_dir = None
        manifest_path = None
        manifest = None
        if debug_dir:
            build_dir = Path(debug_dir).resolve()
            build_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"[mimir] {name}: keeping compilation artifacts in {build_dir}",
                file=sys.stderr,
            )
            manifest_path = build_dir / f"{name}_manifest.json"
            manifest = {
                "schema_version": 1,
                "name": name,
                "cache_key": name.removeprefix("mimir_graph_"),
                "mimir_fingerprint": mim_fingerprint(),
                "status": "prepared",
                "inputs": tensor_manifest(input_shapes, input_dtypes),
                "outputs": tensor_manifest(out_shapes, out_dtypes),
                "plugins": EXEC_PLUGINS,
                "options": {
                    "cache": cache_enabled,
                    "max_fp_iters": max_fp_iters,
                    "profile": profile,
                    "decomposition_policy": decomposition_manifest(
                        decomposition_policy
                    ),
                },
                "artifacts": [],
            }
            write_debug_manifest(manifest_path, manifest)
        else:
            build_dir = make_temporary_build_dir(name)
            transient_build_dir = build_dir

        completed = False
        try:
            driver = mim.Driver()
            driver.load_plugins(EXEC_PLUGINS)
            if max_fp_iters is not None:
                driver.flags().max_fp_iters = max_fp_iters
            world = driver.world()
            if profile:
                driver.flags().profile = {
                    "summary": mim.FlagsProfile.Summary,
                    "tree": mim.FlagsProfile.Tree,
                    "trace": mim.FlagsProfile.Trace,
                }[profile]

            def translate():
                build_model_function(
                    world, gm, input_shapes, input_dtypes=input_dtypes, name=name
                )
                install_execution_compile_phase(world)

            timed(timings, "translate", translate)
            lib, built_lib = _compile_world(
                driver, world, build_dir, name, debug_dir, profile, timings
            )
            timings["total"] = time.perf_counter() - backend_started
            record_last_compile_timings(timings)

            if cache_enabled:
                cache_store(cache_dir, [built_lib, build_dir / f"{name}.ll"])
            keep_alive = driver
            completed = True
            if manifest_path is not None:
                manifest["status"] = "succeeded"
                manifest["artifacts"] = artifact_names(build_dir, name)
                manifest["timings"] = timings
                write_debug_manifest(manifest_path, manifest)
        except Exception as exc:
            if manifest_path is not None:
                manifest["status"] = "failed"
                manifest["artifacts"] = artifact_names(build_dir, name)
                manifest["timings"] = timings
                manifest["error"] = {
                    "type": type(exc).__name__,
                    "message": str(exc)[-4000:],
                }
                write_debug_manifest(manifest_path, manifest)
            raise
        finally:
            if transient_build_dir is not None and (
                not completed or platform.system() != "Windows"
            ):
                shutil.rmtree(transient_build_dir, ignore_errors=True)

    return build_native_runner(
        lib,
        name,
        arg_is_sym=arg_is_sym,
        sym_inputs=sym_inputs,
        sym_order=sym_order,
        input_shapes=input_shapes,
        out_shapes=out_shapes,
        output_dtype=output_dtype,
        restore=restore,
        keep_alive=keep_alive,
    )


try:
    from torch._dynamo.backends.registry import register_backend

    register_backend(mimir_backend, name="mimir")
except Exception:  # pragma: no cover - registration is best-effort
    pass
