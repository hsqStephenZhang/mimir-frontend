"""Declarative PyTorch-to-MimIR model export and textual IR serialization."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType

import mim
import torch
from torch import fx

from ..ir import (
    Shape,
    ShapeEnv,
    element_type_for_dtype,
    install_execution_compile_phase,
    is_sym_placeholder,
    make_driver,
    placeholder_value,
    shape_from_meta_value,
    tensor_type_from_shape,
)
from ..frontend import FXGraphTranslator


class InlineModuleTracer(fx.Tracer):
    def is_leaf_module(self, m: torch.nn.Module, qualname: str) -> bool:
        return False


def _infer_input_shapes_from_placeholders(graph: fx.Graph) -> list[Shape]:
    shapes: list[Shape] = []
    for node in graph.nodes:
        if node.op != "placeholder" or is_sym_placeholder(node):
            continue
        value = placeholder_value(node)
        if value is None:
            raise ValueError(
                f"placeholder {node.name} is missing meta['val']; provide input_shapes explicitly"
            )
        shapes.append(shape_from_meta_value(value))
    return shapes


def _infer_input_dtypes_from_placeholders(graph: fx.Graph) -> list[torch.dtype]:
    dtypes: list[torch.dtype] = []
    for node in graph.nodes:
        if node.op != "placeholder" or is_sym_placeholder(node):
            continue
        dtypes.append(getattr(placeholder_value(node), "dtype", torch.float32))
    return dtypes


@contextmanager
def _temporary_cwd():
    old_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp_dir:
        os.chdir(tmp_dir)
        try:
            yield Path(tmp_dir)
        finally:
            os.chdir(old_cwd)


def _write_def_to_string(defn: mim.Def, name: str) -> str:
    with _temporary_cwd() as tmp_dir:
        path = tmp_dir / f"{name}.mim"
        defn.write(mim.DefDump.Scope, str(path))
        return path.read_text()


def _write_defs_to_string(defs: Sequence[tuple[str, mim.Def]]) -> str:
    rendered = [_write_def_to_string(defn, name).rstrip() for name, defn in defs]
    return "\n\n".join(rendered) + "\n"


def build_model_function(
    world: mim.World,
    model: torch.nn.Module | fx.GraphModule,
    input_shapes: Sequence[Shape] | None,
    *,
    input_dtypes: Sequence[torch.dtype] | None = None,
    name: str = "mimir_module",
) -> mim.Def:
    """Translate a PyTorch FX model into an externalized MimIR function in `world`.

    `input_shapes` may contain `None` or `str` for dynamic/symbolic dimensions.
    Module parameters (`get_attr` nodes) are appended as trailing arguments.
    """
    if isinstance(model, fx.GraphModule):
        traced = model
    else:
        tracer = InlineModuleTracer()
        traced = fx.GraphModule(model, tracer.trace(model))
    graph = traced.graph

    if input_shapes is None:
        input_shapes = _infer_input_shapes_from_placeholders(graph)
    if input_dtypes is None:
        input_dtypes = _infer_input_dtypes_from_placeholders(graph)
    if len(input_dtypes) != len(input_shapes):
        raise ValueError("input_dtypes must have one entry per input shape")

    param_nodes = [node for node in graph.nodes if node.op == "get_attr"]
    param_names = [node.target for node in param_nodes]

    translator = FXGraphTranslator(world, module=traced)
    shape_env = ShapeEnv(world)
    for node in graph.nodes:
        if is_sym_placeholder(node):
            shape_env.symbol_def(node.name)
    normalized_input_shapes = [shape_env.normalize_shape(shape) for shape in input_shapes]
    sym_names = list(shape_env.symbol_names)
    input_sym_names = [
        [dim if isinstance(dim, str) else None for dim in shape]
        for shape in normalized_input_shapes
    ]

    dom_types = [world.type_nat()] * len(sym_names)
    tensor_input_types = [
        tensor_type_from_shape(world, element_type_for_dtype(world, dtype), shape)
        for shape, dtype in zip(normalized_input_shapes, input_dtypes)
    ]

    param_types: list[mim.Def] = []
    for target in param_names:
        attr = traced
        for part in target.split("."):
            attr = getattr(attr, part)
        param_types.append(
            tensor_type_from_shape(world, element_type_for_dtype(world, attr.dtype), attr.shape)
        )

    full_dom_types = dom_types + tensor_input_types + param_types
    return translator.translate_as_function(
        graph,
        full_dom_types,
        name=name,
        sym_names=sym_names,
        input_sym_names=input_sym_names,
    )


def model_to_mimir(
    model: torch.nn.Module | fx.GraphModule,
    input_shapes: Sequence[Shape] | None,
    *,
    compile_phase: str = "high_level",
    name: str = "mimir_module",
    max_depth: int = 100,
) -> str:
    """Translate a PyTorch FX model to textual MimIR representation."""
    del max_depth  # retained for signature compatibility with CLI callers
    if compile_phase not in {"high_level", "default"}:
        raise ValueError("compile_phase must be 'high_level' or 'default'")

    driver = make_driver(compile_phase)
    world = driver.world()
    result_lam = build_model_function(world, model, input_shapes, name=name)

    if compile_phase == "default":
        compile_lam = install_execution_compile_phase(world)
        return _write_defs_to_string([("_compile", compile_lam), (name, result_lam)])

    return _write_def_to_string(result_lam, name)


@dataclass(frozen=True)
class ExportSpec:
    model: torch.nn.Module
    input_shapes: Sequence[Shape]
    name: str = "mimir_module"
    compile_phase: str = "high_level"


def export(
    model: torch.nn.Module,
    input_shapes: Sequence[Shape],
    *,
    name: str | None = None,
    compile_phase: str = "high_level",
) -> ExportSpec:
    return ExportSpec(
        model=model,
        input_shapes=input_shapes,
        name=name or model.__class__.__name__.lower(),
        compile_phase=compile_phase,
    )


def run_spec_with_mimir(
    spec: ExportSpec,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    debug_dir: str | Path | None = None,
) -> float:
    """JIT `spec.model` through the `"mimir"` `torch.compile` backend and compare with eager."""
    import mimir_frontend.backend  # noqa: F401 - registers the "mimir" backend

    for shape in spec.input_shapes:
        if not all(isinstance(dim, int) for dim in shape):
            raise ValueError(
                f"{spec.name}: symbolic input dims {tuple(shape)} are not supported by the JIT flow"
            )
    inputs = [torch.randn(*shape) for shape in spec.input_shapes]

    options = {"debug_dir": str(debug_dir)} if debug_dir else None
    with torch.no_grad():
        want = spec.model(*inputs)
        got = torch.compile(spec.model, backend="mimir", options=options)(*inputs)

    torch.testing.assert_close(got, want, rtol=rtol, atol=atol)
    pairs = zip(got, want) if isinstance(want, (tuple, list)) else [(got, want)]
    err = max((g - w).abs().max().item() for g, w in pairs)
    print(f"{spec.name}: mimir JIT matches eager (max abs err {err:.2e})")
    return err


def load_python_module(path: str | Path) -> ModuleType:
    path = Path(path)
    module_name = f"_mimir_export_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import Python module from {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def export_spec_from_module(module: ModuleType) -> ExportSpec:
    if hasattr(module, "export_to_mim"):
        value = module.export_to_mim
        if isinstance(value, ExportSpec):
            return value

        if isinstance(value, torch.nn.Module):
            if not hasattr(module, "input_shapes"):
                raise AttributeError(
                    f"{module.__name__} uses a raw torch.nn.Module export_to_mim; define input_shapes as well"
                )
            name = getattr(module, "export_name", value.__class__.__name__.lower())
            compile_phase = getattr(module, "compile_phase", "high_level")
            return ExportSpec(value, module.input_shapes, name=name, compile_phase=compile_phase)

        raise TypeError("export_to_mim must be an ExportSpec or torch.nn.Module")

    if (
        hasattr(module, "Model")
        and hasattr(module, "get_inputs")
        and hasattr(module, "get_init_inputs")
    ):
        init_inputs = list(module.get_init_inputs())
        model = module.Model(*init_inputs)
        inputs = module.get_inputs()
        if isinstance(inputs, tuple):
            inputs = list(inputs)
        if not isinstance(inputs, list):
            inputs = list(inputs)
        input_shapes = [tuple(t.shape) for t in inputs]
        name = getattr(module, "export_name", module.__name__.split(".")[-1].lower())
        compile_phase = getattr(module, "compile_phase", "high_level")
        return ExportSpec(model, input_shapes, name=name, compile_phase=compile_phase)

    raise AttributeError(
        f"{module.__name__} must define export_to_mim or Model/get_inputs/get_init_inputs"
    )


def export_module_to_mimir(
    module_path: str | Path,
    *,
    compile_phase: str | None = None,
    name: str | None = None,
    max_depth: int = 100,
) -> str:
    module = load_python_module(module_path)
    spec = export_spec_from_module(module)
    return model_to_mimir(
        spec.model,
        spec.input_shapes,
        compile_phase=compile_phase or spec.compile_phase,
        name=name or spec.name,
        max_depth=max_depth,
    )
