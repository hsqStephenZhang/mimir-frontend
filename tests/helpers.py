"""Shared IR translation and torch.compile test helpers."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import List

import mim
import pytest
import torch
from torch import fx

from mimir_frontend.backend import mimir_backend, shared_lib_suffix
from mimir_frontend.frontend import FXGraphTranslator

REQUIRES_CLANG = pytest.mark.skipif(
    shutil.which("clang") is None,
    reason="clang not on PATH",
)

LIB_SUFFIX = shared_lib_suffix()


def make_world() -> mim.World:
    driver = mim.Driver()
    driver.load_plugins(["math", "tensor", "torch", "affine"])
    return driver.world()


def make_tensor_type(world: mim.World, elem_type, shape_kind, rank) -> mim.Def:
    ops = FXGraphTranslator(world).ops
    if shape_kind == "dynamic":
        dims = [world.mut_con(world.type_nat()).var() for _ in range(rank)]
    else:
        dims = [world.lit_nat(8)] if rank == 1 else [world.lit_nat(i + 2) for i in range(rank)]
    return ops.tensor_type(dims, elem_type)


def make_inputs(world: mim.World, count, shape_kind, rank) -> List[mim.Def]:
    ops = FXGraphTranslator(world).ops
    tensor_ty = make_tensor_type(world, ops.F32, shape_kind, rank)
    return [world.mut_con(tensor_ty).var() for _ in range(count)]


def make_static_inputs_with_shapes(world: mim.World, shapes, elem_type=None) -> List[mim.Def]:
    ops = FXGraphTranslator(world).ops
    if elem_type is None:
        elem_type = ops.F32
    inputs = []
    for shape in shapes:
        tensor_ty = ops.tensor_type([world.lit_nat(dim) for dim in shape], elem_type)
        inputs.append(world.mut_con(tensor_ty).var())
    return inputs


def translate_model(model, inputs):
    traced = fx.symbolic_trace(model)
    translator = FXGraphTranslator(inputs[0].world(), module=traced)
    return translator.translate(traced.graph, inputs)


def def_to_string(defn):
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "def.mim"
        defn.write(mim.DefDump.Scope, str(path))
        return path.read_text()


def assert_ir_contains_in_order(ir, expected):
    cursor = 0
    for needle in expected:
        index = ir.find(needle, cursor)
        assert index >= 0, f"expected {needle!r} after offset {cursor}\nIR:\n{ir}"
        cursor = index + len(needle)


def assert_translates_for_all_shapes(model_factory, input_count):
    for shape_kind in ("static", "dynamic"):
        for rank in (1, 3):
            world = make_world()
            result = translate_model(model_factory(), make_inputs(world, input_count, shape_kind, rank))
            assert isinstance(result, mim.Def)


def _tensor_type_parts(tensor_def):
    return FXGraphTranslator(tensor_def.world()).ops.tensor_type_parts(tensor_def.type())


def tensor_element_type(tensor_def):
    parts = _tensor_type_parts(tensor_def)
    return tensor_def.type() if parts is None else parts[1]


def tensor_shape(tensor_def: mim.Def):
    parts = _tensor_type_parts(tensor_def)
    return [] if parts is None else parts[0]


def tensor_shape_values(tensor_def: mim.Def):
    values = []
    for dim in tensor_shape(tensor_def):
        values.append(dim.get_nat() if isinstance(dim, mim.Lit) else None)
    return values


def make_symbolic_tensor_input(world: mim.World, dims, elem_type=None):
    ops = FXGraphTranslator(world).ops
    if elem_type is None:
        elem_type = ops.F32
    return world.mut_con(ops.tensor_type(list(dims), elem_type)).var()


def assert_translates_to_element_type_for_all_shapes(model_factory, input_count, element_type_fn):
    for shape_kind in ("static", "dynamic"):
        for rank in (1, 3):
            world = make_world()
            result = translate_model(model_factory(), make_inputs(world, input_count, shape_kind, rank))
            assert isinstance(result, mim.Def)
            assert tensor_element_type(result) == element_type_fn(world)


def check_against_eager(model, *inputs, options=None, equal_nan=False):
    with torch.no_grad():
        want = model(*inputs)
        compiled = torch.compile(model, backend=mimir_backend, options=options)
        got = compiled(*inputs)
    torch.testing.assert_close(
        got, want, rtol=1e-4, atol=1e-4, equal_nan=equal_nan
    )
