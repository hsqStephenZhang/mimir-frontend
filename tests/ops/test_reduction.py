"""IR translation tests for reductions, normalization helpers, softmax, and var_mean."""

import mim
import pytest
import torch
from torch import fx
from mimir_frontend.frontend import FXGraphTranslator
from helpers import (
    make_world,
    make_inputs,
    make_static_inputs_with_shapes,
    translate_model,
    def_to_string,
    tensor_element_type,
    tensor_shape_values,
)


@pytest.mark.parametrize(
    "keepdim,expected_op",
    [
        (False, "torch.reduction.logsumexp_dims"),
        (True, "torch.reduction.logsumexp_dims_keepdim"),
    ],
)
def test_logsumexp_maps_directly_to_torch_semantics(keepdim, expected_op):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.logsumexp(x, dim=1, keepdim=keepdim)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, "static", 3))
    assert expected_op in def_to_string(result)


def test_functional_normalize_decomposes_to_norm_clamp_and_div():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.normalize(x, p=2.0, dim=-1, eps=1e-6)

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 4, 8)])[0]
    result = translate_model(Model(), [x])
    ir = def_to_string(result)

    assert tensor_shape_values(result) == [2, 4, 8]
    assert "torch.reduction.norm2_dims_keepdim" in ir
    assert "torch.activation.clamp" in ir
    assert "torch.binary.div" in ir


@pytest.mark.parametrize("dtype", [None, torch.float32])
def test_qwen_exact_softmax_int_overload_is_registered(dtype):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.softmax.int(x, -1, dtype)

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 3, 4)])[0]
    result = translate_model(Model(), [x])
    ir = def_to_string(result)

    assert tensor_shape_values(result) == [2, 3, 4]
    assert "torch.normalization.softmax" in ir


@pytest.mark.parametrize("dim", [1, 2, -1, 3])
def test_softmax_maps_logical_axes_across_folded_singletons(dim):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.softmax(x, dim=dim)

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 1, 4)])[0]
    traced = fx.symbolic_trace(Model())
    translator = FXGraphTranslator(world, module=traced)
    logical_shape = [world.lit_nat(2), world.lit_nat(1), world.lit_nat(4)]
    translator.ops._remember_shape(x, logical_shape)
    result = translator.translate(traced.graph, [x])

    assert [dim.get_nat() for dim in translator.ops.shape_of(result)] == [2, 1, 4]
    assert "torch.normalization.softmax" in def_to_string(result)


@pytest.mark.parametrize(
    "function,annex",
    [
        (lambda x: torch.norm(x, p="fro"), "torch.reduction.norm2_all"),
        (
            lambda x: torch.norm(x, p=2, dim=1, keepdim=True),
            "torch.reduction.norm2_dims_keepdim",
        ),
    ],
)
def test_norm2_maps_to_torch_reduction_semantics(function, annex):
    class Model(torch.nn.Module):
        def forward(self, x):
            return function(x)

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 3, 4)])[0]
    result = translate_model(Model(), [x])

    assert annex in def_to_string(result)


def test_all_dim_keepdim_maps_to_torch_boolean_reduction():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.all.dim(x, -1, True)

    world = make_world()
    ops = FXGraphTranslator(world).ops
    x = make_static_inputs_with_shapes(
        world, [(2, 4, 8, 8)], elem_type=ops.Bool
    )[0]
    traced = fx.symbolic_trace(Model())
    translator = FXGraphTranslator(world, module=traced)
    result = translator.translate(traced.graph, [x])

    assert [
        dim.get_nat() for dim in translator.ops.shape_of(result)
    ] == [2, 4, 8, 1]
    ir = def_to_string(result)
    assert "torch.reduction.all_dims" in ir
    assert "torch.shape.reshape" in ir


@pytest.mark.parametrize(
    "dim,keepdim,expected_shape,expected_op",
    [
        (None, False, [], "torch.reduction.sum_typed_all"),
        (0, False, [3, 4], "torch.reduction.sum_dims"),
        (1, True, [2, 1, 4], "torch.reduction.sum_dims_keepdim"),
        ((1, 2), False, [2], "torch.reduction.sum_dims"),
        ((1, 2), True, [2, 1, 1], "torch.reduction.sum_dims_keepdim"),
    ],
)
def test_sum_reduce_static_3d_shapes(dim, keepdim, expected_shape, expected_op):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.sum(x, dim=dim, keepdim=keepdim)

    world = make_world()
    traced = fx.symbolic_trace(Model())
    translator = FXGraphTranslator(world, module=traced)
    result = translator.translate(
        traced.graph, make_inputs(world, 1, "static", 3)
    )

    assert isinstance(result, mim.Def)
    assert tensor_element_type(result) == FXGraphTranslator(world).ops.F32
    assert [
        dim.get_nat() for dim in translator.ops.shape_of(result)
    ] == expected_shape
    assert expected_op in def_to_string(result)


@pytest.mark.parametrize("dim", [[], ()])
def test_sum_empty_dimensions_reduce_all(dim):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.sum(x, dim=dim)

    world = make_world()
    traced = fx.symbolic_trace(Model())
    translator = FXGraphTranslator(world, module=traced)
    result = translator.translate(
        traced.graph, make_inputs(world, 1, "static", 3)
    )

    assert translator.ops.shape_of(result) == []
    assert "torch.reduction.sum_typed_all" in def_to_string(result)


@pytest.mark.parametrize("dim", [[], ()])
def test_mean_empty_dimensions_reduce_all(dim):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.mean(x, dim=dim)

    world = make_world()
    traced = fx.symbolic_trace(Model())
    translator = FXGraphTranslator(world, module=traced)
    result = translator.translate(
        traced.graph, make_inputs(world, 1, "static", 3)
    )

    assert translator.ops.shape_of(result) == []
    assert "torch.reduction.mean_all" in def_to_string(result)


@pytest.mark.parametrize("dim", [[], ()])
def test_amax_empty_dimensions_reduce_all(dim):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.amax(x, dim=dim)

    world = make_world()
    traced = fx.symbolic_trace(Model())
    translator = FXGraphTranslator(world, module=traced)
    result = translator.translate(
        traced.graph, make_inputs(world, 1, "static", 3)
    )

    assert translator.ops.shape_of(result) == []
    assert "torch.reduction.amax_all" in def_to_string(result)


@pytest.mark.parametrize("shape_kind", ["static", "dynamic"])
@pytest.mark.parametrize("rank,dim,keepdim", [(1, None, False), (1, 0, True), (3, -1, True), (3, (1, 2), True)])
def test_sum_reduce_all_shape_kinds_smoke(shape_kind, rank, dim, keepdim):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.sum(x, dim=dim, keepdim=keepdim)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, shape_kind, rank))

    assert isinstance(result, mim.Def)
    assert tensor_element_type(result) == FXGraphTranslator(world).ops.F32
    assert "torch.reduction.sum" in def_to_string(result)


@pytest.mark.parametrize("shape_kind", ["static", "dynamic"])
@pytest.mark.parametrize("rank,dim,keepdim", [(1, None, False), (1, 0, True), (3, -1, True), (3, (1, 2), True)])
def test_amax_reduce_all_shape_kinds_smoke(shape_kind, rank, dim, keepdim):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.amax(x, dim=dim, keepdim=keepdim)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, shape_kind, rank))

    assert isinstance(result, mim.Def)
    assert tensor_element_type(result) == FXGraphTranslator(world).ops.F32
    assert "torch.reduction.amax" in def_to_string(result)


@pytest.mark.parametrize("shape_kind", ["static", "dynamic"])
@pytest.mark.parametrize("rank,dim,keepdim", [(1, None, False), (1, 0, True), (3, -1, True), (3, (1, 2), True)])
def test_mean_reduce_all_shape_kinds_smoke(shape_kind, rank, dim, keepdim):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.mean(x, dim=dim, keepdim=keepdim)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, shape_kind, rank))

    assert isinstance(result, mim.Def)
    assert tensor_element_type(result) == FXGraphTranslator(world).ops.F32
    assert "torch.reduction.mean" in def_to_string(result)


@pytest.mark.parametrize("shape_kind", ["static", "dynamic"])
@pytest.mark.parametrize("rank", [1, 3])
def test_value_only_max(shape_kind, rank):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.max(x)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, shape_kind, rank))
    assert isinstance(result, mim.Def)
    assert tensor_element_type(result) == FXGraphTranslator(world).ops.F32
    ir = def_to_string(result)
    assert "torch.reduction.amax_all" in ir


@pytest.mark.parametrize("kind", ["max", "min"])
def test_dim_extrema_map_to_structured_torch_result(kind):
    class Model(torch.nn.Module):
        def forward(self, x):
            op = torch.max if kind == "max" else torch.min
            values, indices = op(x, dim=-1, keepdim=True)
            return values + indices.to(torch.float32)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, "static", 3))

    assert isinstance(result, mim.Def)
    ir = def_to_string(result)
    assert f"torch.reduction.{kind}_dim" in ir
    assert "torch.indexing.slice" not in ir


@pytest.mark.parametrize("kind", ["max", "min"])
def test_dim_extrema_folded_singleton_axis_is_static(kind):
    world = make_world()
    ops = FXGraphTranslator(world).ops
    x = make_static_inputs_with_shapes(world, [(2, 1, 3)])[0]
    ops._remember_shape(
        x, [world.lit_nat(2), world.lit_nat(1), world.lit_nat(3)]
    )

    values, indices = ops.dim_extrema(x, 1, keepdim=False, kind=kind)

    assert [dim.get_nat() for dim in ops.shape_of(values)] == [2, 3]
    assert [dim.get_nat() for dim in ops.shape_of(indices)] == [2, 3]
    assert f"torch.reduction.{kind}_dim" in def_to_string(indices)


@pytest.mark.parametrize("shape_kind", ["static", "dynamic"])
@pytest.mark.parametrize("rank,dim,keepdim", [(3, -1, True), (3, (1, 2), True)])
def test_var_mean_all_shape_kinds_smoke(shape_kind, rank, dim, keepdim):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.var_mean(x, dim=dim, keepdim=keepdim, correction=0)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, shape_kind, rank))
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert all(isinstance(value, mim.Def) for value in result)
    # var_mean returns a tuple of (var, mean)
    ir = "\n".join(def_to_string(value) for value in result)
    assert "torch.reduction.var_mean" in ir


@pytest.mark.parametrize("correction", [-1, 4, 5, 0.5])
def test_var_mean_accepts_scalar_correction(correction):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.var_mean(
                x, dim=-1, keepdim=True, correction=correction
            )

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, "static", 3))

    assert isinstance(result, tuple)
    assert len(result) == 2
    assert all(isinstance(value, mim.Def) for value in result)
    assert "torch.reduction.var_mean" in def_to_string(result[0])


def test_var_mean_getitem_projects_structured_result_without_tensor_slice():
    class Model(torch.nn.Module):
        def forward(self, x):
            variance, mean = torch.var_mean(x, dim=-1, correction=0)
            return variance + mean

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, "static", 3))

    assert isinstance(result, mim.Def)
    ir = def_to_string(result)
    assert "torch.reduction.var_mean" in ir
    assert "torch.indexing.slice" not in ir


@pytest.mark.parametrize("unbiased", [False, True])
def test_var_mean_dim_overload_maps_unbiased_to_correction(unbiased):
    class Model(torch.nn.Module):
        def forward(self, x):
            variance, mean = torch.ops.aten.var_mean.dim(
                x, [-1], unbiased, True
            )
            return variance + mean

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, "static", 3))

    assert isinstance(result, mim.Def)
    ir = def_to_string(result)
    assert "torch.reduction.var_mean" in ir


@pytest.mark.parametrize("shape_kind", ["static", "dynamic"])
@pytest.mark.parametrize("dim,keepdim", [(None, False), (0, True)])
def test_var_mean_rank_zero_result_uses_scalar_abi(
    shape_kind, dim, keepdim
):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.var_mean(
                x, dim=dim, keepdim=keepdim, correction=0
            )

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, shape_kind, 1))

    assert isinstance(result, tuple)
    ir = "\n".join(def_to_string(item) for item in result)
    assert "torch.reduction.var_mean_all" in ir


def test_var_mean_folded_singleton_axis_uses_unit_reduction():
    world = make_world()
    ops = FXGraphTranslator(world).ops
    x = make_static_inputs_with_shapes(world, [(2, 1, 3)])[0]
    ops._remember_shape(
        x, [world.lit_nat(2), world.lit_nat(1), world.lit_nat(3)]
    )
    result = ops.var_mean(x, dim=1, correction=1)

    ir = "\n".join(def_to_string(item) for item in result)
    assert "torch.reduction.var_mean" in ir


@pytest.mark.parametrize("dtype", [None, torch.float32])
def test_sum_dtype_maps_to_typed_reduction(dtype):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.sum(x, dim=1, dtype=dtype)

    world = make_world()
    x = make_static_inputs_with_shapes(
        world, [(2, 3)], elem_type=world.type_i64()
    )[0]
    result = translate_model(Model(), [x])

    assert "torch.reduction.sum_typed" in def_to_string(result)


def test_integer_mean_with_float_dtype_maps_conversion_and_reduction():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.mean(x, dim=1, dtype=torch.float32)

    world = make_world()
    x = make_static_inputs_with_shapes(
        world, [(2, 3)], elem_type=world.type_i64()
    )[0]
    result = translate_model(Model(), [x])

    assert "torch.reduction.mean" in def_to_string(result)
