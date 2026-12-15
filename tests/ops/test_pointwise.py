"""IR translation tests for pointwise, unary, comparison, cast, and broadcast rules."""

import operator
import mim
import pytest
import torch
from torch import fx
from torch._subclasses.fake_tensor import FakeTensorMode
from mim._plugins.math import math
from mimir_frontend.frontend import FXGraphTranslator
from helpers import (
    make_world,
    make_tensor_type,
    make_inputs,
    make_static_inputs_with_shapes,
    translate_model,
    def_to_string,
    assert_ir_contains_in_order,
    assert_translates_for_all_shapes,
    tensor_element_type,
    tensor_shape,
    tensor_shape_values,
    make_symbolic_tensor_input,
    assert_translates_to_element_type_for_all_shapes,
)


SUPPORTED_BINARY_OPS = [
    ("add", torch.add, operator.add),
    ("sub", torch.sub, operator.sub),
    ("mul", torch.mul, operator.mul),
    ("div", torch.div, operator.truediv),
    ("maximum", torch.maximum, None),
    ("minimum", torch.minimum, None),
]


SUPPORTED_COMPARISON_OPS = [
    ("eq", torch.eq, operator.eq),
    ("ne", torch.ne, operator.ne),
    ("lt", torch.lt, operator.lt),
    ("le", torch.le, operator.le),
    ("gt", torch.gt, operator.gt),
    ("ge", torch.ge, operator.ge),
]


SUPPORTED_UNARY_OPS = [
    ("relu", torch.relu),
    ("exp", torch.exp),
    ("tanh", torch.tanh),
    ("sqrt", torch.sqrt),
    ("sin", torch.sin),
    ("cos", torch.cos),
    ("abs", torch.abs),
    ("neg", torch.neg),
    ("sigmoid", torch.sigmoid),
    ("reciprocal", torch.reciprocal),
    ("rsqrt", torch.rsqrt),
]


def test_mish_maps_directly_to_torch_semantics():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.mish(x)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, "static", 3))
    assert "torch.activation.mish" in def_to_string(result)


def test_torch_min_tensor_overload_maps_to_binary_minimum():
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return torch.min(x, y)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 2, "static", 3))
    assert "torch.binary.minimum" in def_to_string(result)


def test_torch_multiply_alias_maps_to_binary_mul():
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return torch.multiply(x, y)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 2, "static", 3))
    assert "torch.binary.mul" in def_to_string(result)


@pytest.mark.parametrize("shape_kind", ["static", "dynamic"])
@pytest.mark.parametrize("rank", [1, 3])
def test_single_elementwise_operator(shape_kind, rank):
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return x + y

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 2, shape_kind, rank))

    assert isinstance(result, mim.Def)


def test_functional_relu_translates():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.relu(x)

    world = make_world()
    result = translate_model(Model(), make_static_inputs_with_shapes(world, [(2, 3, 4)]))

    assert isinstance(result, mim.Def)
    assert "torch.activation.relu" in def_to_string(result)


def test_functional_threshold_translates_to_torch_op():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.threshold(x, threshold=0.5, value=-2.0)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, "static", 2))

    assert "torch.activation.threshold" in def_to_string(result)


def test_shape_of_reads_symbolic_dims_from_mim_def_type():
    world = make_world()
    translator = FXGraphTranslator(world)
    dims = [world.mut_con(world.type_nat()).var() for _ in range(3)]
    x = make_symbolic_tensor_input(world, dims)

    assert translator.ops.shape_of(x) == dims


def test_same_dim_accepts_equal_literal_dims():
    world = make_world()
    ops = FXGraphTranslator(world).ops

    assert ops.rules._same_dim(world.lit_nat(7), world.lit_nat(7))


def test_same_dim_accepts_same_symbol_def():
    world = make_world()
    ops = FXGraphTranslator(world).ops
    n = world.mut_con(world.type_nat()).var()

    assert ops.rules._same_dim(n, n)


def test_same_dim_rejects_distinct_symbol_defs():
    world = make_world()
    ops = FXGraphTranslator(world).ops
    n = world.mut_con(world.type_nat()).var()
    m = world.mut_con(world.type_nat()).var()

    assert not ops.rules._same_dim(n, m)


def test_same_dim_rejects_symbol_and_top_nat():
    world = make_world()
    ops = FXGraphTranslator(world).ops
    n = world.mut_con(world.type_nat()).var()

    assert not ops.rules._same_dim(n, world.top(world.type_nat()))


def test_same_shape_dims_accepts_shared_symbolic_shape():
    world = make_world()
    ops = FXGraphTranslator(world).ops
    n = world.mut_con(world.type_nat()).var()
    m = world.mut_con(world.type_nat()).var()

    assert ops.rules.broadcast_shape([n, m], [n, m]) == [n, m]


def test_broadcast_dim_keeps_lhs_for_distinct_symbolic_dims():
    world = make_world()
    ops = FXGraphTranslator(world).ops
    n = world.mut_con(world.type_nat()).var()
    m = world.mut_con(world.type_nat()).var()

    assert ops.rules.broadcast_dim(n, m) == n


def test_broadcast_binary_with_same_symbol_def_does_not_insert_expand():
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return x + y

    world = make_world()
    n = world.mut_con(world.type_nat()).var()
    x = make_symbolic_tensor_input(world, [n, world.lit_nat(4)])
    y = make_symbolic_tensor_input(world, [n, world.lit_nat(4)])

    result = translate_model(Model(), [x, y])

    assert tensor_shape(result) == [n, world.lit_nat(4)]
    assert "torch.shape.expand" not in def_to_string(result)


def test_binary_operator_uses_tensor_type_shape_without_input_sym_names():
    world = make_world()
    translator = FXGraphTranslator(world)
    n = world.mut_con(world.type_nat()).var()
    x = make_symbolic_tensor_input(world, [n])
    y = make_symbolic_tensor_input(world, [n])

    result = translator.ops.add(x, y)

    assert tensor_shape(result) == [n]


def test_shape_of_utilizes_input_to_syms_side_channel():
    world = make_world()
    translator = FXGraphTranslator(world)
    n = world.mut_con(world.type_nat()).var()
    wrong = world.mut_con(world.type_nat()).var()
    x = make_symbolic_tensor_input(world, [n])

    translator.ops.sym_map["wrong"] = wrong
    translator.ops.input_to_syms = {x: ["wrong"]}

    assert translator.ops.shape_of(x) == [wrong]


def test_shape_of_reads_fake_tensor_from_fx_node_meta():
    traced = fx.symbolic_trace(torch.nn.Identity())
    placeholder = next(node for node in traced.graph.nodes if node.op == "placeholder")

    with FakeTensorMode() as mode:
        placeholder.meta["val"] = mode.from_tensor(torch.empty(2, 3))

    world = make_world()
    translator = FXGraphTranslator(world)

    assert translator.ops.shape_of(placeholder) == [world.lit_nat(2), world.lit_nat(3)]


@pytest.mark.parametrize("name,torch_op,python_op", SUPPORTED_BINARY_OPS)
def test_binary_operator_all_shapes(name, torch_op, python_op):
    class TorchModel(torch.nn.Module):
        def forward(self, x, y):
            return torch_op(x, y)

    assert_translates_for_all_shapes(TorchModel, 2)

    if python_op is not None:
        class PythonModel(torch.nn.Module):
            def forward(self, x, y):
                return python_op(x, y)

        assert_translates_for_all_shapes(PythonModel, 2)


@pytest.mark.parametrize(
    "torch_op,alpha,expected_op,expected_literal",
    [
        (torch.add, 3.0, "torch.binary.add", "1077936128:(math.F (23, 8))"),
        (torch.sub, 4.0, "torch.binary.sub", "1082130432:(math.F (23, 8))"),
    ],
)
def test_add_sub_preserve_alpha_at_torch_boundary(
    torch_op, alpha, expected_op, expected_literal
):
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return torch_op(x, y, alpha=alpha)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 2, "static", 2))
    text = def_to_string(result)

    assert expected_op in text
    assert expected_literal in text


@pytest.mark.parametrize(
    "torch_op,expected_op",
    [
        (torch.add, "torch.binary.add_scalar_lhs"),
        (torch.sub, "torch.binary.sub_scalar_lhs"),
    ],
)
def test_add_sub_scalar_lhs_preserve_operand_roles(torch_op, expected_op):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch_op(2.0, x, alpha=3.0)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, "static", 2))
    text = def_to_string(result)

    assert expected_op in text
    assert "1077936128:(math.F (23, 8))" in text


@pytest.mark.parametrize(
    "torch_op,expected_op",
    [
        (torch.addcmul, "torch.binary.addcmul"),
        (torch.addcdiv, "torch.binary.addcdiv"),
    ],
)
def test_addc_ops_map_directly_and_preserve_value(torch_op, expected_op):
    class Model(torch.nn.Module):
        def forward(self, self_tensor, tensor1, tensor2):
            return torch_op(self_tensor, tensor1, tensor2, value=2.5)

    world = make_world()
    logical_shapes = [(2, 1), (1, 3), (2, 3)]
    inputs = make_static_inputs_with_shapes(world, logical_shapes)
    traced = fx.symbolic_trace(Model())
    translator = FXGraphTranslator(world, module=traced)
    for input_def, shape in zip(inputs, logical_shapes):
        translator.ops._remember_shape(
            input_def, [world.lit_nat(extent) for extent in shape]
        )
    result = translator.translate(traced.graph, inputs)
    text = def_to_string(result)

    assert expected_op in text
    assert "1075838976:(math.F (23, 8))" in text
    assert "torch.shape.expand" not in text


def test_addcdiv_rejects_integer_inputs():
    class Model(torch.nn.Module):
        def forward(self, self_tensor, tensor1, tensor2):
            return torch.addcdiv(self_tensor, tensor1, tensor2)

    world = make_world()
    inputs = make_static_inputs_with_shapes(
        world, [(2, 3), (2, 3), (2, 3)], elem_type=world.type_i64()
    )

    with pytest.raises(TypeError, match="addcdiv does not support integer inputs"):
        translate_model(Model(), inputs)


def test_addcmul_reports_unsupported_integer_semantics():
    class Model(torch.nn.Module):
        def forward(self, self_tensor, tensor1, tensor2):
            return torch.addcmul(self_tensor, tensor1, tensor2)

    world = make_world()
    inputs = make_static_inputs_with_shapes(
        world, [(2, 3), (2, 3), (2, 3)], elem_type=world.type_i64()
    )

    with pytest.raises(NotImplementedError, match="binary.addcmul dtype.*not implemented"):
        translate_model(Model(), inputs)


@pytest.mark.parametrize("name,torch_op,python_op", SUPPORTED_COMPARISON_OPS)
def test_comparison_operator_returns_bool_tensor_all_shapes(name, torch_op, python_op):
    class TorchModel(torch.nn.Module):
        def forward(self, x, y):
            return torch_op(x, y)

    assert_translates_to_element_type_for_all_shapes(TorchModel, 2, lambda world: world.type_bool())

    class PythonModel(torch.nn.Module):
        def forward(self, x, y):
            return python_op(x, y)

    assert_translates_to_element_type_for_all_shapes(PythonModel, 2, lambda world: world.type_bool())


@pytest.mark.parametrize("name,torch_op", SUPPORTED_UNARY_OPS)
def test_unary_operator_all_shapes(name, torch_op):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch_op(x)

    assert_translates_for_all_shapes(Model, 1)


@pytest.mark.parametrize("shape_kind", ["static", "dynamic"])
@pytest.mark.parametrize("rank", [1, 3])
def test_sequence_of_elementwise_operators(shape_kind, rank):
    class Model(torch.nn.Module):
        def forward(self, x, y, z):
            return torch.relu((x + y) * z)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 3, shape_kind, rank))

    assert isinstance(result, mim.Def)
    assert_ir_contains_in_order(def_to_string(result), ["torch.binary.add", "torch.binary.mul", "torch.activation.relu"])


def test_binary_broadcast_leading_singleton_uses_common_output_shape():
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return x + y

    world = make_world()
    x_input, y_input = make_static_inputs_with_shapes(world, [(2, 3, 4), (1, 3, 4)])
    result = translate_model(Model(), [x_input, y_input])

    assert tensor_shape_values(result) == [2, 3, 4]
    assert_ir_contains_in_order(def_to_string(result), ["torch.shape.expand", "torch.binary.add"])


def test_binary_broadcast_rejects_incompatible_static_shape():
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return x + y

    world = make_world()
    x_input, y_input = make_static_inputs_with_shapes(world, [(2, 3, 4), (5,)])

    with pytest.raises(NotImplementedError, match="broadcast"):
        translate_model(Model(), [x_input, y_input])


@pytest.mark.parametrize(
    "aten_op",
    [
        torch.ops.aten.add.Tensor,
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.mul.Tensor,
    ],
)
def test_real_aten_tensor_binary_overloads(aten_op):
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return aten_op(x, y)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 2, "dynamic", 3))

    assert tensor_element_type(result) == FXGraphTranslator(world).ops.F32
    assert "torch." in def_to_string(result)


@pytest.mark.parametrize(
    "aten_op",
    [
        torch.ops.aten.le.Scalar,
        torch.ops.aten.gt.Scalar,
        torch.ops.aten.eq.Scalar,
    ],
)
def test_real_aten_scalar_comparison_overloads_return_bool(aten_op):
    class Model(torch.nn.Module):
        def forward(self, x):
            return aten_op(x, 0)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, "dynamic", 3))

    assert tensor_element_type(result) == world.type_bool()
    assert "tensor.unary" in def_to_string(result)


def test_real_aten_scalar_mul_overload():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.mul.Scalar(x, 2)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, "dynamic", 3))

    assert tensor_element_type(result) == FXGraphTranslator(world).ops.F32
    assert "torch.binary.mul_scalar" in def_to_string(result)


@pytest.mark.parametrize("dtype_name", ["F32", "F64"])
def test_torch_scalar_semantics_are_resolved_in_mimir(dtype_name):
    world = make_world()
    ops = FXGraphTranslator(world).ops
    elem_type = world.annex(getattr(math, dtype_name).value)
    lhs, rhs = make_static_inputs_with_shapes(
        world, [(2, 3), (2, 3)], elem_type=elem_type
    )

    result = ops.add(lhs, rhs)
    ir = def_to_string(result)

    assert tensor_element_type(result) == elem_type
    assert "core.resolve" not in ir
    assert not hasattr(ops, "torch_arithmetic")
    assert not hasattr(ops, "torch_floating")


def test_qwen_exact_silu_overload_is_registered():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.silu.default(x)

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 3, 4)])[0]
    result = translate_model(Model(), [x])

    assert tensor_shape_values(result) == [2, 3, 4]
    assert "torch.activation.silu" in def_to_string(result)


def test_masked_fill_scalar_maps_to_torch_semantics_with_broadcast_mask():
    class Model(torch.nn.Module):
        def forward(self, x, mask):
            return x.masked_fill(mask, float("-inf"))

    world = make_world()
    ops = FXGraphTranslator(world).ops
    x = make_static_inputs_with_shapes(world, [(2, 4, 8, 8)])[0]
    mask = make_static_inputs_with_shapes(
        world, [(8, 8)], elem_type=ops.Bool
    )[0]
    result = translate_model(Model(), [x, mask])

    assert tensor_shape_values(result) == [2, 4, 8, 8]
    assert "torch.pointwise.masked_fill_scalar" in def_to_string(result)


def test_leaky_relu_maps_all_parameters_to_mimir():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.leaky_relu(
                x, negative_slope=0.2, inplace=False
            )

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 4)])[0]
    result = translate_model(Model(), [x])

    assert tensor_shape_values(result) == [2, 4]
    ir = def_to_string(result)
    assert "torch.activation.leaky_relu" in ir
    assert "1045220557:(math.F" in ir


def test_inplace_residual_add_and_relu_translate_as_values():
    class Model(torch.nn.Module):
        def forward(self, x, residual):
            x = torch.ops.aten.relu_.default(x)
            return torch.ops.aten.add_.Tensor(x, residual)

    world = make_world()
    x, residual = make_static_inputs_with_shapes(
        world, [(2, 4, 8, 8), (2, 4, 8, 8)]
    )
    result = translate_model(Model(), [x, residual])
    ir = def_to_string(result)

    assert tensor_shape_values(result) == [2, 4, 8, 8]
    assert_ir_contains_in_order(ir, ["torch.activation.relu", "torch.binary.add"])


def test_gelu_translates_approximation_mode_to_static_flag():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.gelu(x, approximate="tanh")

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 4)])[0]

    result = translate_model(Model(), [x])
    text = def_to_string(result)

    assert tensor_shape_values(result) == [2, 4]
    assert "torch.activation.gelu" in text
    assert "tt" in text


@pytest.mark.parametrize(
    "function,annex",
    [
        (lambda x: torch.selu(x), "torch.activation.selu"),
        (lambda x: torch.nn.functional.elu(x, alpha=0.5), "torch.activation.elu"),
        (lambda x: torch.nn.functional.hardsigmoid(x), "torch.activation.hardsigmoid"),
        (
            lambda x: torch.nn.functional.softplus(x, beta=2.0, threshold=10.0),
            "torch.activation.softplus",
        ),
    ],
)
def test_additional_activation_maps_to_torch_semantics(function, annex):
    class Model(torch.nn.Module):
        def forward(self, x):
            return function(x)

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 4)])[0]
    result = translate_model(Model(), [x])

    assert annex in def_to_string(result)


def test_log_maps_to_torch_unary_semantics():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.log(x)

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 4)])[0]
    result = translate_model(Model(), [x])

    assert "torch.unary.log" in def_to_string(result)


def test_rank0_log_uses_scalar_physical_semantics():
    world = make_world()
    ops = FXGraphTranslator(world).ops
    result = ops.log(ops._f32_float_lit(4.0))

    assert tensor_shape_values(result) == []
    assert "torch.unary.log" not in def_to_string(result)


def test_clamp_resolves_tensor_keyword_bound():
    class Model(torch.nn.Module):
        def forward(self, x, bound_source):
            max_value = torch.log(torch.sum(bound_source))
            return torch.clamp(x, max=max_value)

    world = make_world()
    x, bound_source = make_static_inputs_with_shapes(world, [(2, 4), (4,)])
    result = translate_model(Model(), [x, bound_source])

    assert tensor_shape_values(result) == [2, 4]
    assert "torch.binary.minimum" in def_to_string(result)


def test_hardtanh_translates_to_torch_op():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.hardtanh(x, 0.0, 6.0)

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 3, 4)])[0]
    result = translate_model(Model(), [x])

    assert tensor_shape_values(result) == [2, 3, 4]
    assert "torch.activation.hardtanh" in def_to_string(result)


def test_translator_accepts_string_eq_fx_target():
    translator = FXGraphTranslator(make_world())

    assert "__eq__" in translator.convert_map


@pytest.mark.parametrize(
    "model,input_count",
    [
        (lambda: type("MMModel", (torch.nn.Module,), {"forward": lambda self, x, y: torch.mm(x, y)})(), 2),
        (lambda: type("CatModel", (torch.nn.Module,), {"forward": lambda self, x, y: torch.cat([x, y], dim=0)})(), 2),
        (lambda: type("PermuteModel", (torch.nn.Module,), {"forward": lambda self, x: torch.permute(x, (2, 1, 0))})(), 1),
    ],
)
def test_complex_operators_are_explicitly_unsupported(model, input_count):
    world = make_world()
    inputs = make_inputs(world, input_count, "dynamic", 3)

    with pytest.raises(NotImplementedError):
        translate_model(model, inputs)


@pytest.mark.parametrize("shape_kind", ["static", "dynamic"])
@pytest.mark.parametrize("rank", [1, 3])
def test_where_operator(shape_kind, rank):
    class Model(torch.nn.Module):
        def forward(self, cond, x, y):
            return torch.where(cond, x, y)

    world = make_world()
    ops = FXGraphTranslator(world).ops
    cond_ty = make_tensor_type(world, world.type_bool(), shape_kind, rank)
    cond_input = world.mut_con(cond_ty).var()
    x_input, y_input = make_inputs(world, 2, shape_kind, rank)

    result = translate_model(Model(), [cond_input, x_input, y_input])
    assert isinstance(result, mim.Def)
    assert tensor_element_type(result) == ops.F32
    assert "torch.pointwise.where_" in def_to_string(result)


def test_where_broadcasts_scalar_branch_to_condition_shape():
    class Model(torch.nn.Module):
        def forward(self, cond, scalar, y):
            return torch.ops.aten.where.self(cond, scalar, y)

    world = make_world()
    ops = FXGraphTranslator(world).ops
    cond, = make_static_inputs_with_shapes(world, [(2, 3, 4)], elem_type=world.type_bool())
    scalar = world.mut_con(ops.F32).var()
    y, = make_static_inputs_with_shapes(world, [(2, 3, 4)])

    result = translate_model(Model(), [cond, scalar, y])

    assert tensor_shape_values(result) == [2, 3, 4]
    assert "torch.pointwise.where_" in def_to_string(result)


@pytest.mark.parametrize("shape_kind", ["static", "dynamic"])
@pytest.mark.parametrize("rank", [1, 3])
def test_clamp_scalar_bound(shape_kind, rank):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.clamp(x, min=-1.0, max=1.0)

    world = make_world()
    result = translate_model(Model(), make_inputs(world, 1, shape_kind, rank))
    assert isinstance(result, mim.Def)
    assert tensor_element_type(result) == FXGraphTranslator(world).ops.F32
    assert "torch.activation.clamp" in def_to_string(result)


def test_bitwise_and_logical_not():
    class Model(torch.nn.Module):
        def forward(self, x, y):
            b_x = x > 0
            b_y = y > 0
            return torch.logical_not(torch.bitwise_and(b_x, b_y))

    world = make_world()
    x_input, y_input = make_inputs(world, 2, "dynamic", 3)
    result = translate_model(Model(), [x_input, y_input])
    assert isinstance(result, mim.Def)
    assert tensor_element_type(result) == world.type_bool()


def test_convert_element_type():
    import torch._prims as prims
    class Model(torch.nn.Module):
        def forward(self, x):
            b = prims.convert_element_type(x, torch.bool)
            return prims.convert_element_type(b, torch.float32)

    world = make_world()
    x_input, = make_inputs(world, 1, "static", 3)
    result = translate_model(Model(), [x_input])
    assert isinstance(result, mim.Def)
    assert tensor_element_type(result) == FXGraphTranslator(world).ops.F32


def test_fma():
    import torch._prims as prims
    if not hasattr(prims, 'fma'):
        pytest.skip("fma not available in this torch version")
    class Model(torch.nn.Module):
        def forward(self, a, b, c):
            return prims.fma(a, b, c)

    world = make_world()
    inputs = make_inputs(world, 3, "dynamic", 1)
    result = translate_model(Model(), inputs)
    assert isinstance(result, mim.Def)
    assert tensor_element_type(result) == FXGraphTranslator(world).ops.F32
