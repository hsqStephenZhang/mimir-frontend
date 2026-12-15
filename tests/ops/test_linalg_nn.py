"""IR translation tests for linear algebra, convolutions, pooling, norms, and losses."""

import mim
import pytest
import torch
from torch import fx
from mimir_frontend.frontend import FXGraphTranslator
from helpers import (
    make_world,
    make_static_inputs_with_shapes,
    translate_model,
    def_to_string,
    assert_ir_contains_in_order,
    tensor_shape_values,
    make_symbolic_tensor_input,
)


def test_cross_entropy_maps_directly_to_torch_semantics():
    class Model(torch.nn.Module):
        def forward(self, logits, target):
            return torch.nn.functional.cross_entropy(logits, target)

    world = make_world()
    ops = FXGraphTranslator(world).ops
    logits = make_static_inputs_with_shapes(world, [(4, 8)])[0]
    target = make_static_inputs_with_shapes(
        world, [(4,)], elem_type=ops.I64
    )[0]
    result = translate_model(Model(), [logits, target])

    assert "torch.loss.cross_entropy" in def_to_string(result)


def test_native_group_norm_maps_complete_tuple_semantics():
    class Model(torch.nn.Module):
        def forward(self, x, weight, bias):
            return torch.ops.aten.native_group_norm.default(
                x, weight, bias, 2, 4, 15, 2, 1e-5
            )

    world = make_world()
    x = make_symbolic_tensor_input(
        world, [world.lit_nat(v) for v in (2, 4, 3, 5)]
    )
    weight = make_symbolic_tensor_input(world, [world.lit_nat(4)])
    bias = make_symbolic_tensor_input(world, [world.lit_nat(4)])
    result = translate_model(
        Model(), [x, weight, bias]
    )
    assert "torch.normalization.native_group_norm" in def_to_string(result)


@pytest.mark.parametrize("shape_kind", ["static", "dynamic"])
def test_builtin_linear_translates(shape_kind):
    class Model(torch.nn.Module):
        def forward(self, x, weight, bias):
            return torch._C._nn.linear(x, weight, bias)

    world = make_world()
    if shape_kind == "static":
        x = make_static_inputs_with_shapes(world, [(2, 16)])[0]
    else:
        batch = world.mut_con(world.type_nat()).var()
        x = make_symbolic_tensor_input(world, [batch, world.lit_nat(16)])
    weight = make_static_inputs_with_shapes(world, [(32, 16)])[0]
    bias = make_static_inputs_with_shapes(world, [(32,)])[0]

    result = translate_model(Model(), [x, weight, bias])

    assert isinstance(result, mim.Def)
    assert tensor_shape_values(result)[1] == 32


def test_addmm_maps_directly_to_torch_dialect():
    class Model(torch.nn.Module):
        def forward(self, bias, x, y):
            return torch.ops.aten.addmm.default(bias, x, y)

    world = make_world()
    bias, x, y = make_static_inputs_with_shapes(world, [(4,), (2, 3), (3, 4)])
    result = translate_model(Model(), [bias, x, y])

    assert tensor_shape_values(result) == [2, 4]
    ir = def_to_string(result)
    assert "torch.linalg.addmm" in ir
    assert "torch.linalg.mm" not in ir
    assert "torch.binary.add" not in ir


@pytest.mark.parametrize("self_shape", [(4,), (1, 4), (2, 1), (2, 4)])
def test_addmm_preserves_self_broadcast_mapping(self_shape):
    class Model(torch.nn.Module):
        def forward(self, self_tensor, mat1, mat2):
            return torch.ops.aten.addmm.default(
                self_tensor, mat1, mat2, beta=0.5, alpha=2.0
            )

    world = make_world()
    self_tensor, mat1, mat2 = make_static_inputs_with_shapes(
        world, [self_shape, (2, 3), (3, 4)]
    )

    result = translate_model(Model(), [self_tensor, mat1, mat2])

    assert tensor_shape_values(result) == [2, 4]
    assert "torch.linalg.addmm" in def_to_string(result)


def test_rank4_matmul_maps_directly_to_torch_matmul():
    class Model(torch.nn.Module):
        def forward(self, lhs, rhs):
            return torch.ops.aten.matmul.default(lhs, rhs)

    world = make_world()
    lhs, rhs = make_static_inputs_with_shapes(
        world, [(2, 16, 5, 128), (2, 16, 128, 7)]
    )
    result = translate_model(Model(), [lhs, rhs])

    assert tensor_shape_values(result) == [2, 16, 5, 7]
    assert "torch.linalg.matmul" in def_to_string(result)


def test_einsum_tensor_matrix_contraction_maps_to_torch_matmul():
    class Model(torch.nn.Module):
        def forward(self, lhs, rhs):
            return torch.einsum("bijl,lk->bijk", lhs, rhs)

    world = make_world()
    lhs, rhs = make_static_inputs_with_shapes(world, [(2, 3, 4, 5), (5, 7)])
    result = translate_model(Model(), [lhs, rhs])

    assert tensor_shape_values(result) == [2, 3, 4, 7]
    assert "torch.linalg.matmul" in def_to_string(result)


def test_bmm_maps_directly_to_torch_bmm():
    class Model(torch.nn.Module):
        def forward(self, lhs, rhs):
            return torch.bmm(lhs, rhs)

    world = make_world()
    lhs, rhs = make_static_inputs_with_shapes(world, [(2, 3, 4), (2, 4, 5)])
    result = translate_model(Model(), [lhs, rhs])

    assert tensor_shape_values(result) == [2, 3, 5]
    assert "torch.linalg.bmm" in def_to_string(result)


def test_linear_accepts_keyword_only_fx_arguments():
    class Model(torch.nn.Module):
        def forward(self, input, weight, bias):
            return torch._C._nn.linear(input=input, weight=weight, bias=bias)

    world = make_world()
    input, weight, bias = make_static_inputs_with_shapes(
        world, [(2, 4, 8), (16, 8), (16,)]
    )
    result = translate_model(Model(), [input, weight, bias])

    assert tensor_shape_values(result) == [2, 4, 16]
    assert "torch.linalg.linear" in def_to_string(result)


def test_composite_high_rank_bmm_normalizes_to_torch_matmul():
    class Model(torch.nn.Module):
        def forward(self, lhs, rhs):
            # Some PyTorch composite attention paths expose this intermediate
            # as aten.bmm before their batch dimensions are folded.
            return torch.ops.aten.bmm.default(lhs, rhs)

    world = make_world()
    lhs, rhs = make_static_inputs_with_shapes(
        world, [(2, 4, 5, 8), (2, 4, 8, 16)]
    )
    result = translate_model(Model(), [lhs, rhs])
    ir = def_to_string(result)

    assert tensor_shape_values(result) == [2, 4, 5, 16]
    assert "torch.linalg.matmul" in ir
    assert "torch.linalg.bmm" not in ir


def test_mixed_rank_bmm_normalizes_to_torch_matmul():
    class Model(torch.nn.Module):
        def forward(self, lhs, rhs):
            return torch.ops.aten.bmm.default(lhs, rhs)

    world = make_world()
    lhs, rhs = make_static_inputs_with_shapes(
        world, [(1, 4, 8), (2, 3, 8, 16)]
    )
    result = translate_model(Model(), [lhs, rhs])
    assert tensor_shape_values(result) == [2, 3, 4, 16]
    assert "torch.linalg.matmul" in def_to_string(result)


def test_matmul_passes_unbroadcasted_batch_prefix_to_torch_matmul():
    class Model(torch.nn.Module):
        def forward(self, lhs, rhs):
            return lhs @ rhs

    world = make_world()
    lhs, rhs = make_static_inputs_with_shapes(world, [(3, 5, 7), (2, 3, 7, 11)])
    result = translate_model(Model(), [lhs, rhs])
    ir = def_to_string(result)

    assert tensor_shape_values(result) == [2, 3, 5, 11]
    assert "torch.shape.expand" not in ir
    assert "torch.linalg.matmul" in ir


@pytest.mark.parametrize(
    "lhs_shape,rhs_shape,output_shape",
    [
        ((5,), (5,), []),
        ((5,), (5, 7), [7]),
        ((3, 5), (5,), [3]),
        ((2, 3, 5), (5,), [2, 3]),
        ((5,), (2, 5, 7), [2, 7]),
    ],
)
def test_matmul_maps_all_vector_rank_cases_to_torch_semantics(
    lhs_shape, rhs_shape, output_shape
):
    class Model(torch.nn.Module):
        def forward(self, lhs, rhs):
            return torch.ops.aten.matmul.default(lhs, rhs)

    world = make_world()
    lhs, rhs = make_static_inputs_with_shapes(world, [lhs_shape, rhs_shape])
    result = translate_model(Model(), [lhs, rhs])

    assert tensor_shape_values(result) == output_shape
    assert "torch.linalg.matmul" in def_to_string(result)


def test_matmul_leaves_batch_broadcast_to_torch_plugin():
    class Model(torch.nn.Module):
        def forward(self, lhs, rhs):
            return lhs @ rhs

    world = make_world()
    lhs, rhs = make_static_inputs_with_shapes(
        world, [(3, 5, 7), (2, 3, 7, 11)]
    )
    result = translate_model(Model(), [lhs, rhs])
    ir = def_to_string(result)

    assert tensor_shape_values(result) == [2, 3, 5, 11]
    assert "torch.linalg.matmul" in ir
    assert "torch.shape.expand" not in ir


def test_qwen_exact_triu_overload_is_registered():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.triu.default(x, 1)

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(5, 5)])[0]
    result = translate_model(Model(), [x])

    assert tensor_shape_values(result) == [5, 5]
    assert "torch.linalg.triu" in def_to_string(result)


def test_exact_tril_overload_maps_to_torch_semantics():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.tril.default(x, -1)

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(5, 5)])[0]
    result = translate_model(Model(), [x])

    assert tensor_shape_values(result) == [5, 5]
    assert "torch.linalg.tril" in def_to_string(result)


def test_convolution_2d_with_bias_translates_to_conv_and_add():
    class Model(torch.nn.Module):
        def forward(self, x, weight, bias):
            return torch.ops.aten.convolution.default(
                x,
                weight,
                bias,
                [1, 1],
                [1, 1],
                [1, 1],
                False,
                [0, 0],
                1,
            )

    world = make_world()
    x, weight, bias = make_static_inputs_with_shapes(world, [(2, 3, 8, 8), (4, 3, 3, 3), (4,)])
    result = translate_model(Model(), [x, weight, bias])

    assert tensor_shape_values(result) == [2, 4, 8, 8]
    assert "torch.conv.general" in def_to_string(result)


def test_functional_conv2d_translates_to_convolution():
    class Model(torch.nn.Module):
        def forward(self, x, weight, bias):
            return torch.nn.functional.conv2d(x, weight, bias, stride=1, padding=1)

    world = make_world()
    x, weight, bias = make_static_inputs_with_shapes(world, [(2, 3, 8, 8), (4, 3, 3, 3), (4,)])
    result = translate_model(Model(), [x, weight, bias])

    assert tensor_shape_values(result) == [2, 4, 8, 8]
    assert "torch.conv.general" in def_to_string(result)


def test_functional_conv3d_translates_to_torch_convolution3d():
    class Model(torch.nn.Module):
        def forward(self, x, weight, bias):
            return torch.nn.functional.conv3d(
                x,
                weight,
                bias,
                stride=(2, 2, 2),
                padding=(1, 0, 2),
                dilation=(1, 2, 1),
                groups=2,
            )

    world = make_world()
    x, weight, bias = make_static_inputs_with_shapes(
        world, [(2, 4, 7, 9, 11), (8, 2, 3, 2, 5), (8,)]
    )
    result = translate_model(Model(), [x, weight, bias])

    assert tensor_shape_values(result) == [2, 8, 4, 4, 6]
    assert "torch.conv.conv3d" in def_to_string(result)


def test_aten_convolution_transpose2d_maps_all_static_parameters():
    class Model(torch.nn.Module):
        def forward(self, x, weight, bias):
            return torch.ops.aten.convolution.default(
                x,
                weight,
                bias,
                [2, 3],
                [1, 0],
                [1, 2],
                True,
                [1, 2],
                2,
            )

    world = make_world()
    x, weight, bias = make_static_inputs_with_shapes(
        world, [(2, 4, 3, 4), (4, 3, 3, 2), (6,)]
    )
    result = translate_model(Model(), [x, weight, bias])

    assert tensor_shape_values(result) == [2, 6, 6, 14]
    assert "torch.conv.transpose2d" in def_to_string(result)


def test_aten_convolution_transpose1d_maps_all_static_parameters():
    class Model(torch.nn.Module):
        def forward(self, x, weight, bias):
            return torch.ops.aten.convolution.default(
                x, weight, bias, [2], [1], [2], True, [1], 2
            )

    world = make_world()
    x, weight, bias = make_static_inputs_with_shapes(
        world, [(2, 4, 5), (4, 3, 3), (6,)]
    )
    result = translate_model(Model(), [x, weight, bias])

    assert tensor_shape_values(result) == [2, 6, 12]
    assert "torch.conv.transpose1d" in def_to_string(result)


def test_aten_convolution_transpose3d_maps_unit_stride_parameters():
    class Model(torch.nn.Module):
        def forward(self, x, weight, bias):
            return torch.ops.aten.convolution.default(
                x,
                weight,
                bias,
                [1, 1, 1],
                [1, 0, 1],
                [1, 2, 1],
                True,
                [0, 0, 0],
                2,
            )

    world = make_world()
    x, weight, bias = make_static_inputs_with_shapes(
        world, [(2, 4, 3, 4, 5), (4, 3, 3, 2, 4), (6,)]
    )
    result = translate_model(Model(), [x, weight, bias])

    assert tensor_shape_values(result) == [2, 6, 3, 6, 6]
    assert "torch.conv.transpose3d" in def_to_string(result)


def test_functional_depthwise_conv2d_translates_to_grouped_convolution():
    class Model(torch.nn.Module):
        def forward(self, x, weight):
            return torch.nn.functional.conv2d(x, weight, groups=4, padding=1)

    world = make_world()
    shapes = [(2, 4, 8, 8), (4, 1, 3, 3)]
    x, weight = make_static_inputs_with_shapes(world, shapes)
    traced = fx.symbolic_trace(Model())
    translator = FXGraphTranslator(world, module=traced)
    for value, shape in zip((x, weight), shapes):
        translator.ops._remember_shape(value, shape)
    result = translator.translate(traced.graph, [x, weight])

    assert tensor_shape_values(result) == [2, 4, 8, 8]
    assert "torch.conv.general" in def_to_string(result)


def test_adaptive_avg_pool2d_maps_directly_to_torch_semantics():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.adaptive_avg_pool2d(x, (3, 4))

    world = make_world()
    x, = make_static_inputs_with_shapes(world, [(2, 3, 8, 8)])
    traced = fx.symbolic_trace(Model())
    translator = FXGraphTranslator(world, module=traced)
    result = translator.translate(traced.graph, [x])
    ir = def_to_string(result)

    assert [dim.get_nat() for dim in translator.ops.shape_of(result)] == [2, 3, 3, 4]
    assert "torch.pool.adaptive_avg_pool2d" in ir


def test_adaptive_avg_pool2d_folded_singletons_is_identity():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))

    world = make_world()
    shape = (1, 4, 1, 1)
    input_def = make_static_inputs_with_shapes(world, [shape])[0]
    traced = fx.symbolic_trace(Model())
    translator = FXGraphTranslator(world, module=traced)
    translator.ops._remember_shape(input_def, shape)
    result = translator.translate(traced.graph, [input_def])

    assert [dim.get_nat() for dim in translator.ops.shape_of(result)] == [1, 4, 1, 1]


def test_global_adaptive_avg_pool2d_decomposes_to_spatial_mean():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))

    world = make_world()
    inputs = make_static_inputs_with_shapes(world, [(2, 3, 8, 6)])
    traced = fx.symbolic_trace(Model())
    translator = FXGraphTranslator(world, module=traced)
    result = translator.translate(traced.graph, inputs)
    ir = def_to_string(result)

    assert [dim.get_nat() for dim in translator.ops.shape_of(result)] == [2, 3, 1, 1]
    assert "torch.reduction.mean" in ir
    assert "torch.pool.adaptive_avg_pool2d" not in ir


def test_global_adaptive_avg_pool3d_decomposes_to_spatial_mean():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.adaptive_avg_pool3d(x, (1, 1, 1))

    world = make_world()
    inputs = make_static_inputs_with_shapes(world, [(2, 3, 4, 6, 8)])
    traced = fx.symbolic_trace(Model())
    translator = FXGraphTranslator(world, module=traced)
    result = translator.translate(traced.graph, inputs)
    ir = def_to_string(result)

    assert [dim.get_nat() for dim in translator.ops.shape_of(result)] == [2, 3, 1, 1, 1]
    assert "torch.reduction.mean" in ir
    assert "torch.pool.adaptive_avg_pool3d" not in ir


@pytest.mark.parametrize(
    "output_size, expected", [(3, [2, 3, 3, 3]), ((None, 4), [2, 3, 8, 4])]
)
def test_adaptive_avg_pool2d_output_size_surface(output_size, expected):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.adaptive_avg_pool2d(x, output_size)

    world = make_world()
    result = translate_model(
        Model(), make_static_inputs_with_shapes(world, [(2, 3, 8, 7)])
    )

    assert tensor_shape_values(result) == expected
    assert "torch.pool.adaptive_avg_pool2d" in def_to_string(result)


def test_adaptive_avg_pool_zero_output_extent_is_explicitly_unsupported():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.adaptive_avg_pool2d(x, (0, 3))

    world = make_world()
    with pytest.raises(NotImplementedError, match="tensor type boundary"):
        translate_model(
            Model(), make_static_inputs_with_shapes(world, [(2, 3, 8, 7)])
        )


def test_functional_batch_norm_inference_translates():
    class Model(torch.nn.Module):
        def forward(self, x, running_mean, running_var, weight, bias):
            return torch.nn.functional.batch_norm(
                x, running_mean, running_var, weight, bias, training=False
            )

    world = make_world()
    shapes = [(1, 4, 8, 8), (4,), (4,), (4,), (4,)]
    inputs = make_static_inputs_with_shapes(
        world, shapes
    )
    traced = fx.symbolic_trace(Model())
    translator = FXGraphTranslator(world, module=traced)
    for input_def, shape in zip(inputs, shapes):
        translator.ops._remember_shape(input_def, shape)
    result = translator.translate(traced.graph, inputs)

    assert tensor_shape_values(result) == [1, 4, 8, 8]
    assert [dim.get_nat() for dim in translator.ops.shape_of(result)] == [1, 4, 8, 8]
    assert "torch.normalization.batch_norm" in def_to_string(result)


def test_aten_batch_norm_inference_translates():
    class Model(torch.nn.Module):
        def forward(self, x, weight, bias, running_mean, running_var):
            return torch.ops.aten.batch_norm.default(
                x, weight, bias, running_mean, running_var,
                False, 0.1, 1e-5, True,
            )

    world = make_world()
    inputs = make_static_inputs_with_shapes(
        world, [(2, 4, 8, 8), (4,), (4,), (4,), (4,)]
    )
    result = translate_model(Model(), inputs)

    assert tensor_shape_values(result) == [2, 4, 8, 8]
    assert "torch.normalization.batch_norm" in def_to_string(result)


def test_native_batch_norm_training_maps_to_three_result_semantics():
    class Model(torch.nn.Module):
        def forward(self, x, weight, bias):
            return torch.ops.aten.native_batch_norm.default(
                x, weight, bias, None, None, True, 0.1, 1e-5
            )

    world = make_world()
    result = translate_model(
        Model(),
        make_static_inputs_with_shapes(
            world, [(2, 3, 4, 5), (3,), (3,)]
        ),
    )

    assert "torch.normalization.native_batch_norm" in def_to_string(result)
    assert tensor_shape_values(result.proj(3, 0)) == [2, 3, 4, 5]
    assert tensor_shape_values(result.proj(3, 1)) == [3]
    assert tensor_shape_values(result.proj(3, 2)) == [3]


@pytest.mark.parametrize("training, with_running_stats", [(False, True), (True, True)])
def test_native_batch_norm_requires_functionalized_training_form(
    training, with_running_stats
):
    class Model(torch.nn.Module):
        def forward(self, x, running_mean, running_var):
            return torch.ops.aten.native_batch_norm.default(
                x, None, None,
                running_mean if with_running_stats else None,
                running_var if with_running_stats else None,
                training, 0.1, 1e-5,
            )

    world = make_world()
    inputs = make_static_inputs_with_shapes(
        world, [(2, 3, 4, 5), (3,), (3,)]
    )
    message = (
        "zero-extent saved stats" if not training
        else "running-stat mutation must be functionalized"
    )
    with pytest.raises(NotImplementedError, match=message):
        translate_model(Model(), inputs)


def test_functional_native_batch_norm_returns_updated_running_stats():
    class Model(torch.nn.Module):
        def forward(self, x, weight, bias, running_mean, running_var):
            return torch.ops.aten._native_batch_norm_legit_functional.default(
                x, weight, bias, running_mean, running_var,
                True, 0.25, 1e-5,
            )

    world = make_world()
    result = translate_model(
        Model(), make_static_inputs_with_shapes(
            world, [(2, 3, 4, 5), (3,), (3,), (3,), (3,)]
        )
    )

    assert "torch.normalization.native_batch_norm_functional" in def_to_string(result)
    assert [tensor_shape_values(result.proj(5, i)) for i in range(5)] == [
        [2, 3, 4, 5], [3], [3], [3], [3]
    ]


def test_functional_group_norm_maps_directly_to_torch_semantics():
    class Model(torch.nn.Module):
        def forward(self, x, weight, bias):
            return torch.nn.functional.group_norm(x, 2, weight, bias, 1e-5)

    world = make_world()
    x, weight, bias = make_static_inputs_with_shapes(
        world, [(2, 4, 3, 5), (4,), (4,)]
    )
    result = translate_model(Model(), [x, weight, bias])

    assert tensor_shape_values(result) == [2, 4, 3, 5]
    assert "torch.normalization.group_norm" in def_to_string(result)


def test_functional_instance_norm_maps_to_group_norm_semantics():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.instance_norm(x, use_input_stats=True)

    world = make_world()
    (x,) = make_static_inputs_with_shapes(world, [(2, 4, 3, 5)])
    result = translate_model(Model(), [x])

    assert tensor_shape_values(result) == [2, 4, 3, 5]
    assert "torch.normalization.group_norm" in def_to_string(result)


def test_smooth_l1_mean_maps_directly_to_torch_semantics():
    class Model(torch.nn.Module):
        def forward(self, x, target):
            return torch.nn.functional.smooth_l1_loss(x, target, beta=0.5)

    world = make_world()
    x, target = make_static_inputs_with_shapes(world, [(3, 5), (3, 5)])
    result = translate_model(Model(), [x, target])

    assert tensor_shape_values(result) == []
    assert "torch.loss.smooth_l1_loss" in def_to_string(result)


@pytest.mark.parametrize(
    ("reduction", "log_target"),
    [("sum", False), ("mean", True), ("batchmean", False)],
)
def test_kl_div_reductions_map_directly_to_torch_semantics(
    reduction, log_target
):
    class Model(torch.nn.Module):
        def forward(self, input, target):
            return torch.nn.functional.kl_div(
                input, target, reduction=reduction, log_target=log_target
            )

    world = make_world()
    input, target = make_static_inputs_with_shapes(world, [(3, 5), (3, 5)])
    result = translate_model(Model(), [input, target])

    assert tensor_shape_values(result) == []
    assert "torch.loss.kl_div" in def_to_string(result)


@pytest.mark.parametrize(
    ("reduction", "swap"), [("mean", False), ("sum", True)]
)
def test_triplet_margin_loss_maps_directly_to_torch_semantics(reduction, swap):
    class Model(torch.nn.Module):
        def forward(self, anchor, positive, negative):
            return torch.nn.functional.triplet_margin_loss(
                anchor,
                positive,
                negative,
                margin=0.75,
                p=2.0,
                eps=1e-6,
                swap=swap,
                reduction=reduction,
            )

    world = make_world()
    inputs = make_static_inputs_with_shapes(world, [(3, 5)] * 3)
    result = translate_model(Model(), inputs)

    assert tensor_shape_values(result) == []
    assert "torch.loss.triplet_margin_loss" in def_to_string(result)


def test_triplet_margin_rank3_maps_directly_to_torch_semantics():
    class Model(torch.nn.Module):
        def forward(self, anchor, positive, negative):
            return torch.nn.functional.triplet_margin_loss(
                anchor, positive, negative, reduction="none"
            )

    world = make_world()
    inputs = make_static_inputs_with_shapes(
        world, [(2, 3, 5), (2, 3, 5), (2, 3, 5)]
    )
    result = translate_model(Model(), inputs)

    assert "torch.loss.triplet_margin_loss" in def_to_string(result)


def test_generic_loss_parameter_surfaces_translate():
    class Model(torch.nn.Module):
        def forward(self, x, broadcast_target, kl_target, a, p, n):
            return (
                torch.nn.functional.smooth_l1_loss(
                    x, broadcast_target, reduction="none", beta=0.25
                ),
                torch.nn.functional.kl_div(
                    x, kl_target, reduction="none", log_target=True
                ),
                torch.nn.functional.triplet_margin_loss(
                    a, p, n, margin=0.5, p=1.5, swap=True, reduction="none"
                ),
            )

    world = make_world()
    inputs = make_static_inputs_with_shapes(
        world, [(3, 5), (1, 5), (3, 5), (3, 7), (3, 7), (3, 7)]
    )
    result = translate_model(Model(), inputs)
    ir = def_to_string(result)
    assert "torch.loss.smooth_l1_loss" in ir
    assert "torch.loss.kl_div" in ir
    assert "torch.loss.triplet_margin_loss" in ir


def test_cross_entropy_full_index_and_probability_surfaces_translate():
    class IndexModel(torch.nn.Module):
        def forward(self, logits, target, weight):
            return torch.nn.functional.cross_entropy(
                logits, target, weight, reduction="none",
                ignore_index=4, label_smoothing=0.1,
            )

    class ProbabilityModel(torch.nn.Module):
        def forward(self, logits, target, weight):
            return torch.nn.functional.cross_entropy(
                logits, target, weight, reduction="sum", label_smoothing=0.2
            )

    world = make_world()
    ops = FXGraphTranslator(world).ops
    logits, weight = make_static_inputs_with_shapes(world, [(2, 5, 3, 4), (5,)])
    target = make_static_inputs_with_shapes(
        world, [(2, 3, 4)], elem_type=ops.I64
    )[0]
    index_result = translate_model(IndexModel(), [logits, target, weight])
    assert "torch.loss.cross_entropy" in def_to_string(index_result)

    probability_target = make_static_inputs_with_shapes(
        world, [(2, 5, 3, 4)]
    )[0]
    probability_result = translate_model(
        ProbabilityModel(), [logits, probability_target, weight]
    )
    assert "torch.loss.cross_entropy" in def_to_string(
        probability_result
    )


def test_generic_adaptive_pool_and_training_batch_norm_translate():
    class Pool1d(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.adaptive_avg_pool1d(x, 3)

    class Pool3d(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.adaptive_avg_pool3d(x, (3, 2, 4))

    class BatchNormTraining(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.batch_norm(
                x, None, None, training=True, momentum=0.25
            )

    world = make_world()
    pool1 = translate_model(
        Pool1d(), make_static_inputs_with_shapes(world, [(2, 5)])
    )
    pool3 = translate_model(
        Pool3d(), make_static_inputs_with_shapes(world, [(2, 5, 4, 7)])
    )
    batch_norm = translate_model(
        BatchNormTraining(), make_static_inputs_with_shapes(world, [(2, 3, 4, 5)])
    )
    assert "torch.pool.adaptive_avg_pool1d" in def_to_string(pool1)
    assert "torch.pool.adaptive_avg_pool3d" in def_to_string(pool3)
    assert "torch.normalization.batch_norm" in def_to_string(batch_norm)


def test_convolution_batch_one_result_can_feed_next_convolution():
    class Model(torch.nn.Module):
        def forward(self, x, weight0, bias0, weight1, bias1):
            y = torch.ops.aten.convolution.default(
                x,
                weight0,
                bias0,
                [1, 1],
                [1, 1],
                [1, 1],
                False,
                [0, 0],
                1,
            )
            y = torch.ops.aten.relu.default(y)
            return torch.ops.aten.convolution.default(
                y,
                weight1,
                bias1,
                [1, 1],
                [1, 1],
                [1, 1],
                False,
                [0, 0],
                1,
            )

    world = make_world()
    inputs = make_static_inputs_with_shapes(
        world,
        [(1, 3, 8, 8), (4, 3, 3, 3), (4,), (5, 4, 3, 3), (5,)],
    )
    traced = fx.symbolic_trace(Model())
    translator = FXGraphTranslator(world, module=traced)
    for inp, shape in zip(inputs, [(1, 3, 8, 8), (4, 3, 3, 3), (4,), (5, 4, 3, 3), (5,)]):
        translator.ops._remember_shape(inp, shape)
    result = translator.translate(traced.graph, inputs)

    assert tensor_shape_values(result) == [1, 5, 8, 8]
    assert_ir_contains_in_order(
        def_to_string(result),
        ["torch.conv.general", "torch.activation.relu", "torch.conv.general"],
    )


def test_conv1d_translates_to_torch_convolution1d():
    class Model(torch.nn.Module):
        def forward(self, x, weight, bias):
            return torch.conv1d(x, weight, bias, stride=2, padding=1)

    world = make_world()
    x, weight, bias = make_static_inputs_with_shapes(
        world, [(2, 4, 16), (8, 4, 3), (8,)]
    )

    result = translate_model(Model(), [x, weight, bias])

    assert tensor_shape_values(result) == [2, 8, 8]
    assert "torch.conv.conv1d" in def_to_string(result)


def test_max_pool2d_translates_to_torch_pool():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.max_pool2d.default(x, [2, 2], [2, 2], [0, 0], [1, 1])

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 3, 8, 8)])[0]
    result = translate_model(Model(), [x])

    assert tensor_shape_values(result) == [2, 3, 4, 4]
    assert "torch.pool.max_pool2d" in def_to_string(result)


def test_max_pool2d_ceil_mode_shape():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.max_pool2d.default(
                x, [3, 3], [2, 2], [0, 0], [1, 1], True
            )

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 3, 14, 14)])[0]
    result = translate_model(Model(), [x])

    assert tensor_shape_values(result) == [2, 3, 7, 7]
    assert "torch.pool.max_pool2d" in def_to_string(result)


def test_max_pool2d_with_indices_maps_complete_tuple_semantics():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.max_pool2d_with_indices.default(
                x, [2, 3], [2, 2], [1, 1], [1, 1], True
            )

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 3, 4, 5)])[0]
    result = translate_model(Model(), [x])
    assert "torch.pool.max_pool2d_with_indices" in def_to_string(result)


def test_max_pool1d_reuses_torch_pool_semantics():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.max_pool1d.default(x, [3], [2], [1], [2], True)

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 3, 9)])[0]
    result = translate_model(Model(), [x])

    assert tensor_shape_values(result) == [2, 3, 4]
    assert "torch.pool.max_pool1d" in def_to_string(result)


def test_avg_pool2d_translates_to_torch_pool_with_full_parameters():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.avg_pool2d.default(
                x, [3, 3], [2, 2], [1, 1], True, False, 7
            )

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 3, 4, 4)])[0]
    result = translate_model(Model(), [x])

    assert tensor_shape_values(result) == [2, 3, 3, 3]
    assert "torch.pool.avg_pool2d" in def_to_string(result)


def test_avg_pool1d_reuses_torch_pool_semantics():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.avg_pool1d.default(x, [3], [2], [1], True, False)

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 3, 8)])[0]
    result = translate_model(Model(), [x])

    assert tensor_shape_values(result) == [2, 3, 5]
    assert "torch.pool.avg_pool1d" in def_to_string(result)


def test_adaptive_avg_pool1d_uses_torch_semantics():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.adaptive_avg_pool1d.default(x, [1])

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 3, 8)])[0]
    result = translate_model(Model(), [x])

    assert tensor_shape_values(result) == [2, 3, 1]
    # Global 1-D adaptive pooling is decomposed to mean over the spatial axis;
    # this avoids a singleton dependent shape that MimIR normalizes away.
    assert "torch.pool.adaptive_avg_pool1d" not in def_to_string(result)


def test_adaptive_avg_pool3d_global_pool_uses_torch_semantics():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.adaptive_avg_pool3d.default(x, [1, 1, 1])

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 3, 4, 5, 6)])[0]
    result = translate_model(Model(), [x])

    assert tensor_shape_values(result) == [2, 3, 1, 1, 1]
    assert "torch.pool.adaptive_avg_pool3d" not in def_to_string(result)


def test_max_pool3d_preserves_full_parameter_semantics():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.max_pool3d.default(
                x, [3, 3, 3], [2, 2, 2], [1, 1, 1], [1, 1, 1], True
            )

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 3, 5, 7, 9)])[0]
    result = translate_model(Model(), [x])

    assert tensor_shape_values(result) == [2, 3, 3, 4, 5]
    assert "torch.pool.max_pool3d" in def_to_string(result)


def test_avg_pool3d_preserves_boundary_divisor_parameters():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.avg_pool3d.default(
                x, [3, 3, 3], [2, 2, 2], [1, 1, 1], True, False, None
            )

    world = make_world()
    x = make_static_inputs_with_shapes(world, [(2, 3, 5, 7, 9)])[0]
    result = translate_model(Model(), [x])

    assert tensor_shape_values(result) == [2, 3, 3, 4, 5]
    assert "torch.pool.avg_pool3d" in def_to_string(result)


def test_lenet_style_cnn_with_pooling_translates():
    class Model(torch.nn.Module):
        def forward(self, x, w0, b0, w1, b1, fc_w, fc_b):
            x = torch.ops.aten.convolution.default(x, w0, b0, [1, 1], [2, 2], [1, 1], False, [0, 0], 1)
            x = torch.ops.aten.relu.default(x)
            x = torch.ops.aten.max_pool2d.default(x, [2, 2], [2, 2], [0, 0], [1, 1])
            x = torch.ops.aten.convolution.default(x, w1, b1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
            x = torch.ops.aten.relu.default(x)
            x = torch.ops.aten.avg_pool2d.default(x, [2, 2], [2, 2], [0, 0], False, True, None)
            x = torch.ops.aten.view.default(x, [2, 6 * 5 * 5])
            return torch.ops.aten.addmm.default(fc_b, x, fc_w)

    world = make_world()
    inputs = make_static_inputs_with_shapes(
        world,
        [(2, 1, 28, 28), (4, 1, 5, 5), (4,), (6, 4, 5, 5), (6,), (6 * 5 * 5, 10), (10,)],
    )
    shapes = [(2, 1, 28, 28), (4, 1, 5, 5), (4,), (6, 4, 5, 5), (6,), (6 * 5 * 5, 10), (10,)]
    traced = fx.symbolic_trace(Model())
    translator = FXGraphTranslator(world, module=traced)
    for inp, shape in zip(inputs, shapes):
        translator.ops._remember_shape(inp, shape)
    result = translator.translate(traced.graph, inputs)

    assert tensor_shape_values(result) == [2, 10]
    assert_ir_contains_in_order(
        def_to_string(result),
        [
            "torch.conv.general",
            "torch.activation.relu",
            "torch.pool.max_pool2d",
            "torch.conv.general",
            "torch.pool.avg_pool2d",
            "torch.shape.reshape",
            "torch.linalg.addmm",
        ],
    )


def test_dropout_zero_probability_is_identity():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.dropout(x, p=0.0, training=True)

    world = make_world()
    x, = make_static_inputs_with_shapes(world, [(2, 3, 4)])
    result = translate_model(Model(), [x])

    assert result is x
