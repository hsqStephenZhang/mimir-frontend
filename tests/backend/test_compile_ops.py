"""torch.compile numerical parity tests for pointwise, reduction, view, scan, and index ops."""

import pytest
import torch
from helpers import REQUIRES_CLANG, check_against_eager

pytestmark = REQUIRES_CLANG


@pytest.mark.parametrize("dim", [1, 2, -1])
def test_softmax_folded_singleton_axes_match_eager(dim):
    class SoftmaxFoldedSingleton(torch.nn.Module):
        def forward(self, x):
            return torch.softmax(x, dim=dim)

    check_against_eager(SoftmaxFoldedSingleton(), torch.randn(2, 1, 4))


def test_tensor_T_matches_eager():
    class MatrixTranspose(torch.nn.Module):
        def forward(self, x, y):
            # Consuming the view keeps `.T` inside Dynamo's compiled graph.
            return x.T @ y

    check_against_eager(
        MatrixTranspose(), torch.randn(3, 5), torch.randn(3, 2)
    )


def test_tril_matches_eager():
    class LowerTriangle(torch.nn.Module):
        def forward(self, x):
            return torch.tril(x, diagonal=-1)

    check_against_eager(LowerTriangle(), torch.randn(5, 5))


def test_log_softmax_flip_and_narrow_match_eager():
    class SequenceHelpers(torch.nn.Module):
        def forward(self, x):
            return torch.log_softmax(x.flip(1).narrow(1, 1, 3), dim=1)

    check_against_eager(SequenceHelpers(), torch.randn(2, 6))


def test_leaky_relu_matches_eager():
    class LeakyRelu(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.leaky_relu(x, negative_slope=0.2)

    check_against_eager(LeakyRelu(), torch.randn(2, 6))


def test_gather_negative_dim_matches_eager():
    class Gather(torch.nn.Module):
        def forward(self, x, index):
            return torch.gather(x, -1, index)

    index = torch.tensor([[3, 0], [1, 2]], dtype=torch.int64)
    check_against_eager(Gather(), torch.randn(2, 4), index)


def test_scatter_src_negative_dim_matches_eager():
    class ScatterSrc(torch.nn.Module):
        def forward(self, x, index, src):
            return torch.ops.aten.scatter.src(x, -1, index, src)

    index = torch.tensor([[3, 0], [1, 2]], dtype=torch.int64)
    check_against_eager(
        ScatterSrc(), torch.randn(2, 4), index, torch.randn(2, 2)
    )


def test_scatter_value_negative_dim_matches_eager():
    class ScatterValue(torch.nn.Module):
        def forward(self, x, index):
            return torch.ops.aten.scatter.value(x, -1, index, 2.5)

    index = torch.tensor([[3, 0], [1, 2]], dtype=torch.int64)
    check_against_eager(ScatterValue(), torch.randn(2, 4), index)


def test_lighthouse_constant_pad_matches_eager():
    class ConstantPad(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.pad.default(
                x, [1, 0], "constant", 0.0
            )

    check_against_eager(ConstantPad(), torch.randn(2, 3, 4, 7))


def test_lighthouse_cumprod_matches_eager():
    class Cumprod(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.cumprod.default(x, 1)

    check_against_eager(Cumprod(), torch.rand(4, 8))


def test_exclusive_cumsum_matches_eager():
    class ExclusiveCumsum(torch.nn.Module):
        def forward(self, x):
            dim = 1
            prefix = torch.cumsum(
                x.narrow(dim, 0, x.size(dim) - 1), dim=dim
            )
            zero = torch.zeros_like(x.select(dim, 0).unsqueeze(dim))
            return torch.cat((zero, prefix), dim=dim)

    check_against_eager(ExclusiveCumsum(), torch.rand(4, 8))


def test_lighthouse_roll_matches_eager():
    class Roll(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.roll.default(x, [1, -2], [1, 2])

    check_against_eager(Roll(), torch.randn(2, 3, 4))


def test_lighthouse_vit_double_unfold_matches_eager():
    class Patchify(torch.nn.Module):
        def forward(self, image):
            return image.unfold(2, 4, 4).unfold(3, 4, 4)

    check_against_eager(Patchify(), torch.randn(2, 3, 8, 8))


def test_sum_empty_dimensions_matches_eager_reduce_all():
    class SumEmptyDimensions(torch.nn.Module):
        def forward(self, x):
            return x + torch.sum(x, dim=[])

    check_against_eager(SumEmptyDimensions(), torch.randn(2, 3, 4))


def test_mean_empty_dimensions_matches_eager_reduce_all():
    class MeanEmptyDimensions(torch.nn.Module):
        def forward(self, x):
            return x + torch.mean(x, dim=[])

    check_against_eager(MeanEmptyDimensions(), torch.randn(2, 3, 4))


def test_amax_empty_dimensions_matches_eager_reduce_all():
    class AmaxEmptyDimensions(torch.nn.Module):
        def forward(self, x):
            return x + torch.amax(x, dim=[])

    check_against_eager(AmaxEmptyDimensions(), -torch.rand(2, 3, 4))


def test_var_mean_scalar_corrections_match_eager():
    class VarMeanCorrections(torch.nn.Module):
        def forward(self, x):
            negative, _ = torch.var_mean(x, dim=-1, correction=-1)
            equal, _ = torch.var_mean(x, dim=-1, correction=3)
            greater, _ = torch.var_mean(x, dim=-1, correction=4)
            fractional, _ = torch.var_mean(x, dim=-1, correction=0.5)
            return negative, equal, greater, fractional

    check_against_eager(
        VarMeanCorrections(), torch.randn(2, 3), equal_nan=True
    )


@pytest.mark.parametrize("unbiased", [False, True])
def test_var_mean_dim_overload_matches_eager(unbiased):
    class VarMeanDim(torch.nn.Module):
        def forward(self, x):
            variance, mean = torch.ops.aten.var_mean.dim(
                x, [-1], unbiased, True
            )
            return variance, mean

    check_against_eager(VarMeanDim(), torch.randn(2, 3), equal_nan=True)


@pytest.mark.parametrize("keepdim", [False, True])
def test_var_mean_full_reduction_matches_eager(keepdim):
    class VarMeanAll(torch.nn.Module):
        def forward(self, x):
            variance, mean = torch.var_mean(
                x, correction=0, keepdim=keepdim
            )
            # Consume both scalar results in a tensor expression. The backend's
            # flat multi-output ABI does not yet materialize scalar tuples.
            return x + variance + mean

    check_against_eager(VarMeanAll(), torch.randn(7), equal_nan=True)


def test_var_mean_large_offset_matches_eager():
    class VarMeanStable(torch.nn.Module):
        def forward(self, x):
            return torch.var_mean(x, dim=-1, correction=0)

    # The old E[x^2] - E[x]^2 implementation suffers catastrophic
    # cancellation for a large offset with a small representable variance.
    x = torch.tensor(
        [[10000.0, 10000.125, 9999.875, 10000.25],
         [20000.0, 20000.25, 19999.75, 20000.5]],
        dtype=torch.float32,
    )
    check_against_eager(VarMeanStable(), x, equal_nan=True)


def test_var_mean_nan_and_inf_matches_eager():
    class VarMeanSpecialValues(torch.nn.Module):
        def forward(self, x):
            return torch.var_mean(x, dim=-1, correction=0)

    x = torch.tensor(
        [[float("nan"), 1.0, 2.0],
         [float("inf"), float("inf"), 3.0]],
        dtype=torch.float32,
    )
    check_against_eager(VarMeanSpecialValues(), x, equal_nan=True)


@pytest.mark.parametrize("correction", [0, 1])
def test_var_mean_folded_singleton_axis_matches_eager(correction):
    class VarMeanSingleton(torch.nn.Module):
        def forward(self, x):
            variance, mean = torch.var_mean(
                x, dim=1, correction=correction
            )
            return variance + mean

    check_against_eager(
        VarMeanSingleton(), torch.randn(2, 1, 3), equal_nan=True
    )


@pytest.mark.parametrize("dtype", [None, torch.float32])
def test_integer_sum_dtype_matches_eager(dtype):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.sum(x, dim=1, dtype=dtype)

    check_against_eager(
        Model(), torch.tensor([[1, 2, 3], [-4, 5, 6]], dtype=torch.int64)
    )


def test_integer_mean_float_dtype_matches_eager():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.mean(x, dim=1, dtype=torch.float32)

    check_against_eager(
        Model(), torch.tensor([[1, 2, 3], [-4, 5, 6]], dtype=torch.int64)
    )


def test_norm_matching_dtype_matches_eager():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.norm(x, p=1.5, dim=1, dtype=torch.float32)

    check_against_eager(Model(), torch.randn(2, 5))


@pytest.mark.parametrize("kind", ["max", "min"])
def test_dim_extrema_values_indices_and_ties_match_eager(kind):
    class DimExtrema(torch.nn.Module):
        def forward(self, x):
            op = torch.max if kind == "max" else torch.min
            values, indices = op(x, dim=-1, keepdim=True)
            return values, indices.to(torch.float32)

    # Repeated extrema and NaNs both require first-index tie breaking.
    x = torch.tensor(
        [[3.0, 3.0, -2.0], [1.0, -4.0, -4.0], [float("nan"), 5.0, float("nan")]]
    )
    check_against_eager(DimExtrema(), x, equal_nan=True)


@pytest.mark.parametrize("kind", ["max", "min"])
def test_dim_extrema_folded_singleton_axis_matches_eager(kind):
    class DimExtremaSingleton(torch.nn.Module):
        def forward(self, x):
            op = torch.max if kind == "max" else torch.min
            values, indices = op(x, dim=1)
            return values, indices.to(torch.float32)

    check_against_eager(DimExtremaSingleton(), torch.randn(2, 1, 3))


@pytest.mark.parametrize("torch_op,alpha", [(torch.add, 3.0), (torch.sub, 4.0)])
def test_add_sub_alpha_matches_eager(torch_op, alpha):
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return torch_op(x, y, alpha=alpha)

    check_against_eager(
        Model(),
        torch.randn(2, 3),
        torch.randn(2, 3),
    )


@pytest.mark.parametrize("torch_op,alpha", [(torch.add, 3.0), (torch.sub, 4.0)])
def test_add_sub_scalar_alpha_matches_eager(torch_op, alpha):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch_op(x, 2.0, alpha=alpha)

    check_against_eager(Model(), torch.randn(2, 3))


@pytest.mark.parametrize("torch_op", [torch.add, torch.sub])
def test_add_sub_scalar_lhs_alpha_matches_eager(torch_op):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch_op(2.0, x, alpha=3.0)

    check_against_eager(Model(), torch.randn(2, 3))


@pytest.mark.parametrize("torch_op", [torch.addcmul, torch.addcdiv])
def test_addc_ops_broadcast_and_value_match_eager(torch_op):
    class Model(torch.nn.Module):
        def forward(self, self_tensor, tensor1, tensor2):
            return torch_op(self_tensor, tensor1, tensor2, value=-0.75)

    check_against_eager(
        Model(),
        torch.randn(2, 1),
        torch.randn(1, 3),
        torch.rand(2, 3) + 0.5,
    )


@pytest.mark.parametrize("torch_op", [torch.addcmul, torch.addcdiv])
def test_addc_ops_zero_value_preserves_ieee_nan(torch_op):
    class Model(torch.nn.Module):
        def forward(self, self_tensor, tensor1, tensor2):
            return torch_op(self_tensor, tensor1, tensor2, value=0.0)

    check_against_eager(
        Model(),
        torch.tensor([1.0, 1.0]),
        torch.tensor([float("inf"), 2.0]),
        torch.tensor([0.0, 3.0]),
        equal_nan=True,
    )


@pytest.mark.parametrize("torch_op", [torch.maximum, torch.minimum])
def test_extrema_propagates_nan_from_either_operand(torch_op):
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return torch_op(x, y)

    check_against_eager(
        Model(),
        torch.tensor([float("nan"), 1.0]),
        torch.tensor([2.0, float("nan")]),
        equal_nan=True,
    )


def test_relu_preserves_nan():
    check_against_eager(
        torch.nn.ReLU(),
        torch.tensor([float("nan"), -1.0, 0.0, 2.0]),
        equal_nan=True,
    )


def test_mish_matches_eager():
    check_against_eager(
        torch.nn.Mish().eval(),
        torch.tensor([-20.0, -1.0, 0.0, 1.0, 20.0, float("nan")]),
        equal_nan=True,
    )


@pytest.mark.parametrize("keepdim", [False, True])
def test_logsumexp_matches_eager(keepdim):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.logsumexp(x, dim=1, keepdim=keepdim)

    check_against_eager(
        Model(),
        torch.tensor([
            [float("-inf"), float("-inf"), float("-inf")],
            [float("inf"), 1.0, -1.0],
            [1000.0, 999.0, -1000.0],
        ]),
    )


def test_torch_min_tensor_overload_matches_eager():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.min(x, torch.tensor(0.5))

    check_against_eager(Model(), torch.tensor([-1.0, 0.5, 2.0]))


def test_rank_zero_tensor_input_broadcast_matches_eager():
    class Model(torch.nn.Module):
        def forward(self, x, scale):
            return torch.minimum(x * scale, scale) - scale

    check_against_eager(
        Model(), torch.tensor([[-2.0, 0.5], [3.0, 4.0]]), torch.tensor(1.5)
    )


def test_hardtanh_matches_boundaries_and_preserves_nan():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.hardtanh(x, min_val=-1.0, max_val=1.0)

    check_against_eager(
        Model(),
        torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0, float("nan")]),
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "min_val,max_val",
    [
        (-1.0, None),
        (None, 1.0),
        (-1.0, 1.0),
        (float("nan"), None),
        (None, float("nan")),
    ],
)
def test_clamp_scalar_bounds_preserve_input_nan(min_val, max_val):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.clamp(x, min=min_val, max=max_val)

    check_against_eager(
        Model(),
        torch.tensor([float("nan"), -2.0, 0.0, 2.0]),
        equal_nan=True,
    )


def test_threshold_matches_reference_and_preserves_nan():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.threshold(x, threshold=0.5, value=-2.0)

    check_against_eager(
        Model(),
        torch.tensor([-1.0, 0.5, 2.0, float("nan")]),
        equal_nan=True,
    )


@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_gelu_matches_eager(approximate):
    class Gelu(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.gelu(x, approximate=approximate)

    check_against_eager(Gelu(), torch.linspace(-3, 3, 24).reshape(2, 3, 4))


@pytest.mark.parametrize(
    "function",
    [
        lambda x: torch.selu(x),
        lambda x: torch.nn.functional.elu(x, alpha=0.5),
        lambda x: torch.nn.functional.hardsigmoid(x),
        lambda x: torch.nn.functional.softplus(x, beta=2.0, threshold=10.0),
    ],
)
def test_additional_activation_matches_eager(function):
    class Activation(torch.nn.Module):
        def forward(self, x):
            return function(x)

    check_against_eager(Activation(), torch.linspace(-4.0, 4.0, 17))


def test_scalar_tensor_output_matches_eager():
    class ScalarLoss(torch.nn.Module):
        def forward(self, x, target):
            return torch.mean((x - target) ** 2)

    check_against_eager(
        ScalarLoss(), torch.randn(3, 5), torch.randn(3, 5)
    )


def test_aten_scalar_tensor_constant_matches_eager():
    class ScalarTensor(torch.nn.Module):
        def forward(self, x):
            return x + torch.ops.aten.scalar_tensor.default(
                float("-inf"), dtype=torch.float32, device=torch.device("cpu")
            )

    check_against_eager(ScalarTensor(), torch.randn(2, 3))


@pytest.mark.parametrize("op", [torch.argmax, torch.argmin])
def test_int64_reduction_output_matches_eager(op):
    class IndexReduction(torch.nn.Module):
        def forward(self, x):
            return op(x, dim=1)

    check_against_eager(
        IndexReduction(), torch.tensor([[3.0, -1.0, 2.0], [0.5, 4.0, 1.0]])
    )


@pytest.mark.parametrize(
    "function",
    [
        lambda x: torch.norm(x, p="fro"),
        lambda x: torch.norm(x, p=2, dim=1, keepdim=True),
    ],
)
def test_norm2_matches_eager(function):
    class Norm(torch.nn.Module):
        def forward(self, x):
            return function(x)

    check_against_eager(Norm(), torch.randn(2, 3, 4))


def test_repeat_matches_eager():
    class Repeat(torch.nn.Module):
        def forward(self, x):
            return x.repeat(2, 1, 3)

    check_against_eager(Repeat(), torch.arange(20.0).reshape(4, 5))


def test_getitem_tensor_index_matches_eager():
    class Index(torch.nn.Module):
        def forward(self, weight, index):
            return weight[index]

    check_against_eager(
        Index(),
        torch.arange(32.0).reshape(8, 4),
        torch.tensor([[0, 3, 7], [2, 1, 5]]),
    )


def test_i64_tensor_scalar_sub_matches_eager():
    class Sub(torch.nn.Module):
        def forward(self, weight, x):
            return weight[x - 1]

    check_against_eager(
        Sub(),
        torch.arange(40.0).reshape(10, 4),
        torch.tensor([[1, 4, 9]], dtype=torch.int64),
    )


def test_diff_with_prepend_matches_eager():
    class Diff(torch.nn.Module):
        def forward(self, x, prepend):
            return torch.diff(x, dim=-1, prepend=prepend)

    check_against_eager(
        Diff(),
        torch.randn(2, 4),
        torch.randn(2, 1),
    )


def test_i64_tensor_scalar_ne_matches_eager():
    class Ne(torch.nn.Module):
        def forward(self, mask, x, y):
            return torch.where(mask != 1, x, y)

    check_against_eager(
        Ne(),
        torch.tensor([[0, 1, 2]], dtype=torch.int64),
        torch.randn(1, 3),
        torch.randn(1, 3),
    )


@pytest.mark.parametrize("comparison", ["eq", "lt", "le", "gt", "ge"])
def test_i64_tensor_scalar_comparison_matches_eager(comparison):
    class Compare(torch.nn.Module):
        def forward(self, values, x, y):
            if comparison == "eq":
                predicate = values == 2
            elif comparison == "lt":
                predicate = values < 2
            elif comparison == "le":
                predicate = values <= 2
            elif comparison == "gt":
                predicate = values > 2
            else:
                predicate = values >= 2
            return torch.where(predicate, x, y)

    check_against_eager(
        Compare(),
        torch.tensor([[0, 1, 2, 3]], dtype=torch.int64),
        torch.randn(1, 4),
        torch.randn(1, 4),
    )


def test_bool_cumsum_consumed_by_embedding_matches_eager():
    class Cumsum(torch.nn.Module):
        def forward(self, weight, mask):
            return weight[torch.cumsum(mask != 1, dim=-1)]

    check_against_eager(
        Cumsum(),
        torch.randn(8, 3),
        torch.tensor([[0, 1, 2, 1]], dtype=torch.int64),
    )


def test_packed_sequence_indices_consumed_by_embedding_matches_eager():
    class PackedSequence(torch.nn.Module):
        def forward(self, weight, position_ids):
            first_dummy = position_ids[:, :1] - 1
            position_diff = torch.diff(
                position_ids, prepend=first_dummy, dim=-1
            )
            packed = (position_diff != 1).cumsum(-1)
            return weight[packed]

    check_against_eager(
        PackedSequence(),
        torch.randn(4, 3),
        torch.tensor([[0, 1, 0, 1, 2, 0]], dtype=torch.int64),
    )


def test_broadcasted_packed_sequence_indexing_matches_eager():
    class PackedGrid(torch.nn.Module):
        def forward(self, weight, position_ids):
            first_dummy = position_ids[:, :1] - 1
            packed = (
                torch.diff(position_ids, prepend=first_dummy, dim=-1) != 1
            ).cumsum(-1)
            batch = torch.arange(position_ids.shape[0])[:, None, None, None]
            query = torch.arange(position_ids.shape[1])[None, None, :, None]
            key = torch.arange(position_ids.shape[1])[None, None, None, :]
            return weight[packed[batch, query]] + weight[packed[batch, key]]

    check_against_eager(
        PackedGrid(),
        torch.randn(4, 3),
        torch.tensor([[0, 1, 0, 1]], dtype=torch.int64),
    )


def test_broadcast_i64_comparison_matches_eager():
    class Compare(torch.nn.Module):
        def forward(self, lhs, rhs, x, y):
            return torch.where(lhs <= rhs, x, y)

    check_against_eager(
        Compare(),
        torch.tensor([[0], [2]], dtype=torch.int64),
        torch.tensor([[1, 3, 2]], dtype=torch.int64),
        torch.randn(2, 3),
        torch.randn(2, 3),
    )


def test_rank0_bool_tensor_broadcast_matches_eager():
    class ScalarMask(torch.nn.Module):
        def forward(self, x):
            mask = x.new_ones((), dtype=torch.bool)
            return torch.where(mask, x, -x)

    check_against_eager(ScalarMask(), torch.randn(2, 3))


def test_singleton_tensor_multiply_matches_eager():
    class MatrixSingletonMultiply(torch.nn.Module):
        def forward(self, matrix, scalar_tensor):
            return matrix * scalar_tensor

    check_against_eager(
        MatrixSingletonMultiply(),
        torch.rand(2, 8),
        torch.tensor([3.14]),
    )


def test_two_tensor_advanced_index_matches_eager():
    class Index2D(torch.nn.Module):
        def forward(self, x, rows, columns):
            return x[rows, columns]

    check_against_eager(
        Index2D(),
        torch.randn(3, 4),
        torch.tensor([[0], [2]], dtype=torch.int64),
        torch.tensor([[0, 3, 1]], dtype=torch.int64),
    )


def test_where_tensor_and_python_scalar_matches_eager():
    class WhereScalar(torch.nn.Module):
        def forward(self, mask, x):
            return torch.where(mask != 0, x, -3.5)

    check_against_eager(
        WhereScalar(),
        torch.tensor([[0, 1, 0]], dtype=torch.int64),
        torch.randn(2, 3),
    )


def test_functional_normalize_matches_eager():
    class Normalize(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.normalize(x, p=2.0, dim=-1, eps=1e-6)

    check_against_eager(Normalize(), torch.randn(2, 4, 8))


def test_rank0_log_matches_eager():
    class RankZeroLog(torch.nn.Module):
        def forward(self, x):
            return torch.log(x)

    check_against_eager(RankZeroLog(), torch.tensor(4.0))


def test_cat_one_dimensional_empty_identity_matches_eager():
    class Model(torch.nn.Module):
        def forward(self, empty, values):
            return torch.cat((empty, values), dim=-2)

    model = Model()
    empty = torch.empty(0)
    values = torch.randn(1, 2, 3, 4)
    with torch.no_grad():
        got = torch.compile(model, backend="mimir", fullgraph=True)(empty, values)
    torch.testing.assert_close(got, model(empty, values))
