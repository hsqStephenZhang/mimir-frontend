"""torch.compile numerical parity tests for linalg, conv, pool, norm, loss, and model blocks."""

import os
import subprocess
import sys
from pathlib import Path
import pytest
import torch
from mimir_frontend.backend import mimir_backend
from helpers import REQUIRES_CLANG, check_against_eager

pytestmark = REQUIRES_CLANG


class LinearMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(16, 32)
        self.fc2 = torch.nn.Linear(32, 8)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class SmallConv(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 4, 3)
        self.fc = torch.nn.Linear(4 * 6 * 6, 10)

    def forward(self, x):
        x = torch.relu(self.conv(x))
        x = torch.flatten(x, 1)
        return self.fc(x)


class AddMM(torch.nn.Module):
    def __init__(self, *, beta=1.0, alpha=1.0):
        super().__init__()
        self.beta = beta
        self.alpha = alpha

    def forward(self, self_tensor, mat1, mat2):
        return torch.addmm(
            self_tensor, mat1, mat2, beta=self.beta, alpha=self.alpha
        )


class TinyAttentionFFN(torch.nn.Module):
    """A transformer-style block without LayerNorm, for frontend coverage."""

    def __init__(self, d=8, hidden=16):
        super().__init__()
        self.q = torch.nn.Linear(d, d)
        self.k = torch.nn.Linear(d, d)
        self.v = torch.nn.Linear(d, d)
        self.proj = torch.nn.Linear(d, d)
        self.ff1 = torch.nn.Linear(d, hidden)
        self.ff2 = torch.nn.Linear(hidden, d)

    def forward(self, x):
        q, k, v = self.q(x), self.k(x), self.v(x)
        scores = (q @ k.transpose(-2, -1)) / (x.shape[-1] ** 0.5)
        attention = torch.softmax(scores, dim=-1)
        x = x + self.proj(attention @ v)
        return x + self.ff2(torch.relu(self.ff1(x)))


class TinyTransformerBlock(torch.nn.Module):
    """A complete single-head transformer block with precomputed static width."""

    def __init__(self, d=8, hidden=16):
        super().__init__()
        self.q = torch.nn.Linear(d, d)
        self.k = torch.nn.Linear(d, d)
        self.v = torch.nn.Linear(d, d)
        self.proj = torch.nn.Linear(d, d)
        self.ff1 = torch.nn.Linear(d, hidden)
        self.ff2 = torch.nn.Linear(hidden, d)
        self.norm1 = torch.nn.LayerNorm(d)
        self.norm2 = torch.nn.LayerNorm(d)

    def forward(self, x):
        q, k, v = self.q(x), self.k(x), self.v(x)
        scores = (q @ k.transpose(-2, -1)) / (x.shape[-1] ** 0.5)
        attention = torch.softmax(scores, dim=-1)
        x = self.norm1(x + self.proj(attention @ v))
        return self.norm2(x + self.ff2(torch.relu(self.ff1(x))))


def test_batch_one_matmul_transpose_matches_eager():
    """A batch of one folds out of the physical type, but `transpose(1, 2)` still counts it."""

    class HeadsToSequence(torch.nn.Module):
        def forward(self, q):
            return torch.matmul(q, q.transpose(2, 3)).transpose(1, 2)

    check_against_eager(HeadsToSequence(), torch.randn(1, 4, 5, 4))


def test_linear_mlp_matches_eager():
    check_against_eager(LinearMLP(), torch.randn(4, 16))


def test_cross_entropy_mean_matches_eager():
    class Model(torch.nn.Module):
        def forward(self, logits, target):
            return torch.nn.functional.cross_entropy(logits, target)

    logits = torch.randn(8, 17)
    target = torch.tensor([0, 3, 16, 4, 8, 1, 12, 6], dtype=torch.int64)
    check_against_eager(Model(), logits, target)


@pytest.mark.parametrize(
    ("ceil_mode", "count_include_pad", "divisor_override"),
    [(False, True, None), (True, True, None), (True, False, None), (True, False, 7)],
)
def test_avg_pool2d_parameter_semantics_match_eager(
    ceil_mode, count_include_pad, divisor_override
):
    class AvgPool(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.avg_pool2d.default(
                x,
                [3, 3],
                [2, 2],
                [1, 1],
                ceil_mode,
                count_include_pad,
                divisor_override,
            )

    # The last ceil-mode window extends beyond explicit padding. This
    # distinguishes PyTorch's pool_size from the implementation-only pad.
    check_against_eager(AvgPool(), torch.randn(1, 2, 4, 4))


def test_lighthouse_max_pool1d_matches_eager():
    class MaxPool1d(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.max_pool1d.default(
                x, [8], [1], [4], [3], False
            )

    check_against_eager(MaxPool1d(), torch.randn(2, 3, 32))


def test_lighthouse_avg_pool1d_matches_eager():
    class AvgPool1d(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.avg_pool1d.default(
                x, [8], [1], [4], False, True
            )

    check_against_eager(AvgPool1d(), torch.randn(2, 3, 32))


def test_lighthouse_adaptive_avg_pool1d_matches_eager():
    class AdaptiveAvgPool1d(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.adaptive_avg_pool1d.default(x, [1])

    check_against_eager(AdaptiveAvgPool1d(), torch.randn(2, 16, 9))


def test_lighthouse_adaptive_avg_pool3d_matches_eager():
    class AdaptiveAvgPool3d(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.adaptive_avg_pool3d.default(x, [1, 1, 1])

    check_against_eager(AdaptiveAvgPool3d(), torch.randn(2, 3, 4, 5, 6))


def test_lighthouse_max_pool3d_matches_eager():
    class MaxPool3d(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.max_pool3d.default(
                x, [3, 3, 3], [2, 2, 2], [1, 1, 1], [1, 1, 1], True
            )

    check_against_eager(MaxPool3d(), torch.randn(2, 3, 5, 7, 9))


def test_lighthouse_avg_pool3d_matches_eager():
    class AvgPool3d(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.avg_pool3d.default(
                x, [3, 3, 3], [2, 2, 2], [1, 1, 1], True, False, None
            )

    check_against_eager(AvgPool3d(), torch.randn(2, 3, 5, 7, 9))


@pytest.mark.parametrize("self_shape", [(4,), (1, 4), (2, 1), (2, 4)])
def test_addmm_matches_eager(self_shape):
    check_against_eager(
        AddMM(beta=0.5, alpha=2.0),
        torch.randn(*self_shape),
        torch.randn(2, 3),
        torch.randn(3, 4),
    )


def test_addmm_beta_zero_does_not_propagate_self_nan():
    check_against_eager(
        AddMM(beta=0.0, alpha=1.5),
        torch.full((4,), float("nan")),
        torch.randn(2, 3),
        torch.randn(3, 4),
    )


def test_native_group_norm_tuple_matches_eager():
    class Model(torch.nn.Module):
        def forward(self, x, weight, bias):
            return torch.ops.aten.native_group_norm.default(
                x, weight, bias, 2, 4, 15, 2, 1e-5
            )

    check_against_eager(
        Model(), torch.randn(2, 4, 3, 5), torch.randn(4), torch.randn(4)
    )


@pytest.mark.parametrize("result_index", [0, 1])
def test_max_pool2d_with_indices_results_match_eager(result_index):
    class Model(torch.nn.Module):
        def forward(self, x):
            result = torch.ops.aten.max_pool2d_with_indices.default(
                x, [2, 3], [2, 2], [1, 1], [1, 1], True
            )
            return result[result_index]

    # Repeated extrema exercise PyTorch's first-index tie breaking. Negative
    # infinity also distinguishes real input cells from implicit padding.
    x = torch.tensor(
        [[[[float("-inf"), 4.0, 4.0, 1.0, 2.0],
           [3.0, 4.0, 0.0, 2.0, 2.0],
           [5.0, 1.0, 6.0, 6.0, 0.0],
           [5.0, 3.0, 6.0, 2.0, 1.0]]]]
    )
    check_against_eager(Model(), x)


@pytest.mark.parametrize("shape", [(4, 8), (2, 4, 8)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_linear_rank_and_bias_matches_eager(shape, with_bias):
    check_against_eager(torch.nn.Linear(8, 5, bias=with_bias).eval(), torch.randn(*shape))


def test_conv_matches_eager():
    check_against_eager(SmallConv(), torch.randn(2, 1, 8, 8))


def test_conv1d_matches_eager():
    check_against_eager(
        torch.nn.Conv1d(4, 8, 3, stride=2, padding=1).eval(),
        torch.randn(1, 4, 16),
    )


def test_conv3d_matches_eager():
    check_against_eager(
        torch.nn.Conv3d(
            4, 8, (3, 2, 3), stride=2, padding=(1, 0, 1), groups=2
        ).eval(),
        torch.randn(2, 4, 7, 8, 9),
    )


def test_conv_transpose2d_matches_eager():
    check_against_eager(
        torch.nn.ConvTranspose2d(
            4,
            6,
            (3, 2),
            stride=(2, 3),
            padding=(1, 0),
            output_padding=(1, 2),
            dilation=(1, 2),
            groups=2,
        ).eval(),
        torch.randn(2, 4, 3, 4),
    )


def test_conv_transpose1d_matches_eager():
    check_against_eager(
        torch.nn.ConvTranspose1d(
            4,
            6,
            3,
            stride=2,
            padding=1,
            output_padding=1,
            dilation=2,
            groups=2,
        ).eval(),
        torch.randn(2, 4, 5),
    )


def test_conv_transpose3d_unit_stride_matches_eager():
    check_against_eager(
        torch.nn.ConvTranspose3d(
            4,
            6,
            (3, 2, 4),
            padding=(1, 0, 1),
            dilation=(1, 2, 1),
            groups=2,
        ).eval(),
        torch.randn(2, 4, 3, 4, 5),
    )


def test_conv_transpose3d_strided_grouped_matches_eager():
    check_against_eager(
        torch.nn.ConvTranspose3d(
            4,
            6,
            (3, 2, 3),
            stride=(2, 2, 2),
            padding=(1, 0, 1),
            output_padding=(1, 1, 1),
            groups=2,
        ).eval(),
        torch.randn(2, 4, 3, 4, 5),
    )


def test_batch_norm_residual_block_matches_eager():
    class ResidualBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(4, 4, 3, padding=1, bias=False)
            self.bn1 = torch.nn.BatchNorm2d(4)
            self.conv2 = torch.nn.Conv2d(4, 4, 3, padding=1, bias=False)
            self.bn2 = torch.nn.BatchNorm2d(4)

        def forward(self, x):
            identity = x
            x = torch.relu(self.bn1(self.conv1(x)))
            x = self.bn2(self.conv2(x))
            x += identity
            return torch.relu(x)

    check_against_eager(
        ResidualBlock().eval(),
        torch.randn(1, 4, 8, 8),
    )


def test_batch_norm_without_affine_matches_eager():
    check_against_eager(
        torch.nn.BatchNorm2d(4, affine=False).eval(),
        torch.randn(1, 4, 4, 4),
    )


@pytest.mark.slow
def test_torchvision_resnet18_matches_eager():
    torchvision = pytest.importorskip("torchvision")
    model = torchvision.models.resnet18(weights=None).eval()
    # A smaller static image exercises the complete architecture while
    # keeping the loop-based reference lowering suitable for a test run.
    check_against_eager(model, torch.randn(1, 3, 32, 32))


@pytest.mark.slow
@pytest.mark.parametrize(
    "constructor_name",
    ["squeezenet1_1", "densenet_slim", "mobilenet_v2"],
)
def test_torchvision_additional_classifiers_match_eager(constructor_name):
    torchvision = pytest.importorskip("torchvision")
    if constructor_name == "densenet_slim":
        # Preserve all DenseNet transitions and multi-input DenseBlock cats
        # without making this correctness test a 120-convolution stress test.
        model = torchvision.models.densenet.DenseNet(
            growth_rate=8,
            block_config=(2, 2, 2, 2),
            num_init_features=16,
            bn_size=2,
            num_classes=10,
        ).eval()
    else:
        model = getattr(torchvision.models, constructor_name)(weights=None).eval()
    check_against_eager(model, torch.randn(1, 3, 32, 32))


def test_transformer_attention_ffn_matches_eager():
    check_against_eager(TinyAttentionFFN(), torch.randn(4, 8))


def test_transformer_block_matches_eager():
    check_against_eager(TinyTransformerBlock().eval(), torch.randn(2, 4, 8))


def test_rank4_matmul_matches_eager():
    class Rank4Matmul(torch.nn.Module):
        def forward(self, lhs, rhs):
            return lhs @ rhs

    check_against_eager(
        Rank4Matmul(),
        torch.randn(2, 3, 4, 5),
        torch.randn(2, 3, 5, 6),
    )


def test_tensor_matrix_matmul_matches_eager():
    class TensorMatrixMatmul(torch.nn.Module):
        def forward(self, lhs, rhs):
            return lhs @ rhs

    check_against_eager(
        TensorMatrixMatmul(),
        torch.randn(2, 3, 5),
        torch.randn(5, 7),
    )


def test_bmm_matches_eager():
    class BatchedMatmul(torch.nn.Module):
        def forward(self, lhs, rhs):
            return torch.bmm(lhs, rhs)

    check_against_eager(
        BatchedMatmul(),
        torch.randn(2, 3, 4),
        torch.randn(2, 4, 5),
    )


@pytest.mark.parametrize(
    "lhs_shape,rhs_shape",
    [
        ((5,), (5, 7)),
        ((3, 5), (5,)),
        ((2, 3, 5), (5,)),
        ((5,), (2, 5, 7)),
        ((3, 5, 7), (2, 3, 7, 11)),
    ],
)
def test_matmul_rank_dispatch_matches_eager(lhs_shape, rhs_shape):
    class MatmulRankDispatch(torch.nn.Module):
        def forward(self, lhs, rhs):
            return lhs @ rhs

    check_against_eager(
        MatmulRankDispatch(), torch.randn(lhs_shape), torch.randn(rhs_shape)
    )


def test_layer_norm_matches_eager():
    check_against_eager(torch.nn.LayerNorm(8).eval(), torch.randn(4, 8))


def test_native_layer_norm_three_results_match_eager():
    class NativeLayerNorm(torch.nn.Module):
        def forward(self, x, weight, bias):
            return torch.native_layer_norm(x, (8,), weight, bias, 1e-5)

    check_against_eager(
        NativeLayerNorm(), torch.randn(4, 8), torch.randn(8), torch.randn(8)
    )


def test_group_norm_matches_eager():
    check_against_eager(
        torch.nn.GroupNorm(2, 4).eval(), torch.randn(2, 4, 3, 5)
    )


def test_instance_norm_matches_eager():
    check_against_eager(
        torch.nn.InstanceNorm2d(4).eval(), torch.randn(2, 4, 3, 5)
    )


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_smooth_l1_mean_matches_eager(beta):
    class SmoothL1(torch.nn.Module):
        def forward(self, x, target):
            return torch.nn.functional.smooth_l1_loss(x, target, beta=beta)

    check_against_eager(SmoothL1(), torch.randn(3, 5), torch.randn(3, 5))


@pytest.mark.parametrize("reduction", ["sum", "mean", "batchmean"])
@pytest.mark.parametrize("log_target", [False, True])
def test_kl_div_reduced_matches_eager(reduction, log_target):
    class KLDiv(torch.nn.Module):
        def forward(self, input, target):
            return torch.nn.functional.kl_div(
                input, target, reduction=reduction, log_target=log_target
            )

    input = torch.log_softmax(torch.randn(2, 5), dim=1)
    target = torch.log_softmax(torch.randn(2, 5), dim=1)
    if not log_target:
        target = target.exp()
    check_against_eager(KLDiv(), input, target)


@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize("swap", [False, True])
def test_triplet_margin_reduced_matches_eager(reduction, swap):
    class TripletMargin(torch.nn.Module):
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

    check_against_eager(
        TripletMargin(),
        torch.randn(3, 5),
        torch.randn(3, 5),
        torch.randn(3, 5),
    )


@pytest.mark.parametrize("reduction", ["none", "sum"])
def test_smooth_l1_broadcast_reductions_match_eager(reduction):
    class Model(torch.nn.Module):
        def forward(self, x, target):
            return torch.nn.functional.smooth_l1_loss(
                x, target, reduction=reduction, beta=0.25
            )

    check_against_eager(Model(), torch.randn(3, 5), torch.randn(1, 5))


def test_kl_div_none_matches_eager():
    class Model(torch.nn.Module):
        def forward(self, x, target):
            return torch.nn.functional.kl_div(
                x, target, reduction="none", log_target=True
            )

    check_against_eager(Model(), torch.randn(3, 5), torch.randn(3, 5))


def test_triplet_margin_rank1_none_matches_eager():
    class Model(torch.nn.Module):
        def forward(self, anchor, positive, negative):
            return torch.nn.functional.triplet_margin_loss(
                anchor, positive, negative, margin=0.5, p=1.5,
                eps=1e-6, swap=True, reduction="none",
            )

    check_against_eager(Model(), *(torch.randn(7) for _ in range(3)))


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_triplet_margin_rank3_matches_eager(reduction):
    class Model(torch.nn.Module):
        def forward(self, anchor, positive, negative):
            return torch.nn.functional.triplet_margin_loss(
                anchor, positive, negative, margin=0.75, p=1.5,
                eps=1e-6, swap=True, reduction=reduction,
            )

    check_against_eager(
        Model(), *(torch.randn(2, 3, 5) for _ in range(3))
    )


@pytest.mark.parametrize("p", [0.0, -1.0])
def test_triplet_margin_nonpositive_p_matches_eager(p):
    class Model(torch.nn.Module):
        def forward(self, anchor, positive, negative):
            return torch.nn.functional.triplet_margin_loss(
                anchor, positive, negative, margin=0.5, p=p,
                eps=1e-6, swap=False, reduction="mean",
            )

    check_against_eager(
        Model(),
        torch.randn(3, 5),
        torch.randn(3, 5),
        torch.randn(3, 5),
    )


def test_cross_entropy_rank4_weight_ignore_smoothing_matches_eager():
    class Model(torch.nn.Module):
        def forward(self, logits, target, weight):
            return torch.nn.functional.cross_entropy(
                logits, target, weight, reduction="none",
                ignore_index=4, label_smoothing=0.1,
            )

    target = torch.randint(0, 5, (2, 3, 4), dtype=torch.int64)
    target[0, 0, 0] = 4
    check_against_eager(Model(), torch.randn(2, 5, 3, 4), target, torch.rand(5))


def test_cross_entropy_probability_target_matches_eager():
    class Model(torch.nn.Module):
        def forward(self, logits, target, weight):
            return torch.nn.functional.cross_entropy(
                logits, target, weight, reduction="sum", label_smoothing=0.2
            )

    logits = torch.randn(2, 5, 3, 4)
    target = torch.softmax(torch.randn_like(logits), dim=1)
    check_against_eager(Model(), logits, target, torch.rand(5))


def test_cross_entropy_all_ignored_mean_matches_eager():
    class Model(torch.nn.Module):
        def forward(self, logits, target):
            return torch.nn.functional.cross_entropy(
                logits, target, reduction="mean", ignore_index=-100
            )

    target = torch.full((3,), -100, dtype=torch.int64)
    check_against_eager(Model(), torch.randn(3, 4), target, equal_nan=True)


def test_cross_entropy_probability_negative_ignore_index_matches_eager():
    class Model(torch.nn.Module):
        def forward(self, logits, target):
            return torch.nn.functional.cross_entropy(
                logits, target, ignore_index=-2
            )

    logits = torch.randn(2, 4)
    target = torch.softmax(torch.randn_like(logits), dim=1)
    check_against_eager(Model(), logits, target)


def test_cross_entropy_empty_probability_classes_matches_eager():
    class Model(torch.nn.Module):
        def forward(self, logits, target):
            return torch.nn.functional.cross_entropy(
                logits, target, reduction="mean"
            )

    logits = torch.empty(2, 0)
    target = torch.empty(2, 0)
    assert torch.isnan(Model()(logits, target))
    with pytest.raises(
        torch._dynamo.exc.BackendCompilerFailed,
        match="cross_entropy input must have rank >= 1",
    ):
        torch.compile(Model(), backend=mimir_backend)(logits, target)


def test_cross_entropy_out_of_range_reaches_compiled_runtime(tmp_path):
    code = """
import torch
from mimir_frontend.backend import mimir_backend

class Model(torch.nn.Module):
    def forward(self, logits, target):
        return torch.nn.functional.cross_entropy(logits, target)

logits = torch.randn(2, 3)
target = torch.tensor([0, 3], dtype=torch.int64)
with torch.no_grad():
    torch.compile(Model(), backend=mimir_backend)(logits, target)
"""
    env = os.environ.copy()
    env["MIMIR_CACHE_DIR"] = str(tmp_path / "mimir-jit-cache")
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        text=True,
        capture_output=True,
    )

    assert result.returncode != 0
    output = result.stdout + result.stderr
    assert "cross_entropy target out of range" in output


def test_adaptive_pool_nondivisible_unbatched_matches_eager():
    class Model(torch.nn.Module):
        def forward(self, x1, x2, x3):
            return (
                torch.nn.functional.adaptive_avg_pool1d(x1, 3),
                torch.nn.functional.adaptive_avg_pool2d(x2, (3, 4)),
                torch.nn.functional.adaptive_avg_pool3d(x3, (None, 2, 4)),
            )

    check_against_eager(
        Model(), torch.randn(2, 5), torch.randn(2, 5, 7),
        torch.randn(2, 5, 4, 7)
    )


def test_batch_norm_training_without_running_stats_matches_eager():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.batch_norm(
                x, None, None, training=True, momentum=0.25, eps=1e-5
            )

    check_against_eager(Model(), torch.randn(2, 3, 4, 5))


def test_native_batch_norm_training_three_results_match_eager():
    class Model(torch.nn.Module):
        def forward(self, x, weight, bias):
            return torch.ops.aten.native_batch_norm.default(
                x, weight, bias, None, None, True, 0.1, 1e-5
            )

    check_against_eager(
        Model(), torch.randn(2, 3, 4, 5), torch.randn(3), torch.randn(3)
    )


def test_functional_native_batch_norm_updates_match_eager():
    class Model(torch.nn.Module):
        def forward(self, x, weight, bias, running_mean, running_var):
            return torch.ops.aten._native_batch_norm_legit_functional.default(
                x, weight, bias, running_mean, running_var,
                True, 0.25, 1e-5,
            )

    check_against_eager(
        Model(), torch.randn(2, 3, 4, 5), torch.randn(3), torch.randn(3),
        torch.randn(3), torch.rand(3) + 1,
    )


def test_embedding_with_i64_indices_matches_eager():
    check_against_eager(
        torch.nn.Embedding(32, 16).eval(),
        torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64),
    )


def test_embedding_out_of_range_reaches_compiled_runtime(tmp_path):
    code = """
import torch
from mimir_frontend.backend import mimir_backend

model = torch.nn.Embedding(4, 3).eval()
indices = torch.tensor([[0, 4]], dtype=torch.int64)
with torch.no_grad():
    torch.compile(model, backend=mimir_backend)(indices)
"""
    env = os.environ.copy()
    env["MIMIR_CACHE_DIR"] = str(tmp_path / "mimir-jit-cache")
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        text=True,
        capture_output=True,
    )

    assert result.returncode != 0
    output = result.stdout + result.stderr
    assert "embedding index out of range" in output
    assert "IndexError: index out of range in self" not in output
