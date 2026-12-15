"""Converters and target bindings for linear algebra, convolutions, pooling, norms, losses, and RNNs."""

from __future__ import annotations

import operator

import torch
from torch import fx

from .base import arg_or_kw, wrap_binary


def _wrap_addmm(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        self_tensor, mat1, mat2 = args[:3]
        return translator.ops.addmm(
            self_tensor,
            mat1,
            mat2,
            beta=arg_or_kw(args, node.kwargs, 3, "beta", 1),
            alpha=arg_or_kw(args, node.kwargs, 4, "alpha", 1),
        )

    return convert


def _wrap_einsum(translator):
    """Map statically recognizable tensor-matrix contractions to `matmul`."""

    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        equation = args[0]
        operands = args[1:]
        if len(operands) == 1 and isinstance(operands[0], (list, tuple)):
            operands = operands[0]
        if not isinstance(equation, str) or len(operands) != 2:
            raise NotImplementedError(
                "einsum currently requires a static equation and two operands"
            )

        equation = "".join(equation.split())
        if "->" not in equation:
            raise NotImplementedError(
                "einsum currently requires an explicit output equation"
            )
        inputs, output = equation.split("->", 1)
        labels = inputs.split(",")
        if len(labels) != 2:
            raise NotImplementedError("einsum currently supports two operands")
        lhs_labels, rhs_labels = labels
        is_tensor_matrix = (
            lhs_labels
            and len(rhs_labels) == 2
            and len(set(lhs_labels)) == len(lhs_labels)
            and len(set(rhs_labels)) == 2
            and lhs_labels[-1] == rhs_labels[0]
            and rhs_labels[0] not in lhs_labels[:-1]
            and rhs_labels[1] not in lhs_labels[:-1]
            and output == lhs_labels[:-1] + rhs_labels[1]
        )
        if not is_tensor_matrix:
            raise NotImplementedError(
                f"einsum equation {equation!r} is not a tensor-matrix contraction"
            )
        return translator.ops.matmul(operands[0], operands[1])

    return convert


def _wrap_linear(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        return translator.ops.linear(
            arg_or_kw(args, kwargs, 0, "input"),
            arg_or_kw(args, kwargs, 1, "weight"),
            bias=arg_or_kw(args, kwargs, 2, "bias", None),
        )

    return convert


def _wrap_triangular(translator, op_func):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return op_func(args[0], diagonal=arg_or_kw(args, node.kwargs, 1, "diagonal", 0))

    return convert


def _wrap_recurrent(translator, kind: str, *, relu: bool = False):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        if len(args) != 9:
            raise NotImplementedError(
                f"{kind} currently supports the standard 9-argument input overload"
            )
        return translator.ops.recurrent(kind, *args, relu=relu)

    return convert


def _wrap_convolution(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        bias = args[2] if len(args) > 2 else None
        stride = arg_or_kw(args, node.kwargs, 3, "stride", 1)
        padding = arg_or_kw(args, node.kwargs, 4, "padding", 0)
        dilation = arg_or_kw(args, node.kwargs, 5, "dilation", 1)
        transposed = arg_or_kw(args, node.kwargs, 6, "transposed", False)
        output_padding = arg_or_kw(args, node.kwargs, 7, "output_padding", 0)
        groups = arg_or_kw(args, node.kwargs, 8, "groups", 1)
        if not transposed and output_padding not in (
            0,
            [0],
            (0,),
            [0, 0],
            (0, 0),
            [0, 0, 0],
            (0, 0, 0),
        ):
            raise NotImplementedError("aten.convolution with output_padding is not implemented")
        return translator.ops.convolution(
            args[0],
            args[1],
            bias=bias,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            transposed=transposed,
            output_padding=output_padding,
        )

    return convert


def _wrap_standard_conv(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.convolution(
            args[0],
            args[1],
            bias=arg_or_kw(args, node.kwargs, 2, "bias", None),
            stride=arg_or_kw(args, node.kwargs, 3, "stride", 1),
            padding=arg_or_kw(args, node.kwargs, 4, "padding", 0),
            dilation=arg_or_kw(args, node.kwargs, 5, "dilation", 1),
            groups=arg_or_kw(args, node.kwargs, 6, "groups", 1),
        )

    return convert


def _wrap_conv_transpose(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.convolution(
            args[0],
            args[1],
            bias=arg_or_kw(args, node.kwargs, 2, "bias", None),
            stride=arg_or_kw(args, node.kwargs, 3, "stride", 1),
            padding=arg_or_kw(args, node.kwargs, 4, "padding", 0),
            output_padding=arg_or_kw(args, node.kwargs, 5, "output_padding", 0),
            groups=arg_or_kw(args, node.kwargs, 6, "groups", 1),
            dilation=arg_or_kw(args, node.kwargs, 7, "dilation", 1),
            transposed=True,
        )

    return convert


def _wrap_max_pool(translator, op_func, *, return_indices: bool | None = None):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = dict(
            stride=arg_or_kw(args, node.kwargs, 2, "stride", None),
            padding=arg_or_kw(args, node.kwargs, 3, "padding", 0),
            dilation=arg_or_kw(args, node.kwargs, 4, "dilation", 1),
            ceil_mode=arg_or_kw(args, node.kwargs, 5, "ceil_mode", False),
        )
        if return_indices is not None:
            kwargs["return_indices"] = return_indices
        return op_func(
            args[0],
            arg_or_kw(args, node.kwargs, 1, "kernel_size", None),
            **kwargs,
        )

    return convert


def _wrap_avg_pool(translator, op_func, *, has_divisor_override: bool = True):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = dict(
            stride=arg_or_kw(args, node.kwargs, 2, "stride", None),
            padding=arg_or_kw(args, node.kwargs, 3, "padding", 0),
            ceil_mode=arg_or_kw(args, node.kwargs, 4, "ceil_mode", False),
            count_include_pad=arg_or_kw(args, node.kwargs, 5, "count_include_pad", True),
        )
        if has_divisor_override:
            kwargs["divisor_override"] = arg_or_kw(
                args, node.kwargs, 6, "divisor_override", None
            )
        return op_func(
            args[0],
            arg_or_kw(args, node.kwargs, 1, "kernel_size", None),
            **kwargs,
        )

    return convert


def _wrap_adaptive_avg_pool(translator, op_func):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return op_func(args[0], arg_or_kw(args, node.kwargs, 1, "output_size", None))

    return convert


def _wrap_layer_norm(translator, *, native: bool):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        result = translator.ops.native_layer_norm(
            args[0],
            args[1],
            arg_or_kw(args, node.kwargs, 2, "weight", None),
            arg_or_kw(args, node.kwargs, 3, "bias", None),
            arg_or_kw(args, node.kwargs, 4, "eps", 1e-5),
        )
        return result if native else result.proj(3, 0)

    return convert


def _wrap_group_norm(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        return translator.ops.group_norm(
            args[0],
            arg_or_kw(args, kwargs, 1, "num_groups"),
            arg_or_kw(args, kwargs, 2, "weight", None),
            arg_or_kw(args, kwargs, 3, "bias", None),
            arg_or_kw(args, kwargs, 4, "eps", 1e-5),
        )

    return convert


def _wrap_native_group_norm(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        return translator.ops.native_group_norm(
            args[0],
            arg_or_kw(args, kwargs, 1, "weight", None),
            arg_or_kw(args, kwargs, 2, "bias", None),
            arg_or_kw(args, kwargs, 3, "N"),
            arg_or_kw(args, kwargs, 4, "C"),
            arg_or_kw(args, kwargs, 5, "HxW"),
            arg_or_kw(args, kwargs, 6, "group"),
            arg_or_kw(args, kwargs, 7, "eps", 1e-5),
        )

    return convert


def _wrap_instance_norm(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        running_mean = arg_or_kw(args, kwargs, 1, "running_mean", None)
        running_var = arg_or_kw(args, kwargs, 2, "running_var", None)
        weight = arg_or_kw(args, kwargs, 3, "weight", None)
        bias = arg_or_kw(args, kwargs, 4, "bias", None)
        use_input_stats = arg_or_kw(args, kwargs, 5, "use_input_stats", True)
        eps = arg_or_kw(args, kwargs, 7, "eps", 1e-5)
        if not use_input_stats or running_mean is not None or running_var is not None:
            raise NotImplementedError(
                "instance_norm currently requires input statistics"
            )
        channels = translator.ops.shape_of(args[0])[1]
        return translator.ops.group_norm(args[0], channels, weight, bias, eps)

    return convert


def _wrap_functional_batch_norm(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        return translator.ops.batch_norm(
            args[0],
            arg_or_kw(args, kwargs, 1, "running_mean", None),
            arg_or_kw(args, kwargs, 2, "running_var", None),
            arg_or_kw(args, kwargs, 3, "weight", None),
            arg_or_kw(args, kwargs, 4, "bias", None),
            arg_or_kw(args, kwargs, 5, "training", False),
            arg_or_kw(args, kwargs, 6, "momentum", 0.1),
            arg_or_kw(args, kwargs, 7, "eps", 1e-5),
            True,
        )

    return convert


def _wrap_aten_batch_norm(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        return translator.ops.batch_norm(
            args[0],
            arg_or_kw(args, kwargs, 3, "running_mean", None),
            arg_or_kw(args, kwargs, 4, "running_var", None),
            arg_or_kw(args, kwargs, 1, "weight", None),
            arg_or_kw(args, kwargs, 2, "bias", None),
            arg_or_kw(args, kwargs, 5, "training", False),
            arg_or_kw(args, kwargs, 6, "momentum", 0.1),
            arg_or_kw(args, kwargs, 7, "eps", 1e-5),
            arg_or_kw(args, kwargs, 8, "cudnn_enabled", True),
        )

    return convert


def _wrap_native_batch_norm(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        return translator.ops.native_batch_norm(
            arg_or_kw(args, kwargs, 0, "input", None),
            arg_or_kw(args, kwargs, 3, "running_mean", None),
            arg_or_kw(args, kwargs, 4, "running_var", None),
            arg_or_kw(args, kwargs, 1, "weight", None),
            arg_or_kw(args, kwargs, 2, "bias", None),
            arg_or_kw(args, kwargs, 5, "training", False),
            arg_or_kw(args, kwargs, 6, "momentum", 0.1),
            arg_or_kw(args, kwargs, 7, "eps", 1e-5),
        )

    return convert


def _wrap_native_batch_norm_functional(translator):
    def convert(node: fx.Node):
        return translator.ops.native_batch_norm_functional(*translator.retrieve_args(node))

    return convert


def _wrap_smooth_l1_loss(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        return translator.ops.smooth_l1_loss(
            args[0],
            args[1],
            arg_or_kw(args, kwargs, 2, "reduction", "mean"),
            arg_or_kw(args, kwargs, 3, "beta", 1.0),
        )

    return convert


def _wrap_cross_entropy(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        size_average = arg_or_kw(args, kwargs, 3, "size_average", None)
        reduce = arg_or_kw(args, kwargs, 5, "reduce", None)
        if size_average is not None or reduce is not None:
            raise NotImplementedError(
                "legacy cross_entropy size_average/reduce options are not implemented"
            )
        return translator.ops.cross_entropy_loss(
            args[0],
            args[1],
            arg_or_kw(args, kwargs, 2, "weight", None),
            arg_or_kw(args, kwargs, 6, "reduction", "mean"),
            arg_or_kw(args, kwargs, 4, "ignore_index", -100),
            arg_or_kw(args, kwargs, 7, "label_smoothing", 0.0),
        )

    return convert


def _wrap_kl_div(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        size_average = arg_or_kw(args, kwargs, 2, "size_average", None)
        reduce = arg_or_kw(args, kwargs, 3, "reduce", None)
        if size_average is not None or reduce is not None:
            raise NotImplementedError(
                "legacy kl_div size_average/reduce options are not implemented"
            )
        return translator.ops.kl_div(
            args[0],
            args[1],
            arg_or_kw(args, kwargs, 4, "reduction", "mean"),
            arg_or_kw(args, kwargs, 5, "log_target", False),
        )

    return convert


def _wrap_triplet_margin_loss(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        size_average = arg_or_kw(args, kwargs, 7, "size_average", None)
        reduce = arg_or_kw(args, kwargs, 8, "reduce", None)
        if size_average is not None or reduce is not None:
            raise NotImplementedError(
                "legacy triplet size_average/reduce options are not implemented"
            )
        return translator.ops.triplet_margin_loss(
            args[0],
            args[1],
            args[2],
            margin=arg_or_kw(args, kwargs, 3, "margin", 1.0),
            p=arg_or_kw(args, kwargs, 4, "p", 2.0),
            eps=arg_or_kw(args, kwargs, 5, "eps", 1e-6),
            swap=arg_or_kw(args, kwargs, 6, "swap", False),
            reduction=arg_or_kw(args, kwargs, 9, "reduction", "mean"),
        )

    return convert


def _wrap_dropout(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        p = arg_or_kw(args, node.kwargs, 1, "p", 0.5)
        training = arg_or_kw(args, node.kwargs, 2, "training", True)
        if p == 0 or training is False:
            return args[0]
        raise NotImplementedError("dropout is only supported for p=0 or training=False")

    return convert


def register_nn(registry, translator) -> None:
    ops = translator.ops

    # Linear algebra
    registry.bind(wrap_binary(translator, ops.mm), torch.mm, "aten.mm.default")
    registry.bind(wrap_binary(translator, ops.bmm), torch.bmm, "aten.bmm.default")
    registry.bind(
        wrap_binary(translator, ops.matmul),
        torch.matmul,
        operator.matmul,
        "aten.matmul.default",
    )
    registry.bind(_wrap_einsum(translator), torch.einsum)
    registry.bind(_wrap_addmm(translator), torch.addmm, "aten.addmm.default")
    c_linear = (
        torch._C._nn.linear
        if hasattr(torch, "_C") and hasattr(torch._C, "_nn") and hasattr(torch._C._nn, "linear")
        else None
    )
    registry.bind(
        _wrap_linear(translator),
        c_linear,
        "torch._C._nn.linear",
        "aten.linear.default",
    )
    registry.bind(_wrap_triangular(translator, ops.triu), torch.triu, "aten.triu.default")
    registry.bind(_wrap_triangular(translator, ops.tril), torch.tril, "aten.tril.default")

    # Recurrent modules
    for name, relu in (("rnn_tanh", False), ("rnn_relu", True)):
        registry.bind(
            _wrap_recurrent(translator, "rnn", relu=relu),
            getattr(torch, name, None),
            name,
            f"aten.{name}.input",
        )
    for kind in ("gru", "lstm"):
        registry.bind(
            _wrap_recurrent(translator, kind),
            getattr(torch, kind, None),
            kind,
            f"aten.{kind}.input",
        )

    # Convolutions
    registry.bind(_wrap_convolution(translator), torch.convolution, "aten.convolution.default")
    std_conv = _wrap_standard_conv(translator)
    for name in ("conv1d", "conv2d", "conv3d"):
        registry.bind(
            std_conv,
            getattr(torch, name, None),
            getattr(torch.nn.functional, name, None),
            f"aten.{name}.default",
            name,
        )
    trans_conv = _wrap_conv_transpose(translator)
    for name in ("conv_transpose1d", "conv_transpose2d", "conv_transpose3d"):
        registry.bind(
            trans_conv,
            getattr(torch, name, None),
            getattr(torch.nn.functional, name, None),
            name,
        )

    # Pooling
    registry.bind(
        _wrap_max_pool(translator, ops.max_pool1d),
        torch.nn.functional.max_pool1d,
        "aten.max_pool1d.default",
    )
    registry.bind(
        _wrap_max_pool(translator, ops.max_pool2d, return_indices=False),
        torch.nn.functional.max_pool2d,
        "aten.max_pool2d.default",
    )
    registry.bind(
        _wrap_max_pool(translator, ops.max_pool2d, return_indices=True),
        "aten.max_pool2d_with_indices.default",
    )
    registry.bind(
        _wrap_max_pool(translator, ops.max_pool3d),
        torch.nn.functional.max_pool3d,
        "aten.max_pool3d.default",
    )

    registry.bind(
        _wrap_avg_pool(translator, ops.avg_pool1d, has_divisor_override=False),
        torch.nn.functional.avg_pool1d,
        "aten.avg_pool1d.default",
    )
    registry.bind(
        _wrap_avg_pool(translator, ops.avg_pool2d),
        torch.nn.functional.avg_pool2d,
        "aten.avg_pool2d.default",
    )
    registry.bind(
        _wrap_avg_pool(translator, ops.avg_pool3d),
        torch.nn.functional.avg_pool3d,
        "aten.avg_pool3d.default",
    )

    registry.bind(
        _wrap_adaptive_avg_pool(translator, ops.adaptive_avg_pool1d),
        torch.nn.functional.adaptive_avg_pool1d,
        "aten.adaptive_avg_pool1d.default",
    )
    registry.bind(
        _wrap_adaptive_avg_pool(translator, ops.adaptive_avg_pool2d),
        torch.nn.functional.adaptive_avg_pool2d,
        "aten.adaptive_avg_pool2d.default",
        "adaptive_avg_pool2d",
    )
    registry.bind(
        _wrap_adaptive_avg_pool(translator, ops.adaptive_avg_pool3d),
        torch.nn.functional.adaptive_avg_pool3d,
        "aten.adaptive_avg_pool3d.default",
    )

    # Normalization, losses & dropout
    registry.bind(
        _wrap_layer_norm(translator, native=False),
        torch.nn.functional.layer_norm,
    )
    registry.bind(
        _wrap_layer_norm(translator, native=True),
        torch.native_layer_norm,
        "aten.native_layer_norm.default",
    )
    registry.bind(
        _wrap_native_group_norm(translator),
        torch.ops.aten.native_group_norm.default,
        "aten.native_group_norm.default",
    )
    registry.bind(_wrap_group_norm(translator), torch.nn.functional.group_norm)
    registry.bind(_wrap_instance_norm(translator), torch.nn.functional.instance_norm)
    registry.bind(
        _wrap_functional_batch_norm(translator),
        torch.nn.functional.batch_norm,
        "batch_norm",
    )
    registry.bind(_wrap_aten_batch_norm(translator), "aten.batch_norm.default")
    registry.bind(
        _wrap_native_batch_norm(translator),
        torch.ops.aten.native_batch_norm.default,
        "aten.native_batch_norm.default",
    )
    registry.bind(
        _wrap_native_batch_norm_functional(translator),
        torch.ops.aten._native_batch_norm_legit_functional.default,
        "aten._native_batch_norm_legit_functional.default",
    )

    registry.bind(_wrap_smooth_l1_loss(translator), torch.nn.functional.smooth_l1_loss)
    registry.bind(
        _wrap_cross_entropy(translator),
        torch.nn.functional.cross_entropy,
        "aten.cross_entropy_loss.default",
    )
    registry.bind(_wrap_kl_div(translator), torch.nn.functional.kl_div)
    registry.bind(_wrap_triplet_margin_loss(translator), torch.nn.functional.triplet_margin_loss)

    registry.bind(
        _wrap_dropout(translator),
        torch.nn.functional.dropout,
        "aten.dropout.default",
        "dropout",
    )
