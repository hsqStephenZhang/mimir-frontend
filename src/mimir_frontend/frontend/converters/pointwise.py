"""Converters and target bindings for pointwise arithmetic, activations, casts, and selection."""

from __future__ import annotations

import operator

import torch
from torch import fx

from .base import arg_or_kw, wrap_binary, wrap_unary


def _wrap_alpha_binary(translator, op_func):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        alpha = arg_or_kw(args, node.kwargs, 2, "alpha", 1)
        return op_func(args[0], args[1], alpha=alpha)

    return convert


def _wrap_clamp(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        return translator.ops.clamp(
            args[0],
            min_val=arg_or_kw(args, kwargs, 1, "min", None),
            max_val=arg_or_kw(args, kwargs, 2, "max", None),
        )

    return convert


def _wrap_hardtanh(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.hardtanh(
            args[0],
            min_val=arg_or_kw(args, node.kwargs, 1, "min_val", -1.0),
            max_val=arg_or_kw(args, node.kwargs, 2, "max_val", 1.0),
        )

    return convert


def _wrap_threshold(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        if arg_or_kw(args, node.kwargs, 3, "inplace", False):
            raise NotImplementedError("in-place threshold is not supported")
        return translator.ops.threshold(args[0], args[1], args[2])

    return convert


def _wrap_addc(translator, op_func):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        value = arg_or_kw(args, node.kwargs, 3, "value", 1)
        return op_func(args[0], args[1], args[2], value=value)

    return convert


def _wrap_gelu(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        approximate = arg_or_kw(args, node.kwargs, 1, "approximate", "none")
        return translator.ops.gelu(args[0], approximate=approximate)

    return convert


def _wrap_activation_inplace(translator, op_func):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        if arg_or_kw(args, node.kwargs, 1, "inplace", False):
            raise NotImplementedError("in-place activation is not supported")
        return op_func(args[0])

    return convert


def _wrap_elu(translator, *, aten: bool = False):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        alpha = arg_or_kw(args, node.kwargs, 1, "alpha", 1.0)
        if aten:
            scale = arg_or_kw(args, node.kwargs, 2, "scale", 1.0)
            input_scale = arg_or_kw(args, node.kwargs, 3, "input_scale", 1.0)
        else:
            if arg_or_kw(args, node.kwargs, 2, "inplace", False):
                raise NotImplementedError("in-place elu is not supported")
            scale = 1.0
            input_scale = 1.0
        return translator.ops.elu(
            args[0], alpha=alpha, scale=scale, input_scale=input_scale
        )

    return convert


def _wrap_softplus(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        beta = arg_or_kw(args, node.kwargs, 1, "beta", 1.0)
        threshold = arg_or_kw(args, node.kwargs, 2, "threshold", 20.0)
        return translator.ops.softplus(args[0], beta=beta, threshold=threshold)

    return convert


def _wrap_leaky_relu(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        negative_slope = arg_or_kw(args, node.kwargs, 1, "negative_slope", 0.01)
        if arg_or_kw(args, node.kwargs, 2, "inplace", False):
            raise NotImplementedError("in-place leaky_relu is not supported")
        return translator.ops.leaky_relu(args[0], negative_slope=negative_slope)

    return convert


def _wrap_convert_element_type(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        dtype = arg_or_kw(args, node.kwargs, 1, "dtype", None)
        return translator.ops.convert_element_type(args[0], dtype)

    return convert


def _wrap_fma(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.fma(args[0], args[1], args[2])

    return convert


def _wrap_to_dtype(translator, dtype):
    def convert(node: fx.Node):
        return translator.ops.convert_element_type(translator.retrieve_args(node)[0], dtype)

    return convert


def _wrap_to(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        x = args[0]
        dtype = node.kwargs.get("dtype")
        device = node.kwargs.get("device")
        for arg in args[1:]:
            if isinstance(arg, torch.dtype):
                dtype = arg
            elif isinstance(arg, (torch.device, str)):
                device = torch.device(arg)
        if device is not None and torch.device(device).type != "cpu":
            raise NotImplementedError("to(device) currently supports CPU only")
        if dtype is None:
            return x
        if (
            dtype in (torch.float32, torch.float)
            and translator.ops._tensor_element_type(x) == translator.ops.F32
        ):
            return x
        if (
            dtype in (torch.int64, torch.long)
            and translator.ops._tensor_element_type(x) == translator.ops.I64
        ):
            return x
        return translator.ops.convert_element_type(x, dtype)

    return convert


def _wrap_where(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.where(args[0], args[1], args[2])

    return convert


def _wrap_masked_fill_scalar(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.masked_fill_scalar(args[0], args[1], args[2])

    return convert


def register_pointwise(registry, translator) -> None:
    ops = translator.ops

    # Binary arithmetic with keyword-only `alpha` support (`add`, `sub`)
    for torch_op, py_op, aten_names, func in (
        (torch.add, operator.add, ("aten.add.default", "aten.add.Tensor", "aten.add.Scalar"), ops.add),
        (torch.sub, operator.sub, ("aten.sub.default", "aten.sub.Tensor", "aten.sub.Scalar"), ops.sub),
    ):
        registry.bind(
            _wrap_alpha_binary(translator, func),
            torch_op,
            torch_op.__name__,
            py_op,
            *aten_names,
        )

    registry.bind(wrap_binary(translator, ops.add), operator.iadd, "aten.add_.Tensor")

    # Standard binary arithmetic, comparisons, and bitwise operators
    binary_specs = (
        (torch.mul, operator.mul, ("aten.mul.default", "aten.mul.Tensor", "aten.mul.Scalar"), ops.mul),
        (torch.div, operator.truediv, ("aten.div.default", "aten.div.Tensor", "aten.div.Scalar"), ops.div),
        (torch.pow, operator.pow, ("aten.pow.default", "aten.pow.Tensor_Tensor", "aten.pow.Tensor_Scalar"), ops.pow),
        (torch.maximum, None, ("aten.maximum.default",), ops.maximum),
        (torch.minimum, None, ("aten.minimum.default",), ops.minimum),
        (torch.eq, operator.eq, ("aten.eq.default", "aten.eq.Tensor", "aten.eq.Scalar"), ops.eq),
        (torch.ne, operator.ne, ("aten.ne.default", "aten.ne.Tensor", "aten.ne.Scalar"), ops.ne),
        (torch.lt, operator.lt, ("aten.lt.default", "aten.lt.Tensor", "aten.lt.Scalar"), ops.lt),
        (torch.le, operator.le, ("aten.le.default", "aten.le.Tensor", "aten.le.Scalar"), ops.le),
        (torch.gt, operator.gt, ("aten.gt.default", "aten.gt.Tensor", "aten.gt.Scalar"), ops.gt),
        (torch.ge, operator.ge, ("aten.ge.default", "aten.ge.Tensor", "aten.ge.Scalar"), ops.ge),
        (torch.clamp_max, None, ("aten.clamp_max.default",), ops.clamp_max),
        (torch.clamp_min, None, ("aten.clamp_min.default",), ops.clamp_min),
        (torch.bitwise_and, operator.and_, ("aten.bitwise_and.default", "aten.bitwise_and.Tensor"), ops.bitwise_and),
    )
    for torch_op, py_op, aten_names, func in binary_specs:
        registry.bind(
            wrap_binary(translator, func),
            torch_op,
            getattr(torch_op, "__name__", None),
            py_op,
            *aten_names,
        )

    registry.bind(wrap_binary(translator, ops.eq), "__eq__")
    registry.bind(wrap_binary(translator, ops.mul), torch.multiply)
    registry.bind(wrap_binary(translator, ops.nat_floordiv), operator.floordiv)

    # Clamping, thresholding, and ternary fused arithmetic
    registry.bind(
        _wrap_clamp(translator),
        torch.clamp,
        "aten.clamp.default",
        "aten.clamp.Tensor",
    )
    registry.bind(
        _wrap_hardtanh(translator),
        torch.nn.functional.hardtanh,
        "aten.hardtanh.default",
    )
    registry.bind(
        _wrap_threshold(translator),
        torch.threshold,
        torch.nn.functional.threshold,
        getattr(torch.nn.functional, "_threshold", None),
        "aten.threshold.default",
        "threshold",
    )
    for torch_op, name, func in (
        (torch.addcmul, "addcmul", ops.addcmul),
        (torch.addcdiv, "addcdiv", ops.addcdiv),
    ):
        registry.bind(_wrap_addc(translator, func), torch_op, name, f"aten.{name}.default")

    # Unary math & activations
    unary_specs = (
        (torch.relu, "aten.relu.default", ops.relu),
        (torch.nn.functional.relu, "relu", ops.relu),
        (torch.exp, "aten.exp.default", ops.exp),
        (torch.log, "aten.log.default", ops.log),
        (torch.tanh, "aten.tanh.default", ops.tanh),
        (torch.sqrt, "aten.sqrt.default", ops.sqrt),
        (torch.sin, "aten.sin.default", ops.sin),
        (torch.cos, "aten.cos.default", ops.cos),
        (torch.abs, "aten.abs.default", ops.abs),
        (torch.neg, "aten.neg.default", ops.neg),
        (torch.sigmoid, "aten.sigmoid.default", ops.sigmoid),
        (torch.nn.functional.silu, "aten.silu.default", ops.silu),
        (torch.reciprocal, "aten.reciprocal.default", ops.reciprocal),
        (torch.rsqrt, "aten.rsqrt.default", ops.rsqrt),
        (torch.logical_not, "aten.logical_not.default", ops.logical_not),
    )
    for torch_op, aten_name, func in unary_specs:
        registry.bind(
            wrap_unary(translator, func),
            torch_op,
            getattr(torch_op, "__name__", None),
            aten_name,
        )
    registry.bind(wrap_unary(translator, ops.neg), operator.neg)
    registry.bind(wrap_unary(translator, ops.relu), "aten.relu_.default")

    registry.bind(
        _wrap_leaky_relu(translator),
        torch.nn.functional.leaky_relu,
        "leaky_relu",
        "aten.leaky_relu.default",
    )
    registry.bind(
        _wrap_gelu(translator),
        torch.nn.functional.gelu,
        "gelu",
        "aten.gelu.default",
    )
    registry.bind(
        _wrap_activation_inplace(translator, ops.selu),
        torch.selu,
        torch.nn.functional.selu,
        "selu",
        "aten.selu.default",
    )
    registry.bind(_wrap_elu(translator), torch.nn.functional.elu, "elu")
    registry.bind(_wrap_elu(translator, aten=True), "aten.elu.default")
    registry.bind(
        _wrap_activation_inplace(translator, ops.hardsigmoid),
        torch.nn.functional.hardsigmoid,
        "hardsigmoid",
        "aten.hardsigmoid.default",
    )
    registry.bind(
        _wrap_softplus(translator),
        torch.nn.functional.softplus,
        "softplus",
        "aten.softplus.default",
    )
    registry.bind(
        _wrap_activation_inplace(translator, ops.mish),
        torch.nn.functional.mish,
        "mish",
        "aten.mish.default",
    )

    # Element-type casts, copies, and conditional selection
    prims_convert = (
        torch.ops.prims.convert_element_type.default
        if hasattr(torch.ops, "prims") and hasattr(torch.ops.prims, "convert_element_type")
        else None
    )
    registry.bind(
        _wrap_convert_element_type(translator),
        prims_convert,
        "prims.convert_element_type.default",
        "aten.convert_element_type.default",
    )
    registry.bind(_wrap_fma(translator), "prims.fma.default")
    registry.bind(_wrap_to_dtype(translator, torch.float32), "float")
    registry.bind(
        _wrap_to(translator),
        "to",
        "aten.to.dtype",
        "aten.to.dtype_layout",
    )
    registry.bind(_wrap_where(translator), torch.where, "aten.where.self")
    registry.bind(
        _wrap_masked_fill_scalar(translator),
        "masked_fill",
        "aten.masked_fill.Scalar",
    )
    registry.bind(
        wrap_unary(translator, ops.clone),
        torch.clone,
        "clone",
        "aten.clone.default",
        "aten.lift_fresh_copy.default",
    )
    registry.bind(wrap_binary(translator, ops.copy), "aten.copy.default")

    if hasattr(torch._C, "_log_api_usage_once"):
        registry.bind(lambda node: translator.world.lit_tt(), torch._C._log_api_usage_once)
