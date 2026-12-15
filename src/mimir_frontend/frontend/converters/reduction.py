"""Converters and target bindings for statistical, norm, extrema, and softmax reductions."""

from __future__ import annotations

import torch
from torch import fx

from .base import arg_or_kw


def _wrap_reduction(translator, op_func, *, default: bool = False):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        input_def = args[0]
        if default:
            dim, keepdim = None, False
            dtype = arg_or_kw(args, kwargs, 1, "dtype", None)
        else:
            dim = arg_or_kw(args, kwargs, 1, "dim", None)
            keepdim = arg_or_kw(args, kwargs, 2, "keepdim", False)
            dtype = arg_or_kw(args, kwargs, 3, "dtype", None)
        if op_func in (translator.ops.sum, translator.ops.mean):
            return op_func(input_def, dim=dim, keepdim=keepdim, dtype=dtype)
        return op_func(input_def, dim=dim, keepdim=keepdim)

    return convert


def _wrap_norm(translator, *, linalg: bool = False):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        p_name = "ord" if linalg else "p"
        default = 2 if linalg else "fro"
        return translator.ops.norm(
            args[0],
            p=arg_or_kw(args, kwargs, 1, p_name, default),
            dim=arg_or_kw(args, kwargs, 2, "dim", None),
            keepdim=arg_or_kw(args, kwargs, 3, "keepdim", False),
            dtype=arg_or_kw(args, kwargs, 4, "dtype", None),
        )

    return convert


def _wrap_normalize(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        if arg_or_kw(args, kwargs, 4, "out", None) is not None:
            raise NotImplementedError("functional.normalize out= is unsupported")
        return translator.ops.normalize(
            args[0],
            p=arg_or_kw(args, kwargs, 1, "p", 2.0),
            dim=arg_or_kw(args, kwargs, 2, "dim", 1),
            eps=arg_or_kw(args, kwargs, 3, "eps", 1e-12),
        )

    return convert


def _wrap_max(translator, kind: str):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        if kind == "min" and len(args) > 1 and not isinstance(args[1], int):
            return translator.ops.minimum(args[0], args[1])
        if len(args) > 1 or "dim" in node.kwargs:
            dim = arg_or_kw(args, node.kwargs, 1, "dim")
            keepdim = arg_or_kw(args, node.kwargs, 2, "keepdim", False)
            return translator.ops.dim_extrema(args[0], dim, keepdim=keepdim, kind=kind)
        if kind == "min":
            raise NotImplementedError("torch.min without dim is not implemented")
        return translator.ops.amax(args[0], dim=None, keepdim=False)

    return convert


def _wrap_arg_extrema(translator, kind: str):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        dim = arg_or_kw(args, node.kwargs, 1, "dim", None)
        keepdim = arg_or_kw(args, node.kwargs, 2, "keepdim", False)
        if dim is None:
            raise NotImplementedError("argmax/argmin without dim is not implemented")
        _, indices = translator.ops.dim_extrema(args[0], dim, keepdim=keepdim, kind=kind)
        return indices

    return convert


def _wrap_bool_reduction(translator, *, reduce_all: bool):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        return translator.ops.bool_reduce_dims(
            args[0],
            arg_or_kw(args, kwargs, 1, "dim", None),
            keepdim=arg_or_kw(args, kwargs, 2, "keepdim", False),
            reduce_all=reduce_all,
        )

    return convert


def _wrap_var_mean_correction(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        return translator.ops.var_mean(
            args[0],
            dim=arg_or_kw(args, kwargs, 1, "dim", None),
            keepdim=kwargs.get("keepdim", False),
            correction=kwargs.get("correction", 1),
        )

    return convert


def _wrap_var_mean_unbiased(translator, *, has_dim: bool):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        if has_dim:
            dim = args[1] if len(args) > 1 else None
            unbiased = args[2] if len(args) > 2 else True
            keepdim = args[3] if len(args) > 3 else False
        else:
            dim = None
            unbiased = args[1] if len(args) > 1 else True
            keepdim = False
        return translator.ops.var_mean(
            args[0],
            dim=dim,
            keepdim=keepdim,
            correction=1 if unbiased else 0,
        )

    return convert


def _wrap_softmax(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        dim = arg_or_kw(args, node.kwargs, 1, "dim", -1)
        half_to_float = arg_or_kw(args, node.kwargs, 2, "half_to_float", False)
        if half_to_float is not False:
            raise NotImplementedError("softmax half_to_float=true is not implemented")
        return translator.ops.softmax(args[0], dim=dim)

    return convert


def _wrap_softmax_int(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        dim = arg_or_kw(args, node.kwargs, 1, "dim", -1)
        dtype = arg_or_kw(args, node.kwargs, 2, "dtype", None)
        if dtype not in (None, torch.float32, torch.float):
            raise NotImplementedError(
                f"aten.softmax.int with dtype {dtype} is not implemented"
            )
        return translator.ops.softmax(args[0], dim=dim)

    return convert


def _wrap_log_softmax(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        dim = arg_or_kw(args, node.kwargs, 1, "dim", -1)
        dtype = arg_or_kw(args, node.kwargs, 2, "dtype", None)
        if dtype not in (None, torch.float32, torch.float):
            raise NotImplementedError(
                f"log_softmax with dtype {dtype} is not implemented"
            )
        return translator.ops.log_softmax(args[0], dim=dim)

    return convert


def register_reduction(registry, translator) -> None:
    ops = translator.ops

    registry.bind(
        _wrap_reduction(translator, ops.sum),
        torch.sum,
        "sum",
        "aten.sum.dim_IntList",
    )
    registry.bind(_wrap_reduction(translator, ops.sum, default=True), "aten.sum.default")

    registry.bind(_wrap_reduction(translator, ops.amax), torch.amax, "aten.amax.default")
    registry.bind(_wrap_max(translator, "max"), torch.max, "aten.max.default", "aten.max.dim")
    registry.bind(_wrap_max(translator, "min"), torch.min, "aten.min.default", "aten.min.dim")
    registry.bind(
        _wrap_arg_extrema(translator, "max"),
        torch.argmax,
        "argmax",
        "aten.argmax.default",
    )
    registry.bind(
        _wrap_arg_extrema(translator, "min"),
        torch.argmin,
        "argmin",
        "aten.argmin.default",
    )

    registry.bind(
        _wrap_reduction(translator, ops.mean),
        torch.mean,
        "mean",
        "aten.mean.dim",
    )
    registry.bind(_wrap_reduction(translator, ops.mean, default=True), "aten.mean.default")
    registry.bind(
        _wrap_reduction(translator, ops.logsumexp),
        torch.logsumexp,
        "aten.logsumexp.default",
    )

    registry.bind(_wrap_norm(translator), torch.norm, "norm", "aten.norm.ScalarOpt_dim")
    registry.bind(
        _wrap_norm(translator, linalg=True),
        torch.linalg.vector_norm,
        "aten.linalg_vector_norm.default",
    )
    registry.bind(
        _wrap_normalize(translator),
        torch.nn.functional.normalize,
        "aten.normalize.default",
    )

    registry.bind(_wrap_bool_reduction(translator, reduce_all=True), "aten.all.dim")
    registry.bind(_wrap_bool_reduction(translator, reduce_all=False), "aten.any.dim")

    registry.bind(
        _wrap_var_mean_correction(translator),
        torch.var_mean,
        "aten.var_mean.correction",
    )
    registry.bind(
        _wrap_var_mean_unbiased(translator, has_dim=False),
        "aten.var_mean.default",
    )
    registry.bind(
        _wrap_var_mean_unbiased(translator, has_dim=True),
        "aten.var_mean.dim",
    )

    registry.bind(_wrap_softmax(translator), torch.softmax, "aten._softmax.default")
    registry.bind(
        _wrap_softmax_int(translator),
        torch.nn.functional.softmax,
        "aten.softmax.int",
    )
    registry.bind(
        _wrap_log_softmax(translator),
        torch.log_softmax,
        torch.nn.functional.log_softmax,
        "aten._log_softmax.default",
        "aten.log_softmax.int",
    )
