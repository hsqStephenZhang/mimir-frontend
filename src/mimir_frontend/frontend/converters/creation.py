"""Converters and target bindings for tensor creation and fill operations."""

from __future__ import annotations

import torch
from torch import fx

from .base import arg_or_kw


def _wrap_full(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        fill_value = arg_or_kw(args, node.kwargs, 1, "fill_value", None)
        dtype = arg_or_kw(args, node.kwargs, 2, "dtype", None)
        return translator.ops.full(args[0], fill_value, dtype=dtype)

    return convert


def _wrap_scalar_tensor(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        return translator.ops.scalar_tensor(args[0], **kwargs)

    return convert


def _wrap_zeros_like(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        reference = args[0]
        elem_type = translator.ops._tensor_element_type(reference)
        inferred_dtype = {
            translator.ops.F32: torch.float32,
            translator.ops.I64: torch.int64,
            translator.ops.Bool: torch.bool,
        }.get(elem_type)
        dtype = kwargs.get("dtype") or inferred_dtype
        if dtype != inferred_dtype:
            raise NotImplementedError("zeros_like dtype conversion is not implemented")
        if kwargs.get("requires_grad", False):
            raise NotImplementedError("zeros_like requires_grad=True is not implemented")
        return translator.ops.zeros_like(reference, dtype)

    return convert


def _wrap_tensor_constant(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        value = args[0]
        if isinstance(value, (list, tuple)):
            raise NotImplementedError("torch.tensor currently supports scalar constants")
        device = kwargs.get("device")
        if device is not None and torch.device(device).type != "cpu":
            raise NotImplementedError("torch.tensor currently supports CPU tensors")
        return translator.ops.full([], value, dtype=kwargs.get("dtype"))

    return convert


def _wrap_constant_fill(translator, fill_value: int, operator_name: str):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        shape = args[0] if len(args) == 1 else tuple(args)
        device = node.kwargs.get("device")
        layout = node.kwargs.get("layout")
        pin_memory = node.kwargs.get("pin_memory")
        requires_grad = node.kwargs.get("requires_grad", False)
        if device is not None and torch.device(device).type != "cpu":
            raise NotImplementedError(
                f"{operator_name} currently supports CPU tensors only"
            )
        if layout not in (None, torch.strided):
            raise NotImplementedError(
                f"{operator_name} currently supports strided layout only"
            )
        if pin_memory not in (None, False):
            raise NotImplementedError(
                f"{operator_name} pin_memory=True is not implemented"
            )
        if requires_grad:
            raise NotImplementedError(
                f"{operator_name} requires_grad=True is not implemented"
            )
        return translator.ops.full(
            shape,
            fill_value,
            dtype=node.kwargs.get("dtype"),
        )

    return convert


def _wrap_new_fill(translator, fill_value: int):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        reference = args[0]
        shape = args[1] if len(args) == 2 else args[1:]
        dtype = kwargs.get("dtype")
        if dtype is None:
            elem_type = translator.ops._tensor_element_type(reference)
            dtype = {
                translator.ops.F32: torch.float32,
                translator.ops.I64: torch.int64,
                translator.ops.Bool: torch.bool,
            }.get(elem_type)
        if dtype is None:
            raise NotImplementedError("new_ones/new_zeros cannot infer dtype")
        return translator.ops.full(shape, fill_value, dtype=dtype)

    return convert


def _wrap_empty_strided(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.empty_strided(
            args[0],
            args[1],
            dtype=node.kwargs.get("dtype"),
            layout=node.kwargs.get("layout"),
            device=node.kwargs.get("device"),
            pin_memory=node.kwargs.get("pin_memory"),
        )

    return convert


def _wrap_fill_scalar(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.fill_scalar(args[0], args[1])

    return convert


def _wrap_arange(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        if len(args) == 1:
            start, end, step = 0, args[0], 1
        else:
            start, end = args[:2]
            step = args[2] if len(args) > 2 else 1
        return translator.ops.arange(
            start,
            end,
            step,
            dtype=node.kwargs.get("dtype"),
            layout=node.kwargs.get("layout"),
            device=node.kwargs.get("device"),
            pin_memory=node.kwargs.get("pin_memory"),
        )

    return convert


def register_creation(registry, translator) -> None:
    registry.bind(_wrap_full(translator), torch.full, "aten.full.default")
    registry.bind(_wrap_tensor_constant(translator), torch.tensor)
    registry.bind(_wrap_scalar_tensor(translator), "aten.scalar_tensor.default")
    registry.bind(
        _wrap_zeros_like(translator),
        torch.zeros_like,
        "aten.zeros_like.default",
    )
    registry.bind(
        _wrap_constant_fill(translator, 0, "zeros"),
        torch.zeros,
        "aten.zeros.default",
    )
    registry.bind(
        _wrap_constant_fill(translator, 1, "ones"),
        torch.ones,
        "aten.ones.default",
    )
    registry.bind(_wrap_new_fill(translator, 1), "new_ones", "aten.new_ones.default")
    registry.bind(_wrap_new_fill(translator, 0), "new_zeros", "aten.new_zeros.default")
    registry.bind(_wrap_empty_strided(translator), "aten.empty_strided.default")
    registry.bind(_wrap_fill_scalar(translator), "aten.fill.Scalar")
    registry.bind(
        _wrap_arange(translator),
        torch.arange,
        "aten.arange.default",
        "aten.arange.start",
        "aten.arange.start_step",
    )
