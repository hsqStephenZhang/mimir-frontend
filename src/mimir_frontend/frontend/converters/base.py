"""Shared argument-extraction and wrapper utilities for FX node converters."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torch import fx

_MISSING = object()


def arg_or_kw(
    args: list[Any],
    kwargs: dict[str, Any],
    index: int,
    name: str,
    default: Any = _MISSING,
) -> Any:
    """Return positional argument `index` if present, else `kwargs[name]`, else `default`."""
    if len(args) > index:
        return args[index]
    if default is _MISSING:
        return kwargs[name]
    return kwargs.get(name, default)


def wrap_unary(translator, op_func: Callable) -> Callable[[fx.Node], object]:
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return op_func(args[0])

    return convert


def wrap_binary(translator, op_func: Callable) -> Callable[[fx.Node], object]:
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return op_func(args[0], args[1])

    return convert


def wrap_unsupported(name: str) -> Callable[[fx.Node], object]:
    def convert(node: fx.Node):
        raise NotImplementedError(f"{name} is not implemented")

    return convert
