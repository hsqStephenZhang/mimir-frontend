"""Converters and target bindings for views, slicing, scans, indexing, and structure projections."""

from __future__ import annotations

import builtins
import operator

import mim
import torch
from torch import fx

from .base import arg_or_kw, wrap_unsupported


def _wrap_cat(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.cat(args[0], dim=arg_or_kw(args, node.kwargs, 1, "dim", 0))

    return convert


def _wrap_stack(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.stack(args[0], dim=arg_or_kw(args, node.kwargs, 1, "dim", 0))

    return convert


def _wrap_t(translator):
    def convert(node: fx.Node):
        return translator.ops.transpose(translator.retrieve_args(node)[0], [1, 0])

    return convert


def _wrap_transpose(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        if len(args) == 3:
            return translator.ops.transpose_int(args[0], args[1], args[2])
        return translator.ops.transpose(args[0], args[1])

    return convert


def _wrap_permute(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        permutation = args[1] if len(args) == 2 else list(args[1:])
        return translator.ops.transpose(args[0], permutation)

    return convert


def _wrap_shape_target(translator, op_func):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        shape = args[1:] if len(args) > 2 else args[1]
        if not isinstance(shape, (list, tuple)):
            shape = [shape]
        return op_func(args[0], shape)

    return convert


def _wrap_flatten(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.flatten(
            args[0],
            start_dim=arg_or_kw(args, node.kwargs, 1, "start_dim", 0),
            end_dim=arg_or_kw(args, node.kwargs, 2, "end_dim", -1),
        )

    return convert


def _wrap_squeeze(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.squeeze(args[0], args[1] if len(args) > 1 else None)

    return convert


def _wrap_unsqueeze(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.unsqueeze(args[0], args[1])

    return convert


def _wrap_repeat(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        repeats = args[1] if len(args) == 2 else args[1:]
        return translator.ops.repeat(args[0], repeats)

    return convert


def _wrap_pad(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.pad(
            args[0],
            args[1],
            mode=arg_or_kw(args, node.kwargs, 2, "mode", "constant"),
            value=arg_or_kw(args, node.kwargs, 3, "value", None),
        )

    return convert


def _wrap_slice(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        dim = args[1] if len(args) > 1 else 0
        start = args[2] if len(args) > 2 else 0
        end = args[3] if len(args) > 3 else None
        step = args[4] if len(args) > 4 else 1
        return translator.ops.slice(args[0], dim, start, end, step)

    return convert


def _wrap_select(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.select(args[0], args[1], args[2])

    return convert


def _wrap_split(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.split(
            args[0],
            args[1],
            dim=arg_or_kw(args, node.kwargs, 2, "dim", 0),
        )

    return convert


def _wrap_flip(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.flip(args[0], arg_or_kw(args, node.kwargs, 1, "dims"))

    return convert


def _wrap_narrow(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.narrow(
            args[0],
            arg_or_kw(args, node.kwargs, 1, "dim"),
            arg_or_kw(args, node.kwargs, 2, "start"),
            arg_or_kw(args, node.kwargs, 3, "length"),
        )

    return convert


def _wrap_roll(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        return translator.ops.roll(
            args[0],
            arg_or_kw(args, kwargs, 1, "shifts", None),
            arg_or_kw(args, kwargs, 2, "dims", None),
        )

    return convert


def _wrap_unfold(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.unfold(args[0], args[1], args[2], args[3])

    return convert


def _wrap_diff(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        return translator.ops.diff(
            args[0],
            n=arg_or_kw(args, kwargs, 1, "n", 1),
            dim=arg_or_kw(args, kwargs, 2, "dim", -1),
            prepend=arg_or_kw(args, kwargs, 3, "prepend", None),
            append=arg_or_kw(args, kwargs, 4, "append", None),
        )

    return convert


def _wrap_cum_scan(translator, op_func):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        kwargs = translator._retrieve_args(node.kwargs)
        return op_func(
            args[0],
            arg_or_kw(args, kwargs, 1, "dim", None),
            dtype=arg_or_kw(args, kwargs, 2, "dtype", None),
        )

    return convert


def _wrap_index_tensor(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        indices = args[1]
        if len(indices) != 1 or indices[0] is None:
            raise NotImplementedError(
                "aten.index.Tensor currently supports a single tensor index"
            )
        return translator.ops.index_tensor(args[0], indices[0])

    return convert


def _wrap_gather(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.gather(args[0], args[2], dim=args[1])

    return convert


def _wrap_scatter(translator, op_func):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return op_func(args[0], args[1], args[2], args[3])

    return convert


def _wrap_embedding(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        padding_idx = args[2] if len(args) > 2 else -1
        scale_grad_by_freq = args[3] if len(args) > 3 else False
        sparse = args[4] if len(args) > 4 else False
        return translator.ops.embedding(
            args[0], args[1], padding_idx, scale_grad_by_freq, sparse
        )

    return convert


def _wrap_functional_embedding(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        padding_idx = arg_or_kw(args, node.kwargs, 2, "padding_idx", -1)
        if padding_idx is None:
            padding_idx = -1
        if arg_or_kw(args, node.kwargs, 3, "max_norm", None) is not None:
            raise NotImplementedError("embedding max_norm is not implemented")
        scale_grad_by_freq = arg_or_kw(
            args, node.kwargs, 5, "scale_grad_by_freq", False
        )
        sparse = arg_or_kw(args, node.kwargs, 6, "sparse", False)
        return translator.ops.embedding(
            args[1], args[0], padding_idx, scale_grad_by_freq, sparse
        )

    return convert


def _wrap_alias(translator):
    def convert(node: fx.Node):
        return translator.retrieve_args(node)[0]

    return convert


def _wrap_assert_tensor_metadata(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        return translator.ops.assert_tensor_metadata(
            args[0],
            size=arg_or_kw(args, node.kwargs, 1, "size", None),
            stride=arg_or_kw(args, node.kwargs, 2, "stride", None),
            dtype=arg_or_kw(args, node.kwargs, 3, "dtype", None),
            device=node.kwargs.get("device"),
            layout=node.kwargs.get("layout"),
        )

    return convert


def _wrap_size(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        dims = translator.ops.shape_of(args[0])
        if len(args) > 1:
            dim = args[1]
            if isinstance(dim, int):
                return dims[dim]
            return dims[dim.get_nat()] if hasattr(dim, "get_nat") else dims[dim]
        return dims

    return convert


def _wrap_getitem(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        obj, index = args[0], args[1]

        # Multi-result Torch operators stay as Python structure until FX
        # `getitem` selects a result. Their computation remains in MimIR.
        if isinstance(obj, (tuple, list)):
            if isinstance(index, int):
                return obj[index]
            raise TypeError(
                f"structured result requires an integer index, got {index!r}"
            )

        ty = obj.type()
        if translator.ops.tensor_type_parts(ty) is not None:
            if (
                isinstance(index, mim.Def)
                and translator.ops.tensor_type_parts(index.type()) is not None
            ):
                return translator.ops.index_tensor(obj, index)
            if isinstance(index, int):
                return translator.ops.select(obj, 0, index)
            if isinstance(index, slice):
                return translator.ops.slice(
                    obj, 0, index.start or 0, index.stop, index.step or 1
                )
            if isinstance(index, (tuple, list)):
                rank = len(translator.ops.shape_of(obj))
                index = list(index)
                consumed = sum(
                    item is not None and item is not Ellipsis for item in index
                )
                if index.count(Ellipsis) > 1:
                    raise IndexError("an index can only have a single ellipsis")
                if Ellipsis in index:
                    ellipsis = index.index(Ellipsis)
                    fill = rank - consumed
                    index[ellipsis : ellipsis + 1] = [slice(None)] * fill
                else:
                    index.extend([slice(None)] * (rank - consumed))

                if (
                    rank == 2
                    and len(index) == 2
                    and all(isinstance(item, mim.Def) for item in index)
                ):
                    return translator.ops.index_2d(obj, index[0], index[1])

                res = obj
                axis = 0
                for idx in index:
                    if idx is None:
                        res = translator.ops.unsqueeze(res, axis)
                        axis += 1
                        continue
                    if isinstance(idx, slice):
                        res = translator.ops.slice(
                            res, axis, idx.start or 0, idx.stop, idx.step or 1
                        )
                        axis += 1
                    elif isinstance(idx, int):
                        res = translator.ops.select(res, axis, idx)
                    else:
                        raise NotImplementedError(
                            f"tensor index component {idx!r} is not implemented"
                        )
                return res

        if isinstance(index, int):
            return obj.proj(obj.num_projs(), index)
        raise TypeError(
            f"Cannot getitem from {obj} (mim_type {type(ty)}) with index {index} (type {type(index)})"
        )

    return convert


def _wrap_getattr(translator):
    def convert(node: fx.Node):
        args = translator.retrieve_args(node)
        attr_name = arg_or_kw(args, node.kwargs, 1, "name", None)
        if attr_name == "shape":
            return translator.ops.shape_of(args[0])
        if attr_name == "T":
            rank = len(translator.ops.shape_of(args[0]))
            return translator.ops.transpose(args[0], list(reversed(range(rank))))
        raise NotImplementedError(f"getattr for {attr_name} is not implemented")

    return convert


def register_view_index(registry, translator) -> None:
    ops = translator.ops

    # Concatenation, permutation & shape views
    registry.bind(_wrap_cat(translator), torch.cat, "aten.cat.default")
    registry.bind(_wrap_stack(translator), torch.stack, "aten.stack.default")
    registry.bind(
        _wrap_permute(translator),
        torch.permute,
        "permute",
        "aten.permute.default",
    )
    registry.bind(_wrap_transpose(translator), "transpose", "aten.transpose.int")
    registry.bind(_wrap_t(translator), "t", "aten.t.default")

    registry.bind(
        _wrap_shape_target(translator, ops.reshape),
        torch.reshape,
        "reshape",
        "view",
        "aten.reshape.default",
        "aten.view.default",
        "aten._unsafe_view.default",
    )
    registry.bind(
        _wrap_shape_target(translator, ops.expand),
        torch.expand_copy,
        "expand",
        "aten.expand.default",
    )
    registry.bind(
        _wrap_flatten(translator),
        torch.flatten,
        "flatten",
        "aten.flatten.using_ints",
    )
    registry.bind(
        _wrap_squeeze(translator),
        torch.squeeze,
        "squeeze",
        "aten.squeeze.dim",
        "aten.squeeze.dims",
    )
    registry.bind(
        _wrap_unsqueeze(translator),
        torch.unsqueeze,
        "unsqueeze",
        "aten.unsqueeze.default",
    )
    registry.bind(_wrap_repeat(translator), "repeat", "aten.repeat.default")
    registry.bind(_wrap_pad(translator), torch.nn.functional.pad, "aten.pad.default")

    # Aliasing & metadata inspection
    registry.bind(
        _wrap_alias(translator),
        "contiguous",
        "aten.contiguous.default",
        "detach",
        "detach_",
        "aten.detach.default",
        "aten.detach_.default",
        "aten.alias.default",
    )
    registry.bind(
        _wrap_assert_tensor_metadata(translator),
        "aten._assert_tensor_metadata.default",
    )
    registry.bind(_wrap_size(translator), "size")

    # Slicing, windowing & scans
    registry.bind(_wrap_slice(translator), "aten.slice.Tensor")
    registry.bind(_wrap_select(translator), "select", "aten.select.int")
    registry.bind(_wrap_split(translator), "split", "aten.split.Tensor")
    registry.bind(_wrap_flip(translator), torch.flip, "flip", "aten.flip.default")
    registry.bind(_wrap_narrow(translator), torch.narrow, "narrow", "aten.narrow.default")
    registry.bind(_wrap_roll(translator), torch.roll, "aten.roll.default")
    registry.bind(_wrap_unfold(translator), "unfold", "aten.unfold.default")

    registry.bind(_wrap_diff(translator), torch.diff, "diff", "aten.diff.default")
    registry.bind(
        _wrap_cum_scan(translator, ops.cumsum),
        torch.cumsum,
        "cumsum",
        "aten.cumsum.default",
    )
    registry.bind(
        _wrap_cum_scan(translator, ops.cumprod),
        torch.cumprod,
        "aten.cumprod.default",
    )

    # Gather, scatter & embeddings
    registry.bind(_wrap_index_tensor(translator), "aten.index.Tensor")
    registry.bind(_wrap_gather(translator), torch.gather, "aten.gather.default")
    registry.bind(
        _wrap_scatter(translator, ops.scatter_src),
        "aten.scatter.src",
        "aten.scatter.default",
    )
    registry.bind(
        _wrap_scatter(translator, ops.scatter_value),
        "aten.scatter.value",
    )
    registry.bind(
        wrap_unsupported("aten.scatter_add"),
        "aten.scatter_add.default",
    )
    registry.bind(_wrap_functional_embedding(translator), torch.nn.functional.embedding)
    registry.bind(_wrap_embedding(translator), "aten.embedding.default")

    # Python structural & tensor indexing operators
    registry.bind(_wrap_getitem(translator), operator.getitem)
    registry.bind(_wrap_getattr(translator), builtins.getattr)
