"""Logical shape algebra, symbolic extents (`SymInt`), and `ShapeEnv`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mim
import torch
from torch import fx

from .types import lit_nat, tensor_type

Shape = Sequence[int | str | None]


def placeholder_value(node: fx.Node):
    """Return the fake value Dynamo (`example_value`) or AOT (`val`) recorded on a placeholder."""
    return node.meta.get("example_value", node.meta.get("val"))


def is_sym_placeholder(node: fx.Node) -> bool:
    return node.op == "placeholder" and isinstance(placeholder_value(node), torch.SymInt)


def symbol_dim(dim) -> int | str:
    """Convert a static extent to `int` and a plain `SymInt` symbol `s0` to its name."""
    if isinstance(dim, torch.SymInt):
        if dim.node.expr.is_Integer:
            return int(dim.node.expr)
        if not dim.node.expr.is_Symbol:
            raise NotImplementedError(
                f"mimir backend supports plain symbolic extents only, got `{dim}`"
            )
        return str(dim)
    return int(dim)


def symbol_names(sym_inputs: Sequence[str], shapes: Sequence[Shape]) -> list[str]:
    """Order leading `Nat` parameters: explicit `SymInt` placeholders, then first-seen shape symbols."""
    names = list(sym_inputs)
    for shape in shapes:
        for dim in shape:
            if isinstance(dim, str) and not dim.isdecimal() and dim not in names:
                names.append(dim)
    return names


def shape_from_meta_value(value) -> tuple[int | str, ...]:
    if not hasattr(value, "shape"):
        raise TypeError(f"meta['val'] does not have shape: {type(value)}")
    return tuple(symbol_dim(dim) for dim in value.shape)


class ShapeEnv:
    """Registry mapping symbolic dimension names to canonical MimIR `Nat` defs."""

    def __init__(self, world: mim.World):
        self.world = world
        self._symbol_defs: dict[str, mim.Def] = {}
        self.symbol_names: list[str] = []

    def _register_symbol(self, name: str) -> str:
        if name not in self._symbol_defs:
            self.symbol_names.append(name)
            self._symbol_defs[name] = self.world.mut_con(self.world.type_nat()).var()
        return name

    def normalize_dim(self, dim) -> int | str:
        if isinstance(dim, int):
            return dim
        if dim is None:
            return self._register_symbol(f"n{len(self.symbol_names)}")
        text = str(dim)
        if text.isdecimal():
            return int(text)
        return self._register_symbol(text)

    def normalize_shape(self, shape: Shape) -> tuple[int | str, ...]:
        return tuple(self.normalize_dim(dim) for dim in shape)

    def symbol_def(self, name: str) -> mim.Def:
        return self._symbol_defs[self._register_symbol(name)]


def shape_to_mimir_dims(
    world: mim.World,
    shape: Shape,
    *,
    shape_env: ShapeEnv | None = None,
    symbolic: bool = False,
) -> list[mim.Def]:
    dims: list[mim.Def] = []
    for dim in shape:
        if isinstance(dim, int):
            dims.append(lit_nat(world, dim))
        elif isinstance(dim, str):
            if dim.isdecimal():
                dims.append(lit_nat(world, int(dim)))
            elif symbolic:
                if shape_env is None:
                    raise ValueError("shape_env is required when symbolic=True")
                dims.append(shape_env.symbol_def(dim))
            else:
                dims.append(world.top(world.type_nat()))
        else:
            dims.append(world.top(world.type_nat()))
    return dims


def tensor_type_from_shape(
    world: mim.World,
    elem_type: mim.Def,
    shape: Shape,
    *,
    shape_env: ShapeEnv | None = None,
    symbolic: bool = False,
) -> mim.Def:
    dims = shape_to_mimir_dims(world, shape, shape_env=shape_env, symbolic=symbolic)
    # A zero-extent tensor has no storage and crosses the native boundary as Unit.
    if any(isinstance(dim, mim.Lit) and dim.get_nat() == 0 for dim in dims):
        return world.sigma([])
    return tensor_type(world, dims, elem_type)


@dataclass(frozen=True)
class ReduceShapeSpec:
    reduce_dims: list[int]
    kept_dims: list[int]
    output_dims: list[mim.Def]
    loop_dims: list[mim.Def]
    input_projections: list[int]


class ShapeRules:
    """Canonical PyTorch logical shape propagation rules."""

    def __init__(self, world: mim.World):
        self.world = world

    def _dim_literal_value(self, dim: mim.Def) -> int | None:
        if isinstance(dim, mim.Lit) and hasattr(dim, "get_nat"):
            return dim.get_nat()
        return None

    def _is_dim_one(self, dim: mim.Def) -> bool:
        return self._dim_literal_value(dim) == 1

    def _same_dim(self, lhs: mim.Def, rhs: mim.Def) -> bool:
        lhs_value = self._dim_literal_value(lhs)
        rhs_value = self._dim_literal_value(rhs)
        if lhs_value is not None and rhs_value is not None:
            return lhs_value == rhs_value
        return lhs == rhs

    def same_shape(self, lhs: list[mim.Def], rhs: list[mim.Def]) -> bool:
        return len(lhs) == len(rhs) and all(
            self._same_dim(d1, d2) for d1, d2 in zip(lhs, rhs)
        )

    def broadcast_dim(self, lhs_dim: mim.Def, rhs_dim: mim.Def) -> mim.Def:
        """Binary dimension broadcasting rule (`d1 == d2` or singleton `1 -> other`)."""
        if self._same_dim(lhs_dim, rhs_dim):
            return lhs_dim
        if self._is_dim_one(lhs_dim):
            return rhs_dim
        if self._is_dim_one(rhs_dim):
            return lhs_dim

        lhs_value = self._dim_literal_value(lhs_dim)
        rhs_value = self._dim_literal_value(rhs_dim)
        if lhs_value is not None and rhs_value is not None:
            raise NotImplementedError(
                f"broadcast incompatible dimensions: {lhs_value} vs {rhs_value}"
            )

        # Conservatively pick lhs for symbolic dims that may match at runtime.
        return lhs_dim

    def broadcast_shape(self, s1: list[mim.Def], s2: list[mim.Def]) -> list[mim.Def]:
        """Standard PyTorch trailing-axis broadcast shape for two operands."""
        one = lit_nat(self.world, 1)
        out_reversed = []
        for offset in range(1, max(len(s1), len(s2)) + 1):
            d1 = s1[-offset] if offset <= len(s1) else one
            d2 = s2[-offset] if offset <= len(s2) else one
            out_reversed.append(self.broadcast_dim(d1, d2))
        return list(reversed(out_reversed))

    def matmul_shape(self, s1: list[mim.Def], s2: list[mim.Def]) -> list[mim.Def]:
        """`torch.matmul` result shape; 1-D operands leave no contracted axis behind."""
        if len(s1) == 1 and len(s2) == 1:
            return []
        if len(s1) == 1:
            return s2[:-2] + s2[-1:]
        if len(s2) == 1:
            return s1[:-1]
        return self.broadcast_shape(s1[:-2], s2[:-2]) + [s1[-2], s2[-1]]

    def normalize_reduce_dims(self, dim, rank: int) -> list[int]:
        if dim is None:
            dims = list(range(rank))
        elif isinstance(dim, int):
            dims = [dim]
        elif isinstance(dim, (list, tuple)):
            dims = list(dim)
        else:
            raise NotImplementedError(f"reduce dim {dim!r} is not supported")

        normalized: list[int] = []
        for d in dims:
            if not isinstance(d, int):
                raise NotImplementedError(f"reduce dim {d!r} is not supported")
            if d < 0:
                d += rank
            if d < 0 or d >= rank:
                raise ValueError(f"reduce dim {d} out of range for rank {rank}")
            if d not in normalized:
                normalized.append(d)
        return normalized

    def reduce_shape_spec(
        self, in_shape: list[mim.Def], dim=None, keepdim: bool = False
    ) -> ReduceShapeSpec:
        input_rank = len(in_shape)
        reduce_dims = self.normalize_reduce_dims(dim, input_rank)
        kept_dims = [axis for axis in range(input_rank) if axis not in reduce_dims]
        output_dims = self.reduce_shape(in_shape, reduce_dims, keepdim)

        if keepdim:
            input_projections = [
                input_rank + reduce_dims.index(axis) if axis in reduce_dims else axis
                for axis in range(input_rank)
            ]
        else:
            kept_positions = {axis: pos for pos, axis in enumerate(kept_dims)}
            input_projections = [
                len(kept_dims) + reduce_dims.index(axis)
                if axis in reduce_dims
                else kept_positions[axis]
                for axis in range(input_rank)
            ]

        loop_dims = output_dims + [in_shape[axis] for axis in reduce_dims]
        return ReduceShapeSpec(
            reduce_dims=reduce_dims,
            kept_dims=kept_dims,
            output_dims=output_dims,
            loop_dims=loop_dims,
            input_projections=input_projections,
        )

    def reduce_shape(
        self, in_shape: list[mim.Def], dims: list[int], keepdim: bool
    ) -> list[mim.Def]:
        one = lit_nat(self.world, 1)
        out_shape: list[mim.Def] = []
        for i, d in enumerate(in_shape):
            if i in dims:
                if keepdim:
                    out_shape.append(one)
            else:
                out_shape.append(d)
        return out_shape

    def squeeze_shape(
        self, in_shape: list[mim.Def], dim: int | None = None
    ) -> list[mim.Def]:
        if dim is None:
            return [d for d in in_shape if not self._is_dim_one(d)]

        rank = len(in_shape)
        actual_dim = dim + rank if dim < 0 else dim
        out_shape: list[mim.Def] = []
        for i, d in enumerate(in_shape):
            if i == actual_dim:
                if not self._is_dim_one(d):
                    out_shape.append(d)
            else:
                out_shape.append(d)
        return out_shape

    def unsqueeze_shape(self, in_shape: list[mim.Def], dim: int) -> list[mim.Def]:
        rank = len(in_shape)
        actual_dim = dim + rank + 1 if dim < 0 else dim
        out_shape = list(in_shape)
        out_shape.insert(actual_dim, lit_nat(self.world, 1))
        return out_shape

    def slice_shape(
        self, in_shape: list[mim.Def], dim: int, start: int, end: int | None, step: int
    ) -> list[mim.Def]:
        out_shape = list(in_shape)
        s_in = in_shape[dim]
        s_in_val = self._dim_literal_value(s_in)

        if isinstance(start, int) and isinstance(step, int):
            if isinstance(end, int):
                out_size = (end - start + step - 1) // step
                if s_in_val is not None:
                    actual_end = min(end, s_in_val)
                    out_size = (actual_end - start + step - 1) // step
                out_shape[dim] = lit_nat(self.world, max(0, int(out_size)))
            elif s_in_val is not None:
                out_size = (s_in_val - start + step - 1) // step
                out_shape[dim] = lit_nat(self.world, max(0, int(out_size)))
            else:
                out_shape[dim] = self.world.top(self.world.type_nat())
        else:
            out_shape[dim] = self.world.top(self.world.type_nat())
        return out_shape

    def concat_shape(self, shapes: list[list[mim.Def]], dim: int) -> list[mim.Def]:
        if not shapes:
            return []
        out_shape = list(shapes[0])
        concat_dim_extent_val = 0
        is_fully_static = True

        for s in shapes:
            val = self._dim_literal_value(dim=s[dim])
            if val is not None:
                concat_dim_extent_val += val
            else:
                is_fully_static = False
                break

        if is_fully_static:
            out_shape[dim] = lit_nat(self.world, concat_dim_extent_val)
        else:
            out_shape[dim] = self.world.top(self.world.type_nat())
        return out_shape

    def transpose_shape(
        self, in_shape: list[mim.Def], permutation: list[int]
    ) -> list[mim.Def]:
        return [in_shape[p] for p in permutation]

    def select_shape(self, in_shape: list[mim.Def], dim: int) -> list[mim.Def]:
        rank = len(in_shape)
        actual_dim = dim + rank if dim < 0 else dim
        return [d for i, d in enumerate(in_shape) if i != actual_dim]

    def split_shapes(
        self, in_shape: list[mim.Def], split_size_or_sections, dim: int
    ) -> list[list[mim.Def]]:
        rank = len(in_shape)
        actual_dim = dim + rank if dim < 0 else dim
        extent = in_shape[actual_dim]
        extent_val = self._dim_literal_value(extent)

        outputs: list[list[mim.Def]] = []
        if isinstance(split_size_or_sections, int):
            split_size = split_size_or_sections
            if extent_val is None:
                raise NotImplementedError("Dynamic split by size not supported")
            curr = 0
            while curr < extent_val:
                end = min(curr + split_size, extent_val)
                part = list(in_shape)
                part[actual_dim] = lit_nat(self.world, end - curr)
                outputs.append(part)
                curr = end
            return outputs

        for size in split_size_or_sections:
            part = list(in_shape)
            part[actual_dim] = lit_nat(self.world, size)
            outputs.append(part)
        return outputs
