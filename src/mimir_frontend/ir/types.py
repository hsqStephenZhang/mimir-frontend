"""MimIR primitive types, literals, and nominal Tensor type helpers."""

from __future__ import annotations

from collections.abc import Sequence

import mim
import torch
from mim._plugins.math import math as mim_math
from mim._plugins.tensor import tensor as mim_tensor


def lit_nat(world: mim.World, value: int) -> mim.Def:
    """Construct a MimIR `Nat` literal."""
    return world.lit_nat(value)


def lit_i64(world: mim.World, value: int) -> mim.Def:
    """Construct a MimIR `I64` literal using two's-complement unsigned payload."""
    return world.lit_i64(int(value) & ((1 << 64) - 1))


def f32_type(world: mim.World) -> mim.Def:
    return world.annex(mim_math.F32.value)


def f64_type(world: mim.World) -> mim.Def:
    return world.annex(mim_math.F64.value)


def i64_type(world: mim.World) -> mim.Def:
    return world.type_i64()


def bool_type(world: mim.World) -> mim.Def:
    return world.type_bool()


def element_type_for_dtype(world: mim.World, dtype: torch.dtype) -> mim.Def:
    """Map a supported PyTorch tensor dtype to its MimIR scalar element type."""
    if dtype == torch.float32:
        return f32_type(world)
    if dtype == torch.int64:
        return i64_type(world)
    if dtype == torch.bool:
        return bool_type(world)
    raise NotImplementedError(f"MimIR frontend does not support tensor dtype {dtype}")


def tensor_type(world: mim.World, dims: Sequence[mim.Def], elem_type: mim.Def) -> mim.Def:
    """Construct `tensor.Tensor r s T` for the logical shape `dims`."""
    dim_list = list(dims)
    callee = world.annex(mim_tensor.Tensor.value)
    callee = world.app(callee, lit_nat(world, len(dim_list)))
    callee = world.app(callee, world.tuple(dim_list))
    return world.app(callee, elem_type)


def tensor_type_parts(tensor_ty: mim.Def) -> tuple[list[mim.Def], mim.Def] | None:
    """Extract `(dims, elem_type)` from a nominal `tensor.Tensor` type, or `None`."""
    if tensor_ty.node_name() != "Nom":
        return None
    # Nominal tensor layout: `[indices: «(r, s, ⊥:T)», data: «s; T»]`;
    # the singleton witness preserves rank, shape, and element type.
    witness = tensor_ty.op().proj(2, 0)
    if witness.node_name() != "Single":
        return None
    rank_def, shape, tag = witness.op().projs(3)
    rank = rank_def.get_nat()
    return [shape.proj(rank, i) for i in range(rank)], tag.type()
