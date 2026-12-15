"""Scalar and `Nat` binary expression helpers over MimIR `Def`s."""

from __future__ import annotations

import struct

import mim
from mim._plugins.core import core
from mim._plugins.math import math


def _is_nat(world: mim.World, t: mim.Def) -> bool:
    return t == world.type_nat()


def _is_f32(world: mim.World, t: mim.Def) -> bool:
    try:
        return t == world.annex(math.F32.value)
    except Exception:
        return False


def bin(op_name: str, lhs, rhs):
    world = None
    if isinstance(lhs, mim.Def):
        world = lhs.world()
    elif isinstance(rhs, mim.Def):
        world = rhs.world()

    if world is None:
        return NotImplemented

    def _to_def(val):
        if isinstance(val, mim.Def):
            return val
        if isinstance(val, int):
            return world.lit(world.type_nat(), val)
        if isinstance(val, float):
            bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
            return world.lit(world.annex(math.F32.value), bits)
        return NotImplemented

    lhs_def = _to_def(lhs)
    rhs_def = _to_def(rhs)
    if lhs_def is NotImplemented or rhs_def is NotImplemented:
        return NotImplemented

    t_lhs = lhs_def.type()
    t_rhs = rhs_def.type()

    if _is_nat(world, t_lhs) and _is_nat(world, t_rhs):
        nat_ops = {
            "add": core.nat.add.value,
            "sub": core.nat.sub.value,
            "mul": core.nat.mul.value,
        }
        if op_name not in nat_ops:
            return NotImplemented
        callee = world.annex(nat_ops[op_name])
        return world.app(callee, world.tuple([lhs_def, rhs_def]))

    if _is_f32(world, t_lhs) and _is_f32(world, t_rhs):
        f32_ops = {
            "add": math.arith.add.value,
            "sub": math.arith.sub.value,
            "mul": math.arith.mul.value,
            "truediv": math.arith.div.value,
        }
        if op_name not in f32_ops:
            return NotImplemented
        axm = world.annex(f32_ops[op_name])
        callee = world.app(world.app(axm, world.annex(math.f32.value)), world.lit_nat_0())
        return world.app(callee, [lhs_def, rhs_def])

    return NotImplemented


def add(lhs, rhs):
    return bin("add", lhs, rhs)


def sub(lhs, rhs):
    return bin("sub", lhs, rhs)


def mul(lhs, rhs):
    return bin("mul", lhs, rhs)


def div(lhs, rhs):
    return bin("truediv", lhs, rhs)
