"""Base MimIR world/annex bindings and shared Torch/tensor operator builders."""

from __future__ import annotations

from dataclasses import dataclass, field
import struct

import mim
from mim._plugins.core import _core_bit1, _core_bit2, core
from mim._plugins.math import (
    _math_arith,
    _math_cmp,
    _math_exp,
    _math_extrema,
    math,
)
from mim._plugins.option import option
from mim._plugins.tensor import tensor
from mim._plugins.torch import torch as torch_dialect
import torch

from ..ir import (
    ShapeRules,
    lit_i64,
    tensor_type as _ir_tensor_type,
    tensor_type_parts as _ir_tensor_type_parts,
)


@dataclass
class ProvenanceState:
    """Tracks structural tensor provenance for pattern-level scan rewrites."""

    flip: dict[mim.Def, tuple[mim.Def, tuple[int, ...]]] = field(default_factory=dict)
    cumsum: dict[mim.Def, tuple[mim.Def, int, object]] = field(default_factory=dict)
    narrow: dict[mim.Def, tuple[mim.Def, int, object, object]] = field(default_factory=dict)
    known_zeros: set[mim.Def] = field(default_factory=set)


class OperatorBase:
    """Common world state, type helpers, and generic Torch/tensor dispatchers."""

    @staticmethod
    def _torch_annex_id(name: str) -> int:
        family, member = name.split(".", 1)
        return getattr(getattr(torch_dialect, family), member).value

    def _lit_nat(self, value: int) -> mim.Def:
        return self.world.lit_nat(value)

    def __init__(self, world: mim.World):
        self.world = world
        self.rules = ShapeRules(world)
        self.f32_config = world.annex(math.f32.value)
        self.F32 = world.annex(math.F32.value)
        self.F64 = world.annex(math.F64.value)
        self.I64 = world.type_i64()
        self.Bool = world.type_bool()
        self.mode0 = world.lit_nat_0()
        self.sym_map: dict[str, mim.Def] = {}
        self.input_to_syms: dict[mim.Def, list[str | None]] = {}
        self._torch_semantics_cache: dict[tuple[mim.Def, bool], mim.Def] = {}
        self._provenance = ProvenanceState()

        def bind_math_axm(axm_enum):
            axm = world.annex(axm_enum.value)
            axm = world.app(axm, self.mode0)
            return world.app(axm, self.f32_config)

        # Scalar math axioms used in scalar/tensor lambdas and pool reductions
        self.f32_add_axm = bind_math_axm(_math_arith.add)
        self.f32_sub_axm = bind_math_axm(_math_arith.sub)
        self.f32_mul_axm = bind_math_axm(_math_arith.mul)
        self.f32_div_axm = bind_math_axm(_math_arith.div)
        self.f32_max_axm = bind_math_axm(_math_extrema.fmax)
        self.f32_min_axm = bind_math_axm(_math_extrema.fmin)
        self.f32_eq_axm = bind_math_axm(_math_cmp.e)
        self.f32_ne_axm = bind_math_axm(_math_cmp.ne)
        self.f32_lt_axm = bind_math_axm(_math_cmp.l)
        self.f32_le_axm = bind_math_axm(_math_cmp.le)
        self.f32_gt_axm = bind_math_axm(_math_cmp.g)
        self.f32_ge_axm = bind_math_axm(_math_cmp.ge)
        self.f32_log_axm = bind_math_axm(_math_exp.log)
        self.f32_pow_axm = bind_math_axm(math.pow)

        s_bool = self._lit_nat(2)
        m_scalar = world.lit_nat_0()

        def bind_bit_axm(axm_enum):
            axm = world.annex(axm_enum.value)
            axm = world.app(axm, m_scalar)
            return world.app(axm, s_bool)

        self.bool_and_axm = bind_bit_axm(_core_bit2.and_)
        self.bool_not_axm = bind_bit_axm(_core_bit1.neg)

    def _torch_semantics(self, tensor_def, *, floating: bool = False):
        """Resolve dtype-specific Torch scalar behavior inside MimIR."""
        elem_type = self._tensor_element_type(tensor_def)
        key = (elem_type, floating)
        cached = self._torch_semantics_cache.get(key)
        if cached is not None:
            return cached
        resolver = (
            torch_dialect.resolve_floating
            if floating
            else torch_dialect.resolve_arithmetic
        )
        resolved = self.world.app(
            self.world.annex(resolver.value),
            elem_type,
        )
        self._torch_semantics_cache[key] = resolved
        return resolved

    def _rank_and_shape(self, tensor_def):
        dims = self.shape_of(tensor_def)
        return self._lit_nat(len(dims)), self.world.tuple(dims)

    def tensor_type(self, dims, elem_type):
        """`tensor.Tensor r s T` for the logical shape `dims`."""
        return _ir_tensor_type(self.world, dims, elem_type)

    def tensor_type_parts(self, tensor_type):
        """`(dims, elem_type)` of a `tensor.Tensor` type, or `None` for any other type."""
        return _ir_tensor_type_parts(tensor_type)

    def shape_of(self, value):
        """Logical shape dims of a MimIR tensor value or a PyTorch object; a scalar has `[]`."""
        if isinstance(value, mim.Def):
            dims = self._shape_dims(value)
            if value in self.input_to_syms:
                sym_names = self.input_to_syms[value]
                return [
                    self.sym_map[name] if name is not None and name in self.sym_map else dims[i]
                    for i, name in enumerate(sym_names)
                ]
            return dims

        if hasattr(value, "meta") and isinstance(value.meta, dict) and "val" in value.meta:
            return self.shape_of(value.meta["val"])
        if hasattr(value, "shape"):
            return [self._lit_nat(d) if isinstance(d, int) else d for d in value.shape]

        raise TypeError(f"shape_of does not support {type(value)}")

    def _remember_shape(self, value, dims):
        """No-op compatibility hook: logical shape is carried directly by nominal `tensor.Tensor`."""
        return value

    def _opt_type(self, elem_type):
        return self.world.app(self.world.annex(option.Opt.value), elem_type)

    def _opt_none(self, elem_type):
        """`option.Opt#None` at `elem_type`."""
        opt_type = self._opt_type(elem_type)
        return self.world.name(opt_type, self.world.inj(opt_type.op(), 0, self.world.tuple([])))

    def _opt_some(self, value):
        """`option.Opt#Some value`."""
        opt_type = self._opt_type(value.type())
        return self.world.name(opt_type, self.world.inj(opt_type.op(), 1, value))

    def _set_lam(self, lam, body):
        """Set both filter (`tt`) and body on a mutable `Lam`."""
        return lam.set([self.world.lit_tt(), body])

    def _shape_dims(self, tensor_def):
        parts = self.tensor_type_parts(tensor_def.type())
        return [] if parts is None else parts[0]

    def _is_lit_nat_value(self, value, expected: int) -> bool:
        return isinstance(value, mim.Lit) and value.get_nat() == expected

    def _shape_debug(self, dims):
        return [
            dim.get_nat() if isinstance(dim, mim.Lit) else str(dim)
            for dim in dims
        ]

    def _apply_grouped(self, callee, args):
        return self.world.app(callee, self.world.tuple(args))

    def _scalar_binary_lambda(self, op, arg_type, ret_type):
        args_type = self.world.arr(self._lit_nat(2), arg_type)
        lam = self.world.mut_lam(args_type, ret_type)
        args = lam.var()
        self._set_lam(lam, self.world.app(op, [args.proj(2, 0), args.proj(2, 1)]))
        return lam

    def _tensor_element_type(self, tensor_def):
        parts = self.tensor_type_parts(tensor_def.type())
        return tensor_def.type() if parts is None else parts[1]

    def _f32_float_lit(self, value):
        bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
        return self.world.lit(self.F32, bits)

    def _float_lit(self, elem_type, value):
        if isinstance(value, mim.Def):
            return value
        if elem_type == self.F32:
            return self._f32_float_lit(value)
        if elem_type == self.F64:
            bits = struct.unpack("<Q", struct.pack("<d", float(value)))[0]
            return self.world.lit(self.F64, bits)
        raise NotImplementedError(f"floating scalar for element type {elem_type}")

    def _f32_unary_lambda(self, callee, args_fn, ret_type=None):
        if ret_type is None:
            ret_type = self.F32
        lam = self.world.mut_lam(self.F32, ret_type)
        v = lam.var()
        lam.app(True, callee, args_fn(v))
        return lam

    def _extract_shape(self, shape_arg):
        out_shape_list = []
        for d in shape_arg:
            if isinstance(d, int):
                out_shape_list.append(self._lit_nat(d))
            elif isinstance(d, mim.Def):
                out_shape_list.append(d)
            else:
                raise ValueError(f"Unsupported shape dimension type: {type(d)}")
        return self.world.tuple(out_shape_list), len(shape_arg)

    def _to_nat(self, value):
        return self._lit_nat(value) if isinstance(value, int) else value

    def _pair(self, value, name):
        if isinstance(value, int):
            return (value, value)
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return tuple(value)
        raise NotImplementedError(f"{name} must be an int or length-2 sequence")

    def _triple(self, value, name):
        if isinstance(value, int):
            return (value, value, value)
        if isinstance(value, (list, tuple)) and len(value) == 3:
            return tuple(value)
        raise NotImplementedError(f"{name} must be an int or length-3 sequence")

    def _single(self, value, name):
        if isinstance(value, int):
            return value
        if isinstance(value, (list, tuple)) and len(value) == 1:
            return value[0]
        raise NotImplementedError(f"{name} must be an int or length-1 sequence")

    def _nat_binop(self, op, lhs, rhs):
        return self.world.call(op, [self._to_nat(lhs), self._to_nat(rhs)])

    def _nat_product(self, dims):
        result = self._lit_nat(1)
        for dim in dims:
            result = self._nat_binop(core.nat.mul, result, dim)
        return result

    def nat_floordiv(self, lhs, rhs):
        return self._nat_binop(core.nat.div, lhs, rhs)

    def _broadcast_metadata(self, dims, output_dims):
        physical_axes = list(range(len(dims)))
        physical_dims = [dims[axis] for axis in physical_axes]

        output_physical_axes = list(range(len(output_dims)))
        output_rank = len(output_physical_axes)
        idx_type = self.world.type_idx(self._lit_nat(output_rank))
        offset = len(output_dims) - len(dims)
        mapped = []
        for axis in physical_axes:
            output_axis = offset + axis
            if output_axis in output_physical_axes:
                physical_output_axis = output_physical_axes.index(output_axis)
            elif self._is_lit_nat_value(dims[axis], 1) and output_rank:
                physical_output_axis = output_rank - 1
            else:
                raise ValueError("cannot represent broadcast after singleton folding")
            mapped.append(self.world.lit(idx_type, physical_output_axis))
        return physical_dims, self.world.tuple(mapped)

    def binary(self, op, lhs, rhs, out_type=None):
        """Elementwise `%tensor.binary` with frontend broadcasting."""
        if isinstance(rhs, (int, float)):
            if out_type is None:
                out_type = self._tensor_element_type(lhs)
            lam = self._f32_unary_lambda(
                op, lambda v: [v, self._f32_float_lit(float(rhs))], ret_type=out_type
            )
            return self.unary(lam, lhs, out_type=out_type)
        if isinstance(lhs, (int, float)):
            if out_type is None:
                out_type = self._tensor_element_type(rhs)
            lam = self._f32_unary_lambda(
                op, lambda v: [self._f32_float_lit(float(lhs)), v], ret_type=out_type
            )
            return self.unary(lam, rhs, out_type=out_type)

        in_type = self._tensor_element_type(lhs)
        if out_type is None:
            out_type = in_type

        s_lhs_dims = self.shape_of(lhs)
        s_rhs_dims = self.shape_of(rhs)
        output_dims = self.rules.broadcast_shape(s_lhs_dims, s_rhs_dims)

        if not self.rules.same_shape(s_lhs_dims, s_rhs_dims):
            if not self.rules.same_shape(s_lhs_dims, output_dims):
                lhs = self.expand(lhs, output_dims)
            if not self.rules.same_shape(s_rhs_dims, output_dims):
                rhs = self.expand(rhs, output_dims)

        rank, shape = self._lit_nat(len(output_dims)), self.world.tuple(list(output_dims))
        callee = self.world.annex(tensor.binary.value)
        callee = self._apply_grouped(callee, [in_type, in_type, out_type])
        callee = self.world.app(callee, self._scalar_binary_lambda(op, in_type, out_type))
        callee = self._apply_grouped(callee, [rank, shape])
        return self.world.app(callee, self.world.tuple([lhs, rhs]))

    def compare(self, op, lhs, rhs):
        return self.binary(op, lhs, rhs, out_type=self.Bool)

    def unary(self, op, input, out_type=None):
        """Elementwise `%tensor.unary`."""
        in_type = self._tensor_element_type(input)
        if out_type is None:
            out_type = in_type
        dims = list(self.shape_of(input))
        rank, shape = self._lit_nat(len(dims)), self.world.tuple(dims)
        return self._unary_with_types(in_type, out_type, op, input, rank, shape)

    def _unary_with_types(self, input_type, output_type, op, input, rank, shape):
        callee = self.world.annex(tensor.unary.value)
        callee = self._apply_grouped(callee, [input_type, output_type])
        callee = self.world.app(callee, op)
        callee = self._apply_grouped(callee, [rank, shape])
        return self.world.app(callee, input)

    def _torch_binary(self, name, lhs, rhs, out_type=None, *, alpha=None):
        """Emit a Torch dialect binary op after frontend broadcasting."""
        if isinstance(rhs, (int, float)) or isinstance(lhs, (int, float)):
            tensor_value = lhs if isinstance(lhs, mim.Def) else rhs
            scalar_value = rhs if isinstance(lhs, mim.Def) else lhs
            if (
                name.startswith("comparison.")
                and self._tensor_element_type(tensor_value) == self.I64
            ):
                comparison = name.removeprefix("comparison.")
                if not isinstance(lhs, mim.Def):
                    comparison = {
                        "eq": "eq",
                        "ne": "ne",
                        "lt": "gt",
                        "le": "ge",
                        "gt": "lt",
                        "ge": "le",
                    }[comparison]
                return self._torch_scalar(
                    f"comparison.{comparison}_i64_scalar",
                    tensor_value,
                    scalar_value,
                )
            scalar_ops = {
                "binary.add": self.f32_add_axm,
                "binary.sub": self.f32_sub_axm,
                "binary.mul": self.f32_mul_axm,
                "binary.div": self.f32_div_axm,
                "binary.maximum": self.f32_max_axm,
                "binary.minimum": self.f32_min_axm,
                "comparison.eq": self.f32_eq_axm,
                "comparison.ne": self.f32_ne_axm,
                "comparison.lt": self.f32_lt_axm,
                "comparison.le": self.f32_le_axm,
                "comparison.gt": self.f32_gt_axm,
                "comparison.ge": self.f32_ge_axm,
            }
            return self.binary(scalar_ops[name], lhs, rhs, out_type=out_type)

        lhs_dims = self.shape_of(lhs)
        rhs_dims = self.shape_of(rhs)
        try:
            output_dims = self.rules.broadcast_shape(lhs_dims, rhs_dims)
        except NotImplementedError as exc:
            raise NotImplementedError(
                f"{name} cannot broadcast logical shapes "
                f"{self._shape_debug(lhs_dims)} and {self._shape_debug(rhs_dims)}"
            ) from exc
        if lhs_dims != output_dims:
            lhs = self.expand(lhs, output_dims)
        if rhs_dims != output_dims:
            rhs = self.expand(rhs, output_dims)
        physical_dims = list(output_dims)
        rank = self._lit_nat(len(physical_dims))
        shape = self.world.tuple(physical_dims)
        elem_type = self._tensor_element_type(lhs)
        if elem_type == self.I64:
            i64_comparisons = {
                "comparison.eq": "comparison.eq_i64",
                "comparison.ne": "comparison.ne_i64",
                "comparison.lt": "comparison.lt_i64",
                "comparison.le": "comparison.le_i64",
                "comparison.gt": "comparison.gt_i64",
                "comparison.ge": "comparison.ge_i64",
            }
            if name not in i64_comparisons:
                raise NotImplementedError(f"{name} is not implemented for int64 tensors")
            callee = self.world.annex(self._torch_annex_id(i64_comparisons[name]))
            callee = self._apply_grouped(callee, [rank, shape])
            return self.world.app(callee, self.world.tuple([lhs, rhs]))

        callee = self.world.annex(self._torch_annex_id(name))
        callee = self.world.app(callee, self._torch_semantics(lhs))
        callee = self._apply_grouped(callee, [rank, shape])
        operands = [lhs, rhs]
        if alpha is not None:
            operands.append(self._float_lit(elem_type, alpha))
        return self.world.app(callee, self.world.tuple(operands))

    def _torch_unary(self, name, input, *, floating=False, out_type=None):
        """Emit a Torch dialect unary op with the appropriate dictionary."""
        dims = list(self.shape_of(input))
        rank = self._lit_nat(len(dims))
        shape = self.world.tuple(dims)
        callee = self.world.annex(self._torch_annex_id(name))
        callee = self.world.app(
            callee, self._torch_semantics(input, floating=floating)
        )
        callee = self._apply_grouped(callee, [rank, shape])
        return self.world.app(callee, input)

    def _torch_scalar(self, name, input, scalar, *, floating=False, alpha=None):
        dims = list(self.shape_of(input))
        elem_type = self._tensor_element_type(input)
        if elem_type == self.I64:
            if name not in (
                "binary.add_scalar",
                "binary.sub_scalar",
                "comparison.eq_i64_scalar",
                "comparison.ne_i64_scalar",
                "comparison.lt_i64_scalar",
                "comparison.le_i64_scalar",
                "comparison.gt_i64_scalar",
                "comparison.ge_i64_scalar",
            ):
                raise NotImplementedError(
                    f"{name} is not implemented for int64 tensors"
                )
            name = {
                "binary.add_scalar": "binary.add_i64_scalar",
                "binary.sub_scalar": "binary.sub_i64_scalar",
                "comparison.eq_i64_scalar": "comparison.eq_i64_scalar",
                "comparison.ne_i64_scalar": "comparison.ne_i64_scalar",
                "comparison.lt_i64_scalar": "comparison.lt_i64_scalar",
                "comparison.le_i64_scalar": "comparison.le_i64_scalar",
                "comparison.gt_i64_scalar": "comparison.gt_i64_scalar",
                "comparison.ge_i64_scalar": "comparison.ge_i64_scalar",
            }[name]
        callee = self.world.annex(self._torch_annex_id(name))
        if elem_type != self.I64:
            callee = self.world.app(
                callee, self._torch_semantics(input, floating=floating)
            )
        callee = self._apply_grouped(
            callee,
            [self._lit_nat(len(dims)), self.world.tuple(dims)],
        )
        if isinstance(scalar, mim.Def):
            scalar_def = scalar
        elif elem_type == self.I64:
            scalar_def = lit_i64(self.world, int(scalar))
        else:
            scalar_def = self._float_lit(elem_type, scalar)
        operands = [input, scalar_def]
        if alpha is not None:
            if elem_type == self.I64:
                if not isinstance(alpha, (int, bool)):
                    raise TypeError("integer add/sub alpha must be integral")
                alpha_def = lit_i64(self.world, int(alpha))
            else:
                alpha_def = self._float_lit(elem_type, alpha)
            operands.append(alpha_def)
        return self.world.app(callee, self.world.tuple(operands))

    def _torch_scalar_lhs(self, name, scalar, tensor_value, *, alpha=1):
        dims = list(self.shape_of(tensor_value))
        elem_type = self._tensor_element_type(tensor_value)
        callee = self.world.annex(self._torch_annex_id(name))
        callee = self.world.app(callee, self._torch_semantics(tensor_value))
        callee = self._apply_grouped(
            callee,
            [self._lit_nat(len(dims)), self.world.tuple(dims)],
        )
        return self.world.app(
            callee,
            self.world.tuple([
                self._float_lit(elem_type, scalar),
                tensor_value,
                self._float_lit(elem_type, alpha),
            ]),
        )

    def _torch_addc(self, name, self_tensor, tensor1, tensor2, *, value=1):
        tensors = (self_tensor, tensor1, tensor2)
        elem_types = [self._tensor_element_type(t) for t in tensors]
        if len(set(elem_types)) != 1:
            raise NotImplementedError(
                f"{name} mixed-dtype promotion is not implemented"
            )
        elem_type = elem_types[0]
        if elem_type not in (self.F32, self.F64):
            if name == "binary.addcdiv":
                raise TypeError("addcdiv does not support integer inputs")
            raise NotImplementedError(f"{name} dtype {elem_type} is not implemented")

        logical_shapes = [self.shape_of(t) for t in tensors]
        output_dims = logical_shapes[0]
        for dims in logical_shapes[1:]:
            output_dims = self.rules.broadcast_shape(output_dims, dims)

        output_physical_dims = list(output_dims)
        metadata = []
        ranks = []
        for dims in logical_shapes:
            physical_dims, axis_map = self._broadcast_metadata(dims, output_dims)
            ranks.append(self._lit_nat(len(physical_dims)))
            metadata.extend([self.world.tuple(physical_dims), axis_map])
        metadata.append(self.world.tuple(output_physical_dims))

        callee = self.world.annex(self._torch_annex_id(name))
        callee = self.world.app(callee, self._torch_semantics(self_tensor))
        callee = self._apply_grouped(
            callee, [*ranks, self._lit_nat(len(output_physical_dims))]
        )
        callee = self.world.app(callee, self.world.tuple(metadata))
        return self.world.app(
            callee,
            self.world.tuple([
                self_tensor,
                tensor1,
                tensor2,
                self._float_lit(elem_type, value),
            ]),
        )

    def _torch_reduce(self, kind, input, dim, keepdim, *, result_type=None):
        dims = self.shape_of(input)
        logical_rank = len(dims)
        physical_axes = list(range(len(dims)))
        physical_dims = [dims[axis] for axis in physical_axes]
        rank = len(physical_dims)
        reduce_all = dim is None or (
            isinstance(dim, (tuple, list)) and len(dim) == 0
        )
        if reduce_all:
            dim_list = list(range(logical_rank))
        else:
            dim_list = list(dim) if isinstance(dim, (tuple, list)) else [dim]
        canonical = [d if d >= 0 else d + logical_rank for d in dim_list]
        if (
            not canonical
            or any(axis < 0 or axis >= logical_rank for axis in canonical)
            or len(set(canonical)) != len(canonical)
        ):
            raise ValueError(
                f"{kind} dimensions must be non-empty, unique, and in range"
            )
        physical_reduction_dims = [
            physical_axes.index(axis)
            for axis in canonical
            if axis in physical_axes
        ]
        if not physical_reduction_dims:
            if kind == "sum" and result_type != self._tensor_element_type(input):
                dtype = {self.F32: torch.float32, self.I64: torch.int64}[result_type]
                input = self.convert_element_type(input, dtype)
            return input

        if (
            len(physical_reduction_dims) == rank
            and kind in ("sum", "mean", "amax")
        ):
            member = (
                torch_dialect.reduction.sum_typed_all
                if kind == "sum"
                else getattr(torch_dialect.reduction, f"{kind}_all")
            )
            callee = self.world.annex(member.value)
            if kind == "sum":
                dictionary = self.world.app(
                    self.world.app(
                        self.world.annex(torch_dialect.resolve_reduction.value),
                        self._tensor_element_type(input),
                    ),
                    result_type,
                )
            else:
                dictionary = self._torch_semantics(
                    input, floating=kind in ("mean", "amax")
                )
            callee = self.world.app(callee, dictionary)
            callee = self._apply_grouped(
                callee, [self._lit_nat(rank), self.world.tuple(physical_dims)]
            )
            return self.world.app(callee, input)

        dim_values = [
            lit_i64(self.world, axis) for axis in physical_reduction_dims
        ]
        dim_tuple = self.world.tuple(dim_values)
        nr = self._lit_nat(len(dim_values))
        shape = self.world.tuple(physical_dims)
        if kind == "sum":
            dictionary = self.world.app(
                self.world.app(
                    self.world.annex(torch_dialect.resolve_reduction.value),
                    self._tensor_element_type(input),
                ),
                result_type,
            )
        else:
            dictionary = self._torch_semantics(
                input, floating=kind in ("amax", "mean", "logsumexp")
            )

        static_member = None
        if kind == "mean" and isinstance(keepdim, bool):
            static_member = "mean_dims_keepdim" if keepdim else "mean_dims"
        elif (
            kind == "sum"
            and result_type == self._tensor_element_type(input)
            and result_type in (self.F32, self.F64)
        ):
            static_member = "sum_dims_keepdim" if keepdim else "sum_dims"
        elif kind == "logsumexp" and isinstance(keepdim, bool):
            static_member = (
                "logsumexp_dims_keepdim" if keepdim else "logsumexp_dims"
            )
        if static_member is not None:
            callee = self.world.annex(
                self._torch_annex_id(f"reduction.{static_member}")
            )
            if kind == "sum":
                dictionary = self._torch_semantics(input)
            elif kind == "logsumexp":
                dictionary = self._torch_semantics(input, floating=True)
            callee = self.world.app(callee, dictionary)
            callee = self._apply_grouped(callee, [self._lit_nat(rank), nr, shape])
            result = self.world.app(callee, dim_tuple)
            return self.world.app(result, input)

        member = "sum_typed" if kind == "sum" else kind
        callee = self.world.annex(self._torch_annex_id(f"reduction.{member}"))
        callee = self.world.app(callee, dictionary)
        callee = self._apply_grouped(callee, [self._lit_nat(rank), nr, shape])
        callee = self.world.app(
            callee, self.world.tuple([dim_tuple, self.world.lit_bool(keepdim)])
        )
        return self.world.app(callee, input)
