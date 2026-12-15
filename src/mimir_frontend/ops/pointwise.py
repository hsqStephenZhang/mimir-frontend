"""Pointwise arithmetic, comparisons, activations, clamping, casts, and masking."""

from __future__ import annotations

import mim
from mim._plugins.core import core
from mim._plugins.math import _math_conv
from mim._plugins.torch import torch as torch_dialect
import torch

from ..ir import lit_i64


class PointwiseOpsMixin:
    """Elementwise unary, binary, ternary, activation, and type-conversion ops."""

    # Arithmetic
    def add(self, lhs, rhs, *, alpha=1):
        if isinstance(rhs, (int, float)):
            return self._torch_scalar("binary.add_scalar", lhs, rhs, alpha=alpha)
        if isinstance(lhs, (int, float)):
            return self._torch_scalar_lhs(
                "binary.add_scalar_lhs", lhs, rhs, alpha=alpha
            )
        return self._torch_binary("binary.add", lhs, rhs, alpha=alpha)

    def sub(self, lhs, rhs, *, alpha=1):
        if isinstance(rhs, (int, float)):
            return self._torch_scalar("binary.sub_scalar", lhs, rhs, alpha=alpha)
        if isinstance(lhs, (int, float)):
            return self._torch_scalar_lhs(
                "binary.sub_scalar_lhs", lhs, rhs, alpha=alpha
            )
        return self._torch_binary("binary.sub", lhs, rhs, alpha=alpha)

    def addcmul(self, self_tensor, tensor1, tensor2, *, value=1):
        return self._torch_addc(
            "binary.addcmul", self_tensor, tensor1, tensor2, value=value
        )

    def addcdiv(self, self_tensor, tensor1, tensor2, *, value=1):
        return self._torch_addc(
            "binary.addcdiv", self_tensor, tensor1, tensor2, value=value
        )

    def mul(self, lhs, rhs):
        if isinstance(rhs, (int, float)):
            return self._torch_scalar("binary.mul_scalar", lhs, rhs)
        if isinstance(lhs, (int, float)):
            return self._torch_scalar("binary.mul_scalar", rhs, lhs)
        return self._torch_binary("binary.mul", lhs, rhs)

    def div(self, lhs, rhs):
        return self._torch_binary("binary.div", lhs, rhs)

    def pow(self, lhs, rhs):
        if isinstance(rhs, (int, float)):
            return self._torch_scalar(
                "binary.pow_tensor_scalar", lhs, rhs, floating=True
            )
        return self.binary(self.f32_pow_axm, lhs, rhs)

    def fma(self, a, b, c):
        return self.add(self.mul(a, b), c)

    def reciprocal(self, x):
        return self._torch_unary("unary.reciprocal", x, floating=True)

    # Comparisons & extrema
    def eq(self, lhs, rhs):
        return self._torch_binary("comparison.eq", lhs, rhs, out_type=self.Bool)

    def ne(self, lhs, rhs):
        if (
            isinstance(rhs, (int, float))
            and self._tensor_element_type(lhs) == self.I64
        ):
            return self._torch_scalar("comparison.ne_i64_scalar", lhs, rhs)
        return self._torch_binary("comparison.ne", lhs, rhs, out_type=self.Bool)

    def lt(self, lhs, rhs):
        return self._torch_binary("comparison.lt", lhs, rhs, out_type=self.Bool)

    def le(self, lhs, rhs):
        return self._torch_binary("comparison.le", lhs, rhs, out_type=self.Bool)

    def gt(self, lhs, rhs):
        return self._torch_binary("comparison.gt", lhs, rhs, out_type=self.Bool)

    def ge(self, lhs, rhs):
        return self._torch_binary("comparison.ge", lhs, rhs, out_type=self.Bool)

    def maximum(self, lhs, rhs):
        return self._torch_binary("binary.maximum", lhs, rhs)

    def minimum(self, lhs, rhs):
        return self._torch_binary("binary.minimum", lhs, rhs)

    def bitwise_and(self, lhs, rhs):
        return self.binary(self.bool_and_axm, lhs, rhs, out_type=self.Bool)

    def logical_not(self, x):
        return self.unary(self.bool_not_axm, x, out_type=self.Bool)

    # Clamping
    def _clamp_scalar_bounds(self, x, min_val, max_val):
        dims = list(self.shape_of(x))
        elem_type = self._tensor_element_type(x)

        def optional_bound(value):
            if value is None:
                return self._opt_none(elem_type)
            return self._opt_some(self._float_lit(elem_type, value))

        callee = self.world.annex(torch_dialect.activation.clamp.value)
        callee = self.world.app(callee, self._torch_semantics(x))
        callee = self._apply_grouped(
            callee,
            [self._lit_nat(len(dims)), self.world.tuple(dims)],
        )
        return self.world.app(
            callee,
            self.world.tuple([
                x,
                optional_bound(min_val),
                optional_bound(max_val),
            ]),
        )

    def clamp_max(self, x, max_val):
        if isinstance(max_val, (int, float)):
            return self._clamp_scalar_bounds(x, None, max_val)
        return self.minimum(x, max_val)

    def clamp_min(self, x, min_val):
        if isinstance(min_val, (int, float)):
            return self._clamp_scalar_bounds(x, min_val, None)
        return self.maximum(x, min_val)

    def clamp(self, x, min_val=None, max_val=None):
        if all(
            value is None or isinstance(value, (int, float))
            for value in (min_val, max_val)
        ):
            return self._clamp_scalar_bounds(x, min_val, max_val)
        res = x
        if min_val is not None:
            res = self.clamp_min(res, min_val)
        if max_val is not None:
            res = self.clamp_max(res, max_val)
        return res

    # Unary math & activations
    def exp(self, x):
        return self._torch_unary("unary.exp", x, floating=True)

    def log(self, x):
        if self.tensor_type_parts(x.type()) is None:
            if x.type() != self.F32:
                raise NotImplementedError("scalar log currently requires float32")
            return self.world.app(self.f32_log_axm, x)
        return self._torch_unary("unary.log", x, floating=True)

    def tanh(self, x):
        return self._torch_unary("activation.tanh", x, floating=True)

    def sqrt(self, x):
        return self._torch_unary("unary.sqrt", x, floating=True)

    def rsqrt(self, x):
        return self._torch_unary("unary.rsqrt", x, floating=True)

    def sin(self, x):
        return self._torch_unary("unary.sin", x, floating=True)

    def cos(self, x):
        return self._torch_unary("unary.cos", x, floating=True)

    def abs(self, x):
        return self._torch_unary("unary.abs", x)

    def neg(self, x):
        return self._torch_unary("unary.neg", x)

    def sigmoid(self, x):
        return self._torch_unary("activation.sigmoid", x, floating=True)

    def silu(self, x):
        return self._torch_unary("activation.silu", x, floating=True)

    def selu(self, x):
        return self._torch_unary("activation.selu", x, floating=True)

    def hardsigmoid(self, x):
        return self._torch_unary("activation.hardsigmoid", x, floating=True)

    def mish(self, x):
        return self._torch_unary("activation.mish", x, floating=True)

    def relu(self, x):
        return self._torch_unary("activation.relu", x)

    def gelu(self, x, *, approximate="none"):
        """Map PyTorch GELU's string mode to a PE-visible Torch dialect flag."""
        if approximate not in ("none", "tanh"):
            raise ValueError(f"unsupported GELU approximation mode: {approximate!r}")
        dims = list(self.shape_of(x))
        callee = self.world.annex(torch_dialect.activation.gelu.value)
        callee = self.world.app(callee, self._torch_semantics(x, floating=True))
        callee = self._apply_grouped(
            callee,
            [self._lit_nat(len(dims)), self.world.tuple(dims)],
        )
        return self.world.app(
            callee,
            self.world.tuple([self.world.lit_bool(approximate == "tanh"), x]),
        )

    def elu(self, x, *, alpha=1.0, scale=1.0, input_scale=1.0):
        dims = list(self.shape_of(x))
        elem_type = self._tensor_element_type(x)
        callee = self.world.annex(torch_dialect.activation.elu.value)
        callee = self.world.app(callee, self._torch_semantics(x, floating=True))
        callee = self._apply_grouped(
            callee,
            [self._lit_nat(len(dims)), self.world.tuple(dims)],
        )
        return self.world.app(
            callee,
            self.world.tuple(
                [
                    x,
                    self._float_lit(elem_type, alpha),
                    self._float_lit(elem_type, scale),
                    self._float_lit(elem_type, input_scale),
                ]
            ),
        )

    def softplus(self, x, *, beta=1.0, threshold=20.0):
        dims = list(self.shape_of(x))
        elem_type = self._tensor_element_type(x)
        callee = self.world.annex(torch_dialect.activation.softplus.value)
        callee = self.world.app(callee, self._torch_semantics(x, floating=True))
        callee = self._apply_grouped(
            callee,
            [self._lit_nat(len(dims)), self.world.tuple(dims)],
        )
        return self.world.app(
            callee,
            self.world.tuple(
                [
                    x,
                    self._float_lit(elem_type, beta),
                    self._float_lit(elem_type, threshold),
                ]
            ),
        )

    def leaky_relu(self, x, *, negative_slope=0.01):
        dims = list(self.shape_of(x))
        elem_type = self._tensor_element_type(x)
        callee = self.world.annex(torch_dialect.activation.leaky_relu.value)
        callee = self.world.app(
            callee, self._torch_semantics(x, floating=True)
        )
        callee = self._apply_grouped(
            callee,
            [self._lit_nat(len(dims)), self.world.tuple(dims)],
        )
        return self.world.app(
            callee,
            self.world.tuple([x, self._float_lit(elem_type, negative_slope)]),
        )

    def threshold(self, x, threshold, value):
        dims = list(self.shape_of(x))
        elem_type = self._tensor_element_type(x)
        callee = self.world.annex(torch_dialect.activation.threshold.value)
        callee = self.world.app(callee, self._torch_semantics(x))
        callee = self._apply_grouped(
            callee,
            [self._lit_nat(len(dims)), self.world.tuple(dims)],
        )
        return self.world.app(
            callee,
            self.world.tuple([
                x,
                self._float_lit(elem_type, threshold),
                self._float_lit(elem_type, value),
            ]),
        )

    def hardtanh(self, x, min_val=-1.0, max_val=1.0):
        dims = list(self.shape_of(x))
        callee = self.world.annex(torch_dialect.activation.hardtanh.value)
        callee = self.world.app(callee, self._torch_semantics(x))
        callee = self._apply_grouped(
            callee, [self._lit_nat(len(dims)), self.world.tuple(dims)]
        )
        return self.world.app(
            callee,
            self.world.tuple([
                x,
                self._f32_float_lit(float(min_val)),
                self._f32_float_lit(float(max_val)),
            ]),
        )

    # Element-type casts & selection
    def convert_element_type(self, x, dtype):
        in_type = self._tensor_element_type(x)
        if dtype in (torch.float32, torch.float):
            out_type = self.F32
        elif dtype == torch.bool:
            out_type = self.Bool
        elif dtype in (torch.int64, torch.long):
            out_type = self.I64
        else:
            raise NotImplementedError(f"Conversion to {dtype} is not implemented")

        if in_type == out_type:
            return x

        if in_type == self.Bool and out_type == self.F32:
            lam = self.world.mut_lam(self.Bool, self.F32)
            v = lam.var()
            callee = self.world.annex(core.select.value)
            callee = self.world.app(callee, self.F32)
            res = self._apply_grouped(
                callee, [v, self._f32_float_lit(1.0), self._f32_float_lit(0.0)]
            )
            self._set_lam(lam, res)
            return self.unary(lam, x, out_type=self.F32)

        if in_type == self.I64 and out_type == self.F32:
            lam = self.world.mut_lam(self.I64, self.F32)
            value = lam.var()
            callee = self.world.annex(_math_conv.s2f.value)
            callee = self.world.implicit_app(callee, [self.f32_config])
            self._set_lam(lam, self.world.app(callee, value))
            return self.unary(lam, x, out_type=self.F32)

        if in_type == self.Bool and out_type == self.I64:
            lam = self.world.mut_lam(self.Bool, self.I64)
            value = lam.var()
            callee = self.world.app(
                self.world.annex(core.select.value), self.I64
            )
            lam.set_body(
                True,
                self._apply_grouped(
                    callee,
                    [value, lit_i64(self.world, 1), lit_i64(self.world, 0)],
                ),
            )
            return self.unary(lam, x, out_type=self.I64)

        if in_type == self.F32 and out_type == self.Bool:
            lam = self._f32_unary_lambda(
                self.f32_ne_axm,
                lambda v: [v, self._f32_float_lit(0.0)],
                ret_type=self.Bool,
            )
            return self.unary(lam, x, out_type=self.Bool)

        raise NotImplementedError(
            f"Conversion from {in_type} to {out_type} is not implemented"
        )

    def where(self, cond, x, y):
        cond_dims = self.shape_of(cond)
        x_dims = [] if isinstance(x, (int, float, bool)) else self.shape_of(x)
        y_dims = [] if isinstance(y, (int, float, bool)) else self.shape_of(y)
        output_dims = self.rules.broadcast_shape(
            self.rules.broadcast_shape(cond_dims, x_dims), y_dims
        )

        value = x if isinstance(x, mim.Def) else y
        if not isinstance(value, mim.Def):
            raise TypeError("torch.where requires at least one tensor value branch")
        elem_type = self._tensor_element_type(value)
        dtype = {
            self.F32: torch.float32,
            self.F64: torch.float64,
            self.I64: torch.int64,
            self.Bool: torch.bool,
        }.get(elem_type)
        if dtype is None:
            raise NotImplementedError(f"torch.where element type {elem_type}")
        if isinstance(x, (int, float, bool)):
            x = self.full(output_dims, x, dtype=dtype)
            x_dims = output_dims
        if isinstance(y, (int, float, bool)):
            y = self.full(output_dims, y, dtype=dtype)
            y_dims = output_dims

        if not self.rules.same_shape(cond_dims, output_dims):
            cond = self.expand(cond, output_dims)
        if not self.rules.same_shape(x_dims, output_dims):
            x = self.expand(x, output_dims)
        if not self.rules.same_shape(y_dims, output_dims):
            y = self.expand(y, output_dims)

        rank = self._lit_nat(len(output_dims))
        shape = self.world.tuple(output_dims)
        elem_type = self._tensor_element_type(x)
        callee = self.world.annex(torch_dialect.pointwise.where_.value)
        callee = self._apply_grouped(callee, [elem_type, rank, shape])
        return self.world.app(callee, self.world.tuple([cond, x, y]))

    def masked_fill_scalar(self, input, mask, value):
        input_dims = list(self.shape_of(input))
        mask_dims = list(self.shape_of(mask))
        rank = len(input_dims)
        mask_rank = len(mask_dims)
        if mask_rank > rank:
            raise ValueError("masked_fill mask rank exceeds input rank")

        elem_type = self._tensor_element_type(input)
        if isinstance(value, mim.Def):
            scalar = value
        elif elem_type in (self.F32, self.F64):
            scalar = self._float_lit(elem_type, value)
        elif elem_type == self.I64:
            scalar = lit_i64(self.world, int(value))
        elif elem_type == self.Bool:
            scalar = self.world.lit_tt() if value else self.world.lit_ff()
        else:
            raise NotImplementedError(
                f"masked_fill scalar for element type {elem_type}"
            )

        rank_def = self._lit_nat(rank)
        mask_rank_def = self._lit_nat(mask_rank)
        idx_t = self.world.type_idx(rank_def)
        mask_to_input = self.world.tuple(
            [
                self.world.lit(idx_t, rank - mask_rank + axis)
                for axis in range(mask_rank)
            ]
        )
        callee = self.world.annex(
            self._torch_annex_id("pointwise.masked_fill_scalar")
        )
        callee = self._apply_grouped(
            callee, [elem_type, mask_rank_def, rank_def]
        )
        callee = self._apply_grouped(
            callee,
            [
                self.world.tuple(mask_dims),
                self.world.tuple(input_dims),
                mask_to_input,
            ],
        )
        return self.world.app(callee, self.world.tuple([input, mask, scalar]))
