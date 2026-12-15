"""Reduction, norm, extrema, variance/mean, and softmax operators."""

from __future__ import annotations

from mim._plugins.torch import torch as torch_dialect
import torch

from ..ir import lit_i64


class ReductionOpsMixin:
    """Statistical, boolean, norm, and softmax reductions."""

    def bool_reduce_dims(self, input, dim, *, keepdim=False, reduce_all=False):
        input_dims = self.shape_of(input)
        dims = self.rules.normalize_reduce_dims(dim, len(input_dims))
        callee = self.world.annex(
            torch_dialect.reduction.all_dims.value
            if reduce_all
            else torch_dialect.reduction.any_dims.value
        )
        callee = self._apply_grouped(
            callee,
            [
                self._lit_nat(len(input_dims)),
                self._lit_nat(len(dims)),
                self.world.tuple(input_dims),
            ],
        )
        callee = self.world.app(
            callee,
            self.world.tuple([lit_i64(self.world, axis) for axis in dims]),
        )
        result = self.world.app(callee, input)
        if keepdim:
            kept_dims = self.rules.reduce_shape(input_dims, dims, True)
            return self.reshape(result, kept_dims)
        return result

    def sum(self, input, dim=None, keepdim=False, dtype=None):
        input_type = self._tensor_element_type(input)
        if dtype is None:
            result_type = self.I64 if input_type in (self.Bool, self.I64) else input_type
        else:
            result_type = {
                torch.float32: self.F32,
                torch.float64: self.F64,
                torch.int64: self.I64,
            }.get(dtype)
            if result_type is None:
                raise NotImplementedError(f"sum dtype {dtype} is not implemented")
        supported = {
            (self.F32, self.F32),
            (self.F64, self.F64),
            (self.I64, self.I64),
            (self.Bool, self.I64),
            (self.I64, self.F32),
        }
        if (input_type, result_type) not in supported:
            raise NotImplementedError(
                f"sum dtype conversion {input_type} -> {result_type} is not implemented"
            )
        return self._torch_reduce(
            "sum", input, dim, keepdim, result_type=result_type
        )

    def amax(self, input, dim=None, keepdim=False):
        return self._torch_reduce("amax", input, dim, keepdim)

    def mean(self, input, dim=None, keepdim=False, dtype=None):
        if dtype not in (None, torch.float32, torch.float):
            raise NotImplementedError(f"mean dtype {dtype} is not implemented")
        if (
            dtype in (torch.float32, torch.float)
            and self._tensor_element_type(input) != self.F32
        ):
            input = self.convert_element_type(input, torch.float32)
        return self._torch_reduce("mean", input, dim, keepdim)

    def logsumexp(self, input, dim, keepdim=False):
        if dim is None:
            raise ValueError("logsumexp requires an explicit dim")
        return self._torch_reduce("logsumexp", input, dim, keepdim)

    def norm(self, input, p="fro", dim=None, keepdim=False, dtype=None):
        """Map finite and +/-infinity vector norms to MimIR semantics."""
        if p == "fro":
            p = 2.0
        if not isinstance(p, (int, float)):
            raise NotImplementedError(f"torch.norm p={p!r} is not implemented")
        if dtype is not None:
            requested = {
                torch.float32: self.F32,
                torch.float64: self.F64,
            }.get(dtype)
            if requested is None or requested != self._tensor_element_type(input):
                raise NotImplementedError(
                    "torch.norm currently supports dtype= only when it matches the input"
                )
        logical_dims = self.shape_of(input)
        logical_rank = len(logical_dims)
        dimensions = (
            list(range(logical_rank))
            if dim is None
            else list(dim) if isinstance(dim, (tuple, list)) else [dim]
        )
        canonical = [d + logical_rank if d < 0 else d for d in dimensions]
        if (
            not canonical
            or any(d < 0 or d >= logical_rank for d in canonical)
            or len(set(canonical)) != len(canonical)
        ):
            raise ValueError("norm dimensions must be non-empty, unique, and in range")

        physical_axes = list(range(len(logical_dims)))
        physical_dims = [logical_dims[axis] for axis in physical_axes]
        reduced_axes = [
            physical_axes.index(axis) for axis in canonical if axis in physical_axes
        ]
        if not reduced_axes:
            if p == 0:
                raise NotImplementedError("norm over only folded axes is unsupported")
            return self.abs(input)

        if p == 2 and not keepdim and len(reduced_axes) == len(physical_dims):
            callee = self.world.annex(torch_dialect.reduction.norm2_all.value)
            callee = self.world.app(
                callee, self._torch_semantics(input, floating=True)
            )
            callee = self._apply_grouped(
                callee,
                [self._lit_nat(len(physical_dims)), self.world.tuple(physical_dims)],
            )
            return self.world.app(callee, input)

        if p == 2 and isinstance(keepdim, bool):
            member = (
                torch_dialect.reduction.norm2_dims_keepdim
                if keepdim
                else torch_dialect.reduction.norm2_dims
            )
        else:
            member = torch_dialect.reduction.vector_norm
        callee = self.world.annex(member.value)
        callee = self.world.app(callee, self._torch_semantics(input, floating=True))
        callee = self._apply_grouped(
            callee,
            [
                self._lit_nat(len(physical_dims)),
                self._lit_nat(len(reduced_axes)),
                self.world.tuple(physical_dims),
            ],
        )
        dim_tuple = self.world.tuple(
            [lit_i64(self.world, axis) for axis in reduced_axes]
        )
        if member is torch_dialect.reduction.vector_norm:
            callee = self.world.app(
                callee,
                self.world.tuple([
                    dim_tuple,
                    self.world.lit_bool(keepdim),
                    self._float_lit(self._tensor_element_type(input), p),
                ]),
            )
        else:
            callee = self.world.app(callee, dim_tuple)
        return self.world.app(callee, input)

    def normalize(self, input, p=2.0, dim=1, eps=1e-12):
        if p not in (2, 2.0):
            raise NotImplementedError(
                f"functional.normalize p={p!r} is not implemented"
            )
        if not isinstance(eps, (int, float)) or eps < 0:
            raise NotImplementedError(
                "functional.normalize requires a non-negative static eps"
            )
        denominator = self.norm(input, p=2, dim=dim, keepdim=True)
        denominator = self.clamp_min(denominator, float(eps))
        return self.div(input, denominator)

    def dim_extrema(self, input, dim, keepdim=False, *, kind="max"):
        dims = self.shape_of(input)
        rank = len(dims)
        canonical = dim + rank if dim < 0 else dim
        if not 0 <= canonical < rank:
            raise ValueError(f"{kind} dimension {dim} is out of range for rank {rank}")

        callee = self.world.annex(
            torch_dialect.reduction.max_dim.value
            if kind == "max"
            else torch_dialect.reduction.min_dim.value
        )
        callee = self.world.app(callee, self._torch_semantics(input, floating=True))
        callee = self._apply_grouped(callee, [self._lit_nat(rank), self.world.tuple(dims)])
        callee = self.world.app(callee, lit_i64(self.world, canonical))
        result = self.world.app(callee, input)
        outputs = [result.proj(3, 1), result.proj(3, 2)]
        if keepdim:
            keep_dims = list(dims)
            keep_dims[canonical] = self._lit_nat(1)
            outputs = [self.reshape(output, keep_dims) for output in outputs]
        return tuple(outputs)

    def _softmax(self, input, dim, op):
        dims = self.shape_of(input)
        rank = len(dims)
        canonical = dim + rank if dim < 0 else dim
        dimension = canonical if 0 <= canonical < rank else rank
        callee = self.world.annex(op.value)
        callee = self.world.app(callee, self._torch_semantics(input, floating=True))
        callee = self._apply_grouped(callee, [self._lit_nat(rank), self.world.tuple(dims)])
        callee = self.world.app(
            callee, self.world.tuple([lit_i64(self.world, dimension), self.world.lit_ff()])
        )
        return self.world.app(callee, input)

    def softmax(self, input, dim=-1):
        return self._softmax(input, dim, torch_dialect.normalization.softmax)

    def log_softmax(self, input, dim=-1):
        return self._softmax(input, dim, torch_dialect.normalization.log_softmax)

    def var_mean(self, input, dim=None, keepdim=False, correction=1):
        if correction is None:
            correction = 1
        dims = self.shape_of(input)
        logical_rank = len(dims)
        dim_list = (
            list(range(logical_rank))
            if dim is None
            else list(dim) if isinstance(dim, (tuple, list)) else [dim]
        )
        canonical = [d if d >= 0 else d + logical_rank for d in dim_list]
        if (
            not canonical
            or any(axis < 0 or axis >= logical_rank for axis in canonical)
            or len(set(canonical)) != len(canonical)
        ):
            raise ValueError(
                "var_mean dimensions must be non-empty, unique, and in range"
            )

        physical_axes = list(range(len(dims)))
        physical_dims = [dims[axis] for axis in physical_axes]
        physical_reduction_dims = [
            physical_axes.index(axis)
            for axis in canonical
            if axis in physical_axes
        ]
        if len(physical_reduction_dims) == len(physical_dims):
            callee = self.world.annex(torch_dialect.reduction.var_mean_all.value)
            callee = self.world.app(
                callee, self._torch_semantics(input, floating=True)
            )
            callee = self._apply_grouped(
                callee,
                [self._lit_nat(len(physical_dims)), self.world.tuple(physical_dims)],
            )
            callee = self.world.app(
                callee,
                self._float_lit(self._tensor_element_type(input), correction),
            )
            result = self.world.app(callee, input)
            return (result.proj(3, 1), result.proj(3, 2))

        if not physical_reduction_dims:
            callee = self.world.annex(
                torch_dialect.reduction.var_mean_singletons.value
            )
            callee = self.world.app(
                callee, self._torch_semantics(input, floating=True)
            )
            callee = self._apply_grouped(
                callee,
                [self._lit_nat(len(physical_dims)), self.world.tuple(physical_dims)],
            )
            callee = self.world.app(
                callee,
                self._float_lit(self._tensor_element_type(input), correction),
            )
            result = self.world.app(callee, input)
            return (result.proj(3, 1), result.proj(3, 2))

        dim_values = [lit_i64(self.world, axis) for axis in physical_reduction_dims]
        callee = self.world.annex(torch_dialect.reduction.var_mean.value)
        callee = self.world.app(callee, self._torch_semantics(input, floating=True))
        callee = self._apply_grouped(
            callee,
            [
                self._lit_nat(len(physical_dims)),
                self._lit_nat(len(dim_values)),
                self.world.tuple(physical_dims),
            ],
        )
        callee = self.world.app(
            callee,
            self.world.tuple([
                self.world.tuple(dim_values),
                self._float_lit(self._tensor_element_type(input), correction),
                self.world.lit_bool(keepdim),
            ]),
        )
        result = self.world.app(callee, input)
        return (result.proj(3, 1), result.proj(3, 2))
