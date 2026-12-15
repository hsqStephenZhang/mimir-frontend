"""Linear algebra operators (`mm`, `bmm`, `matmul`, `addmm`, `linear`, `triu`/`tril`)."""

from __future__ import annotations

from mim._plugins.torch import torch as torch_dialect

from ..ir import lit_i64


class LinalgOpsMixin:
    """Matrix multiplication, linear projections, and triangular masking."""

    def mm(self, lhs, rhs):
        lhs_dims = self.shape_of(lhs)
        rhs_dims = self.shape_of(rhs)
        if len(lhs_dims) != 2 or len(rhs_dims) != 2:
            raise NotImplementedError("aten.mm requires two rank-2 operands")
        if not self.rules._same_dim(lhs_dims[-1], rhs_dims[-2]):
            raise ValueError("aten.mm contracting dimensions must match")

        callee = self.world.annex(torch_dialect.linalg.mm.value)
        callee = self.world.app(callee, self._torch_semantics(lhs))
        callee = self._apply_grouped(callee, [lhs_dims[0], lhs_dims[1], rhs_dims[1]])
        return self.world.app(callee, self.world.tuple([lhs, rhs]))

    def addmm(self, self_tensor, mat1, mat2, *, beta=1, alpha=1):
        self_dims = self.shape_of(self_tensor)
        mat1_dims = self.shape_of(mat1)
        mat2_dims = self.shape_of(mat2)
        if len(mat1_dims) != 2 or len(mat2_dims) != 2:
            raise NotImplementedError("aten.addmm requires two matrix operands")
        if len(self_dims) > 2:
            raise ValueError("aten.addmm self must be broadcastable to a matrix")
        if not self.rules._same_dim(mat1_dims[1], mat2_dims[0]):
            raise ValueError("aten.addmm contracting dimensions must match")

        physical_axes = list(range(len(self_dims)))
        physical_self_dims = [self_dims[axis] for axis in physical_axes]
        output_offset = 2 - len(self_dims)
        idx2 = self.world.type_idx(self._lit_nat(2))
        broadcast_dims = self.world.tuple(
            [self.world.lit(idx2, output_offset + axis) for axis in physical_axes]
        )

        m, k, n = mat1_dims[0], mat1_dims[1], mat2_dims[1]
        elem_type = self._tensor_element_type(mat1)
        callee = self.world.annex(torch_dialect.linalg.addmm.value)
        callee = self.world.app(callee, self._torch_semantics(mat1))
        callee = self._apply_grouped(
            callee, [self._lit_nat(len(physical_self_dims)), m, k, n]
        )
        callee = self.world.app(
            callee, self.world.tuple([self.world.tuple(physical_self_dims), broadcast_dims])
        )
        callee = self.world.app(
            callee, self.world.tuple([self_tensor, mat1, mat2])
        )
        return self.world.app(
            callee,
            self.world.tuple(
                [self._float_lit(elem_type, beta), self._float_lit(elem_type, alpha)]
            ),
        )

    def matmul(self, lhs, rhs):
        lhs_dims = list(self.shape_of(lhs))
        rhs_dims = list(self.shape_of(rhs))
        self.rules.matmul_shape(lhs_dims, rhs_dims)
        callee = self.world.annex(torch_dialect.linalg.matmul.value)
        callee = self.world.app(callee, self._torch_semantics(lhs))
        callee = self._apply_grouped(
            callee,
            [
                self._lit_nat(len(lhs_dims)),
                self._lit_nat(len(rhs_dims)),
                self.world.tuple(lhs_dims),
                self.world.tuple(rhs_dims),
            ],
        )
        return self.world.app(callee, self.world.tuple([lhs, rhs]))

    def bmm(self, lhs, rhs):
        lhs_dims = list(self.shape_of(lhs))
        rhs_dims = list(self.shape_of(rhs))
        if len(lhs_dims) != 3 or len(rhs_dims) != 3:
            return self.matmul(lhs, rhs)

        batch, rows, contract = lhs_dims
        rhs_batch, rhs_contract, cols = rhs_dims
        if not self.rules._same_dim(batch, rhs_batch):
            raise ValueError("aten.bmm batch dimensions must match")
        if not self.rules._same_dim(contract, rhs_contract):
            raise ValueError("aten.bmm contracting dimensions must match")

        callee = self.world.annex(torch_dialect.linalg.bmm.value)
        callee = self.world.app(callee, self._torch_semantics(lhs))
        callee = self._apply_grouped(callee, [batch, rows, contract, cols])
        return self.world.app(callee, self.world.tuple([lhs, rhs]))

    def linear(self, input, weight, bias=None):
        input_dims = self.shape_of(input)
        weight_dims = self.shape_of(weight)
        if len(input_dims) < 2 or len(weight_dims) != 2:
            raise NotImplementedError("linear requires input rank >= 2 and 2D weight")

        in_features = input_dims[-1]
        out_features = weight_dims[0]
        if not self.rules._same_dim(weight_dims[1], in_features):
            raise NotImplementedError("linear weight in_features must match input features")

        batch_dims = input_dims[:-1]
        elem_t = self._tensor_element_type(input)
        callee = self.world.annex(torch_dialect.linalg.linear.value)
        callee = self.world.app(callee, self._torch_semantics(input))
        callee = self._apply_grouped(
            callee, [self._lit_nat(len(batch_dims)), in_features, out_features]
        )
        callee = self.world.app(callee, self.world.tuple(batch_dims))
        callee = self.world.app(callee, self.world.tuple([input, weight]))
        if bias is None:
            bias_t = self.tensor_type([out_features], elem_t)
            optional_bias = self._opt_none(bias_t)
        else:
            optional_bias = self._opt_some(bias)
        return self.world.app(callee, optional_bias)

    def _triangular(self, input, diagonal, op, name):
        dims = list(self.shape_of(input))
        elem_type = self._tensor_element_type(input)
        if elem_type == self.F32:
            zero = self._f32_float_lit(0.0)
        elif elem_type == self.I64:
            zero = self.world.lit(self.I64, 0)
        elif elem_type == self.Bool:
            zero = self.world.lit_ff()
        else:
            raise NotImplementedError(
                f"{name} with element type {elem_type} is not implemented"
            )
        if isinstance(diagonal, int):
            diagonal = lit_i64(self.world, diagonal)

        callee = self.world.annex(op.value)
        callee = self._apply_grouped(
            callee,
            [elem_type, self._lit_nat(len(dims)), self.world.tuple(dims)],
        )
        callee = self.world.app(callee, self.world.tuple([zero, diagonal]))
        return self.world.app(callee, input)

    def triu(self, input, diagonal=0):
        return self._triangular(input, diagonal, torch_dialect.linalg.triu, "triu")

    def tril(self, input, diagonal=0):
        return self._triangular(input, diagonal, torch_dialect.linalg.tril, "tril")
