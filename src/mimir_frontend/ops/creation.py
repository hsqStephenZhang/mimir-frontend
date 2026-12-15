"""Tensor creation, cloning, filling, arange, and metadata assertions."""

from __future__ import annotations

import mim
from mim._plugins.tensor import tensor
from mim._plugins.torch import torch as torch_dialect
import torch

from ..ir import lit_i64


class CreationOpsMixin:
    """Tensor allocation, constant initialization, and metadata verification."""

    def full(self, shape, fill_value, dtype=None):
        if dtype is None:
            dtype = torch.float32

        if dtype in (torch.float32, torch.float, None):
            elem_type = self.F32
            scalar_def = self._f32_float_lit(float(fill_value))
        elif dtype == torch.bool:
            elem_type = self.Bool
            scalar_def = self.world.lit_tt() if fill_value else self.world.lit_ff()
        elif dtype in (torch.int64, torch.long):
            elem_type = self.I64
            scalar_def = lit_i64(self.world, int(fill_value))
        else:
            raise NotImplementedError(f"full with dtype {dtype} is not implemented")

        out_shape_tuple, out_rank_val = self._extract_shape(shape)
        if out_rank_val == 0:
            return scalar_def
        callee = self.world.annex(torch_dialect.creation.full.value)
        callee = self._apply_grouped(callee, [elem_type, self._lit_nat(out_rank_val)])
        return self.world.app(callee, [out_shape_tuple, scalar_def])

    def zeros_like(self, reference, dtype):
        result = self.full(self.shape_of(reference), 0, dtype=dtype)
        self._provenance.known_zeros.add(result)
        return result

    def empty_strided(
        self, shape, stride, dtype=None, layout=None, device=None, pin_memory=None
    ):
        if dtype not in (None, torch.float32, torch.float):
            raise NotImplementedError(f"empty_strided with dtype {dtype} is not implemented")
        if layout not in (None, torch.strided):
            raise NotImplementedError("empty_strided currently supports strided layout only")
        if device is not None and torch.device(device).type != "cpu":
            raise NotImplementedError("empty_strided currently supports CPU tensors only")
        if pin_memory not in (None, False):
            raise NotImplementedError("empty_strided pin_memory=True is not implemented")

        expected_stride = []
        running = 1
        for dim in reversed(shape):
            expected_stride.append(running)
            if not isinstance(dim, int):
                raise NotImplementedError(
                    "dynamic non-contiguous strides are not represented yet"
                )
            running *= dim
        expected_stride.reverse()
        if list(stride) != expected_stride:
            raise NotImplementedError(
                "empty_strided currently supports contiguous row-major strides only"
            )

        shape_tuple, rank_value = self._extract_shape(shape)
        stride_tuple, _ = self._extract_shape(stride)
        callee = self.world.annex(torch_dialect.creation.empty_strided.value)
        callee = self._apply_grouped(callee, [self.F32, self._lit_nat(rank_value)])
        return self.world.app(callee, self.world.tuple([shape_tuple, stride_tuple]))

    def scalar_tensor(
        self, value, dtype=None, layout=None, device=None, pin_memory=None
    ):
        if layout not in (None, torch.strided):
            raise NotImplementedError("scalar_tensor requires strided layout")
        if device is not None and torch.device(device).type != "cpu":
            raise NotImplementedError("scalar_tensor currently supports CPU only")
        if pin_memory not in (None, False):
            raise NotImplementedError("scalar_tensor pin_memory=True is unsupported")

        if dtype in (None, torch.float32, torch.float):
            elem_type = self.F32
            scalar = self._f32_float_lit(float(value))
        elif dtype in (torch.int64, torch.long):
            elem_type = self.I64
            scalar = lit_i64(self.world, int(value))
        elif dtype == torch.bool:
            elem_type = self.Bool
            scalar = self.world.lit_tt() if value else self.world.lit_ff()
        else:
            raise NotImplementedError(
                f"scalar_tensor with dtype {dtype} is not implemented"
            )

        callee = self.world.annex(torch_dialect.creation.scalar_tensor.value)
        return self.world.app(self.world.app(callee, elem_type), scalar)

    def scalar_value(self, value):
        """Extract a rank-0 tensor's element at the native function boundary."""
        parts = self.tensor_type_parts(value.type())
        if parts is None or parts[0]:
            return value
        item = self.world.app(self.world.annex(tensor.item.value), parts[1])
        return self.world.app(item, value)

    def fill_scalar(self, input, value):
        dims = self.shape_of(input)
        elem_type = self._tensor_element_type(input)
        if elem_type == self.F32:
            scalar = self._f32_float_lit(float(value))
        elif elem_type == self.Bool:
            scalar = self.world.lit_tt() if value else self.world.lit_ff()
        else:
            raise NotImplementedError(
                "fill.Scalar currently supports float32 and bool tensors"
            )
        callee = self.world.annex(torch_dialect.creation.fill_scalar.value)
        callee = self._apply_grouped(
            callee, [elem_type, self._lit_nat(len(dims)), self.world.tuple(dims)]
        )
        return self.world.app(callee, self.world.tuple([input, scalar]))

    def arange(
        self, start, end=None, step=1, dtype=None, layout=None, device=None, pin_memory=None
    ):
        if end is None:
            start, end = 0, start
        if not all(isinstance(value, int) for value in (start, end, step)):
            raise NotImplementedError("arange currently requires integer scalar bounds")
        if step == 0:
            raise ValueError("arange step must be nonzero")
        if dtype not in (None, torch.int64, torch.long):
            raise NotImplementedError(
                "arange currently supports the integer-default/int64 dtype"
            )
        if layout not in (None, torch.strided):
            raise NotImplementedError("arange currently supports strided layout only")
        if device is not None and torch.device(device).type != "cpu":
            raise NotImplementedError("arange currently supports CPU tensors only")
        if pin_memory not in (None, False):
            raise NotImplementedError("arange pin_memory=True is not implemented")

        size = len(range(start, end, step))
        callee = self.world.annex(torch_dialect.creation.arange_i64.value)
        callee = self.world.app(callee, self._lit_nat(size))
        return self.world.app(
            callee,
            self.world.tuple(
                [
                    self.world.lit(self.I64, start),
                    self.world.lit(self.I64, end),
                    self.world.lit(self.I64, step),
                ]
            ),
        )

    def clone(self, x):
        dims = self.shape_of(x)
        callee = self.world.annex(torch_dialect.creation.clone.value)
        callee = self._apply_grouped(
            callee,
            [self._tensor_element_type(x), self._lit_nat(len(dims)), self.world.tuple(dims)],
        )
        return self.world.app(callee, x)

    def copy(self, x):
        return x

    def assert_tensor_metadata(
        self, tensor_def, size=None, stride=None, dtype=None, device=None, layout=None
    ):
        actual_dims = self.shape_of(tensor_def)

        actual_type = self._tensor_element_type(tensor_def)
        expected_type = {
            torch.float32: self.F32,
            torch.int64: self.I64,
        }.get(dtype, actual_type if dtype is None else None)
        if expected_type is None or actual_type != expected_type:
            raise NotImplementedError(
                f"_assert_tensor_metadata dtype {dtype} does not match the tensor element type"
            )
        if device is not None and torch.device(device).type != "cpu":
            raise NotImplementedError(
                "_assert_tensor_metadata currently supports CPU tensors only"
            )
        if layout is not None and layout is not torch.strided:
            raise NotImplementedError(
                "_assert_tensor_metadata currently supports strided layout only"
            )

        if stride is not None:
            expected_stride = []
            running = 1
            for dim in reversed(actual_dims):
                expected_stride.append(running)
                if not isinstance(dim, mim.Lit):
                    raise NotImplementedError(
                        "dynamic _assert_tensor_metadata stride checks are not represented yet"
                    )
                running *= dim.get_nat()
            expected_stride.reverse()
            if list(stride) != expected_stride:
                raise ValueError(
                    f"_assert_tensor_metadata stride mismatch: expected {expected_stride}, got {list(stride)}"
                )

        if size is None:
            return self.world.lit_tt()
        if len(size) != len(actual_dims):
            raise ValueError(
                f"_assert_tensor_metadata rank mismatch: expected {len(size)}, got {len(actual_dims)}"
            )

        expected_dims = [
            self._lit_nat(dim) if isinstance(dim, int) else dim for dim in size
        ]
        rank = self._lit_nat(len(actual_dims))
        callee = self.world.annex(torch_dialect.metadata.assert_tensor_metadata.value)
        callee = self.world.app(callee, rank)
        return self.world.app(
            callee,
            self.world.tuple([
                self.world.tuple(actual_dims),
                self.world.tuple(expected_dims),
            ]),
        )
