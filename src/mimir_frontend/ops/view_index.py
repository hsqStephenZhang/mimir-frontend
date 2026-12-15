"""Shape views, layout permutations, slicing, concatenation, scans, and indexing."""

from __future__ import annotations

import mim
from mim._plugins.core import core
from mim._plugins.torch import torch as torch_dialect
import torch

from ..ir import lit_i64


class ViewIndexOpsMixin:
    """Broadcast/reshape/permute, slice/cat/stack/split, scans, and gather/scatter."""

    def expand(self, input, shape):
        in_dims = self.shape_of(input)
        physical_axes = list(range(len(in_dims)))
        physical_dims = [in_dims[i] for i in physical_axes]
        in_rank_val = len(physical_dims)

        shape = list(shape)
        out_rank_val = len(shape)
        logical_rank_offset = out_rank_val - len(in_dims)
        resolved_shape = []
        for i, dim in enumerate(shape):
            if not (isinstance(dim, int) and dim == -1):
                resolved_shape.append(dim)
                continue
            input_index = i - logical_rank_offset
            if input_index < 0 or input_index >= len(in_dims):
                raise ValueError(
                    f"cannot infer expand dimension {i} from input rank {len(in_dims)}"
                )
            resolved_shape.append(in_dims[input_index])

        shape = resolved_shape
        out_shape_tuple, _ = self._extract_shape(shape)
        out_rank = self._lit_nat(len(shape))
        in_rank = self._lit_nat(in_rank_val)
        in_shape_tuple = self.world.tuple(physical_dims)
        elem_type = self._tensor_element_type(input)

        if in_rank_val == 0:
            scalar = self.scalar_value(input)
            callee = self.world.annex(torch_dialect.creation.full.value)
            callee = self._apply_grouped(callee, [elem_type, out_rank])
            return self.world.app(callee, [out_shape_tuple, scalar])

        if in_dims == shape:
            return input

        idx_t = self.world.type_idx(out_rank)
        mapped_axes = [logical_rank_offset + i for i in physical_axes]
        if any(axis < 0 or axis >= out_rank_val for axis in mapped_axes):
            raise ValueError(
                f"broadcast axis mismatch: input={len(in_dims)}:{physical_axes}, "
                f"output={len(shape)}, offset={logical_rank_offset}"
            )
        index_tuple = self.world.tuple([self.world.lit(idx_t, i) for i in mapped_axes])
        callee = self.world.annex(torch_dialect.shape.expand.value)
        callee = self._apply_grouped(callee, [elem_type, in_rank, out_rank])
        callee = self.world.app(callee, [in_shape_tuple, out_shape_tuple])
        return self.world.app(callee, [input, index_tuple])

    def flip(self, input, dims):
        logical_shape = list(self.shape_of(input))
        logical_rank = len(logical_shape)
        dims = [dims] if isinstance(dims, int) else list(dims)
        canonical = [dim + logical_rank if dim < 0 else dim for dim in dims]
        valid = (
            all(0 <= dim < logical_rank for dim in canonical)
            and len(set(canonical)) == len(canonical)
        )
        if valid and len(canonical) == 1:
            cumsum = self._provenance.cumsum.get(input)
            if cumsum is not None:
                cumsum_input, cumsum_dim, dtype = cumsum
                inner_flip = self._provenance.flip.get(cumsum_input)
                if (
                    cumsum_dim == canonical[0]
                    and inner_flip is not None
                    and inner_flip[1] == tuple(canonical)
                ):
                    return self.cumsum(
                        inner_flip[0], cumsum_dim, dtype=dtype, reverse=True
                    )
        physical_axes = list(range(len(logical_shape)))
        if valid:
            physical_dims = [
                physical_axes.index(dim)
                for dim in canonical
                if dim in physical_axes
            ]
            if not physical_dims:
                return input
        else:
            physical_dims = [len(logical_shape)] * max(1, len(dims))

        elem_type = self._tensor_element_type(input)
        callee = self.world.annex(torch_dialect.indexing.flip.value)
        callee = self._apply_grouped(
            callee,
            [
                elem_type,
                self._lit_nat(len(logical_shape)),
                self._lit_nat(len(physical_dims)),
                self.world.tuple(logical_shape),
            ],
        )
        callee = self.world.app(
            callee,
            self.world.tuple([lit_i64(self.world, dim) for dim in physical_dims]),
        )
        result = self.world.app(callee, input)
        if valid:
            self._provenance.flip[result] = (input, tuple(canonical))
        return result

    def narrow(self, input, dim, start, length):
        logical_shape = list(self.shape_of(input))
        logical_rank = len(logical_shape)
        if not isinstance(dim, int):
            raise NotImplementedError("dynamic narrow dim is not implemented")
        canonical = dim + logical_rank if dim < 0 else dim
        physical_axes = list(range(len(logical_shape)))
        if 0 <= canonical < logical_rank and canonical in physical_axes:
            physical_dim = physical_axes.index(canonical)
        else:
            physical_dim = len(logical_shape)

        elem_type = self._tensor_element_type(input)
        callee = self.world.annex(torch_dialect.indexing.narrow.value)
        callee = self._apply_grouped(
            callee,
            [
                elem_type,
                self._lit_nat(len(logical_shape)),
                self.world.tuple(logical_shape),
            ],
        )
        provenance_start = start
        provenance_length = length
        start = lit_i64(self.world, start) if isinstance(start, int) else start
        length = self._to_nat(length)
        callee = self.world.app(
            callee,
            self.world.tuple(
                [lit_i64(self.world, physical_dim), start, length]
            ),
        )
        result = self.world.app(callee, input)
        if 0 <= canonical < logical_rank:
            self._provenance.narrow[result] = (
                input,
                canonical,
                provenance_start,
                provenance_length,
            )
        return result

    def repeat(self, x, repeats):
        in_dims = self.shape_of(x)
        repeats = list(repeats)
        if len(repeats) < len(in_dims):
            raise ValueError(
                f"repeat dimensions ({len(repeats)}) cannot be fewer than "
                f"input dimensions ({len(in_dims)})"
            )
        aligned_dims = [self._lit_nat(1)] * (len(repeats) - len(in_dims)) + in_dims
        if len(aligned_dims) != len(in_dims):
            x = self.reshape(x, aligned_dims)
        repeat_defs = [
            value if isinstance(value, mim.Def) else self._lit_nat(value)
            for value in repeats
        ]

        rank = self._lit_nat(len(repeats))
        in_shape_tuple = self.world.tuple(aligned_dims)
        callee = self.world.annex(torch_dialect.shape.repeat.value)
        elem_t = self._tensor_element_type(x)
        callee = self._apply_grouped(callee, [elem_t, rank, in_shape_tuple])
        callee = self.world.app(callee, self.world.tuple(repeat_defs))
        return self.world.app(callee, x)

    def pad(self, x, padding, *, mode="constant", value=None):
        if mode != "constant":
            raise NotImplementedError("pad currently supports constant mode only")
        padding = list(padding)
        if not padding or len(padding) % 2 != 0:
            raise ValueError("pad expects a non-empty even-length padding list")
        if not all(isinstance(width, int) and width >= 0 for width in padding):
            raise NotImplementedError(
                "pad currently requires static nonnegative widths"
            )
        in_dims = self.shape_of(x)
        rank = len(in_dims)
        padded_rank = len(padding) // 2
        if padded_rank > rank:
            raise ValueError("pad length must not exceed input rank")

        elem_type = self._tensor_element_type(x)
        if value is None:
            value = 0
        if elem_type in (self.F32, self.F64):
            scalar = self._float_lit(elem_type, value)
        elif elem_type == self.I64:
            scalar = lit_i64(self.world, int(value))
        elif elem_type == self.Bool:
            scalar = self.world.lit_bool(bool(value))
        else:
            raise NotImplementedError(f"pad value for element type {elem_type}")

        callee = self.world.annex(torch_dialect.creation.constant_pad.value)
        callee = self._apply_grouped(
            callee,
            [
                elem_type,
                self._lit_nat(rank),
                self._lit_nat(padded_rank),
                self.world.tuple(in_dims),
            ],
        )
        pad_tuple = self.world.tuple([self._lit_nat(width) for width in padding])
        result = self.world.app(callee, self.world.tuple([pad_tuple, scalar]))
        return self.world.app(result, x)

    # Scans & differences
    def diff(self, input, *, n=1, dim=-1, prepend=None, append=None):
        if append is not None:
            raise NotImplementedError("torch.diff append is not implemented")
        input_dims = self.shape_of(input)
        rank_val = len(input_dims)
        canonical_dim = dim + rank_val if dim < 0 else dim
        if canonical_dim < 0 or canonical_dim >= rank_val:
            raise ValueError(f"torch.diff dim {dim} is out of range for rank {rank_val}")
        if prepend is None:
            prepend = self.slice(input, canonical_dim, 0, 0)
        prepend_dims = self.shape_of(prepend)
        if len(prepend_dims) != rank_val:
            raise ValueError("torch.diff prepend rank must match input rank")

        physical_axes = list(range(len(input_dims)))
        if canonical_dim not in physical_axes:
            raise NotImplementedError("torch.diff over a folded singleton axis")
        physical_input_dims = [input_dims[axis] for axis in physical_axes]
        physical_prepend_dims = [prepend_dims[axis] for axis in physical_axes]
        physical_dim = physical_axes.index(canonical_dim)

        elem_type = self._tensor_element_type(input)
        name = "scan.diff_i64" if elem_type == self.I64 else "scan.diff"
        callee = self.world.annex(self._torch_annex_id(name))
        if elem_type != self.I64:
            callee = self.world.app(callee, self._torch_semantics(input))
        callee = self._apply_grouped(
            callee,
            [
                self._lit_nat(len(physical_input_dims)),
                self.world.tuple(physical_input_dims),
                self.world.tuple(physical_prepend_dims),
            ],
        )
        callee = self.world.app(
            callee,
            self.world.tuple([self._lit_nat(n), lit_i64(self.world, physical_dim)]),
        )
        return self.world.app(callee, self.world.tuple([input, prepend]))

    def cumsum(self, input, dim, *, dtype=None, reverse=False):
        elem_type = self._tensor_element_type(input)
        boolean_input = elem_type == self.Bool
        if boolean_input:
            if dtype not in (None, torch.int64, torch.long):
                raise NotImplementedError(
                    f"boolean cumsum only supports the default int64 result, got {dtype}"
                )
        elif dtype not in (None, torch.float32, torch.float):
            raise NotImplementedError(
                f"floating cumsum dtype conversion to {dtype} is not implemented"
            )
        dims = self.shape_of(input)
        rank_val = len(dims)
        canonical_dim = dim + rank_val if dim < 0 else dim
        if canonical_dim < 0 or canonical_dim >= rank_val:
            raise ValueError(f"cumsum dim {dim} is out of range for rank {rank_val}")
        physical_axes = list(range(len(dims)))
        if canonical_dim not in physical_axes:
            if boolean_input:
                raise NotImplementedError("boolean cumsum over a folded singleton axis")
            return input
        physical_dims = [dims[axis] for axis in physical_axes]
        physical_dim = physical_axes.index(canonical_dim)
        if reverse and (boolean_input or len(physical_dims) != 2):
            raise NotImplementedError(
                "reverse cumsum currently requires a rank-2 floating tensor"
            )
        if len(physical_dims) not in (1, 2):
            raise NotImplementedError("cumsum currently supports physical rank 1 or 2")
        scan_dims = (
            physical_dims
            if len(physical_dims) == 2
            else [self._lit_nat(1), physical_dims[0]]
        )
        scan_dim = physical_dim if len(physical_dims) == 2 else 1
        if boolean_input:
            callee = self.world.annex(torch_dialect.scan.cumsum_bool_i64.value)
            callee = self._apply_grouped(callee, scan_dims)
            callee = self.world.app(callee, lit_i64(self.world, scan_dim))
        else:
            op = (
                torch_dialect.scan.cumsum_2d_direction
                if reverse
                else torch_dialect.scan.cumsum_2d
            )
            callee = self.world.annex(op.value)
            callee = self.world.app(
                callee, self._torch_semantics(input, floating=True)
            )
            callee = self._apply_grouped(callee, scan_dims)
            if reverse:
                callee = self.world.app(
                    callee,
                    self.world.tuple(
                        [lit_i64(self.world, scan_dim), self.world.lit_tt()]
                    ),
                )
            else:
                callee = self.world.app(callee, lit_i64(self.world, scan_dim))
        result = self.world.app(callee, input)
        if not reverse:
            self._provenance.cumsum[result] = (input, canonical_dim, dtype)
        return result

    def _exclusive_cumsum_2d(self, input, logical_dim, dtype=None):
        if dtype not in (None, torch.float32, torch.float):
            raise NotImplementedError(
                "exclusive cumsum dtype conversion is not implemented"
            )
        dims = self.shape_of(input)
        physical_axes = list(range(len(dims)))
        physical_dims = [dims[axis] for axis in physical_axes]
        if len(physical_dims) != 2 or logical_dim not in physical_axes:
            raise NotImplementedError(
                "exclusive cumsum currently requires physical rank 2"
            )
        callee = self.world.annex(torch_dialect.scan.cumsum_exclusive_2d.value)
        callee = self.world.app(
            callee, self._torch_semantics(input, floating=True)
        )
        callee = self._apply_grouped(callee, physical_dims)
        callee = self.world.app(
            callee, lit_i64(self.world, physical_axes.index(logical_dim))
        )
        return self.world.app(callee, input)

    def cumprod(self, input, dim, *, dtype=None):
        if dtype is not None:
            raise NotImplementedError("cumprod dtype conversion is not implemented")
        dims = self.shape_of(input)
        rank = len(dims)
        canonical_dim = dim + rank if dim < 0 else dim
        if canonical_dim < 0 or canonical_dim >= rank:
            raise ValueError(f"cumprod dim {dim} is out of range for rank {rank}")
        physical_axes = list(range(len(dims)))
        if canonical_dim not in physical_axes:
            return input
        physical_dims = [dims[axis] for axis in physical_axes]
        physical_dim = physical_axes.index(canonical_dim)
        if len(physical_dims) not in (1, 2):
            raise NotImplementedError("cumprod currently supports physical rank 1 or 2")
        scan_dims = (
            physical_dims
            if len(physical_dims) == 2
            else [self._lit_nat(1), physical_dims[0]]
        )
        scan_dim = physical_dim if len(physical_dims) == 2 else 1
        callee = self.world.annex(torch_dialect.scan.cumprod_2d.value)
        callee = self.world.app(callee, self._torch_semantics(input, floating=True))
        callee = self._apply_grouped(callee, scan_dims)
        result = self.world.app(callee, lit_i64(self.world, scan_dim))
        return self.world.app(result, input)

    # Indexing & sliding windows
    def roll(self, input, shifts, dims=None):
        if dims is None:
            raise NotImplementedError("roll without dims is not implemented")
        shift_values = [shifts] if isinstance(shifts, int) else list(shifts)
        dim_values = [dims] if isinstance(dims, int) else list(dims)
        if len(shift_values) != len(dim_values):
            raise ValueError("roll expects shifts and dims to have equal length")
        if not all(isinstance(value, int) for value in shift_values + dim_values):
            raise NotImplementedError("roll currently requires static shifts and dims")

        shape = self.shape_of(input)
        rank = len(shape)
        normalized_shifts = []
        for shift, dim in zip(shift_values, dim_values):
            canonical = dim + rank if dim < 0 else dim
            if canonical < 0 or canonical >= rank:
                raise IndexError(f"roll dim {dim} is out of range for rank {rank}")
            extent = shape[canonical]
            if not isinstance(extent, mim.Lit):
                raise NotImplementedError(
                    "roll currently requires static extents on rolled dimensions"
                )
            extent_value = extent.get_nat()
            normalized_shifts.append(0 if extent_value == 0 else shift % extent_value)

        callee = self.world.annex(torch_dialect.indexing.roll.value)
        callee = self._apply_grouped(
            callee,
            [
                self._tensor_element_type(input),
                self._lit_nat(rank),
                self._lit_nat(len(dim_values)),
                self.world.tuple(shape),
            ],
        )
        params = self.world.tuple([
            self.world.tuple([self._lit_nat(value) for value in normalized_shifts]),
            self.world.tuple([lit_i64(self.world, value) for value in dim_values]),
        ])
        return self.world.app(self.world.app(callee, params), input)

    def unfold(self, input, dimension, size, step):
        if not all(isinstance(value, int) for value in (dimension, size, step)):
            raise NotImplementedError(
                "unfold currently requires static dimension, size, and step"
            )
        shape = self.shape_of(input)
        rank = len(shape)
        if rank == 0:
            raise NotImplementedError("unfold on a scalar tensor is not implemented")
        canonical = dimension + rank if dimension < 0 else dimension
        if canonical < 0 or canonical >= rank:
            raise IndexError(
                f"unfold dimension {dimension} is out of range for rank {rank}"
            )
        if step <= 0:
            raise ValueError("unfold step must be positive")
        extent = shape[canonical]
        if isinstance(extent, mim.Lit) and size > extent.get_nat():
            raise ValueError("unfold size must not exceed the selected extent")

        callee = self.world.annex(torch_dialect.indexing.unfold.value)
        callee = self._apply_grouped(
            callee,
            [
                self._tensor_element_type(input),
                self._lit_nat(rank),
                self.world.tuple(shape),
            ],
        )
        params = self.world.tuple([
            lit_i64(self.world, dimension),
            self._lit_nat(size),
            self._lit_nat(step),
        ])
        return self.world.app(self.world.app(callee, params), input)

    def gather(self, input, index, dim=0):
        input_dims = self.shape_of(input)
        index_dims = self.shape_of(index)
        elem_t = self._tensor_element_type(input)
        rank = self._lit_nat(len(input_dims))
        dimension = dim if isinstance(dim, mim.Def) else lit_i64(self.world, dim)
        callee = self.world.annex(torch_dialect.indexing.gather.value)
        callee = self._apply_grouped(
            callee,
            [
                elem_t,
                rank,
                self.world.tuple(input_dims),
                self.world.tuple(index_dims),
            ],
        )
        callee = self.world.app(callee, dimension)
        return self.world.app(callee, [input, index])

    def index_tensor(self, input, index):
        input_dims = self.shape_of(input)
        index_dims = self.shape_of(index)
        if not index_dims:
            return self.select(input, 0, index)
        if len(input_dims) < 1:
            raise NotImplementedError("aten.index.Tensor requires tensor input")
        if len(input_dims) == 2 and self._tensor_element_type(index) == self.I64:
            return self.embedding(input, index)

        output_dims = index_dims + input_dims[1:]
        prefix_dims = index_dims[:-1]
        input_aligned_dims = [self._lit_nat(1)] * len(prefix_dims) + input_dims
        input = self.reshape(input, input_aligned_dims)
        input = self.expand(input, prefix_dims + input_dims)
        gather_index = index
        for _ in input_dims[1:]:
            gather_index = self.unsqueeze(gather_index, -1)
        gather_index = self.expand(gather_index, output_dims)
        return self.gather(input, gather_index, dim=len(prefix_dims))

    def index_2d(self, input, rows, columns):
        input_dims = self.shape_of(input)
        if len(input_dims) != 2:
            raise ValueError("index_2d expects a rank-2 input")
        if self._tensor_element_type(rows) != self.I64:
            raise TypeError("index_2d row indices must be int64")
        if self._tensor_element_type(columns) != self.I64:
            raise TypeError("index_2d column indices must be int64")
        output_dims = self.rules.broadcast_shape(
            self.shape_of(rows), self.shape_of(columns)
        )
        if self.shape_of(rows) != output_dims:
            rows = self.expand(rows, output_dims)
        if self.shape_of(columns) != output_dims:
            columns = self.expand(columns, output_dims)

        callee = self.world.annex(torch_dialect.indexing.index_2d.value)
        callee = self._apply_grouped(
            callee,
            [
                self._tensor_element_type(input),
                input_dims[0],
                input_dims[1],
                self._lit_nat(len(output_dims)),
                self.world.tuple(output_dims),
            ],
        )
        return self.world.app(callee, self.world.tuple([input, rows, columns]))

    def scatter_src(self, input, dim, index, src):
        input_dims = self.shape_of(input)
        index_dims = self.shape_of(index)
        src_dims = self.shape_of(src)
        elem_t = self._tensor_element_type(input)
        rank = self._lit_nat(len(input_dims))
        dimension = dim if isinstance(dim, mim.Def) else lit_i64(self.world, dim)
        callee = self.world.annex(torch_dialect.indexing.scatter_src.value)
        callee = self._apply_grouped(
            callee,
            [
                elem_t,
                rank,
                self.world.tuple(input_dims),
                self.world.tuple(index_dims),
                self.world.tuple(src_dims),
            ],
        )
        callee = self.world.app(callee, dimension)
        return self.world.app(callee, [input, index, src])

    def scatter_value(self, input, dim, index, value):
        input_dims = self.shape_of(input)
        index_dims = self.shape_of(index)
        elem_t = self._tensor_element_type(input)
        rank = self._lit_nat(len(input_dims))
        dimension = dim if isinstance(dim, mim.Def) else lit_i64(self.world, dim)
        if isinstance(value, mim.Def):
            scalar = value
        elif elem_t == self.I64:
            scalar = lit_i64(self.world, int(value))
        else:
            scalar = self._float_lit(elem_t, value)
        callee = self.world.annex(torch_dialect.indexing.scatter_value.value)
        callee = self._apply_grouped(
            callee,
            [
                elem_t,
                rank,
                self.world.tuple(input_dims),
                self.world.tuple(index_dims),
            ],
        )
        callee = self.world.app(callee, self.world.tuple([dimension, scalar]))
        return self.world.app(callee, self.world.tuple([input, index]))

    # Reshape, slice, concat, permute
    def _normalize_reshape_shape(self, x, shape):
        in_dims = self.shape_of(x)
        out_dims = list(shape)
        infer_positions = [
            i for i, dim in enumerate(out_dims) if isinstance(dim, int) and dim == -1
        ]
        if not infer_positions:
            return out_dims
        if len(infer_positions) > 1:
            raise ValueError("reshape can only infer one dimension")

        known_dims = [
            dim for dim in out_dims if not (isinstance(dim, int) and dim == -1)
        ]
        inferred = self._nat_binop(
            core.nat.div, self._nat_product(in_dims), self._nat_product(known_dims)
        )
        out_dims[infer_positions[0]] = inferred
        return out_dims

    def reshape(self, x, shape):
        shape = self._normalize_reshape_shape(x, shape)
        in_dims = self.shape_of(x)
        in_rank = self._lit_nat(len(in_dims))
        out_shape_tuple, out_rank_val = self._extract_shape(shape)
        out_rank = self._lit_nat(out_rank_val)
        callee = self.world.annex(torch_dialect.shape.reshape.value)
        callee = self._apply_grouped(
            callee, [self._tensor_element_type(x), in_rank, out_rank]
        )
        callee = self.world.app(callee, [self.world.tuple(in_dims), out_shape_tuple])
        return self.world.app(callee, x)

    def view(self, x, shape):
        return self.reshape(x, shape)

    def flatten(self, x, start_dim=0, end_dim=-1):
        in_dims = self.shape_of(x)
        rank = len(in_dims)
        if start_dim < 0:
            start_dim += rank
        if end_dim < 0:
            end_dim += rank
        if start_dim < 0 or end_dim >= rank or start_dim > end_dim:
            raise ValueError(
                f"invalid flatten dims start_dim={start_dim}, end_dim={end_dim}, rank={rank}"
            )

        out_dims = (
            in_dims[:start_dim]
            + [self._nat_product(in_dims[start_dim : end_dim + 1])]
            + in_dims[end_dim + 1 :]
        )
        return self.reshape(x, out_dims)

    def _canonical_index(self, extent, index):
        if not isinstance(index, int) or index >= 0:
            return index
        extent_val = self.rules._dim_literal_value(extent)
        if extent_val is None:
            raise NotImplementedError(
                "negative index into a dynamic dimension is not supported"
            )
        return max(0, index + extent_val)

    def slice(self, x, dim, start, end, step=1):
        in_dims = self.shape_of(x)
        rank_val = len(in_dims)

        if dim < 0:
            dim += rank_val

        start = self._canonical_index(in_dims[dim], start)
        end = self._canonical_index(in_dims[dim], end)

        out_dims = self.rules.slice_shape(in_dims, dim, start, end, step)

        starts = [self._lit_nat(0)] * rank_val
        steps = [self._lit_nat(1)] * rank_val

        starts[dim] = self._lit_nat(start) if isinstance(start, int) else start
        steps[dim] = (
            self._lit_nat(step)
            if isinstance(step, int)
            else (self._lit_nat(1) if step is None else step)
        )

        callee = self.world.annex(torch_dialect.indexing.slice.value)
        callee = self._apply_grouped(
            callee, [self._tensor_element_type(x), self._lit_nat(rank_val)]
        )
        callee = self.world.app(
            callee,
            [
                self.world.tuple(in_dims),
                self.world.tuple(starts),
                self.world.tuple(steps),
                self.world.tuple(out_dims),
            ],
        )
        return self.world.app(callee, x)

    def _match_exclusive_cumsum_cat(self, tensors, dims_list, dim):
        if len(tensors) != 2 or tensors[0] not in self._provenance.known_zeros:
            return None
        cumsum = self._provenance.cumsum.get(tensors[1])
        if cumsum is None:
            return None
        narrowed, cumsum_dim, dtype = cumsum
        narrow = self._provenance.narrow.get(narrowed)
        if narrow is None:
            return None
        original, narrow_dim, start, length = narrow
        if cumsum_dim != dim or narrow_dim != dim or start != 0:
            return None

        original_dims = self.shape_of(original)
        extent = self.rules._dim_literal_value(original_dims[dim])
        length_value = (
            length
            if isinstance(length, int)
            else self.rules._dim_literal_value(length)
        )
        if extent is None or length_value != extent - 1:
            return None
        if not self._is_lit_nat_value(dims_list[0][dim], 1):
            return None
        return self._exclusive_cumsum_2d(original, dim, dtype=dtype)

    def cat(self, tensors, dim=0):
        if isinstance(tensors, mim.Tuple):
            num_inputs = tensors.num_projs()
            tensors = [tensors.proj(num_inputs, i) for i in range(num_inputs)]

        input_dims_list = [self.shape_of(t) for t in tensors]
        unit = self.world.sigma([])
        ordinary = [
            (tensor, dims)
            for tensor, dims in zip(tensors, input_dims_list)
            if not (len(dims) == 1 and self._is_lit_nat_value(dims[0], 0))
            and tensor.type() != unit
        ]
        if ordinary:
            tensors = [tensor for tensor, _ in ordinary]
            input_dims_list = [dims for _, dims in ordinary]

        num_inputs = len(tensors)
        if num_inputs == 1:
            return tensors[0]
        first_tensor = tensors[0]
        elem_t = self._tensor_element_type(first_tensor)

        logical_rank = len(input_dims_list[0])
        if dim < 0:
            dim += logical_rank
        if dim < 0 or dim >= logical_rank:
            raise ValueError("cat dimension is out of range")
        exclusive = self._match_exclusive_cumsum_cat(
            tensors, input_dims_list, dim
        )
        if exclusive is not None:
            return exclusive
        self.rules.concat_shape(input_dims_list, dim)

        rank = self._lit_nat(logical_rank)
        input_shapes = [
            self.world.tuple(input_dims) for input_dims in input_dims_list
        ]
        callee = self.world.annex(torch_dialect.shape.cat.value)
        callee = self._apply_grouped(
            callee, [elem_t, self._lit_nat(num_inputs), rank]
        )
        callee = self.world.app(
            callee, self.world.lit(self.world.type_idx(rank), dim)
        )
        callee = self.world.app(callee, self.world.tuple(input_shapes))
        return self.world.app(callee, self.world.tuple(tensors))

    def stack(self, tensors, dim=0):
        if isinstance(tensors, mim.Tuple):
            count = tensors.num_projs()
            tensors = [tensors.proj(count, i) for i in range(count)]
        else:
            tensors = list(tensors)
        if not tensors:
            raise ValueError("stack expects a non-empty tensor list")

        input_dims = self.shape_of(tensors[0])
        elem_t = self._tensor_element_type(tensors[0])
        for tensor in tensors[1:]:
            if self.shape_of(tensor) != input_dims:
                raise ValueError("stack expects each tensor to have equal shape")
            if self._tensor_element_type(tensor) != elem_t:
                raise ValueError("stack expects each tensor to have equal dtype")

        output_rank = len(input_dims) + 1
        actual_dim = dim + output_rank if dim < 0 else dim
        if actual_dim < 0 or actual_dim >= output_rank:
            raise IndexError("stack dimension is out of range")

        singleton_dims = list(input_dims)
        singleton_dims.insert(actual_dim, self._lit_nat(1))

        rank_in = self._lit_nat(len(input_dims))
        rank_out = self._lit_nat(output_rank)
        callee = self.world.annex(torch_dialect.shape.stack.value)
        callee = self._apply_grouped(
            callee,
            [elem_t, self._lit_nat(len(tensors)), rank_in, rank_out],
        )
        callee = self.world.app(
            callee,
            self.world.tuple([
                self.world.tuple(input_dims),
                self.world.tuple(singleton_dims),
                self.world.lit(self.world.type_idx(rank_out), actual_dim),
            ]),
        )
        return self.world.app(callee, self.world.tuple(tensors))

    def transpose(self, x, permutation):
        rank_val, in_shape_tuple = self._rank_and_shape(x)
        in_dims = self.shape_of(x)
        elem_t = self._tensor_element_type(x)

        self.rules.transpose_shape(in_dims, permutation)

        idx_t = self.world.type_idx(rank_val)
        perm_mim = self.world.tuple([self.world.lit(idx_t, p) for p in permutation])

        callee = self.world.annex(torch_dialect.shape.permute.value)
        callee = self._apply_grouped(callee, [elem_t, rank_val, in_shape_tuple])
        return self.world.app(callee, [x, perm_mim])

    def transpose_int(self, x, dim0, dim1):
        dims = list(self.shape_of(x))
        rank = len(dims)
        axis0 = dim0 + rank if dim0 < 0 else dim0
        axis1 = dim1 + rank if dim1 < 0 else dim1
        if axis0 < 0 or axis0 >= rank or axis1 < 0 or axis1 >= rank:
            raise ValueError("transpose dimensions are out of range")

        callee = self.world.annex(torch_dialect.shape.transpose_int.value)
        callee = self._apply_grouped(
            callee,
            [
                self._tensor_element_type(x),
                self._lit_nat(rank),
                self.world.tuple(dims),
            ],
        )
        return self.world.app(
            callee,
            self.world.tuple(
                [
                    x,
                    lit_i64(self.world, axis0),
                    lit_i64(self.world, axis1),
                ]
            ),
        )

    def squeeze(self, x, dim=None):
        in_dims = self.shape_of(x)
        out_dims = self.rules.squeeze_shape(in_dims, dim)
        return self.reshape(x, out_dims)

    def unsqueeze(self, x, dim):
        in_dims = self.shape_of(x)
        out_dims = self.rules.unsqueeze_shape(in_dims, dim)
        return self.reshape(x, out_dims)

    def split(self, x, split_size_or_sections, dim=0):
        in_dims = self.shape_of(x)
        rank_val = len(in_dims)
        if dim < 0:
            dim += rank_val

        extent = in_dims[dim]
        extent_val = self.rules._dim_literal_value(extent)

        self.rules.split_shapes(in_dims, split_size_or_sections, dim)
        slices = []
        curr = 0
        if isinstance(split_size_or_sections, int):
            split_size = split_size_or_sections
            if extent_val is None:
                raise NotImplementedError("Dynamic split by size not supported")
            while curr < extent_val:
                end = min(curr + split_size, extent_val)
                slices.append(self.slice(x, dim, curr, end))
                curr = end
        else:
            for size in split_size_or_sections:
                end = curr + size
                slices.append(self.slice(x, dim, curr, end))
                curr = end

        return tuple(slices)

    def select(self, x, dim, index):
        in_dims = self.shape_of(x)
        if dim < 0:
            dim += len(in_dims)
        index = self._canonical_index(in_dims[dim], index)
        sliced = self.slice(x, dim, index, index + 1, 1)
        self.rules.select_shape(in_dims, dim)
        return self.squeeze(sliced, dim)
