"""Native ctypes marshaling, flat-buffer output slicing, and C runtime memory management."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import ctypes
import math
import platform

import torch


def _load_crt() -> ctypes.CDLL:
    """The C runtime providing the `free` that matches the JIT'd code's `malloc`."""
    if platform.system() == "Windows":
        for crt in ("ucrtbase", "msvcrt"):
            try:
                return ctypes.CDLL(crt)
            except OSError:
                continue
        raise OSError("no C runtime found (tried ucrtbase, msvcrt)")
    return ctypes.CDLL(None)


_LIBC = _load_crt()
_LIBC.free.argtypes = [ctypes.c_void_p]
_LIBC.free.restype = None

_SCALAR_CTYPES = {
    torch.float32: ctypes.c_float,
    torch.int64: ctypes.c_int64,
}


def eval_extent(dim, values: dict[str, int]) -> int:
    """Evaluate an output extent at call time (literal int or SymInt expression)."""
    if not isinstance(dim, torch.SymInt):
        return int(dim)
    expr = dim.node.expr
    return int(expr.subs({symbol: values[str(symbol)] for symbol in expr.free_symbols}))


def build_native_runner(
    lib,
    name: str,
    *,
    arg_is_sym: Sequence[bool],
    sym_inputs: Sequence[str],
    sym_order: Sequence[str],
    input_shapes: Sequence[tuple],
    out_shapes: Sequence[tuple],
    output_dtype: torch.dtype,
    restore: Callable,
    keep_alive=None,
) -> Callable[..., tuple[torch.Tensor, ...]]:
    """Bind a compiled symbol from `lib` into a PyTorch-callable wrapper."""
    fn = lib[name]
    empty_input = [any(d == 0 for d in shape if isinstance(d, int)) for shape in input_shapes]
    scalar_output = len(out_shapes) == 1 and not out_shapes[0]

    # Symbols come first as `Nat` (`uint64_t`), then every non-empty tensor as a pointer.
    fn.argtypes = [ctypes.c_uint64] * len(sym_order) + [
        ctypes.c_void_p for is_empty in empty_input if not is_empty
    ]
    output_ctype = _SCALAR_CTYPES[output_dtype]
    fn.restype = output_ctype if scalar_output else ctypes.POINTER(output_ctype)

    def compiled(*args: torch.Tensor | int) -> tuple[torch.Tensor, ...]:
        values: dict[str, int] = {}
        sym_names_iter = iter(sym_inputs)
        tensors = []
        for arg, is_sym in zip(args, arg_is_sym, strict=True):
            if is_sym:
                values[next(sym_names_iter)] = int(arg)
            else:
                tensors.append(arg)
        for tensor, shape in zip(tensors, input_shapes, strict=True):
            for extent, dim in zip(tensor.shape, shape, strict=True):
                if isinstance(dim, str):
                    values[dim] = int(extent)

        # Keep contiguous buffers referenced until the native call completes.
        buffers = [a.detach().contiguous() for a in tensors]
        native_args = [values[sym_name] for sym_name in sym_order] + [
            buffer.data_ptr()
            for buffer, is_empty in zip(buffers, empty_input, strict=True)
            if not is_empty
        ]
        shapes = [tuple(eval_extent(d, values) for d in shape) for shape in out_shapes]
        numels = [math.prod(shape) for shape in shapes]
        offsets = [sum(numels[:i]) for i in range(len(numels))]
        total_numel = sum(numels)

        native_result = fn(*native_args)
        if scalar_output:
            flat = torch.tensor([native_result], dtype=output_dtype)
        else:
            array = ctypes.cast(
                native_result, ctypes.POINTER(output_ctype * total_numel)
            ).contents
            flat = torch.frombuffer(array, dtype=output_dtype).clone()
            result_address = ctypes.cast(native_result, ctypes.c_void_p).value
            input_addresses = {
                buffer.data_ptr()
                for buffer, is_empty in zip(buffers, empty_input, strict=True)
                if not is_empty
            }
            # PE can reduce identity-like graphs to a borrowed input pointer;
            # only callee-malloc'd buffers belong to libc free().
            if result_address not in input_addresses:
                _LIBC.free(ctypes.cast(native_result, ctypes.c_void_p))

        return restore(
            flat[offset : offset + numel].reshape(shape)
            for offset, numel, shape in zip(offsets, numels, shapes)
        )

    compiled._mimir = (keep_alive, lib)
    return compiled
