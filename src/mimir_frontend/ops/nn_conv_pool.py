"""1D/2D/3D convolutions, transposed convolutions, and pooling operators."""

from __future__ import annotations

from mim._plugins.core import core
from mim._plugins.tensor import tensor
from mim._plugins.torch import torch as torch_dialect


class ConvPoolOpsMixin:
    """Spatial convolution and pooling operators."""

    def _conv2d_dim(self, size, kernel, stride, dilation, padding):
        two_pad = self._nat_binop(core.nat.mul, 2, padding)
        padded = self._nat_binop(core.nat.add, size, two_pad)
        kernel_minus_one = self._nat_binop(core.nat.sub, kernel, 1)
        effective_kernel_minus_one = self._nat_binop(
            core.nat.mul, dilation, kernel_minus_one
        )
        numerator = self._nat_binop(
            core.nat.sub,
            self._nat_binop(core.nat.sub, padded, effective_kernel_minus_one),
            1,
        )
        return self._nat_binop(
            core.nat.add, self._nat_binop(core.nat.div, numerator, stride), 1
        )

    def _conv2d_spatial_shape(self, spatial, kernel, stride, dilation, padding):
        return [
            self._conv2d_dim(
                spatial[0], kernel[0], stride[0], dilation[0], padding[0]
            ),
            self._conv2d_dim(
                spatial[1], kernel[1], stride[1], dilation[1], padding[1]
            ),
        ]

    def _transpose_conv_output_dim(self, size, kernel, step, dil, pad, out_pad):
        expanded = self._nat_binop(
            core.nat.mul, self._nat_binop(core.nat.sub, size, 1), step
        )
        kernel_span = self._nat_binop(
            core.nat.mul, dil, self._nat_binop(core.nat.sub, kernel, 1)
        )
        padded = self._nat_binop(
            core.nat.sub,
            self._nat_binop(core.nat.add, expanded, kernel_span),
            self._nat_binop(core.nat.mul, 2, pad),
        )
        return self._nat_binop(
            core.nat.add,
            padded,
            self._nat_binop(core.nat.add, out_pad, 1),
        )

    def convolution(
        self,
        x,
        weight,
        bias=None,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        transposed=False,
        output_padding=0,
    ):
        in_dims = self.shape_of(x)
        weight_dims = self.shape_of(weight)
        if transposed:
            if len(in_dims) == 3 and len(weight_dims) == 3:
                return self.convolution_transpose1d(
                    x,
                    weight,
                    bias=bias,
                    stride=stride,
                    padding=padding,
                    output_padding=output_padding,
                    dilation=dilation,
                    groups=groups,
                )
            if len(in_dims) == 4 and len(weight_dims) == 4:
                return self.convolution_transpose2d(
                    x,
                    weight,
                    bias=bias,
                    stride=stride,
                    padding=padding,
                    output_padding=output_padding,
                    dilation=dilation,
                    groups=groups,
                )
            if len(in_dims) == 5 and len(weight_dims) == 5:
                return self.convolution_transpose3d(
                    x,
                    weight,
                    bias=bias,
                    stride=stride,
                    padding=padding,
                    output_padding=output_padding,
                    dilation=dilation,
                    groups=groups,
                )
            raise NotImplementedError(
                "transposed convolution currently supports rank-3 NCL and "
                "rank-4 NCHW, and rank-5 NCDHW inputs"
            )
        if len(in_dims) == 3 and len(weight_dims) == 3:
            return self.convolution1d(
                x,
                weight,
                bias=bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
        if len(in_dims) == 5 and len(weight_dims) == 5:
            return self.convolution3d(
                x,
                weight,
                bias=bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
        if len(in_dims) != 4 or len(weight_dims) != 4:
            raise NotImplementedError(
                "aten.convolution currently supports rank-3 NCL, rank-4 NCHW, "
                "and rank-5 NCDHW inputs"
            )

        stride = self._pair(stride, "stride")
        padding = self._pair(padding, "padding")
        dilation = self._pair(dilation, "dilation")

        n, cin, h, w = in_dims
        cout, cin_per_group, kh, kw = weight_dims

        callee = self.world.annex(torch_dialect.conv.general.value)
        callee = self.world.app(callee, self._torch_semantics(x))
        callee = self._apply_grouped(
            callee, [n, cin, cout, cin_per_group, h, w, kh, kw]
        )
        callee = self._apply_grouped(
            callee,
            [
                self.world.tuple([self._to_nat(stride[0]), self._to_nat(stride[1])]),
                self.world.tuple([self._to_nat(padding[0]), self._to_nat(padding[1])]),
                self.world.tuple([self._to_nat(dilation[0]), self._to_nat(dilation[1])]),
                self.world.lit_bool(False),
                self.world.tuple([self._lit_nat(0), self._lit_nat(0)]),
                self._to_nat(groups),
            ],
        )
        if bias is None:
            bias_type = self.tensor_type([cout], self._tensor_element_type(x))
            optional_bias = self._opt_none(bias_type)
        else:
            optional_bias = self._opt_some(bias)
        return self.world.app(callee, self.world.tuple([x, weight, optional_bias]))

    def convolution1d(
        self, x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1
    ):
        n, cin, length = self.shape_of(x)
        cout, cin_per_group, kernel = self.shape_of(weight)
        stride = self._single(stride, "stride")
        padding = self._single(padding, "padding")
        dilation = self._single(dilation, "dilation")

        callee = self.world.annex(torch_dialect.conv.conv1d.value)
        callee = self.world.app(callee, self._torch_semantics(x))
        callee = self._apply_grouped(
            callee, [n, cin, cout, cin_per_group, length, kernel]
        )
        callee = self._apply_grouped(
            callee,
            [
                self._to_nat(stride),
                self._to_nat(padding),
                self._to_nat(dilation),
                self.world.lit_bool(False),
                self._lit_nat(0),
                self._to_nat(groups),
            ],
        )
        if bias is None:
            bias_type = self.tensor_type([cout], self._tensor_element_type(x))
            optional_bias = self._opt_none(bias_type)
        else:
            optional_bias = self._opt_some(bias)
        return self.world.app(callee, self.world.tuple([x, weight, optional_bias]))

    def convolution3d(
        self, x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1
    ):
        n, cin, depth, height, width = self.shape_of(x)
        cout, cin_per_group, kd, kh, kw = self.shape_of(weight)
        stride = self._triple(stride, "stride")
        padding = self._triple(padding, "padding")
        dilation = self._triple(dilation, "dilation")

        callee = self.world.annex(torch_dialect.conv.conv3d.value)
        callee = self.world.app(callee, self._torch_semantics(x))
        callee = self._apply_grouped(
            callee,
            [n, cin, cout, cin_per_group, depth, height, width, kd, kh, kw],
        )
        triples = [
            self.world.tuple([self._to_nat(value) for value in values])
            for values in (stride, padding, dilation)
        ]
        callee = self._apply_grouped(
            callee,
            [
                *triples,
                self.world.lit_bool(False),
                self.world.tuple([self._lit_nat(0)] * 3),
                self._to_nat(groups),
            ],
        )
        if bias is None:
            bias_type = self.tensor_type([cout], self._tensor_element_type(x))
            optional_bias = self._opt_none(bias_type)
        else:
            optional_bias = self._opt_some(bias)
        return self.world.app(callee, self.world.tuple([x, weight, optional_bias]))

    def convolution_transpose1d(
        self,
        x,
        weight,
        bias=None,
        stride=1,
        padding=0,
        output_padding=0,
        groups=1,
        dilation=1,
    ):
        n, cin, length = self.shape_of(x)
        _, cout_per_group, kernel = self.shape_of(weight)
        stride = self._single(stride, "stride")
        padding = self._single(padding, "padding")
        dilation = self._single(dilation, "dilation")
        output_padding = self._single(output_padding, "output_padding")
        cout = self._nat_binop(core.nat.mul, cout_per_group, groups)

        callee = self.world.annex(torch_dialect.conv.transpose1d.value)
        callee = self.world.app(callee, self._torch_semantics(x))
        callee = self._apply_grouped(
            callee, [n, cin, cout, cout_per_group, length, kernel]
        )
        callee = self._apply_grouped(
            callee,
            [
                self._to_nat(stride),
                self._to_nat(padding),
                self._to_nat(dilation),
                self._to_nat(output_padding),
                self._to_nat(groups),
            ],
        )
        if bias is None:
            bias_type = self.tensor_type([cout], self._tensor_element_type(x))
            optional_bias = self._opt_none(bias_type)
        else:
            optional_bias = self._opt_some(bias)
        return self.world.app(callee, self.world.tuple([x, weight, optional_bias]))

    def convolution_transpose2d(
        self,
        x,
        weight,
        bias=None,
        stride=1,
        padding=0,
        output_padding=0,
        groups=1,
        dilation=1,
    ):
        n, cin, height, width = self.shape_of(x)
        _, cout_per_group, kh, kw = self.shape_of(weight)
        stride = self._pair(stride, "stride")
        padding = self._pair(padding, "padding")
        dilation = self._pair(dilation, "dilation")
        output_padding = self._pair(output_padding, "output_padding")
        cout = self._nat_binop(core.nat.mul, cout_per_group, groups)

        callee = self.world.annex(torch_dialect.conv.transpose2d.value)
        callee = self.world.app(callee, self._torch_semantics(x))
        callee = self._apply_grouped(
            callee,
            [n, cin, cout, cout_per_group, height, width, kh, kw],
        )
        pairs = [
            self.world.tuple([self._to_nat(value) for value in values])
            for values in (stride, padding, dilation, output_padding)
        ]
        callee = self._apply_grouped(callee, [*pairs, self._to_nat(groups)])
        if bias is None:
            bias_type = self.tensor_type([cout], self._tensor_element_type(x))
            optional_bias = self._opt_none(bias_type)
        else:
            optional_bias = self._opt_some(bias)
        return self.world.app(callee, self.world.tuple([x, weight, optional_bias]))

    def convolution_transpose3d(
        self,
        x,
        weight,
        bias=None,
        stride=1,
        padding=0,
        output_padding=0,
        groups=1,
        dilation=1,
    ):
        n, cin, depth, height, width = self.shape_of(x)
        _, cout_per_group, kd, kh, kw = self.shape_of(weight)
        stride = self._triple(stride, "stride")
        padding = self._triple(padding, "padding")
        dilation = self._triple(dilation, "dilation")
        output_padding = self._triple(output_padding, "output_padding")
        cout = self._nat_binop(core.nat.mul, cout_per_group, groups)

        callee = self.world.annex(torch_dialect.conv.transpose3d.value)
        callee = self.world.app(callee, self._torch_semantics(x))
        callee = self._apply_grouped(
            callee,
            [n, cin, cout, cout_per_group, depth, height, width, kd, kh, kw],
        )
        triples = [
            self.world.tuple([self._to_nat(value) for value in values])
            for values in (stride, padding, dilation, output_padding)
        ]
        callee = self._apply_grouped(callee, [*triples, self._to_nat(groups)])
        if bias is None:
            bias_type = self.tensor_type([cout], self._tensor_element_type(x))
            optional_bias = self._opt_none(bias_type)
        else:
            optional_bias = self._opt_some(bias)
        return self.world.app(callee, self.world.tuple([x, weight, optional_bias]))

    # Pooling
    def _pool2d_dim(self, size, kernel, stride, dilation, padding, ceil_mode):
        statics = [
            v if isinstance(v, int) else self.rules._dim_literal_value(v)
            for v in (size, kernel, stride, dilation, padding)
        ]
        if any(value is None for value in statics):
            return self._conv2d_dim(size, kernel, stride, dilation, padding)
        size, kernel, stride, dilation, padding = statics
        effective_kernel = dilation * (kernel - 1) + 1
        numerator = size + 2 * padding - effective_kernel
        if ceil_mode:
            numerator += stride - 1
        output = numerator // stride + 1
        if ceil_mode and (output - 1) * stride >= size + padding:
            output -= 1
        return self._lit_nat(output)

    def pool2d(self, x, kernel_size, stride=None, padding=0, dilation=1, mode="max"):
        in_dims = self.shape_of(x)
        if len(in_dims) != 4:
            raise NotImplementedError("pool2d currently supports 4D NCHW inputs only")

        kernel = self._pair(kernel_size, "kernel_size")
        if stride is None:
            stride = kernel
        stride = self._pair(stride, "stride")
        padding = self._pair(padding, "padding")
        dilation = self._pair(dilation, "dilation")

        n, c, h, w = in_dims
        out_spatial = self._conv2d_spatial_shape(
            (h, w), kernel, stride, dilation, padding
        )

        if mode == "max":
            reduce_fn = self._scalar_binary_lambda(self.f32_max_axm, self.F32, self.F32)
            init = self._f32_float_lit(-float("inf"))
        elif mode == "avg":
            reduce_fn = self._scalar_binary_lambda(self.f32_add_axm, self.F32, self.F32)
            init = self._f32_float_lit(0.0)
        else:
            raise NotImplementedError(f"pool2d mode {mode} is not implemented")

        callee = self.world.annex(tensor.pool.value)
        callee = self.world.app(callee, self.F32)
        callee = self._apply_grouped(callee, [reduce_fn, init])
        callee = self._apply_grouped(callee, [n, c, h, w])
        callee = self._apply_grouped(
            callee,
            [
                self.world.tuple([self._to_nat(kernel[0]), self._to_nat(kernel[1])]),
                self.world.tuple([self._to_nat(stride[0]), self._to_nat(stride[1])]),
                self.world.tuple([self._to_nat(dilation[0]), self._to_nat(dilation[1])]),
                self.world.tuple([self._to_nat(padding[0]), self._to_nat(padding[1])]),
                self.world.tuple(out_spatial),
            ],
        )
        result = self.world.app(callee, [x])
        if mode == "avg":
            scale = 1.0 / float(kernel[0] * kernel[1])
            result = self.mul(result, scale)
        return result

    def max_pool1d(
        self, x, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False
    ):
        in_dims = self.shape_of(x)
        if len(in_dims) != 3:
            raise NotImplementedError("max_pool1d requires a rank-3 NCL input")
        kernel = self._single(kernel_size, "kernel_size")
        if stride is None or stride == []:
            stride = kernel
        stride = self._single(stride, "stride")
        padding = self._single(padding, "padding")
        dilation = self._single(dilation, "dilation")
        n, c, length = in_dims
        callee = self.world.annex(torch_dialect.pool.max_pool1d.value)
        callee = self.world.app(callee, self._torch_semantics(x, floating=True))
        callee = self._apply_grouped(callee, [n, c, length])
        callee = self.world.app(
            callee,
            self.world.tuple([
                self._to_nat(kernel),
                self._to_nat(stride),
                self._to_nat(padding),
                self._to_nat(dilation),
                self.world.lit_bool(ceil_mode),
            ]),
        )
        return self.world.app(callee, x)

    def max_pool2d(
        self,
        x,
        kernel_size,
        stride=None,
        padding=0,
        dilation=1,
        ceil_mode=False,
        return_indices=False,
    ):
        in_dims = self.shape_of(x)
        if len(in_dims) != 4:
            raise NotImplementedError(
                f"max_pool2d currently supports 4D NCHW inputs only, got {in_dims}"
            )
        kernel = self._pair(kernel_size, "kernel_size")
        if stride is None:
            stride = kernel
        stride = self._pair(stride, "stride")
        padding = self._pair(padding, "padding")
        dilation = self._pair(dilation, "dilation")

        n, c, h, w = in_dims
        operator = (
            torch_dialect.pool.max_pool2d_with_indices
            if return_indices
            else torch_dialect.pool.max_pool2d
        )
        callee = self.world.annex(operator.value)
        callee = self.world.app(callee, self._torch_semantics(x, floating=True))
        callee = self._apply_grouped(callee, [n, c, h, w])
        callee = self._apply_grouped(
            callee,
            [
                self.world.tuple([self._to_nat(kernel[0]), self._to_nat(kernel[1])]),
                self.world.tuple([self._to_nat(stride[0]), self._to_nat(stride[1])]),
                self.world.tuple([self._to_nat(padding[0]), self._to_nat(padding[1])]),
                self.world.tuple([self._to_nat(dilation[0]), self._to_nat(dilation[1])]),
                self.world.lit_bool(ceil_mode),
            ],
        )
        return self.world.app(callee, x)

    def max_pool3d(
        self, x, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False
    ):
        in_dims = self.shape_of(x)
        if len(in_dims) != 5:
            raise NotImplementedError("max_pool3d requires a rank-5 NCDHW input")
        kernel = self._triple(kernel_size, "kernel_size")
        if stride is None or stride == []:
            stride = kernel
        stride = self._triple(stride, "stride")
        padding = self._triple(padding, "padding")
        dilation = self._triple(dilation, "dilation")
        n, c, depth, height, width = in_dims
        callee = self.world.annex(torch_dialect.pool.max_pool3d.value)
        callee = self.world.app(callee, self._torch_semantics(x, floating=True))
        callee = self._apply_grouped(callee, [n, c, depth, height, width])
        params = [
            self.world.tuple([self._to_nat(v) for v in values])
            for values in (kernel, stride, padding, dilation)
        ]
        params.append(self.world.lit_bool(ceil_mode))
        return self.world.app(self._apply_grouped(callee, params), x)

    def avg_pool1d(
        self,
        x,
        kernel_size,
        stride=None,
        padding=0,
        ceil_mode=False,
        count_include_pad=True,
    ):
        in_dims = self.shape_of(x)
        if len(in_dims) != 3:
            raise NotImplementedError("avg_pool1d requires a rank-3 NCL input")
        kernel = self._single(kernel_size, "kernel_size")
        if stride is None or stride == []:
            stride = kernel
        stride = self._single(stride, "stride")
        padding = self._single(padding, "padding")
        n, c, length = in_dims
        callee = self.world.annex(torch_dialect.pool.avg_pool1d.value)
        callee = self.world.app(callee, self._torch_semantics(x, floating=True))
        callee = self._apply_grouped(callee, [n, c, length])
        divisor_override = self._opt_none(self.world.type_nat())
        callee = self.world.app(
            callee,
            self.world.tuple([
                self._to_nat(kernel),
                self._to_nat(stride),
                self._to_nat(padding),
                self.world.lit_bool(ceil_mode),
                self.world.lit_bool(count_include_pad),
                divisor_override,
            ]),
        )
        return self.world.app(callee, x)

    def avg_pool2d(
        self,
        x,
        kernel_size,
        stride=None,
        padding=0,
        ceil_mode=False,
        count_include_pad=True,
        divisor_override=None,
    ):
        in_dims = self.shape_of(x)
        if len(in_dims) != 4:
            raise NotImplementedError(
                "avg_pool2d currently supports 4D NCHW inputs only"
            )
        kernel = self._pair(kernel_size, "kernel_size")
        if stride is None or stride == []:
            stride = kernel
        stride = self._pair(stride, "stride")
        padding = self._pair(padding, "padding")
        n, c, h, w = in_dims

        callee = self.world.annex(torch_dialect.pool.avg_pool2d.value)
        callee = self.world.app(callee, self._torch_semantics(x, floating=True))
        callee = self._apply_grouped(callee, [n, c, h, w])
        if divisor_override is None:
            optional_divisor = self._opt_none(self.world.type_nat())
        else:
            optional_divisor = self._opt_some(self._to_nat(divisor_override))
        callee = self._apply_grouped(
            callee,
            [
                self.world.tuple([self._to_nat(kernel[0]), self._to_nat(kernel[1])]),
                self.world.tuple([self._to_nat(stride[0]), self._to_nat(stride[1])]),
                self.world.tuple([self._to_nat(padding[0]), self._to_nat(padding[1])]),
                self.world.lit_bool(ceil_mode),
                self.world.lit_bool(count_include_pad),
                optional_divisor,
            ],
        )
        return self.world.app(callee, x)

    def avg_pool3d(
        self,
        x,
        kernel_size,
        stride=None,
        padding=0,
        ceil_mode=False,
        count_include_pad=True,
        divisor_override=None,
    ):
        in_dims = self.shape_of(x)
        if len(in_dims) != 5:
            raise NotImplementedError("avg_pool3d requires a rank-5 NCDHW input")
        kernel = self._triple(kernel_size, "kernel_size")
        if stride is None or stride == []:
            stride = kernel
        stride = self._triple(stride, "stride")
        padding = self._triple(padding, "padding")
        n, c, depth, height, width = in_dims
        callee = self.world.annex(torch_dialect.pool.avg_pool3d.value)
        callee = self.world.app(callee, self._torch_semantics(x, floating=True))
        callee = self._apply_grouped(callee, [n, c, depth, height, width])
        if divisor_override is None:
            optional_divisor = self._opt_none(self.world.type_nat())
        else:
            optional_divisor = self._opt_some(self._to_nat(divisor_override))
        params = [
            self.world.tuple([self._to_nat(v) for v in values])
            for values in (kernel, stride, padding)
        ]
        params.extend([
            self.world.lit_bool(ceil_mode),
            self.world.lit_bool(count_include_pad),
            optional_divisor,
        ])
        return self.world.app(self._apply_grouped(callee, params), x)

    def adaptive_avg_pool1d(self, x, output_size):
        in_dims = self.shape_of(x)
        if len(in_dims) not in (2, 3):
            raise NotImplementedError(
                "adaptive_avg_pool1d requires rank-2 CL or rank-3 NCL input"
            )
        output_size = self._single(output_size, "output_size")
        if output_size == 1 or self._is_lit_nat_value(output_size, 1):
            return self.mean(x, dim=[len(in_dims) - 1], keepdim=True)
        output_size = self._to_nat(output_size)
        callee = self.world.annex(torch_dialect.pool.adaptive_avg_pool1d.value)
        callee = self.world.app(callee, self._torch_semantics(x, floating=True))
        callee = self._apply_grouped(
            callee, [self._lit_nat(len(in_dims)), self.world.tuple(in_dims)]
        )
        result = self.world.app(callee, output_size)
        return self.world.app(result, x)

    def adaptive_avg_pool2d(self, x, output_size):
        in_dims = self.shape_of(x)
        if len(in_dims) not in (3, 4):
            raise NotImplementedError(
                "adaptive_avg_pool2d requires rank-3 CHW or rank-4 NCHW input"
            )
        if isinstance(output_size, int):
            output_size = (output_size, output_size)
        else:
            output_size = tuple(output_size)
        if len(output_size) != 2:
            raise ValueError("adaptive_avg_pool2d output_size must have length 2")
        output_defs = [
            in_dims[-2 + axis] if value is None else self._to_nat(value)
            for axis, value in enumerate(output_size)
        ]
        if any(self._is_lit_nat_value(value, 0) for value in output_defs):
            raise NotImplementedError(
                "adaptive_avg_pool2d zero output extent requires an explicit tensor type boundary"
            )
        if all(self._is_lit_nat_value(value, 1) for value in output_defs):
            return self.mean(
                x,
                dim=[len(in_dims) - 2, len(in_dims) - 1],
                keepdim=True,
            )
        callee = self.world.annex(torch_dialect.pool.adaptive_avg_pool2d.value)
        callee = self.world.app(callee, self._torch_semantics(x, floating=True))
        callee = self._apply_grouped(
            callee, [self._lit_nat(len(in_dims)), self.world.tuple(in_dims)]
        )
        result = self.world.app(callee, self.world.tuple(output_defs))
        return self.world.app(result, x)

    def adaptive_avg_pool3d(self, x, output_size):
        in_dims = self.shape_of(x)
        if len(in_dims) not in (4, 5):
            raise NotImplementedError(
                "adaptive_avg_pool3d requires rank-4 CDHW or rank-5 NCDHW input"
            )
        if isinstance(output_size, int):
            output_size = (output_size,) * 3
        else:
            output_size = tuple(output_size)
        if len(output_size) != 3:
            raise ValueError("adaptive_avg_pool3d output_size must have length 3")
        output_defs = [
            in_dims[-3 + axis] if value is None else self._to_nat(value)
            for axis, value in enumerate(output_size)
        ]
        if any(self._is_lit_nat_value(value, 0) for value in output_defs):
            raise NotImplementedError(
                "adaptive_avg_pool3d zero output extent requires an explicit tensor type boundary"
            )
        if all(self._is_lit_nat_value(value, 1) for value in output_defs):
            return self.mean(
                x,
                dim=[len(in_dims) - 3, len(in_dims) - 2, len(in_dims) - 1],
                keepdim=True,
            )
        callee = self.world.annex(torch_dialect.pool.adaptive_avg_pool3d.value)
        callee = self.world.app(callee, self._torch_semantics(x, floating=True))
        callee = self._apply_grouped(
            callee, [self._lit_nat(len(in_dims)), self.world.tuple(in_dims)]
        )
        result = self.world.app(callee, self.world.tuple(output_defs))
        return self.world.app(result, x)
