"""Normalization layers, loss functions, recurrent cells, and embeddings."""

from __future__ import annotations

import mim
from mim._plugins.torch import torch as torch_dialect

from ..ir import lit_i64


class NormLossRecurrentOpsMixin:
    """LayerNorm/GroupNorm/BatchNorm, losses, RNN/GRU/LSTM, and embeddings."""

    # Normalization
    def native_layer_norm(
        self, input, normalized_shape, weight=None, bias=None, eps=1e-5
    ):
        input_dims = self.shape_of(input)
        normalized_shape = tuple(int(d) for d in normalized_shape)
        rn = len(normalized_shape)
        if rn == 0 or rn > len(input_dims):
            raise ValueError("normalized_shape must be a non-empty suffix of input shape")
        rb = len(input_dims) - rn
        normalized_dims = input_dims[rb:]
        if any(
            not self.rules._same_dim(actual, self._lit_nat(expected))
            for actual, expected in zip(normalized_dims, normalized_shape)
        ):
            raise ValueError("normalized_shape must match the input suffix")

        elem_t = self._tensor_element_type(input)
        normalized_type = self.tensor_type(normalized_dims, elem_t)

        def optional(value):
            if value is None:
                return self._opt_none(normalized_type)
            value_dims = self.shape_of(value)
            if not self.rules.same_shape(value_dims, normalized_dims):
                raise ValueError("LayerNorm weight and bias must match normalized_shape")
            return self._opt_some(value)

        callee = self.world.annex(torch_dialect.normalization.native_layer_norm.value)
        callee = self.world.app(callee, self._torch_semantics(input, floating=True))
        callee = self._apply_grouped(
            callee, [self._lit_nat(rb), self._lit_nat(rn)]
        )
        callee = self._apply_grouped(
            callee,
            [self.world.tuple(input_dims[:rb]), self.world.tuple(normalized_dims)],
        )
        callee = self.world.app(callee, input)
        callee = self._apply_grouped(callee, [optional(weight), optional(bias)])
        return self.world.app(callee, self._f32_float_lit(eps))

    def group_norm(self, input, groups, weight=None, bias=None, eps=1e-5):
        dims = self.shape_of(input)
        elem_type = self._tensor_element_type(input)
        channels = dims[1]
        channel_type = self.tensor_type([channels], elem_type)

        def optional(value):
            if value is None:
                return self._opt_none(channel_type)
            return self._opt_some(value)

        callee = self.world.annex(torch_dialect.normalization.group_norm.value)
        callee = self.world.app(callee, self._torch_semantics(input, floating=True))
        callee = self._apply_grouped(
            callee, [self._lit_nat(len(dims)), self.world.tuple(dims)]
        )
        groups_def = groups if isinstance(groups, mim.Def) else self._lit_nat(groups)
        return self.world.app(
            callee,
            self.world.tuple(
                [
                    input,
                    optional(weight),
                    optional(bias),
                    groups_def,
                    self._f32_float_lit(eps),
                ]
            ),
        )

    def native_group_norm(
        self, input, weight, bias, n, channels, inner, groups, eps
    ):
        dims = self.shape_of(input)
        elem_type = self._tensor_element_type(input)
        channel_type = self.tensor_type([dims[1]], elem_type)

        def optional(value):
            if value is None:
                return self._opt_none(channel_type)
            return self._opt_some(value)

        def nat(value):
            if isinstance(value, mim.Def):
                return value
            if isinstance(value, int):
                return self._lit_nat(value)
            raise NotImplementedError(
                "native_group_norm currently requires static integer shape arguments"
            )

        n_def = nat(n)
        groups_def = nat(groups)
        callee = self.world.annex(
            torch_dialect.normalization.native_group_norm.value
        )
        callee = self.world.app(
            callee, self._torch_semantics(input, floating=True)
        )
        callee = self._apply_grouped(
            callee, [self._lit_nat(len(dims)), self.world.tuple(dims)]
        )
        callee = self.world.app(
            callee, self.world.tuple([input, optional(weight), optional(bias)])
        )
        return self.world.app(
            callee,
            self.world.tuple(
                [
                    n_def,
                    nat(channels),
                    nat(inner),
                    groups_def,
                    self._float_lit(elem_type, eps),
                ]
            ),
        )

    def batch_norm_inference(
        self, input, running_mean, running_var, weight=None, bias=None, eps=1e-5
    ):
        dims = self.shape_of(input)
        if len(dims) < 2:
            raise NotImplementedError("batch_norm expects input rank >= 2")
        channels = dims[1]
        for name, value in (
            ("running_mean", running_mean),
            ("running_var", running_var),
            ("weight", weight),
            ("bias", bias),
        ):
            if value is None:
                if name.startswith("running_"):
                    raise NotImplementedError(
                        f"batch_norm inference requires {name}"
                    )
                continue
            value_dims = self.shape_of(value)
            if len(value_dims) != 1 or not self.rules._same_dim(
                value_dims[0], channels
            ):
                raise NotImplementedError(
                    f"batch_norm {name} must have shape [channels]"
                )

        callee = self.world.annex(
            torch_dialect.normalization.batch_norm_inference.value
        )
        callee = self.world.app(callee, self._torch_semantics(input, floating=True))
        callee = self._apply_grouped(
            callee, [self._lit_nat(len(dims)), self.world.tuple(dims)]
        )
        channel_type = self.tensor_type([channels], self._tensor_element_type(input))

        def optional(value):
            if value is None:
                return self._opt_none(channel_type)
            return self._opt_some(value)

        return self.world.app(
            callee,
            self.world.tuple([
                input,
                optional(weight),
                optional(bias),
                running_mean,
                running_var,
                self._f32_float_lit(eps),
            ]),
        )

    def batch_norm(
        self,
        input,
        running_mean,
        running_var,
        weight=None,
        bias=None,
        training=False,
        momentum=0.1,
        eps=1e-5,
        cudnn_enabled=True,
    ):
        dims = self.shape_of(input)
        if len(dims) < 2:
            raise NotImplementedError("batch_norm expects input rank >= 2")
        channels = dims[1]
        channel_type = self.tensor_type([channels], self._tensor_element_type(input))

        def optional(value):
            if value is None:
                return self._opt_none(channel_type)
            return self._opt_some(value)

        callee = self.world.annex(torch_dialect.normalization.batch_norm.value)
        callee = self.world.app(callee, self._torch_semantics(input, floating=True))
        callee = self._apply_grouped(
            callee, [self._lit_nat(len(dims)), self.world.tuple(dims)]
        )
        callee = self.world.app(
            callee,
            self.world.tuple([
                input,
                optional(weight),
                optional(bias),
                optional(running_mean),
                optional(running_var),
            ]),
        )
        return self.world.app(
            callee,
            self.world.tuple([
                self.world.lit_bool(training),
                self._float_lit(self._tensor_element_type(input), momentum),
                self._float_lit(self._tensor_element_type(input), eps),
                self.world.lit_bool(cudnn_enabled),
            ]),
        )

    def native_batch_norm(
        self,
        input,
        running_mean,
        running_var,
        weight=None,
        bias=None,
        training=False,
        momentum=0.1,
        eps=1e-5,
    ):
        if not training:
            raise NotImplementedError(
                "native_batch_norm inference returns zero-extent saved stats"
            )
        if running_mean is not None or running_var is not None:
            raise NotImplementedError(
                "native_batch_norm running-stat mutation must be functionalized"
            )
        dims = self.shape_of(input)
        if len(dims) < 2:
            raise NotImplementedError("native_batch_norm expects input rank >= 2")
        channels = dims[1]
        channel_type = self.tensor_type([channels], self._tensor_element_type(input))

        def optional(value):
            if value is None:
                return self._opt_none(channel_type)
            value_dims = self.shape_of(value)
            if len(value_dims) != 1 or not self.rules._same_dim(
                value_dims[0], channels
            ):
                raise ValueError(
                    "native_batch_norm affine parameters must have shape [channels]"
                )
            return self._opt_some(value)

        callee = self.world.annex(
            torch_dialect.normalization.native_batch_norm.value
        )
        callee = self.world.app(
            callee, self._torch_semantics(input, floating=True)
        )
        callee = self._apply_grouped(
            callee, [self._lit_nat(len(dims)), self.world.tuple(dims)]
        )
        callee = self.world.app(
            callee,
            self.world.tuple([
                input,
                optional(weight),
                optional(bias),
                optional(None),
                optional(None),
            ]),
        )
        return self.world.app(
            callee,
            self.world.tuple([
                self.world.lit_bool(True),
                self._float_lit(self._tensor_element_type(input), momentum),
                self._float_lit(self._tensor_element_type(input), eps),
            ]),
        )

    def native_batch_norm_functional(
        self,
        input,
        weight,
        bias,
        running_mean,
        running_var,
        training,
        momentum,
        eps,
    ):
        if not training:
            raise NotImplementedError(
                "functional native_batch_norm inference has zero-extent saved stats"
            )
        dims = self.shape_of(input)
        if len(dims) < 2:
            raise NotImplementedError("native_batch_norm expects input rank >= 2")
        channels = dims[1]
        channel_type = self.tensor_type([channels], self._tensor_element_type(input))

        def optional(value):
            if value is None:
                return self._opt_none(channel_type)
            return self._opt_some(value)

        for name, value in (
            ("running_mean", running_mean),
            ("running_var", running_var),
        ):
            value_dims = self.shape_of(value)
            if len(value_dims) != 1 or not self.rules._same_dim(
                value_dims[0], channels
            ):
                raise ValueError(f"{name} must have shape [channels]")
        callee = self.world.annex(
            torch_dialect.normalization.native_batch_norm_functional.value
        )
        callee = self.world.app(
            callee, self._torch_semantics(input, floating=True)
        )
        callee = self._apply_grouped(
            callee, [self._lit_nat(len(dims)), self.world.tuple(dims)]
        )
        callee = self.world.app(
            callee,
            self.world.tuple([
                input,
                optional(weight),
                optional(bias),
                running_mean,
                running_var,
            ]),
        )
        return self.world.app(
            callee,
            self.world.tuple([
                self.world.lit_bool(True),
                self._float_lit(self._tensor_element_type(input), momentum),
                self._float_lit(self._tensor_element_type(input), eps),
            ]),
        )

    # Losses
    def smooth_l1_loss(self, input, target, reduction="mean", beta=1.0):
        input_dims = self.shape_of(input)
        target_dims = self.shape_of(target)
        output_dims = self.rules.broadcast_shape(input_dims, target_dims)
        input_physical, input_map = self._broadcast_metadata(
            input_dims, output_dims
        )
        target_physical, target_map = self._broadcast_metadata(
            target_dims, output_dims
        )
        output_physical = list(output_dims)
        reduction_tags = {"none": 0, "mean": 1, "sum": 2}
        if reduction not in reduction_tags:
            raise ValueError(f"invalid smooth_l1_loss reduction {reduction!r}")
        callee = self.world.annex(torch_dialect.loss.smooth_l1_loss.value)
        callee = self.world.app(
            callee, self._torch_semantics(input, floating=True)
        )
        callee = self._apply_grouped(
            callee,
            [
                self._lit_nat(len(input_physical)),
                self._lit_nat(len(target_physical)),
                self._lit_nat(len(output_physical)),
            ],
        )
        callee = self.world.app(
            callee,
            self.world.tuple([
                self.world.tuple(input_physical),
                input_map,
                self.world.tuple(target_physical),
                target_map,
                self.world.tuple(output_physical),
            ]),
        )
        callee = self.world.app(callee, self.world.tuple([input, target]))
        return self.world.app(
            callee,
            self.world.tuple([
                self._lit_nat(reduction_tags[reduction]),
                self._float_lit(self._tensor_element_type(input), beta),
            ]),
        )

    def cross_entropy_loss(
        self,
        input,
        target,
        weight=None,
        reduction="mean",
        ignore_index=-100,
        label_smoothing=0.0,
    ):
        input_dims = list(self.shape_of(input))
        target_dims = self.shape_of(target)
        rank = len(input_dims)
        if rank < 1:
            raise ValueError("cross_entropy input must have rank >= 1")
        class_dim = 0 if rank == 1 else 1
        if self._is_lit_nat_value(input_dims[class_dim], 0):
            raise NotImplementedError(
                "cross_entropy with a literal zero class extent requires an explicit tensor type boundary"
            )
        loss_dims = input_dims[:class_dim] + input_dims[class_dim + 1 :]
        probability_target = self._tensor_element_type(target) != self.I64
        expected_target_dims = input_dims if probability_target else loss_dims
        if not self.rules.same_shape(expected_target_dims, target_dims):
            raise ValueError("cross_entropy target shape does not match its dtype domain")
        reduction_tags = {"none": 0, "mean": 1, "sum": 2}
        if reduction not in reduction_tags:
            raise ValueError(f"invalid cross_entropy reduction {reduction!r}")

        classes = input_dims[class_dim]
        channel_type = self.tensor_type([classes], self._tensor_element_type(input))
        optional_weight = (
            self._opt_none(channel_type)
            if weight is None
            else self._opt_some(weight)
        )
        floating = self._torch_semantics(input, floating=True)
        target_constructor = (
            torch_dialect.cross_entropy_probability_target
            if probability_target
            else torch_dialect.cross_entropy_index_target
        )
        encoded_target = self.world.app(
            self.world.annex(target_constructor.value), floating
        )
        encoded_target = self._apply_grouped(
            encoded_target, [self._lit_nat(rank), self.world.tuple(input_dims)]
        )
        encoded_target = self.world.app(encoded_target, target)
        callee = self.world.annex(torch_dialect.loss.cross_entropy.value)
        callee = self.world.app(callee, floating)
        callee = self._apply_grouped(
            callee, [self._lit_nat(rank), self.world.tuple(input_dims)]
        )
        result = self.world.app(
            callee, self.world.tuple([input, encoded_target, optional_weight])
        )
        return self.world.app(
            result,
            self.world.tuple([
                self._lit_nat(reduction_tags[reduction]),
                lit_i64(self.world, ignore_index),
                self._float_lit(self._tensor_element_type(input), label_smoothing),
            ]),
        )

    def kl_div(self, input, target, reduction, log_target=False):
        dims = list(self.shape_of(input))
        target_dims = self.shape_of(target)
        if not self.rules.same_shape(dims, target_dims):
            raise ValueError("kl_div input and target must have the same shape")
        if not dims:
            raise NotImplementedError("reduced scalar kl_div is not implemented")
        reduction_tags = {"none": 0, "mean": 1, "sum": 2, "batchmean": 3}
        if reduction not in reduction_tags:
            raise NotImplementedError(
                "kl_div supports none, sum, mean, and batchmean reduction"
            )

        callee = self.world.annex(torch_dialect.loss.kl_div.value)
        callee = self.world.app(
            callee, self._torch_semantics(input, floating=True)
        )
        callee = self._apply_grouped(
            callee,
            [self._lit_nat(len(dims)), self.world.tuple(dims)],
        )
        callee = self.world.app(callee, self.world.tuple([input, target]))
        return self.world.app(
            callee,
            self.world.tuple([
                self._lit_nat(reduction_tags[reduction]),
                self.world.lit_bool(log_target),
            ]),
        )

    def triplet_margin_loss(
        self,
        anchor,
        positive,
        negative,
        margin=1.0,
        p=2.0,
        eps=1e-6,
        swap=False,
        reduction="mean",
    ):
        dims = list(self.shape_of(anchor))
        if len(dims) < 1:
            raise NotImplementedError(
                "triplet_margin_loss requires a non-scalar physical tensor"
            )
        for name, value in (("positive", positive), ("negative", negative)):
            if not self.rules.same_shape(dims, self.shape_of(value)):
                raise ValueError(
                    f"triplet_margin_loss {name} must match anchor shape"
                )
        if not all(isinstance(value, (int, float)) for value in (margin, p, eps)):
            raise NotImplementedError(
                "dynamic triplet margin, p, and eps are not implemented"
            )
        if not isinstance(swap, bool):
            raise NotImplementedError("dynamic triplet swap is not implemented")
        reduction_tags = {"none": 0, "mean": 1, "sum": 2}
        if reduction not in reduction_tags:
            raise NotImplementedError(
                "triplet_margin_loss supports none, sum, and mean reduction"
            )

        if len(dims) == 1 and reduction == "none":
            callee = self.world.annex(
                torch_dialect.loss.triplet_margin_loss_1d_none.value
            )
            callee = self.world.app(
                callee, self._torch_semantics(anchor, floating=True)
            )
            callee = self._apply_grouped(callee, [dims[0]])
            callee = self.world.app(
                callee, self.world.tuple([anchor, positive, negative])
            )
            return self.world.app(
                callee,
                self.world.tuple([
                    self._float_lit(self._tensor_element_type(anchor), margin),
                    self._float_lit(self._tensor_element_type(anchor), p),
                    self._float_lit(self._tensor_element_type(anchor), eps),
                    self.world.lit_bool(swap),
                ]),
            )

        callee = self.world.annex(torch_dialect.loss.triplet_margin_loss.value)
        callee = self.world.app(
            callee, self._torch_semantics(anchor, floating=True)
        )
        callee = self._apply_grouped(
            callee, [self._lit_nat(len(dims)), self.world.tuple(dims)]
        )
        callee = self.world.app(
            callee, self.world.tuple([anchor, positive, negative])
        )
        return self.world.app(
            callee,
            self.world.tuple([
                self._float_lit(self._tensor_element_type(anchor), margin),
                self._float_lit(self._tensor_element_type(anchor), p),
                self._float_lit(self._tensor_element_type(anchor), eps),
                self.world.lit_bool(swap),
                self._lit_nat(reduction_tags[reduction]),
            ]),
        )

    # Recurrent models
    def _optional_recurrent_bias(self, bias, size, elem_t):
        if bias is not None:
            return self._opt_some(bias)
        bias_t = self.tensor_type([size], elem_t)
        return self._opt_none(bias_t)

    def _recurrent_direction(
        self,
        kind,
        input,
        hidden,
        weight_ih,
        weight_hh,
        bias_ih,
        bias_hh,
        *,
        reverse,
        relu=False,
        cell=None,
    ):
        seq, batch, input_size = self.shape_of(input)
        hidden_dims = self.shape_of(hidden)
        if len(hidden_dims) != 2:
            raise ValueError("recurrent hidden state must have shape [batch, hidden]")
        hidden_size = hidden_dims[1]
        gate_size = self.shape_of(weight_ih)[0]
        elem_t = self._tensor_element_type(input)

        axiom = {
            "rnn": torch_dialect.recurrent.rnn_direction,
            "gru": torch_dialect.recurrent.gru_direction,
            "lstm": torch_dialect.recurrent.lstm_direction,
        }[kind]
        callee = self.world.annex(axiom.value)
        callee = self.world.app(callee, self._torch_semantics(input, floating=True))
        callee = self._apply_grouped(
            callee, [seq, batch, input_size, hidden_size]
        )
        if kind == "rnn":
            callee = self._apply_grouped(
                callee,
                [self.world.lit_bool(relu), self.world.lit_bool(reverse)],
            )
        else:
            callee = self.world.app(callee, self.world.lit_bool(reverse))

        args = [input, hidden]
        if kind == "lstm":
            if cell is None:
                raise ValueError("LSTM requires an initial cell state")
            args.append(cell)
        args.extend([
            weight_ih,
            weight_hh,
            self._optional_recurrent_bias(bias_ih, gate_size, elem_t),
            self._optional_recurrent_bias(bias_hh, gate_size, elem_t),
        ])
        result = self.world.app(callee, self.world.tuple(args))

        output = result.proj(3 if kind == "lstm" else 2, 0)
        final_hidden = result.proj(3 if kind == "lstm" else 2, 1)
        if kind != "lstm":
            return output, final_hidden
        return output, final_hidden, result.proj(3, 2)

    def _stack_recurrent_states(self, states):
        if len(states) == 1:
            return self.unsqueeze(states[0], 0)
        batch, hidden = self.shape_of(states[0])
        flattened = self.cat(states, dim=0)
        return self.reshape(flattened, [len(states), batch, hidden])

    def recurrent(
        self,
        kind,
        input,
        hx,
        params,
        has_biases,
        num_layers,
        dropout,
        train,
        bidirectional,
        batch_first,
        *,
        relu=False,
    ):
        if not isinstance(num_layers, int) or num_layers <= 0:
            raise ValueError("recurrent num_layers must be a positive integer")
        if train and dropout != 0:
            raise NotImplementedError(
                "training recurrent dropout requires an RNG/effectful dropout operator"
            )

        input_dims = self.shape_of(input)
        if len(input_dims) != 3:
            raise NotImplementedError(
                "standard recurrent input overload requires a rank-3 tensor"
            )
        if batch_first:
            input = self.transpose_int(input, 0, 1)

        if kind == "lstm":
            hidden_state, cell_state = hx
        else:
            hidden_state, cell_state = hx, None
        hidden_dims = self.shape_of(hidden_state)
        if len(hidden_dims) != 3:
            raise ValueError("recurrent hidden state must have rank 3")
        directions = 2 if bidirectional else 1
        params_per_direction = 4 if has_biases else 2
        expected_params = num_layers * directions * params_per_direction
        if len(params) != expected_params:
            raise ValueError(
                f"recurrent parameter list has {len(params)} entries, "
                f"expected {expected_params}"
            )

        layer_input = input
        final_hidden = []
        final_cells = []
        cursor = 0
        for layer in range(num_layers):
            direction_outputs = []
            for direction in range(directions):
                state_index = layer * directions + direction
                h0 = self.select(hidden_state, 0, state_index)
                c0 = (
                    self.select(cell_state, 0, state_index)
                    if cell_state is not None
                    else None
                )
                weight_ih, weight_hh = params[cursor : cursor + 2]
                cursor += 2
                if has_biases:
                    bias_ih, bias_hh = params[cursor : cursor + 2]
                    cursor += 2
                else:
                    bias_ih = bias_hh = None

                result = self._recurrent_direction(
                    kind,
                    layer_input,
                    h0,
                    weight_ih,
                    weight_hh,
                    bias_ih,
                    bias_hh,
                    reverse=direction == 1,
                    relu=relu,
                    cell=c0,
                )
                direction_outputs.append(result[0])
                final_hidden.append(result[1])
                if kind == "lstm":
                    final_cells.append(result[2])

            layer_input = (
                direction_outputs[0]
                if directions == 1
                else self.cat(direction_outputs, dim=2)
            )

        output = (
            self.transpose_int(layer_input, 0, 1)
            if batch_first
            else layer_input
        )
        hidden_out = self._stack_recurrent_states(final_hidden)
        if kind != "lstm":
            return self.world.tuple([output, hidden_out])
        cell_out = self._stack_recurrent_states(final_cells)
        return self.world.tuple([output, hidden_out, cell_out])

    # Embeddings
    def embedding(
        self, weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False
    ):
        weight_dims = self.shape_of(weight)
        index_dims = list(self.shape_of(indices))
        if len(weight_dims) != 2:
            raise ValueError("aten.embedding expects a rank-2 weight tensor")
        index_type = self._tensor_element_type(indices)
        if index_type != self.I64:
            raise TypeError(
                f"aten.embedding expects int64 indices, got {index_type}"
            )

        callee = self.world.annex(torch_dialect.indexing.embedding.value)
        callee = self._apply_grouped(
            callee,
            [
                self._tensor_element_type(weight),
                weight_dims[0],
                weight_dims[1],
                self._lit_nat(len(index_dims)),
            ],
        )
        callee = self._apply_grouped(callee, index_dims)
        callee = self.world.app(
            callee,
            self.world.tuple(
                [
                    lit_i64(self.world, padding_idx),
                    self.world.lit_bool(scale_grad_by_freq),
                    self.world.lit_bool(sparse),
                ]
            ),
        )
        return self.world.app(callee, self.world.tuple([weight, indices]))
