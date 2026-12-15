"""Core FX graph translator and dependent-type MimIR function builder."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import mim
import torch
from torch import fx

from ..ir import is_sym_placeholder
from ..ops import OperatorLibrary
from .registry import build_convert_map


class FXGraphTranslator:
    """Translates PyTorch FX graphs into MimIR expressions and dependent CPS functions."""

    def __init__(self, world: mim.World, module: torch.nn.Module | None = None) -> None:
        self.world = world
        self.module = module
        self.ops = OperatorLibrary(world)
        self.env: dict[fx.Node, object] = {}
        self.convert_map: dict[str | Callable, Callable[[fx.Node], object]] = (
            self.create_convert_map()
        )

    def create_convert_map(self) -> dict[str | Callable, Callable[[fx.Node], object]]:
        return build_convert_map(self)

    def retrieve_args(self, node: fx.Node) -> list:
        return self._retrieve_args(node.args)

    def _retrieve_args(self, args):
        if isinstance(args, fx.Node):
            return self.env[args]
        if isinstance(args, (list, tuple)):
            return [self._retrieve_args(a) for a in args]
        if isinstance(args, dict):
            return {k: self._retrieve_args(v) for k, v in args.items()}
        return args

    def _tensor_type_parts(self, tensor_type: mim.Def) -> tuple[list[mim.Def], mim.Def]:
        parts = self.ops.tensor_type_parts(tensor_type)
        return ([], tensor_type) if parts is None else parts

    def _rebuild_tensor_type(self, dims: list[mim.Def], elem_type: mim.Def) -> mim.Def:
        return self.ops.tensor_type(dims, elem_type)

    def _specialize_input_type(
        self,
        tensor_type: mim.Def,
        sym_names_for_input: Sequence[str | None] | None,
    ) -> mim.Def:
        if not sym_names_for_input:
            return tensor_type

        dims, elem_type = self._tensor_type_parts(tensor_type)
        if not dims:
            return tensor_type

        changed = False
        specialized_dims = []
        for dim, sym_name in zip(dims, sym_names_for_input):
            if sym_name is not None and sym_name in self.ops.sym_map:
                specialized_dims.append(self.ops.sym_map[sym_name])
                changed = True
            else:
                specialized_dims.append(dim)
        specialized_dims.extend(dims[len(specialized_dims) :])

        if not changed:
            return tensor_type
        return self._rebuild_tensor_type(specialized_dims, elem_type)

    def _abstract_over_domain(
        self, type_: mim.Def, lam_var: mim.Def, domain_var: mim.Def
    ) -> mim.Def:
        """Rewrite `type_` from `lam_var` to `domain_var` so the dependent signature is closed."""
        if not type_.has_free_var(lam_var):
            return type_
        world = self.world
        memo: dict[int, mim.Def] = {}

        def abstract(d: mim.Def) -> mim.Def:
            if d.gid() in memo:
                return memo[d.gid()]
            if d.gid() == lam_var.gid():
                result = domain_var
            elif not d.has_free_var(lam_var):
                result = d
            elif isinstance(d, mim.Extract):
                result = world.extract(abstract(d.tuple()), abstract(d.index()))
            elif isinstance(d, mim.App):
                result = world.app(abstract(d.callee()), abstract(d.arg()))
            elif isinstance(d, mim.Tuple):
                n = d.num_projs()
                result = world.tuple([abstract(d.proj(n, i)) for i in range(n)])
            else:
                raise NotImplementedError(
                    f"a result type depending on a symbolic extent through `{d.node_name()}`"
                )
            memo[d.gid()] = result
            return result

        parts = self.ops.tensor_type_parts(type_)
        if parts is None:
            return abstract(type_)
        dims, elem_type = parts
        return self.ops.tensor_type([abstract(dim) for dim in dims], elem_type)

    def translate_as_function(
        self,
        graph: fx.Graph,
        input_types: list[mim.Def],
        name: str = "main",
        sym_names: Sequence[str] | None = None,
        input_sym_names: Sequence[Sequence[str | None]] | None = None,
    ) -> mim.Lam:
        placeholders = [node for node in graph.nodes if node.op == "placeholder"]
        tensor_placeholders = [
            node for node in placeholders if not is_sym_placeholder(node)
        ]
        param_nodes = [node for node in graph.nodes if node.op == "get_attr"]
        num_inputs = len(tensor_placeholders) + len(param_nodes)
        num_sym = len(sym_names) if sym_names else 0

        old_sym_map = self.ops.sym_map
        num_params = len(input_types) + 1
        dom_with_ret = self.world.mut_sigma(
            self.world.type(self.world.lit_level_0()), num_params
        )

        for i in range(num_sym):
            dom_with_ret.set(i, self.world.type_nat())

        sigma_var = dom_with_ret.var()
        sigma_sym_params = [sigma_var.proj(num_params, i) for i in range(num_sym)]

        if sym_names:
            for sym_name, sym_param in zip(sym_names, sigma_sym_params):
                self.ops.sym_map[sym_name] = sym_param

        for i, tensor_type in enumerate(
            input_types[num_sym : num_sym + len(tensor_placeholders)]
        ):
            per_input_syms = (
                input_sym_names[i]
                if input_sym_names is not None and i < len(input_sym_names)
                else None
            )
            dom_with_ret.set(
                num_sym + i, self._specialize_input_type(tensor_type, per_input_syms)
            )

        for i, param_type in enumerate(
            input_types[num_sym + len(tensor_placeholders) :]
        ):
            dom_with_ret.set(num_sym + len(tensor_placeholders) + i, param_type)

        # Stand-in return continuation until body translation determines `result.type()`.
        dom_with_ret.set(num_params - 1, self.world.cn([self.world.sigma([])]))

        lam = self.world.mut_con(dom_with_ret)
        lam.set(name)

        lam_sym_params = [lam.var().proj(num_params, i) for i in range(num_sym)]
        if sym_names:
            for sym_name, sym_param in zip(sym_names, lam_sym_params):
                self.ops.sym_map[sym_name] = sym_param

        tensor_inputs = [
            lam.var().proj(num_params, i) for i in range(num_sym, num_sym + num_inputs)
        ]
        tensor_args = iter(tensor_inputs[: len(tensor_placeholders)])
        actual_inputs = [
            self.ops.sym_map[node.name]
            if is_sym_placeholder(node)
            else next(tensor_args)
            for node in placeholders
        ]
        actual_inputs.extend(tensor_inputs[len(tensor_placeholders) :])
        result = self.translate(graph, actual_inputs)
        result = self.ops.scalar_value(result)

        components = [dom_with_ret.op(i) for i in range(num_params - 1)]
        dom_with_ret.unset()
        for i, component in enumerate(components):
            dom_with_ret.set(i, component)
        result_type = self._abstract_over_domain(
            result.type(), lam.var(), dom_with_ret.var()
        )
        dom_with_ret.set(num_params - 1, self.world.cn([result_type]))
        ret_cont = lam.var().proj(num_params, num_params - 1)
        lam.app(True, ret_cont, [result])
        lam.externalize()

        self.ops.sym_map = old_sym_map
        return lam

    def translate(self, graph: fx.Graph, inputs: list[mim.Def]) -> mim.Def:
        self.env = {}
        placeholders = [node for node in graph.nodes if node.op == "placeholder"]
        param_nodes = [node for node in graph.nodes if node.op == "get_attr"]

        for node, arg in zip(placeholders, inputs[: len(placeholders)]):
            arg.set(node.name)
            self.env[node] = arg

        for node, arg in zip(param_nodes, inputs[len(placeholders) :]):
            arg.set(node.name)
            self.env[node] = arg

        for node in graph.nodes:
            if node.op in ("placeholder", "get_attr"):
                continue
            if node.op in ("call_function", "call_method"):
                try:
                    res = self.convert_node(node)
                except Exception as exc:
                    exc.add_note(f"while translating FX node: {node.format_node()}")
                    raise
                if isinstance(res, (mim.Lam, mim.App)):
                    res.set(node.name)
                self.env[node] = res
            elif node.op == "output":
                res = node.args[0]
                if isinstance(res, fx.Node):
                    return self.env[res]
                if isinstance(res, (list, tuple)):
                    return self.world.tuple(
                        [self.env[n] if isinstance(n, fx.Node) else n for n in res]
                    )
                return res
            else:
                raise NotImplementedError(f"Op {node.op} not implemented")

    def convert_node(self, node: fx.Node) -> mim.Def:
        target = node.target

        if target in self.convert_map:
            return self.convert_map[target](node)

        target_text = str(target)
        if target_text in self.convert_map:
            return self.convert_map[target_text](node)

        if isinstance(target, str) and target in self.convert_map:
            return self.convert_map[target](node)

        if hasattr(target, "name"):
            name = target.name().replace("::", ".")
            if name in self.convert_map:
                return self.convert_map[name](node)

        raise NotImplementedError(f"Target {target} (type {type(target)}) not supported")
