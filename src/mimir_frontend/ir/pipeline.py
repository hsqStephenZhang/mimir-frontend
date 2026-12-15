"""MimIR driver plugins and compilation phase pipelines."""

from __future__ import annotations

from collections.abc import Sequence

import mim
from mim._plugins.compile import compile as mim_compile
from mim._plugins.tensor import tensor as mim_tensor
from mim._plugins.torch import torch as mim_torch

# `opt` supplies the default compile pipeline (incl. %tensor.lower_to_mem
# bufferization) and `ll` its final %ll.emit phase. Fully decomposed FX graphs
# contain local CFG only; loading `clos` would unnecessarily closure-convert
# every loop continuation and transitively capture all later model parameters.
EXEC_PLUGINS = ["opt", "math", "tensor", "torch", "ll"]


def make_driver(compile_phase: str) -> mim.Driver:
    """Create a MimIR driver loaded with the plugins required for `compile_phase`."""
    driver = mim.Driver()
    plugins = ["math", "tensor", "torch"]
    if compile_phase == "default":
        plugins.append("compile")
    driver.load_plugins(plugins)
    return driver


def get_high_level_phase(world: mim.World) -> mim.Def:
    """High-level tensor lowering and map fusion pipeline."""
    internal_cleanup = world.annex(mim_compile.internal_cleanup.value)
    lower_torch = world.annex(mim_torch.lower_torch.value)
    lower_tensor = world.annex(mim_tensor.lower_tensor.value)
    fuse_tensor = world.annex(mim_tensor.fuse_tensor.value)

    phases = [internal_cleanup, lower_torch, lower_tensor, fuse_tensor, internal_cleanup]
    return world.call(mim_compile.phases, world.lit_bool(False), phases)


def _mimir_i8_string(world: mim.World, text: str) -> mim.Def:
    return world.tuple([world.lit_i8(ord(ch)) for ch in text])


def _named_phase(world: mim.World, name: str) -> mim.Def:
    return world.call(mim_compile.named, _mimir_i8_string(world, name))


def _compile_phases(world: mim.World, loop: bool, phases: Sequence[mim.Def]) -> mim.Def:
    return world.call(mim_compile.phases, world.lit_bool(loop), list(phases))


def _cond_phase(world: mim.World, plugin_name: str, phase: mim.Def) -> mim.Def:
    return world.call(mim_compile.cond, _mimir_i8_string(world, plugin_name), phase)


def _default_compile_phase(world: mim.World) -> mim.Def:
    optimize = _compile_phases(
        world,
        False,
        [
            world.annex(mim_compile.scalarize.value),
            _compile_phases(
                world,
                True,
                [
                    world.annex(mim_compile.beta_red.value),
                    world.annex(mim_compile.eta_conv.value),
                ],
            ),
            _named_phase(world, "mem.seo"),
            world.annex(mim_compile.static_arg_opt.value),
        ],
    )

    clos_opt_phases = _compile_phases(
        world,
        False,
        [
            world.annex(mim_compile.scalarize.value),
            _named_phase(world, "clos.branch_clos"),
            _named_phase(world, "mem.seo"),
        ],
    )
    clos_phases = _compile_phases(
        world,
        False,
        [
            _named_phase(world, "clos.clos_conv_prep"),
            _named_phase(world, "clos.clos_conv"),
            clos_opt_phases,
            _named_phase(world, "clos.lower_typed_clos_prep"),
            _named_phase(world, "clos.clos2sjlj"),
            clos_opt_phases,
            _named_phase(world, "clos.lower_typed_clos"),
        ],
    )

    return _compile_phases(
        world,
        False,
        [
            optimize,
            _named_phase(world, "regex.lower_regex"),
            _named_phase(world, "torch.lower_torch"),
            # Torch implementations expose static option matches and runtime
            # guards. Normalize them while their values still have tensor types.
            optimize,
            _named_phase(world, "option.lower_option"),
            world.annex(mim_compile.cleanup.value),
            _named_phase(world, "tensor.lower_tensor"),
            _named_phase(world, "tensor.lower_to_mem"),
            _cond_phase(world, "tensor", _named_phase(world, "mem.add_mem")),
            _named_phase(world, "btensor.lower_map_reduce"),
            _named_phase(world, "gpu.mem_checks"),
            _named_phase(world, "autodiff.eval"),
            _named_phase(world, "autodiff.zero_repl"),
            _named_phase(world, "buffer.lower_ptr"),
            _named_phase(world, "affine.lower_index"),
            _named_phase(world, "cps.conv"),
            _named_phase(world, "affine.lower_for"),
            _cond_phase(world, "clos", clos_phases),
            world.annex(mim_compile.lam_spec.value),
            optimize,
            world.annex(mim_compile.dispatch_normalize.value),
            world.annex(mim_compile.ret_wrap.value),
            _named_phase(world, "mem.remem_repl"),
            _named_phase(world, "mem.alloc2malloc_repl"),
            _named_phase(world, "refly.remove_dbg_repl"),
            _named_phase(world, "gpu.check_addr_spaces_repl"),
            _named_phase(world, "runtime.ll_emit"),
        ],
    )


def _define_compile_lam(world: mim.World, phase: mim.Def) -> mim.Def:
    phase_t = world.annex(mim_compile.Phase.value)
    compile_lam = world.mut_lam([], phase_t)
    compile_lam.set("_compile")
    compile_lam.set([world.lit_bool(True), phase])
    compile_lam.externalize()
    return compile_lam


def install_execution_compile_phase(world: mim.World) -> mim.Def:
    """Install the Torch-aware host execution pipeline as ``_compile``."""
    return _define_compile_lam(world, _default_compile_phase(world))
