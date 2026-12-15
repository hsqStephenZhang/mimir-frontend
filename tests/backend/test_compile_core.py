"""torch.compile backend infrastructure, caching, profiling, and multi-output ABI tests."""

import json
import pytest
import torch
import mimir_frontend.backend as backend_module
from mimir_frontend.backend import EXEC_PLUGINS, compiler as backend_compiler
from helpers import REQUIRES_CLANG, check_against_eager, LIB_SUFFIX

pytestmark = REQUIRES_CLANG


class LinearMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(16, 32)
        self.fc2 = torch.nn.Linear(32, 8)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class TwoOutputs(torch.nn.Module):
    """Two outputs of different shapes sharing an intermediate."""

    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(16, 32)
        self.head_a = torch.nn.Linear(32, 8)
        self.head_b = torch.nn.Linear(32, 3)

    def forward(self, x):
        hidden = torch.relu(self.fc(x))
        return self.head_a(hidden), self.head_b(hidden)


class ThreeOutputs(torch.nn.Module):
    def forward(self, x, y):
        return x + y, torch.relu(x - y), (x * y).sum(dim=1)


def test_pytorch_fallback_decomposition_matches_eager():
    class HardSwishLayerNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LayerNorm(8)

        def forward(self, x):
            return self.norm(torch.nn.functional.hardswish(x))

    check_against_eager(HardSwishLayerNorm().eval(), torch.randn(4, 8))


def test_rms_norm_singleton_broadcast_matches_eager():
    class RMSNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(16))

        def forward(self, x):
            variance = x.float().pow(2).mean(-1, keepdim=True)
            return self.weight * (x * torch.rsqrt(variance + 1e-6))

    check_against_eager(RMSNorm().eval(), torch.randn(1, 5, 16))


def test_registered_by_name():
    model = LinearMLP()
    x = torch.randn(4, 16)
    with torch.no_grad():
        want = model(x)
        got = torch.compile(model, backend="mimir")(x)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_execution_pipeline_uses_local_cfg_without_closure_conversion():
    assert "clos" not in EXEC_PLUGINS


def test_two_outputs_match_eager():
    model = TwoOutputs()
    x = torch.randn(4, 16)
    with torch.no_grad():
        want = model(x)
        got = torch.compile(model, backend="mimir")(x)
    assert isinstance(got, tuple) and len(got) == 2
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_three_outputs_match_eager():
    model = ThreeOutputs()
    x, y = torch.randn(4, 6), torch.randn(4, 6)
    with torch.no_grad():
        want = model(x, y)
        got = torch.compile(model, backend="mimir")(x, y)
    assert isinstance(got, tuple) and len(got) == 3
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_cache_hit_reuses_compiled_so(tmp_path):
    x = torch.randn(4, 16)

    model_a = LinearMLP()
    with torch.no_grad():
        got_a = torch.compile(model_a, backend="mimir", options={"cache_dir": str(tmp_path)})(x)
        torch.testing.assert_close(got_a, model_a(x), rtol=1e-4, atol=1e-4)

    so_files = list(tmp_path.glob(f"*{LIB_SUFFIX}"))
    assert len(so_files) == 1
    first_mtime = so_files[0].stat().st_mtime_ns

    # A second model with the same architecture but different weights hits the
    # same cache entry: weights are runtime arguments, not part of the key.
    torch._dynamo.reset()
    model_b = LinearMLP()
    with torch.no_grad():
        got_b = torch.compile(model_b, backend="mimir", options={"cache_dir": str(tmp_path)})(x)
        torch.testing.assert_close(got_b, model_b(x), rtol=1e-4, atol=1e-4)

    so_files = list(tmp_path.glob(f"*{LIB_SUFFIX}"))
    assert len(so_files) == 1
    assert so_files[0].stat().st_mtime_ns == first_mtime, "cache entry was rebuilt instead of reused"
    assert not torch.allclose(got_a, got_b), "different weights must give different results"


def test_cache_can_be_disabled(tmp_path):
    model = LinearMLP()
    x = torch.randn(4, 16)
    with torch.no_grad():
        got = torch.compile(model, backend="mimir", options={"cache": False, "cache_dir": str(tmp_path)})(x)
        torch.testing.assert_close(got, model(x), rtol=1e-4, atol=1e-4)
    assert not list(tmp_path.glob(f"*{LIB_SUFFIX}"))


def test_transient_build_directory_is_removed(tmp_path, monkeypatch):
    build_dir = tmp_path / "transient-build"

    def make_build_dir(_name):
        build_dir.mkdir()
        return build_dir

    monkeypatch.setattr(backend_compiler, "make_temporary_build_dir", make_build_dir)
    check_against_eager(
        LinearMLP(), torch.randn(4, 16), options={"cache": False}
    )
    assert not build_dir.exists()


def test_transient_build_directory_is_removed_after_failure(
    tmp_path, monkeypatch
):
    build_dir = tmp_path / "failed-build"

    def make_build_dir(_name):
        build_dir.mkdir()
        return build_dir

    monkeypatch.setattr(backend_compiler, "make_temporary_build_dir", make_build_dir)
    compiled = torch.compile(
        LinearMLP(),
        backend="mimir",
        options={"cache": False, "max_fp_iters": 1},
    )
    with pytest.raises(Exception, match="fixed point"):
        compiled(torch.randn(4, 16))
    assert not build_dir.exists()


def test_max_fp_iters_option_reaches_driver_flags(tmp_path):
    model = LinearMLP()
    x = torch.randn(4, 16)
    with torch.no_grad():
        compiled = torch.compile(
            model,
            backend="mimir",
            options={"max_fp_iters": 64, "cache": False, "cache_dir": str(tmp_path)},
        )
        torch.testing.assert_close(compiled(x), model(x), rtol=1e-4, atol=1e-4)


def test_profile_is_emitted_when_fixed_point_fails(tmp_path, capsys):
    model = LinearMLP()
    x = torch.randn(4, 16)
    compiled = torch.compile(
        model,
        backend="mimir",
        options={
            "max_fp_iters": 1,
            "profile": "summary",
            "cache": False,
            "cache_dir": str(tmp_path),
        },
    )

    with pytest.raises(Exception, match="fixed point"):
        compiled(x)
    assert "phase profile" in capsys.readouterr().err


def test_profile_summary_prints_report(tmp_path, capsys):
    model = LinearMLP()
    x = torch.randn(4, 16)
    with torch.no_grad():
        compiled = torch.compile(
            model, backend="mimir", options={"profile": "summary", "cache_dir": str(tmp_path)}
        )
        got = compiled(x)
        torch.testing.assert_close(got, model(x), rtol=1e-4, atol=1e-4)
    assert "Profile (flat):" in capsys.readouterr().err


def test_profile_trace_writes_json(tmp_path):
    model = LinearMLP()
    x = torch.randn(4, 16)
    with torch.no_grad():
        compiled = torch.compile(
            model,
            backend="mimir",
            options={"profile": "trace", "debug_dir": str(tmp_path), "cache_dir": str(tmp_path)},
        )
        compiled(x)
    traces = list(tmp_path.glob("*_profile.json"))
    assert traces and "traceEvents" in traces[0].read_text()


def test_debug_dir_dumps_artifacts(tmp_path):
    model = LinearMLP()
    x = torch.randn(4, 16)
    with torch.no_grad():
        compiled = torch.compile(model, backend="mimir", options={"debug_dir": str(tmp_path)})
        got = compiled(x)
        want = model(x)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)

    for suffix in ("_pre.mim", "_post.mim", ".ll", LIB_SUFFIX):
        matches = list(tmp_path.glob(f"mimir_graph_*{suffix}"))
        assert matches, f"expected a mimir_graph_*{suffix} artifact in {tmp_path}"

    manifests = list(tmp_path.glob("mimir_graph_*_manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text())
    assert manifest["schema_version"] == 1
    assert manifest["status"] == "succeeded"
    assert {"shape": [4, 16], "dtype": "torch.float32"} in manifest["inputs"]
    assert manifest["outputs"] == [
        {"shape": [4, 8], "dtype": "torch.float32"}
    ]
    assert manifest["plugins"] == backend_module.EXEC_PLUGINS
    assert not any("value" in tensor for tensor in manifest["inputs"])


def test_debug_manifest_records_stage_timings(tmp_path):
    model = LinearMLP()
    x = torch.randn(4, 16)
    with torch.no_grad():
        compiled = torch.compile(
            model,
            backend="mimir",
            options={"debug_dir": str(tmp_path), "cache_dir": str(tmp_path)},
        )
        compiled(x)
    manifest = json.loads(next(tmp_path.glob("mimir_graph_*_manifest.json")).read_text())
    timings = manifest["timings"]
    assert set(timings) == {"decompose", "translate", "optimize", "jit", "total"}
    assert all(isinstance(value, float) and value >= 0 for value in timings.values())
    stages = timings["decompose"] + timings["translate"] + timings["optimize"] + timings["jit"]
    assert timings["total"] >= stages
    assert backend_module.last_compile_timings() == timings


def test_debug_manifest_records_fixed_point_failure(tmp_path):
    compiled = torch.compile(
        LinearMLP(),
        backend="mimir",
        options={"debug_dir": str(tmp_path), "cache": False, "max_fp_iters": 1},
    )

    with pytest.raises(Exception, match="fixed point"):
        compiled(torch.randn(4, 16))

    manifests = list(tmp_path.glob("mimir_graph_*_manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text())
    assert manifest["status"] == "failed"
    assert manifest["options"]["max_fp_iters"] == 1
    assert "fixed point" in manifest["error"]["message"]
    assert manifest["error"]["type"]


def test_identity_output_does_not_free_input_storage():
    class Model(torch.nn.Module):
        def forward(self, x):
            return x

    model = Model()
    x = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
    expected = x.clone()
    with torch.no_grad():
        got = torch.compile(model, backend="mimir", fullgraph=True)(x)

    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(x, expected)
