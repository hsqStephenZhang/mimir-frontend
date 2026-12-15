"""Scoped fixtures for torch.compile backend execution tests."""

from __future__ import annotations

import pytest
import torch


@pytest.fixture(autouse=True)
def _reset_dynamo(monkeypatch, tmp_path_factory):
    # Hermetic per-test-run JIT cache: don't read from or pollute the user cache.
    monkeypatch.setenv("MIMIR_CACHE_DIR", str(tmp_path_factory.getbasetemp() / "mimir-jit-cache"))
    monkeypatch.delenv("MIMIR_PROFILE", raising=False)
    monkeypatch.delenv("MIMIR_DEBUG_DIR", raising=False)
    monkeypatch.delenv("MIMIR_MAX_FP_ITERS", raising=False)
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()
