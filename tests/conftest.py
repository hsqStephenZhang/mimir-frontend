"""Root pytest fixtures for MimIR frontend tests."""

from __future__ import annotations

import mim
import pytest

from helpers import make_world


@pytest.fixture
def world() -> mim.World:
    return make_world()
