import ctypes
from pathlib import Path
import platform

import pytest

from mimir_frontend.backend import load_cached_library, shared_lib_suffix


@pytest.mark.parametrize(
    ("system", "suffix"),
    [("Linux", ".so"), ("Darwin", ".dylib"), ("Windows", ".dll")],
)
def test_shared_library_suffix_is_platform_specific(system, suffix, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: system)
    assert shared_lib_suffix() == suffix


def test_invalid_cached_library_is_removed(tmp_path: Path, monkeypatch):
    cached_library = tmp_path / f"broken{shared_lib_suffix()}"
    cached_library.write_bytes(b"not a shared library")

    def reject(_):
        raise OSError("invalid shared library")

    monkeypatch.setattr(ctypes.cdll, "LoadLibrary", reject)

    assert load_cached_library(cached_library) is None
    assert not cached_library.exists()
