"""JIT artifact cache, platform library discovery, and installation fingerprinting."""

from __future__ import annotations

from collections.abc import Iterator
import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import shutil
import uuid

import mim
from torch import fx


def _stat_sig(path: Path) -> str:
    try:
        st = path.stat()
        return f"{path.name}:{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return f"{path.name}:?"


def _loaded_module_paths() -> Iterator[str]:
    """Paths of the shared libraries loaded into this process, per platform."""
    system = platform.system()
    if system == "Linux":
        try:
            with open("/proc/self/maps") as maps:
                for line in maps:
                    if "/" in line:
                        yield line.rsplit(maxsplit=1)[-1]
        except OSError:
            pass
    elif system == "Darwin":
        libc = ctypes.CDLL(None)
        libc._dyld_image_count.restype = ctypes.c_uint32
        libc._dyld_get_image_name.restype = ctypes.c_char_p
        libc._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        for i in range(libc._dyld_image_count()):
            if name := libc._dyld_get_image_name(i):
                yield os.fsdecode(name)
    elif system == "Windows":
        import ctypes.wintypes as wt

        psapi = ctypes.WinDLL("psapi")
        kernel32 = ctypes.WinDLL("kernel32")
        handles = (wt.HMODULE * 1024)()
        needed = wt.DWORD()
        if psapi.EnumProcessModules(
            kernel32.GetCurrentProcess(), handles, ctypes.sizeof(handles), ctypes.byref(needed)
        ):
            buffer = ctypes.create_unicode_buffer(32768)
            for i in range(min(needed.value // ctypes.sizeof(wt.HMODULE), len(handles))):
                if kernel32.GetModuleFileNameW(handles[i], buffer, len(buffer)):
                    yield buffer.value


def _libmim_path() -> Path | None:
    """Locate the loaded libmim shared library (importing mim loads it)."""
    for entry in _loaded_module_paths():
        name = Path(entry).name.lower()
        if name.startswith("libmim.") or name in ("mim.dll", "libmim.dll"):
            return Path(entry)
    return None


def shared_lib_suffix() -> str:
    system = platform.system()
    if system == "Windows":
        return ".dll"
    return ".dylib" if system == "Darwin" else ".so"


@lru_cache(maxsize=1)
def mim_fingerprint() -> str:
    """Fingerprint of everything the compiled artifact depends on besides the graph.

    Covers the entire `mimir_frontend` package tree (`rglob("*.py")`), Python
    bindings, `libmim`, every file in the plugin directory (annex `.mim` files
    and `libmim_*` modules), and the `clang` binary used by `mim.JIT`.
    """
    pkg_root = Path(__file__).resolve().parents[1]
    parts = [getattr(mim, "__version__", "unversioned")]
    parts.extend(
        f"{p.relative_to(pkg_root)}:{_stat_sig(p)}"
        for p in sorted(pkg_root.rglob("*.py"))
    )
    parts.extend(_stat_sig(p) for p in sorted(Path(mim.__file__).parent.glob("_mim*")))
    if libmim := _libmim_path():
        parts.append(_stat_sig(libmim))
        plugin_dir = libmim.parent / "mim"
        if plugin_dir.is_dir():
            parts.extend(_stat_sig(p) for p in sorted(plugin_dir.iterdir()))
    if clang := shutil.which("clang"):
        parts.append(_stat_sig(Path(clang)))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def target_repr(target) -> str:
    """Canonical, process-independent representation of an FX node target."""
    if isinstance(target, str):
        return target
    module = getattr(target, "__module__", None)
    qualname = getattr(target, "__qualname__", None)
    if qualname:
        return f"{module}.{qualname}" if module else qualname
    return str(target)


def cache_key(gm: fx.GraphModule, input_shapes) -> str:
    hasher = hashlib.sha256(mim_fingerprint().encode())
    for node in gm.graph.nodes:
        args = fx.node.map_arg((node.args, node.kwargs), lambda n: f"%{n.name}")
        hasher.update(f"{node.op}|{target_repr(node.target)}|{args!r}\n".encode())
    hasher.update(repr(input_shapes).encode())
    return hasher.hexdigest()[:16]


def default_cache_dir() -> Path:
    system = platform.system()
    if system == "Windows":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif system == "Darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "mimir-frontend" / "jit"


def cache_store(cache_dir: Path, sources: list[Path]) -> None:
    """Atomically publish the compiled artifacts into the cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for src in sources:
        if not src.exists():
            continue
        tmp = cache_dir / f".{src.name}.{uuid.uuid4().hex}"
        shutil.copy(src, tmp)
        try:
            os.replace(tmp, cache_dir / src.name)
        except OSError:
            tmp.unlink(missing_ok=True)


def load_cached_library(path: Path):
    """Load a cache entry, discarding an invalid shared library."""
    try:
        return ctypes.cdll.LoadLibrary(str(path))
    except OSError:
        path.unlink(missing_ok=True)
        return None
