import ctypes
import json
import os
from collections.abc import Iterable
from pathlib import Path


_libraries: list[ctypes.CDLL] = []
_dll_directories: list[object] = []


def _load_runtime(package_paths: Iterable[str]) -> None:
    for package_path in package_paths:
        manifest = Path(package_path) / "lib/runtime.json"
        if not manifest.is_file():
            continue
        runtime = json.loads(manifest.read_text())
        library_dir = manifest.parent
        if os.name == "nt":
            _dll_directories.append(os.add_dll_directory(str(library_dir)))
        for name in runtime.get("libraries", [runtime["library"]]):
            _libraries.append(ctypes.CDLL(str(library_dir / name),
                                          mode=getattr(ctypes, "RTLD_GLOBAL", 0)))
        return
