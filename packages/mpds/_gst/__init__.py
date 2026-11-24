# SPDX-License-Identifier: Apache-2.0
"""Activate the wheel-bundled GStreamer runtime before native MPDS imports."""

import ctypes
import json
import os
from pathlib import Path
import sys


_handles: list[ctypes.CDLL] = []


def load() -> None:
    """Load the bundled runtime, while retaining normal system plugin search."""
    if _handles:
        return

    root = Path(__file__).resolve().parent
    library_dir = root / "lib"
    manifest = library_dir / "runtime.json"
    if not manifest.is_file():
        # Source-tree / Pixi development uses the environment's GStreamer.
        return

    runtime = json.loads(manifest.read_text(encoding="utf-8"))
    plugins = library_dir / runtime["plugin_directory"]
    scanner = root / "libexec" / "gstreamer-1.0" / "gst-plugin-scanner"
    if not scanner.is_file() or not plugins.is_dir():
        raise RuntimeError("Bundled GStreamer is incomplete")

    previous = os.environ.get("GST_PLUGIN_PATH_1_0")
    if previous is None:
        previous = os.environ.get("GST_PLUGIN_PATH")
    plugin_paths = [str(plugins)]
    if previous:
        plugin_paths.append(previous)
    if sys.platform.startswith("linux") and "GST_PLUGIN_SYSTEM_PATH_1_0" not in os.environ:
        # Cerbero was built with its own prefix; that prefix is not the
        # distribution's plugin directory. Retain standard Linux locations
        # for platform codecs (e.g. Jetson's nvv4l2 implementation).
        for base in (Path("/usr/lib"), Path("/usr/lib64"), Path("/usr/local/lib")):
            for candidate in (base / "gstreamer-1.0", *base.glob("*/gstreamer-1.0")):
                if candidate.is_dir() and str(candidate) not in plugin_paths:
                    plugin_paths.append(str(candidate))
    os.environ["GST_PLUGIN_PATH_1_0"] = os.pathsep.join(plugin_paths)
    os.environ.setdefault("GST_PLUGIN_SCANNER_1_0", str(scanner))
    # GST_PLUGIN_SYSTEM_PATH_1_0 is deliberately unchanged.

    for name in runtime["libraries"]:
        if Path(name).name != name:
            raise ValueError(f"Invalid GStreamer library name: {name!r}")
        path = library_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        _handles.append(ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL))

    core = library_dir / "libmpds_core.so"
    if core.is_file():
        _handles.append(ctypes.CDLL(str(core), mode=ctypes.RTLD_GLOBAL))
