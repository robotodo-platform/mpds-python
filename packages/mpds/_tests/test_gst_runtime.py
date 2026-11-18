import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sysconfig

import pytest


def test_companion_runtime_provides_dav1d(tmp_path):
    try:
        importlib.metadata.distribution("mpds-gst")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("mpds-gst is not installed")

    import mpds

    runtime = next(Path(path) / "lib" for path in mpds.__path__
                   if (Path(path) / "lib/runtime.json").is_file())
    manifest = json.loads((runtime / "runtime.json").read_text())
    search_path = sysconfig.get_path("scripts") + os.pathsep + os.environ.get("PATH", "")
    inspect = shutil.which("gst-inspect-1.0", path=search_path)
    assert inspect, "GStreamer CLI tools are required to test the runtime"
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GST_")}
    environment["GST_PLUGIN_SYSTEM_PATH_1_0"] = str(runtime / manifest["plugin_directory"])
    environment["GST_REGISTRY_1_0"] = str(tmp_path / "registry.bin")
    result = subprocess.run([inspect, "dav1ddec"], env=environment,
                            check=True, text=True, stdout=subprocess.PIPE)
    filename = next(line.split(None, 1)[1] for line in result.stdout.splitlines()
                    if line.strip().startswith("Filename "))
    assert Path(filename).resolve().is_relative_to(runtime.resolve()), filename
