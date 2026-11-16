# SPDX-License-Identifier: Apache-2.0

import importlib.metadata
import os
from pathlib import Path

# Windows must be told where the optional runtime's DLLs live before native
# modules are imported. This does not change PATH or GStreamer settings.
_gst_dll_directory = None
if os.name == "nt":
    _gst_lib = Path(__file__).resolve().parent / "lib"
    if _gst_lib.is_dir():
        _gst_dll_directory = os.add_dll_directory(str(_gst_lib))

from mpds.dataset.base import MPMetadata, MPFeatureMetadata
from mpds.dataset.stdv1 import MPDataset
from mpds.device import mp_devices_available, mp_use_device
from mpds.options import mp_set_options


__all__ = [
    "MPDataset",
    "MPMetadata",
    "MPFeatureMetadata",
    "mp_devices_available",
    "mp_use_device",
    "mp_set_options",
]


try:
    __version__ = importlib.metadata.version(__name__)
except importlib.metadata.PackageNotFoundError:
    __version__ = None
