# SPDX-License-Identifier: Apache-2.0

import importlib.metadata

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
