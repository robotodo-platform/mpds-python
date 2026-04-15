# SPDX-License-Identifier: Apache-2.0

import importlib.metadata


try:
    __version__ = importlib.metadata.version(__name__)
except importlib.metadata.PackageNotFoundError:
    __version__ = None
