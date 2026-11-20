# SPDX-License-Identifier: Apache-2.0
"""MPDS Python API backed by mpds-core."""


def _load_runtimes() -> None:
    from importlib.metadata import entry_points

    for provider in entry_points(group="mpds.runtime.v1"):
        provider.load()()


_load_runtimes()


from mpds.dataset import (
    ColumnCreateOptions,
    ColumnOpenOptions,
    CreateOptions,
    Dataset,
    DatasetSpec,
    OpenOptions,
)

from mpds.datatypes.image import Image
from mpds.datatypes.tensor import Tensor

__all__ = [
    "Dataset",
    "Image",
    "Tensor",
    "DatasetSpec",
    "CreateOptions",
    "OpenOptions",
    "ColumnCreateOptions",
    "ColumnOpenOptions",
]
