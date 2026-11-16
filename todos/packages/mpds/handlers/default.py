# SPDX-License-Identifier: Apache-2.0

from typing import Iterable, Type

from mpds.dataset.base import MPFeatureMetadata
from mpds.handlers.base import ProtoMPHandler
from mpds.handlers.json import MPJSONHandler
from mpds.handlers.tensor import MPNumpyTensorHandler
from mpds.handlers.tensor_arraycodec import MPArrayCodecTensorHandler
from mpds.handlers.video import MPVideoHandler


handler_types = [
    MPJSONHandler,
    MPNumpyTensorHandler,
    MPArrayCodecTensorHandler,
    MPVideoHandler,
]


def mp_create_handler(
    metadata: MPFeatureMetadata,
    handler_types: Iterable[Type[ProtoMPHandler]] = handler_types,
):
    for handler_type in handler_types:
        if handler_type.supports(metadata):
            return handler_type(metadata)
    # TODO better msg
    raise NotImplementedError(metadata)