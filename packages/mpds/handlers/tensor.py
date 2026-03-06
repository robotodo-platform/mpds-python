# SPDX-License-Identifier: Apache-2.0

import io
import json
import warnings
import collections

# TODO
import av
import av.container
import PIL.Image
import mimeparse
import numpy
from mpds.handlers.base import Unsupported, UnsupportedType, ProtoHandler


class TensorHandler(ProtoHandler):
    # TODO
    supported_data_types = [
        "application/x-npy",
    ]

    def resolve_codec(self, data_type: str, container: av.container.Container | None = None):
        return None, {}

    def save(self, data: ..., data_type: str):
        buffer = io.BytesIO()
        numpy.save(buffer, data)
        return av.Packet(buffer.getbuffer())
    
    def load(self, data_encoded: av.Packet, data_type: str):
        match mimeparse.parse_mime_type(data_type):
            case "application", "x-npy", params:
                match params.get("homogeneous"):
                    case "true":
                        ...
        buffer = io.BytesIO(memoryview(data_encoded))
        return numpy.load(buffer)