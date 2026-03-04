# SPDX-License-Identifier: GPL-3.0-or-later

import json
import warnings
import collections

# TODO
import av
import av.container
import PIL.Image
import numpy
import mimeparse
from mpds.handlers.base import Unsupported, UnsupportedType, ProtoHandler


class JSONHandler(ProtoHandler):
    # TODO
    supported_data_types = [
        "application/json",
    ]

    def resolve_codec(self, data_type: str, container: av.container.Container | None = None):
        return None, {}

    def save(self, data: ..., data_type: str):
        # TODO match mime
        return av.Packet(json.dumps(data, ensure_ascii=False).encode("utf-8"))
    
    def load(self, data_encoded: av.Packet, data_type: str):
        # TODO match mime
        return json.loads(bytes(data_encoded))