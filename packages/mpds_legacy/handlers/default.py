# SPDX-License-Identifier: Apache-2.0

import av
import av.container
import mimeparse
from mpds_legacy.handlers.json import JSONHandler
from mpds_legacy.handlers.tensor import TensorHandler
from mpds_legacy.handlers.video import VideoHandler
from mpds_legacy.handlers.base import Unsupported, UnsupportedType, ProtoHandler



class Handler(ProtoHandler):
    supported_data_types = [
        "*/*"
    ]

    def __init__(self, handlers: list[ProtoHandler] | None = None):
        if handlers is None:
            handlers = list()
        self._handlers = list(handlers)

    def add_handler(self, handler: ProtoHandler):
        self._handlers.append(handler)

    # TODO cache?
    def resolve_handlers(self, data_type: str):
        handler_fitnesses = list[tuple[ProtoHandler, float]]()
        for handler in self._handlers:
            fitness, _ = mimeparse.quality_and_fitness_parsed(data_type, [
                mimeparse.parse_media_range(supported_data_type)
                for supported_data_type in handler.supported_data_types
            ])
            if fitness <= 0.:
                continue
            handler_fitnesses.append((handler, fitness))
            
        def _key_func(x): 
            _, fitness = x
            return fitness
        return sorted(handler_fitnesses, key=_key_func, reverse=True)
    
    def resolve_codec(
        self, 
        data_type: str, 
        container: av.container.OutputContainer | None = None,
    ):
        result = Unsupported
        # TODO prefilter by type
        for handler, _ in self.resolve_handlers(data_type):
            result = handler.resolve_codec(
                data_type=data_type,
                container=container,
            )
            match result:
                case UnsupportedType():
                    continue
                case _:
                    return result
        return result

    def save(self, data: ..., data_type: str):
        result = Unsupported
        for handler, _ in self.resolve_handlers(data_type):
            result = handler.save(data, data_type=data_type)
            match result:
                case UnsupportedType():
                    continue
                case _:
                    return result
        return result
    
    def load(self, data_encoded: av.Packet | av.AudioFrame | av.VideoFrame, data_type: str):
        result = Unsupported
        for handler, _ in self.resolve_handlers(data_type):
            result = handler.load(data_encoded, data_type=data_type)
            match result:
                case UnsupportedType():
                    continue
                case _:
                    return result
        return result
        

handler = Handler([
    JSONHandler(),
    TensorHandler(),
    VideoHandler(),
])
