"""Dataset configuration and codec registration."""

from .codec_registry import DatasetCodecRegistry
from .dataset import CodecCategory

__all__ = ["CodecCategory", "DatasetCodecRegistry"]
