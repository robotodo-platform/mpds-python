"""Python argument and lifetime safety, owned by the binding."""

import asyncio
import gc
from fractions import Fraction

import numpy as np
import pytest

from mpds import (
    ColumnCreateOptions,
    ColumnOpenOptions,
    CreateOptions,
    Dataset,
    OpenOptions,
)
from mpds.codecs import DataSample, DatasetCodecRegistry, Packet
from mpds.datatypes.tensor import Tensor
from mpds.codecs.data_json import JsonDecoder, JsonEncoder


def test_dataset_requires_native_factories():
    with pytest.raises(TypeError):
        Dataset()


def test_tensor_reinitialization_retains_exported_storage():
    original = np.arange(4, dtype=np.int16)
    replacement = np.arange(6, dtype=np.int16)
    tensor = Tensor(original)
    exported = np.asarray(tensor)
    tensor.__init__(replacement)
    np.testing.assert_array_equal(exported, original)
    assert np.shares_memory(np.asarray(tensor), replacement)
    with pytest.raises(TypeError):
        tensor.__init__(object())
    assert np.shares_memory(np.asarray(tensor), replacement)
    del tensor, original, replacement
    gc.collect()
    np.testing.assert_array_equal(exported, np.arange(4, dtype=np.int16))


@pytest.mark.parametrize("construct", [
    lambda: Packet(b"", None),
    lambda: DataSample(None, None),
    lambda: setattr(Packet(b"", Fraction(0)), "timestamp", None),
    lambda: setattr(DataSample(None, Fraction(0)), "timestamp", None),
])
def test_required_native_arguments_reject_none(construct):
    with pytest.raises(TypeError):
        construct()


def test_sync_codec_flush_from_running_event_loop(tmp_path):
    class BufferedJsonEncoder(JsonEncoder):
        def encode(self, frame):
            self._pending = frame

        def flush(self):
            super().flush()
            super().encode(self._pending)

    registry = DatasetCodecRegistry()
    registry.register_encoder("buffered-json", BufferedJsonEncoder, ["urn:ietf:rfc:8259"])
    path = str(tmp_path / "flush.mp4")
    spec = {"index": {"type": "fraction"}, "columns": {"value": {"type": "object"}}}

    async def workflow():
        writer = Dataset.create(path, CreateOptions(
            spec, codec_registry=registry,
            column_options={"value": ColumnCreateOptions(encoder="buffered-json")},
        ))
        writer.__mpdataset_write__(Fraction(0), {"value": {"label": "retained"}})
        writer.close()
        reader = Dataset.open(path)
        assert reader[Fraction(0)]["value"] == {"label": "retained"}
        reader.close()

    asyncio.run(workflow())


def test_async_python_flush_is_rejected(tmp_path):
    class AsyncFlushEncoder(JsonEncoder):
        async def flush(self):
            pass

    class AsyncFlushDecoder(JsonDecoder):
        async def flush(self):
            pass

    registry = DatasetCodecRegistry()
    registry.register_encoder("async-json", AsyncFlushEncoder, ["urn:ietf:rfc:8259"])
    registry.register_decoder("async-json", AsyncFlushDecoder, ["urn:ietf:rfc:8259"])
    spec = {"index": {"type": "fraction"}, "columns": {"value": {"type": "object"}}}

    writer = Dataset.create(str(tmp_path / "invalid.mp4"), CreateOptions(
        spec, codec_registry=registry,
        column_options={"value": ColumnCreateOptions(encoder="async-json")},
    ))
    writer.__mpdataset_write__(Fraction(0), {"value": "test"})
    with pytest.raises(ValueError, match="flush\\(\\) must be synchronous"):
        writer.close()

    path = str(tmp_path / "valid.mp4")
    writer = Dataset.create(path, CreateOptions(spec))
    writer.__mpdataset_write__(Fraction(0), {"value": "test"})
    writer.close()
    reader = Dataset.open(path, OpenOptions(
        codec_registry=registry,
        column_options={"value": ColumnOpenOptions(decoder="async-json")},
    ))
    with pytest.raises(ValueError, match="flush\\(\\) must be synchronous"):
        reader[Fraction(0)]
    reader.close()
