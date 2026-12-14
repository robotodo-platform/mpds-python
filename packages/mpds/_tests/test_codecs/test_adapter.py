# SPDX-License-Identifier: Apache-2.0
"""Python argument and lifetime safety, owned by the binding."""

import asyncio
from fractions import Fraction

import pytest

from mpds import (
    ColumnCreateOptions,
    ColumnOpenOptions,
    CreateOptions,
    Dataset,
    OpenOptions,
)
from mpds.codecs.common import DatasetCodecRegistry
from mpds.codecs.data_json.codec import JsonDecoder, JsonEncoder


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
    spec = {"coords": {"type": "fraction"}, "columns": {"value": {"type": "object"}}}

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
    spec = {"coords": {"type": "fraction"}, "columns": {"value": {"type": "object"}}}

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


@pytest.mark.parametrize("operation", ["encode", "decode"])
def test_python_codec_errors_cross_native_boundary(tmp_path, operation):
    class FailingEncoder(JsonEncoder):
        def encode(self, frame):
            raise ValueError("user codec failed")

    class FailingDecoder(JsonDecoder):
        def decode(self, sample):
            raise ValueError("user codec failed")

    registry = DatasetCodecRegistry()
    registry.register_encoder("failing", FailingEncoder, ["urn:ietf:rfc:8259"])
    registry.register_decoder("failing", FailingDecoder, ["urn:ietf:rfc:8259"])
    path = str(tmp_path / "callback-error.mp4")
    spec = {"coords": {"type": "fraction"}, "columns": {"value": {"type": "object"}}}
    if operation == "encode":
        writer = Dataset.create(path, CreateOptions(spec, codec_registry=registry, column_options={"value": ColumnCreateOptions(encoder="failing")}))
        with pytest.raises(RuntimeError, match="user codec failed"):
            writer.append({"value": 7}, coord=Fraction(0))
        with pytest.raises(RuntimeError):
            writer.close()
    else:
        with Dataset.create(path, CreateOptions(spec)) as writer:
            writer.append({"value": 7}, coord=Fraction(0))
        with Dataset.open(path, OpenOptions(codec_registry=registry, column_options={"value": ColumnOpenOptions(decoder="failing")})) as reader:
            with pytest.raises(RuntimeError, match="user codec failed"):
                reader[Fraction(0)]
