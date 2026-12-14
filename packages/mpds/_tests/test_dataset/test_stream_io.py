# SPDX-License-Identifier: Apache-2.0
import gc
import io
from fractions import Fraction

import pytest

from mpds import Dataset


SPEC = {"coords": {"type": "fraction"}, "columns": {"value": {"type": "object"}}}


def test_bytesio_roundtrip_and_replacement():
    buffer = io.BytesIO(b"x" * 65536)
    buffer.seek(20)
    with Dataset.create(buffer, spec=SPEC) as writer:
        writer.append({"value": "saved"}, coord=Fraction(1, 4))
    writer.close()
    assert not buffer.closed
    assert len(buffer.getvalue()) < 65536

    buffer.seek(0, io.SEEK_END)
    with Dataset.open(buffer) as reader:
        assert reader.coords.to_list() == [Fraction(1, 4)]
        assert reader[Fraction(1, 4), "value"] == "saved"
    assert not buffer.closed


def test_binary_files_interoperate_with_paths(tmp_path):
    path = tmp_path / "dataset.mp4"
    with path.open("w+b") as handle:
        with Dataset.create(handle, spec=SPEC) as writer:
            writer.append({"value": 42}, coord=0)
        assert not handle.closed

    with Dataset.open(path) as reader:
        assert reader[0, "value"] == 42

    with Dataset.create(path, spec=SPEC) as writer:
        writer.append({"value": 43}, coord=0)

    with path.open("rb") as handle:
        with Dataset.open(handle) as reader:
            assert reader[0, "value"] == 43
        assert not handle.closed


class ShortTransferStream:
    def __init__(self):
        self.buffer = io.BytesIO()

    def read(self, size):
        return self.buffer.read(min(size, 7))

    def write(self, data):
        return self.buffer.write(data[:7])

    def seek(self, offset, whence):
        return self.buffer.seek(offset, whence)

    def tell(self):
        return self.buffer.tell()

    def truncate(self, size):
        return self.buffer.truncate(size)

    def flush(self):
        self.buffer.flush()


def test_short_transfers_and_interleaved_iterators_retain_stream():
    buffer = ShortTransferStream()
    with Dataset.create(buffer, spec=SPEC) as writer:
        writer.append({"value": "first"}, coord=0)
        writer.append({"value": "second"}, coord=1)
    del writer

    reader = Dataset.open(buffer)
    left = iter(reader.__mpdataset_read__())
    right = iter(reader.__mpdataset_read__())
    del reader, buffer
    gc.collect()
    assert next(left).value == next(right).value == "first"
    assert next(right).value == next(left).value == "second"


def test_stream_mode_errors(tmp_path):
    class Unseekable(io.BytesIO):
        def seekable(self):
            return False

    with pytest.raises(TypeError, match="binary"):
        Dataset.open(io.StringIO())
    with pytest.raises(io.UnsupportedOperation, match="seekable"):
        Dataset.open(Unseekable())

    buffer = io.BytesIO()
    buffer.close()
    with pytest.raises(ValueError, match="closed"):
        Dataset.open(buffer)

    path = tmp_path / "dataset.mp4"
    path.touch()
    with path.open("rb") as handle:
        with pytest.raises(io.UnsupportedOperation, match="writable"):
            Dataset.create(handle, spec=SPEC)
    with path.open("a+b") as handle:
        with pytest.raises(io.UnsupportedOperation, match="arbitrary offsets"):
            Dataset.create(handle, spec=SPEC)


def test_stream_read_error_reaches_open():
    class FailingRead(io.BytesIO):
        def read(self, size):
            if size:
                raise OSError("source unavailable")
            return b""

    buffer = FailingRead(b"x" * 64)
    with pytest.raises(RuntimeError, match="read: source unavailable"):
        Dataset.open(buffer)
    assert not buffer.closed


def test_stream_flush_error_reaches_close():
    class FailingFlush(io.BytesIO):
        def flush(self):
            raise OSError("destination unavailable")

    buffer = FailingFlush()
    writer = Dataset.create(buffer, spec=SPEC)
    writer.append({"value": "saved"}, coord=0)
    with pytest.raises(RuntimeError, match="flush: destination unavailable"):
        writer.close()
    assert not buffer.closed
