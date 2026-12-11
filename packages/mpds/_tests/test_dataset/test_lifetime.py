# SPDX-License-Identifier: Apache-2.0
"""Python argument and lifetime safety, owned by the binding."""

import gc
from fractions import Fraction

import pytest

from mpds import CreateOptions, Dataset


from mpds_generic.dataset.protocol import DatasetSample, Selection


def test_dataset_requires_native_factories():
    with pytest.raises(TypeError):
        Dataset()


def test_protocol_arguments_and_native_iterator_lifetime(tmp_path):
    path = str(tmp_path / "read-api.mp4")
    writer = Dataset.create(path, CreateOptions({
        "coords": {"type": "fraction"},
        "columns": {"value": {"type": "object"}},
    }))
    with pytest.raises(TypeError):
        writer.__mpdataset_write__(None, {})
    with pytest.raises(TypeError):
        writer.__mpdataset_write__(Fraction(0), None)
    writer.__mpdataset_write__(Fraction(3, 25), {"value": {"label": "retained"}})
    writer.close()
    writer.close()  # Native close owns idempotence.
    reader = Dataset.open(path)
    with pytest.raises(TypeError):
        list(reader.__mpdataset_read__(Selection([None])))
    with pytest.raises(TypeError):
        reader.__mpdataset_count__(Selection([None]))
    with pytest.raises(TypeError):
        reader.__mpdataset_get_coord_range__(Selection([None]))
    expected = {"value": {"label": "retained"}}
    assert reader[Fraction(3, 25)] == expected
    assert [(sample.key, sample.value) for sample in
            reader.__mpdataset_read__(Selection([Fraction(3, 25)], ["value"]))] == [
                ("value", expected["value"]),
            ]
    assert list(reader.__mpdataset_read__(Selection([Fraction(3, 25)], []))) == []
    assert list(reader.__mpdataset_read__(Selection([]))) == []
    iterator = reader.__mpdataset_read__(Selection(keys=["value"]))
    del reader
    gc.collect()
    sample = next(iterator)
    assert isinstance(sample, DatasetSample)
    assert sample.key == "value"
    assert (sample.coord.numerator, sample.coord.denominator) == (3, 25)
    assert sample.value == expected["value"]
    with pytest.raises(StopIteration):
        next(iterator)
    del iterator
    gc.collect()
    assert sample.value == expected["value"]
