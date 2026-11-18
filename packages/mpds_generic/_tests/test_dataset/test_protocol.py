from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from uuid import UUID

import pytest

from mpds_generic.dataset.base import DatasetColumn
from mpds_generic.dataset.protocol import DatasetSample, Selection
from mpds_generic.primitives.interval import Interval


_START = datetime(2026, 1, 1)


class _Feature(Enum):
    FIRST = "first"
    SECOND = "second"


@dataclass
class _Payload:
    items: list[int]


@pytest.mark.parametrize(("coords", "requested"), [
    ([-1, 1, 3], [0, 2]),
    ([-1.25, 1.25, 3.25], [0.0, 2.5]),
    ([Fraction(-1, 3), Fraction(1, 3), Fraction(1)], [Fraction(0), Fraction(2, 3)]),
    ([Decimal("-1.1"), Decimal("1.1"), Decimal("3.3")], [Decimal(0), Decimal("2.2")]),
    ([_START + timedelta(days=i) for i in (0, 2, 4)],
     [_START + timedelta(days=i) for i in (1, 3)]),
    (["a", "c", "e"], ["b", "d"]),
])
@pytest.mark.parametrize("keys", [
    (7, 29),
    (_Feature.FIRST, _Feature.SECOND),
    (("sensor", 1), ("sensor", 2)),
    (UUID(int=1), UUID(int=2)),
])
def test_generic_dataset_preserves_coordinate_key_and_value_types(coords, requested, keys, dataset_type):
    values = [_Payload([i]) for i in range(6)]
    samples = [DatasetSample(coord, key, values[2 * i + j])
               for i, coord in enumerate(coords) for j, key in enumerate(keys)]
    dataset = dataset_type.open(samples)
    assert dataset[coords[0], keys[0]] == values[0]
    assert list(dataset.spec["columns"]) == list(keys)
    assert dataset.count() == {key: 3 for key in keys}
    assert dataset.index.to_list() == coords
    assert dataset.to_dict() == {key: values[j::2] for j, key in enumerate(keys)}
    assert list(dataset.enumerate())[1] == (coords[1], dict(zip(keys, values[2:4])))

    view = dataset[Interval(coords[0], coords[2]), [keys[1]]]
    assert list(view.spec["columns"]) == [keys[1]]
    assert view[[coords[1]]].to_list() == [{keys[1]: values[3]}]
    column = dataset[Interval(coords[0], coords[2]), keys[0]]
    assert isinstance(column, DatasetColumn)
    assert list(column) == values[::2]

    interpolated = dataset.interpolate("previous")
    selected = list(interpolated.__mpdataset_read__(Selection(requested, [keys[0]])))
    assert [sample.coord for sample in selected] == requested
    assert [sample.key for sample in selected] == [keys[0], keys[0]]
    assert selected[0].value == values[0]
    assert selected[1].value == values[2]

    writer = dataset_type.create(None, dataset.spec)
    writer.append({keys[0]: values[0]}, time=coords[0])
    assert writer[coords[0], keys[0]] == values[0]
