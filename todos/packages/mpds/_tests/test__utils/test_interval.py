# SPDX-License-Identifier: Apache-2.0

import dataclasses

import pytest
from mpds._utils.interval import Interval, Segment, SegmentSet


@dataclasses.dataclass(frozen=True)
class Frame:
    name: str
    interval: Interval


class TestInterval:
    @pytest.mark.parametrize(
        ("a", "b", "expected"),
        [
            (Interval(0, 1, inclusive=(True, False)), Interval(1, 2, inclusive=(True, False)), False),
            (Interval(0, 1, inclusive=(True, True)), Interval(1, 2, inclusive=(True, False)), True),
            (Interval(0, 1, inclusive=(True, False)), Interval(1, 1, inclusive=(True, True)), False),
            (Interval(0, 1, inclusive=(True, True)), Interval(1, 1, inclusive=(True, True)), True),
            (Interval(0, 0, inclusive=(False, False)), Interval(0, 1), False),
            (Interval(0, 0, inclusive=(True, True)), Interval(0, 1, inclusive=(False, True)), False),
        ],
    )
    def test_intersects_respects_inclusiveness(self, a, b, expected):
        assert a.intersects(b) is expected

    @pytest.mark.parametrize(
        ("base", "other", "expected"),
        [
            (
                Interval(0, 10),
                Interval(3, 7),
                (
                    Interval(0, 3, inclusive=(True, False)),
                    Interval(3, 7),
                    Interval(7, 10, inclusive=(False, True)),
                ),
            ),
            (
                Interval(0, 10),
                Interval(10, 20),
                (
                    Interval(0, 10, inclusive=(True, False)),
                    Interval(10, 10),
                    None,
                ),
            ),
            (
                Interval(0, 10),
                Interval(10, 20, inclusive=(False, True)),
                (
                    Interval(0, 10),
                    None,
                    None,
                ),
            ),
            (
                Interval(0, 10),
                Interval(-5, 0),
                (
                    None,
                    Interval(0, 0),
                    Interval(0, 10, inclusive=(False, True)),
                ),
            ),
            (
                Interval(0, 10),
                Interval(-5, 0, inclusive=(True, False)),
                (
                    None,
                    None,
                    Interval(0, 10),
                ),
            ),
        ],
    )
    def test_partition_respects_inclusiveness(self, base, other, expected):
        assert base.partition(other) == expected

    @pytest.mark.parametrize(
        ("a", "b", "expected"),
        [
            (
                Interval(0, 10, inclusive=(True, False)),
                Interval(10, 20, inclusive=(True, False)),
                Interval(10, 10, inclusive=(False, False)),
            ),
            (
                Interval(0, 10, inclusive=(True, True)),
                Interval(10, 20, inclusive=(True, False)),
                Interval(10, 10, inclusive=(True, True)),
            ),
            (
                Interval(0, 10, inclusive=(True, False)),
                Interval(5, 15, inclusive=(False, True)),
                Interval(5, 10, inclusive=(False, False)),
            ),
        ],
    )
    def test_intersect_respects_inclusiveness(self, a, b, expected):
        assert Interval.intersect(a, b) == expected

    def test_intersect_accepts_multiple_intervals(self):
        assert Interval.intersect(
            Interval(0, 10),
            Interval(3, 8),
            Interval(5, 12),
        ) == Interval(5, 8)


class TestSegment:
    def test_interval_uses_frame_intervals_not_point_keys(self):
        segment = Segment(
            [
                Frame("a", Interval(0, 10, inclusive=(True, False))),
                Frame("b", Interval(10, 20, inclusive=(True, False))),
            ],
            key_func=lambda frame: frame.interval,
        )

        assert segment.interval == Interval(0, 20, inclusive=(True, False))

    @pytest.mark.parametrize(
        ("query", "expected_names"),
        [
            (Interval(0, 10, inclusive=(True, False)), ["a"]),
            (Interval(0, 10, inclusive=(True, True)), ["a", "b"]),
            (Interval(10, 10, inclusive=(True, True)), ["a", "b"]),
            (Interval(10, 10, inclusive=(False, False)), []),
            (Interval(10, 20, inclusive=(False, False)), ["b"]),
            (Interval(20, 30, inclusive=(True, False)), []),
        ],
    )
    def test_slice_selects_whole_overlapping_frames(self, query, expected_names):
        segment = Segment(
            [
                Frame("a", Interval(0, 10, inclusive=(True, True))),
                Frame("b", Interval(10, 20, inclusive=(True, False))),
            ],
            key_func=lambda frame: frame.interval,
        )

        assert [frame.name for frame in segment.slice(query)] == expected_names

    def test_slice_does_not_trim_frame_intervals(self):
        segment = Segment(
            [
                Frame("a", Interval(0, 10, inclusive=(True, False))),
                Frame("b", Interval(10, 20, inclusive=(True, False))),
                Frame("c", Interval(20, 30, inclusive=(True, False))),
            ],
            key_func=lambda frame: frame.interval,
        )

        sliced = segment.slice(Interval(5, 15, inclusive=(True, False)))

        assert [frame.name for frame in sliced] == ["a", "b"]
        assert sliced.interval == Interval(0, 20, inclusive=(True, False))

    def test_partition_is_frame_group_split_not_geometric_split(self):
        segment = Segment(
            [
                Frame("a", Interval(0, 10, inclusive=(True, False))),
                Frame("b", Interval(10, 20, inclusive=(True, False))),
                Frame("c", Interval(20, 30, inclusive=(True, False))),
            ],
            key_func=lambda frame: frame.interval,
        )

        left, middle, right = segment.partition(Interval(5, 15, inclusive=(True, False)))

        assert [frame.name for frame in left] == []
        assert [frame.name for frame in middle] == ["a", "b"]
        assert [frame.name for frame in right] == ["c"]

    def test_unsorted_frames_are_sorted_by_interval_begin(self):
        segment = Segment(
            [
                Frame("c", Interval(20, 30, inclusive=(True, False))),
                Frame("a", Interval(0, 10, inclusive=(True, False))),
                Frame("b", Interval(10, 20, inclusive=(True, False))),
            ],
            key_func=lambda frame: frame.interval,
        )

        assert [frame.name for frame in segment] == ["a", "b", "c"]
        assert segment.interval == Interval(0, 30, inclusive=(True, False))

    def test_empty_segment(self):
        segment = Segment(
            [],
            key_func=lambda frame: frame.interval,
        )

        assert segment.is_empty
        assert segment.interval is None


class TestSegmentSet:
    @pytest.mark.parametrize(
        ("segments", "query", "expected"),
        [
            (
                [
                    Segment(
                        [Frame("a", Interval(0, 10, inclusive=(True, False)))],
                        key_func=lambda frame: frame.interval,
                    ),
                    Segment(
                        [Frame("b", Interval(10, 20, inclusive=(True, False)))],
                        key_func=lambda frame: frame.interval,
                    ),
                ],
                Interval(0, 20, inclusive=(True, False)),
                True,
            ),
            (
                [
                    Segment(
                        [Frame("a", Interval(0, 10, inclusive=(True, False)))],
                        key_func=lambda frame: frame.interval,
                    ),
                    Segment(
                        [Frame("b", Interval(10, 20, inclusive=(False, False)))],
                        key_func=lambda frame: frame.interval,
                    ),
                ],
                Interval(0, 20, inclusive=(True, False)),
                False,
            ),
            (
                [
                    Segment(
                        [Frame("a", Interval(0, 10, inclusive=(True, True)))],
                        key_func=lambda frame: frame.interval,
                    ),
                    Segment(
                        [Frame("b", Interval(10, 20, inclusive=(False, False)))],
                        key_func=lambda frame: frame.interval,
                    ),
                ],
                Interval(0, 20, inclusive=(True, False)),
                True,
            ),
            (
                [
                    Segment(
                        [Frame("a", Interval(0, 10, inclusive=(True, False)))],
                        key_func=lambda frame: frame.interval,
                    ),
                    Segment(
                        [Frame("b", Interval(20, 30, inclusive=(True, False)))],
                        key_func=lambda frame: frame.interval,
                    ),
                ],
                Interval(0, 30, inclusive=(True, False)),
                False,
            ),
            (
                [
                    Segment(
                        [Frame("a", Interval(0, 10, inclusive=(True, False)))],
                        key_func=lambda frame: frame.interval,
                    ),
                    Segment(
                        [Frame("b", Interval(10, 20, inclusive=(True, False)))],
                        key_func=lambda frame: frame.interval,
                    ),
                ],
                Interval(10, 10, inclusive=(True, True)),
                True,
            ),
            (
                [
                    Segment(
                        [Frame("a", Interval(0, 10, inclusive=(True, False)))],
                        key_func=lambda frame: frame.interval,
                    ),
                    Segment(
                        [Frame("b", Interval(10, 20, inclusive=(False, False)))],
                        key_func=lambda frame: frame.interval,
                    ),
                ],
                Interval(10, 10, inclusive=(True, True)),
                False,
            ),
        ],
    )
    def test_contains_respects_segment_inclusiveness(self, segments, query, expected):
        assert SegmentSet(segments).contains(query) is expected

    def test_get_returns_existing_segments_and_missing_intervals(self):
        segment_set = SegmentSet(
            [
                Segment(
                    [Frame("a", Interval(0, 10, inclusive=(True, False)))],
                    key_func=lambda frame: frame.interval,
                ),
                Segment(
                    [Frame("b", Interval(20, 30, inclusive=(True, False)))],
                    key_func=lambda frame: frame.interval,
                ),
            ]
        )

        result = segment_set.get(Interval(5, 25, inclusive=(True, False)))

        assert isinstance(result[0], Segment)
        assert [frame.name for frame in result[0]] == ["a"]
        assert result[1] == Interval(10, 20, inclusive=(True, False))
        assert isinstance(result[2], Segment)
        assert [frame.name for frame in result[2]] == ["b"]

    def test_get_reports_point_gap_at_open_boundary(self):
        segment_set = SegmentSet(
            [
                Segment(
                    [Frame("a", Interval(0, 10, inclusive=(True, False)))],
                    key_func=lambda frame: frame.interval,
                ),
                Segment(
                    [Frame("b", Interval(10, 20, inclusive=(False, False)))],
                    key_func=lambda frame: frame.interval,
                ),
            ]
        )

        result = segment_set.get(Interval(0, 20, inclusive=(True, False)))

        assert isinstance(result[0], Segment)
        assert [frame.name for frame in result[0]] == ["a"]
        assert result[1] == Interval(10, 10, inclusive=(True, True))
        assert isinstance(result[2], Segment)
        assert [frame.name for frame in result[2]] == ["b"]

    def test_setdefault_fills_only_missing_coverage(self):
        segment_set = SegmentSet(
            [
                Segment(
                    [Frame("a", Interval(0, 10, inclusive=(True, False)))],
                    key_func=lambda frame: frame.interval,
                )
            ]
        )

        calls = []

        def factory(interval):
            calls.append(interval)
            return Segment(
                [Frame("new", interval)],
                key_func=lambda frame: frame.interval,
                interval=interval,
            )

        result = segment_set.setdefault(
            Interval(5, 15, inclusive=(True, False)),
            factory,
        )

        assert len(result) == 2
        assert isinstance(result[0], Segment)
        assert [frame.name for frame in result[0]] == ["a"]
        assert isinstance(result[1], Segment)
        assert [frame.name for frame in result[1]] == ["new"]
        assert calls == [Interval(10, 15, inclusive=(True, False))]

    def test_setdefault_skips_fully_covered_multi_segment_interval(self):
        segment_set = SegmentSet(
            [
                Segment(
                    [Frame("a", Interval(0, 10, inclusive=(True, False)))],
                    key_func=lambda frame: frame.interval,
                ),
                Segment(
                    [Frame("b", Interval(10, 20, inclusive=(True, False)))],
                    key_func=lambda frame: frame.interval,
                ),
            ]
        )

        calls = []

        result = segment_set.setdefault(
            Interval(0, 20, inclusive=(True, False)),
            lambda interval: calls.append(interval),
        )

        assert len(result) == 2
        assert isinstance(result[0], Segment)
        assert [frame.name for frame in result[0]] == ["a"]
        assert isinstance(result[1], Segment)
        assert [frame.name for frame in result[1]] == ["b"]
        assert calls == []

    # TODO determine actual desired behavior before enabling this test
    @pytest.mark.skip(reason="not yet implemented")
    def test_setdefault_uses_enclosing_interval_when_factory_underproduces(self):
        segment_set = SegmentSet([])

        def factory(interval):
            assert interval == Interval(0, 10, inclusive=(True, False))
            return Segment(
                [
                    Frame("new", Interval(2, 8, inclusive=(True, False))),
                ],
                key_func=lambda frame: frame.interval,
                interval=Interval.enclose(
                    interval,
                    Interval(2, 8, inclusive=(True, False)),
                ),
            )

        result = segment_set.setdefault(
            Interval(0, 10, inclusive=(True, False)),
            factory,
        )

        assert len(result) == 1
        assert isinstance(result[0], Segment)
        assert [frame.name for frame in result[0]] == ["new"]
        assert result[0].interval == Interval(0, 10, inclusive=(True, False))
        assert segment_set.contains(Interval(0, 10, inclusive=(True, False)))

    # TODO determine actual desired behavior before enabling this test
    @pytest.mark.skip(reason="not yet implemented")
    def test_setdefault_uses_enclosing_interval_when_factory_overproduces(self):
        segment_set = SegmentSet([])

        def factory(interval):
            assert interval == Interval(5, 10, inclusive=(True, False))
            return Segment(
                [
                    Frame("new", Interval(0, 20, inclusive=(True, False))),
                ],
                key_func=lambda frame: frame.interval,
                interval=Interval.enclose(
                    interval,
                    Interval(0, 20, inclusive=(True, False)),
                ),
            )

        result = segment_set.setdefault(
            Interval(5, 10, inclusive=(True, False)),
            factory,
        )

        assert len(result) == 1
        assert isinstance(result[0], Segment)
        assert [frame.name for frame in result[0]] == ["new"]
        assert result[0].interval == Interval(0, 20, inclusive=(True, False))
        assert segment_set.contains(Interval(5, 10, inclusive=(True, False)))

    def test_delete_removes_whole_overlapping_frame_groups(self):
        segment_set = SegmentSet(
            [
                Segment(
                    [
                        Frame("a", Interval(0, 10, inclusive=(True, False))),
                        Frame("b", Interval(10, 20, inclusive=(True, False))),
                        Frame("c", Interval(20, 30, inclusive=(True, False))),
                    ],
                    key_func=lambda frame: frame.interval,
                )
            ]
        )

        segment_set.delete(Interval(5, 15, inclusive=(True, False)))

        result = segment_set.get(Interval(0, 30, inclusive=(True, False)))

        assert len(result) == 1
        assert isinstance(result[0], Segment)
        assert [frame.name for frame in result[0]] == ["a", "b", "c"]
