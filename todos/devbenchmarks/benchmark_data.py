# SPDX-License-Identifier: Apache-2.0
"""Public Dataset API benchmark for JSON, ArrayCodec, index and point access."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import resource
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--fixture', type=Path, help='Read an identical fixture in both versions')
    p.add_argument('--rows', type=int, default=1000)
    p.add_argument('--elements', type=int, default=1024, help='Float32 tensor elements; 0 for JSON only')
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--iterations', type=int, default=10)
    a = p.parse_args()
    if min(a.rows, a.warmup, a.iterations) < 1 or a.elements < 0:
        p.error('positive row and iteration counts, nonnegative tensor size required')
    sys.path.insert(0, str(a.package_root.resolve()))
    import mpds
    import numpy as np

    legacy = hasattr(mpds, 'MPDataset')
    Dataset = mpds.MPDataset if legacy else mpds.Dataset
    coords = [Fraction(i, 1000) for i in range(a.rows)]
    values = [{'metadata': {'seq': i, 'valid': True, 'label': 'robot'}} for i in range(a.rows)]
    if a.elements:
        for i, row in enumerate(values):
            row['array'] = np.arange(a.elements, dtype=np.float32) + i
    if legacy:
        features = {'metadata': {'type': 'application/json', 'time_base': '1/1000'}}
        if a.elements:
            features['array'] = {'type': 'application/vnd.mpds.arraycodec', 'time_base': '1/1000'}
        options = {'features': features}
    else:
        from mpds import ColumnCreateOptions, CreateOptions
        columns = {'metadata': {'type': 'object'}}
        column_options = {'metadata': ColumnCreateOptions(encoder='json', time_base=Fraction(1, 1000))}
        if a.elements:
            columns['array'] = {'type': 'tensor', 'shape': [a.elements], 'dtype': 'float32'}
            column_options['array'] = ColumnCreateOptions(encoder='arraycodec', time_base=Fraction(1, 1000))
        options = CreateOptions({'coords': {'type': 'fraction'}, 'columns': columns}, column_options=column_options)

    a.output.parent.mkdir(parents=True, exist_ok=True)
    order = random.Random(0).sample(range(a.rows), min(32, a.rows))

    def measure(fn):
        cpu = time.process_time_ns()
        start = time.perf_counter_ns()
        result = fn()
        return {'wall_ms': (time.perf_counter_ns() - start) / 1e6,
                'cpu_ms': (time.process_time_ns() - cpu) / 1e6}, result

    def write():
        d = Dataset.create(str(a.output), metadata=options) if legacy else Dataset.create(str(a.output), options)
        try:
            for coord, row in zip(coords, values):
                if legacy:
                    d.append(data=row, time=coord)
                else:
                    d.append(row, coord=coord)
        finally:
            d.close()

    def row_arrays(row):
        return {k: np.asarray(v) if k == 'array' else v for k, v in row.items()}

    def check(row, i):
        assert set(row) == set(values[i])
        assert row['metadata'] == values[i]['metadata']
        if a.elements:
            np.testing.assert_array_equal(row['array'], values[i]['array'])

    def read(path, case):
        d = Dataset.open(str(path))
        try:
            if case == 'open':
                return None
            if case == 'index':
                return list(d.timeline if legacy else d.coords)
            if case == 'point':
                return [row_arrays(d[coords[i]]) for i in order]
            return [(t, row_arrays(row)) for t, row in d.enumerate()]
        finally:
            d.close()

    def validate(result, case):
        if case == 'index':
            assert result == coords
        elif case == 'point':
            for row, i in zip(result, order, strict=True):
                check(row, i)
        elif case == 'scan':
            assert [t for t, _ in result] == coords
            for i, (_, row) in enumerate(result):
                check(row, i)

    measurements = {case: [] for case in ('write', 'open', 'index', 'point', 'scan')}
    for i in range(a.warmup + a.iterations):
        timing, _ = measure(write)
        if i >= a.warmup:
            measurements['write'].append(timing)
    # Validate the candidate's own output as well as the shared fixture.
    validate(read(a.output, 'scan'), 'scan')
    path = a.fixture or a.output
    for case in ('open', 'index', 'point', 'scan'):
        for i in range(a.warmup + a.iterations):
            timing, result = measure(lambda: read(path, case))
            validate(result, case)
            if i >= a.warmup:
                measurements[case].append(timing)
    print(json.dumps({'package': mpds.__file__, 'legacy': legacy, 'rows': a.rows,
                      'elements': a.elements, 'fixture': str(path),
                      'fixture_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                      'output_bytes': a.output.stat().st_size, 'points': len(order),
                      'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      'measurements': measurements}))


if __name__ == '__main__':
    main()
