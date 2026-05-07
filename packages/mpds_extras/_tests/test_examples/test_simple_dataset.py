# SPDX-License-Identifier: Apache-2.0

import io

from mpds_extras.examples.simple_dataset import (
    create_simple_dataset,
    create_simple_vfr_dataset,
)


def test_create_simple_dataset():
    buffer = io.BytesIO()
    create_simple_dataset(buffer)
    assert buffer.getbuffer().nbytes > 0


def test_create_simple_vfr_dataset():
    buffer = io.BytesIO()
    create_simple_vfr_dataset(buffer)
    assert buffer.getbuffer().nbytes > 0