# SPDX-License-Identifier: Apache-2.0

import collections
import fractions
import hashlib
import io
import json
from typing import Type, TypeVar, Generic, Any
from typing_extensions import NamedTuple

import numpy


def compute_array_fingerprint(value: Any) -> tuple[str, tuple[int, ...], str, str]:
    array = numpy.asarray(value)

    if array.dtype.hasobject:
        raise TypeError(
            "Object-dtype arrays cannot be fingerprinted from their raw bytes "
            "because those bytes may contain process-specific object pointers."
        )

    # C-order canonicalizes views with different strides but identical values.
    payload = array.tobytes(order="C")
    digest = hashlib.blake2b(payload, digest_size=32).hexdigest()

    return (
        "array",
        array.shape,
        array.dtype.str,
        digest,
    )


def compute_data_fingerprint(value: Any) -> Any:
    # Explicitly detect array protocols so scalars such as integers are not
    # accidentally converted into zero-dimensional arrays.
    if (
        isinstance(value, numpy.ndarray)
        or hasattr(value, "__array__")
        or hasattr(value, "__array_interface__")
        or hasattr(value, "__array_struct__")
    ):
        return compute_array_fingerprint(value)

    try:
        serialized = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"Cannot construct a stable fingerprint for {type(value).__qualname__}"
        ) from exc

    return ("json", serialized)



