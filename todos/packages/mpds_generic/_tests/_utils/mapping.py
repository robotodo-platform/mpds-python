# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from typing import Any


def flatten_mapping(
    mapping: Mapping[str, Any],
    prefix: tuple[str, ...] = (),
) -> dict[tuple[str, ...], Any]:
    flattened: dict[tuple[str, ...], Any] = {}

    for key, value in mapping.items():
        path = (*prefix, key)

        if isinstance(value, Mapping):
            flattened.update(flatten_mapping(value, path))
        else:
            flattened[path] = value

    return flattened


def get_mappings_common_by_key(
    left: Mapping,
    right: Mapping,
):
    left_flat = flatten_mapping(left)
    right_flat = flatten_mapping(right)
    common_keys = left_flat.keys() & right_flat.keys()

    return (
        {key: left_flat[key] for key in common_keys},
        {key: right_flat[key] for key in common_keys},
    )
