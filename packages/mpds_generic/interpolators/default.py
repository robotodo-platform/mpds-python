# SPDX-License-Identifier: Apache-2.0

from typing import Type

from mpds_generic.interpolators.base import BaseInterpolator, X, Y
from mpds_generic.interpolators.nearest import NearestInterpolator
from mpds_generic.interpolators.previous import PreviousInterpolator


InterpolatorSpec = Type[BaseInterpolator[X, Y]] | str


interpolator_types = {
    "nearest": NearestInterpolator,
    "previous": PreviousInterpolator,
}


def resolve_interpolator(
    spec: InterpolatorSpec[X, Y],
) -> Type[BaseInterpolator[X, Y]]:
    match spec:
        case str():
            if spec in interpolator_types:
                return interpolator_types[spec]
            raise NotImplementedError(f"Interpolator spec '{spec}' not implemented")
        case _ as _interpolator_factory:
            return _interpolator_factory
