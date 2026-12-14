# SPDX-License-Identifier: Apache-2.0

from collections import deque
from collections.abc import Callable, Iterable
from typing import Generic, TypeVar

from mpds_generic.interpolators.base import (
    BaseInterpolator,
    InterpolationOutOfBoundsError,
    Missing,
    X,
    Y,
    _OrderedPeekable,
)


class NearestInterpolator(BaseInterpolator[X, Y]):
    def __init__(
        self,
        xs: Iterable[X],
        *,
        distance_func: Callable[[X, X], object] = lambda a, b: abs(a - b),
    ):
        self._xs = _OrderedPeekable(xs)
        self._distance_func = distance_func

        self._prev_input: tuple[
            X, Y | Missing, X | Missing
        ] | Missing = Missing
        self._outputs: deque[tuple[X, Y | Missing]] = deque()
        self._finished = False

    def push(
        self,
        x: X,
        y: Y | Missing = Missing,
        x_next: X | Missing = Missing,
    ):
        if self._finished:
            raise RuntimeError("cannot push after finish()")

        if self._prev_input is Missing:
            # Anything before or exactly at the first input is nearest
            # to this first input.
            while (
                (requested_x := self._xs.peek()) is not Missing
                and requested_x <= x
            ):
                self._outputs.append((requested_x, y))
                self._xs.pop()

        else:
            prev_x, prev_y, prev_x_next = self._prev_input

            if x < prev_x:
                raise ValueError("pushed xs must be ordered")

            if prev_x_next is not Missing and x != prev_x_next:
                raise ValueError("x does not match previous x_next")

            # Resolve requested coordinates between prev_x and x.
            while (
                (requested_x := self._xs.peek()) is not Missing
                and requested_x < x
            ):
                self._outputs.append((
                    requested_x,
                    prev_y
                    if self._distance_func(requested_x, prev_x)
                    <= self._distance_func(requested_x, x)
                    else y,
                ))
                self._xs.pop()

            # Exact match always gets the exact input value.
            while self._xs.peek() == x:
                self._outputs.append((x, y))
                self._xs.pop()

        self._prev_input = (x, y, x_next)

    def pop(self):
        if not self._outputs:
            return Missing
        return self._outputs.popleft()

    def finish(self):
        if self._finished:
            return

        self._finished = True

        if self._prev_input is Missing:
            if self._xs.peek() is not Missing:
                raise InterpolationOutOfBoundsError(
                    "nearest interpolation requires at least one input"
                )
            return

        _, last_y, _ = self._prev_input

        # Everything remaining is nearest to the final input.
        while (requested_x := self._xs.peek()) is not Missing:
            self._outputs.append((requested_x, last_y))
            self._xs.pop()
