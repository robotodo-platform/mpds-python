# SPDX-License-Identifier: Apache-2.0

import abc
from collections import deque
from collections.abc import Iterable, Iterator
from typing import Generic, Protocol, TypeVar, Type
from typing_extensions import Self, Sentinel

# TODO 
from .base import *
from .base import _OrderedPeekable


class PreviousInterpolator(BaseInterpolator[X, Y]):
    def __init__(self, xs: Iterable[X]):
        self._xs = _OrderedPeekable(xs)

        self._prev_input: (
            tuple[X, Y, X | Unavailable]
            | Unavailable
        ) = Unavailable

        self._outputs: deque[tuple[X, Y]] = deque()
        self._finished = False

    def push(
        self,
        x: X,
        y: Y,
        x_next: X | Unavailable = Unavailable,
    ):
        if self._finished:
            raise RuntimeError("cannot push after finish()")

        if self._prev_input is Unavailable:
            # Previous interpolation is impossible before the first input.
            requested_x = self._xs.peek()
            if requested_x is not Unavailable and requested_x < x:
                raise InterpolationOutOfBoundsError(
                    f"cannot interpolate {requested_x!r} "
                    f"before first input {x!r}"
                )

        else:
            prev_x, prev_y, prev_x_next = self._prev_input

            if x < prev_x:
                raise ValueError("pushed xs must be ordered")

            if prev_x_next is not Unavailable and x != prev_x_next:
                raise ValueError("x does not match previous x_next")

            # If x_next wasn't known previously, arrival of x now
            # establishes that prev_y applies over [prev_x, x).
            if prev_x_next is Unavailable:
                while (
                    (requested_x := self._xs.peek()) is not Unavailable
                    and requested_x < x
                ):
                    self._outputs.append((requested_x, prev_y))
                    self._xs.pop()

        # Exact matches always use the current input.
        while self._xs.peek() == x:
            self._outputs.append((x, y))
            self._xs.pop()

        # Optimization only: knowing x_next lets us resolve [x, x_next)
        # immediately instead of waiting for the next push.
        if x_next is not Unavailable:
            while (
                (requested_x := self._xs.peek()) is not Unavailable
                and requested_x < x_next
            ):
                self._outputs.append((requested_x, y))
                self._xs.pop()

        self._prev_input = (x, y, x_next)

    def pop(self):
        if not self._outputs:
            return Unavailable

        return self._outputs.popleft()

    def finish(self):
        if self._finished:
            return

        self._finished = True

        if self._prev_input is Unavailable:
            if self._xs.peek() is not Unavailable:
                raise InterpolationOutOfBoundsError(
                    "previous interpolation requires at least one input"
                )
            return

        _, last_y, _ = self._prev_input

        # Previous-value interpolation naturally extends indefinitely
        # to the right.
        while (requested_x := self._xs.peek()) is not Unavailable:
            self._outputs.append((requested_x, last_y))
            self._xs.pop()