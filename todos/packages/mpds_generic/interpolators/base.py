# SPDX-License-Identifier: Apache-2.0

import abc
from collections import deque
from collections.abc import Iterable, Iterator
from typing import Generic, Protocol, TypeVar, Type
from typing_extensions import Self, Sentinel


class SupportsLessThan(Protocol):
    def __lt__(self, other: Self, /) -> bool: ...


# TODO mv
X = TypeVar("X", bound=SupportsLessThan)
Y = TypeVar("Y")


Unavailable = Sentinel("Unavailable")


class InterpolationOutOfBoundsError(ValueError):
    pass


class BaseInterpolator(Generic[X, Y], abc.ABC):
    @abc.abstractmethod
    def __init__(self, xs: Iterable[X]) -> None:
        ...

    @abc.abstractmethod
    def push(
        self,
        x: X,
        y: Y,
        x_next: X | Unavailable = Unavailable,
    ) -> None:
        ...

    @abc.abstractmethod
    def pop(self) -> tuple[X, Y] | Unavailable:
        ...

    @abc.abstractmethod
    def finish(self) -> None:
        ...

    def drain(self):
        while (output := self.pop()) is not Unavailable:
            yield output


class _OrderedPeekable(Generic[X]):
    def __init__(self, xs: Iterable[X]) -> None:
        self._iterator = iter(xs)
        self._next = next(self._iterator, Unavailable)

    def peek(self):
        return self._next

    def pop(self):
        current = self._next

        if current is Unavailable:
            return Unavailable

        next_ = next(self._iterator, Unavailable)

        if next_ is not Unavailable and next_ < current:
            raise ValueError("xs must be ordered")

        self._next = next_
        return current