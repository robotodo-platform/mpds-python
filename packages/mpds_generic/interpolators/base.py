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


Missing = Sentinel("Missing")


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
        y: Y | Missing = Missing,
        x_next: X | Missing = Missing,
    ) -> None:
        ...

    @abc.abstractmethod
    def pop(self) -> tuple[X, Y | Missing] | Missing:
        ...

    @abc.abstractmethod
    def finish(self) -> None:
        ...

    def drain(self):
        while (output := self.pop()) is not Missing:
            yield output


class _OrderedPeekable(Generic[X]):
    def __init__(self, xs: Iterable[X]) -> None:
        self._iterator = iter(xs)
        self._next = next(self._iterator, Missing)

    def peek(self):
        return self._next

    def pop(self):
        current = self._next

        if current is Missing:
            return Missing

        next_ = next(self._iterator, Missing)

        if next_ is not Missing and next_ < current:
            raise ValueError("xs must be ordered")

        self._next = next_
        return current
