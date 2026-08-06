# SPDX-License-Identifier: Apache-2.0

import dataclasses
from typing import Generic, TypeVar

_T = TypeVar("_T")


# TODO use msgspec.Struct instead of dataclasses.dataclass for better performance?
@dataclasses.dataclass(slots=True)
class Slice(Generic[_T]):
    start: _T | None = None
    stop: _T | None = None
    step: _T | None = None
    inclusive: tuple[bool, bool] = (True, False)

    @classmethod
    def from_builtin(cls, value: slice) -> "Slice":
        return cls(
            start=value.start,
            stop=value.stop,
            step=value.step,
            inclusive=(True, False),
        )

    def to_builtin(self) -> slice:
        if self.inclusive != (True, False):
            raise ValueError(
                "Only inclusive=(True, False) is representable "
                "as a built-in slice"
            )
        return slice(self.start, self.stop, self.step)