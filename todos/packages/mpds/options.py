# SPDX-License-Identifier: Apache-2.0

import contextlib
import contextvars

from typing_extensions import TypedDict, Unpack


class MPOptions(TypedDict, total=False):
    debug: bool

    display_details: bool
    display_max_rows: int
    display_max_columns: int

    # TODO impl
    # time_allow_rounding: Literal["warn"] | bool
    # time_allow_duplicates: Literal["warn"] | bool
    # time_max_reorder_frames: int


class mp_set_options(contextlib.ContextDecorator):
    _current = contextvars.ContextVar[MPOptions](
        "_current",
        default=MPOptions(),
    )

    def __init__(
        self,
        options: MPOptions | None = None,
        **options_kwds: Unpack[MPOptions],
    ):
        self._overrides = MPOptions({
            **(options or {}),
            **options_kwds,
        })

        current = self._current.get()
        self._token = self._current.set(
            MPOptions({
                **current,
                **self._overrides,
            })
        )

    @classmethod
    def current(cls) -> MPOptions:
        return cls._current.get()

    def _recreate_cm(self) -> "mp_set_options":
        return type(self)(self._overrides)

    def __enter__(self) -> "mp_set_options":
        return self

    def __exit__(self, *_: object) -> None:
        self._current.reset(self._token)