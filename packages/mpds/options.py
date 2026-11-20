
import contextlib
import contextvars

from typing_extensions import TypedDict, Unpack


class Options(TypedDict, total=False):
    debug: bool

    display_details: bool
    display_max_rows: int
    display_max_columns: int



class set_options(contextlib.ContextDecorator):
    _current = contextvars.ContextVar[Options](
        "_current",
        default=Options(),
    )

    def __init__(
        self,
        options: Options | None = None,
        **options_kwds: Unpack[Options],
    ) -> None:
        self._overrides = Options({
            **(options or {}),
            **options_kwds,
        })

        current = self._current.get()
        self._token = self._current.set(
            Options({
                **current,
                **self._overrides,
            })
        )

    @classmethod
    def current(cls) -> Options:
        return cls._current.get()

    def _recreate_cm(self) -> "set_options":
        return type(self)(self._overrides)

    def __enter__(self) -> "set_options":
        return self

    def __exit__(self, *_: object) -> None:
        self._current.reset(self._token)
