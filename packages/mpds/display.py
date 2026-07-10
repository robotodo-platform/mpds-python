# SPDX-License-Identifier: Apache-2.0

import abc
from typing import TypeVar, ClassVar, Generic
from typing_extensions import TypedDict, NotRequired, Unpack


_DisplayableT = TypeVar("_DisplayableT")


class mp_use_display(Generic[_DisplayableT]):
    _detailed: ClassVar[bool | None] = None

    def __init__(self, detailed: bool = False):
        self.detailed = detailed
        self._detailed_orig: bool | None = None

    def __enter__(self):
        cls = self.__class__
        self._detailed_orig = cls._detailed
        cls._detailed = self.detailed
        return self

    def __exit__(self, *_):
        cls = self.__class__
        cls._detailed = self._detailed_orig
        return False

    def __call__(self, obj: _DisplayableT) -> _DisplayableT:
        def _in_ipython() -> bool:
            try:
                import IPython
            except ModuleNotFoundError:
                return False
            return IPython.get_ipython() is not None

        if _in_ipython():
            import IPython.display
            IPython.display.display(obj)
        else:
            print(obj)

        return obj


class MPDisplayOptions(TypedDict, total=False):
    detailed: NotRequired[bool]
    display_max_rows: NotRequired[int | None]
    display_max_columns: NotRequired[int | None]


class MPDisplayableMixin(abc.ABC):
    @abc.abstractmethod
    def show(
        self, 
        options: MPDisplayOptions | None = None, 
        **options_kwds: Unpack[MPDisplayOptions],
    ):
        ...

    def _repr_html_(self):
        import html
        import IPython

        ipython = IPython.get_ipython()

        data, _ = ipython.display_formatter.format(
            # TODO use _repr_html_detailed_ instead!!!!
            self.show(),
            include={"text/html"},
        )

        _summary_html = html.escape(self.__repr__())
        if "text/html" in data:
            _inner_html = str(data["text/html"])
            return (
                f"""<details {'open' if mp_use_display._detailed else ''}>"""
                f"""<summary>{_summary_html}</summary>"""
                f"""{_inner_html}"""
                f"""</details>"""
            )
        
        return _summary_html
