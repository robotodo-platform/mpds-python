# SPDX-License-Identifier: Apache-2.0

import functools
from types import GenericAlias
from typing import Any, ClassVar, Generic, TYPE_CHECKING, TypeVar, overload, Callable, MutableMapping


_T = TypeVar("_T")


# NOTE seealso https://github.com/python/cpython/blob/2185b73dff8fa317dfa620cfaa52c007a3f6ea5a/Lib/functools.py#L1131-L1180
class cached_property(functools.cached_property, Generic[_T]):
    _NOT_FOUND: ClassVar[object] = object()

    func: Callable[[Any], _T]
    attrname: str | None

    def __init__(self, func: Callable[[Any], _T]) -> None:
        self.func = func
        self.attrname = None
        self.__doc__ = func.__doc__
        self.__module__ = func.__module__

    def __set_name__(self, owner: type[Any], name: str) -> None:
        if self.attrname is None:
            self.attrname = name
        elif name != self.attrname:
            raise TypeError(
                "Cannot assign the same cached_property to two different names "
                f"({self.attrname!r} and {name!r})."
            )

    @overload
    def __get__(
        self,
        instance: None,
        owner: type[Any] | None = None,
    ) -> "cached_property[_T]":
        ...

    @overload
    def __get__(
        self,
        instance: object,
        owner: type[Any] | None = None,
    ) -> _T:
        ...

    def __get__(
        self,
        instance: object | None,
        owner: type[Any] | None = None,
    ) -> "cached_property[_T] | _T":
        if instance is None:
            return self

        attrname = self.attrname
        if attrname is None:
            raise TypeError(
                "Cannot use cached_property instance without calling __set_name__ on it."
            )

        try:
            cache: MutableMapping[str, Any] = instance.__dict__  # type: ignore[attr-defined]
        except AttributeError:
            msg = (
                f"No '__dict__' attribute on {type(instance).__name__!r} "
                f"instance to cache {attrname!r} property."
            )
            raise TypeError(msg) from None

        val = cache.get(attrname, self._NOT_FOUND)
        if val is self._NOT_FOUND:
            val = self.func(instance)
            try:
                cache[attrname] = val
            except TypeError:
                msg = (
                    f"The '__dict__' attribute on {type(instance).__name__!r} instance "
                    f"does not support item assignment for caching {attrname!r} property."
                )
                raise TypeError(msg) from None

        return val

    if not TYPE_CHECKING:
        __class_getitem__ = classmethod(GenericAlias)