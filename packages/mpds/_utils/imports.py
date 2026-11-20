# SPDX-License-Identifier: Apache-2.0

import contextlib
import sys


class OptionalImportError(ImportError):
    """Custom ImportError for optional dependencies."""

    def __init__(self, package_names: list[str] | str, *args, **kwargs):
        match package_names:
            case str():
                package_names = [package_names]
            case _:
                package_names = list(package_names)

        super().__init__(
            f"Missing optional dependencies. "
            f"Run `{sys.executable} -m pip install {' '.join(package_names)}`",
            *args,
            **kwargs,
        )


@contextlib.contextmanager
def check_imports(package_names: list[str] | str):
    try:
        yield
    except ImportError as error:
        raise OptionalImportError(package_names) from error
