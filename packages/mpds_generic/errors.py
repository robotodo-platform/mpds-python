# SPDX-License-Identifier: Apache-2.0


class InvalidStateError(Exception):
    pass


class InvalidOrderError(Exception):
    pass


class UnsupportedError(Exception):
    pass


class ColumnNotFoundError(KeyError):
    pass
