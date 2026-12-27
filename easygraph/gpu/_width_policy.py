"""A request-local preference for using fewer devices at similar cost."""

from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite
from numbers import Real


DEFAULT = 0.05
current = ContextVar("eggpu_max_slowdown", default=DEFAULT)


def validate(value):
    """Return a nonnegative fraction, never a percent or a GPU count."""
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            pass
        else:
            if isfinite(number) and number >= 0:
                return number
    raise ValueError("max_slowdown must be a finite nonnegative fraction")


@contextmanager
def use(value):
    token = current.set(value)
    try:
        yield
    finally:
        current.reset(token)
