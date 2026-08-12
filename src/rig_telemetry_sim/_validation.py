"""Small, shared validation predicates for public numeric boundaries.

Python ``bool`` is an ``int`` subclass.  Engineering configuration must not
silently turn JSON ``true`` into a one-unit physical quantity, so the narrow
predicate below intentionally excludes it while accepting ordinary real
numbers (including NumPy scalar reals).
"""

from __future__ import annotations

import math
from numbers import Real


def is_finite_real(value: object) -> bool:
    """Return whether *value* is a finite non-boolean real number."""

    # Most hot plant-boundary values are built-in floats. Avoid the relatively
    # expensive ``numbers.Real`` ABC check on that path while retaining a
    # fallback for supported numeric scalars such as NumPy reals.
    if type(value) in (float, int):
        return math.isfinite(value)
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def is_nonnegative_int(value: object) -> bool:
    """Return whether *value* is a non-boolean non-negative builtin integer."""

    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def is_positive_int(value: object) -> bool:
    """Return whether *value* is a non-boolean positive builtin integer."""

    return isinstance(value, int) and not isinstance(value, bool) and value > 0
