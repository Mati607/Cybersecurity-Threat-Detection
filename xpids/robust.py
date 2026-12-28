"""Location and scale estimates that a minority of outliers cannot move far.

The mean and standard deviation of a sample can be shifted arbitrarily by one
value. The median and the median absolute deviation (MAD) stay bounded as long
as fewer than half of the values are outliers, which is what a training window
with a few attack processes needs.

Not responsible for: deciding which values to discard (see
:mod:`xpids.stopping` for training units and :mod:`xpids.detectors.reference`
for calibration scores).
"""

from __future__ import annotations

import math
from statistics import median
from typing import Collection, Tuple

MAD_TO_STD = 1.4826
"""Scales the median absolute deviation to the standard deviation of normal data."""


def median_and_scale(values: Collection[float]) -> Tuple[float, float]:
    """The median and the scaled median absolute deviation of ``values``.

    The scale is zero when more than half of the values are equal.
    """
    if not values:
        raise ValueError("no scores")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("scores must be finite")
    centre = median(values)
    return centre, MAD_TO_STD * median(abs(v - centre) for v in values)
