"""Tests for robust location and scale, by hand and against planted outliers."""

from __future__ import annotations

import math
import random

import pytest

from xpids.robust import MAD_TO_STD, median_and_scale


def test_median_and_scale_by_hand():
    # Median 3; the absolute deviations 2, 1, 0, 1, 97 have median 1.
    assert median_and_scale([1.0, 2.0, 3.0, 4.0, 100.0]) == (3.0, MAD_TO_STD)
    # An even count averages the two middle values; every deviation is 0.5 or 1.5.
    assert median_and_scale([1.0, 2.0, 3.0, 4.0]) == (2.5, pytest.approx(MAD_TO_STD))


def test_scale_is_zero_when_most_values_are_equal():
    assert median_and_scale([2.0, 2.0, 2.0, 9.0, 1.0]) == (2.0, 0.0)
    assert median_and_scale([5.0]) == (5.0, 0.0)


@pytest.mark.parametrize("values, message", [([], "no scores"), ([1.0, math.nan], "finite"), ([math.inf], "finite")])
def test_unusable_values_are_rejected(values, message):
    with pytest.raises(ValueError, match=message):
        median_and_scale(values)


def test_the_size_of_a_minority_of_outliers_does_not_matter():
    rng = random.Random(0)
    body = [rng.gauss(0.0, 1.0) for _ in range(60)]
    near, far = (median_and_scale(body + [size] * 40) for size in (1e2, 1e9))
    assert near == far
    # Shifting and stretching the sample shifts and stretches the estimates.
    centre, scale = median_and_scale(body)
    assert median_and_scale([3.0 * v + 7.0 for v in body]) == pytest.approx((3.0 * centre + 7.0, 3.0 * scale))


def test_scale_matches_the_standard_deviation_of_normal_data():
    rng = random.Random(1)
    centre, scale = median_and_scale([rng.gauss(5.0, 2.0) for _ in range(20000)])
    assert (centre, scale) == (pytest.approx(5.0, abs=0.05), pytest.approx(2.0, abs=0.05))
