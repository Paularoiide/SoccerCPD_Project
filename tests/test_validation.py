from pathlib import Path

import numpy as np
import pytest

from soccercpd.external import match_lineups, read_kleague
from soccercpd.detect import Settings, partition
from soccercpd.roles import extract, lineup_roles
from soccercpd.validation import formation_check, source_peak


def test_multiple_substitutions_keep_other_players():
    xy = np.full((2, 12, 2), np.nan)
    xy[0, :10] = np.arange(20).reshape(10, 2)
    xy[1, 2:10] = xy[0, 2:10]
    xy[1, 10:] = xy[0, [1, 0]]
    slots = match_lineups(xy, np.isfinite(xy).all(axis=2))
    np.testing.assert_array_equal(slots[1], [11, 10, *range(2, 10)])


def test_lineup_alignment_uses_longest_period():
    points = np.array([[0, 1], [4, 3], [3, 5]])
    xy = np.stack([points[::-1], points, points])
    shirts = np.array([[1, 2, 3], [4, 2, 3], [4, 2, 3]])
    roles = lineup_roles(xy, shirts)
    np.testing.assert_array_equal(roles, [[2, 1, 0], [0, 1, 2], [0, 1, 2]])


@pytest.mark.skipif(not Path("data/17985.ugp").exists(), reason="Run Validation.ipynb to cache sample")
def test_published_sample():
    first, second = read_kleague()
    for half, minute, tutorial in [(first, 19, "18:10"), (second, 13, "13:00")]:
        features = extract(half)
        result = formation_check(features)
        assert result["changes"] == 1
        assert result["distance"] >= 7
        m, s = map(int, result["peak"].split(":"))
        assert abs(60 * (m - minute) + s) <= 90
        segments = partition(features.graphs, "formation", Settings(block=30), [])
        assert len(segments) == 2
        assert features.time[segments[1].start] == 60 * m + s
        assert source_peak(half)["retained"] == tutorial
