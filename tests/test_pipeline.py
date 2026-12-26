import numpy as np
import pytest

from soccercpd.data import Half, lineup_slots, read_match
from soccercpd.detect import Candidate, Settings, detect, merge_equal_modes, partition
from soccercpd.roles import adjacency, aligned_distance, extract
from soccercpd.scan import ScanResult


def test_tracking_clock_and_direction(tmp_path):
    path = tmp_path / "Sample_Game_1_RawTrackingData_Home_Team.csv"
    header = "Period,Frame,Time [s]," + "".join(f"Player{i},," for i in range(1, 12))
    lines = ["", "", header + "Ball,"]
    for frame in range(1, 77):
        x = "NaN" if frame == 30 else ".6"
        lines.append(f"1,{frame},{frame / 25},.96,.5,{x},.4," + ".5,.5," * 9 + ".1,.2")
    path.write_text("\n".join(lines))
    half, = read_match(1, "Home", tmp_path)
    assert half.keeper == 1
    assert half.rejected == 2
    np.testing.assert_array_equal(half.time, [0, 2])
    np.testing.assert_allclose(half.xy[0, 0], [-10.5, -6.8])


def test_merge_identical_leaf_modes():
    roles = np.array([[0, 1], [1, 0], [1, 0], [1, 0]])
    scan = ScanResult(np.array([2]), np.array([10.]), 2, .001)
    log = [Candidate("role", 0, 4, scan, 2, "accepted")]
    segments = [slice(0, 1), slice(1, 2), slice(2, 4)]
    assert merge_equal_modes(roles, segments, log) == [slice(0, 1), slice(1, 4)]
    assert log[0].decision == "merged"


def test_replacement_preserves_slots():
    active = np.array([[1, 1, 1, 0], [1, 0, 1, 1]], dtype=bool)
    np.testing.assert_array_equal(lineup_slots(active), [[0, 1, 2], [0, 3, 2]])


def test_geometry_and_role_alignment():
    x = np.random.default_rng(42).normal(size=(10, 2))
    a = adjacency(x)
    assert np.all(a.T == a) and not a.diagonal().any()
    y = x[::-1]
    assert aligned_distance((x, a), (y, adjacency(y))) == 0


def test_role_swap_without_formation_change():
    rng = np.random.default_rng(19)
    x = rng.uniform(-20, 20, (10, 2))
    xy = x + rng.normal(0, .3, (850, 10, 2))
    xy[500:, [0, 1]] = xy[500:, [1, 0]]
    half = Half("swap", np.arange(850), xy, np.tile(np.arange(10), (850, 1)), 11, 850, 0)
    f = extract(half)
    result = detect(f)
    assert len(result.formations) == 1
    assert [s.start for s in result.periods] == [0, 500]
    composed = np.take_along_axis(result.temporary, result.instructed, axis=1)
    np.testing.assert_array_equal(composed, f.roles)


def test_formation_change_and_duration_filter():
    rng = np.random.default_rng(7)
    a, b = [adjacency(rng.normal(size=(10, 2))).ravel() for _ in range(2)]
    rows = np.repeat([a, b], [350, 350], axis=0)
    assert partition(rows, "formation", Settings(), []) == [slice(0, 350), slice(350, 700)]
    assert len(partition(rows[70:], "formation", Settings(), [])) == 1


def test_insufficient_permutations():
    with pytest.raises(ValueError):
        Settings(block=30, draws=99)
