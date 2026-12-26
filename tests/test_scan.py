from itertools import combinations, permutations

import numpy as np
import pytest

from soccercpd.scan import (EdgeScan, average_graph, block_tail,
                            nearest_links, scan_sequence)


def test_tied_closest_components():
    values = np.array([0, 1, 4, 5, 8, 9])
    links = nearest_links(np.abs(values[:, None] - values).astype(float))
    np.testing.assert_array_equal(links, np.abs(np.subtract.outer(
        np.arange(6), np.arange(6))) == 1)


def test_average_graph_weights():
    rows = np.array([0, 0, 0, 1, 1, 4])[:, None]
    graph = average_graph(rows, "cityblock")
    assert graph[0, 1] == pytest.approx(2 / 3)
    assert graph[1, 3] == pytest.approx(1 / 6)
    assert graph[1, 5] == 0
    assert graph[3, 5] == .5
    assert np.all(graph.diagonal() == 0)


def test_score_matches_exact_permutation_covariance():
    data = np.array([1, 1, 4, 2, 1, 3, 2, 5])[:, None]
    graph = average_graph(data, "cityblock")
    result = scan_sequence(data, "cityblock")
    for t, score in zip(result.cuts, result.scores):
        # Enumerate every allocation to the two sides of the cut.
        counts = []
        for left in combinations(range(len(data)), t):
            right = sorted(set(range(len(data))) - set(left))
            counts.append([graph[np.ix_(group, group)].sum() / 2 for group in (left, right)])
        centred = counts[0] - np.mean(counts, axis=0)
        covariance = np.cov(counts, rowvar=False, ddof=0)
        assert score == pytest.approx(centred @ np.linalg.solve(covariance, centred))


def test_block_tail_matches_explicit_reordering():
    data = np.array([1, 1, 2, 3, 4, 4, 5, 3])[:, None]
    graph = average_graph(data, "cityblock")
    scan = EdgeScan(graph)
    peak = scan_sequence(data, "cityblock").scores.max()
    blocks = np.array_split(data, [3, 6])
    orders = list(permutations(range(3)))
    maxima = [scan_sequence(np.vstack([blocks[i] for i in order]), "cityblock").scores.max()
              for order in orders]

    class AllOrders:
        def permutation(self, n):
            return np.argsort(orders.pop())

    tail = block_tail(graph, scan, peak, 3, len(orders), AllOrders())
    assert tail == pytest.approx((1 + sum(m >= peak - 1e-9 for m in maxima)) / 7)


def test_constant_data():
    result = scan_sequence(np.ones((80, 2)), "hamming")
    assert result.pvalue == 1
    assert np.all(result.scores == 0)
