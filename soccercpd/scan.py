"""Discrete generalized edge-count scan, average graph (Song & Chen)."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from scipy.special import ndtr, roots_legendre


def nearest_links(dist):
    """Join each component to all its closest neighbours, keeping ties."""
    dist = dist.copy()
    k = len(dist)
    graph = np.zeros((k, k), dtype=bool)
    labels = np.arange(k)
    while labels.max() > 0:
        dist[labels[:, None] == labels] = np.inf
        best = np.full(labels.max() + 1, np.inf)
        np.minimum.at(best, labels, dist.min(axis=1))
        links = dist == best[labels, None]
        graph |= links | links.T
        _, labels = connected_components(graph, directed=False)
    return graph


def average_graph(rows, metric):
    """Expand category links to weighted edges between observations."""
    unique, ids, count = np.unique(rows, axis=0, return_inverse=True, return_counts=True)
    ids = ids.ravel()
    dist = squareform(pdist(unique, metric=metric))
    weights = nearest_links(dist) / np.outer(count, count)
    np.fill_diagonal(weights, 2 / count)
    graph = weights[ids[:, None], ids]
    np.fill_diagonal(graph, 0)
    return graph


class EdgeScan:
    """Precompute the exact permutation moments at every admissible cut."""

    def __init__(self, graph):
        n = len(graph)
        margin = max(2, int(np.ceil(.1 * n)))
        self.cuts = np.arange(margin, n - margin + 1)
        t = self.cuts.astype(float)
        u = n - t
        degree = graph.sum(axis=1)
        total = degree.sum() / 2
        self.centred = degree - degree.mean()
        self.expected = total * t * (t - 1) / (n * (n - 1))
        self.factor = (t - 1) / (n - 2)

        # Remove the constant and degree effects from the squared edge weights.
        dispersion = self.centred @ self.centred
        residual = (np.einsum("ij,ij->", graph, graph) / 2
                    - 2 * total**2 / (n * (n - 1)) - dispersion / (n - 2))
        self.var_diff = dispersion * t * u / (n * (n - 1))
        self.var_weighted = (residual * t * (t - 1) * u * (u - 1)
                             / (n * (n - 1) * (n - 2) * (n - 3)))

    def score(self, increments, order):
        """Use R1 - R2 and the weighted sum of R1 and R2."""
        idx = self.cuts - 1
        left = np.cumsum(increments[order])[idx]
        diff = np.cumsum(self.centred[order])[idx]
        weighted = left - self.expected - self.factor * diff
        result = np.zeros(len(idx))
        if self.var_diff.max() > 1e-12:
            result += diff**2 / self.var_diff
        if self.var_weighted.max() > 1e-12:
            result += weighted**2 / self.var_weighted
        return result


def analytic_tail(peak, n, cuts):
    """Generalized gSeg tail via Gauss-Legendre quadrature."""
    if peak < 2:
        return 1.
    nodes, weights = roots_legendre(40)
    width = cuts[-1] - cuts[0]
    t = (n + width * nodes[:, None]) / 2
    u = n - t
    rho_d = .5 * (1 / t + 1 / u)
    rho_w = .5 * (1 / t + 1 / (t - 1) + 1 / u + 1 / (u - 1))
    angle = (nodes + 1) * np.pi / 4
    rho = rho_d * np.cos(angle)**2 + rho_w * np.sin(angle)**2
    y = np.sqrt(peak * rho / 2)
    cdf = ndtr(y)
    nu = (cdf - .5) / (y * (y * cdf + np.exp(-y**2 / 2) / np.sqrt(2 * np.pi)))
    integral = width / 4 * (weights @ (rho * nu) @ weights)
    return min(1., float(peak * np.exp(-peak / 2) * integral))


def block_tail(graph, scan, peak, size, draws, rng):
    """Shuffle contiguous blocks and recompute the maximum over all cuts."""
    n = len(graph)
    indices = np.arange(n)
    block = indices // size
    starts = indices[::size]
    # Internal order stays fixed. Only edges between blocks need updating.
    internal = np.zeros(n)
    for start in starts:
        s = slice(start, start + size)
        internal[s] = np.tril(graph[s, s]).sum(axis=1)
    totals = np.add.reduceat(graph, starts, axis=1)
    rows, cols = np.nonzero(totals)
    mass = totals[rows, cols]
    exceed = 0
    for _ in range(draws):
        rank = rng.permutation(len(starts))
        order = np.argsort(rank[block], kind="stable")
        earlier = rank[cols] < rank[block[rows]]
        increments = internal + np.bincount(rows, weights=mass * earlier, minlength=n)
        exceed += scan.score(increments, order).max() >= peak - 1e-9
    return (1 + exceed) / (1 + draws)


@dataclass
class ScanResult:
    cuts: np.ndarray
    scores: np.ndarray
    cut: int
    pvalue: float


def scan_sequence(rows, metric, block=0, draws=499, seed=58):
    if len(rows) < 6:
        raise ValueError("At least six observations are required.")
    graph = average_graph(rows, metric)
    scan = EdgeScan(graph)
    scores = scan.score(np.tril(graph).sum(axis=1), np.arange(len(rows)))
    peak = scores.max()
    if block:
        p = block_tail(graph, scan, peak, block, draws, np.random.default_rng(seed))
    else:
        p = analytic_tail(peak, len(rows), scan.cuts)
    return ScanResult(scan.cuts, scores, int(scan.cuts[scores.argmax()]), p)
