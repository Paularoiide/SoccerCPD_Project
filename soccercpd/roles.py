"""Constrained Gaussian assignment and role graphs (Sections 4.1 and 5.1)."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import Delaunay, QhullError
from scipy.spatial.distance import cdist
from scipy.stats import mode

from .data import Half


@dataclass
class Features:
    half: Half
    valid: np.ndarray
    switch: np.ndarray
    roles: np.ndarray  # Player slot -> temporary role, valid seconds only
    locations: np.ndarray  # Centred and indexed by role
    graphs: np.ndarray  # Flattened, symmetric adjacency matrices

    @property
    def time(self):
        return self.half.time[self.valid]


def by_role(xy, roles):
    return xy[np.arange(len(xy))[:, None], np.argsort(roles, axis=1)]


def fit_roles(xy, iterations=10, tol=.005):
    """Hard EM with a one-to-one assignment for every frame."""
    n, players, _ = xy.shape
    roles = np.tile(np.arange(players), (n, 1))
    previous = np.inf
    for _ in range(iterations):
        ordered = by_role(xy, roles)
        delta = ordered - ordered.mean(axis=0)
        cov = np.einsum("tri,trj->rij", delta, delta) / n + 1e-4 * np.eye(2)
        # Negative log likelihood up to a shared constant.
        diff = xy[:, :, None, :] - ordered.mean(axis=0)
        quadratic = np.einsum("tpri,rij,tprj->tpr", diff, np.linalg.inv(cov), diff)
        cost = .5 * (quadratic + np.linalg.slogdet(cov)[1])
        roles = np.stack([linear_sum_assignment(c)[1] for c in cost])
        loss = np.take_along_axis(cost, roles[:, :, None], axis=2).mean()
        if previous - loss < tol:
            break
        previous = loss
    return roles


def adjacency(points):
    """Reject degenerate frames instead of inventing edges."""
    if len(np.unique(points, axis=0)) < len(points):
        raise ValueError("Coincident players")
    triangles = Delaunay(points).simplices
    graph = np.zeros((len(points), len(points)), dtype=np.int8)
    graph[triangles, np.roll(triangles, 1, axis=1)] = 1
    return np.maximum(graph, graph.T)


def extract(half, max_switch=.7):
    xy = half.xy - half.xy.mean(axis=1, keepdims=True)
    roles = fit_roles(xy)
    switch = (roles != mode(roles, axis=0).mode).mean(axis=1)
    valid = switch <= max_switch
    locations = by_role(xy, roles)
    graphs = []
    for i in np.flatnonzero(valid):
        try:
            graphs.append(adjacency(locations[i]).ravel())
        except (QhullError, ValueError):
            valid[i] = False
    if not graphs:
        raise ValueError("No valid tracking seconds.")
    return Features(half, valid, switch, roles[valid], locations[valid], np.stack(graphs))


def formation(features, segment):
    centres = features.locations[segment].mean(axis=0)
    graph = features.graphs[segment].mean(axis=0).reshape(len(centres), -1)
    return centres, graph


def aligned_distance(first, second):
    """Match roles by location before comparing different halves (Eq. 8)."""
    x, a = first
    y, b = second
    order = linear_sum_assignment(cdist(x, y))[1]
    return np.abs(a - b[np.ix_(order, order)]).sum()
