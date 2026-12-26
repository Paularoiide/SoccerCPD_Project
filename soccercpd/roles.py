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


def lineup_roles(xy, shirts):
    """Align the mean positions in each lineup to the longest one."""
    starts = np.flatnonzero(np.any(shirts[1:] != shirts[:-1], axis=1)) + 1
    parts = np.split(np.arange(len(xy)), starts)
    template = xy[max(parts, key=len)].mean(axis=0)
    initial = np.empty(shirts.shape, dtype=int)
    for part in parts:
        initial[part] = linear_sum_assignment(cdist(xy[part].mean(axis=0), template))[1]
    return initial


def fit_roles(xy, iterations=10, tol=.005, initial=None, trim=None):
    """Hard EM with a one-to-one assignment for every frame."""
    n, players, _ = xy.shape
    roles = np.tile(np.arange(players), (n, 1)) if initial is None else initial
    base = roles
    keep = np.ones(n, dtype=bool)
    previous = np.inf
    for _ in range(iterations):
        ordered = by_role(xy[keep], roles[keep])
        delta = ordered - ordered.mean(axis=0)
        denom = len(ordered) - int(trim is not None)
        cov = np.einsum("tri,trj->rij", delta, delta) / denom + 1e-4 * np.eye(2)
        # Negative log likelihood up to a shared constant.
        diff = xy[:, :, None, :] - ordered.mean(axis=0)
        quadratic = np.einsum("tpri,rij,tprj->tpr", diff, np.linalg.inv(cov), diff)
        cost = .5 * (quadratic + np.linalg.slogdet(cov)[1])
        roles = np.stack([linear_sum_assignment(c)[1] for c in cost])
        if trim is not None:
            keep = (roles != base).mean(axis=1) <= trim
            if keep.sum() < 30:
                raise ValueError("Too few frames to refit the role densities.")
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


def extract(half, max_switch=.7, *, lineup_init=False):
    """Use the paper's modal roles or the public code's lineup-based reference."""
    positions = half.xy.round(2) if lineup_init else half.xy
    xy = positions - positions.mean(axis=1, keepdims=True)
    if lineup_init:
        base = lineup_roles(xy, half.shirts)
        roles = fit_roles(xy, initial=base, trim=max_switch)
    else:
        roles = fit_roles(xy)
        base = mode(roles, axis=0).mode
    switch = (roles != base).mean(axis=1)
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
