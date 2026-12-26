"""Recursive FormCPD followed by RoleCPD inside each formation."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .scan import ScanResult, scan_sequence


@dataclass(frozen=True)
class Settings:
    alpha: float = .01
    min_seconds: int = 300
    min_distance: float = 7.
    block: int = 0  # Zero selects the analytical tail.
    draws: int = 499
    seed: int = 58

    def __post_init__(self):
        if self.block < 0 or self.min_seconds < 3 or not 0 < self.alpha < 1:
            raise ValueError("Invalid block length, minimum duration or alpha.")
        if self.block and 1 / (self.draws + 1) >= self.alpha:
            raise ValueError("Increase draws to reach the significance level.")


@dataclass
class Candidate:
    kind: str
    start: int
    stop: int
    scan: ScanResult
    effect: float
    decision: str

    @property
    def index(self):
        return self.start + self.scan.cut


@dataclass
class Result:
    formations: list[slice]
    periods: list[slice]
    instructed: np.ndarray
    temporary: np.ndarray
    candidates: list[Candidate]


def dominant(rows):
    # Break ties by first occurrence.
    return np.array(Counter(map(tuple, rows)).most_common(1)[0][0])


def partition(rows, kind, settings, log, start=0, stop=None):
    """Return half-open intervals in the original array of valid seconds."""
    stop = len(rows) if stop is None else stop
    if stop - start < 2 * settings.min_seconds:
        return [slice(start, stop)]
    metric = "cityblock" if kind == "formation" else "hamming"
    scan = scan_sequence(rows[start:stop], metric, settings.block,
                         settings.draws, settings.seed + start + stop)
    cut = start + scan.cut
    left, right = rows[start:cut], rows[cut:stop]
    if kind == "formation":
        effect = np.abs(left.mean(axis=0) - right.mean(axis=0)).sum()
        enough = effect >= settings.min_distance
    else:
        effect = np.count_nonzero(dominant(left) != dominant(right))
        enough = effect > 0

    decision = "accepted"
    if scan.pvalue >= settings.alpha:
        decision = "p-value"
    elif min(len(left), len(right)) < settings.min_seconds:
        decision = "duration"
    elif not enough:
        decision = "effect"
    log.append(Candidate(kind, start, stop, scan, float(effect), decision))
    if decision != "accepted":
        return [slice(start, stop)]
    return (partition(rows, kind, settings, log, start, cut)
            + partition(rows, kind, settings, log, cut, stop))


def merge_equal_modes(roles, segments, log):
    """A later split can make two adjacent leaf modes identical (Eq. 4)."""
    kept = []
    previous = None
    for seg in segments:
        current = dominant(roles[seg])
        if np.array_equal(previous, current):
            candidate = next(c for c in log if c.kind == "role" and c.index == seg.start)
            candidate.decision = "merged"
            kept[-1] = slice(kept[-1].start, seg.stop)
        else:
            kept.append(seg)
        previous = current
    return kept


def detect(features, settings=Settings()):
    log = []
    formations = partition(features.graphs, "formation", settings, log)
    periods = []
    instructed = np.empty_like(features.roles)
    for f in formations:
        segments = partition(features.roles, "role", settings, log, f.start, f.stop)
        segments = merge_equal_modes(features.roles, segments, log)
        for seg in segments:
            instructed[seg] = dominant(features.roles[seg])
        periods.extend(segments)
    # Eq. 12 maps instructed roles to temporary roles.
    temporary = np.take_along_axis(features.roles, instructed.argsort(axis=1), axis=1)
    return Result(formations, periods, instructed, temporary, log)
