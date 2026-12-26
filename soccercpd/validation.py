"""FormCPD validation against the authors' sample and implementation choices."""

from pathlib import Path

import numpy as np
import pandas as pd

from .detect import Settings, partition
from .experiments import clock
from .external import KIM, fetch
from .roles import extract
from .scan import scan_sequence


def published_counts(folder="data"):
    """Count distinct formation periods, avoiding repeated rows for role changes."""
    url = f"https://raw.githubusercontent.com/hyunsungkim-ds/soccercpd/{KIM}/data/role_periods.csv"
    periods = pd.read_csv(fetch(Path(folder) / "role_periods.csv", url))
    sizes = periods.groupby(["activity_id", "session"]).form_period.nunique()
    return sizes.value_counts().sort_index().rename("team_halves")


def formation_check(features):
    """Report the first candidate and every accepted split."""
    log = []
    segments = partition(features.graphs, "formation", Settings(), log)
    h = features.half
    out = dict(session=h.name, valid=len(features.time), coverage=len(h.time) / (len(h.time) + h.rejected),
               changes=len(segments) - 1,
               cuts=", ".join(clock(features.time[s.start]) for s in segments[1:]))
    if not log:
        return dict(out, decision="too short")
    root = log[0]
    return dict(out, peak=clock(features.time[root.index]), distance=root.effect,
                shortest=min(root.index, root.stop - root.index), decision=root.decision)


def source_peak(half):
    """Audit the initial FormCPD decision with the public code's conventions."""
    f = extract(half, max_switch=.8, lineup_init=True)
    scan = scan_sequence(f.graphs, "cityblock")
    # The GPS sample labels a one-second average by its right endpoint.
    gps = half.name.startswith("17985 ")
    time = f.time + int(gps)
    peak = time[scan.cut]
    # The official substitution clock differs from the first complete GPS frame.
    subs = np.array([780, 2400]) if half.name == "17985 H2" else half.substitutions
    nearest = min(subs, key=lambda x: abs(x - peak), default=peak)
    adjusted = nearest if abs(nearest - peak) <= 180 else peak

    # The authors' pandas slices include the boundary on both sides.
    left = f.graphs[time <= adjusted]
    right = f.graphs[time >= adjusted]
    distance = np.abs(left.mean(axis=0) - right.mean(axis=0)).sum()
    keep = scan.pvalue < .01 and min(len(left), len(right)) >= 300 and distance >= 7
    return dict(session=half.name, peak=clock(peak), adjusted=clock(adjusted),
                distance=distance, retained=clock(adjusted // 10 * 10) if keep else "")
