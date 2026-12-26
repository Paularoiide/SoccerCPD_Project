"""Diagnostics, sensitivity analysis and a controlled RoleCPD experiment."""

import numpy as np
import pandas as pd

from .detect import Settings, detect, partition


def clock(second):
    return f"{second // 60:02d}:{second % 60:02d}"


def diagnostics(sessions):
    records = []
    for f in sessions:
        h = f.half
        width = np.ptp(h.xy[:, :, 1], axis=1)
        adjacent = np.diff(h.time) == 1
        lag1 = np.corrcoef(width[:-1][adjacent], width[1:][adjacent])[0, 1]
        records.append(dict(session=h.name, keeper=h.keeper, frames=h.raw_frames,
                            excluded_bins=h.rejected, filtered=len(h.time) - len(f.time),
                            valid=len(f.time), width_m=width.mean(), lag1=lag1,
                            graphs=len(np.unique(f.graphs, axis=0)),
                            permutations=len(np.unique(f.roles, axis=0)),
                            subs=len(h.substitutions)))
    return pd.DataFrame(records).set_index("session")


def audit(sessions, results):
    records = []
    for f, r in zip(sessions, results):
        for c in r.candidates:
            records.append(dict(session=f.half.name, kind=c.kind,
                                start=clock(f.time[c.start]), stop=clock(f.time[c.stop - 1]),
                                peak_time=clock(f.time[c.index]), score=c.scan.scores.max(),
                                p=c.scan.pvalue, effect=c.effect, decision=c.decision))
    return pd.DataFrame(records)


def sensitivity(sessions, thresholds=(4, 5, 6, 7, 8)):
    """Re-run both stages since each new formation resets RoleCPD."""
    records = []
    for threshold in thresholds:
        fits = [detect(f, Settings(min_distance=threshold)) for f in sessions]
        records.append(dict(distance=threshold,
                            formation=sum(len(r.formations) - 1 for r in fits),
                            role=sum(len(r.periods) - len(r.formations) for r in fits)))
    return pd.DataFrame(records).set_index("distance")


def benchmark(features, trials=40, seed=58):
    """Resample real role sequences with and without a sustained swap."""
    rng = np.random.default_rng(seed)
    rows = features.roles
    records = []
    for trial in range(trials):
        # Thirty independent excerpts, each with local serial dependence.
        starts = rng.integers(len(rows) - 29, size=30)
        sample = np.vstack([rows[s:s + 30] for s in starts])
        swapped = sample.copy()
        swapped[450:, [0, 1]] = sample[450:, [1, 0]]
        for scenario, sequence in [("null", sample), ("swap", swapped)]:
            for block in (0, 30):
                settings = Settings(block=block, draws=199, seed=seed + trial)
                log = []
                partition(sequence, "role", settings, log)
                root = log[0]
                records.append(dict(trial=trial, scenario=scenario, block=block,
                                    accepted=root.decision == "accepted",
                                    cut=root.index, p=root.scan.pvalue))
    return pd.DataFrame(records)


def benchmark_summary(table):
    records = []
    for block, group in table.groupby("block"):
        null = group[group.scenario == "null"]
        swap = group[group.scenario == "swap"]
        error = (swap.cut - 450).abs()
        records.append(dict(block=block, trials=len(null), false_alarms=null.accepted.sum(),
                            detected=swap.accepted.sum(),
                            within_30=(swap.accepted & (error <= 30)).sum(),
                            median_error=error[swap.accepted].median()))
    return pd.DataFrame(records).set_index("block")
