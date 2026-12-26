"""Read the public Metrica Sports sample games."""

from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

VERSION = "e706dd506b360d69d9d123d5b8026e7294b13996"
URL = f"https://raw.githubusercontent.com/metrica-sports/sample-data/{VERSION}/data"


@dataclass
class Half:
    name: str
    time: np.ndarray  # Seconds since the start of this half
    xy: np.ndarray  # Seconds x outfield slots x coordinates in metres
    shirts: np.ndarray
    keeper: int
    raw_frames: int
    rejected: int

    @property
    def substitutions(self):
        changed = np.any(self.shirts[1:] != self.shirts[:-1], axis=1)
        return self.time[1:][changed]


def tracking_path(game, team, folder):
    if game not in (1, 2) or team not in ("Home", "Away"):
        raise ValueError("Choose game 1 or 2 and team Home or Away.")
    stem = f"Sample_Game_{game}"
    path = Path(folder) / f"{stem}_RawTrackingData_{team}_Team.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urlretrieve(f"{URL}/{stem}/{path.name}", tmp)
        tmp.replace(path)
    return path


def read_match(game, team, folder="data"):
    """Return two halves, both attacking to the right."""
    df = pd.read_csv(tracking_path(game, team, folder), skiprows=2)
    numbers = np.array([int(s.removeprefix("Player")) for s in df.columns[3:-2:2]])
    halves = []
    for period, frames in df.groupby("Period"):
        xy = frames.iloc[:, 3:-2].to_numpy().reshape(len(frames), -1, 2)
        if not np.all(np.diff(frames["Frame"]) == 1):
            raise ValueError("Expected contiguous Metrica frames.")
        # The keeper is the regular player farthest from midfield on average.
        x = frames.iloc[:, 3:-2:2]
        regular = x.count() > len(frames) / 2
        offset = (x.median() - .5).where(regular)
        keeper = np.nanargmax(offset.abs())
        direction = -np.sign(offset.iloc[keeper])
        xy = (xy - .5) * [105, -68] * direction
        xy[:, keeper] = np.nan

        # Reject seconds with incomplete coverage or a mixed lineup.
        valid = np.isfinite(xy).all(axis=2)
        counts = np.add.reduceat(valid.astype(int), np.arange(0, len(xy), 25), axis=0)
        full = counts == 25
        keep = (full.sum(axis=1) == 10) & (counts.sum(axis=1) == 250)
        time = np.flatnonzero(keep)
        if not len(time):
            raise ValueError("No complete seconds with ten outfield players.")
        means = xy[:len(xy) // 25 * 25].reshape(-1, 25, len(numbers), 2).mean(axis=1)
        slots = lineup_slots(full[keep])
        positions = means[time[:, None], slots]
        halves.append(Half(f"G{game} {team} H{period}", time, positions, numbers[slots],
                           numbers[keeper], len(frames), int((~keep).sum())))
    return halves


def lineup_slots(active):
    """A substitute inherits the outgoing player's column."""
    order = np.flatnonzero(active[0])
    slots = np.empty((len(active), len(order)), dtype=int)
    for i, row in enumerate(active):
        leaving = np.flatnonzero(~row[order])
        if len(leaving) > 1:
            raise ValueError("Simultaneous substitutions require an explicit mapping.")
        if len(leaving):
            order[leaving] = np.setdiff1d(np.flatnonzero(row), order)
        slots[i] = order
    return slots
