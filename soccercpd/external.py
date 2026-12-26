"""Additional tracking data for the replication checks."""

import hashlib
import json
import pickletools
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .data import Half

KIM = "fe96b904eee45d3f84aa891b063638ecd016a383"
SKILL = "4340d274572876239c154c90bc507a9b3250a656"
GAMES = (2017461, 2016236, 2015213, 2013725, 2011166)


def fetch(path, url):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urlretrieve(url, tmp)
        tmp.replace(path)
    return path


def read_kleague(folder="data"):
    """Read the one team tracked in the authors' sample, activity 17985."""
    url = f"https://raw.githubusercontent.com/hyunsungkim-ds/soccercpd/{KIM}/data/ugp/17985.ugp"
    raw = fetch(Path(folder) / "17985.ugp", url).read_bytes()
    if hashlib.sha256(raw).hexdigest() != "242bc36dfdcc5dd6d5abcc8a27ecbd88e6dc832fc3701ee66ffc29d3e0b946d8":
        raise ValueError("Unexpected sample file. Check the pinned version of 17985.ugp.")

    # Read only numeric buffers, without executing the pandas pickle.
    values, dates = [v for op, v, _ in pickletools.genops(raw)
                     if op.name in ("BYTEARRAY8", "BINBYTES") and len(v) > 1000]
    table = np.frombuffer(values, "<f8").reshape(9, -1)
    ticks = np.frombuffer(dates, "<M8[ns]") - np.datetime64("2020-01-01")
    seconds = (ticks.astype("timedelta64[ms]").astype(int) - 1) // 1000

    # Roster and substitution times from player_records and player_periods.
    numbers = {1365: 47, 1853: 20, 3574: 23, 4142: 99, 4181: 2, 4183: 24,
               4650: 9, 5488: 70, 5516: 6, 5525: 32, 5527: 42, 5531: 10, 5608: 30}
    halves = []
    for period, (start, length) in enumerate([(19 * 3600, 46), (20 * 3600 + 60, 48)], 1):
        shirts = np.tile([2, 6, 9, 20, 23, 24, 30, 47, 70, 99], (length * 60, 1))
        if period == 2:
            shirts[:, 2] = 10
            shirts[13 * 60:, 4] = 32
            shirts[40 * 60:, 3] = 42
        xy = np.full((*shirts.shape, 2), np.nan)
        rel = seconds - start
        inside = (rel >= 0) & (rel < len(xy))
        for player, shirt in numbers.items():
            idx = inside & (table[0] == player)
            count = np.bincount(rel[idx], minlength=len(xy))
            rows, cols = np.where((shirts == shirt) & (count[:, None] > 0))
            for axis in (0, 1):
                total = np.bincount(rel[idx], table[6 + axis, idx], minlength=len(xy))
                xy[rows, cols, axis] = np.round(total[rows] / count[rows]) / 100
        valid = np.isfinite(xy).all(axis=(1, 2))
        direction = -1 if period == 1 else 1
        halves.append(Half(f"17985 H{period}", np.flatnonzero(valid), xy[valid] * direction,
                           shirts[valid], 1, len(xy) * 10, int((~valid).sum())))
    return halves


def match_lineups(xy, active):
    """Retain returning players and match multiple substitutes by position."""
    changes = np.flatnonzero(np.any(active[1:] != active[:-1], axis=1)) + 1
    slots = np.empty((len(xy), 10), dtype=int)
    order = np.flatnonzero(active[0])
    previous = None
    for part in np.split(np.arange(len(xy)), changes):
        current = np.flatnonzero(active[part[0]])
        mean = xy[part][:, current].mean(axis=0)
        mean -= mean.mean(axis=0)
        if previous is not None:
            out = np.flatnonzero(~np.isin(order, current))
            incoming = np.flatnonzero(~np.isin(current, order))
            _, perm = linear_sum_assignment(cdist(previous[out], mean[incoming]))
            order[out] = current[incoming[perm]]
        slots[part] = order
        previous = mean[np.searchsorted(current, order)]
    return slots


def read_skillcorner(game, folder="data"):
    """Return both teams and halves from 10 Hz extrapolated broadcast tracking."""
    root = Path(folder) / "skillcorner"
    stem = f"SkillCorner/opendata/{SKILL}/data/matches/{game}/{game}"
    info = fetch(root / f"{game}.json", f"https://raw.githubusercontent.com/{stem}_match.json")
    tracking = fetch(root / f"{game}.jsonl",
                     f"https://media.githubusercontent.com/media/{stem}_tracking_extrapolated.jsonl")
    meta = json.loads(info.read_text(encoding="utf-8"))
    players = [p for p in meta["players"] if p["player_role"]["acronym"] != "GK"]
    lookup = {p["id"]: i for i, p in enumerate(players)}
    periods = meta["match_periods"][:2]
    frames = [np.full((p["duration_frames"], len(players), 2), np.nan) for p in periods]
    with tracking.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["period"] not in (1, 2):
                continue
            h = row["period"] - 1
            i = row["frame"] - periods[h]["start_frame"]
            if 0 <= i < len(frames[h]):
                for player in row["player_data"]:
                    column = lookup.get(player["player_id"])
                    if column is not None:
                        frames[h][i, column] = player["x"], player["y"]

    halves = []
    for side in ("home", "away"):
        team = meta[f"{side}_team"]
        cols = [i for i, p in enumerate(players) if p["team_id"] == team["id"]]
        numbers = np.array([players[i]["number"] for i in cols])
        keeper = next(p["number"] for p in meta["players"] if p["team_id"] == team["id"]
                      and p["player_role"]["acronym"] == "GK" and p["playing_time"]["total"]["minutes_played"] > 0)
        for h, data in enumerate(frames):
            xy = data[:len(data) // 10 * 10, cols].reshape(-1, 10, len(cols), 2)
            counts = np.isfinite(xy).all(axis=3).sum(axis=1)
            valid = ((counts == 10).sum(axis=1) == 10) & (counts.sum(axis=1) == 100)
            means = xy[valid].mean(axis=1)
            slots = match_lineups(means, counts[valid] == 10)
            right = meta["home_team_side"][h] == "left_to_right"
            direction = 1 if right == (side == "home") else -1
            positions = means[np.arange(len(slots))[:, None], slots] * direction
            name = f"{game} {team['short_name']} H{h+1}"
            halves.append(Half(name, np.flatnonzero(valid), positions, numbers[slots], keeper,
                               len(data), int((~valid).sum())))
    return halves
