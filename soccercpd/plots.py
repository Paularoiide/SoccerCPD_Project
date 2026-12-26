"""Presentation figures. Times always refer to the current half."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .experiments import clock
from .roles import formation

INK = "#162E46"
GREY = "#4B6577"
LINE = "#DBE4E8"
TEAL = "#00796E"
ORANGE = "#C94D23"
BLUE = "#3466AD"


def canvas(title, subtitle, note):
    fig = plt.figure(figsize=(12, 6.75), facecolor="white")
    fig.text(.055, .91, title, size=22, weight="bold", color=INK)
    fig.text(.055, .847, subtitle, size=13, color=GREY)
    fig.text(.055, .042, note, size=10.5, color=GREY)
    return fig


def axes(fig, bounds):
    ax = fig.add_axes(bounds)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=GREY, labelsize=11, pad=7)
    ax.set_axisbelow(True)
    return ax


def timeline(sessions, baseline, blocked):
    fig = canvas("Role changes across two matches",
                 "Each row follows one team for one half. Markers show retained RoleCPD boundaries.",
                 "Metrica Sports   /   G = game, H = half. Substitutions are inferred from the tracking lineup.")
    ax = axes(fig, [.17, .18, .77, .545])
    for i, (f, first, second) in enumerate(zip(sessions, baseline, blocked)):
        ax.hlines(i, 0, f.half.time[-1] / 60, color=LINE, lw=3)
        for offset, result, color, marker in [(-.15, first, BLUE, "o"), (.15, second, TEAL, "D")]:
            times = [f.time[c.index] / 60 for c in result.candidates
                     if c.kind == "role" and c.decision == "accepted"]
            ax.scatter(times, [i + offset] * len(times), s=65, color=color, marker=marker, zorder=4)
        ax.vlines(f.half.substitutions / 60, i - .35, i + .35, color=ORANGE, lw=2)
    ax.set(yticks=np.arange(len(sessions)), yticklabels=[f.half.name for f in sessions],
           xlim=(0, 50), xticks=np.arange(0, 51, 5), ylim=(len(sessions) - .5, -.5))
    ax.set_xlabel("Minutes since kick-off in this half", color=GREY, labelpad=9, size=12)
    ax.grid(axis="x", color=LINE, lw=.7)
    handles = [Line2D([], [], color=c, marker=m, ms=10, lw=0, label=label)
               for c, m, label in [(BLUE, "o", "Analytical"), (TEAL, "D", "30-observation blocks"),
                                   (ORANGE, "|", "Substitution")]]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-.025, 1.02),
              frameon=False, ncol=3, fontsize=12, labelcolor=INK)
    return fig


def formation_test(sessions, results, sensitivity):
    fig = canvas("How large is a change in team shape?",
                 "FormCPD compares mean adjacency matrices at the strongest candidate in each half.",
                 "Metrica Sports   /   The right panel counts all recursive splits after the significance and duration tests.")
    ax = axes(fig, [.17, .22, .39, .475])
    ax.set_title("First candidate per session", loc="left", size=14, color=INK, pad=24)
    ax.axvline(7, color=ORANGE, lw=2, ls="--")
    for i, result in enumerate(results):
        c = result.candidates[0]
        color = GREY if c.decision == "duration" else BLUE
        ax.hlines(i, 0, c.effect, color=LINE, lw=3)
        ax.scatter(c.effect, i, s=72, c=color, marker="x" if color == GREY else "o")
        ax.text(c.effect - .19, i, f"{c.effect:.3f}", va="center", ha="right",
                color=INK, size=11, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set(yticks=np.arange(len(sessions)), yticklabels=[f.half.name for f in sessions],
           ylim=(len(sessions) - .5, -.5), xticks=range(8), xlim=(0, 7.35))
    ax.set_xlabel("Manhattan distance   (× = too short)", color=GREY, labelpad=10, size=12)
    ax = axes(fig, [.65, .22, .29, .475])
    ax.set_title("Formation changes detected", loc="left", size=14, color=INK, pad=24)
    for threshold, count in sensitivity.formation.items():
        color = ORANGE if threshold == 7 else TEAL
        ax.bar(threshold, count, color=color, width=.6)
        ax.text(threshold, count + .13, str(count), ha="center", color=color, weight="bold", size=14)
    ax.axhline(0, color=LINE)
    ax.set(xticks=sensitivity.index, yticks=[], ylim=(0, sensitivity.formation.max() + 1))
    ax.set_xlabel("Distance threshold   (paper = 7)", color=GREY, labelpad=10, size=12)
    return fig


def role_example(features, result):
    """Show the modal shirt at each role for a half with no substitutions."""
    if len(features.half.substitutions):
        raise ValueError("Choose a half with a stable lineup.")
    segments = result.periods
    centres, graph = formation(features, result.formations[0])
    if len(result.formations) != 1:
        raise ValueError("This comparison requires a single formation.")
    fig = canvas("Who occupies each role?",
                 f"{features.half.name}   /   Each panel uses the same mean role positions. Numbers identify players.",
                 "Metrica Sports   /   Highlighted players changed roles since the previous period. Line weight shows adjacency frequency.")
    width = .91 / len(segments)
    previous = None
    for i, seg in enumerate(segments):
        ax = axes(fig, [.045 + i * width, .19, width - .012, .53])
        ax.set(xlim=(-26, 26), ylim=(-34, 34), aspect="equal", xticks=[], yticks=[])
        ax.add_patch(Rectangle((-26, -34), 52, 68, facecolor="#F1F7F7", edgecolor=LINE))
        ax.axvline(0, color=LINE)
        ax.add_patch(plt.Circle((0, 0), 9.15, fill=False, color=LINE))
        for a, b in zip(*np.where(np.triu(graph) > .25)):
            ax.plot(*centres[[a, b]].T, color="#7795A0", lw=3 * graph[a, b], alpha=.7)
        shirts = features.half.shirts[0, result.instructed[seg.start].argsort()]
        for j, (x, y) in enumerate(centres):
            color = ORANGE if previous is not None and shirts[j] != previous[j] else TEAL
            ax.scatter(x, y, s=480, color=color, edgecolor="white", zorder=4)
            ax.text(x, y, str(shirts[j]), color="white", size=11, weight="bold",
                    ha="center", va="center", zorder=5)
        previous = shirts
        end = features.time[seg.stop] if seg.stop < len(features.time) else features.time[-1] + 1
        ax.set_title(f"{clock(features.time[seg.start])} – {clock(end)}",
                     color=INK, size=15, weight="bold", pad=12)
        share = np.mean((features.roles[seg] == result.instructed[seg]).all(axis=1))
        ax.set_xlabel(f"Full assignment observed {share:.0%} of the time", size=10.5,
                      color=GREY, labelpad=12)
    return fig


def scan_example(features, result):
    root = next(c for c in result.candidates if c.kind == "role")
    scan = root.scan
    change = features.time[root.index]
    fig = canvas("From temporary swaps to a change point",
                 f"{features.half.name}   /   The first RoleCPD scan uses all ten players. Two are shown below.",
                 "Metrica Sports   /   Each tick is one valid second. The peak is the first split before recursion.")
    ax = axes(fig, [.15, .47, .78, .28])
    time = features.time[root.start + scan.cuts] / 60
    ax.plot(time, scan.scores / 1000, lw=2, color=BLUE)
    ax.fill_between(time, scan.scores / 1000, color=BLUE, alpha=.09)
    ax.axvline(change / 60, ls="--", color=ORANGE)
    ax.annotate(clock(change), (change / 60, scan.scores.max() / 1000),
                xytext=(10, -5), textcoords="offset points", color=ORANGE, weight="bold", size=13)
    ax.set(xlim=(0, 46), xticks=[], ylim=(0, scan.scores.max() * .0011))
    ax.set_ylabel("Scan score\n(thousands)", color=GREY, size=12, labelpad=12)
    ax.grid(axis="y", color=LINE)

    ax = axes(fig, [.15, .19, .78, .2])
    a, b = result.instructed[0], result.instructed[root.index]
    slots = np.flatnonzero(a != b)
    if len(slots) != 2 or len(features.half.substitutions):
        raise ValueError("Choose a two-player swap in a stable lineup.")
    for level, role in enumerate(a[slots]):
        occupants = np.argmax(features.roles == role, axis=1)
        for j, slot in enumerate(slots):
            mask = occupants == slot
            ax.scatter(features.time[mask] / 60, np.full(mask.sum(), level + .25 * j),
                       marker="|", s=150, color=[BLUE, TEAL][j], rasterized=True)
    labels = [f"Role {role+1}   ·   #{features.half.shirts[0, slot]}"
              for role in a[slots] for slot in slots]
    ax.set(yticks=[0, .25, 1, 1.25], yticklabels=labels, xlim=(0, 46),
           xticks=np.arange(0, 46, 5), ylim=(1.5, -.25))
    ax.axvline(change / 60, ls="--", color=ORANGE)
    ax.set_xlabel("Minutes since kick-off in this half", color=GREY, size=12, labelpad=8)
    return fig


def controlled(summary):
    n = summary.trials.iloc[0]
    fig = canvas("A trade-off between false alarms and missed swaps",
                 f"RoleCPD on {n} paired trials made from real tracking excerpts, with and without a known role swap.",
                 "Metrica Sports   /   Game 1, Away, first half. These are controlled trials, not expert annotations of match tactics.")
    ax = axes(fig, [.09, .25, .84, .46])
    for i, (size, row) in enumerate(summary.iterrows()):
        x = np.arange(3) + (i - .5) * .32
        counts = row[["false_alarms", "detected", "within_30"]].astype(int)
        color = BLUE if not size else TEAL
        ax.bar(x, counts, .28, color=color,
               label="Analytical" if not size else f"{size}-observation blocks")
        for pos, value in zip(x, counts):
            ax.text(pos, value + .02 * n, f"{value}/{n}", ha="center",
                    weight="bold", color=color, size=14)
    ax.set(xticks=range(3), xticklabels=["False alarms\nNo swap", "Detections\nSwap injected",
                                       "Within ±30 observations\nSwap injected"],
           yticks=[], ylim=(0, 1.18 * n))
    ax.axhline(0, color=LINE)
    ax.tick_params(axis="x", labelsize=13, pad=14)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01),
              frameon=False, ncol=2, fontsize=12, labelcolor=INK)
    return fig


def formation_example(sessions):
    """Compare role graphs on either side of the detected K League changes."""
    from .detect import Settings, partition

    fig = canvas("Two formation changes in the authors’ sample",
                 "Activity 17985   /   Team-centred mean positions, attacking to the right. Stronger links occur more often.",
                 "Kim et al. (2022)   /   Formation names and reference minutes come from expert tags. Role numbers are local to each half.")
    labels = [("4-2-3-1", "4-3-3", 19), ("4-3-3", "4-4-2", 13)]
    for i, (f, (before, after, minute)) in enumerate(zip(sessions, labels)):
        log = []
        periods = partition(f.graphs, "formation", Settings(), log)
        if len(periods) != 2:
            raise ValueError("This figure expects one detected change per half.")
        start = .055 + .47 * i
        fig.text(start, .748, f"Half {i+1}    /    {before}  →  {after}", color=INK,
                 weight="bold", size=15)
        fig.text(start, .69, f"Detected {clock(f.time[periods[1].start])}     Expert tag {minute}:00",
                 color=GREY, size=12)
        for j, period in enumerate(periods):
            centres, graph = formation(f, period)
            ax = axes(fig, [start + .22*j, .165, .20, .465])
            ax.set(xticks=[], yticks=[], xlim=(-25, 25), ylim=(-33, 33), aspect="equal")
            ax.set_facecolor("#F1F7F7")
            ax.axvline(0, color=LINE)
            for a, b in zip(*np.where(np.triu(graph) > .25)):
                ax.plot(*centres[[a, b]].T, color=GREY, lw=graph[a, b] * 3, alpha=graph[a, b])
            for role, (x, y) in enumerate(centres, 1):
                ax.scatter(x, y, s=340, color=[BLUE, TEAL][j], edgecolor="white", zorder=3)
                ax.text(x, y, str(role), ha="center", va="center", color="white",
                        size=10, weight="bold", zorder=4)
            ax.set_xlabel(["Before", "After"][j], color=INK, size=12, labelpad=8)
    return fig
