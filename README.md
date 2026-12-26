# SoccerCPD

MVA · Machine Learning for Time Series · Project 5.8

**[Open the analysis notebook](SoccerCPD.ipynb)** to follow the experiment from tracking coordinates to tactical change points. It includes the results and five presentation figures. The Python modules implement the algorithms without an R runtime.

## Run locally

Use Python 3.12 and run these commands from the repository root in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pytest -q
```

Open `SoccerCPD.ipynb` in VS Code with the Jupyter extension, select the new environment as the kernel and run all cells. For a browser interface, install JupyterLab in that environment with `python -m pip install jupyterlab` and run `python -m jupyterlab` after activation. On macOS or Linux, the environment interpreter is `.venv/bin/python`.

The first run downloads the four tracking CSVs from [Metrica Sports, games 1 and 2](https://github.com/metrica-sports/sample-data/tree/e706dd506b360d69d9d123d5b8026e7294b13996/data) into `data/` (about 127 MB). For offline use, place those files directly in that folder with their original names. Later runs use the cache. Allow a few minutes. The graph scan uses quadratic memory in the number of retained seconds, so keep the one-second aggregation.

The notebook writes high-resolution PNGs, vector PDFs and CSVs to `outputs/`. The Git history excludes local exports, downloaded matches and environments. The saved notebook is the single copy of the figures in the repository.

## Findings

Across 20,442 retained team-seconds from eight team-halves, the analytical method finds **15 changes of dominant roles** and **no formation change** at the paper's distance threshold. The closest formation candidate measures 6.9977 against 7. Lowering the threshold to 5 gives four changes. The games have no expert tactical labels.

The extension recalibrates the maximum scan statistic using shuffled blocks of 30 valid observations. It retains **13 role changes**, 12 shared with the analytical method. On 40 paired trials constructed from one real team-half, the block test trades fewer false alarms for more missed swaps.

| Calibration | False alarms / 40 | Injected swaps detected / 40 | Within 30 observations / 40 |
| --- | ---: | ---: | ---: |
| Analytical | 3 | 40 | 39 |
| Blocks | 0 | 32 | 31 |

These are controlled tests of RoleCPD after role extraction. They do not measure recovery of coaching decisions. Block length, sample size and the chosen swap affect the result. A case worth presenting is Game 2, Away, first half. Players 23 and 24 switch at 22:33, followed by 20 and 21 at 32:31, with no substitution.

## Code map

| File | Purpose |
| --- | --- |
| [data.py](soccercpd/data.py) | Download, normalize orientation and track replacements |
| [roles.py](soccercpd/roles.py) | Gaussian hard EM, Hungarian assignment, Delaunay graphs and cross-half alignment |
| [scan.py](soccercpd/scan.py) | Average graph, generalized edge-count statistic, analytical and block tails |
| [detect.py](soccercpd/detect.py) | Recursive FormCPD and RoleCPD, modal assignments and temporary permutations |
| [experiments.py](soccercpd/experiments.py) | Diagnostics, decision logs, threshold sweep and paired trials |
| [plots.py](soccercpd/plots.py) | Figures for slides and the report |
| [tests](tests) | Exact small-sample checks, tracking fixtures and known changes |

## Replication choices

- Follow Sections 4.1–4.2 and 5.1–5.2 of [Kim et al., KDD 2022](https://doi.org/10.1145/3534678.3539150), plus the aligned graph distance in Section 4.3. The full K League tracking corpus is unavailable. We do not fit the league-wide taxonomy, label tactical positions or reproduce expert scores.
- Average 25 Hz tracking in complete seconds and model each half independently. Each incoming player takes the outgoing slot. We initialize roles by slot and regularize full covariance matrices. The per-player switch cutoff is 0.7 as in the article. The public implementation uses 0.8 and a different initialization across lineups.
- Use one nearest-neighbour link layer with ties and the generalized average statistic. The analytical approximation integrates the scan tail numerically. Very small p-values may underflow to zero. This approximation assumes exchangeability and is unreliable under strong serial dependence. No family-wise correction is applied across recursive scans.
- Test the peak in the central 80% before checking the 300-valid-second minimum. A cut belongs to the right segment. Keep exact observed times without rounding or snapping to substitutions. Merge adjacent role leaves with identical modes inside a formation to satisfy Eq. 4. Logs retain those decisions as `merged`. An effect in the log is the graph distance or the number of changed slots at the time of the split.
- Block calibration, threshold sensitivity and paired null/swap trials are additions to this replication. The block test preserves the order within each block, including the last shorter block. Seed 58 controls the experiments. Tests compare the scan with exhaustive allocations and the optimized block calculation with explicit reordering.

## Sources and contribution disclosure

This is a new Python implementation developed with OpenAI Codex. The [authors' code](https://github.com/hyunsungkim-ds/soccercpd/tree/fe96b904eee45d3f84aa891b063638ecd016a383) and [gSeg source](https://github.com/cran/gSeg/tree/ad32901d9c879764f3a7c99a0baeed8a0ff3458d) were consulted for algorithmic details and formulas. No upstream source files are vendored. See [Song & Chen](https://arxiv.org/abs/2006.10305) for discrete graph scans. Credit [Metrica Sports](https://github.com/metrica-sports/sample-data) for all match tracking data.

For the course report, describe each student's actual contributions, the use of AI for the implementation and analysis, and any subsequent code reuse. The notebook does not assign individual work to either student.
