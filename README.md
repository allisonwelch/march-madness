March Madness
------------

By A. M. Welch

I don't know much about basketball, but what a fun opportunity to use my friend Claude Code to flex some predictive modeling capabilities. I also happen to be a lifelong Florida Gators fan, so any of their losses suggested by the model will be promptly disregarded.

Project Organization
------------
```
├── LICENSE.md               <- License for code
│
├── README.md                <- Top-level information on this code base
│
├── main.py                  <- Orchestration script — runs both simulations end-to-end
│
├── src/                     <- Source code
│   ├── config.py            <- Paths, model hyperparameters, feature lists, constants
│   ├── data_loader.py       <- Load raw files, build team-ID mapping, Massey rankings
│   ├── feature_engineering.py <- Per-team features, matchup differentials, training data
│   ├── model.py             <- Train Random Forest, win-probability helper
│   ├── simulator.py         <- Slot-driven bracket simulation
│   ├── upset_strategy.py    <- Composite upset-potential scoring and selection
│   └── visualizations.py   <- All charts and bracket text/CSV output
│
├── data/
│   └── raw/                 <- Original immutable data (CSVs + bracket xlsx)
│
├── figs/                    <- Generated figures (feature importance, heatmaps, etc.)
│
├── output/                  <- Bracket results (unconstrained + Florida-constrained)
│
├── notebooks/               <- Jupyter notebooks for exploratory analysis
│
└──  environment.yml          <- Conda environment specification
```

## Implementation Summary — March 17, 2026

Built a full 2026 NCAA Men's March Madness prediction pipeline. Run with `python main.py` (venv: `venv-march`).

### Architecture (`src/`)
- **config.py** — paths, RF hyperparameters, feature lists, round/slot constants
- **data_loader.py** — loads all CSVs; builds DEV→TeamID mapping (99.1% match rate via seed-based + fuzzy name matching); aggregates Massey pre-tournament rankings
- **feature_engineering.py** — extracts per-team features (uses Pre-Tournament efficiency stats when available); builds symmetric matchup differential features; constructs historical training data (2008–2025)
- **model.py** — `RandomForestClassifier` (500 trees, max depth 8); **70.5% 5-fold CV accuracy**
- **simulator.py** — slot-driven bracket simulation via `MNCAATourneySlots`; supports forced-champion and upset overrides; championship slot is `R6CH`
- **upset_strategy.py** — composite upset-potential score: model prob (40%) + AdjEM gap (35%) + FT rate (10%) + 3PT% (10%) + coach tenure (5%); picks top 2 per region
- **visualizations.py** — 6 charts + text/CSV bracket output
- **main.py** — full orchestration of both simulation runs

### Model Results

![florida_path.png](figs/florida_path.png)
- **Top features:** Massey rank differential, seed differential, AdjEM differential
- **Unconstrained champion:** Duke (1-seed East) over Michigan (1-seed Midwest)
- **Florida-constrained champion:** Florida (1-seed South) over Michigan (1-seed Midwest)

### Upset Picks (2 per region, all Round 1)
| Region | Upset |
|--------|-------|
| East | (10) UCF over (7) UCLA; (11) South Florida over (6) Louisville |
| South | (10) Texas A&M over (7) Saint Mary's; (11) VCU over (6) North Carolina |
| Midwest | (10) Santa Clara over (7) Kentucky; (12) Akron over (5) Texas Tech |
| West | (10) Missouri over (7) Miami; (12) High Point over (5) Wisconsin |

### Outputs
- `figs/` — `feature_importance.png`, `win_prob_heatmap_unconstrained.png`, `win_prob_heatmap_constrained.png`, `florida_path.png`, `upset_analysis_unconstrained.png`, `upset_analysis_constrained.png`
- `output/` — `bracket_unconstrained.txt/.csv`, `bracket_constrained.txt/.csv`

Acknowledgements
-------
Data was pulled from [Kaggle March Machine Learning Mania](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/overview) [Jonathan Pilafas on Kaggle](https://www.kaggle.com/datasets/jonathanpilafas/2024-march-madness-statistical-analysis/data) who pulled data from [KenPom](https://kenpom.com/)

--------
<p><small>This template is based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>.</small></p>