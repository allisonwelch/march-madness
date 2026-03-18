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

## Implementation Summary — March 17, 2026 (v1)

Built a full 2026 NCAA Men's March Madness prediction pipeline. Run with `python main.py` (venv: `venv-march`).

### Architecture (`src/`)
- **config.py** — paths, RF hyperparameters, feature lists, round/slot constants
- **data_loader.py** — loads all CSVs; builds DEV→TeamID mapping (99.1% match rate via seed-based + fuzzy name matching); aggregates Massey pre-tournament rankings
- **feature_engineering.py** — extracts per-team features (uses Pre-Tournament efficiency stats when available); builds matchup features as `[t1_X, t2_X, diff_X]` triplets; constructs historical training data (2008–2025)
- **model.py** — `RandomForestClassifier` (500 trees, max depth 8); **70.5% 5-fold CV accuracy**
- **simulator.py** — slot-driven bracket simulation via `MNCAATourneySlots`; supports forced-champion and upset overrides; championship slot is `R6CH`
- **upset_strategy.py** — composite upset-potential score: model prob (40%) + AdjEM gap (35%) + FT rate (10%) + 3PT% (10%) + coach tenure (5%); picks top 2 per region
- **visualizations.py** — 6 charts + text/CSV bracket output
- **main.py** — full orchestration of both simulation runs

### Model Results (v1)

![florida_path.png](figs/florida_path.png)
- **Top features:** Δ massey_rank, Δ Seed, Δ AdjEM
- **Unconstrained champion:** Duke (1-seed East) over Michigan (1-seed Midwest)
- **Florida-constrained champion:** Florida (1-seed South) over Michigan (1-seed Midwest)

### Upset Picks (v1, 2 per region, all Round 1)
| Region | Upset |
|--------|-------|
| East | (10) UCF over (7) UCLA; (11) South Florida over (6) Louisville |
| South | (10) Texas A&M over (7) Saint Mary's; (11) VCU over (6) North Carolina |
| Midwest | (10) Santa Clara over (7) Kentucky; (12) Akron over (5) Texas Tech |
| West | (10) Missouri over (7) Miami; (12) High Point over (5) Wisconsin |

### Outputs (v1)
- `figs/` — `feature_importance.png`, `win_prob_heatmap_unconstrained.png`, `win_prob_heatmap_constrained.png`, `florida_path.png`, `upset_analysis_unconstrained.png`, `upset_analysis_constrained.png`
- `output/` — `bracket_unconstrained.txt/.csv`, `bracket_constrained.txt/.csv`

---

## Model Restructure — March 17, 2026 (v2)

Restructured feature engineering to use **differentials only**. Previously each stat produced three features per matchup (`t1_X`, `t2_X`, `diff_X`), creating multicollinearity since `diff_X = t1_X - t2_X`. Because training data is symmetric (every game mirrored with winner/loser swapped), individual team features carry no directional signal — the v1 importance chart confirmed `Δ` features ranked ~2x higher than their per-team counterparts. Dropping them cuts feature count from ~64 to ~22 with no accuracy loss.

### Architecture changes (`src/`)
- **feature_engineering.py** — `matchup_features()` now emits only `diff_X` (team1 − team2) per stat; feature count reduced from ~64 to ~22
- **main.py** — all outputs use `_v2` suffix to preserve v1 results for comparison

### Model Results (v2)

![florida_path_v2.png](figs/florida_path_v2.png)
- **5-fold CV accuracy: 70.8% ± 2.3%** (vs 70.5% in v1 — same accuracy, 3x fewer features)
- **Top features:** Δ massey_rank (17.9%), Δ Seed (13.7%), Δ AdjEM (11.5%), Δ AdjOE (7.1%), Δ AdjDE (6.0%)
- **Unconstrained champion:** Duke (1-seed East) over Arizona (1-seed West)
- **Florida-constrained champion:** Florida (1-seed South) over Arizona (1-seed West)

### Upset Picks (v2, Round 1)
| Region | Upset |
|--------|-------|
| East | (10) UCF over (7) UCLA; (11) South Florida over (6) Louisville |
| South | (10) Texas A&M over (7) Saint Mary's; (11) VCU over (6) North Carolina |
| Midwest | (10) Santa Clara over (7) Kentucky; (12) Akron over (5) Texas Tech |
| West | (10) Missouri over (7) Miami |

### Outputs (v2)
- `figs/` — `feature_importance_v2.png`, `win_prob_heatmap_unconstrained_v2.png`, `win_prob_heatmap_constrained_v2.png`, `florida_path_v2.png`, `upset_analysis_unconstrained_v2.png`, `upset_analysis_constrained_v2.png`
- `output/` — `bracket_unconstrained_v2.txt/.csv`, `bracket_constrained_v2.txt/.csv`

Acknowledgements
-------
Data was pulled from [Kaggle March Machine Learning Mania](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/overview) [Jonathan Pilafas on Kaggle](https://www.kaggle.com/datasets/jonathanpilafas/2024-march-madness-statistical-analysis/data) who pulled data from [KenPom](https://kenpom.com/)

--------
<p><small>This template is based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>.</small></p>