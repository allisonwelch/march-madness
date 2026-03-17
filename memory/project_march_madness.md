---
name: March Madness 2026 Model
description: Random Forest bracket prediction model for 2026 NCAA Men's Tournament
type: project
---

Built a full March Madness prediction pipeline (2026 Men's Tournament).

**Architecture:**
- `src/config.py` – paths, RF params, feature lists, round names
- `src/data_loader.py` – load CSVs, build DEV→TeamID mapping (99.1% match rate via seed-based + fuzzy name matching), Massey rank aggregation
- `src/feature_engineering.py` – per-team feature extraction (Pre-Tournament efficiency stats when available), matchup differential features, historical training data builder
- `src/model.py` – RandomForestClassifier (500 trees, depth 8), 70.5% 5-fold CV accuracy
- `src/simulator.py` – slot-driven bracket simulation using MNCAATourneySlots; BracketSimulator class; build_team_info() needs teams_df arg for proper fallback names
- `src/upset_strategy.py` – composite upset-potential scoring (model prob 40%, AdjEM gap 35%, FT rate 10%, 3PT 10%, coach tenure 5%); picks top 2 per region
- `src/visualizations.py` – 6 charts + text/CSV bracket output
- `main.py` – full orchestration

**Key findings:**
- Top features: Massey rank diff, seed diff, AdjEM diff
- Unconstrained champion: Duke (1-seed East)
- Constrained champion: Florida (1-seed South, forced)
- 8 upset picks: 2 per region, all Round 1 (10/11/12-seeds over 5/6/7-seeds)

**Outputs:**
- `figs/` – feature_importance.png, win_prob_heatmap_*.png, florida_path.png, upset_analysis_*.png
- `output/` – bracket_unconstrained.txt/.csv, bracket_constrained.txt/.csv

**Why:** Training seasons 2008–2025, DEV file is primary stats source, MNCAATourneySlots drives bracket structure, championship slot is "R6CH".

**How to apply:** When updating the model for future seasons, add new DEV data rows and re-run main.py. The seed-based TeamID matching requires MSeasons region letter mapping + MNCAATourneySeeds.
