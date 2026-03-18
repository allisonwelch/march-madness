"""
main.py
Orchestrate the full 2026 NCAA Men's March Madness prediction pipeline.

Runs two simulations:
  1. Unconstrained – model picks winners freely
  2. Constrained   – Florida is forced to win every game they play

Outputs (figs/):
  - feature_importance.png
  - win_prob_heatmap_unconstrained.png
  - win_prob_heatmap_constrained.png
  - florida_path.png
  - upset_analysis_unconstrained.png
  - upset_analysis_constrained.png

Outputs (output/):
  - bracket_unconstrained.txt / .csv
  - bracket_constrained.txt / .csv
"""

import numpy as np
import pandas as pd

from src.config import (
    CURRENT_SEASON,
    FORCED_CHAMPION,
    MASSEY_SYSTEMS,
    TRAIN_START_SEASON,
)
from src.data_loader import (
    load_raw_data,
    add_team_ids_to_dev,
    build_massey_ranks,
)
from src.feature_engineering import (
    build_team_feature_lookup,
    build_training_data,
    get_feature_names,
)
from src.model import train_model, get_feature_importances
from src.simulator import BracketSimulator, build_team_info
from src.upset_strategy import select_upsets
from src.visualizations import (
    plot_feature_importance,
    plot_win_probability_heatmap,
    plot_florida_path,
    plot_upset_analysis,
    save_bracket_text,
    save_bracket_csv,
)


# ── 1. Load data ───────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 1 – Loading data")
print("="*60)
raw = load_raw_data()
dev_df = add_team_ids_to_dev(
    raw["dev"], raw["seasons"], raw["seeds"],
    raw["teams"], raw["spellings"],
)
massey_ranks = build_massey_ranks(raw["massey"], MASSEY_SYSTEMS)


# ── 2. Build feature lookup ───────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 2 – Building feature lookup")
print("="*60)
feature_lookup = build_team_feature_lookup(dev_df, raw["seeds"], massey_ranks)
print(f"Feature lookup: {len(feature_lookup)} (season, team) pairs")


# ── 3. Build training data ────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 3 – Building training data")
print("="*60)
X_train, y_train = build_training_data(raw["tourney_results"], feature_lookup)


# ── 4. Train model ────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 4 – Training Random Forest")
print("="*60)
model = train_model(X_train, y_train)
feat_names = get_feature_names()
importances = get_feature_importances(model, feat_names)

print("\nTop 10 features:")
for i, (name, imp) in enumerate(list(importances.items())[:10]):
    print(f"  {i+1:2d}. {name:<35s} {imp:.4f}")


# ── 5. Build 2026 bracket context ─────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 5 – Building 2026 bracket context")
print("="*60)
team_info = build_team_info(dev_df, raw["seeds"], CURRENT_SEASON, teams_df=raw["teams"])
print(f"2026 bracket teams found: {len(team_info)}")

# Find Florida's TeamID
florida_id = None
for tid, info in team_info.items():
    if FORCED_CHAMPION.lower() in info["name"].lower():
        florida_id = tid
        print(f"Florida TeamID: {florida_id}  ({info['name']}, seed {info['seed']}, {info['region']})")
        break
if florida_id is None:
    print(f"WARNING: Could not find {FORCED_CHAMPION} in team_info!")

# Build bracket games list for upset strategy (Round 1 matchups from slots)
slots_2026 = raw["tourney_slots"][raw["tourney_slots"]["Season"] == CURRENT_SEASON]
seed_to_team = {
    str(row["Seed"]): int(row["TeamID"])
    for _, row in raw["seeds"][raw["seeds"]["Season"] == CURRENT_SEASON].iterrows()
}

def resolve_seed_for_upsets(code, seed_to_team):
    if code in seed_to_team:
        return seed_to_team[code]
    base = code[:3]
    if base in seed_to_team:
        return seed_to_team[base]
    return None

bracket_games_r1 = []
for _, row in slots_2026.iterrows():
    slot = str(row["Slot"])
    if not slot.startswith("R1"):
        continue
    t1_id = resolve_seed_for_upsets(str(row["StrongSeed"]), seed_to_team)
    t2_id = resolve_seed_for_upsets(str(row["WeakSeed"]), seed_to_team)
    if t1_id and t2_id:
        bracket_games_r1.append({
            "slot": slot, "round": 1,
            "team1_id": t1_id, "team2_id": t2_id,
        })

print(f"Round 1 matchups found: {len(bracket_games_r1)}")


# ── 6. Select upsets ──────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 6 – Selecting upsets")
print("="*60)
upset_picks = select_upsets(bracket_games_r1, model, feature_lookup, team_info)

# Build slot → underdog override dict
upset_slot_overrides = {p.slot: p.underdog_id for p in upset_picks}


# ── 7. Simulate bracket ───────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 7 – Simulating bracket")
print("="*60)
simulator = BracketSimulator(
    slots_df=raw["tourney_slots"],
    seeds_df=raw["seeds"],
    team_info=team_info,
    feature_lookup=feature_lookup,
    model=model,
    season=CURRENT_SEASON,
)

# Run A: Unconstrained
print("\n--- Run A: Unconstrained ---")
sim_unconstrained = simulator.simulate(
    run_name="Unconstrained",
    forced_champion_id=None,
    upset_overrides=upset_slot_overrides,
)

# Run B: Florida forced champion
print("\n--- Run B: Florida Constrained ---")
sim_constrained = simulator.simulate(
    run_name="Florida Constrained",
    forced_champion_id=florida_id,
    upset_overrides=upset_slot_overrides,
)


# ── 8. Visualizations ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 8 – Generating visualizations")
print("="*60)

print("  Plotting feature importance...")
plot_feature_importance(importances, top_n=30, fname="feature_importance_v2.png")

print("  Plotting unconstrained win-probability heatmap...")
plot_win_probability_heatmap(sim_unconstrained, fname="win_prob_heatmap_unconstrained_v2.png")

print("  Plotting constrained win-probability heatmap...")
plot_win_probability_heatmap(sim_constrained, fname="win_prob_heatmap_constrained_v2.png")

print("  Plotting Florida path to championship...")
if florida_id:
    plot_florida_path(sim_constrained, florida_id, fname="florida_path_v2.png")

print("  Plotting upset analysis (unconstrained)...")
plot_upset_analysis(sim_unconstrained, upset_picks, fname="upset_analysis_unconstrained_v2.png")

print("  Plotting upset analysis (constrained)...")
plot_upset_analysis(sim_constrained, upset_picks, fname="upset_analysis_constrained_v2.png")


# ── 9. Save bracket outputs ────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 9 – Saving bracket outputs")
print("="*60)

save_bracket_text(sim_unconstrained, "bracket_unconstrained_v2.txt")
save_bracket_csv(sim_unconstrained,  "bracket_unconstrained_v2.csv")
save_bracket_text(sim_constrained,   "bracket_constrained_v2.txt")
save_bracket_csv(sim_constrained,    "bracket_constrained_v2.csv")


# ── 10. Print final bracket summaries ─────────────────────────────────────────
print("\n" + "="*60)
print("FINAL RESULTS SUMMARY")
print("="*60)

for sim in [sim_unconstrained, sim_constrained]:
    print(f"\n{'─'*50}")
    print(f"[{sim.run_name}]  Champion: {sim.champion}")
    for rn in range(1, 7):
        games = sim.games_by_round(rn)
        if not games:
            continue
        from src.config import ROUND_NAMES
        winners = ", ".join(
            f"({g.winner_seed}) {g.winner_name}" for g in games
        )
        print(f"  {ROUND_NAMES[rn]}: {winners}")

print("\nDone! Check figs/ and output/ for all results.")
