"""
feature_engineering.py
Build per-team feature vectors and pairwise matchup features used
for both model training and 2026 bracket prediction.
"""

import pandas as pd
import numpy as np

from src.config import (
    DEV_FEATURE_COLS,
    PT_EFFICIENCY_COLS,
    TRAIN_START_SEASON,
    DAYNUM_TO_ROUND,
)
from src.data_loader import get_efficiency_stat


# ── Per-team feature extraction ────────────────────────────────────────────────

def extract_team_features(
    dev_row: pd.Series,
    seed: int | None,
    massey_rank: float | None,
) -> dict:
    """
    Return a flat feature dict for a single team-season.
    Uses Pre-Tournament efficiency stats when available.
    """
    feats = {}
    for col in DEV_FEATURE_COLS:
        if col in PT_EFFICIENCY_COLS:
            feats[col] = get_efficiency_stat(dev_row, col)
        else:
            val = dev_row.get(col, np.nan)
            feats[col] = float(val) if not pd.isna(val) else np.nan

    feats["Seed"] = float(seed) if seed is not None else np.nan
    feats["massey_rank"] = float(massey_rank) if massey_rank is not None else np.nan
    return feats


def build_team_feature_lookup(
    dev_df: pd.DataFrame,
    seeds_df: pd.DataFrame,
    massey_ranks_df: pd.DataFrame,
) -> dict:
    """
    Return {(Season, TeamID): feature_dict} for all teams with DEV data.
    """
    # Seed lookup: (Season, TeamID) → numeric seed (strip a/b suffix)
    seed_num: dict[tuple, int] = {}
    for _, row in seeds_df.iterrows():
        seed_str = str(row["Seed"])
        try:
            num = int(seed_str[1:3])   # e.g. "W01" → 1, "Y11a" → 11
        except ValueError:
            continue
        seed_num[(int(row["Season"]), int(row["TeamID"]))] = num

    # Massey lookup: (Season, TeamID) → rank
    massey_lookup: dict[tuple, float] = {
        (int(r["Season"]), int(r["TeamID"])): float(r["massey_rank"])
        for _, r in massey_ranks_df.iterrows()
    }

    lookup = {}
    for _, row in dev_df.iterrows():
        tid = row.get("TeamID")
        if pd.isna(tid):
            continue
        season = int(row["Season"])
        team_id = int(tid)
        seed = seed_num.get((season, team_id))
        mrank = massey_lookup.get((season, team_id))
        lookup[(season, team_id)] = extract_team_features(row, seed, mrank)

    return lookup


# ── Matchup feature construction ───────────────────────────────────────────────

ALL_FEAT_NAMES: list[str] | None = None   # populated on first call


def _all_feature_names() -> list[str]:
    cols = DEV_FEATURE_COLS + ["Seed", "massey_rank"]
    names = []
    for c in cols:
        names += [f"t1_{c}", f"t2_{c}", f"diff_{c}"]
    names.append("round")
    return names


def matchup_features(
    t1_feats: dict,
    t2_feats: dict,
    round_num: int,
) -> np.ndarray:
    """
    Build a single feature vector for (team1, team2, round).
    Includes individual values for each team AND their differences.
    Missing values are imputed with 0 for differentials.
    """
    global ALL_FEAT_NAMES
    cols = DEV_FEATURE_COLS + ["Seed", "massey_rank"]
    row = []
    for c in cols:
        v1 = t1_feats.get(c, np.nan)
        v2 = t2_feats.get(c, np.nan)
        v1 = 0.0 if pd.isna(v1) else float(v1)
        v2 = 0.0 if pd.isna(v2) else float(v2)
        row += [v1, v2, v1 - v2]
    row.append(float(round_num))
    if ALL_FEAT_NAMES is None:
        ALL_FEAT_NAMES = _all_feature_names()
    return np.array(row, dtype=np.float32)


def get_feature_names() -> list[str]:
    if ALL_FEAT_NAMES is None:
        _all_feature_names()
    return _all_feature_names()


# ── Training data construction ─────────────────────────────────────────────────

def build_training_data(
    tourney_results_df: pd.DataFrame,
    feature_lookup: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build X, y arrays from historical tournament results.

    For each game we create two rows (symmetric):
      - row A: winner as team1, loser as team2 → label 1
      - row B: loser as team1, winner as team2 → label 0

    This gives the RF an unbiased, balanced view.
    Filters to TRAIN_START_SEASON onward and rounds 1–6 (no play-in).
    """
    X_rows, y_rows = [], []

    for _, game in tourney_results_df.iterrows():
        season = int(game["Season"])
        if season < TRAIN_START_SEASON:
            continue
        day = int(game["DayNum"])
        round_num = DAYNUM_TO_ROUND.get(day, 1)
        if round_num == 0:
            continue   # skip play-in games

        w_id = int(game["WTeamID"])
        l_id = int(game["LTeamID"])

        w_feats = feature_lookup.get((season, w_id))
        l_feats = feature_lookup.get((season, l_id))

        if w_feats is None or l_feats is None:
            continue

        # Winner as team1
        X_rows.append(matchup_features(w_feats, l_feats, round_num))
        y_rows.append(1)

        # Loser as team1 (mirror)
        X_rows.append(matchup_features(l_feats, w_feats, round_num))
        y_rows.append(0)

    X = np.vstack(X_rows)
    y = np.array(y_rows, dtype=np.int8)
    print(f"Training data: {len(y)} rows ({y.sum()} wins / {(1-y).sum()} losses)")
    return X, y
