"""
data_loader.py
Load all raw data files and build the team-ID mapping needed to join
the DEV feature file against the tournament results / seed files.
"""

import pandas as pd
import numpy as np
from difflib import get_close_matches

from src.config import DATA_DIR, CURRENT_SEASON


# ── Raw file loading ────────────────────────────────────────────────────────────

def load_raw_data() -> dict:
    """Return a dict of all raw DataFrames."""
    files = {
        "teams":           "MTeams.csv",
        "seasons":         "MSeasons.csv",
        "seeds":           "MNCAATourneySeeds.csv",
        "tourney_results": "MNCAATourneyCompactResults.csv",
        "tourney_slots":   "MNCAATourneySlots.csv",
        "spellings":       "MTeamSpellings.csv",
        "massey":          "MMasseyOrdinals.csv",
        "dev":             "DEV_MarchMadness.csv",
    }
    data = {}
    for key, fname in files.items():
        data[key] = pd.read_csv(DATA_DIR / fname)
    print("Raw data loaded.")
    return data


# ── Region letter mapping ───────────────────────────────────────────────────────

def build_region_letter_map(seasons_df: pd.DataFrame) -> dict:
    """Return {season: {region_name: letter}} from MSeasons."""
    rmap = {}
    for _, row in seasons_df.iterrows():
        season = int(row["Season"])
        rmap[season] = {
            row["RegionW"]: "W",
            row["RegionX"]: "X",
            row["RegionY"]: "Y",
            row["RegionZ"]: "Z",
        }
    return rmap


# ── Name → TeamID mapping ──────────────────────────────────────────────────────

def build_name_to_id(teams_df: pd.DataFrame, spellings_df: pd.DataFrame) -> dict:
    """Build a comprehensive {lowercase_name: TeamID} lookup."""
    mapping = {}
    for _, row in teams_df.iterrows():
        mapping[row["TeamName"].lower().strip()] = int(row["TeamID"])
    for _, row in spellings_df.iterrows():
        mapping[str(row["TeamNameSpelling"]).lower().strip()] = int(row["TeamID"])
    return mapping


def fuzzy_find_team_id(name: str, name_to_id: dict) -> int | None:
    """Try exact then fuzzy lookup; return TeamID or None."""
    if not name or pd.isna(name):
        return None
    key = str(name).lower().strip()
    if key in name_to_id:
        return name_to_id[key]
    matches = get_close_matches(key, name_to_id.keys(), n=1, cutoff=0.82)
    if matches:
        return name_to_id[matches[0]]
    return None


# ── DEV → TeamID ───────────────────────────────────────────────────────────────

def add_team_ids_to_dev(
    dev_df: pd.DataFrame,
    seasons_df: pd.DataFrame,
    seeds_df: pd.DataFrame,
    teams_df: pd.DataFrame,
    spellings_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Attach a TeamID column to the DEV dataframe.

    Strategy:
      1. For teams with unique (Season, Region, Seed): seed-based matching via
         MNCAATourneySeeds (most reliable).
      2. For play-in duplicates: name-based matching via MTeamSpellings / MTeams.
      3. Non-tournament rows: name-based matching only.
    """
    region_letter_map = build_region_letter_map(seasons_df)
    name_to_id = build_name_to_id(teams_df, spellings_df)

    # (Season, SeedCode) → TeamID
    seeds_lookup: dict[tuple, int] = {}
    for _, row in seeds_df.iterrows():
        seeds_lookup[(int(row["Season"]), str(row["Seed"]))] = int(row["TeamID"])

    # Flag play-in rows (duplicate Seed/Region/Season in DEV)
    tourney_mask = dev_df["Post-Season Tournament"] == "March Madness"
    dup_keys = (
        dev_df[tourney_mask]
        .groupby(["Season", "Region", "Seed"])
        .size()
        .reset_index(name="cnt")
    )
    playin_keys = set(
        zip(dup_keys[dup_keys["cnt"] > 1]["Season"],
            dup_keys[dup_keys["cnt"] > 1]["Region"],
            dup_keys[dup_keys["cnt"] > 1]["Seed"])
    )

    def _get_id(row):
        season = int(row["Season"])
        seed = row.get("Seed")
        region = row.get("Region")
        is_playin = (
            not pd.isna(seed) and not pd.isna(region)
            and (season, region, seed) in playin_keys
        )

        # Seed-based for non-play-in tournament teams
        if (
            not is_playin
            and not pd.isna(seed)
            and not pd.isna(region)
            and season in region_letter_map
        ):
            letter = region_letter_map[season].get(region)
            if letter:
                code = f"{letter}{int(seed):02d}"
                if (season, code) in seeds_lookup:
                    return seeds_lookup[(season, code)]

        # Name-based fallback (always used for play-ins)
        for col in ["Mapped ESPN Team Name", "Full Team Name"]:
            tid = fuzzy_find_team_id(row.get(col), name_to_id)
            if tid:
                return tid

        return np.nan

    dev_out = dev_df.copy()
    dev_out["TeamID"] = dev_out.apply(_get_id, axis=1)

    matched = dev_out["TeamID"].notna().sum()
    total = len(dev_out)
    print(f"DEV TeamID match: {matched}/{total} ({100*matched/total:.1f}%)")
    return dev_out


# ── Pre-tournament stat helper ─────────────────────────────────────────────────

def get_efficiency_stat(row: pd.Series, col: str) -> float:
    """
    Return the Pre-Tournament version of an efficiency stat when it exists,
    otherwise fall back to the regular-season value.
    """
    pt_col = f"Pre-Tournament.{col}"
    if pt_col in row.index:
        val = row[pt_col]
        if not pd.isna(val):
            return float(val)
    return float(row.get(col, np.nan))


# ── Massey ranking helper ──────────────────────────────────────────────────────

def build_massey_ranks(massey_df: pd.DataFrame, preferred_systems: list[str]) -> pd.DataFrame:
    """
    Return a DataFrame with columns [Season, TeamID, massey_rank] using the
    last pre-tournament ranking (RankingDayNum == 133).
    Falls back to the maximum available RankingDayNum per season if 133 is absent.
    """
    # Use RankingDayNum == 133 (last pre-tourney); for seasons where that's
    # missing, use the closest available day <= 133.
    pre = massey_df[massey_df["RankingDayNum"] <= 133].copy()

    # Keep only preferred systems when available
    available = set(pre["SystemName"].unique())
    systems = [s for s in preferred_systems if s in available]
    if not systems:
        systems = list(available)[:5]  # fallback: any 5

    pre = pre[pre["SystemName"].isin(systems)]

    # For each season/team, take the latest available ranking day
    pre["max_day"] = pre.groupby(["Season", "TeamID"])["RankingDayNum"].transform("max")
    pre = pre[pre["RankingDayNum"] == pre["max_day"]]

    # Average rank across systems
    ranks = (
        pre.groupby(["Season", "TeamID"])["OrdinalRank"]
        .mean()
        .reset_index()
        .rename(columns={"OrdinalRank": "massey_rank"})
    )
    return ranks
