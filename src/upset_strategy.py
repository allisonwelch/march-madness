"""
upset_strategy.py
Identify and select upsets (lower-seeded team beating a higher-seeded team)
for each region.  Picks the top N upsets per region based on a composite
upset-potential score.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field

from src.config import (
    UPSETS_PER_REGION,
    UPSET_ELIGIBLE_ROUNDS,
    MIN_UPSET_SEED_DIFF,
)
from src.model import predict_win_prob


@dataclass
class UpsetPick:
    region: str
    round_num: int
    slot: str
    underdog_id: int
    favorite_id: int
    underdog_name: str
    favorite_name: str
    underdog_seed: int
    favorite_seed: int
    model_prob: float          # model's P(underdog wins)
    upset_score: float         # composite score used for selection


def _upset_potential_score(
    underdog_feats: dict,
    favorite_feats: dict,
    model_prob: float,
) -> float:
    """
    Composite upset-potential score combining:
      - Model win probability (40 %)
      - AdjEM differential relative to seed gap (35 %)
      - Free-throw-rate advantage for underdog (10 %)
      - 3-pt shooting advantage (10 %)
      - Coach tenure advantage (5 %)
    Higher score = more upset potential.
    """
    def get(d, k, default=0.0):
        v = d.get(k, default)
        return float(v) if not pd.isna(v) else default

    # underdog has a higher seed NUMBER (e.g. 12), favorite has lower (e.g. 5)
    seed_diff = get(underdog_feats, "Seed") - get(favorite_feats, "Seed")
    if seed_diff <= 0:
        return 0.0

    adj_em_gap = get(underdog_feats, "AdjEM") - get(favorite_feats, "AdjEM")
    # Normalise: a gap of +10 is very close; a gap of -20 is a heavy underdog.
    adj_em_norm = (adj_em_gap + 20.0) / 40.0   # maps [-20, +20] → [0, 1]
    adj_em_norm = np.clip(adj_em_norm, 0.0, 1.0)

    ft_adv = np.clip(
        (get(underdog_feats, "FTRate") - get(favorite_feats, "FTRate")) / 20 + 0.5,
        0.0, 1.0,
    )
    fg3_adv = np.clip(
        (get(underdog_feats, "Off3PtFG") - get(favorite_feats, "Off3PtFG")) / 10 + 0.5,
        0.0, 1.0,
    )
    coach_adv = np.clip(
        (get(underdog_feats, "Active Coaching Length Index")
         - get(favorite_feats, "Active Coaching Length Index")) / 6 + 0.5,
        0.0, 1.0,
    )

    score = (
        0.40 * model_prob
        + 0.35 * adj_em_norm
        + 0.10 * ft_adv
        + 0.10 * fg3_adv
        + 0.05 * coach_adv
    )
    return float(score)


def select_upsets(
    bracket_games: list[dict],
    model,
    feature_lookup: dict,
    team_info: dict,   # {TeamID: {name, seed, region}}
) -> list[UpsetPick]:
    """
    Evaluate upset potential for all eligible games across all regions.
    Returns up to UPSETS_PER_REGION picks per region (only meaningful upsets
    where seed_diff >= MIN_UPSET_SEED_DIFF and model gives underdog ≥ 20% chance).
    """
    # Collect candidates per region
    candidates: dict[str, list] = {}

    for game in bracket_games:
        round_num = game["round"]
        if round_num not in UPSET_ELIGIBLE_ROUNDS:
            continue

        t1_id = game["team1_id"]
        t2_id = game["team2_id"]

        if t1_id not in team_info or t2_id not in team_info:
            continue

        t1_seed = team_info[t1_id]["seed"]
        t2_seed = team_info[t2_id]["seed"]
        region = team_info[t1_id]["region"]

        # Identify favorite and underdog
        if t1_seed < t2_seed:
            fav_id, und_id = t1_id, t2_id
        elif t2_seed < t1_seed:
            fav_id, und_id = t2_id, t1_id
        else:
            continue   # same seed (shouldn't happen in round 1)

        fav_seed = team_info[fav_id]["seed"]
        und_seed = team_info[und_id]["seed"]
        seed_diff = und_seed - fav_seed

        if seed_diff < MIN_UPSET_SEED_DIFF:
            continue

        season = 2026
        fav_feats = feature_lookup.get((season, fav_id), {})
        und_feats = feature_lookup.get((season, und_id), {})

        if not fav_feats or not und_feats:
            continue

        # Model prob that underdog wins
        prob = predict_win_prob(model, und_feats, fav_feats, round_num)

        if prob < 0.20:
            continue   # ignore games where underdog has < 20% chance

        score = _upset_potential_score(und_feats, fav_feats, prob)

        pick = UpsetPick(
            region=region,
            round_num=round_num,
            slot=game["slot"],
            underdog_id=und_id,
            favorite_id=fav_id,
            underdog_name=team_info[und_id]["name"],
            favorite_name=team_info[fav_id]["name"],
            underdog_seed=und_seed,
            favorite_seed=fav_seed,
            model_prob=prob,
            upset_score=score,
        )
        candidates.setdefault(region, []).append(pick)

    # Pick top N per region
    chosen: list[UpsetPick] = []
    for region, picks in candidates.items():
        picks_sorted = sorted(picks, key=lambda p: p.upset_score, reverse=True)
        chosen.extend(picks_sorted[:UPSETS_PER_REGION])

    # Summary
    print(f"\nUpset picks ({len(chosen)} total):")
    for p in chosen:
        print(
            f"  [{p.region}] R{p.round_num}: ({p.underdog_seed}) {p.underdog_name} "
            f"over ({p.favorite_seed}) {p.favorite_name}  "
            f"[model prob={p.model_prob:.1%}, score={p.upset_score:.3f}]"
        )
    return chosen
