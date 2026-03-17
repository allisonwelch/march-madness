"""
simulator.py
Simulate the 2026 NCAA Men's Basketball Tournament bracket.

The MNCAATourneySlots file drives the bracket structure: each slot references
either a seed (Round 1) or a previous slot (Rounds 2–6).  We process slots in
order and store {slot_name: winning_TeamID} as we go.
"""

from __future__ import annotations
import re
import pandas as pd
import numpy as np
from dataclasses import dataclass, field

from src.config import FORCED_CHAMPION, ROUND_NAMES
from src.model import predict_win_prob


# ── Data structures ─────────────────────────────────────────────────────────────

@dataclass
class GameResult:
    slot: str
    round_num: int
    region: str
    team1_id: int
    team2_id: int
    team1_name: str
    team2_name: str
    team1_seed: int
    team2_seed: int
    team1_prob: float      # P(team1 wins)
    winner_id: int
    winner_name: str
    winner_seed: int
    upset: bool = False    # True when lower seed (higher number) wins


@dataclass
class BracketSimulation:
    run_name: str
    games: list[GameResult] = field(default_factory=list)
    champion: str = ""
    champion_id: int = -1
    upset_games: list[GameResult] = field(default_factory=list)

    def games_by_round(self, round_num: int) -> list[GameResult]:
        return [g for g in self.games if g.round_num == round_num]

    def summary(self):
        print(f"\n{'='*60}")
        print(f"Simulation: {self.run_name}")
        print(f"Champion: {self.champion}")
        for rn, rname in ROUND_NAMES.items():
            games = self.games_by_round(rn)
            if not games:
                continue
            upsets = [g for g in games if g.upset]
            print(f"  {rname} ({len(games)} games, {len(upsets)} upsets)")
        print(f"{'='*60}\n")


# ── Slot parsing helpers ────────────────────────────────────────────────────────

def _slot_to_round(slot: str) -> int:
    """Extract round number from slot name (e.g. 'R3W1' → 3, 'W16' → 0)."""
    m = re.match(r"R(\d)", slot)
    if m:
        return int(m.group(1))
    return 0  # play-in


def _slot_to_region(slot: str) -> str:
    """Extract region letter from slot name."""
    # R1W1 → W,  W16 → W,  R5WX → W (Final Four)
    m = re.search(r"[WXYZ]", slot)
    return m.group(0) if m else "?"


# ── Core simulator ─────────────────────────────────────────────────────────────

class BracketSimulator:
    """
    Drives the tournament slot-by-slot using MNCAATourneySlots.
    """

    def __init__(
        self,
        slots_df: pd.DataFrame,
        seeds_df: pd.DataFrame,
        team_info: dict,          # {TeamID: {name, seed, region}}
        feature_lookup: dict,     # {(season, TeamID): feature_dict}
        model,
        season: int = 2026,
    ):
        self.season = season
        self.model = model
        self.feature_lookup = feature_lookup
        self.team_info = team_info

        # Build seed-code → TeamID map for this season
        self.seed_to_team: dict[str, int] = {
            str(row["Seed"]): int(row["TeamID"])
            for _, row in seeds_df[seeds_df["Season"] == season].iterrows()
        }

        # For R5/R6 slots, seeds reference regions so we need letter pairs
        # Filter to this season's slots
        self.slots = slots_df[slots_df["Season"] == season].copy()
        # Sort: play-in (R0 / no R prefix) first, then R1..R6
        def _sort_key(slot):
            m = re.match(r"R(\d)", slot)
            return int(m.group(1)) if m else 0
        self.slots = self.slots.sort_values(
            "Slot", key=lambda s: s.map(_sort_key)
        ).reset_index(drop=True)

    def _resolve_seed(self, seed_code: str, slot_winners: dict) -> int | None:
        """
        Resolve a StrongSeed / WeakSeed to a TeamID.
        Priority order:
          1. slot_winners  – covers play-in winner slots (e.g. 'X16', 'Y11')
                             AND previous-round slots (e.g. 'R1W1').
          2. seed_to_team  – covers direct seed codes ('W01', 'Z16a', etc.).
        This ordering is critical: 'W01' and 'W16' are both 3-char strings
        starting with a region letter, but only 'W16' (a play-in slot) will
        ever appear in slot_winners after its game is played.
        """
        # Check previous-game winners first (play-in slots + round slots)
        if seed_code in slot_winners:
            return slot_winners[seed_code]
        # Direct seed reference (with or without a/b suffix)
        if seed_code in self.seed_to_team:
            return self.seed_to_team[seed_code]
        base = seed_code[:3]
        if base in self.seed_to_team:
            return self.seed_to_team[base]
        return None

    def _play_game(
        self,
        slot: str,
        t1_id: int,
        t2_id: int,
        round_num: int,
        forced_winner_id: int | None = None,
        upset_overrides: dict | None = None,
    ) -> GameResult:
        """Simulate a single game; return GameResult."""
        info1 = self.team_info.get(t1_id, {"name": str(t1_id), "seed": 99, "region": "?"})
        info2 = self.team_info.get(t2_id, {"name": str(t2_id), "seed": 99, "region": "?"})
        region = info1.get("region", "?")

        f1 = self.feature_lookup.get((self.season, t1_id), {})
        f2 = self.feature_lookup.get((self.season, t2_id), {})
        prob_t1 = predict_win_prob(self.model, f1, f2, round_num)

        # Determine winner
        if forced_winner_id == t1_id:
            winner_id = t1_id
        elif forced_winner_id == t2_id:
            winner_id = t2_id
        elif upset_overrides and slot in upset_overrides:
            winner_id = upset_overrides[slot]
        else:
            winner_id = t1_id if prob_t1 >= 0.5 else t2_id

        winner_info = self.team_info.get(winner_id, {"name": str(winner_id), "seed": 99})
        s1 = info1.get("seed", 99)
        s2 = info2.get("seed", 99)
        upset = (winner_id == t1_id and s1 > s2) or (winner_id == t2_id and s2 > s1)

        return GameResult(
            slot=slot,
            round_num=round_num,
            region=region,
            team1_id=t1_id,
            team2_id=t2_id,
            team1_name=info1["name"],
            team2_name=info2["name"],
            team1_seed=s1,
            team2_seed=s2,
            team1_prob=prob_t1,
            winner_id=winner_id,
            winner_name=winner_info["name"],
            winner_seed=winner_info.get("seed", 99),
            upset=upset,
        )

    def simulate(
        self,
        run_name: str = "Unconstrained",
        forced_champion_id: int | None = None,
        upset_overrides: dict | None = None,   # {slot: TeamID} to force
    ) -> BracketSimulation:
        """
        Run the full bracket simulation.

        forced_champion_id:  if set, this team is always chosen when they appear
                             as a participant (implements the Florida constraint).
        upset_overrides:     {slot_name: underdog_TeamID} forces that team to win
                             that specific slot (applies in rounds 1–2 only).
        """
        result = BracketSimulation(run_name=run_name)
        slot_winners: dict[str, int] = {}

        for _, slot_row in self.slots.iterrows():
            slot = str(slot_row["Slot"])
            strong_seed = str(slot_row["StrongSeed"])
            weak_seed = str(slot_row["WeakSeed"])

            t1_id = self._resolve_seed(strong_seed, slot_winners)
            t2_id = self._resolve_seed(weak_seed, slot_winners)

            if t1_id is None or t2_id is None:
                # Can't resolve – skip (shouldn't happen with complete data)
                continue

            round_num = _slot_to_round(slot)

            # Determine if this game has a forced winner
            forced = None
            if forced_champion_id is not None:
                if t1_id == forced_champion_id or t2_id == forced_champion_id:
                    forced = forced_champion_id

            game = self._play_game(
                slot, t1_id, t2_id, round_num,
                forced_winner_id=forced,
                upset_overrides=upset_overrides,
            )
            result.games.append(game)
            slot_winners[slot] = game.winner_id

        # Champion is the winner of the championship slot (R6CH)
        champ_id = slot_winners.get("R6CH")
        if champ_id is None:
            # Fallback: last game played
            champ_id = result.games[-1].winner_id if result.games else -1
        result.champion_id = champ_id
        result.champion = self.team_info.get(champ_id, {}).get("name", str(champ_id))
        result.upset_games = [g for g in result.games if g.upset]

        result.summary()
        return result


# ── Build team_info from DEV + seeds ──────────────────────────────────────────

def build_team_info(
    dev_df: pd.DataFrame,
    seeds_df: pd.DataFrame,
    season: int,
    teams_df: pd.DataFrame | None = None,
) -> dict:
    """
    Return {TeamID: {name, seed, region}} for the given season.
    """
    # Seed num + region letter → name mapping from seeds + teams tables
    # Actually just pull from DEV since it has everything
    tourney = dev_df[
        (dev_df["Season"] == season)
        & (dev_df["Post-Season Tournament"] == "March Madness")
        & (dev_df["TeamID"].notna())
    ].copy()

    # Also handle play-in teams that may have the same seed/region in DEV
    # by keeping all rows.
    info = {}
    for _, row in tourney.iterrows():
        tid = int(row["TeamID"])
        info[tid] = {
            "name": str(row.get("Mapped ESPN Team Name") or row.get("Full Team Name", tid)),
            "seed": int(row["Seed"]) if not pd.isna(row.get("Seed")) else 99,
            "region": str(row.get("Region", "?")),
        }

    # Build TeamID → name lookup from MTeams if provided
    team_name_map: dict[int, str] = {}
    if teams_df is not None:
        for _, row in teams_df.iterrows():
            team_name_map[int(row["TeamID"])] = str(row["TeamName"])

    # Fill any seeds-only teams not in DEV (use MTeams name when available)
    season_seeds = seeds_df[seeds_df["Season"] == season]
    for _, row in season_seeds.iterrows():
        tid = int(row["TeamID"])
        if tid not in info:
            seed_str = str(row["Seed"])
            try:
                seed_num = int(seed_str[1:3])
            except ValueError:
                seed_num = 99
            name = team_name_map.get(tid, f"Team{tid}")
            info[tid] = {"name": name, "seed": seed_num, "region": "?"}

    return info
