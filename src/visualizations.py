"""
visualizations.py
All charts + bracket text / CSV output.
"""

from __future__ import annotations
import textwrap
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

from src.config import ROUND_NAMES, FIGS_DIR, OUTPUT_DIR


# ── Helpers ─────────────────────────────────────────────────────────────────────

def _save(fig, fname: str, tight: bool = True):
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGS_DIR / fname
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ── 1. Feature importance ───────────────────────────────────────────────────────

def plot_feature_importance(importance_dict: dict, top_n: int = 30, fname: str = "feature_importance.png"):
    """
    Bar chart of the top-N most important features from the Random Forest.
    Colour-codes by feature category (efficiency / shooting / coaching / other).
    """
    items = list(importance_dict.items())[:top_n]
    names, vals = zip(*items)

    # Categorise
    def _cat(n):
        if any(k in n for k in ["AdjOE", "AdjDE", "AdjEM", "massey"]):
            return "Efficiency"
        if any(k in n for k in ["FG", "eFG", "FT", "3pt", "Stl", "OR", "TO"]):
            return "Shooting / Ball-handling"
        if any(k in n for k in ["Coaching", "Experience"]):
            return "Coaching / Experience"
        if "Seed" in n:
            return "Seeding"
        if "round" in n:
            return "Round"
        return "Other"

    _palette_colors = ["#355070","#6d597a","#b56576","#e56b6f","#e88c7d","#eaac8b"]
    # Assign colors in the order each category first appears (top → bottom in chart)
    cats_in_order: list[str] = []
    for n in names:
        c = _cat(n)
        if c not in cats_in_order:
            cats_in_order.append(c)
    palette = {cat: _palette_colors[i] for i, cat in enumerate(cats_in_order)}
    colors = [palette[_cat(n)] for n in names]
    legend_handles = [mpatches.Patch(color=palette[cat], label=cat) for cat in cats_in_order]

    fig, ax = plt.subplots(figsize=(10, 9))
    y_pos = range(len(names))
    ax.barh(y_pos, vals, color=colors, alpha=0.9, edgecolor=colors, linewidth=3.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([n.replace("diff_", "Δ ").replace("t1_", "").replace("t2_", "") for n in names],
                       fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Feature Importance")
    ax.set_title("Random Forest – Top Feature Importances", fontsize=13, fontweight="bold")
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, fname)


# ── 2. Win-probability heatmap across the bracket ──────────────────────────────

def plot_win_probability_heatmap(simulation, fname: str = "win_prob_heatmap.png"):
    """
    Heatmap where rows = games sorted by round, columns = region.
    Cell colour represents team1 win probability; annotation shows match-up.
    """
    regions = ["East", "South", "Midwest", "West"]
    rounds = [1, 2, 3, 4, 5, 6]

    data_dict: dict[tuple, float] = {}
    label_dict: dict[tuple, str] = {}

    for g in simulation.games:
        if g.round_num == 0:
            continue
        key = (g.round_num, g.region if g.region in regions else "Final Four")
        prob = g.team1_prob
        label = f"{g.team1_name[:9]} vs\n{g.team2_name[:9]}\n{prob:.0%}"
        # For Final Four / Championship, there's no single region
        data_dict[key] = prob
        label_dict[key] = label

    # Build matrix
    col_labels = regions + ["Final Four", "Championship"]
    row_labels = [ROUND_NAMES[r] for r in rounds]
    mat = np.full((len(rounds), len(col_labels)), np.nan)
    ann = np.full((len(rounds), len(col_labels)), "", dtype=object)

    for g in simulation.games:
        if g.round_num == 0:
            continue
        ri = rounds.index(g.round_num)
        reg = g.region if g.region in regions else None
        if g.round_num == 5:
            ci = col_labels.index("Final Four")
        elif g.round_num == 6:
            ci = col_labels.index("Championship")
        elif reg in col_labels:
            ci = col_labels.index(reg)
        else:
            continue
        mat[ri, ci] = g.team1_prob
        short = f"{g.team1_name[:7]}\nvs {g.team2_name[:7]}\n{g.team1_prob:.0%}"
        ann[ri, ci] = short

    fig, ax = plt.subplots(figsize=(14, 8))
    mask = np.isnan(mat)
    sns.heatmap(
        mat, ax=ax,
        mask=mask,
        vmin=0, vmax=1,
        cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "custom", ["#0a0d1f", "#0181cb", "#30babb", "#5ee28f", "#ffd166", "#f36f3f"]
        ),
        linewidths=0.5, linecolor="white",
        annot=ann, fmt="", annot_kws={"size": 6.5},
        cbar_kws={"label": "P(Team 1 wins)", "shrink": 0.7},
    )
    ax.set_xticklabels(col_labels, rotation=20, ha="right", fontsize=9)
    ax.set_yticklabels(row_labels, rotation=0, fontsize=9)
    ax.set_title(
        f"Win-Probability Heatmap – {simulation.run_name}",
        fontsize=13, fontweight="bold", pad=12,
    )
    _save(fig, fname)


# ── 3. Florida path to championship ────────────────────────────────────────────

def plot_florida_path(simulation, florida_id: int, fname: str = "florida_path.png"):
    """
    Horizontal bar chart showing Florida's modelled win probability in each round,
    with cumulative championship probability.
    """
    rounds, probs, opponents = [], [], []
    cumulative_prob = 1.0
    cum_probs = []

    for rn in range(1, 7):
        for g in simulation.games:
            if g.round_num != rn:
                continue
            if g.team1_id == florida_id or g.team2_id == florida_id:
                if g.team1_id == florida_id:
                    p = g.team1_prob
                    opp = g.team2_name
                else:
                    p = 1.0 - g.team1_prob
                    opp = g.team1_name
                rounds.append(ROUND_NAMES[rn])
                probs.append(p)
                opponents.append(opp)
                cumulative_prob *= p
                cum_probs.append(cumulative_prob)
                break

    if not rounds:
        print("Florida not found in simulation – skipping path chart.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#0033A0" if p >= 0.5 else "#FA4616" for p in probs]
    bars = ax1.barh(rounds, probs, color=colors, edgecolor="white")
    ax1.axvline(0.5, color="grey", linestyle="--", linewidth=1)
    for bar, opp, p in zip(bars, opponents, probs):
        ax1.text(
            max(p + 0.01, 0.03), bar.get_y() + bar.get_height() / 2,
            f"vs {opp[:12]}  {p:.1%}", va="center", fontsize=8,
        )
    ax1.set_xlim(0, 1.15)
    ax1.set_xlabel("Win Probability")
    ax1.set_title("Florida Win Probability by Round", fontweight="bold")
    ax1.spines[["top", "right"]].set_visible(False)

    # Cumulative championship probability
    ax2.plot(rounds, [p * 100 for p in cum_probs], marker="o", color="#0033A0",
             linewidth=2.5, markersize=8)
    ax2.fill_between(range(len(rounds)), [p * 100 for p in cum_probs],
                     alpha=0.15, color="#0033A0")
    ax2.set_xticks(range(len(rounds)))
    ax2.set_xticklabels(rounds, rotation=25, ha="right", fontsize=8)
    ax2.set_ylabel("Cumulative P(Championship) %")
    ax2.set_ylim(0, 110)
    for i, (rnd, cp) in enumerate(zip(rounds, cum_probs)):
        ax2.annotate(f"{cp:.1%}", (i, cp * 100 + 3), ha="center", fontsize=8)
    ax2.set_title("Florida Cumulative Championship Probability", fontweight="bold")
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Florida Gators – Path to the Championship", fontsize=14, fontweight="bold")
    _save(fig, fname)


# ── 4. Regional upset analysis ─────────────────────────────────────────────────

def plot_upset_analysis(
    simulation,
    upset_picks,
    fname: str = "upset_analysis.png",
):
    """
    Scatter plot of seed differential vs model win probability for every R1/R2
    game.  Highlights the chosen upset picks.
    """
    rows = []
    for g in simulation.games:
        if g.round_num not in [1, 2]:
            continue
        seed_diff = abs(g.team1_seed - g.team2_seed)
        # probability for the lower-seeded (underdog) team
        if g.team1_seed > g.team2_seed:
            und_prob = g.team1_prob
            und_name = g.team1_name
            fav_name = g.team2_name
            und_seed = g.team1_seed
            fav_seed = g.team2_seed
        else:
            und_prob = 1.0 - g.team1_prob
            und_name = g.team2_name
            fav_name = g.team1_name
            und_seed = g.team2_seed
            fav_seed = g.team1_seed
        rows.append({
            "region": g.region,
            "round": ROUND_NAMES.get(g.round_num, ""),
            "seed_diff": seed_diff,
            "und_prob": und_prob,
            "label": f"({und_seed}) {und_name}\nvs ({fav_seed}) {fav_name}",
            "slot": g.slot,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return

    chosen_slots = {p.slot for p in upset_picks} if upset_picks else set()

    palette = {"East": "#f36f3f", "South": "#ffd166", "Midwest": "#5ee28f", "West": "#30babb"}
    fig, ax = plt.subplots(figsize=(11, 7))

    for region, grp in df.groupby("region"):
        color = palette.get(region, "#888")
        is_pick = grp["slot"].isin(chosen_slots)
        ax.scatter(grp[~is_pick]["seed_diff"], grp[~is_pick]["und_prob"] * 100,
                   c=color, alpha=0.55, s=60, label=region)
        ax.scatter(grp[is_pick]["seed_diff"], grp[is_pick]["und_prob"] * 100,
                   c=color, edgecolors="black", linewidths=1.5, s=130,
                   marker="*", zorder=5)

    # Annotate chosen upsets
    if upset_picks:
        ann_df = df[df["slot"].isin(chosen_slots)]
        for _, row in ann_df.iterrows():
            ax.annotate(
                row["label"].split("\n")[0],
                (row["seed_diff"], row["und_prob"] * 100),
                textcoords="offset points", xytext=(6, 3),
                fontsize=7, color="black",
            )

    ax.axhline(50, color="grey", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_xlabel("Seed Differential (underdog_seed − favorite_seed)", fontsize=10)
    ax.set_ylabel("Model Win Probability for Underdog (%)", fontsize=10)
    ax.set_title(
        f"Upset Landscape – {simulation.run_name}\n"
        "★ = selected upset picks",
        fontsize=12, fontweight="bold",
    )
    handles, labels = ax.get_legend_handles_labels()
    # Deduplicate
    seen = {}
    for h, l in zip(handles, labels):
        seen.setdefault(l, h)
    ax.legend(seen.values(), seen.keys(), title="Region", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, fname)


# ── 5. Text bracket output ─────────────────────────────────────────────────────

def save_bracket_text(simulation, fname: str = "bracket.txt"):
    """Write a readable bracket text file."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / fname
    lines = [
        f"2026 NCAA Men's Basketball Tournament Bracket",
        f"Simulation: {simulation.run_name}",
        f"Champion: {simulation.champion}",
        "=" * 70,
    ]
    for rn in range(0, 7):
        games = simulation.games_by_round(rn)
        if not games:
            continue
        lines.append(f"\n{ROUND_NAMES.get(rn, f'Round {rn}').upper()}")
        lines.append("-" * 50)
        for g in games:
            marker = " ← UPSET" if g.upset else ""
            winner_marker = "✓ " if g.winner_id == g.team1_id else "  "
            loser_marker  = "✓ " if g.winner_id == g.team2_id else "  "
            lines.append(
                f"  {winner_marker}({g.team1_seed:2d}) {g.team1_name:<20s}  {g.team1_prob:.1%}"
                f"  vs"
            )
            lines.append(
                f"  {loser_marker}({g.team2_seed:2d}) {g.team2_name:<20s}  {1-g.team1_prob:.1%}"
                f"  →  WINNER: {g.winner_name}{marker}"
            )
            lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved → {path}")


def save_bracket_csv(simulation, fname: str = "bracket.csv"):
    """Write a CSV with all game results."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / fname
    rows = []
    for g in simulation.games:
        rows.append({
            "run": simulation.run_name,
            "slot": g.slot,
            "round_num": g.round_num,
            "round_name": ROUND_NAMES.get(g.round_num, ""),
            "region": g.region,
            "team1_id": g.team1_id,
            "team1_name": g.team1_name,
            "team1_seed": g.team1_seed,
            "team1_win_prob": round(g.team1_prob, 4),
            "team2_id": g.team2_id,
            "team2_name": g.team2_name,
            "team2_seed": g.team2_seed,
            "team2_win_prob": round(1 - g.team1_prob, 4),
            "winner_id": g.winner_id,
            "winner_name": g.winner_name,
            "winner_seed": g.winner_seed,
            "upset": g.upset,
        })
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  Saved → {path}")
