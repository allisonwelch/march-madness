from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_DIR = ROOT_DIR / "output"
FIGS_DIR = ROOT_DIR / "figs"

# ── Model ──────────────────────────────────────────────────────────────────────
RF_PARAMS = {
    "n_estimators": 500,
    "max_depth": 8,
    "min_samples_split": 8,
    "min_samples_leaf": 4,
    "random_state": 42,
    "n_jobs": -1,
}

TRAIN_START_SEASON = 2008   # DEV data quality is solid from 2008 onward
CURRENT_SEASON = 2026

# ── Features ───────────────────────────────────────────────────────────────────
# Per-team features pulled from DEV file.
# Pre-Tournament variants of the efficiency stats are used when available.
DEV_FEATURE_COLS = [
    "AdjOE",          # adjusted offensive efficiency
    "AdjDE",          # adjusted defensive efficiency
    "AdjEM",          # efficiency margin
    "AdjTempo",       # adjusted tempo
    "eFGPct",         # effective FG%
    "TOPct",          # turnover rate (lower is better for offense)
    "ORPct",          # offensive rebound rate
    "FTRate",         # free throw rate
    "Off2PtFG",       # 2-pt FG% (offense)
    "Off3PtFG",       # 3-pt FG% (offense)
    "DefFT",          # defensive FT rate allowed
    "Def2PtFG",       # 2-pt FG% allowed
    "Def3PtFG",       # 3-pt FG% allowed
    "FG3Rate",        # 3-pt attempt rate
    "OppFG3Rate",     # opponent 3-pt attempt rate
    "ARate",          # assist rate
    "StlRate",        # steal rate
    "Experience",     # roster experience
    "EffectiveHeight",
    "Active Coaching Length Index",  # coach tenure (0=new, higher=more experienced)
]

# Pre-tournament variants exist for these columns only
PT_EFFICIENCY_COLS = ["AdjOE", "AdjDE", "AdjEM", "AdjTempo"]

# Massey systems to use (in priority order); averaged if multiple present
MASSEY_SYSTEMS = ["POM", "NET", "SAG", "KPK", "MAS"]

# ── Bracket / Tournament ───────────────────────────────────────────────────────
ROUND_NAMES = {
    0: "Play-In",
    1: "Round of 64",
    2: "Round of 32",
    3: "Sweet 16",
    4: "Elite 8",
    5: "Final Four",
    6: "Championship",
}

# DayNum ranges by round
DAYNUM_TO_ROUND = {
    134: 0, 135: 0,
    136: 1, 137: 1,
    138: 2, 139: 2,
    143: 3, 144: 3,
    145: 4, 146: 4,
    152: 5,
    154: 6,
}

# ── Upset strategy ─────────────────────────────────────────────────────────────
UPSETS_PER_REGION = 2
UPSET_ELIGIBLE_ROUNDS = [1, 2]   # Only Rounds 1 and 2 of main bracket
MIN_UPSET_SEED_DIFF = 3           # e.g., 12-seed beats 5-seed qualifies

# ── Constrained run ────────────────────────────────────────────────────────────
FORCED_CHAMPION = "Florida"
