"""Project-wide settings: paths, sample dates, feature sets and model settings.

Every notebook imports these values instead of redefining them, so a change made
here applies to the whole pipeline.
"""
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------
# Paths (resolved from this file, so they work from any working directory)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = RESULTS_DIR / "models"
FIGURE_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

FEATURES_PATH = PROCESSED_DIR / "monthly_features_final.parquet"
MODEL_PATH = MODEL_DIR / "final_models.joblib"

# --------------------------------------------------------------------------
# Sample dates
# --------------------------------------------------------------------------
# Raw data download window
CRSP_START, CRSP_END = "1990-01-01", "2025-12-31"
COMPUSTAT_START, COMPUSTAT_END = "1989-01-01", "2026-12-31"

# Temporal split on formation dates. The gaps between periods are six-month
# embargoes: six-month targets overlap, so the last target of one period must
# end before the first formation date of the next.
TRAIN_END = pd.Timestamp("2015-06-30")
VAL_START = pd.Timestamp("2016-01-31")
VAL_END = pd.Timestamp("2020-06-30")
TEST_START = pd.Timestamp("2021-01-31")
EMBARGO_MONTHS = 6

# --------------------------------------------------------------------------
# Target and features
# --------------------------------------------------------------------------
TARGET = "outperform_6m"
DATE_COL = "MthCalDt"
ID_COL = "PERMNO"
SAMPLE_FLAG = "common_model_sample"

MARKET_FEATURES = ["log_market_cap", "momentum_12_2", "volatility_12m", "log_turnover_3m"]
FUNDAMENTAL_FEATURES = ["sales_growth_yoy", "profitability", "cash_generation", "financial_risk"]
CONTRADICTION_FEATURES = ["gap_growth_profitability", "gap_profitability_cash",
                          "contradiction_dispersion"]

# Nested specifications on raw features
FEATURE_SETS = {
    "M1_Market": MARKET_FEATURES,
    "M2_Fundamentals": MARKET_FEATURES + FUNDAMENTAL_FEATURES,
    "M3_Contradictions": MARKET_FEATURES + FUNDAMENTAL_FEATURES + CONTRADICTION_FEATURES,
}

# Nested specifications on cross-sectional ranks (contradictions are already rank-based)
RANK_MARKET_FEATURES = [f"rank_{c}" for c in MARKET_FEATURES]
RANK_FUNDAMENTAL_FEATURES = [f"rank_{c}" for c in FUNDAMENTAL_FEATURES]
RANK_FEATURE_SETS = {
    "M1_Market": RANK_MARKET_FEATURES,
    "M2_Fundamentals": RANK_MARKET_FEATURES + RANK_FUNDAMENTAL_FEATURES,
    "M3_Contradictions": RANK_MARKET_FEATURES + RANK_FUNDAMENTAL_FEATURES + CONTRADICTION_FEATURES,
}

# Non-linear terms suggested by the partial dependence plots
NONLINEAR_TERMS = ["rank_growth_sq", "loss_dummy", "neg_cash_dummy"]

MODEL_NAMES = list(FEATURE_SETS)

# --------------------------------------------------------------------------
# Model settings (fixed a priori, not tuned)
# --------------------------------------------------------------------------
RANDOM_STATE = 42

LOGIT_PARAMS = {"max_iter": 1000, "solver": "lbfgs", "random_state": RANDOM_STATE}

BOOSTING_PARAMS = {
    "max_iter": 150,
    "learning_rate": 0.05,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 100,
    "l2_regularization": 1.0,
    "random_state": RANDOM_STATE,
}

# --------------------------------------------------------------------------
# Evaluation settings
# --------------------------------------------------------------------------
BOOTSTRAP_BLOCK = 6          # months per block (matches the target horizon)
BOOTSTRAP_REPS = 2000
TERCILE_BINS = [0, 0.30, 0.70, 1.0]

# Robustness sample
MICROCAP_QUANTILE = 0.20     # NYSE market-cap breakpoint
UTILITIES_SIC = (4900, 4999)

# Portfolios
TOP_FRACTION = 0.10
HOLDING_MONTHS = 6
# Round-trip trading cost by size tercile (stylised assumption, order of magnitude
# of effective spreads reported in the literature, e.g. Novy-Marx and Velikov, 2016)
COST_BY_SIZE = {"Small": 0.015, "Mid": 0.006, "Large": 0.002}


def ensure_dirs():
    """Create the output folders if they do not exist."""
    for d in (RAW_DIR, PROCESSED_DIR, MODEL_DIR, FIGURE_DIR, TABLE_DIR):
        d.mkdir(parents=True, exist_ok=True)
