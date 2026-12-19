"""Evaluation helpers: temporal split, within-month AUC, block bootstrap, feature helpers."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config


# --------------------------------------------------------------------------
# Sample
# --------------------------------------------------------------------------
def load_model_sample(path=None):
    """Load the final feature panel and keep the common modelling sample."""
    df = pd.read_parquet(path or config.FEATURES_PATH)
    df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL])
    return df


def temporal_split(sample):
    """Split a sample into training, validation and test periods (with embargoes).

    Returns three DataFrames sorted by date and security.
    """
    d = sample[config.DATE_COL]
    order = [config.DATE_COL, config.ID_COL]
    train = sample.loc[d <= config.TRAIN_END].sort_values(order)
    val = sample.loc[(d >= config.VAL_START) & (d <= config.VAL_END)].sort_values(order)
    test = sample.loc[d >= config.TEST_START].sort_values(order)

    # Chronological order and six-month embargo
    emb = pd.DateOffset(months=config.EMBARGO_MONTHS)
    assert train[config.DATE_COL].max() + emb < val[config.DATE_COL].min()
    assert val[config.DATE_COL].max() + emb < test[config.DATE_COL].min()
    return train, val, test


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def monthly_auc(y, p, dates):
    """AUC computed within each formation month.

    Returns a Series indexed by month. Months with a single class are dropped.
    Averaging this Series judges a model on ranking firms within each month,
    not on timing the market across months.
    """
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "d": np.asarray(dates)})
    out = {}
    for month, g in d.groupby("d"):
        if g["y"].nunique() == 2:
            out[month] = roc_auc_score(g["y"], g["p"])
    s = pd.Series(out, dtype=float)
    s.index = pd.to_datetime(s.index)
    s.index.name = "month"
    return s.sort_index()


def block_bootstrap_ci(x, block=None, n=None, seed=None, level=0.95):
    """Mean of a monthly series and its moving-block bootstrap confidence interval.

    Blocks of consecutive months preserve the serial dependence created by
    overlapping six-month targets.
    """
    block = block or config.BOOTSTRAP_BLOCK
    n = n or config.BOOTSTRAP_REPS
    seed = config.RANDOM_STATE if seed is None else seed
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    T = len(x)
    means = np.empty(n)
    for b in range(n):
        idx = []
        while len(idx) < T:
            s = rng.integers(0, T - block + 1)
            idx.extend(range(s, s + block))
        means[b] = x[idx[:T]].mean()
    alpha = (1 - level) / 2
    lo, hi = np.percentile(means, [100 * alpha, 100 * (1 - alpha)])
    return x.mean(), lo, hi


def compare_series(a, b, name):
    """Bootstrap test of the mean difference between two monthly series."""
    delta = (a - b).dropna()
    mean, lo, hi = block_bootstrap_ci(delta)
    return {"Comparison": name, "Delta_AUC": mean, "CI_low": lo, "CI_high": hi,
            "Significant": not (lo <= 0 <= hi), "Months": len(delta)}


# --------------------------------------------------------------------------
# Feature helpers
# --------------------------------------------------------------------------
def add_market_ranks(df):
    """Cross-sectional percentile ranks of the market features, within each month."""
    out = df.copy()
    for col in config.MARKET_FEATURES:
        out[f"rank_{col}"] = out.groupby(config.DATE_COL)[col].rank(pct=True)
    return out


def add_nonlinear_terms(df):
    """Terms suggested by the PDPs: hump in sales growth, loss and negative-cash thresholds."""
    out = df.copy()
    out["rank_growth_sq"] = (out["rank_sales_growth_yoy"] - 0.5) ** 2
    out["loss_dummy"] = (out["profitability"] < 0).astype(int)
    out["neg_cash_dummy"] = (out["cash_generation"] < 0).astype(int)
    return out


def monthly_terciles(df, col, labels):
    """Assign each observation to a 30/40/30 group of `col` within its month."""
    rank = df.groupby(config.DATE_COL)[col].rank(pct=True)
    return pd.cut(rank, bins=config.TERCILE_BINS, labels=labels, include_lowest=True)
