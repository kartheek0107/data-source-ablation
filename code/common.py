"""Shared utilities for the data-source ablation experiment.

Everything that defines the experimental protocol lives here so that the pilot,
the main experiment and the simulation study use exactly the same code:
data loading, feature construction (with explicit availability times),
ablation conditions, models, forward-chaining splits, metrics and the
statistical tests (Diebold-Mariano with HAC variance and the Harvey-Leybourne-
Newbold correction, moving-block bootstrap, Holm adjustment, decision rule).
"""
from __future__ import annotations

import json
import os
import time

# one OpenMP thread per fit: the hybrid P/E-core CPU thrashes when every fit
# grabs all cores; parallelism is obtained across folds instead (joblib).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
N_JOBS = int(os.environ.get("N_JOBS", min(12, os.cpu_count() or 1)))
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "hour.csv"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

HORIZON = 24          # forecast lead time in hours (day-ahead)
HAC_LAG = 168         # Bartlett truncation lag for DM variance (one week)
BLOCK = 168           # moving-block bootstrap block length (one week)
N_BOOT = 2000
ALPHA = 0.05
SESOI = 3.0           # smallest effect size of interest, % relative RMSE reduction

WEATHER_COLS = ["weathersit", "temp", "atemp", "hum", "windspeed"]
# physical scale of the normalised UCI columns (Readme: temp/41, atemp/50, hum/100, wind/67)
WEATHER_SCALE = {"temp": 41.0, "atemp": 50.0, "hum": 100.0, "windspeed": 67.0}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_hourly() -> pd.DataFrame:
    """Load hour.csv onto a complete hourly time grid.

    The file has 17,379 rows but 2011-2012 contains 17,544 hours; the 165
    missing hours (system outages / zero-rental hours) are re-inserted with
    NaN so that a lag of k rows is always a lag of k hours.
    """
    df = pd.read_csv(DATA)
    df["ts"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    df = df.set_index("ts").sort_index()
    grid = pd.date_range(df.index.min().normalize(), "2012-12-31 23:00", freq="h")
    df = df.reindex(grid)
    df.index.name = "ts"
    # calendar fields are deterministic functions of the timestamp: rebuild them
    idx = df.index
    df["hr"] = idx.hour
    df["mnth"] = idx.month
    df["yr"] = idx.year - 2011
    df["weekday"] = (idx.dayofweek + 1) % 7          # UCI coding: 0 = Sunday
    day_hol = df.groupby(idx.normalize())["holiday"].transform(lambda s: s.ffill().bfill())
    df["holiday"] = day_hol.fillna(0).astype(int)
    df["workingday"] = ((df["weekday"].between(1, 5)) & (df["holiday"] == 0)).astype(int)
    df["observed"] = df["cnt"].notna()
    return df


def build_features(df: pd.DataFrame, h: int = HORIZON) -> pd.DataFrame:
    """Feature table indexed by target hour t.

    Availability rule: a feature for target t may only use information known
    at the forecast origin o = t - h. Calendar fields are known in advance;
    demand lags use cnt at times <= t - h; the weather source comes in two
    versions: persistence (weather at t - h, available) and oracle (weather
    at t, only available through a perfect forecast).
    """
    X = pd.DataFrame(index=df.index)
    t = np.arange(len(df))
    # --- calendar block (known in advance) ---
    X["hr"] = df["hr"]
    X["weekday"] = df["weekday"]
    X["workingday"] = df["workingday"]
    X["holiday"] = df["holiday"]
    X["mnth"] = df["mnth"]
    doy = df.index.day_of_year.values
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    X["trend"] = t / (24 * 365.25)
    # --- demand-history block (known at origin) ---
    c = df["cnt"]
    X["lag24"] = c.shift(h)
    X["lag48"] = c.shift(h + 24)
    X["lag168"] = c.shift(168)
    X["lag336"] = c.shift(336)
    X["mean24_origin"] = c.shift(h).rolling(24, min_periods=12).mean()
    X["mean168_origin"] = c.shift(h).rolling(168, min_periods=84).mean()
    # level-relative demand history (candidate baseline B_rel): lags divided
    # by the trailing one-week level at the origin, used with an exposure offset
    X["level"] = X["mean168_origin"]
    for col in ["lag24", "lag48", "lag168", "lag336", "mean24_origin"]:
        X[f"r_{col}"] = X[col] / X["level"]
    # --- weather source ---
    w = df[WEATHER_COLS]
    for col in WEATHER_COLS:
        X[f"wo_{col}"] = w[col]               # oracle (target-hour) weather
        X[f"wp_{col}"] = w[col].shift(h)      # persistence forecast issued at origin
    # --- leakage probes (never used in legitimate conditions) ---
    X["leak_casual"] = df["casual"]
    X["leak_registered"] = df["registered"]
    X["leak_lag1"] = c.shift(1)
    X["leak_lag2"] = c.shift(2)
    X["y"] = c
    return X


CAL = ["hr", "weekday", "workingday", "holiday", "mnth", "doy_sin", "doy_cos", "trend"]
LAGS = ["lag24", "lag48", "lag168", "lag336", "mean24_origin", "mean168_origin"]
REL = ["r_lag24", "r_lag48", "r_lag168", "r_lag336", "r_mean24_origin"]
W_OR = [f"wo_{c}" for c in WEATHER_COLS]
W_PE = [f"wp_{c}" for c in WEATHER_COLS]


def add_permuted_weather(X: pd.DataFrame, seed: int) -> list[str]:
    """Negative control: oracle weather with whole days shuffled across days.

    Marginal distribution, diurnal shape and dimensionality are preserved; the
    alignment between weather and demand is destroyed.
    """
    rng = np.random.default_rng(seed)
    days = X.index.normalize()
    uniq = days.unique()
    perm = dict(zip(uniq, rng.permutation(uniq)))
    src = X[W_OR].copy()
    src["day"] = days
    src["hr_"] = X.index.hour
    lut = src.set_index(["day", "hr_"])[W_OR]
    keys = pd.MultiIndex.from_arrays([days.map(perm), X.index.hour])
    vals = lut.reindex(keys).to_numpy()
    cols = [f"wperm_{c}" for c in WEATHER_COLS]
    X[cols] = vals
    return cols


def ar1(n: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    e = rng.standard_normal(n) * np.sqrt(1 - rho ** 2)
    z = np.empty(n)
    z[0] = rng.standard_normal()
    for i in range(1, n):
        z[i] = rho * z[i - 1] + e[i]
    return z


def add_noise_features(X: pd.DataFrame, k: int, seed: int, rho: float = 0.97,
                       prefix: str = "noise") -> list[str]:
    """Placebo control: k persistent AR(1) series unrelated to demand."""
    rng = np.random.default_rng(seed)
    cols = [f"{prefix}{j}" for j in range(k)]
    for c in cols:
        X[c] = ar1(len(X), rho, rng)
    return cols


def add_noisy_oracle(X: pd.DataFrame, scale: float, seed: int) -> list[str]:
    """Synthetic forecast emulation: oracle weather + persistent AR(1) error.

    scale = 1 corresponds to errors of 1 C (temp), 1.2 C (feels-like),
    5 percentage points (humidity) and 2 km/h (wind); the categorical
    weather situation is replaced by a random draw from its marginal with
    probability min(0.1*scale, 0.6). Errors are AR(1), rho = 0.9 per hour.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    sig = {"temp": 1.0, "atemp": 1.2, "hum": 5.0, "windspeed": 2.0}
    cols = []
    for c in ["temp", "atemp", "hum", "windspeed"]:
        err = ar1(n, 0.9, rng) * sig[c] * scale / WEATHER_SCALE[c]
        name = f"wn_{c}"
        X[name] = (X[f"wo_{c}"] + err).clip(lower=0)
        cols.append(name)
    ws = X["wo_weathersit"].to_numpy().copy()
    marg = X["wo_weathersit"].dropna().to_numpy()
    flip = rng.random(n) < min(0.1 * scale, 0.6)
    ws[flip] = rng.choice(marg, flip.sum())
    X["wn_weathersit"] = ws
    cols.append("wn_weathersit")
    return cols


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def make_hgb(seed: int = 0) -> HistGradientBoostingRegressor:
    """Primary learner; hyper-parameters fixed a priori for every condition."""
    return HistGradientBoostingRegressor(
        loss="poisson", learning_rate=0.05, max_iter=500, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=1.0, early_stopping=False,
        random_state=seed)


def make_ridge(features: list[str]) -> Pipeline:
    """Secondary learner: ridge on log1p(count); all preprocessing is fitted
    inside the pipeline, i.e. on the training fold only."""
    cat = [f for f in features if f in ("hr", "hr_wd", "weekday", "mnth") or f.endswith("weathersit")]
    num = [f for f in features if f not in cat]
    pre = ColumnTransformer([
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
    ])
    return Pipeline([("pre", pre), ("reg", Ridge(alpha=1.0))])


class LogTarget:
    """Wrap a pipeline so that it learns log1p(y) and predicts on count scale."""

    def __init__(self, est):
        self.est = est

    def fit(self, X, y):
        self.est.fit(X, np.log1p(y))
        return self

    def predict(self, X):
        return np.clip(np.expm1(self.est.predict(X)), 0, None)


def ridge_hr_interaction(X: pd.DataFrame) -> list[str]:
    """Hour x working-day interaction so the linear model can express the two
    diurnal profiles (commute vs leisure)."""
    X["hr_wd"] = X["hr"].astype(int) * 2 + X["workingday"].astype(int)
    return ["hr_wd"]


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------
@dataclass
class Fold:
    name: str
    train: np.ndarray   # boolean mask
    test: np.ndarray


def forward_folds(X: pd.DataFrame, test_months: list[pd.Timestamp],
                  train_start: str = "2011-01-15", gap_hours: int = HORIZON) -> list[Fold]:
    """Expanding-window (forward-chaining) folds, one calendar month per test
    fold, with a purge gap of `gap_hours` between the last training target and
    the first test target. Only hours with an observed target are scored."""
    idx = X.index
    obs = X["y"].notna().to_numpy()
    folds = []
    for m in test_months:
        start = m
        end = m + pd.offsets.MonthBegin(1)
        tr = (idx >= pd.Timestamp(train_start)) & (idx < start - pd.Timedelta(hours=gap_hours)) & obs
        te = (idx >= start) & (idx < end) & obs
        folds.append(Fold(m.strftime("%Y-%m"), np.asarray(tr), np.asarray(te)))
    return folds


def random_kfold(X: pd.DataFrame, k: int = 5, seed: int = 0,
                 start: str = "2011-01-15") -> list[Fold]:
    """Shuffled K-fold over the same period: the *incorrect* protocol that is
    run only to quantify its optimism (leakage control L3)."""
    idx = X.index
    elig = np.where((idx >= pd.Timestamp(start)) & X["y"].notna().to_numpy())[0]
    rng = np.random.default_rng(seed)
    rng.shuffle(elig)
    parts = np.array_split(elig, k)
    folds = []
    for j, p in enumerate(parts):
        te = np.zeros(len(X), bool); te[p] = True
        tr = np.zeros(len(X), bool); tr[elig] = True; tr[p] = False
        folds.append(Fold(f"rk{j}", tr, te))
    return folds


# --------------------------------------------------------------------------
# Running a condition
# --------------------------------------------------------------------------
def _fit_predict(Xtr, ytr, Xte, features, model, seed, exp_tr=None, exp_te=None):
    """exp_tr / exp_te: optional exposure (Poisson offset). Fitting y/E with
    weights E under Poisson deviance is equivalent to a log-offset log(E)."""
    est = make_hgb(seed) if model == "hgb" else LogTarget(make_ridge(features))
    t0 = time.perf_counter()
    if exp_tr is None:
        est.fit(Xtr, ytr)
    else:
        est.fit(Xtr, ytr / exp_tr, sample_weight=exp_tr)
    t1 = time.perf_counter()
    p = est.predict(Xte)
    if exp_te is not None:
        p = p * exp_te
    t2 = time.perf_counter()
    return p, t1 - t0, t2 - t1


def run_condition(X: pd.DataFrame, features: list[str], folds: list[Fold],
                  model: str = "hgb", seed: int = 0, n_jobs: int | None = None,
                  offset: str | None = None) -> dict:
    """Fit/predict every fold (folds run in parallel, one thread each).
    Returns hourly predictions plus cost measures (summed single-thread
    fit time, prediction latency per 1,000 rows). `offset` names an exposure
    column (HGB only); training rows with a missing exposure are dropped."""
    y = X["y"].to_numpy()
    E = X[offset].to_numpy() if offset else None

    def args(f):
        tr = f.train & ~np.isnan(E) if offset else f.train
        return (X.loc[tr, features], y[tr], X.loc[f.test, features], features, model, seed,
                E[tr] if offset else None, E[f.test] if offset else None)

    jobs = (delayed(_fit_predict)(*args(f)) for f in folds)
    out = Parallel(n_jobs=n_jobs or N_JOBS)(jobs)
    preds = np.full(len(X), np.nan)
    fit_s = pred_s = 0.0
    n_pred = 0
    for f, (p, a, b) in zip(folds, out):
        preds[f.test] = p
        fit_s += a
        pred_s += b
        n_pred += len(p)
    return {"pred": preds, "fit_s": fit_s, "pred_ms_per_1k": 1e3 * pred_s / n_pred * 1e3,
            "n_features": len(features)}


# --------------------------------------------------------------------------
# Metrics and statistics
# --------------------------------------------------------------------------
def rmse(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(e ** 2)))


def hac_var_mean(d: np.ndarray, L: int = HAC_LAG) -> float:
    """Newey-West (Bartlett) long-run variance of the mean of d."""
    n = len(d)
    u = d - d.mean()
    v = u @ u / n
    for k in range(1, min(L, n - 1) + 1):
        w = 1 - k / (L + 1)
        v += 2 * w * (u[k:] @ u[:-k]) / n
    return max(v, 1e-300) / n


def dm_test(e_base: np.ndarray, e_trt: np.ndarray, h: int = HORIZON,
            L: int = HAC_LAG) -> dict:
    """One-sided Diebold-Mariano test of H0: E[d] <= 0 vs H1: E[d] > 0,
    where d_t = e_base^2 - e_trt^2 (positive = treatment more accurate),
    with HAC variance and the Harvey-Leybourne-Newbold small-sample factor."""
    d = e_base ** 2 - e_trt ** 2
    n = len(d)
    dm = d.mean() / np.sqrt(hac_var_mean(d, L))
    k = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * k
    p = 1 - stats.t.cdf(stat, df=n - 1)
    return {"dm": float(stat), "p_one_sided": float(p), "n": n}


def naive_t(e_base: np.ndarray, e_trt: np.ndarray) -> float:
    """Paired t-test on hourly loss differentials assuming independence
    (the inappropriate test, used only for comparison)."""
    d = e_base ** 2 - e_trt ** 2
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return float(1 - stats.t.cdf(t, df=len(d) - 1))


def block_bootstrap_gain(e_base: np.ndarray, e_trt: np.ndarray, block: int = BLOCK,
                         n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """Moving-block bootstrap distribution of the relative RMSE gain
    g = 100 * (1 - RMSE_trt / RMSE_base); both series are resampled with the
    same blocks so the pairing is preserved."""
    rng = np.random.default_rng(seed)
    n = len(e_base)
    cb = np.concatenate([[0], np.cumsum(e_base ** 2)])
    ct = np.concatenate([[0], np.cumsum(e_trt ** 2)])
    starts_all = np.arange(n - block + 1)
    bsum_b = cb[starts_all + block] - cb[starts_all]
    bsum_t = ct[starts_all + block] - ct[starts_all]
    nb = int(np.ceil(n / block))
    s = rng.integers(0, len(starts_all), size=(n_boot, nb))
    sb = bsum_b[s].sum(1)
    st = bsum_t[s].sum(1)
    return 100 * (1 - np.sqrt(st / sb))


def holm(pvals: dict) -> dict:
    keys = sorted(pvals, key=pvals.get)
    m = len(keys)
    out, running = {}, 0.0
    for i, k in enumerate(keys):
        adj = min(1.0, (m - i) * pvals[k])
        running = max(running, adj)
        out[k] = running
    return out


def decide(lo95_one_sided: float, ci90: tuple, p_adj: float, delta: float = SESOI,
           beats_placebo: bool = True) -> str:
    """Pre-registered decision rule combining statistical and practical
    significance (gains in % relative RMSE reduction).

    * 'practically significant'  : p_adj < alpha, one-sided 95% lower bound > delta
                                   and gain above the 95th percentile of the placebo distribution
    * 'negligible (equivalent)'  : 90% CI inside (-delta, delta)  (TOST at alpha = 0.05)
    * 'significant, below SESOI' : p_adj < alpha but bound <= delta and not equivalent
    * 'inconclusive'             : none of the above
    """
    lo90, hi90 = ci90
    if p_adj < ALPHA and lo95_one_sided > delta and beats_placebo:
        return "practically significant"
    if lo90 > -delta and hi90 < delta:
        return "negligible (equivalent)"
    if p_adj < ALPHA and not beats_placebo:
        return "significant, within placebo range"
    if p_adj < ALPHA:
        return "significant, below SESOI"
    return "inconclusive"


def save_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, default=float))
