"""Step 2: confirmatory experiment on the 2012 test year (protocol v2).

Conditions (paper, Table II); B* is the baseline frozen in Stage 0:
  A0  B*  (reference for all confirmatory comparisons)
  A1  B* + weather, persistence forecast issued at the origin (deployable; primary)
  A2  B* + weather, oracle values at the target hour (perfect forecast; upper bound)
  A3  B* + day-permuted oracle weather (negative control, 20 seeds)
  A4  B* + five persistent AR(1) noise series (placebo, 20 seeds)
  S(k) B* + noisy-oracle weather, forecast-error scale k (sensitivity, 3 seeds each)
Baseline sensitivity: the same +weather contrasts on the two rejected
baselines B_lag (calendar + raw lags, the v1 baseline) and B_rel.
Secondary learner: ridge regression on A0-A2.
Leakage probes (deliberately wrong designs, run only to measure optimism):
  L1  B* + same-hour casual/registered counts (target leakage)
  L2  B* + lag-1/lag-2 demand in a day-ahead task (availability leakage)
  L3  A0, A1, A2 under shuffled 5-fold CV (temporal leakage)
"""
import json
import pickle
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance  # noqa: F401  (documented alternative)

import common as C

t_start = time.perf_counter()
prereg = json.loads((C.RES / "preregistration.json").read_text())
df = C.load_hourly()
X = C.build_features(df)
y = X["y"].to_numpy()
months = [pd.Timestamp(f"2012-{m:02d}-01") for m in range(1, 13)]
folds = C.forward_folds(X, months)
mask = np.zeros(len(X), bool)
for f in folds:
    mask |= f.test
print("scored 2012 hours:", mask.sum())

BASES = {"B_cal": (C.CAL, None), "B_lag": (C.CAL + C.LAGS, None), "B_rel": (C.CAL + C.REL, "level")}
bstar = prereg["selected_baseline"]
BF, BOFF = BASES[bstar]

runs = {}
runs["A0"] = C.run_condition(X, BF, folds, offset=BOFF)
runs["A1"] = C.run_condition(X, BF + C.W_PE, folds, offset=BOFF)
runs["A2"] = C.run_condition(X, BF + C.W_OR, folds, offset=BOFF)

# placebo distribution: 20 day-permutation and 20 noise refits
placebo = {"A3": [], "A4": []}
for s in range(20):
    Xs = X.copy()
    pc = C.add_permuted_weather(Xs, seed=100 + s)
    placebo["A3"].append(C.run_condition(Xs, BF + pc, folds, offset=BOFF))
    nc = C.add_noise_features(Xs, 5, seed=200 + s)
    placebo["A4"].append(C.run_condition(Xs, BF + nc, folds, offset=BOFF))
runs["A3"], runs["A4"] = placebo["A3"][0], placebo["A4"][0]   # seed 0 enters the Holm family
print("placebos done")

# baseline sensitivity (HGB)
bsens = {}
for b, (bf, off) in BASES.items():
    bsens[b] = {"base": runs["A0"] if b == bstar else C.run_condition(X, bf, folds, offset=off),
                "persist": runs["A1"] if b == bstar else C.run_condition(X, bf + C.W_PE, folds, offset=off),
                "oracle": runs["A2"] if b == bstar else C.run_condition(X, bf + C.W_OR, folds, offset=off)}

# secondary learner: ridge (hour x working-day interaction instead of raw hour)
X_r = X.copy()
HRWD = C.ridge_hr_interaction(X_r)
rbase = [f for f in C.CAL if f != "hr"] + HRWD
ridge = {"A0": C.run_condition(X_r, rbase, folds, "ridge"),
         "A1": C.run_condition(X_r, rbase + C.W_PE, folds, "ridge"),
         "A2": C.run_condition(X_r, rbase + C.W_OR, folds, "ridge")}

# forecast-quality sensitivity
sweep = []
e0 = (y - runs["A0"]["pred"])[mask]
for scale in [0, 0.5, 1, 2, 3, 4, 6, 8]:
    for s in range(3):
        Xs = X.copy()
        nc = C.add_noisy_oracle(Xs, scale, seed=300 + s)
        r = C.run_condition(Xs, BF + nc, folds, offset=BOFF)
        sweep.append({"scale": scale, "seed": s,
                      "gain_pct": 100 * (1 - C.rmse((y - r["pred"])[mask]) / C.rmse(e0))})
print("sweep done")

# leakage probes
leak = {"L1": C.run_condition(X, BF + ["leak_casual", "leak_registered"], folds, offset=BOFF),
        "L2": C.run_condition(X, BF + ["leak_lag1", "leak_lag2"], folds, offset=BOFF)}
rk = C.random_kfold(X, 5, seed=0)
rk_mask = np.zeros(len(X), bool)
for f in rk:
    rk_mask |= f.test
for k, feats in (("A0", BF), ("A1", BF + C.W_PE), ("A2", BF + C.W_OR)):
    leak[f"L3_{k}"] = C.run_condition(X, feats, rk, offset=BOFF)


# ------------------------------------------------------------------ analysis
def err(p, m=mask):
    return (y - p)[m]


def gain(base_pred, trt_pred, m=mask):
    return 100 * (1 - C.rmse(err(trt_pred, m)) / C.rmse(err(base_pred, m)))


def summarise(base_pred, trt_pred):
    eb, et = err(base_pred), err(trt_pred)
    boot = C.block_bootstrap_gain(eb, et)
    dm = C.dm_test(eb, et)
    rb = np.array([C.rmse(err(base_pred, f.test)) for f in folds])
    rt = np.array([C.rmse(err(trt_pred, f.test)) for f in folds])
    fd = rb - rt
    w = stats.wilcoxon(fd, alternative="greater")
    return {
        "rmse_base": C.rmse(eb), "rmse": C.rmse(et), "mae": float(np.mean(np.abs(et))),
        "gain_pct": gain(base_pred, trt_pred),
        "ci95_lo": float(np.percentile(boot, 2.5)), "ci95_hi": float(np.percentile(boot, 97.5)),
        "ci90_lo": float(np.percentile(boot, 5)), "ci90_hi": float(np.percentile(boot, 95)),
        "dm": dm["dm"], "p_dm": dm["p_one_sided"], "p_naive_t": C.naive_t(eb, et),
        "p_wilcoxon": float(w.pvalue), "folds_better": int((fd > 0).sum()),
        "fold_gain_pct": (100 * fd / rb).tolist(),
    }


plc_gain = {k: [gain(runs["A0"]["pred"], r["pred"]) for r in v] for k, v in placebo.items()}
plc_all = np.array(plc_gain["A3"] + plc_gain["A4"])
plc_q95 = float(np.percentile(plc_all, 95))

rows = []
for name in ["A1", "A2", "A3", "A4"]:
    r = summarise(runs["A0"]["pred"], runs[name]["pred"])
    r.update(learner="HGB", cond=name, ref="A0")
    rows.append(r)
for name in ["A1", "A2"]:
    r = summarise(ridge["A0"]["pred"], ridge[name]["pred"])
    r.update(learner="ridge", cond=name, ref="A0")
    rows.append(r)
res = pd.DataFrame(rows)
fam = res[res.learner == "HGB"]
adj = C.holm(dict(zip(fam.cond, fam.p_dm)))
res["p_holm"] = [adj[c] if l == "HGB" else np.nan for l, c in zip(res.learner, res.cond)]
res["p_placebo"] = [(1 + np.sum(plc_all >= g)) / (1 + len(plc_all)) for g in res.gain_pct]
res["decision"] = [
    C.decide(r.ci90_lo, (r.ci90_lo, r.ci90_hi), r.p_holm if r.learner == "HGB" else r.p_dm,
             beats_placebo=(r.gain_pct > plc_q95) if r.cond in ("A1", "A2") else True)
    for r in res.itertuples()]

# baseline sensitivity table
bs_rows = []
for b, d in bsens.items():
    for kind in ("persist", "oracle"):
        s = summarise(d["base"]["pred"], d[kind]["pred"])
        bs_rows.append({"baseline": b, "selected": b == bstar, "weather": kind,
                        "rmse_base": s["rmse_base"], "rmse_trt": s["rmse"], "gain_pct": s["gain_pct"],
                        "ci95_lo": s["ci95_lo"], "ci95_hi": s["ci95_hi"], "p_dm": s["p_dm"],
                        "beats_placebo_q95": s["gain_pct"] > plc_q95})
bsdf = pd.DataFrame(bs_rows)

# absolute accuracy and computational cost
abs_rows = []
for name in ["A0", "A1", "A2", "A3", "A4"]:
    r = runs[name]
    abs_rows.append({"learner": "HGB", "cond": name, "rmse": C.rmse(err(r["pred"])),
                     "mae": float(np.mean(np.abs(err(r["pred"])))), "n_features": r["n_features"],
                     "fit_s_total": r["fit_s"], "pred_ms_per_1k": r["pred_ms_per_1k"]})
for name, r in ridge.items():
    abs_rows.append({"learner": "ridge", "cond": name, "rmse": C.rmse(err(r["pred"])),
                     "mae": float(np.mean(np.abs(err(r["pred"])))), "n_features": r["n_features"],
                     "fit_s_total": r["fit_s"], "pred_ms_per_1k": r["pred_ms_per_1k"]})
for name, col in (("N1", "lag168"), ("N2", "lag24")):
    e = err(X[col].to_numpy())
    e = e[~np.isnan(e)]
    abs_rows.append({"learner": "naive", "cond": name, "rmse": C.rmse(e), "mae": float(np.mean(np.abs(e))),
                     "n_features": 1, "fit_s_total": 0.0, "pred_ms_per_1k": 0.0})
absdf = pd.DataFrame(abs_rows)

# leakage table
leak_rows = [
    {"probe": "none (A0, forward-chaining)", "rmse": C.rmse(e0), "gain_A1": gain(runs["A0"]["pred"], runs["A1"]["pred"]),
     "gain_A2": gain(runs["A0"]["pred"], runs["A2"]["pred"])},
    {"probe": "L1 same-hour casual+registered", "rmse": C.rmse(err(leak["L1"]["pred"]))},
    {"probe": "L2 lag-1/lag-2 demand at h=24", "rmse": C.rmse(err(leak["L2"]["pred"]))},
    {"probe": "L3 shuffled 5-fold CV", "rmse": C.rmse(err(leak["L3_A0"]["pred"], rk_mask)),
     "gain_A1": gain(leak["L3_A0"]["pred"], leak["L3_A1"]["pred"], rk_mask),
     "gain_A2": gain(leak["L3_A0"]["pred"], leak["L3_A2"]["pred"], rk_mask)},
]
leakdf = pd.DataFrame(leak_rows)

# heterogeneity of the gains
ws = df["weathersit"].to_numpy()[mask]
hr = df["hr"].to_numpy()[mask]
wd = df["workingday"].to_numpy()[mask]
het = []
for name in ("A1", "A2"):
    et = err(runs[name]["pred"])
    groups = {f"weathersit={v}": ws == v for v in (1, 2, 3)}
    groups.update({"working day": wd == 1, "non-working day": wd == 0})
    for lo, hi, lab in [(0, 6, "00-05"), (6, 10, "06-09"), (10, 16, "10-15"), (16, 20, "16-19"), (20, 24, "20-23")]:
        groups[f"hour {lab}"] = (hr >= lo) & (hr < hi)
    for g, m in groups.items():
        het.append({"cond": name, "group": g, "n": int(m.sum()),
                    "gain_pct": 100 * (1 - C.rmse(et[m]) / C.rmse(e0[m]))})
hetdf = pd.DataFrame(het)

# grouped permutation importance (A2 model fitted on all pre-2012 data)
tr = (X.index >= "2011-01-15") & (X.index < "2011-12-31") & X["y"].notna().to_numpy()
mdl = C.make_hgb().fit(X.loc[tr, BF + C.W_OR], y[tr])
Xte = X.loc[mask, BF + C.W_OR]
base_rmse = C.rmse(y[mask] - mdl.predict(Xte))
rng = np.random.default_rng(0)
gpi = {}
for gname, cols in {"calendar": BF, "weather (oracle)": C.W_OR}.items():
    vals = []
    for _ in range(20):
        Xp = Xte.copy()
        Xp[cols] = Xp[cols].to_numpy()[rng.permutation(len(Xp))]
        vals.append(C.rmse(y[mask] - mdl.predict(Xp)) - base_rmse)
    gpi[gname] = {"mean_rmse_increase": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}

# ------------------------------------------------------------------ save
res.to_csv(C.RES / "comparisons.csv", index=False)
bsdf.to_csv(C.RES / "baseline_sensitivity.csv", index=False)
absdf.to_csv(C.RES / "absolute_accuracy.csv", index=False)
leakdf.to_csv(C.RES / "leakage.csv", index=False)
hetdf.to_csv(C.RES / "heterogeneity.csv", index=False)
pd.DataFrame(sweep).to_csv(C.RES / "forecast_quality_sweep.csv", index=False)
C.save_json({"baseline": bstar, "placebo_gains": plc_gain, "placebo_q95": plc_q95,
             "placebo_mean": float(plc_all.mean()), "placebo_sd": float(plc_all.std(ddof=1)),
             "grouped_perm_importance": gpi, "gpi_base_rmse": base_rmse,
             "scored_hours": int(mask.sum()), "wall_clock_s": time.perf_counter() - t_start},
            C.RES / "extras.json")
with open(C.RES / "predictions.pkl", "wb") as fh:
    pickle.dump({"index": X.index[mask], "y": y[mask],
                 "pred": {**{f"hgb_{k}": v["pred"][mask] for k, v in runs.items()},
                          **{f"ridge_{k}": v["pred"][mask] for k, v in ridge.items()}},
                 "fold_of_hour": np.concatenate([[f.name] * f.test.sum() for f in folds])}, fh)

pd.set_option("display.width", 220)
print(res.drop(columns="fold_gain_pct").round(4).to_string())
print(bsdf.round(3).to_string())
print(absdf.round(3).to_string())
print(leakdf.round(2).to_string())
print(hetdf.round(2).to_string())
print("placebo q95", plc_q95, "mean", plc_all.mean(), "sd", plc_all.std(ddof=1))
print({k: np.round(v, 2) for k, v in plc_gain.items()})
print(gpi)
print(pd.DataFrame(sweep).groupby("scale").gain_pct.agg(["mean", "std"]).round(2))
print("wall clock", time.perf_counter() - t_start)
