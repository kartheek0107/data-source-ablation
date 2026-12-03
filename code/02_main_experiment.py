"""ARCHIVED protocol version 1 (superseded; kept for transparency, paper Sec. VI-D).

v1 fixed the baseline by judgement to calendar + raw demand lags (B_lag) with no
pilot adequacy check, and used only five seeds for the negative/placebo
controls. Running it showed that B_lag was worse than calendar-only and that a
pure-noise placebo produced a Holm-significant 'gain', which led to v2.

Run from the repository root:  python code/archive/02_main_experiment_v1.py
Outputs: results/v1_comparisons.csv, results/v1_absolute_accuracy.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import common as C  # noqa: E402

df = C.load_hourly()
X = C.build_features(df)
X_r = X.copy()
HRWD = C.ridge_hr_interaction(X_r)
y = X["y"].to_numpy()
folds = C.forward_folds(X, [pd.Timestamp(f"2012-{m:02d}-01") for m in range(1, 13)])
mask = np.zeros(len(X), bool)
for f in folds:
    mask |= f.test

conds = {"A0": C.CAL + C.LAGS, "A1": C.CAL + C.LAGS + C.W_PE, "A2": C.CAL + C.LAGS + C.W_OR,
         "A5": C.CAL, "A6": C.CAL + C.W_PE, "A7": C.CAL + C.W_OR}
runs = {}
for name, feats in conds.items():
    runs[("hgb", name)] = C.run_condition(X, feats, folds, "hgb")
    runs[("ridge", name)] = C.run_condition(X_r, [f for f in feats if f != "hr"] + HRWD, folds, "ridge")
seed_runs = {"A3": [], "A4": []}
for s in range(5):
    Xs = X.copy()
    pc = C.add_permuted_weather(Xs, seed=100 + s)
    seed_runs["A3"].append(C.run_condition(Xs, C.CAL + C.LAGS + pc, folds, "hgb"))
    nc = C.add_noise_features(Xs, 5, seed=200 + s)
    seed_runs["A4"].append(C.run_condition(Xs, C.CAL + C.LAGS + nc, folds, "hgb"))
runs[("hgb", "A3")], runs[("hgb", "A4")] = seed_runs["A3"][0], seed_runs["A4"][0]


def err(p):
    return (y - p)[mask]


rows = []
for model in ("hgb", "ridge"):
    for name in ["A1", "A2", "A3", "A4", "A6", "A7"]:
        if (model, name) not in runs:
            continue
        ref = runs[(model, "A5" if name in ("A6", "A7") else "A0")]["pred"]
        eb, et = err(ref), err(runs[(model, name)]["pred"])
        boot = C.block_bootstrap_gain(eb, et)
        fd = np.array([C.rmse((y - ref)[f.test]) - C.rmse((y - runs[(model, name)]["pred"])[f.test]) for f in folds])
        rows.append({"model": model, "cond": name, "rmse": C.rmse(et),
                     "gain_pct": 100 * (1 - C.rmse(et) / C.rmse(eb)),
                     "ci90_lo": np.percentile(boot, 5), "ci90_hi": np.percentile(boot, 95),
                     "ci95_lo": np.percentile(boot, 2.5), "ci95_hi": np.percentile(boot, 97.5),
                     "p_dm": C.dm_test(eb, et)["p_one_sided"],
                     "p_wilcoxon": stats.wilcoxon(fd, alternative="greater").pvalue})
res = pd.DataFrame(rows)
fam = res[(res.model == "hgb") & res.cond.isin(["A1", "A2", "A3", "A4"])]
adj = C.holm(dict(zip(fam.cond, fam.p_dm)))
res["p_holm"] = [adj.get(c) if m == "hgb" else np.nan for m, c in zip(res.model, res.cond)]
res["decision"] = [C.decide(r.ci90_lo, (r.ci90_lo, r.ci90_hi), r.p_holm if r.p_holm == r.p_holm else r.p_dm)
                   for r in res.itertuples()]
seeds = {k: [100 * (1 - C.rmse(err(r["pred"])) / C.rmse(err(runs[("hgb", "A0")]["pred"]))) for r in v]
         for k, v in seed_runs.items()}
res.to_csv(C.RES / "v1_comparisons.csv", index=False)
pd.DataFrame([{"model": m, "cond": n, "rmse": C.rmse(err(r["pred"]))} for (m, n), r in runs.items()]
             ).to_csv(C.RES / "v1_absolute_accuracy.csv", index=False)
C.save_json({"control_seed_gains_pct": seeds}, C.RES / "v1_extras.json")
print(res.round(4).to_string())
print(seeds)
