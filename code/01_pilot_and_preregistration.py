"""Step 1 (Stage 0): pilot on 2011 data only, then freeze the analysis plan.

The 2012 test year is not touched here.
  (a) Baseline adequacy and selection: four candidate baselines that do NOT
      use the weather source are compared on six forward-chaining monthly
      folds (Jul-Dec 2011). The one with the lowest pilot RMSE becomes the
      reference model B* for every confirmatory comparison.
  (b) Power: the variability of the paired gain of B* + persistence weather
      over B* gives the minimum detectable effect (MDE) for the test year.
  (c) The plan (conditions, metric, tests, alpha, SESOI, decision rule) is
      written to results/preregistration.json with a timestamp and a hash of
      the data file.

Protocol history (reported in the paper, Sec. VI-D): version 1 of this plan
fixed calendar + raw demand lags as the baseline without step (a). Running
v1 on 2012 showed that this baseline was worse than calendar-only and that a
pure-noise placebo produced a 'significant' gain. Step (a) and the placebo
distribution were added in version 2; the v1 results are kept in
results/v1_comparisons.csv.
"""
import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats

import common as C

df = C.load_hourly()
X = C.build_features(df)
y = X["y"].to_numpy()
months = [pd.Timestamp(f"2011-{m:02d}-01") for m in range(7, 13)]
folds = C.forward_folds(X, months)
mask = np.zeros(len(X), bool)
for f in folds:
    mask |= f.test

# (a) baseline candidates, none of which uses the weather source
cands = {
    "B_cal": dict(features=C.CAL),
    "B_lag": dict(features=C.CAL + C.LAGS),
    "B_rel": dict(features=C.CAL + C.REL, offset="level"),
}
_e = (y - X["lag168"].to_numpy())[mask]
cand_rmse = {"N1_seasonal_naive": C.rmse(_e[~np.isnan(_e)])}   # reference only, not a candidate
cand_runs = {}
for k, spec in cands.items():
    cand_runs[k] = C.run_condition(X, spec["features"], folds, offset=spec.get("offset"))
    cand_rmse[k] = C.rmse((y - cand_runs[k]["pred"])[mask])
best = min(cands, key=lambda k: cand_rmse[k])
print("pilot RMSE of baseline candidates:", {k: round(v, 2) for k, v in cand_rmse.items()})
print("selected baseline:", best)

# (b) power for B* + persistence weather vs B*
spec = cands[best]
trt = C.run_condition(X, spec["features"] + C.W_PE, folds, offset=spec.get("offset"))
eb, et = (y - cand_runs[best]["pred"])[mask], (y - trt["pred"])[mask]
fold_gain = np.array([100 * (1 - C.rmse((y - trt["pred"])[f.test]) /
                             C.rmse((y - cand_runs[best]["pred"])[f.test])) for f in folds])
boot = C.block_bootstrap_gain(eb, et)
se_boot = boot.std(ddof=1)
n_pilot, n_conf = int(mask.sum()), 8734
se_conf = se_boot * np.sqrt(n_pilot / n_conf)
z = stats.norm.ppf(1 - C.ALPHA) + stats.norm.ppf(0.80)
pilot = {
    "pilot_period": "2011-07 .. 2011-12 (6 monthly forward-chaining folds)",
    "baseline_candidates_rmse": cand_rmse, "selected_baseline": best,
    "rmse_Bstar": C.rmse(eb), "rmse_Bstar_plus_Wpersist": C.rmse(et),
    "gain_pct": 100 * (1 - C.rmse(et) / C.rmse(eb)),
    "fold_gain_pct": fold_gain.tolist(), "fold_gain_sd": fold_gain.std(ddof=1),
    "boot_se_gain_pct": se_boot, "dm": C.dm_test(eb, et),
    "projected_se_2012": se_conf,
    # smallest true gain detected with 80% power by a one-sided 5% test of g > 0
    "mde_pct_vs_zero": z * se_conf,
    # smallest true gain for which the 'lower bound > SESOI' criterion has 80% power
    "mde_pct_vs_sesoi": C.SESOI + z * se_conf,
    "mde_pct_fold_level": z * fold_gain.std(ddof=1) / np.sqrt(12),
}
C.save_json(pilot, C.RES / "pilot.json")

prereg = {
    "version": 2,
    "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "data_sha256": hashlib.sha256(C.DATA.read_bytes()).hexdigest(),
    "question": "Does adding the weather data source to the best weather-free baseline improve "
                "day-ahead (h = 24 h) hourly demand forecasts by a practically relevant margin?",
    "baseline_rule": "lowest pilot RMSE among B_cal, B_lag, B_rel (2011 data only)",
    "selected_baseline": best,
    "test_period": "2012-01 .. 2012-12, 12 expanding-window monthly folds, 24 h purge gap",
    "primary_metric": "RMSE of hourly counts over all scored 2012 hours",
    "effect_size": "g = 100*(1 - RMSE_treatment/RMSE_A0), % relative RMSE reduction",
    "primary_comparison": "A1 (B* + persistence weather) vs A0 (B*), HGB learner",
    "family_for_holm": ["A1", "A2", "A3", "A4"],
    "primary_test": f"one-sided Diebold-Mariano, squared-error loss, Bartlett HAC lag {C.HAC_LAG}, "
                    f"HLN correction h={C.HORIZON}",
    "secondary_tests": ["exact Wilcoxon signed-rank on 12 monthly RMSE differences",
                        f"moving-block bootstrap CI, block {C.BLOCK} h, B={C.N_BOOT}",
                        "empirical placebo null: 20 day-permuted + 20 noise refits"],
    "alpha": C.ALPHA, "sesoi_pct": C.SESOI,
    "decision_rule": "practically significant if Holm-adjusted DM p < alpha, one-sided 95% lower "
                     "bound of g > SESOI and g > 95th percentile of the placebo gains; negligible "
                     "if 90% CI inside (-SESOI, SESOI); otherwise significant-within-placebo-range, "
                     "significant-below-SESOI or inconclusive",
    "hyperparameters": "fixed a priori, identical in all conditions (see common.make_hgb)",
    "pilot_mde_pct": {k: pilot[k] for k in ("mde_pct_vs_zero", "mde_pct_vs_sesoi", "mde_pct_fold_level")},
    "amends": "v1 (baseline fixed to B_lag without adequacy check; no placebo distribution)",
}
# never overwrite the original frozen plan: a re-run writes a comparison copy
target = C.RES / "preregistration.json"
if target.exists():
    target = C.RES / "preregistration_rerun.json"
    print("frozen plan exists; re-run written to", target.name)
C.save_json(prereg, target)
print(pd.Series({k: v for k, v in pilot.items() if not isinstance(v, (list, dict))}))
print("fold gains:", np.round(fold_gain, 2))
