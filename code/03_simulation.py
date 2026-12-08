"""Step 3: Monte-Carlo validation of the statistical comparison.

A documented synthetic data-generating process (DGP) with a known weather
effect is used to measure, for each test, (i) the false-positive rate under
an A/A design in which both arms receive irrelevant persistent features
(equal expected accuracy, H0 exactly true), (ii) the rejection rate under the
nested null (true weather effect beta = 0), and (iii) power as beta grows.

DGP (hourly, on the real 2011-2012 calendar of the bike-sharing data):
  log mu_t = m(hr_t, workingday_t) + 0.35*cos(2*pi*(doy_t - 200)/365.25)
             + 0.45*year_t + beta*w_t + u_t
  y_t ~ Poisson(mu_t)
  m(.,.)   : mean log1p(count) by hour x working-day, taken from 2011 data
  w_t      : standardised AR(1) "weather", rho = 0.98 per hour
  u_t      : AR(1) demand shock, rho = 0.90, marginal sd 0.30
The learner is a closed-form ridge regression on log1p(y); the evaluation
uses the same 12 monthly forward-chaining folds over the second year, the
same DM/HAC/HLN test, block bootstrap and decision rule as the real study.
"""
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.signal import lfilter

import common as C

R = 300                                   # replicates per setting
BETAS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.12]
N_BOOT_SIM = 500

df = C.load_hourly()
n = len(df)
hr = df["hr"].to_numpy()
wd = df["workingday"].to_numpy()
wk = df["weekday"].to_numpy()
mn = df["mnth"].to_numpy()
doy = df.index.day_of_year.to_numpy()
year = df["yr"].to_numpy()
h11 = df[df["yr"] == 0]
prof = np.log1p(h11["cnt"]).groupby([h11["hr"], h11["workingday"]]).mean()
m_t = prof.reindex(pd.MultiIndex.from_arrays([hr, wd])).to_numpy()

# fixed design: one-hot hour x working-day, weekday, month + smooth terms
def onehot(v, k):
    out = np.zeros((len(v), k))
    out[np.arange(len(v)), v] = 1
    return out


D0 = np.hstack([onehot(hr * 2 + wd, 48), onehot(wk, 7), onehot(mn - 1, 12),
                np.sin(2 * np.pi * doy / 365.25)[:, None], np.cos(2 * np.pi * doy / 365.25)[:, None],
                (np.arange(n) / (24 * 365.25))[:, None]])

months = pd.date_range("2012-01-01", periods=12, freq="MS")
idx = df.index
folds = []
for m in months:
    tr = (idx >= "2011-01-15") & (idx < m - pd.Timedelta(hours=C.HORIZON))
    te = (idx >= m) & (idx < m + pd.offsets.MonthBegin(1))
    folds.append((np.where(tr)[0], np.where(te)[0]))
test_idx = np.concatenate([te for _, te in folds])


def ar1(rho, sd, rng, size):
    e = rng.standard_normal(size) * sd * np.sqrt(1 - rho ** 2)
    return lfilter([1], [1, -rho], e)


def ridge_cv_pred(D, z, alpha=1.0):
    pred = np.zeros(n)
    for tr, te in folds:
        A = D[tr]
        mu, sd = A.mean(0), A.std(0)
        sd[sd == 0] = 1
        As = (A - mu) / sd
        zc = z[tr].mean()
        coef = np.linalg.solve(As.T @ As + alpha * np.eye(As.shape[1]), As.T @ (z[tr] - zc))
        pred[te] = ((D[te] - mu) / sd) @ coef + zc
    return np.clip(np.expm1(pred), 0, None)


def tests(y, pb, pt):
    eb, et = (y - pb)[test_idx], (y - pt)[test_idx]
    g = 100 * (1 - C.rmse(et) / C.rmse(eb))
    dm = C.dm_test(eb, et)["p_one_sided"]
    nt = C.naive_t(eb, et)
    fd = np.array([C.rmse((y - pb)[te]) - C.rmse((y - pt)[te]) for _, te in folds])
    wx = stats.wilcoxon(fd, alternative="greater").pvalue
    boot = C.block_bootstrap_gain(eb, et, n_boot=N_BOOT_SIM, seed=1)
    lo90 = np.percentile(boot, 5)
    return {"gain": g, "rej_naive_t": nt < C.ALPHA, "rej_dm": dm < C.ALPHA, "rej_wilcoxon": wx < C.ALPHA,
            "rej_boot": lo90 > 0, "practical": (dm < C.ALPHA) and (lo90 > C.SESOI)}


def replicate(setting, beta, r):
    rng = np.random.default_rng(10_000 * (BETAS.index(beta) if setting == "nested" else 99) + r)
    w = ar1(0.98, 1.0, rng, n)
    u = ar1(0.90, 0.30, rng, n)
    mu = np.exp(m_t + 0.35 * np.cos(2 * np.pi * (doy - 200) / 365.25) + 0.45 * year + beta * w + u)
    y = rng.poisson(mu).astype(float)
    z = np.log1p(y)
    if setting == "AA":
        Z1 = np.column_stack([ar1(0.97, 1, rng, n) for _ in range(5)])
        Z2 = np.column_stack([ar1(0.97, 1, rng, n) for _ in range(5)])
        pb, pt = ridge_cv_pred(np.hstack([D0, Z1]), z), ridge_cv_pred(np.hstack([D0, Z2]), z)
    else:
        pb, pt = ridge_cv_pred(D0, z), ridge_cv_pred(np.hstack([D0, w[:, None]]), z)
    out = tests(y, pb, pt)
    out.update(setting=setting, beta=beta, rep=r)
    return out


def replicate_placebo(setting, beta, r, K=19):
    """Placebo-calibrated test: the treatment gain is ranked among K gains of
    dimension-matched placebo features refitted on the same replicate; reject
    when it exceeds all K (empirical p = 1/(K+1) = 0.05). Under the A/A design
    the treatment is exchangeable with the placebos, so the test is exact."""
    rng = np.random.default_rng(777_000 + 1000 * BETAS.index(beta) + r + (500 if setting == "AA" else 0))
    w = ar1(0.98, 1.0, rng, n)
    u = ar1(0.90, 0.30, rng, n)
    mu = np.exp(m_t + 0.35 * np.cos(2 * np.pi * (doy - 200) / 365.25) + 0.45 * year + beta * w + u)
    y = rng.poisson(mu).astype(float)
    z = np.log1p(y)
    k = 5 if setting == "AA" else 1
    base_D = np.hstack([D0, np.column_stack([ar1(0.97, 1, rng, n) for _ in range(5)])]) if setting == "AA" else D0
    trt = np.column_stack([ar1(0.97, 1, rng, n) for _ in range(k)]) if setting == "AA" else w[:, None]
    pb = ridge_cv_pred(base_D, z)
    pt = ridge_cv_pred(np.hstack([base_D, trt]), z) if setting != "AA" else ridge_cv_pred(np.hstack([D0, trt]), z)
    eb = (y - pb)[test_idx]
    g = 100 * (1 - C.rmse((y - pt)[test_idx]) / C.rmse(eb))
    gp = []
    for _ in range(K):
        Zk = np.column_stack([ar1(0.97, 1, rng, n) for _ in range(k)])
        Dk = np.hstack([D0, Zk]) if setting == "AA" else np.hstack([base_D, Zk])
        gp.append(100 * (1 - C.rmse((y - ridge_cv_pred(Dk, z))[test_idx]) / C.rmse(eb)))
    dm = C.dm_test(eb, (y - pt)[test_idx])["p_one_sided"]
    rej_plc = g > max(gp)
    return {"setting": setting, "beta": beta, "rep": r, "gain": g, "rej_placebo": rej_plc,
            "rej_dm_and_placebo": rej_plc and dm < C.ALPHA}


t0 = time.perf_counter()
jobs = [delayed(replicate)("AA", 0.0, r) for r in range(R)]
jobs += [delayed(replicate)("nested", b, r) for b in BETAS for r in range(R)]
rows = Parallel(n_jobs=C.N_JOBS, batch_size=8)(jobs)
sim = pd.DataFrame(rows)
sim.to_csv(C.RES / "simulation_raw.csv", index=False)
summ = sim.groupby(["setting", "beta"]).agg(
    mean_gain=("gain", "mean"), sd_gain=("gain", "std"),
    naive_t=("rej_naive_t", "mean"), dm=("rej_dm", "mean"), wilcoxon=("rej_wilcoxon", "mean"),
    boot=("rej_boot", "mean"), practical=("practical", "mean"), reps=("gain", "size")).reset_index()
# Monte-Carlo standard error of a rejection rate p over R replicates: sqrt(p(1-p)/R)
summ["mc_se_at_0.05"] = np.sqrt(0.05 * 0.95 / R)
summ.to_csv(C.RES / "simulation_summary.csv", index=False)
print(summ.round(3).to_string())

R2 = 200
jobs = [delayed(replicate_placebo)("AA", 0.0, r) for r in range(R2)]
jobs += [delayed(replicate_placebo)("nested", b, r) for b in (0.0, 0.04, 0.08, 0.12) for r in range(R2)]
plc = pd.DataFrame(Parallel(n_jobs=C.N_JOBS, batch_size=4)(jobs))
plc.to_csv(C.RES / "simulation_placebo_raw.csv", index=False)
ps = plc.groupby(["setting", "beta"]).agg(placebo=("rej_placebo", "mean"),
                                          dm_and_placebo=("rej_dm_and_placebo", "mean"),
                                          reps=("gain", "size")).reset_index()
ps["mc_se_at_0.05"] = np.sqrt(0.05 * 0.95 / R2)
ps.to_csv(C.RES / "simulation_placebo_summary.csv", index=False)
print(ps.round(3).to_string())
print("wall clock", time.perf_counter() - t0)
