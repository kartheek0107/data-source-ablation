"""Step 4: figures at print size (IEEE column 3.5 in, page 7.16 in), Times 8 pt,
Paul Tol colour-blind-safe palette with distinct markers and line styles."""
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

FIG = C.ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
TOL = {"blue": "#0077BB", "cyan": "#33BBEE", "teal": "#009988", "orange": "#EE7733",
       "red": "#CC3311", "magenta": "#EE3377", "grey": "#BBBBBB", "black": "#000000"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

cmp_ = pd.read_csv(C.RES / "comparisons.csv")
extras = json.loads((C.RES / "extras.json").read_text())
sweep = pd.read_csv(C.RES / "forecast_quality_sweep.csv")
het = pd.read_csv(C.RES / "heterogeneity.csv")
sim = pd.read_csv(C.RES / "simulation_summary.csv")
simp = pd.read_csv(C.RES / "simulation_placebo_summary.csv")
plc = np.array(extras["placebo_gains"]["A3"] + extras["placebo_gains"]["A4"])
q95 = extras["placebo_q95"]
hgb = cmp_[cmp_.learner == "HGB"].set_index("cond")

# ---------------------------------------------------------------- Fig. 3
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.1), gridspec_kw={"width_ratios": [1, 1.6]})
bins = np.arange(np.floor(plc.min()) - 1, 8.5, 1.0)
ax[0].hist(plc, bins=bins, color=TOL["grey"], edgecolor="white", linewidth=0.5,
           label="placebo refits (A3, A4)")
ax[0].axvline(q95, color=TOL["black"], ls=":", label="placebo 95th pct.")
ax[0].axvline(C.SESOI, color=TOL["orange"], ls="--", label="SESOI")
ax[0].axvline(hgb.loc["A1", "gain_pct"], color=TOL["blue"], lw=1.6, label="A1 persistence")
ax[0].set_xlabel("Relative RMSE reduction (%)\n(a)")
ax[0].set_ylabel("Refits")
ax[0].legend(loc="upper right", handlelength=1.6)
ax[0].set_xlim(-7, 14)
ax[0].set_ylim(0, 14)

fg1 = np.array(json.loads(hgb.loc["A1", "fold_gain_pct"]) if isinstance(hgb.loc["A1", "fold_gain_pct"], str)
               else hgb.loc["A1", "fold_gain_pct"])
fg2 = np.array(json.loads(hgb.loc["A2", "fold_gain_pct"]) if isinstance(hgb.loc["A2", "fold_gain_pct"], str)
               else hgb.loc["A2", "fold_gain_pct"])
x = np.arange(12)
ax[1].axhspan(np.percentile(plc, 5), q95, color=TOL["grey"], alpha=0.35, lw=0, label="placebo 5-95%")
ax[1].axhline(0, color=TOL["black"], lw=0.5)
ax[1].plot(x, fg2, color=TOL["red"], marker="s", ms=3.5, ls="-", label="A2 oracle weather")
ax[1].plot(x, fg1, color=TOL["blue"], marker="o", ms=3.5, ls="--", label="A1 persistence weather")
ax[1].set_xticks(x, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax[1].set_ylabel("Relative RMSE reduction (%)")
ax[1].set_xlabel("Test month, 2012\n(b)")
ax[1].legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(w_pad=1.5)
fig.savefig(FIG / "fig2_placebo_folds.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Fig. 4
g = sweep.groupby("scale").gain_pct.agg(["mean", "min", "max"]).reset_index()
fig, ax = plt.subplots(figsize=(3.5, 2.1))
ax.fill_between(g.scale, g["min"], g["max"], color=TOL["cyan"], alpha=0.35, lw=0)
ax.plot(g.scale, g["mean"], color=TOL["teal"], marker="o", ms=3.5, label="noisy-oracle forecast")
ax.axhline(hgb.loc["A1", "gain_pct"], color=TOL["blue"], ls="--", label="persistence forecast (A1)")
ax.axhline(C.SESOI, color=TOL["orange"], ls="-.", label="SESOI")
ax.axhline(q95, color=TOL["black"], ls=":", label="placebo 95th pct.")
ax.set_xlabel(r"Forecast-error scale $k$ (1 = 1 $^\circ$C temperature error)")
ax.set_ylabel("Relative RMSE reduction (%)")
ax.set_ylim(-2, 36)
ax.legend(loc="upper right")
fig.savefig(FIG / "fig3_forecast_quality.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Fig. 5
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.2), gridspec_kw={"width_ratios": [1.05, 1]})
tests = [("naive_t", "Naive paired $t$", TOL["magenta"]), ("boot", "Block bootstrap", TOL["cyan"]),
         ("dm", "DM-HAC-HLN", TOL["blue"]), ("wilcoxon", "Wilcoxon (folds)", TOL["teal"])]
aa = sim[sim.setting == "AA"].iloc[0]
nn = sim[(sim.setting == "nested") & (sim.beta == 0)].iloc[0]
paa = simp[simp.setting == "AA"].iloc[0]
pnn = simp[(simp.setting == "nested") & (simp.beta == 0)].iloc[0]
labels = [t[1] for t in tests] + ["Placebo rank", "DM + placebo"]
v_aa = [aa[t[0]] for t in tests] + [paa.placebo, paa.dm_and_placebo]
v_nn = [nn[t[0]] for t in tests] + [pnn.placebo, pnn.dm_and_placebo]
yy = np.arange(len(labels))
se = np.sqrt(0.05 * 0.95 / 300)
ax[0].axvspan(0.05 - 1.96 * se, 0.05 + 1.96 * se, color=TOL["grey"], alpha=0.4, lw=0)
ax[0].axvline(0.05, color=TOL["black"], lw=0.6)
ax[0].barh(yy + 0.18, v_aa, height=0.34, color=TOL["orange"], label="A/A null")
ax[0].barh(yy - 0.18, v_nn, height=0.34, color=TOL["blue"], label=r"nested null ($\beta=0$)")
ax[0].set_yticks(yy, labels)
ax[0].invert_yaxis()
ax[0].set_xlabel("Rejection rate at nominal 5%\n(a)")
ax[0].legend(loc="lower right")
ax[0].set_xlim(0, 0.45)

ns = sim[sim.setting == "nested"]
mk = {"naive_t": "v", "boot": "D", "dm": "o", "wilcoxon": "^"}
ls = {"naive_t": ":", "boot": "-.", "dm": "-", "wilcoxon": "--"}
for t, lab, c in tests:
    ax[1].plot(ns.beta, ns[t], color=c, marker=mk[t], ms=3, ls=ls[t], label=lab)
pn = simp[simp.setting == "nested"]
ax[1].plot(pn.beta, pn.dm_and_placebo, color=TOL["red"], marker="s", ms=3, ls="-", lw=1.6, label="DM + placebo")
ax[1].plot(ns.beta, ns.practical, color=TOL["black"], marker="x", ms=3.5, ls="-", lw=0.8,
           label="DM + bound > SESOI")
ax[1].axhline(0.05, color=TOL["grey"], lw=0.6)
ax[1].set_xlabel(r"True weather effect $\beta$ (log scale per s.d.)" + "\n(b)")
ax[1].set_ylabel("Rejection rate")
ax[1].set_ylim(0, 1.02)
ax[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), ncol=1, fontsize=6.5)
fig.tight_layout(w_pad=1.2)
fig.savefig(FIG / "fig5_simulation.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Fig. 6
order = ["weathersit=1", "weathersit=2", "weathersit=3", "working day", "non-working day",
         "hour 00-05", "hour 06-09", "hour 10-15", "hour 16-19", "hour 20-23"]
nice = {"weathersit=1": "Clear / partly cloudy", "weathersit=2": "Mist / cloudy",
        "weathersit=3": "Light rain / snow", "working day": "Working day", "non-working day": "Non-working day",
        "hour 00-05": "00-05 h", "hour 06-09": "06-09 h", "hour 10-15": "10-15 h", "hour 16-19": "16-19 h",
        "hour 20-23": "20-23 h"}
fig, ax = plt.subplots(figsize=(3.5, 2.6))
yy = np.arange(len(order))
for cond, c, m, off in (("A2", TOL["red"], "s", -0.15), ("A1", TOL["blue"], "o", 0.15)):
    d = het[het.cond == cond].set_index("group").loc[order]
    ax.scatter(d.gain_pct, yy + off, color=c, marker=m, s=14, zorder=3,
               label="A2 oracle" if cond == "A2" else "A1 persistence")
    ax.hlines(yy + off, 0, d.gain_pct, color=c, lw=0.8)
ax.axvline(0, color=TOL["black"], lw=0.5)
ax.axvline(C.SESOI, color=TOL["orange"], ls="--", lw=0.8, label="SESOI")
ax.set_yticks(yy, [nice[o] for o in order])
ax.invert_yaxis()
for yv in (2.5, 4.5):
    ax.axhline(yv, color=TOL["grey"], lw=0.5)
ax.set_xlabel("Relative RMSE reduction vs. A0 (%)")
ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.savefig(FIG / "fig4_heterogeneity.pdf")
plt.close(fig)
print("figures written to", FIG)
