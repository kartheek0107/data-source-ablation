"""Fig. 2: experimental architecture of the data-source ablation, drawn as a multi-panel systems-paper
figure. (a) the real feature code and its availability check, (b) pilot baseline rule and forward-
chaining folds, (c) ablation lanes into one learner, (d) the statistics code, (e) decision gates.
Units pt (516 pt = IEEE double column). Build: python3 make_fig2.py fig2.svg; see build.sh."""
import math
import sys

from sk import *

OUT = sys.argv[1] if len(sys.argv) > 1 else "fig2.svg"
W, H = 516, 340
B = []
add = B.append
TS, BS, CS = 8.0, 6.4, 5.9          # title, body, code sizes
CW = width("0", CS, "mono")        # mono char width


def title(x, y, s):
    add(T(x, y, s, TS, w=700))


def tag(x, y, s, anchor="end", size=6.4):
    add(T(x, y, s, size, w=700, color="tag", anchor=anchor))


# =============================================================== (a) code + availability check
AX, AY, AW, AH = 4, 4, 194, 332
add(rect(AX, AY, AW, AH, "none", "ink", 1.0))
title(AX + 5, AY + 10.5, "(a) Feature Code and Availability")
code = [
    "[c=cm]# forecast for hour t, issued at o = t-24 h[/c]",
    "h = [c=num]24[/c]",
    "X[[c=st]\"hr\"[/c]] = [c=fn]calendar[/c](t).hour",
    "X[[c=st]\"lag24\"[/c]] = cnt.[c=fn]shift[/c](h)",
    "X[[c=st]\"lag168\"[/c]] = cnt.[c=fn]shift[/c]([c=num]168[/c])",
    "X[[c=st]\"wp_temp\"[/c]] = temp.[c=fn]shift[/c](h)  [c=cm]# A1[/c]",
    "X[[c=st]\"wo_temp\"[/c]] = temp            [c=cm]# A2[/c]",
    "X[[c=st]\"casual\"[/c]] = casual           [c=cm]# L1[/c]",
    "X[[c=st]\"lag1\"[/c]] = cnt.[c=fn]shift[/c]([c=num]1[/c])     [c=cm]# L2[/c]",
    "[c=kw]keep[/c] = [c=fn]avail_time[/c](X) <= t - h",
]
for k, ln in enumerate(code):
    yy = AY + 22 + k * 8.4
    add(T(AX + 5, yy, f"{k + 1:02d}:", CS, "mono", color="green"))
    add(T(AX + 5 + 4 * CW, yy, ln, CS, "mono", maxw=AW - 10 - 4 * CW))
add(line([(AX, AY + 108), (AX + AW, AY + 108)], "dash", 0.7, dash="2.5 1.6"))

blocks = [("calendar:", "yellow", ["hr, weekday, workingday,", "holiday, sin/cos(day of year)"], "CAL", True),
          ("demand.history:", "green_f", ["cnt.shift(24), cnt.shift(168),", "mean_24h(cnt) at o"], "LAG", True),
          ("weather.at.origin:", "peach", ["temp, hum, wind, sit @ t-24h"], "A1", True),
          ("weather.at.hour_t:", "sky", ["temp, hum, wind, sit @ t"], "A2", False),
          ("leakage.probes:", "pink", ["casual, registered @ t", "cnt.shift(1), cnt.shift(2)"], "L1,L2", False)]
bx, bw = AX + 30, AW - 36
yy = AY + 118
spine_top, spine = yy + 9, []
for lab, fill, lines, tg, ok in blocks:
    add(T(bx + 2, yy + 5.2, lab, CS, "mono", color="cm"))
    h = 4.5 + 8.4 * len(lines)
    add(rect(bx, yy + 7.5, bw, h, fill, "ink", 0.8, rx=3))
    for j, ln in enumerate(lines):
        add(T(bx + 4, yy + 7.5 + 7.6 + j * 8.4, ln, CS, "mono", maxw=bw - 32))
    tag(bx + bw - 4, yy + 7.5 + 7.8, tg)
    spine.append((yy + 7.5 + h / 2, ok))
    yy += 7.5 + h + 6.5
sx = AX + 13
add(line([(sx, spine_top - 2), (sx, spine[-1][0])], "ink", 0.8))
add(T(AX + 7.5, (spine_top + spine[-1][0]) / 2, "available at origin *o* ?", 5.9, color="gray", anchor="middle", rot=-90))
for yb, ok in spine:
    add(arrow([(sx, yb), (bx - 0.6, yb)], "ink", 0.8))
    add(T(sx + 3, yb - 2.2, "**T**" if ok else "**F**", 6.2, color="green" if ok else "red"))
ny = yy + 4
for k, s in enumerate(["**T**: admissible at the origin, may enter a model",
                       "**F**: A2 only as an oracle upper bound;",
                       "      L1, L2 only as leakage probes",
                       "baseline B^{*} = CAL, chosen by the pilot rule in (b)"]):
    add(T(AX + 6, ny + k * 8.2, s, 5.9, color="ink" if k != 3 else "tag", w=400 if k != 3 else 700, maxw=AW - 10))

# =============================================================== right column frame
RX, RW = 204, 308
add(rect(RX, 4, RW, 332, "none", "dash", 0.8, dash="3 2"))
P = {"b": (4, 92), "c": (92, 170), "d": (170, 252), "e": (252, 336)}
for k in ("c", "d", "e"):
    add(line([(RX, P[k][0]), (RX + RW, P[k][0])], "dash", 0.8, dash="3 2"))

# =============================================================== (b) pilot + folds
y0 = P["b"][0]
title(RX + 5, y0 + 10.5, "(b) Pilot Rule and Forward-Chaining Folds")
lx, ly = RX + 8, y0 + 17
add(rect(lx, ly, 11, 7, hatch=True, stroke="ink", sw=0.6))
add(T(lx + 14, ly + 5.8, "24 h purge gap", BS))
lx2 = lx + 14 + width("24 h purge gap", BS) + 10
add(rect(lx2, ly, 11, 7, (222, 230, 238), "ink", 0.6))
add(T(lx2 + 14, ly + 5.8, "training data", BS))
lx3 = lx2 + 14 + width("training data", BS) + 10
add(rect(lx3, ly, 11, 7, "sky", "ink", 0.6))
add(T(lx3 + 14, ly + 5.8, "scored test month", BS))
t0, y2011 = RX + 24, 40
mw = 10.6
x2012 = t0 + y2011
rows = [(0, "F1"), (1, "F2"), (None, ""), (11, "F12")]
for r, (m, lab) in enumerate(rows):
    yy = y0 + 30 + r * 10.5
    if m is None:
        add(T(x2012 + 3 * mw, yy + 7, "⋮", 7, anchor="middle", color="gray"))
        continue
    add(T(RX + 7, yy + 6.3, lab, BS, w=700))
    end = x2012 + m * mw
    add(rect(t0, yy, end - t0 - 3.2, 8, (222, 230, 238), "ink", 0.6))
    add(rect(end - 3.2, yy, 3.2, 8, hatch=True, stroke="ink", sw=0.6))
    add(rect(end, yy, mw, 8, "sky", "ink", 0.6))
    add(T(end + mw / 2, yy + 6.1, "JFMAMJJASOND"[m], 5.6, w=700, color="tag", anchor="middle"))
axy = y0 + 76
add(arrow([(t0, axy), (x2012 + 12 * mw + 14, axy)], "ink", 0.9))
add(T(x2012 + 12 * mw + 14, axy + 8.5, "**Time**", 6.8, anchor="end"))
for xx_, s in ((t0 + y2011 / 2, "2011"), (x2012 + 6 * mw, "2012")):
    add(T(xx_, axy + 8.5, s, BS, anchor="middle", color="gray"))
add(line([(x2012, axy - 2), (x2012, axy + 2)], "ink", 0.8))
px, pw = RX + 208, 94
add(rect(px, y0 + 16, pw, 12, "white", "ink", 0.9))
add(T(px + pw / 2, y0 + 24.6, "*Pilot 2011 (6 folds)*", 6.6, w=700, anchor="middle"))
add(rect(px, y0 + 28, pw, 46, "white", "ink", 0.9))
add(T(px + 5, y0 + 36.5, "baseline", 5.9, color="gray"))
add(T(px + pw - 5, y0 + 36.5, "RMSE", 5.9, color="gray", anchor="end"))
for k, (nm, fill, v, win) in enumerate([("CAL", "yellow", "71.1", True), ("CAL+LAG", "green_f", "79.8", False),
                                        ("CAL+LAG/level", "green_f", "79.6", False)]):
    yy = y0 + 40 + k * 11
    add(rect(px + 4, yy, pw - 8, 9, fill, "ink", 0.6, rx=1.5))
    add(T(px + 7, yy + 6.6, nm, 6.0, w=700, color="tag"))
    add(T(px + pw - 19, yy + 6.6, v, 6.0, w=700 if win else 400, anchor="end"))
    if win:
        add(checkmark(px + pw - 10, yy + 4.6, 2.4))
add(T(px + pw / 2, y0 + 85, "lowest pilot RMSE → B^{*}", 6.0, anchor="middle", it=True))

# =============================================================== (c) ablation lanes
y0 = P["c"][0]
title(RX + 5, y0 + 10.5, "(c) Ablation Lanes, One Learner with Fixed Settings")
lanes = [("A0", []), ("A1", [("W@o", "peach", False)]), ("A2", [("W@t", "sky", False)]),
         ("A3", [("W shuffled ×20", "lilac", True)]), ("A4", [("AR(1) noise ×20", "lilac", False)])]
lx0, cal_w = RX + 22, 24
HX = RX + 150
for k, (lid, extra) in enumerate(lanes):
    yy = y0 + 17 + k * 11
    add(T(RX + 7, yy + 6.8, lid, BS, w=700))
    add(rect(lx0, yy, cal_w, 9, "yellow", "ink", 0.7, rx=1.5))
    add(T(lx0 + cal_w / 2, yy + 6.6, "CAL", 5.8, w=700, color="tag", anchor="middle"))
    xe = lx0 + cal_w
    for nm, fill, hat in extra:
        wbox = width(nm, 5.8, w=700) + 8
        add(rect(xe + 1.5, yy, wbox, 9, fill, "ink", 0.7, rx=1.5))
        if hat:
            add(rect(xe + 1.5, yy, wbox, 9, hatch=True, stroke=None, op=0.35))
        add(T(xe + 1.5 + wbox / 2, yy + 6.6, nm, 5.8, w=700, color="tag", anchor="middle"))
        xe += 1.5 + wbox
    add(arrow([(xe + 1, yy + 4.5), (HX - 0.6, yy + 4.5)], "ink", 0.7, dash="2 1.4", L=3.4, Wd=2.6))
add(rect(HX, y0 + 15, 34, 57, "beige", "ink", 0.9, rx=3))
for k, s in enumerate(["**HGB**", "Poisson", "500 iter.", "same for", "all lanes"]):
    add(T(HX + 17, y0 + 26 + k * 9.6, s, 6.0, anchor="middle"))
ex = HX + 34
add(arrow([(ex, y0 + 32), (ex + 18, y0 + 32)], "ink", 0.9))
add(rect(ex + 18, y0 + 22, 46, 20, "white", "ink", 0.8, rx=2))
add(T(ex + 41, y0 + 30.5, "hourly errors", 5.9, anchor="middle"))
add(T(ex + 41, y0 + 38.5, "*e*_{t}, 8,734 h", 5.9, anchor="middle"))
add(arrow([(ex, y0 + 58), (ex + 18, y0 + 58)], "ink", 0.9, dash="2 1.4"))
add(T(ex + 2, y0 + 55, "A3, A4", 5.6, w=700, color="purple"))
hx0, hy0, hw, hh = ex + 22, y0 + 48, 50, 18
hs = [2, 4, 7, 11, 13, 12, 9, 6, 3, 2]
bwid = hw / len(hs)
for k, v in enumerate(hs):
    add(rect(hx0 + k * bwid, hy0 + hh - v * 1.3, bwid, v * 1.3, "lilac", "ink", 0.4))
add(line([(hx0 - 2, hy0 + hh), (hx0 + hw + 2, hy0 + hh)], "ink", 0.6))
qx = hx0 + 8.6 * bwid
add(line([(qx, hy0 - 2), (qx, hy0 + hh)], "red", 0.8, dash="1.5 1"))
add(T(qx + 1.5, hy0 + 2.5, "*q*_{95}", 6.0, color="red"))
add(T(hx0 + hw / 2, hy0 + hh + 7.5, "40 placebo gains", 5.8, anchor="middle", it=True))

# =============================================================== (d) statistics code
y0 = P["d"][0]
title(RX + 5, y0 + 10.5, "(d) Statistical Comparison (simplified from common.py)")
cx, cw_, cy = RX + 8, 196, y0 + 16
stats_code = [
    "d   = e_A0**2 - e_T**2       [c=cm]# hourly loss diff.[/c]",
    "dm  = [c=fn]dm_test[/c](e_A0, e_T, h=[c=num]24[/c], L=[c=num]168[/c])",
    "p   = [c=fn]holm[/c]({A1..A4: dm.p})  [c=cm]# family[/c]",
    "g   = [c=num]100[/c]*([c=num]1[/c] - [c=fn]rmse[/c](e_T)/[c=fn]rmse[/c](e_A0))",
    "ci  = [c=fn]block_bootstrap_gain[/c](..., block=[c=num]168[/c])",
    "w   = [c=fn]wilcoxon[/c](monthly_rmse_diff)  [c=cm]# 12[/c]",
    "q95 = [c=fn]percentile[/c](g_placebo, [c=num]95[/c])",
]
add(rect(cx, cy, cw_, 9.0 * len(stats_code) + 5, "peach", "ink", 0.8, rx=4))
for k, ln in enumerate(stats_code):
    add(T(cx + 5, cy + 9.2 + k * 9.0, ln, 5.7, "mono", maxw=cw_ - 9))
sx0, sy0, sw_ = RX + 214, y0 + 18, 88
add(rect(sx0 - 4, y0 + 15, sw_ + 8, 62, "white", "ink", 0.8))
add(T(sx0 + sw_ / 2, y0 + 23.5, "*d*_{t} is autocorrelated", 6.0, anchor="middle", w=700))
pts, v = [], 0.0
for i in range(60):
    v = 0.82 * v + 0.33 * math.sin(i * 1.7) + 0.35 * math.sin(i * 0.37)
    pts.append((sx0 + i * sw_ / 59, sy0 + 25 - v * 7))
add(line([(sx0, sy0 + 25), (sx0 + sw_, sy0 + 25)], "lgray", 0.5))
add(line(pts, "blue", 0.8))
add(line([(sx0 + 18, sy0 + 40), (sx0 + 46, sy0 + 40)], "ink", 0.7))
for xx_ in (sx0 + 18, sx0 + 46):
    add(line([(xx_, sy0 + 37.5), (xx_, sy0 + 42.5)], "ink", 0.7))
add(T(sx0 + 32, sy0 + 50, "HAC window *L* = 168 h", 5.9, anchor="middle"))
add(T(sx0 + sw_ / 2, sy0 + 57.5, "+ refit-level checks", 5.9, anchor="middle", it=True))

# =============================================================== (e) decision gates
y0 = P["e"][0]
title(RX + 5, y0 + 10.5, "(e) Decision Gates")
gx = [RX + 70, RX + 104, RX + 138, RX + 172]
gl = ["*p*_{Holm}<0.05", "ℓ > δ=3%", "ĝ > *q*_{95}", "NB > 0"]
gy0, gy1 = y0 + 20, y0 + 70
for x_, s in zip(gx, gl):
    add(rect(x_ - 1.6, gy0 + 6, 3.2, gy1 - gy0 - 6, (120, 120, 120), None))
    add(T(x_, gy0 + 3, s, 5.6, anchor="middle", w=700))
ty2 = y0 + 54
add(rect(RX + 8, ty2 - 6, 42, 12, "sky", "ink", 0.8, rx=2))
add(T(RX + 29, ty2 + 2.2, "A2 31.8%", 6.0, w=700, color="tag", anchor="middle"))
add(arrow([(RX + 50, ty2), (RX + 196, ty2)], "ink", 0.9))
for x_ in gx:
    add(tick(x_, ty2))
ty1 = y0 + 35
add(rect(RX + 8, ty1 - 6, 42, 12, "peach", "ink", 0.8, rx=2))
add(T(RX + 29, ty1 + 2.2, "A1 0.3%", 6.0, w=700, color="tag", anchor="middle"))
add(arrow([(RX + 50, ty1), (gx[0] - 4.5, ty1)], "ink", 0.9))
add(xmark(gx[0], ty1))
add(rect(gx[0] + 5.5, ty1 - 5.5, width("inconclusive, not adopted", 6.0, w=700) + 4, 10, "white", None))
add(T(gx[0] + 7.5, ty1 + 2.2, "inconclusive, not adopted", 6.0, color="red", w=700))
add(arrow([(RX + 8, y0 + 76), (RX + 196, y0 + 76)], "ink", 0.9))
add(T(RX + 196, y0 + 83, "**Gates**", 6.8, anchor="end"))
vx, vw = RX + 212, 92
add(rect(vx, y0 + 16, vw, 62, "mustard", "ink", 1.0, rx=6))
for k, s in enumerate(["Adopt a source only", "if it passes all four", "gates and its cost;", "A2 passes: a real",
                       "forecast feed is", "worth testing"]):
    add(T(vx + vw / 2, y0 + 27 + k * 9.0, s, 6.2, w=700, color="tag", anchor="middle", maxw=vw - 6))

open(OUT, "w").write(svg(W, H, "".join(B), "Experimental architecture of the data-source ablation"))
print("wrote", OUT, "| overflow:", OVERFLOW if OVERFLOW else "none")
