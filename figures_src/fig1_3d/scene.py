"""Fig. 1: the decision problem behind the data-source ablation (archetype A, city diorama).

Story (badges in the overlay):
  1 hourly demand y_t at bike-share docks
  2 what is known at the forecast origin o = t - 24 h: calendar and demand history (blue)
    and the candidate source, weather observed at o (orange, condition A1)
  3 tomorrow's weather at the target hour, known only to an oracle (ghost, A2, upper bound)
  4 placebo sources with no information: day-shuffled weather and noise (purple, A3/A4)
  5 leakage barrier: same-hour casual/registered counts and short lags are blocked (red, L1/L2)
  6 decision: the forecast drives overnight repositioning of bikes (teal)
    OCIO=ocio/config.ocio BKIT=kit blender -b -P scene.py -- out preview|final
"""
import math
import os
import random
import sys

sys.path.insert(0, os.environ["BKIT"])
import blender_kit as bk  # noqa: E402
import kit_compute as kc  # noqa: E402
from mathutils import Vector as V  # noqa: E402

out, mode = bk.parse_args()
bk.reset(5)
P = bk.PAL
rs = random.Random(3)
B = 300.0
frame = bk.Stage(size=2400, radius=190, rot=math.radians(45))
W = frame.to_world


def story(n, c, e=.35):
    return bk.mat_pbr(n, c, rough=.3, coat=.5, emission=c, estr=e)


blue, orange, teal, purple, red = [story("s_" + k, P[k]) for k in ("blue", "orange", "teal", "purple", "red")]
pale = bk.mat_pbr("pale", bk.srgb(248, 248, 249), rough=.5, coat=.2)
A = {}


def quad(a, c, b, n=60):
    return [a * (1 - t) ** 2 + c * 2 * t * (1 - t) + b * t * t for t in [i / n for i in range(n + 1)]]


def curve_arrow(name, pts, mat, r=11):
    d = (pts[-1] - pts[-3]).normalized()
    tip = pts[-1]
    base = tip - d * 6 * r
    body = [p for p in pts if (p - tip).length > 6 * r] + [base]
    bk.sweep(name, body, r, mat)
    bk.cone(name + "_h", base, tip, 2.5 * r, mat)


# ------------------------------------------------------------------ new models
def bike_dock(name, pos, yaw, n=6, accent=None, tier="hero"):
    """Bike-share dock: base slab, payment kiosk (accent screen), docking posts and bikes."""
    p = V(pos)
    M = bk.tier_mats(accent, tier)
    c, s = math.cos(yaw), math.sin(yaw)
    ax, ay = V((c, s, 0)), V((-s, c, 0))
    Lb = 84.0 * n
    bk.box(name + "_slab", p + V((0, 0, 6)), (Lb + 70, 150, 12), M[0], rot_z=yaw, bevel=3)
    bk.box(name + "_kiosk", p + ax * (Lb / 2 + 14) + V((0, 0, 80)), (40, 36, 150), M[0], rot_z=yaw, bevel=4)
    bk.box(name + "_screen", p + ax * (Lb / 2 + 14) - ay * 19 + V((0, 0, 118)), (28, 3, 40), M[1], rot_z=yaw)
    wheel = bk.mat_pbr(name + "_wh", bk.srgb(30, 32, 38), rough=.35, coat=.4)
    frame_m = M[1] if tier == "hero" else M[0]
    for k in range(n):
        q = p + ax * (-Lb / 2 + 42 + 84 * k)
        bk.box(f"{name}_post{k}", q + ay * 56 + V((0, 0, 34)), (12, 12, 56), M[0], rot_z=yaw, bevel=2)
        for side in (1, -1):
            wc = q + ay * (side * 32) + V((0, 0, 34))
            bk.lathe(f"{name}_w{k}{side}", wc - ax * 4, wc + ax * 4, [(0, 22), (.5, 28), (1, 22)], wheel, n=28)
        a, b_, c_, d_ = (q + ay * (-32) + V((0, 0, 34)), q + ay * 4 + V((0, 0, 70)), q + ay * 30 + V((0, 0, 34)),
                         q + ay * 22 + V((0, 0, 78)))
        bk.sweep(f"{name}_f{k}", [a, b_, c_], 5, frame_m, n=10)
        bk.sweep(f"{name}_g{k}", [b_, d_], 4.5, frame_m, n=10)
        bk.sweep(f"{name}_h{k}", [q + ay * 4 + V((0, 0, 34)), b_], 4.5, frame_m, n=10)
        bk.box(f"{name}_sad{k}", q + ay * (-4) + V((0, 0, 80)), (12, 24, 6), M[2], rot_z=yaw)
    bk.FRAME.extend([p + ax * sx * (Lb / 2 + 40) + ay * sy * 60 + V((0, 0, z)) for sx in (1, -1) for sy in (1, -1)
                     for z in (0, 130)])
    return dict(top=p + V((0, 0, 80)), kiosk=p + ax * (Lb / 2 + 10) + V((0, 0, 130)))


def weather_station(name, pos, H=300, accent=None):
    """Mast with anemometer cups, wind vane and a louvred instrument screen (accent band)."""
    p = V(pos)
    M = bk.tier_mats(accent)
    bk.box(name + "_base", p + V((0, 0, 8)), (90, 90, 16), M[0], bevel=3)
    bk.cylinder(name + "_mast", p, p + V((0, 0, H)), 11, M[0], r1=8)
    hub = p + V((0, 0, H))
    for k in range(3):
        a = 2 * math.pi * k / 3
        tip = hub + V((math.cos(a), math.sin(a), 0)) * 60
        bk.cylinder(f"{name}_arm{k}", hub, tip, 2.4, M[0])
        bk.sphere(f"{name}_cup{k}", tip, 15, M[1])
    bk.box(name + "_vane", hub + V((0, 0, 30)) + V((-22, 0, 0)), (60, 4, 18), M[0], bevel=1.5)
    scr = p + V((0, 0, H * 0.52))
    bk.cylinder(name + "_arm", p + V((0, 0, H * .52)), scr + V((60, 0, 0)), 5, M[0])
    bk.box(name + "_screen", scr + V((100, 0, 0)), (90, 90, 100), pale, bevel=5)
    bk.box(name + "_roof", scr + V((100, 0, 55)), (104, 104, 10), M[0], bevel=3)
    for j in range(4):
        bk.box(f"{name}_louv{j}", scr + V((100, -46, -34 + 20 * j)), (80, 3, 7), M[1])
    bk.box(name + "_sol", p + V((0, 0, H * .78)) + V((-36, 0, 0)), (54, 6, 40), bk.mat_grid_panel(
        name + "_solp", line=bk.srgb(160, 180, 210), fill=bk.srgb(30, 52, 96), cells=4, line_w=.06, fill_alpha=1), bevel=1)
    bk.FRAME.extend([p + V((sx * 60, sy * 60, z)) for sx in (1, -1) for sy in (1, -1) for z in (0, H + 40)])
    return dict(top=hub + V((0, 0, 30)), screen=scr + V((140, 0, 20)), mid=p + V((0, 0, H * .62)))


def cloud(name, c, scale, mat, seed=1):
    """Soft cloud as a metaball union (one smooth surface, no stacked shells)."""
    import bpy
    r = random.Random(seed)
    c = V(c)
    mb = bpy.data.metaballs.new(name)
    mb.resolution = 0.06 * scale
    mb.render_resolution = 0.04 * scale
    for dx, dy, dz, rr in [(0, 0, .1, 1.0), (-1.0, .1, -.15, .78), (1.0, -.05, -.18, .8), (-.45, .2, .42, .72),
                           (.5, .05, .38, .7), (0, -.3, -.2, .8), (1.6, 0, -.3, .55), (-1.6, .1, -.3, .55)]:
        e = mb.elements.new()
        e.co = (dx * scale, dy * scale, dz * scale)
        e.radius = rr * scale * (0.95 + 0.1 * r.random())
    ob = bpy.data.objects.new(name, mb)
    bk.coll().objects.link(ob)
    ob.location = c
    mb.materials.append(mat)
    bk.FRAME.extend([c + V((sx * 2.2 * scale, 0, sz * 1.2 * scale)) for sx in (1, -1) for sz in (1, -1)])


def van(name, pos, heading, L=250, accent=None):
    """Rebalancing van: cab, cargo box with accent stripe, bikes on a rear rack."""
    V_, F, Mi = [], [], []
    bk._box_into(V_, F, Mi, (0.30, 0, 0.20), (0.36, 0.42, 0.26), 0)            # cab lower
    bk._box_into(V_, F, Mi, (0.27, 0, 0.40), (0.26, 0.38, 0.16), 5)            # cab glass
    bk._box_into(V_, F, Mi, (-0.16, 0, 0.33), (0.60, 0.46, 0.50), 0)           # cargo box
    bk._box_into(V_, F, Mi, (-0.16, 0, 0.33), (0.604, 0.464, 0.07), 1)         # accent stripe
    for (x, y) in ((0.30, .22), (0.30, -.22), (-0.30, .22), (-0.30, -.22)):
        bk._box_into(V_, F, Mi, (x, y, 0.09), (0.17, 0.06, 0.17), 2)
    V_ = [(x * L, y * L, z * L) for (x, y, z) in V_]
    yaw = math.atan2(heading[1], heading[0])
    ob = bk._place(name, V_, F, Mi, pos, yaw, accent, "hero", smooth=False)
    bv = ob.modifiers.new("bevel", "BEVEL")
    bv.width = .02 * L
    bv.segments = 3
    bv.limit_method = "ANGLE"
    bk.FRAME.extend([V(pos) + V((dx, dy, .6)) * L for dx, dy in ((.6, 0), (-.6, 0), (0, .3), (0, -.3))])
    return dict(top=V(pos) + V((0, 0, .62 * L)), back=V(pos) - V((math.cos(yaw), math.sin(yaw), 0)) * .5 * L)


def calendar_page(name, pos, yaw, size=170, accent=None):
    """Upright calendar page: grid of days with a blue header (known in advance)."""
    p = V(pos)
    M = bk.tier_mats(accent)
    c, s = math.cos(yaw), math.sin(yaw)
    bk.box(name + "_back", p + V((0, 0, size / 2 + 10)), (size, 14, size), M[0], rot_z=yaw, bevel=4)
    n = -V((-s, c, 0))
    face = p + n * 7.5 + V((0, 0, size / 2 + 4))
    pl = bk.panel(name + "_grid", face, size * .8,
                  bk.mat_grid_panel(name + "_gm", line=bk.srgb(150, 160, 174), fill=bk.srgb(250, 250, 251), cells=6,
                                    line_w=.06, fill_alpha=1, highlight=P["blue"], hl_cell=(2, 3)))
    pl.rotation_euler = (math.radians(90), 0, yaw)
    bk.box(name + "_hdr", p + n * 8 + V((0, 0, size - 2)), (size * .9, 2, size * .16), M[1], rot_z=yaw)
    for k in (-1, 1):
        bk.cylinder(f"{name}_ring{k}", p + V((k * size * .25, 0, size + 4)) - n * 8, p + V((k * size * .25, 0, size + 4)) + n * 10, 5, M[2])
    bk.FRAME.extend([p + V((sx * size / 2, 0, z)) for sx in (1, -1) for z in (0, size + 20)])
    return dict(top=p + V((0, 0, size + 20)), face=face)


def shuffled_deck(name, pos, n=6, accent=None):
    """Stack of day-cards fanned at random angles: weather re-assigned to random days (placebo)."""
    p = V(pos)
    M = bk.tier_mats(accent)
    for k in range(n):
        a = math.radians(rs.uniform(-28, 28))
        off = V((rs.uniform(-14, 14), rs.uniform(-14, 14), 0))
        bk.box(f"{name}_c{k}", p + off + V((0, 0, 10 + 22 * k)), (230, 160, 13), pale if k % 2 else M[0], rot_z=a, bevel=3)
        bk.box(f"{name}_e{k}", p + off + V((0, 0, 10 + 22 * k + 7)), (230, 16, 3), M[1], rot_z=a)
    bk.FRAME.extend([p + V((sx * 90, sy * 70, z)) for sx in (1, -1) for sy in (1, -1) for z in (0, 15 * n + 20)])
    return dict(top=p + V((0, 0, 22 * n + 20)))


# ------------------------------------------------------------------ layout
srv_p = V((-120.0, -170.0, 0.0))
cal_p = V((-620.0, -640.0, 0.0))
sta_p = V((-960.0, -140.0, 0.0))
deck_p = V((-560.0, 420.0, 0.0))
dock1 = V((600.0, -560.0, 0.0))
dock2 = V((760.0, 440.0, 0.0))
dock3 = V((120.0, 760.0, 0.0))
van_p = V((150.0, -900.0, 0.0))
barrier_c = V((330.0, 150.0, 0.0))
cloud_c = V((560.0, 420.0, 600.0))
keep = ([(q.x, q.y, 240) for q in (srv_p, cal_p, sta_p, deck_p, dock1, dock2, dock3, van_p, barrier_c)]
        + bk.keepout_line(sta_p, srv_p, 120) + bk.keepout_line(dock1, srv_p, 120) + bk.keepout_line(dock2, barrier_c, 110))
stage = bk.stage_diorama("city", size=2400, radius=190, rot_deg=45, city_block=B, city_street=70, keepout=keep,
                         building_h=(25, 80), seed=8)

# forecasting server on a pale pad
bk.box("pad", srv_p + V((0, 0, 7)), (430, 330, 14), bk.mat_pbr("padm", bk.srgb(236, 238, 241), rough=.5), bevel=5, ground=True)
R1 = kc.rack("srv1", srv_p + V((-90, 0, 14)), h=430, w=150, d=210, units=9, accent=P["blue"], active={1, 2, 4, 5, 7})
R2 = kc.rack("srv2", srv_p + V((80, 0, 14)), h=430, w=150, d=210, units=9, accent=P["blue"], active={0, 3, 4, 6, 8})
srv_top = srv_p + V((0, 0, 460))
srv_in_l = srv_p + V((-170, 0, 260))
srv_in_r = srv_p + V((160, 0, 260))
cal = calendar_page("cal", cal_p, math.radians(20), accent=P["blue"])
sta = weather_station("wx", sta_p, H=420, accent=P["orange"])
deck = shuffled_deck("deck", deck_p, accent=P["purple"])
D1 = bike_dock("dock1", dock1, math.radians(60), n=6, accent=P["blue"])
D2 = bike_dock("dock2", dock2, math.radians(70), n=6, accent=P["blue"])
VAN = van("van", van_p, (1, 1, 0), accent=P["teal"])
cloud("cloud", cloud_c, 120, bk.mat_ghost("cloud_g"), seed=2)
for k, (dx, dy) in enumerate(((-110, 10), (-40, -20), (30, 0), (100, -15), (-75, 40), (65, 35))):
    top = cloud_c + V((1.6 * dx, dy, -150))
    bk.sweep(f"rain{k}", bk.resample(top, top + V((-16, 0, -170)), 10), 2.6,
             bk.mat_line(f"rainm{k}", P["ghost"], dash=26, duty=.55, alpha=.9))
# observed (yesterday's) weather: a small solid cloud above the station
cloud("cloud_obs", sta["top"] + V((60, 60, 190)), 75, bk.mat_pbr("cobs", bk.srgb(226, 230, 236), rough=.6, coat=.2), seed=5)

# ------------------------------------------------------------------ story elements
# 2 known at origin: weather at o (orange), calendar and demand history (blue)
curve_arrow("wx_in", quad(sta["screen"], (sta["screen"] + srv_in_l) / 2 + V((0, 0, 140)), srv_in_l), orange, r=11)
curve_arrow("cal_in", quad(cal["top"], (cal["top"] + srv_in_l) / 2 + V((0, 0, 110)), srv_in_l + V((0, -40, -60))), blue, r=8.5)
dem_from = D1["top"] + V((0, 0, 20))
curve_arrow("dem_in", quad(dem_from, (dem_from + srv_in_r) / 2 + V((0, 0, 230)), srv_in_r + V((0, -30, -40))), blue, r=11)
# 3 oracle: tomorrow's weather at t (ghost, dashed)
orc = quad(cloud_c + V((-150, 0, 40)), (cloud_c + srv_top) / 2 + V((0, 0, 240)), srv_top + V((40, 0, 10)), n=80)
bk.sweep("oracle", orc, 7, bk.mat_line("orcm", P["ghost"], dash=34, duty=.55))
bk.cone("oracle_h", orc[-1] + (orc[-4] - orc[-1]).normalized() * 40, orc[-1], 17, bk.mat_emit("orch", P["ghost"], 1.0))
# 4 placebo (purple, dashed)
plc = quad(deck["top"], (deck["top"] + srv_in_l) / 2 + V((80, 0, 200)), srv_p + V((-120, 60, 380)), n=70)
bk.sweep("placebo", plc, 8.5, bk.mat_line("plcm", P["purple"], dash=30, duty=.55))
bk.cone("placebo_h", plc[-1] + (plc[-4] - plc[-1]).normalized() * 38, plc[-1], 20, bk.mat_emit("plch", P["purple"], 1.0))
# 5 leakage barrier: translucent red wall; same-hour counts stopped at it
bdir = (srv_p - dock2).normalized()
byaw = math.radians(-12)
bk.box("barrier", barrier_c + V((0, 0, 170)), (330, 10, 340), bk.mat_emit("barm", P["red"], .6, alpha=.16), rot_z=byaw)
bk.box("barrier_top", barrier_c + V((0, 0, 342)), (334, 12, 8), red, rot_z=byaw)
for k in (-1, 1):
    bk.box(f"barrier_post{k}", barrier_c + V((math.cos(byaw), math.sin(byaw), 0)) * 166 * k + V((0, 0, 172)),
           (12, 12, 344), red, rot_z=byaw)
leak_from = D2["kiosk"] + V((0, 0, 10))
leak_to = barrier_c + V((0, 0, 230)) - bdir * 14
bk.sweep("leak", bk.resample(leak_from, leak_to, 10), 5, bk.mat_line("leakm", P["red"], dash=26, duty=.55))
bk.sphere("leak_x", leak_to, 15, bk.mat_emit("lx", P["red"], 1.3))
# 6 decision: forecast -> overnight repositioning van -> dock
fc_from = srv_p + V((120, -120, 220))
curve_arrow("decide", quad(fc_from, (fc_from + VAN["top"]) / 2 + V((60, 0, 180)), VAN["top"] + V((-20, 10, 30))), teal, r=11)
bk.dotted("van_path", VAN["back"].lerp(D1["top"], 0.0) + V((60, 60, 30)), D1["top"] + V((-120, -120, -40)),
          step=30, r=6, color=P["teal"])
# context: two trips between docks (mist trails)
for k, (a, b) in enumerate(()):
    pts = bk.arc_link_pts(a + V((0, 0, 40)), b + V((0, 0, 40)), lift=.12)
    bk.sweep(f"trip{k}", pts, 2.6, bk.mat_line(f"tripm{k}", bk.srgb(150, 160, 174), dash=20, duty=.5))
for i, (xy, hd) in enumerate((((-560, -1100), (1, 1, 0)), ((1150, -120), (1, -1, 0)), ((-1000, 600), (1, -1, 0)))):
    bk.car(f"ctx{i}", V((xy[0], xy[1], 0)), hd, L=150, tier="context")

# ------------------------------------------------------------------ camera, light, render
cam = bk.camera(target=(0, -60, 150), elevation=36, dist=6600)
bk.lighting()
bk.render_settings(mode, aspect=1.8)
bk.autoframe(cam, bk.frame_points())
bk.export_anchors(cam, {
    "srv": srv_top, "srvbody": srv_p + V((0, -110, 230)), "cal": cal["top"], "sta": sta["top"], "stascr": sta["screen"],
    "deck": deck["top"], "dock1": D1["top"], "dock2": D2["top"], "kiosk2": D2["kiosk"],
    "van": VAN["top"], "cloud": cloud_c + V((0, 0, 120)), "cloudl": cloud_c + V((-180, 0, 0)), "barrier": barrier_c + V((0, 0, 350)),
    "leakx": leak_to, "wxmid": quad(sta["screen"], (sta["screen"] + srv_in_l) / 2 + V((0, 0, 140)), srv_in_l)[30],
    "demmid": quad(dem_from, (dem_from + srv_in_r) / 2 + V((0, 0, 230)), srv_in_r)[30], "orcmid": orc[40],
    "plcmid": plc[35], "decmid": quad(fc_from, (fc_from + VAN["top"]) / 2 + V((60, 0, 180)), VAN["top"])[30],
    "obs": sta["top"] + V((60, 60, 290)),
}, f"{out}/anchors_{mode}.json")
bk.render(f"{out}/render_{mode}.png")
