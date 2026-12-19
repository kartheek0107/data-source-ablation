"""kit_signal -- signal-processing / EM building blocks on top of blender_kit.

    surface_plot(...)     colour-mapped 3-D surface of REAL 2-D data (spectrogram, ambiguity/DD response, beam map,
                          loss landscape) inside an axis box, with a floor projection; returns tick/axis anchors
                          so ALL text goes in the vector overlay
    waterfall(...)        stacked 1-D spectra / time slices as filled ribbons (offset in depth)
    signal_ribbon(...)    a waveform drawn as a tube along a segment (time-domain signal, chirp, pulse train)
    radiation_lobe(...)   3-D antenna pattern from a gain function, colour-mapped by gain
    antenna_array(...)    patch-array board (UPA/ULA) -> element positions
Text never goes into the render: ticks/labels come from the returned anchors.
"""
import math
from mathutils import Vector
import blender_kit as bk


def axes_box(name, origin, size, ticks=None, color=None, r=2.6, tick_len=24.0, back_walls=True):
    """Three axis lines (x, y along the front/left floor edges, z up the back-left edge) plus ticks.
    ticks: {'x': [fractions 0..1], 'y': [...], 'z': [...]}.  Returns anchors: tick positions and axis label spots."""
    o = Vector(origin); sx, sy, sz = size; color = color or bk.srgb(38, 42, 50)
    m = bk.mat_emit(name + "_m", color, 1.0); grid = bk.mat_emit(name + "_g", bk.srgb(200, 206, 214), 1.0, alpha=0.8)
    X, Y, Z = Vector((sx, 0, 0)), Vector((0, sy, 0)), Vector((0, 0, sz))
    bk.sweep(name + "_x", [o, o + X], r, m, n=8); bk.sweep(name + "_y", [o, o + Y], r, m, n=8)
    bk.sweep(name + "_z", [o + Y, o + Y + Z], r, m, n=8)
    ticks = ticks or {"x": [0, 0.25, 0.5, 0.75, 1], "y": [0, 0.25, 0.5, 0.75, 1], "z": [0, 0.5, 1]}
    an = {}
    for f in ticks.get("x", []):
        p = o + X * f; bk.sweep(f"{name}_tx{f}", [p, p - Vector((0, tick_len, 0))], r * 0.8, m, n=6); an[f"x{int(f * 100)}"] = p - Vector((0, 2.6 * tick_len, 0))
        if back_walls:
            bk.sweep(f"{name}_gx{f}", [p + Y, p + Y + Z], r * 0.5, grid, n=6)
    for f in ticks.get("y", []):
        p = o + Y * f; bk.sweep(f"{name}_ty{f}", [p, p - Vector((tick_len, 0, 0))], r * 0.8, m, n=6); an[f"y{int(f * 100)}"] = p - Vector((2.6 * tick_len, 0, 0))
        if back_walls:
            bk.sweep(f"{name}_gy{f}", [p, p + Z], r * 0.5, grid, n=6)
    for f in ticks.get("z", []):
        p = o + Y + Z * f; bk.sweep(f"{name}_tz{f}", [p, p - Vector((tick_len, 0, 0))], r * 0.8, m, n=6); an[f"z{int(f * 100)}"] = p - Vector((2.6 * tick_len, 0, 0))
        if back_walls:
            bk.sweep(f"{name}_gz{f}", [p, p + X], r * 0.5, grid, n=6)
    if back_walls:
        wall = bk.mat_emit(name + "_wall", bk.srgb(244, 246, 249), 1.0, alpha=0.55)
        bk.mesh(name + "_wallb", [o + Y, o + Y + X, o + Y + X + Z, o + Y + Z], [(0, 1, 2, 3)], wall, smooth=False)
        bk.mesh(name + "_walll", [o, o + Y, o + Y + Z, o + Z], [(0, 1, 2, 3)], wall, smooth=False)
    an.update(xlabel=o + X * 0.5 - Vector((0, 5.5 * tick_len, 0)), ylabel=o + Y * 0.5 - Vector((5.5 * tick_len, 0, 0)),
              zlabel=o + Y + Z * 0.5 - Vector((5.5 * tick_len, 0, 0)), origin=o)
    bk.FRAME.extend([o - Vector((6 * tick_len, 6 * tick_len, 0)), o + X + Y + Z])
    return an


def surface_plot(name, Z, origin=(0, 0, 0), size=(1400, 1100, 520), z_range=None, cmap_name="viridis", upsample=3,
                 floor=False, axes=True, ticks=None, skirt=False):
    """3-D surface of real data inside an axis box.  Z[row=y, col=x].  floor=True adds a flat colour-mapped projection
    on the floor (good for smooth data that rarely sits at the floor value; otherwise the flat floor region hides it).
    Returns anchors (peak, ticks, axis label spots)."""
    o = Vector(origin); sx, sy, sz = size
    lift = 0.10 * sz if floor else 0.0
    ob, info = bk.heightfield(name, Z, (o.x, o.y, o.z + lift), (sx, sy, sz - lift), z_range=z_range, cmap_name=cmap_name,
                              upsample=upsample, skirt=skirt)
    if floor:
        fl, _ = bk.heightfield(name + "_floor", Z, (o.x, o.y, o.z + 1.0), (sx, sy, 0.001), z_range=z_range, cmap_name=cmap_name,
                               upsample=upsample, skirt=False, emission=0.35)
    an = axes_box(name + "_ax", o, size, ticks) if axes else {}
    an["peak"] = info["peak"]
    return an


def waterfall(name, rows, origin=(0, 0, 0), size=(1400, 1100, 380), z_range=None, cmap_name="viridis", fill_alpha=0.55, r=3.5):
    """Stacked 1-D curves (rows[k] = values along x) at increasing depth y; each a filled ribbon with a coloured edge."""
    o = Vector(origin); sx, sy, sz = size; n = len(rows)
    lo = z_range[0] if z_range else min(min(rw) for rw in rows); hi = z_range[1] if z_range else max(max(rw) for rw in rows)
    for k in reversed(range(n)):
        rw = rows[k]; m = len(rw); y = o.y + sy * k / max(n - 1, 1)
        pts = [Vector((o.x + sx * i / (m - 1), y, o.z + sz * min(max((v - lo) / (hi - lo), 0), 1))) for i, v in enumerate(rw)]
        col = bk.cmap(k / max(n - 1, 1), cmap_name)
        V = pts + [Vector((p.x, p.y, o.z)) for p in pts]
        F = [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)]
        bk.mesh(f"{name}_fill{k}", V, F, bk.mat_emit(f"{name}_fm{k}", bk.srgb(250, 251, 253), 1.0, alpha=fill_alpha), smooth=False)
        bk.sweep(f"{name}_line{k}", pts, r, bk.mat_pbr(f"{name}_lm{k}", col, rough=0.35, emission=col, estr=0.6), n=10)
    bk.FRAME.extend([o, o + Vector((sx, sy, sz))])


def signal_ribbon(name, values, p0, p1, amp, color, r=5.0, normal=(0, 0, 1)):
    """Waveform (list of samples, any length) drawn along p0->p1, displaced along `normal` by amp * value."""
    p0, p1 = Vector(p0), Vector(p1); nv = Vector(normal).normalized(); m = len(values)
    pts = [p0.lerp(p1, i / (m - 1)) + nv * amp * v for i, v in enumerate(values)]
    return bk.sweep(name, pts, r, bk.mat_pbr(name + "_m", color, rough=0.35, coat=0.3, emission=color, estr=0.5), n=10)


def radiation_lobe(name, center, gain_fn, scale=500.0, direction=(1, 0, 0), n_t=64, n_p=96, cmap_name="viridis", floor_db=-30.0):
    """3-D pattern r(theta, phi) = scale * g, with g = gain_fn(theta, phi) in dB (0 dB max), clipped at floor_db.
    theta measured from `direction`.  Coloured by gain."""
    c = Vector(center); d = Vector(direction).normalized(); x = d.orthogonal().normalized(); y = d.cross(x)
    V, F, C = [], [], []
    for it in range(n_t + 1):
        th = math.pi * it / n_t
        for ip in range(n_p):
            ph = 2 * math.pi * ip / n_p
            g = max(gain_fn(th, ph), floor_db); rr = scale * (g - floor_db) / (-floor_db)
            dirv = d * math.cos(th) + (x * math.cos(ph) + y * math.sin(ph)) * math.sin(th)
            V.append(c + dirv * rr); C.append(bk.cmap((g - floor_db) / (-floor_db), cmap_name))
    for it in range(n_t):
        for ip in range(n_p):
            a = it * n_p + ip; b = it * n_p + (ip + 1) % n_p
            F.append((a, b, b + n_p, a + n_p))
    ob = bk.mesh(name, V, F, bk.mat_attr(name + "_m", emission=0.25, alpha=0.92), smooth=True)
    bk._color_attr(ob, C)
    bk.FRAME.extend([c + d * scale, c - d * scale * 0.2, c + x * scale * 0.5, c - x * scale * 0.5])
    return ob


def array_factor_db(nx, ny, dx=0.5, dy=0.5, steer=(0.0, 0.0)):
    """Gain function (dB) of a uniform planar array steered to (theta0, phi0), for radiation_lobe (boresight = direction)."""
    t0, p0 = steer

    def g(th, ph):
        u = math.sin(th) * math.cos(ph) - math.sin(t0) * math.cos(p0); v = math.sin(th) * math.sin(ph) - math.sin(t0) * math.sin(p0)
        def af(n, d, w):
            s = math.sin(math.pi * d * w * n); q = n * math.sin(math.pi * d * w)
            return 1.0 if abs(q) < 1e-9 else abs(s / q)
        val = af(nx, dx, u) * af(ny, dy, v) * max(math.cos(th), 0.0) ** 0.5
        return 20 * math.log10(max(val, 1e-6))
    return g


def antenna_array(name, center, nx=8, ny=8, pitch=60.0, accent=None, board=True, normal_up=True):
    """Patch array on a PCB in the horizontal plane (boresight +z).  Returns element positions."""
    c = Vector(center); accent = accent or bk.srgb(196, 132, 84)
    if board:
        bk.box(name + "_pcb", c - Vector((0, 0, 8)), (nx * pitch + 60, ny * pitch + 60, 16), bk.mat_pbr(name + "_pcbm", bk.srgb(40, 88, 72), rough=0.45, coat=0.4), bevel=3)
    pos = [c + Vector(((i - (nx - 1) / 2) * pitch, (j - (ny - 1) / 2) * pitch, 2)) for i in range(nx) for j in range(ny)]
    bk.colored_boxes(name + "_patch", pos, [(pitch * 0.55, pitch * 0.55, 4)] * len(pos), [accent] * len(pos))
    bk.FRAME.extend([c + Vector((sx * nx * pitch / 2, sy * ny * pitch / 2, 0)) for sx in (1, -1) for sy in (1, -1)])
    return pos
