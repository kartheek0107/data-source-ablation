"""kit_compute -- computer-architecture / HPC / FPGA / CGRA building blocks on top of blender_kit.

    package(...)          chip package: substrate + BGA balls + silicon die (+ optional lid)    -> die rect, top z
    tile_array(...)       grid of tiles on a die (CLB/DSP/BRAM columns, PEs, cores, cache banks) -> {(i,j): top xyz}
    mesh_links(...)       NoC / CGRA neighbour interconnect between tiles (mesh or torus)
    dfg(...)              data-flow graph: coloured nodes + curved arrows (mapping source)
    time_layers(...)      copies of a 2-D array stacked in z = time steps (modulo schedule, pipelining)
    hbm_stack(...)        stacked memory dies on a base die (2.5D/3D integration)
    rack(...)             server rack with blades and status LEDs (accent = active job)
    topology(...)         node positions + edges for fat_tree / mesh2d / torus2d / torus3d / dragonfly
Colour roles: compute/active = blue; memory = teal; data movement = orange; control/config = purple;
idle/context = light grey; hot spot / congestion = red.
"""
import math
from mathutils import Vector
import blender_kit as bk

SILICON = None


def mats():
    global SILICON
    if SILICON is None:
        SILICON = dict(
            si=bk.mat_pbr("k_si", bk.srgb(52, 58, 74), rough=0.22, metal=0.3, coat=0.7, spec=0.8),     # die
            sub=bk.mat_pbr("k_sub", bk.srgb(54, 84, 72), rough=0.5, coat=0.3),                         # organic substrate
            ball=bk.mat_pbr("k_ball", bk.srgb(200, 202, 206), rough=0.25, metal=1.0),                  # solder balls
            lid=bk.mat_pbr("k_lid", bk.srgb(176, 180, 188), rough=0.3, metal=0.9),
            tile=bk.mat_pbr("k_tile", bk.srgb(206, 212, 222), rough=0.4, coat=0.3),                    # idle tile
            interposer=bk.mat_pbr("k_interposer", bk.srgb(122, 128, 148), rough=0.3, metal=0.4, coat=0.5),
        )
    return SILICON


def package(name, center=(0, 0, 0), size=(1400, 1400), die=(900, 900), sub_h=60.0, die_h=26.0, bga=True, lid=False):
    """Flip-chip package.  Returns dict(die_top, die_rect=(x0,y0,x1,y1), sub_top)."""
    c = Vector(center); M = mats()
    bk.box(name + "_sub", c + Vector((0, 0, sub_h / 2 + 18)), (size[0], size[1], sub_h), M["sub"], bevel=4)
    if bga:
        n = 12; pts = []
        for i in range(n):
            for j in range(n):
                pts.append(c + Vector(((i - (n - 1) / 2) * size[0] / n * 0.92, (j - (n - 1) / 2) * size[1] / n * 0.92, 10)))
        bk.colored_spheres(name + "_bga", pts, 0.022 * size[0], [bk.srgb(200, 202, 206)] * len(pts), 12, 6, emission=0.0)
    sub_top = c.z + 18 + sub_h
    bk.box(name + "_die", Vector((c.x, c.y, sub_top + die_h / 2)), (die[0], die[1], die_h), M["si"], bevel=2)
    if lid:
        bk.box(name + "_lid", Vector((c.x, c.y, sub_top + die_h + 30)), (die[0] * 1.15, die[1] * 1.15, 24), M["lid"], bevel=4)
    bk.FRAME.extend([c + Vector((sx * size[0] / 2, sy * size[1] / 2, z)) for sx in (1, -1) for sy in (1, -1) for z in (0, sub_top - c.z + die_h)])
    return dict(die_top=sub_top + die_h, sub_top=sub_top, die_rect=(c.x - die[0] / 2, c.y - die[1] / 2, c.x + die[0] / 2, c.y + die[1] / 2))


def tile_array(name, center, nx, ny, pitch, tile=0.82, height=14.0, z=0.0, kind_fn=None, kind_colors=None, bevel=2.0):
    """Grid of tiles.  kind_fn(i, j) -> key into kind_colors (linear RGBA); default all idle.  Returns {(i,j): top xyz}.
    FPGA idiom: kind_fn = lambda i, j: 'dsp' if i % 6 == 2 else 'bram' if i % 6 == 4 else 'clb'."""
    c = Vector(center); kind_colors = kind_colors or {}
    idle = bk.srgb(206, 212, 222)
    cs, ss, cols, tops = [], [], [], {}
    for i in range(nx):
        for j in range(ny):
            p = Vector((c.x + (i - (nx - 1) / 2) * pitch, c.y + (j - (ny - 1) / 2) * pitch, z + height / 2))
            k = kind_fn(i, j) if kind_fn else None
            cs.append(p); ss.append((pitch * tile, pitch * tile, height)); cols.append(kind_colors.get(k, idle))
            tops[(i, j)] = p + Vector((0, 0, height / 2))
    bk.colored_boxes(name, cs, ss, cols, bevel=bevel)
    bk.FRAME.extend([c + Vector((sx * nx * pitch / 2, sy * ny * pitch / 2, z)) for sx in (1, -1) for sy in (1, -1)])
    return tops


def mesh_links(name, tops, nx, ny, r=4.0, color=None, torus=False, lift=6.0):
    """Neighbour interconnect between tile tops (2-D mesh; torus adds wrap-around arcs)."""
    color = color or bk.srgb(150, 160, 174); m = bk.mat_emit(name + "_m", color, 1.0)
    for (i, j), p in tops.items():
        for (di, dj) in ((1, 0), (0, 1)):
            q = tops.get((i + di, j + dj))
            if q is not None:
                bk.sweep(f"{name}_{i}_{j}_{di}", [p + Vector((0, 0, lift)), q + Vector((0, 0, lift))], r, m, n=8)
            elif torus:
                q = tops[((i + di) % nx, (j + dj) % ny)]
                bk.sweep(f"{name}_w{i}_{j}_{di}", bk.arc_link_pts(p + Vector((0, 0, lift)), q + Vector((0, 0, lift)), lift=0.12, n=40), r * 0.8, m, n=8)


def dfg(name, nodes, edges, colors=None, node_r=26.0, r=5.0, lift=0.18, edge_color=None):
    """Data-flow graph.  nodes: {id: xyz}; edges: [(a, b)]; colors: {id: linear RGBA} (match the mapped tiles!)."""
    edge_color = edge_color or bk.srgb(70, 78, 92)
    em = bk.mat_pbr(name + "_em", edge_color, rough=0.4, coat=0.3)
    ids = list(nodes)
    bk.colored_spheres(name + "_nodes", [nodes[k] for k in ids], node_r, [(colors or {}).get(k, bk.PAL["blue"]) for k in ids], 24, 12, emission=0.3)
    for a, b in edges:
        pa, pb = Vector(nodes[a]), Vector(nodes[b]); u = (pb - pa).normalized()
        pts = bk.arc_link_pts(pa + u * node_r * 1.1, pb - u * node_r * 1.1, lift=lift, n=40)
        tip = pts[-1]; base = pts[-1] - (pts[-1] - pts[-4]).normalized() * 4.5 * r
        k = len(pts) - 1
        while k > 0 and (pts[k] - tip).length < 4.5 * r:
            k -= 1
        bk.sweep(f"{name}_e{a}{b}", pts[:k + 1] + [base], r, em, n=10)
        bk.cone(f"{name}_h{a}{b}", base, tip, 2.4 * r, em)
    bk.FRAME.extend([Vector(p) for p in nodes.values()])


def time_layers(name, build_fn, n_layers, dz, z0=0.0, ghost_alpha=0.30):
    """Stack n copies of a 2-D architecture in z (time steps).  build_fn(name, z, k) draws layer k at height z and
    returns its anchors.  Layers other than the current one should be drawn with context colours by build_fn."""
    return [build_fn(f"{name}_t{k}", z0 + k * dz, k) for k in range(n_layers)]


def plane_frame(name, center, sx, sy, z, color=None, r=3.0, fill_alpha=0.06):
    """Thin outlined translucent plane (marks a time step / layer / abstraction level)."""
    c = Vector((center[0], center[1], z)); color = color or bk.srgb(150, 160, 174)
    corners = [c + Vector((dx * sx / 2, dy * sy / 2, 0)) for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    bk.mesh(name + "_fill", corners, [(0, 1, 2, 3)], bk.mat_emit(name + "_fm", color, 1.0, alpha=fill_alpha), smooth=False)
    bk.sweep(name + "_edge", corners + [corners[0]], r, bk.mat_emit(name + "_em", color, 1.0, alpha=0.9), n=8, caps=False)
    bk.FRAME.extend(corners)
    return corners


def hbm_stack(name, pos, w=260.0, d=200.0, layers=8, layer_h=14.0, gap=3.0, accent=None):
    """Stacked DRAM dies on a base logic die (teal accent on the top die)."""
    p = Vector(pos); accent = accent or bk.PAL["teal"]; M = mats()
    bk.box(name + "_base", p + Vector((0, 0, layer_h / 2)), (w * 1.04, d * 1.04, layer_h), M["si"], bevel=1.5)
    for k in range(1, layers + 1):
        z = k * (layer_h + gap) + layer_h / 2
        m = bk.tier_mats(accent)[1] if k == layers else bk.mat_pbr(f"{name}_l{k}", bk.srgb(72, 80, 98), rough=0.3, coat=0.5)
        bk.box(f"{name}_d{k}", p + Vector((0, 0, z)), (w, d, layer_h), m, bevel=1.5)
    top = p + Vector((0, 0, (layers + 1) * (layer_h + gap)))
    bk.FRAME.extend([p + Vector((sx * w / 2, sy * d / 2, 0)) for sx in (1, -1) for sy in (1, -1)] + [top])
    return dict(top=top)


def rack(name, pos, h=520.0, w=150.0, d=220.0, units=10, accent=None, tier="hero", active=None, yaw=0.0):
    """Server rack: dark cabinet, light blades, LED strip per blade (accent if the blade is in `active`)."""
    p = Vector(pos); M = bk.tier_mats(accent, tier)
    body = M[0]
    bk.box(name + "_cab", p + Vector((0, 0, h / 2)), (w, d, h), body, rot_z=yaw, bevel=4)
    blade = bk.mat_pbr(name + "_blade", bk.srgb(92, 98, 110) if tier == "hero" else bk.srgb(170, 176, 186), rough=0.4, coat=0.3)
    led_on = bk.mat_emit(name + "_on", accent or bk.PAL["blue"], 2.2)
    led_off = bk.mat_emit(name + "_off", bk.srgb(150, 160, 174), 0.8)
    fx, fy = math.cos(yaw - math.pi / 2), math.sin(yaw - math.pi / 2)          # front face normal (-y at yaw 0)
    front = p + Vector((fx, fy, 0)) * (d / 2 + 1)
    uh = (h - 40) / units
    for k in range(units):
        z = 20 + uh * (k + 0.5)
        bk.box(f"{name}_b{k}", front + Vector((0, 0, z)), (w * 0.86, 4, uh * 0.78), blade, rot_z=yaw)
        on = active is not None and k in active
        bk.box(f"{name}_led{k}", front + Vector((fx, fy, 0)) * 3 + Vector((0, 0, z)) + Vector((math.cos(yaw), math.sin(yaw), 0)) * w * 0.32,
               (w * 0.16, 3, uh * 0.18), led_on if on else led_off, rot_z=yaw)
    bk.FRAME.extend([p + Vector((sx * w / 2, sy * d / 2, z)) for sx in (1, -1) for sy in (1, -1) for z in (0, h)])
    return dict(top=p + Vector((0, 0, h)), front=front + Vector((0, 0, h / 2)))


def topology(kind, n=4, spacing=300.0, z=0.0, levels=3):
    """Node positions and edges for common interconnects (draw nodes with any model, edges with bk.link/sweep).
    kind: 'mesh2d' | 'torus2d' (n x n), 'torus3d' (n^3), 'fat_tree' (k-ary, k = n even; keys ('edge'|'agg', pod, i), ('core', i)),
          'dragonfly' (n groups of 4 routers, all-to-all local + one global link per group pair)."""
    nodes, edges = {}, []
    if kind in ("mesh2d", "torus2d"):
        for i in range(n):
            for j in range(n):
                nodes[(i, j)] = Vector(((i - (n - 1) / 2) * spacing, (j - (n - 1) / 2) * spacing, z))
                if i < n - 1 or kind == "torus2d":
                    edges.append(((i, j), ((i + 1) % n, j)))
                if j < n - 1 or kind == "torus2d":
                    edges.append(((i, j), (i, (j + 1) % n)))
    elif kind == "torus3d":
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    nodes[(i, j, k)] = Vector(((i - (n - 1) / 2) * spacing, (j - (n - 1) / 2) * spacing, z + k * spacing))
                    for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                        edges.append(((i, j, k), ((i + d[0]) % n, (j + d[1]) % n, (k + d[2]) % n)))
    elif kind == "fat_tree":
        # k-ary fat tree (k = n, even): k pods x (k/2 edge + k/2 aggregation) switches, (k/2)^2 core switches.
        k = n; h = k // 2; pod_w = spacing * k * 0.62
        for p_ in range(k):
            px = (p_ - (k - 1) / 2) * pod_w
            for e in range(h):
                nodes[("edge", p_, e)] = Vector((px + (e - (h - 1) / 2) * spacing * 0.55, 0, z))
                nodes[("agg", p_, e)] = Vector((px + (e - (h - 1) / 2) * spacing * 0.55, 0, z + spacing * 1.1))
            for e in range(h):
                for a_ in range(h):
                    edges.append((("edge", p_, e), ("agg", p_, a_)))
        nc = h * h
        for c_ in range(nc):
            nodes[("core", c_)] = Vector(((c_ - (nc - 1) / 2) * pod_w * k / nc * 0.85, 0, z + spacing * 2.3))
        for p_ in range(k):
            for a_ in range(h):
                for j in range(h):
                    edges.append((("agg", p_, a_), ("core", a_ * h + j)))
    elif kind == "dragonfly":
        groups, per = n, 4
        for g in range(groups):
            ga = 2 * math.pi * g / groups; gc = Vector((math.cos(ga), math.sin(ga), 0)) * spacing * 2.2
            for r in range(per):
                ra = 2 * math.pi * r / per
                nodes[(g, r)] = gc + Vector((math.cos(ra), math.sin(ra), 0)) * spacing * 0.45 + Vector((0, 0, z))
            for r in range(per):
                for s in range(r + 1, per):
                    edges.append(((g, r), (g, s)))
        for g in range(groups):
            for h in range(g + 1, groups):
                edges.append(((g, (h - g) % per), (h, (g - h) % per)))
    return nodes, edges
