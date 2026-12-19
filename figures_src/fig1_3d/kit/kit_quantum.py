"""kit_quantum -- quantum-computing building blocks on top of blender_kit.

    import blender_kit as bk, kit_quantum as kq
    kq.bloch_sphere("b", (0,0,400), 180, theta=1.0, phi=0.6)       -> anchors for |0>, |1>, state tip
    kq.transmon_chip("chip", (0,0,0), nx=4, ny=4)                  -> dict(qubits={(i,j): top xyz}, die_top, ...)
    kq.entangle("e", qa, qb, bk.PAL["purple"])                     -> double helix arching between two qubits
    kq.ion_trap("trap", (0,0,300), n=7)                            -> dict(ions=[xyz...])
    kq.cryostat("fridge", (0,0,0))                                 -> dict(stages=[xyz...], chip=xyz)
    kq.circuit3d("qc", (0,0,0), n_qubits=3, gates=[...])          -> dict(gates={...}, wires=[...])
Colour roles: qubits / quantum state = purple or blue; control (microwave/laser) = orange; readout = teal;
entanglement = purple helix; classical = ink.  Gold/copper only for cryogenic hardware.
"""
import math
import bpy
from mathutils import Vector
import blender_kit as bk

GOLD = None


def _gold():
    global GOLD
    if GOLD is None:
        GOLD = bk.mat_pbr("k_gold", bk.srgb(236, 196, 120), rough=0.38, metal=0.8, coat=0.3)
    return GOLD


def bloch_sphere(name, center, r=180.0, theta=0.9, phi=0.7, color=None, glass_alpha=0.10):
    """Translucent Bloch sphere with equator + meridians, x/y/z axes and the state vector (theta, phi)."""
    c = Vector(center); color = color or bk.PAL["purple"]
    bk.sphere(name + "_glass", c, r, bk.mat_glass(name + "_gm", color=bk.srgb(225, 230, 245), alpha=glass_alpha), 48, 24)
    ring = bk.mat_emit(name + "_ring", bk.srgb(150, 160, 174), 1.0, alpha=0.9)
    bk.sweep(name + "_eq", bk.circle_pts(c, r, 120), 0.012 * r, ring, n=8, caps=False)
    bk.sweep(name + "_m1", bk.circle_pts(c, r, 120, axis_u=(1, 0, 0), axis_v=(0, 0, 1)), 0.008 * r, ring, n=8, caps=False)
    bk.sweep(name + "_m2", bk.circle_pts(c, r, 120, axis_u=(0, 1, 0), axis_v=(0, 0, 1)), 0.008 * r, ring, n=8, caps=False)
    ax = bk.mat_emit(name + "_ax", bk.srgb(96, 106, 120), 1.0)
    for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        dv = Vector(d)
        bk.sweep(name + "_axis%d%d%d" % d, [c - dv * r * 1.15, c + dv * r * 1.15], 0.008 * r, ax, n=8)
    tip = c + Vector((math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta))) * r
    sm = bk.mat_pbr(name + "_sv", color, rough=0.3, coat=0.5, emission=color, estr=0.4)
    bk.arrow(name + "_state", c, tip, 0.035 * r, sm, head_len=0.2 * r, head_r=0.08 * r)
    bk.sphere(name + "_c", c, 0.04 * r, bk.mat_pbr(name + "_cm", bk.srgb(38, 42, 50), rough=0.4))
    # projection of the state onto the equator (dashed) helps read phi
    foot = Vector((tip.x, tip.y, c.z))
    bk.sweep(name + "_proj", bk.resample(tip, foot, 4), 0.006 * r, bk.mat_line(name + "_pm", bk.srgb(110, 122, 140), dash=0.06 * r), n=6)
    bk.FRAME.extend([c + Vector(d) * r * 1.2 for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))])
    return dict(zero=c + Vector((0, 0, r * 1.15)), one=c - Vector((0, 0, r * 1.15)), tip=tip, x=c + Vector((r * 1.15, 0, 0)),
                y=c + Vector((0, r * 1.15, 0)), center=c)


def _meander(p0, p1, width, n_turns):
    """Coplanar-waveguide style meander (readout resonator) from p0 to p1 in the horizontal plane."""
    p0, p1 = Vector(p0), Vector(p1); u = (p1 - p0); L = u.length; u.normalize(); w = Vector((-u.y, u.x, 0))
    pts = [p0]
    for k in range(n_turns):
        a = p0 + u * L * (k + 0.5) / n_turns
        s = 1 if k % 2 == 0 else -1
        pts += [a - u * L * 0.25 / n_turns + w * s * width, a + u * L * 0.25 / n_turns + w * s * width]
    pts.append(p1)
    out = []
    for i in range(len(pts) - 1):
        out += bk.resample(pts[i], pts[i + 1], 6)[:-1]
    return out + [p1]


def transmon_chip(name, center=(0, 0, 0), nx=4, ny=4, pitch=260.0, die_margin=170.0, accent=None, highlight=(), readout=True):
    """Superconducting processor: sapphire/silicon die on a sample holder, Xmon-style cross qubits (accent), couplers
    between neighbours, meander readout resonators to a feedline.  highlight: {(i,j): colour} for story qubits."""
    c = Vector(center); accent = accent or bk.PAL["purple"]
    sx = (nx - 1) * pitch + 2 * die_margin; sy = (ny - 1) * pitch + 2 * die_margin
    holder = bk.mat_pbr(name + "_holder", bk.srgb(196, 132, 84), rough=0.32, metal=0.95)            # copper sample holder
    bk.box(name + "_holder", c + Vector((0, 0, 20)), (sx + 220, sy + 220, 40), holder, bevel=6)
    die = bk.mat_pbr(name + "_die", bk.srgb(222, 224, 234), rough=0.22, coat=0.6, spec=0.7)          # pale substrate
    bk.box(name + "_die", c + Vector((0, 0, 52)), (sx, sy, 24), die, bevel=3)
    top = c.z + 64.0
    metal = bk.mat_pbr(name + "_metal", bk.srgb(168, 172, 182), rough=0.25, metal=0.9)               # Al/Nb film
    qmat = bk.mat_pbr(name + "_q", accent, rough=0.3, coat=0.5, emission=accent, estr=0.25)
    qubits = {}
    x0, y0 = c.x - (nx - 1) * pitch / 2, c.y - (ny - 1) * pitch / 2
    arm, wid = 0.30 * pitch, 0.07 * pitch
    for i in range(nx):
        for j in range(ny):
            p = Vector((x0 + i * pitch, y0 + j * pitch, top))
            m = qmat if (i, j) not in highlight else bk.mat_pbr(f"{name}_qh{i}{j}", highlight[(i, j)], rough=0.3, coat=0.5,
                                                                   emission=highlight[(i, j)], estr=0.45)
            bk.box(f"{name}_qx{i}_{j}", p + Vector((0, 0, 3)), (2 * arm, wid, 6), m, bevel=1.5)
            bk.box(f"{name}_qy{i}_{j}", p + Vector((0, 0, 3)), (wid, 2 * arm, 6), m, bevel=1.5)
            qubits[(i, j)] = p + Vector((0, 0, 6))
            if i < nx - 1:
                bk.box(f"{name}_cx{i}_{j}", p + Vector((pitch / 2, 0, 2)), (pitch - 2 * arm - 20, 0.035 * pitch, 4), metal, bevel=1)
            if j < ny - 1:
                bk.box(f"{name}_cy{i}_{j}", p + Vector((0, pitch / 2, 2)), (0.035 * pitch, pitch - 2 * arm - 20, 4), metal, bevel=1)
    if readout:
        fy = y0 - 0.55 * die_margin - 0 * pitch
        bk.box(name + "_feed", Vector((c.x, fy - 40, top + 2)), (sx - 80, 0.04 * pitch, 4), metal)
        for i in range(nx):
            q = qubits[(i, 0)]
            pts = _meander(q - Vector((0, arm + 14, 3)), Vector((q.x, fy - 40, top + 2)), 0.08 * pitch, 5)
            bk.sweep(f"{name}_ro{i}", pts, 0.012 * pitch, metal, n=8)
    bk.FRAME.extend([c + Vector((dx * (sx / 2 + 110), dy * (sy / 2 + 110), dz)) for dx in (1, -1) for dy in (1, -1) for dz in (0, 70)])
    return dict(qubits=qubits, die_top=top, size=(sx, sy))


def entangle(name, a, b, color=None, lift=0.35, radius=None, turns=5.0, r=None):
    """Entanglement between two points: a double helix arching above them (reads as 'quantum correlation').
    Returns the apex of the arch (label anchor)."""
    a, b = Vector(a), Vector(b); color = color or bk.PAL["purple"]; L = (b - a).length
    radius = radius or 0.05 * L; r = r or 0.010 * L
    ctrl = bk.arc_link_pts(a, b, lift=lift, n=240)
    m = bk.mat_pbr(name + "_m", color, rough=0.3, coat=0.5, emission=color, estr=0.6)
    for k, ph in enumerate((0.0, math.pi)):
        bk.sweep(f"{name}_{k}", bk.helix_along(ctrl, radius, turns, ph), r, m, n=10)
    return ctrl[len(ctrl) // 2]


def ion_trap(name, center=(0, 0, 300), n=7, spacing=70.0, ion_r=16.0, color=None, rod_len=None, lasers=(), laser_color=None):
    """Linear Paul trap: four gold rod electrodes, a chain of glowing ions, optional addressing lasers {index: from_dir}."""
    c = Vector(center); color = color or bk.PAL["cyan"]; laser_color = laser_color or bk.PAL["orange"]
    L = rod_len or (n + 3) * spacing
    gold = _gold()
    for k, (dy, dz) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        off = Vector((0, dy * 2.6 * ion_r, dz * 2.6 * ion_r))
        bk.cylinder(f"{name}_rod{k}", c + off - Vector((L / 2, 0, 0)), c + off + Vector((L / 2, 0, 0)), 0.9 * ion_r, gold)
    for s in (-1, 1):                                                                                     # end caps
        bk.cylinder(f"{name}_cap{s}", c + Vector((s * (L / 2 + 30), 0, 0)), c + Vector((s * (L / 2 + 60), 0, 0)), 3.0 * ion_r, gold)
    ions = [c + Vector(((k - (n - 1) / 2) * spacing, 0, 0)) for k in range(n)]
    bk.colored_spheres(name + "_ions", ions, ion_r, [color] * n, emission=1.6)
    for k, d in dict(lasers).items():
        src = ions[k] + Vector(d).normalized() * 6 * spacing
        bk.beam_cone(f"{name}_las{k}", src, ions[k], 1.2, laser_color, alpha=0.35)
    bk.FRAME.extend([c + Vector((sx * (L / 2 + 70), sy * 4 * ion_r, sz * 4 * ion_r)) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)])
    return dict(ions=ions, center=c)


def cryostat(name, pos=(0, 0, 0), stages=5, top_r=380.0, height=1500.0, coax_color=None):
    """Dilution-refrigerator 'chandelier': gold plates shrinking downward, support rods, coax lines, chip at the bottom.
    Returns stage centres (top -> bottom) for temperature labels (e.g. 50 K, 4 K, 800 mK, 100 mK, 10 mK)."""
    p = Vector(pos); gold = _gold(); coax = bk.mat_pbr(name + "_coax", coax_color or bk.srgb(196, 132, 84), rough=0.3, metal=0.9)
    zs = [p.z + height - height * k / (stages - 1) * 0.92 for k in range(stages)]
    rs = [top_r * (1 - 0.55 * k / (stages - 1)) for k in range(stages)]
    centres = []
    for k, (z, r) in enumerate(zip(zs, rs)):
        bk.cylinder(f"{name}_plate{k}", Vector((p.x, p.y, z - 14)), Vector((p.x, p.y, z + 14)), r, gold, n=64)
        centres.append(Vector((p.x, p.y, z)))
        if k < stages - 1:
            for a in range(3):
                ang = 2 * math.pi * a / 3 + 0.4
                q0 = Vector((p.x + 0.8 * rs[k + 1] * math.cos(ang), p.y + 0.8 * rs[k + 1] * math.sin(ang), zs[k + 1] + 14))
                bk.cylinder(f"{name}_rod{k}{a}", q0, q0 + Vector((0, 0, zs[k] - zs[k + 1] - 28)), 9, gold)
            for a in range(4):                                                                             # coax lines
                ang = 2 * math.pi * a / 4 + 1.1
                u0 = Vector((p.x + 0.45 * rs[k] * math.cos(ang), p.y + 0.45 * rs[k] * math.sin(ang), zs[k] - 14))
                u1 = Vector((p.x + 0.45 * rs[k + 1] * math.cos(ang + 0.5), p.y + 0.45 * rs[k + 1] * math.sin(ang + 0.5), zs[k + 1] + 14))
                mid = u0.lerp(u1, 0.5) + Vector((25 * math.cos(ang + 1.6), 25 * math.sin(ang + 1.6), 0))
                bk.sweep(f"{name}_coax{k}{a}", [u0.lerp(mid, t / 8) for t in range(8)] + [mid.lerp(u1, t / 8) for t in range(9)], 4.5, coax, n=8)
    chip = Vector((p.x, p.y, zs[-1] - 70))
    bk.box(name + "_mxc_chip", chip, (110, 110, 30), bk.tier_mats(bk.PAL["purple"])[1], bevel=4)
    bk.FRAME.extend([Vector((p.x + sx * top_r, p.y + sy * top_r, z)) for sx in (1, -1) for sy in (1, -1) for z in (p.z, p.z + height + 30)])
    return dict(stages=centres, chip=chip)


GATE_COL = {"H": "blue", "X": "red", "Y": "teal", "Z": "cyan", "RZ": "cyan", "RX": "red", "M": "grey", "U": "purple"}


def circuit3d(name, origin=(0, 0, 0), n_qubits=3, gates=(), spacing=180.0, step=200.0, n_steps=None, wire_color=None):
    """Quantum circuit laid out in 3-D: qubit wires along +x (stacked along -y), gate tiles on the wires, CNOTs as
    control dot + target ring + connector.  gates: [(t, q, 'H'|'X'|..|'M'), (t, ctrl, 'CX', target), ...]."""
    o = Vector(origin); wire_color = wire_color or bk.srgb(96, 106, 120)
    n_steps = n_steps or (max([g[0] for g in gates]) + 2 if gates else 4)
    wm = bk.mat_pbr(name + "_wire", wire_color, rough=0.4, coat=0.3)
    wires = []
    for q in range(n_qubits):
        a = o + Vector((0, -q * spacing, 0)); b = a + Vector((n_steps * step, 0, 0))
        bk.capsule(f"{name}_w{q}", a, b, 6, wm); wires.append(a)
    anchors = {}
    ink = bk.mat_pbr(name + "_ink", bk.srgb(38, 42, 50), rough=0.4)
    for g in gates:
        t, q, kind = g[0], g[1], g[2]
        p = o + Vector(((t + 1) * step, -q * spacing, 0))
        if kind == "CX":
            tq = g[3]; pt = o + Vector(((t + 1) * step, -tq * spacing, 0))
            bk.sphere(f"{name}_c{t}{q}", p, 18, ink)
            bk.cylinder(f"{name}_cl{t}{q}", p, pt, 5, ink)
            bpy.ops.mesh.primitive_torus_add(major_radius=34, minor_radius=6, location=tuple(pt), rotation=(math.pi / 2, 0, 0))
            bpy.context.active_object.data.materials.append(ink)
            anchors[f"cx{t}"] = pt
        else:
            col = bk.PAL[GATE_COL.get(kind, "blue")]
            bk.box(f"{name}_g{t}{q}", p + Vector((0, 0, 0)), (100, 100, 46), bk.tier_mats(col)[1], bevel=10)
            anchors[f"{kind}{t}{q}"] = p + Vector((0, 0, 30))
    bk.FRAME.extend([o + Vector((x, y, z)) for x in (-60, n_steps * step + 60) for y in (80, -(n_qubits - 1) * spacing - 80) for z in (-40, 60)])
    return dict(gates=anchors, wires=wires, end=o + Vector((n_steps * step, 0, 0)))
