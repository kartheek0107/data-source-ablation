"""blender_kit -- reusable building blocks for publication-grade 3D research illustrations.

Import from a scene script that Blender runs headless:

    import os, sys; sys.path.insert(0, os.environ.get("BKIT", os.path.dirname(os.path.abspath(__file__))))
    import blender_kit as bk
    outdir, mode = bk.parse_args()
    bk.reset()
    ...build the scene...
    cam = bk.camera(target=(0, 0, 100), elevation=36)
    bk.lighting()
    bk.render_settings(mode, aspect=1.8)
    bk.autoframe(cam, bk.frame_points())
    bk.export_anchors(cam, {"hero": (0, 0, 300)}, f"{outdir}/anchors_{mode}.json")
    bk.render(f"{outdir}/render_{mode}.png")

Run:  OCIO=<patched config.ocio> blender -b -P scene.py -- <outdir> <preview|final>

Units are arbitrary scene units (think metres); scenes are schematic, so exaggerate agent sizes.
Material slot convention for models: 0 body, 1 accent, 2 dark trim, 3 red light, 4 green light, 5 glass/panel.
Every object that is not ground scenery is excluded from shadowing by lighting(); see GROUND.
"""
import bpy
import bmesh
import json
import math
import random
import sys
from mathutils import Vector, Matrix
from bpy_extras.object_utils import world_to_camera_view

# =============================================================================== state
RNG = random.Random(11)
GROUND = set()          # names of objects allowed to occlude light (terrain, props) -> soft contact shading
FRAME = []              # points that autoframe() should keep in view (filled by stages/models)
_scene = None


def parse_args(default_out="out"):
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return (argv[0] if argv else default_out), (argv[1] if len(argv) > 1 else "preview")


def reset(seed=11):
    global _scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    RNG.seed(seed); GROUND.clear(); FRAME.clear()
    _scene = bpy.context.scene
    return _scene


def scene():
    return bpy.context.scene


def coll():
    return bpy.context.scene.collection


def frame_points():
    return list(FRAME)


# =============================================================================== colour
def srgb(r, g, b, a=1.0):
    """sRGB 0-255 -> linear RGBA (what Blender colour sockets expect)."""
    def lin(c):
        c /= 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (lin(r), lin(g), lin(b), a)


# Paul Tol "vibrant" (colour-blind safe) + neutrals.  Assign ONE meaning per colour per figure.
RGB = dict(blue=(0, 119, 187), cyan=(51, 187, 238), teal=(0, 153, 136), orange=(238, 119, 51),
           red=(204, 51, 17), magenta=(238, 51, 119), grey=(187, 187, 187),
           navy=(0, 59, 111), ink=(38, 42, 50), body=(44, 48, 56), slate=(110, 122, 140),
           mist=(150, 160, 174), context=(128, 136, 148), ghost=(70, 120, 185), white=(246, 247, 248),
           gold=(214, 170, 72), purple=(120, 84, 176))
PAL = {k: srgb(*v) for k, v in RGB.items()}


# =============================================================================== materials
def _clear(m):
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    return nt, [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]


def _math(N, L, op, a=None, b=None, va=None, vb=None):
    n = N.new("ShaderNodeMath"); n.operation = op
    if a is not None: L.new(a, n.inputs[0])
    elif va is not None: n.inputs[0].default_value = va
    if b is not None: L.new(b, n.inputs[1])
    elif vb is not None: n.inputs[1].default_value = vb
    return n.outputs[0]


def mat_pbr(name, color, rough=0.4, metal=0.0, coat=0.0, emission=None, estr=0.0, alpha=1.0, spec=0.5):
    """Principled surface.  color: linear RGBA (use PAL[...] or srgb())."""
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = color
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = 0.08
    b.inputs["Specular IOR Level"].default_value = spec
    b.inputs["Alpha"].default_value = alpha
    if emission is not None:
        b.inputs["Emission Color"].default_value = emission
        b.inputs["Emission Strength"].default_value = estr
    return m


def mat_emit(name, color, strength=1.0, alpha=1.0):
    """Flat emissive colour (reads like a vector stroke).  alpha<1 mixes with transparency."""
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt, out = _clear(m); N, L = nt.nodes, nt.links
    em = N.new("ShaderNodeEmission"); em.inputs["Color"].default_value = color; em.inputs["Strength"].default_value = strength
    if alpha >= 1.0:
        L.new(em.outputs[0], out.inputs["Surface"])
    else:
        tr = N.new("ShaderNodeBsdfTransparent"); mx = N.new("ShaderNodeMixShader"); mx.inputs[0].default_value = alpha
        L.new(tr.outputs[0], mx.inputs[1]); L.new(em.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], out.inputs["Surface"])
    return m


def mat_line(name, color, dash=None, duty=0.6, fade=False, alpha=1.0, strength=1.0):
    """Emission line for sweep() tubes.  dash=period (scene units, uses UV.x = arc length) or None;
    fade=True fades alpha along a sweep built with uvnorm=True."""
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt, out = _clear(m); N, L = nt.nodes, nt.links
    tc = N.new("ShaderNodeTexCoord"); sp = N.new("ShaderNodeSeparateXYZ"); L.new(tc.outputs["UV"], sp.inputs[0])
    if fade:
        mask = _math(N, L, "POWER", _math(N, L, "SUBTRACT", va=1.0, b=sp.outputs["X"]), vb=1.4)
    elif dash:
        mask = _math(N, L, "LESS_THAN", _math(N, L, "FRACT", _math(N, L, "DIVIDE", sp.outputs["X"], vb=dash)), vb=duty)
    else:
        mask = _math(N, L, "ADD", va=1.0, vb=0.0)
    mask = _math(N, L, "MULTIPLY", mask, vb=alpha)
    em = N.new("ShaderNodeEmission"); em.inputs["Color"].default_value = color; em.inputs["Strength"].default_value = strength
    tr = N.new("ShaderNodeBsdfTransparent"); mx = N.new("ShaderNodeMixShader")
    L.new(mask, mx.inputs[0]); L.new(tr.outputs[0], mx.inputs[1]); L.new(em.outputs[0], mx.inputs[2])
    L.new(mx.outputs[0], out.inputs["Surface"])
    return m


def mat_ghost(name="ghost", color=None, base=0.2, rim=0.8):
    """X-ray hologram (Fresnel rim) for predicted / future / virtual states."""
    color = color or PAL["ghost"]
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt, out = _clear(m); N, L = nt.nodes, nt.links
    lw = N.new("ShaderNodeLayerWeight"); lw.inputs["Blend"].default_value = 0.35
    em = N.new("ShaderNodeEmission"); em.inputs["Color"].default_value = color; em.inputs["Strength"].default_value = 1.0
    tr = N.new("ShaderNodeBsdfTransparent")
    a = _math(N, L, "ADD", _math(N, L, "MULTIPLY", lw.outputs["Facing"], vb=rim), vb=base)
    mx = N.new("ShaderNodeMixShader"); L.new(a, mx.inputs[0]); L.new(tr.outputs[0], mx.inputs[1]); L.new(em.outputs[0], mx.inputs[2])
    L.new(mx.outputs[0], out.inputs["Surface"])
    return m


def mat_glass(name, color=(0.85, 0.9, 1.0, 1.0), alpha=0.25, rough=0.05):
    """Cheap clear 'glass' (transparent Principled, no refraction cost) for covers, lenses, enclosures."""
    return mat_pbr(name, color, rough=rough, coat=0.6, alpha=alpha, spec=0.8)


def mat_grid_panel(name, line=None, fill=None, cells=8, line_w=0.07, fill_alpha=0.55, highlight=None, hl_cell=(3, 4)):
    """Emissive grid panel (UV 0..1), e.g. a DD/TF resource grid, a solar cell array, a pixel array.
    highlight: colour of one highlighted cell (e.g. a pilot)."""
    line = line or srgb(70, 140, 210); fill = fill or srgb(225, 238, 250)
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt, out = _clear(m); N, L = nt.nodes, nt.links
    tc = N.new("ShaderNodeTexCoord"); sp = N.new("ShaderNodeSeparateXYZ"); L.new(tc.outputs["UV"], sp.inputs[0])

    def lines(c):
        f = _math(N, L, "FRACT", _math(N, L, "MULTIPLY", c, vb=cells))
        return _math(N, L, "MAXIMUM", _math(N, L, "LESS_THAN", f, vb=line_w), _math(N, L, "GREATER_THAN", f, vb=1 - line_w))
    grid = _math(N, L, "MAXIMUM", lines(sp.outputs["X"]), lines(sp.outputs["Y"]))
    e_line = N.new("ShaderNodeEmission"); e_line.inputs["Color"].default_value = line; e_line.inputs["Strength"].default_value = 1.4
    e_fill = N.new("ShaderNodeEmission"); e_fill.inputs["Color"].default_value = fill; e_fill.inputs["Strength"].default_value = 1.0
    tr = N.new("ShaderNodeBsdfTransparent")
    m_bg = N.new("ShaderNodeMixShader"); m_bg.inputs[0].default_value = fill_alpha
    L.new(tr.outputs[0], m_bg.inputs[1]); L.new(e_fill.outputs[0], m_bg.inputs[2])
    m_g = N.new("ShaderNodeMixShader"); L.new(grid, m_g.inputs[0]); L.new(m_bg.outputs[0], m_g.inputs[1]); L.new(e_line.outputs[0], m_g.inputs[2])
    final = m_g
    if highlight is not None:
        i, j = hl_cell
        px = _math(N, L, "MULTIPLY", _math(N, L, "GREATER_THAN", sp.outputs["X"], vb=i / cells), _math(N, L, "LESS_THAN", sp.outputs["X"], vb=(i + 1) / cells))
        py = _math(N, L, "MULTIPLY", _math(N, L, "GREATER_THAN", sp.outputs["Y"], vb=j / cells), _math(N, L, "LESS_THAN", sp.outputs["Y"], vb=(j + 1) / cells))
        e_h = N.new("ShaderNodeEmission"); e_h.inputs["Color"].default_value = highlight; e_h.inputs["Strength"].default_value = 2.0
        final = N.new("ShaderNodeMixShader"); L.new(_math(N, L, "MULTIPLY", px, py), final.inputs[0])
        L.new(m_g.outputs[0], final.inputs[1]); L.new(e_h.outputs[0], final.inputs[2])
    L.new(final.outputs[0], out.inputs["Surface"])
    return m


# tiers: hero = dark glossy (the objects the story is about), context = light grey, muted
MAT = {}


def tier_mats(accent=None, tier="hero"):
    """Material list for models: [body, accent, dark, red light, green light, glass]."""
    if "body" not in MAT:
        MAT["body"] = mat_pbr("k_body", PAL["body"], rough=0.30, coat=0.6, spec=0.6)
        MAT["body_ctx"] = mat_pbr("k_body_ctx", PAL["context"], rough=0.40, coat=0.3)
        MAT["dark"] = mat_pbr("k_dark", srgb(20, 22, 26), rough=0.25, coat=0.6)
        MAT["red"] = mat_emit("k_navred", srgb(235, 40, 40), 2.0)
        MAT["green"] = mat_emit("k_navgrn", srgb(40, 220, 90), 2.0)
        MAT["glass"] = mat_pbr("k_glass", srgb(30, 40, 55), rough=0.08, coat=0.8, spec=0.9)
        MAT["disc"] = mat_emit("k_disc", srgb(90, 96, 106), 1.0, alpha=0.20)
    body = MAT["body_ctx"] if tier == "context" else MAT["body"]
    if accent is None or tier == "context":
        acc = body
    else:
        key = "acc_%d_%d_%d" % tuple(int(255 * c) for c in accent[:3])
        if key not in MAT:
            MAT[key] = mat_pbr("k_" + key, accent, rough=0.35, coat=0.4, emission=accent, estr=0.25)
        acc = MAT[key]
    return [body, acc, MAT["dark"], MAT["red"], MAT["green"], MAT["glass"]]


# =============================================================================== core geometry
def mesh(name, verts, faces, mats=None, smooth=True, uvs=None, mat_idx=None, ground=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    if uvs is not None:
        uvl = me.uv_layers.new(name="UVMap")
        for poly in me.polygons:
            for li in poly.loop_indices:
                uvl.data[li].uv = uvs[me.loops[li].vertex_index]
    me.update()
    ob = bpy.data.objects.new(name, me); coll().objects.link(ob)
    if mats is not None:
        for m in (mats if isinstance(mats, (list, tuple)) else [mats]):
            ob.data.materials.append(m)
    for i, p in enumerate(me.polygons):
        p.use_smooth = smooth
        if mat_idx is not None:
            p.material_index = mat_idx[i]
    if ground:
        GROUND.add(ob.name)
    return ob


def _frame(p0, p1):
    z = (Vector(p1) - Vector(p0)).normalized(); x = z.orthogonal().normalized()
    return x, z.cross(x), z


def lathe(name, p0, p1, prof, mat, n=36):
    """Surface of revolution about p0->p1.  prof = [(t, r), ...]; None starts an unconnected
    section (keeps hard edges, e.g. an arrowhead's flat back, under smooth shading)."""
    p0, p1 = Vector(p0), Vector(p1)
    x, y, z = _frame(p0, p1)
    verts, faces, sections, cur = [], [], [], []
    for e in prof:
        if e is None:
            sections.append(cur); cur = []
        else:
            cur.append(e)
    sections.append(cur)
    for sec in sections:
        rings = []
        for (t, r) in sec:
            c = p0 + z * t
            if r <= 1e-6:
                verts.append(c); rings.append([len(verts) - 1])
            else:
                idx = []
                for k in range(n):
                    a = 2 * math.pi * k / n
                    verts.append(c + (math.cos(a) * x + math.sin(a) * y) * r); idx.append(len(verts) - 1)
                rings.append(idx)
        for i in range(len(rings) - 1):
            A, B = rings[i], rings[i + 1]
            if len(A) == 1 and len(B) == 1:
                continue
            if len(A) == 1:
                for k in range(n): faces.append((A[0], B[(k + 1) % n], B[k]))
            elif len(B) == 1:
                for k in range(n): faces.append((A[k], A[(k + 1) % n], B[0]))
            else:
                for k in range(n):
                    k2 = (k + 1) % n; faces.append((A[k], A[k2], B[k2], B[k]))
        if len(sections) == 1:   # multi-section profiles close themselves; auto-caps would be coincident faces (streaks)
            if len(rings[0]) > 1: faces.append(tuple(rings[0][::-1]))
            if len(rings[-1]) > 1: faces.append(tuple(rings[-1]))
    return mesh(name, verts, faces, mat)


def capsule(name, p0, p1, r, mat, n=28, m=6):
    L = (Vector(p1) - Vector(p0)).length; r = min(r, L / 2)
    prof = [(r * (1 - math.cos(math.pi / 2 * i / m)), r * math.sin(math.pi / 2 * i / m)) for i in range(m + 1)]
    prof += [(L - r + r * math.sin(math.pi / 2 * i / m), r * math.cos(math.pi / 2 * i / m)) for i in range(m + 1)]
    return lathe(name, p0, p1, prof, mat, n)


def cylinder(name, p0, p1, r, mat, n=32, r1=None):
    L = (Vector(p1) - Vector(p0)).length; r1 = r if r1 is None else r1
    return lathe(name, p0, p1, [(0, 0), (0, r), None, (0, r), (L, r1), None, (L, r1), (L, 0)], mat, n)


def cone(name, base, tip, r, mat, n=36):
    L = (Vector(tip) - Vector(base)).length
    return lathe(name, base, tip, [(0.0, 0.0), (0.0, r), None, (0.0, r), (L, 0.0)], mat, n)


def arrow(name, p0, p1, r, mat, head_len=None, head_r=None, n=36):
    """Rounded-tail 3D arrow in one mesh."""
    L = (Vector(p1) - Vector(p0)).length
    hl = head_len or 5.0 * r; hr = head_r or 2.4 * r; m = 5
    prof = [(r * (1 - math.cos(math.pi / 2 * i / m)), r * math.sin(math.pi / 2 * i / m)) for i in range(m + 1)]
    prof += [(L - hl + 0.5 * r, r), None, (L - hl, 0.0), (L - hl, hr), None, (L - hl, hr), (L, 0.0)]
    return lathe(name, p0, p1, prof, mat, n)


def sphere(name, c, r, mat, nu=24, nv=12):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=nu, ring_count=nv, location=tuple(c))
    ob = bpy.context.active_object; ob.name = name; ob.data.materials.append(mat)
    for p in ob.data.polygons:
        p.use_smooth = True
    return ob


def box(name, center, size, mat, rot_z=0.0, bevel=0.0, segments=3, ground=False):
    """Box of size (sx, sy, sz) centred at `center`, rotated rot_z about z; bevel > 0 rounds the edges.
    Non-ground boxes register their extent in FRAME so autoframe keeps them in view."""
    sx, sy, sz = [s / 2 for s in size]
    V = [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz), (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)]
    F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    ob = mesh(name, V, F, mat, smooth=False, ground=ground)
    ob.location = Vector(center); ob.rotation_euler = (0, 0, rot_z)
    if not ground:                                   # story/props boxes keep themselves in frame (stage props are covered by the tile)
        FRAME.extend([Vector(center) + Vector((x, y, z)) for (x, y, z) in (V[0], V[6])])
    if bevel > 0:
        bv = ob.modifiers.new("bevel", "BEVEL"); bv.width = bevel; bv.segments = segments; bv.limit_method = "ANGLE"
    return ob


def sweep(name, pts, r, mat, n=14, r1=None, uvnorm=False, caps=True):
    """Tube along a polyline with parallel-transport frames.  UV.x = arc length (or 0..1 if uvnorm)."""
    pts = [Vector(p) for p in pts]; m = len(pts)
    T = [(pts[min(i + 1, m - 1)] - pts[max(i - 1, 0)]).normalized() for i in range(m)]
    Nn = T[0].orthogonal().normalized(); frames = []
    for i in range(m):
        if i > 0:
            ax = T[i - 1].cross(T[i])
            if ax.length > 1e-9:
                Nn = Matrix.Rotation(math.acos(max(-1.0, min(1.0, T[i - 1].dot(T[i])))), 3, ax.normalized()) @ Nn
        frames.append((Nn.copy(), T[i].cross(Nn)))
    s = [0.0]
    for i in range(1, m):
        s.append(s[-1] + (pts[i] - pts[i - 1]).length)
    Lt = max(s[-1], 1e-9)
    verts, faces, uvs = [], [], []
    for i in range(m):
        rr = r if r1 is None else r + (r1 - r) * s[i] / Lt
        a_, b_ = frames[i]
        for k in range(n):
            a = 2 * math.pi * k / n
            verts.append(pts[i] + (math.cos(a) * a_ + math.sin(a) * b_) * rr)
            uvs.append((s[i] / Lt if uvnorm else s[i], k / n))
    for i in range(m - 1):
        for k in range(n):
            k2 = (k + 1) % n
            faces.append((i * n + k, i * n + k2, (i + 1) * n + k2, (i + 1) * n + k))
    if caps:
        verts += [pts[0], pts[-1]]; uvs += [(0.0, 0.0), (1.0 if uvnorm else Lt, 0.0)]
        c0, c1 = len(verts) - 2, len(verts) - 1
        for k in range(n):
            k2 = (k + 1) % n
            faces.append((c0, k2, k)); faces.append((c1, (m - 1) * n + k, (m - 1) * n + k2))
    return mesh(name, verts, faces, mat, uvs=uvs)


def resample(p0, p1, step=12.0):
    p0, p1 = Vector(p0), Vector(p1); k = max(int((p1 - p0).length / step), 1)
    return [p0.lerp(p1, i / k) for i in range(k + 1)]


def circle_pts(center, r, n=96, a0=0.0, a1=2 * math.pi, axis_u=(1, 0, 0), axis_v=(0, 1, 0)):
    c, u, v = Vector(center), Vector(axis_u), Vector(axis_v)
    return [c + (u * math.cos(a0 + (a1 - a0) * i / n) + v * math.sin(a0 + (a1 - a0) * i / n)) * r for i in range(n + 1)]


def arc_link_pts(p0, p1, lift=0.25, n=48):
    """Curved (parabolic) link from p0 to p1 bulging upward by lift*length -- for logical/data links."""
    p0, p1 = Vector(p0), Vector(p1); L = (p1 - p0).length
    return [p0.lerp(p1, t) + Vector((0, 0, 4 * lift * L * t * (1 - t))) for t in [i / n for i in range(n + 1)]]


def dashed(name, p0, p1, r, mat, dash, gap):
    """Geometric dashes (rounded capsules) evenly spaced from p0 to p1."""
    p0, p1 = Vector(p0), Vector(p1); L = (p1 - p0).length; u = (p1 - p0).normalized()
    n = max(int((L + gap) / (dash + gap)), 1); dash = (L - (n - 1) * gap) / n
    return [capsule(f"{name}_{k}", p0 + u * (k * (dash + gap)), p0 + u * (k * (dash + gap) + dash), r, mat) for k in range(n)]


def look_at(ob, target):
    ob.rotation_euler = (Vector(target) - ob.location).normalized().to_track_quat("-Z", "Y").to_euler()


def off_body(a, b, off):
    """Shorten segment a->b by off at both ends (so links start at the body surface, not its centre)."""
    a, b = Vector(a), Vector(b); u = (b - a).normalized(); return a + u * off, b - u * off


# =============================================================================== story devices
def link(name, a, b, color, kind="solid", r=11.0, off=0.0, head=True, dash=70.0, gap=38.0):
    """Story link between two points.  kind: 'solid' (glossy tube + flow cone), 'dashed' (capsule dashes),
    'line' (thin emission), 'line_dashed'.  Returns the shortened endpoints."""
    q0, q1 = off_body(a, b, off) if off else (Vector(a), Vector(b))
    m = mat_pbr(name + "_m", color, rough=0.35, coat=0.4, emission=color, estr=0.5)
    u = (q1 - q0).normalized()
    if kind == "solid":
        capsule(name, q0, q1, r, m)
    elif kind == "dashed":
        dashed(name, q0, q1, r, m, dash, gap)
    elif kind == "line":
        sweep(name, resample(q0, q1, 10), r, mat_emit(name + "_e", color, 1.0), n=12)
    elif kind == "line_dashed":
        sweep(name, resample(q0, q1, 8), r, mat_line(name + "_e", color, dash=dash, duty=0.6), n=12)
    if head and kind in ("solid", "dashed"):
        mid = q0.lerp(q1, 0.55); cone(name + "_head", mid - u * 3.4 * r, mid + u * 4.7 * r, 2.65 * r, m)
    return q0, q1


def wavefronts(name, src, dst, color, radii=(280, 340, 400), half_angle=30, r=6.5, vertical=True):
    """Signal wavefront arcs ')))' leaving src toward dst (call twice for a two-way exchange)."""
    src, dst = Vector(src), Vector(dst); u = (dst - src).normalized()
    w = u.cross(Vector((0, 0, 1))).normalized() if vertical else Vector((0, 0, 1))
    vv = w.cross(u).normalized() if vertical else u.cross(Vector((0, 0, 1))).normalized()
    out = []
    for i, rad in enumerate(radii):
        ang = math.radians(half_angle - 3 * i); al = max(1.0 - 0.25 * i, 0.3)
        pts = [src + (u * math.cos(t) + vv * math.sin(t)) * rad for t in [-ang + 2 * ang * j / 40 for j in range(41)]]
        out.append(sweep(f"{name}{i}", pts, r, mat_emit(f"{name}{i}_m", color, 1.15, alpha=al), n=14))
    return out


def beam_cone(name, apex, target, half_angle_deg, color, length=None, alpha=0.18, rings=0):
    """Translucent antenna/sensor beam (cone) from apex toward target, with faint rim rings."""
    apex, target = Vector(apex), Vector(target); d = target - apex; L = length or d.length
    tip_r = L * math.tan(math.radians(half_angle_deg))
    m = mat_emit(name + "_m", color, 1.0, alpha=alpha)
    base = apex + d.normalized() * L
    lathe(name, apex, base, [(0.0, 0.0), (L, tip_r)], m, n=48)
    x, y, _ = _frame(apex, base)
    for i in range(1, rings + 1):
        t = L * i / rings
        sweep(f"{name}_ring{i}", circle_pts(apex + d.normalized() * t, t * math.tan(math.radians(half_angle_deg)), 72, axis_u=x, axis_v=y),
              max(1.5, 0.004 * L), mat_emit(f"{name}_rm{i}", color, 1.0, alpha=min(0.9, 2.5 * alpha)), n=8, caps=False)
    return base


def ripple(name, center, color, radii=(26, 48, 72), r=2.4):
    for i, rr in enumerate(radii):
        sweep(f"{name}{i}", circle_pts(Vector(center) + Vector((0, 0, 1.6)), rr, 72), r,
              mat_emit(f"{name}{i}_m", color, 1.1, alpha=max(0.95 - 0.33 * i, 0.25)), n=8, caps=False)


def specular_point(a, b, ground_z=0.0):
    """Mirror-geometry specular point of a ground reflection between a and b."""
    a, b = Vector(a), Vector(b); ha, hb = a.z - ground_z, b.z - ground_z
    S = a.lerp(b, ha / (ha + hb)); S.z = ground_z
    return S


def reflection_path(name, a, b, ground_z, color, r=3.6, dash=30.0):
    """Two-segment specular ground reflection a -> S -> b (mirror geometry); returns the specular point."""
    a, b = Vector(a), Vector(b); ha, hb = a.z - ground_z, b.z - ground_z
    S = a.lerp(b, ha / (ha + hb)); S.z = ground_z + 2.0
    m = mat_line(name + "_m", color, dash=dash, duty=0.6, strength=1.1)
    sweep(name + "_a", resample(a, S, 8), r, m, n=12); sweep(name + "_b", resample(S, b, 8), r, m, n=12)
    ripple(name + "_rip", (S.x, S.y, ground_z), color)
    return S


def drop_line(name, p, ground_z=0.0, color=None, r=2.3, foot_r=17.0, alpha=0.85, stop=24.0):
    """Dashed altitude line to the ground plus a footprint ring (depth cue for airborne objects)."""
    color = color or srgb(120, 130, 146)
    p = Vector(p)
    sweep(name, resample((p.x, p.y, ground_z + 2), (p.x, p.y, p.z - stop), 20), r, mat_line(name + "_m", color, dash=26, duty=0.55, alpha=alpha), n=10, caps=False)
    sweep(name + "_foot", circle_pts((p.x, p.y, ground_z + 1.2), foot_r, 48), 2.2, mat_emit(name + "_f", color, 1.0, alpha=0.75), n=8, caps=False)


def trail(name, p, heading, length=520, color=None, start_off=0.0, wiggle=(0.45, 0.22), seed=None, r=4.2):
    """Fading, gently curving past trajectory behind an object (mobility cue; use on context objects)."""
    rng = random.Random(seed) if seed is not None else RNG
    color = color or srgb(120, 130, 146)
    psi0 = math.atan2(heading[1], heading[0])
    a1, l1, f1 = wiggle[0] * rng.uniform(0.8, 1.3), rng.uniform(260, 380), rng.uniform(0, 6.3)
    a2, l2, f2 = wiggle[1] * rng.uniform(0.7, 1.3), rng.uniform(110, 170), rng.uniform(0, 6.3)
    q = Vector(p) - Vector((math.cos(psi0), math.sin(psi0), 0)) * start_off; pts = []; s = 0.0
    while s < length:
        psi = psi0 + a1 * (math.sin(s / l1 + f1) - math.sin(f1)) + a2 * (math.sin(s / l2 + f2) - math.sin(f2))
        pts.append(q.copy()); q -= Vector((math.cos(psi), math.sin(psi), 0)) * 10.0; s += 10.0
    return sweep(name, pts, r, mat_line(name + "_m", color, fade=True, alpha=0.75), n=12, r1=1.2, uvnorm=True, caps=False)


def range_arc(name, center, radius, a0_deg, a1_deg, z, color=None, r=4.0, dash=46.0):
    """Partial dashed circle (range / coverage / break distance).  Prefer partial arcs to full rings."""
    color = color or PAL["ghost"]
    pts = circle_pts((center[0], center[1], z), radius, 160, math.radians(a0_deg), math.radians(a1_deg))
    sweep(name, pts, r, mat_line(name + "_m", color, dash=dash, duty=0.58, alpha=0.95), n=10)
    return pts


def vector_decomposition(name, origin, v, axis, scale, colors=None, r=8.5):
    """Arrow for vector v at origin, split into its component along `axis` (solid, 'measured' colour)
    and the perpendicular remainder (grey dashed + right-angle marker).  Returns tip points for labels."""
    colors = colors or dict(total=srgb(34, 38, 46), along=PAL["orange"], perp=srgb(110, 122, 140))
    o, v, ax = Vector(origin), Vector(v), Vector(axis).normalized()
    va = ax * v.dot(ax); vp = v - va
    m_tot = mat_pbr(name + "_tot", colors["total"], rough=0.35, coat=0.4)
    m_al = mat_pbr(name + "_al", colors["along"], rough=0.35, coat=0.4, emission=colors["along"], estr=0.45)
    arrow(name + "_along", o, o + va * scale, r, m_al, head_len=6 * r, head_r=2.5 * r)
    arrow(name + "_total", o, o + v * scale, r, m_tot, head_len=6 * r, head_r=2.5 * r)
    if vp.length > 1e-6:
        hp = vp.normalized() * 4.5 * r
        sweep(name + "_perp", resample(o + va * scale, o + v * scale - hp, 6), 0.52 * r, mat_line(name + "_pm", colors["perp"], dash=18, duty=0.58), n=10)
        cone(name + "_perph", o + v * scale - hp, o + v * scale, 1.65 * r, mat_emit(name + "_ph", colors["perp"], 1.0))
        cm = o + va * scale; e1 = -va.normalized() * 3.3 * r; e2 = vp.normalized() * 3.3 * r
        sweep(name + "_ra", [cm + e1, cm + e1 + e2, cm + e2], 0.28 * r, mat_emit(name + "_ram", colors["perp"], 1.0), n=8)
    return dict(along_tip=o + va * scale, total_tip=o + v * scale, perp_mid=o + va * scale + vp * scale * 0.5,
                along_mid=o + va * scale * 0.55, total_mid=o + v * scale * 0.55)


def dotted(name, p0, p1, step=30.0, r=6.0, color=None):
    color = color or srgb(52, 58, 68); m = mat_pbr(name + "_m", color, rough=0.4)
    p0, p1 = Vector(p0), Vector(p1); n = max(int((p1 - p0).length / step), 1)
    return [sphere(f"{name}{i}", p0.lerp(p1, i / n), r, m, 16, 8) for i in range(n + 1)]


def panel(name, center, size, mat, face=None):
    """Flat rectangle with 0..1 UVs (use with mat_grid_panel).  face: object to billboard toward later."""
    h = size / 2
    ob = mesh(name, [(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [(0, 1, 2, 3)], mat, smooth=False,
              uvs=[(0, 0), (1, 0), (1, 1), (0, 1)])
    ob.location = Vector(center)
    return ob


# =============================================================================== models
def _place(name, V, F, M, pos, yaw, accent, tier, scale_factor=1.0, smooth=True):
    ob = mesh(name, V, F, tier_mats(accent, tier), smooth=smooth, mat_idx=M)
    ob.location = Vector(pos); ob.rotation_euler = (0, 0, yaw)
    if tier == "context":
        ob.scale = (scale_factor, scale_factor, scale_factor)
    return ob


def _uvsphere(V, F, M, c, r, mi, nu=16, nv=8, sz=1.0):
    base = len(V)
    for i in range(1, nv):
        th = math.pi * i / nv
        for k in range(nu):
            ph = 2 * math.pi * k / nu
            V.append((c[0] + r * math.sin(th) * math.cos(ph), c[1] + r * math.sin(th) * math.sin(ph), c[2] + sz * r * math.cos(th)))
    V.append((c[0], c[1], c[2] + sz * r)); top = len(V) - 1
    V.append((c[0], c[1], c[2] - sz * r)); bot = len(V) - 1
    for i in range(nv - 2):
        for k in range(nu):
            k2 = (k + 1) % nu; a, b = base + i * nu + k, base + i * nu + k2
            F.append((a, b, b + nu, a + nu)); M.append(mi)
    for k in range(nu):
        k2 = (k + 1) % nu
        F.append((top, base + k2, base + k)); M.append(mi)
        F.append((bot, base + (nv - 2) * nu + k, base + (nv - 2) * nu + k2)); M.append(mi)


def _box_into(V, F, M, c, s, mi, yaw=0.0):
    sx, sy, sz = [q / 2 for q in s]; base = len(V); cy, sy_ = math.cos(yaw), math.sin(yaw)
    for (x, y, z) in [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz), (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)]:
        V.append((c[0] + x * cy - y * sy_, c[1] + x * sy_ + y * cy, c[2] + z))
    for f in [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]:
        F.append(tuple(base + i for i in f)); M.append(mi)


def _naca4(m=0.02, p=0.4, t=0.12, n=18):
    xs = [0.5 * (1 - math.cos(math.pi * i / (n - 1))) for i in range(n)]
    up, lo = [], []
    for x in xs:
        yt = 5 * t * (0.2969 * math.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
        if x < p:
            yc = m / p ** 2 * (2 * p * x - x ** 2); dy = 2 * m / p ** 2 * (p - x)
        else:
            yc = m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2); dy = 2 * m / (1 - p) ** 2 * (p - x)
        th = math.atan(dy)
        up.append((x - yt * math.sin(th), yc + yt * math.cos(th))); lo.append((x + yt * math.sin(th), yc - yt * math.cos(th)))
    return up[::-1] + lo[1:-1]


_AIRFOIL = _naca4()


def _loft(V, F, M, stations, mat_of):
    rs = []
    for (lex, y, z, c) in stations:
        ring = []
        for (ax, az) in _AIRFOIL:
            V.append((lex - ax * c, y, z + az * c)); ring.append(len(V) - 1)
        rs.append(ring)
    n = len(_AIRFOIL)
    for s in range(len(rs) - 1):
        for k in range(n):
            k2 = (k + 1) % n
            F.append((rs[s][k], rs[s][k2], rs[s + 1][k2], rs[s + 1][k])); M.append(mat_of(s))
    F.append(tuple(rs[0])); M.append(mat_of(0)); F.append(tuple(rs[-1][::-1])); M.append(mat_of(len(rs) - 2))


def _fixed_wing_geometry():
    V, F, M = [], [], []
    R = 0.060; nseg = 32; nst = 46; rings = []
    for i in range(nst):
        t = i / (nst - 1); x = 0.52 - t
        if t < 0.22:
            r = R * math.sqrt(max(1 - (1 - t / 0.22) ** 2, 0.0)) * (1.0 + 0.10 * math.sin(math.pi * t / 0.22))
        elif t < 0.55:
            r = R
        else:
            u = (t - 0.55) / 0.45; r = R * (1 - 0.70 * (0.5 - 0.5 * math.cos(math.pi * u)))
        r = max(r, 2e-4); ring = []
        for k in range(nseg):
            a = 2 * math.pi * k / nseg; V.append((x, r * math.cos(a), 1.12 * r * math.sin(a))); ring.append(len(V) - 1)
        rings.append(ring)
    for i in range(nst - 1):
        for k in range(nseg):
            k2 = (k + 1) % nseg
            F.append((rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k])); M.append(1 if 4 <= i <= 6 else 0)
    F.append(tuple(rings[-1][::-1])); M.append(0)
    V.append((0.525, 0, 0)); tip = len(V) - 1
    for k in range(nseg):
        F.append((rings[0][(k + 1) % nseg], rings[0][k], tip)); M.append(0)
    span = 0.98; cr, ct = 0.165, 0.070; le_root = 0.12; sw = math.radians(3); dih = math.radians(3)
    for side in (1, -1):
        st = []
        for j in range(13):
            f = j / 12.0; y = side * (0.02 + f * (span - 0.02)); c = cr + (ct - cr) * f
            if j == 12:
                c *= 0.65
            st.append((le_root - abs(y) * math.tan(sw) - (cr - c) * 0.30, y, 0.03 + abs(y) * math.tan(dih), c))
        if side < 0:
            _loft(V, F, M, st[::-1], lambda s: 1 if s < 2 else 0)
        else:
            _loft(V, F, M, st, lambda s: 1 if s >= 10 else 0)
    vt = 0.25; vcr, vct = 0.115, 0.060; vle = -0.30; vd = math.radians(38)
    for side in (1, -1):
        st = []
        for j in range(6):
            f = j / 5.0; s_ = 0.01 + f * vt
            st.append((vle - s_ * math.tan(math.radians(25)), side * s_ * math.cos(vd), 0.025 + s_ * math.sin(vd), vcr + (vct - vcr) * f))
        if side < 0:
            _loft(V, F, M, st[::-1], lambda s: 1 if s < 1 else 0)
        else:
            _loft(V, F, M, st, lambda s: 1 if s >= 4 else 0)
    _uvsphere(V, F, M, (0.33, 0.0, -0.062), 0.026, 2)
    _uvsphere(V, F, M, (-0.495, 0.0, 0.0), 0.020, 2)
    ctip = 0.65 * ct; tipy = span - 0.004; tipx = le_root - span * math.tan(sw) - (cr - ctip) * 0.30 - 0.35 * ctip
    _uvsphere(V, F, M, (tipx, tipy, 0.03 + span * math.tan(dih) + 0.004), 0.011, 3)     # port (+y) red
    _uvsphere(V, F, M, (tipx, -tipy, 0.03 + span * math.tan(dih) + 0.004), 0.011, 4)    # starboard green
    return V, F, M


_FW = None


def fixed_wing(name, pos, heading, L=240.0, accent=None, tier="hero", ghost=False):
    """Fixed-wing pusher UAV with V-tail (nose along heading).  L = fuselage length (span ~1.96 L)."""
    global _FW
    if _FW is None:
        _FW = _fixed_wing_geometry()
    V0, F, M = _FW
    s = L * (0.85 if tier == "context" else 1.0)
    V = [(x * s, y * s, z * s) for (x, y, z) in V0]
    yaw = math.atan2(heading[1], heading[0])
    if ghost:
        ob = mesh(name, V, F, mat_ghost(name + "_g"), smooth=True); ob.location = Vector(pos); ob.rotation_euler = (0, 0, yaw)
    else:
        ob = _place(name, V, F, M, pos, yaw, accent, tier)
        n = 48; r = 0.10 * s; x = -0.52 * s
        d = mesh(name + "_disc", [(x, r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)] + [(x, 0, 0)],
                 [(n, k, (k + 1) % n) for k in range(n)], MAT.get("disc") or tier_mats()[0], smooth=False)
        d.data.materials.clear(); d.data.materials.append(MAT["disc"]); d.parent = ob
    FRAME.extend([Vector(pos) + Vector((dx * L, dy * L, 40)) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))])
    return ob


def quadrotor(name, pos, heading=(1, 0, 0), L=180.0, accent=None, tier="hero", ghost=False):
    """X-configuration quadrotor; L = motor-to-motor diagonal."""
    V, F, M = [], [], []
    a = 0.5
    _uvsphere(V, F, M, (0, 0, 0), 0.16, 0, 24, 12, sz=0.45)                         # body shell
    _uvsphere(V, F, M, (0.10, 0, -0.03), 0.07, 5, 16, 8, sz=0.8)                     # camera/sensor dome
    for k in range(4):
        ang = math.radians(45 + 90 * k); ex, ey = a * math.cos(ang), a * math.sin(ang)
        # arm as a thin box along the diagonal
        _box_into(V, F, M, (ex / 2, ey / 2, 0), (a, 0.045, 0.03), 0, yaw=ang)
        _box_into(V, F, M, (ex, ey, 0.02), (0.075, 0.075, 0.07), 1)                  # motor (accent)
        _box_into(V, F, M, (ex, ey, -0.07), (0.02, 0.02, 0.12), 2)                   # leg
    s = L * (0.85 if tier == "context" else 1.0)
    V = [(x * s, y * s, z * s) for (x, y, z) in V]
    yaw = math.atan2(heading[1], heading[0])
    ob = mesh(name, V, F, mat_ghost(name + "_g"), smooth=False) if ghost else _place(name, V, F, M, pos, yaw, accent, tier, smooth=False)
    ob.location = Vector(pos); ob.rotation_euler = (0, 0, yaw)
    if not ghost:
        tier_mats()
        for k in range(4):
            ang = math.radians(45 + 90 * k)
            c = Vector((a * math.cos(ang), a * math.sin(ang), 0.065)) * s; n = 40; r = 0.19 * s
            d = mesh(f"{name}_prop{k}", [(c.x + r * math.cos(2 * math.pi * i / n), c.y + r * math.sin(2 * math.pi * i / n), c.z) for i in range(n)] + [tuple(c)],
                     [(n, i, (i + 1) % n) for i in range(n)], MAT["disc"], smooth=False)
            d.parent = ob
    FRAME.extend([Vector(pos) + Vector((dx, dy, 0)) * s * 0.7 for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))])
    return ob


def car(name, pos, heading=(1, 0, 0), L=120.0, accent=None, tier="hero", ghost=False):
    """Stylised car (low-poly, bevelled); accent on the roof stripe and lights."""
    V, F, M = [], [], []
    _box_into(V, F, M, (0, 0, 0.17), (1.0, 0.44, 0.20), 0)                           # lower body
    _box_into(V, F, M, (-0.06, 0, 0.36), (0.56, 0.40, 0.18), 5)                      # cabin glass
    _box_into(V, F, M, (-0.06, 0, 0.455), (0.50, 0.30, 0.012), 1)                    # roof stripe (accent)
    for (x, y) in ((0.32, 0.22), (0.32, -0.22), (-0.32, 0.22), (-0.32, -0.22)):
        _box_into(V, F, M, (x, y, 0.09), (0.19, 0.06, 0.19), 2)                      # wheels
    _box_into(V, F, M, (0.501, 0.15, 0.19), (0.01, 0.08, 0.05), 1); _box_into(V, F, M, (0.501, -0.15, 0.19), (0.01, 0.08, 0.05), 1)
    s = L * (0.9 if tier == "context" else 1.0)
    V = [(x * s, y * s, z * s) for (x, y, z) in V]
    yaw = math.atan2(heading[1], heading[0])
    ob = mesh(name, V, F, mat_ghost(name + "_g"), smooth=False) if ghost else _place(name, V, F, M, pos, yaw, accent, tier, smooth=False)
    ob.location = Vector(pos); ob.rotation_euler = (0, 0, yaw)
    if not ghost:
        bv = ob.modifiers.new("bevel", "BEVEL"); bv.width = 0.025 * s; bv.segments = 3; bv.limit_method = "ANGLE"
    FRAME.extend([Vector(pos) + Vector((dx, dy, 0.5)) * s for dx, dy in ((0.6, 0), (-0.6, 0), (0, 0.3), (0, -0.3))])
    return ob


def tower(name, pos, H=420.0, accent=None, tier="hero", sectors=3, yaw0=0.0):
    """Cellular base station: tapered mast, platform, sector panel antennas (accent), cabinet."""
    pos = Vector(pos); mats = tier_mats(accent, tier)
    cylinder(name + "_mast", pos, pos + Vector((0, 0, H)), 0.035 * H, mats[0], r1=0.022 * H)
    cylinder(name + "_deck", pos + Vector((0, 0, 0.90 * H)), pos + Vector((0, 0, 0.915 * H)), 0.09 * H, mats[2])
    tops = []
    for k in range(sectors):
        a = yaw0 + 2 * math.pi * k / sectors; d = Vector((math.cos(a), math.sin(a), 0))
        c = pos + d * 0.085 * H + Vector((0, 0, 0.955 * H))
        box(f"{name}_ant{k}", c, (0.025 * H, 0.07 * H, 0.16 * H), mats[1], rot_z=a, bevel=0.004 * H)
        tops.append(c)
    box(name + "_cab", pos + Vector((0.09 * H, 0, 0.04 * H)), (0.09 * H, 0.06 * H, 0.08 * H), mats[0], bevel=0.005 * H)
    FRAME.extend([pos, pos + Vector((0, 0, H * 1.05))])
    return dict(top=pos + Vector((0, 0, 0.955 * H)), antennas=tops)


def satellite(name, pos, L=200.0, accent=None, tier="hero", yaw=0.0):
    """Small satellite: bus, two solar wings (grid panels), dish pointing down."""
    pos = Vector(pos); mats = tier_mats(accent, tier)
    box(name + "_bus", pos, (0.5 * L, 0.5 * L, 0.6 * L), mats[0], rot_z=yaw, bevel=0.02 * L)
    sol = mat_grid_panel(name + "_sol", line=srgb(160, 180, 210), fill=srgb(30, 52, 96), cells=6, line_w=0.05, fill_alpha=1.0)
    for side in (1, -1):
        d = Vector((math.cos(yaw + math.pi / 2), math.sin(yaw + math.pi / 2), 0)) * side
        cylinder(f"{name}_yoke{side}", pos + d * 0.25 * L, pos + d * 0.45 * L, 0.02 * L, mats[2])
        p = panel(f"{name}_wing{side}", pos + d * 1.05 * L, 1.0 * L, sol)
        p.scale = (0.55, 1.2, 1.0); p.rotation_euler = (0, 0, yaw + math.pi / 2)
    dish_c = pos - Vector((0, 0, 0.3 * L))
    lathe(name + "_dish", dish_c, dish_c - Vector((0, 0, 0.12 * L)), [(0, 0), (0.12 * L, 0.22 * L)], mats[1], n=40)
    cylinder(name + "_feed", dish_c, dish_c - Vector((0, 0, 0.2 * L)), 0.012 * L, mats[2])
    FRAME.extend([pos + Vector((dx, dy, 0)) * L * 1.6 for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))])
    return dict(dish=dish_c - Vector((0, 0, 0.12 * L)))


# =============================================================================== stages
class Stage:
    """Returned by stage_*().  inside(x, y, margin) tests the footprint; curves holds river/road
    definitions; ground_z = 0 for all stages."""
    def __init__(self, outline=None, size=0.0, radius=0.0, rot=0.0):
        self.outline, self.size, self.radius, self.rot = outline or [], size, radius, rot
        self.curves = {}
        self.ground_z = 0.0

    def to_world(self, u, v, z=0.0):
        """Tile-frame (u, v) -> world (x, y, z); city streets lie on u or v = k * city_block."""
        c, s_ = math.cos(self.rot), math.sin(self.rot)
        return Vector((u * c - v * s_, u * s_ + v * c, z))

    def inside(self, x, y, margin=0.0):
        if not self.outline:
            return True
        c, s_ = math.cos(-self.rot), math.sin(-self.rot)
        u, v = x * c - y * s_, x * s_ + y * c
        h = self.size / 2 - self.radius - margin
        if abs(u) > self.size / 2 - margin or abs(v) > self.size / 2 - margin:
            return False
        du, dv = max(abs(u) - h, 0.0), max(abs(v) - h, 0.0)
        return math.hypot(du, dv) <= self.radius - margin if (du > 0 and dv > 0) else True


def curve_dist(x, y, C):
    ux, uy = math.cos(C["th"]), math.sin(C["th"]); nx, ny = -uy, ux
    dx, dy = x - C["c0"][0], y - C["c0"][1]
    s = dx * ux + dy * uy; q = dx * nx + dy * ny
    w = C["A"] * math.sin(2 * math.pi * s / C["lam"]); wp = C["A"] * 2 * math.pi / C["lam"] * math.cos(2 * math.pi * s / C["lam"])
    return abs(q - w) / math.sqrt(1 + wp * wp)


def curve_point(s, off, C):
    ux, uy = math.cos(C["th"]), math.sin(C["th"]); nx, ny = -uy, ux
    w = C["A"] * math.sin(2 * math.pi * s / C["lam"])
    return (C["c0"][0] + s * ux + (w + off) * nx, C["c0"][1] + s * uy + (w + off) * ny)


def keepout_line(p0, p1, r=120.0, step=120.0):
    """Keep-out discs along a segment (ground projection) so props never block a beam, ray or label."""
    p0, p1 = Vector(p0), Vector(p1); n = max(int((p1 - p0).length / step), 1)
    return [(q.x, q.y, r) for q in [p0.lerp(p1, i / n) for i in range(n + 1)]]


def curve(c0, angle_deg, amp=140.0, wavelength=1500.0, half_width=56.0, bank=16.0):
    """River/road centre line through c0 (use the specular point of a reflection as c0)."""
    return dict(c0=tuple(c0[:2]), th=math.radians(angle_deg), A=amp, lam=wavelength, w=half_width, bank=bank)


def _rounded_square(s, rc, rot, nc=18):
    h = s / 2 - rc; pts = []
    for (cx, cy, a0) in ((h, -h, -90), (h, h, 0), (-h, h, 90), (-h, -h, 180)):
        for k in range(nc + 1):
            a = math.radians(a0 + 90 * k / nc); pts.append((cx + rc * math.cos(a), cy + rc * math.sin(a)))
    c, s_ = math.cos(rot), math.sin(rot)
    return [(x * c - y * s_, x * s_ + y * c) for (x, y) in pts]


def _ground_shader(theme, rot, river, road, block=260.0, street=46.0):
    m = bpy.data.materials.new("k_ground_" + theme); m.use_nodes = True
    nt = m.node_tree; N, L = nt.nodes, nt.links
    b = N["Principled BSDF"]; b.inputs["Roughness"].default_value = 0.92; b.inputs["Specular IOR Level"].default_value = 0.25
    tc = N.new("ShaderNodeTexCoord")
    rv = N.new("ShaderNodeVectorRotate"); rv.rotation_type = "Z_AXIS"; rv.inputs["Angle"].default_value = -rot
    L.new(tc.outputs["Object"], rv.inputs["Vector"])

    def mix(fac, a, b_):
        mx = N.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.clamp_factor = True
        L.new(fac, mx.inputs["Factor"]); L.new(a, mx.inputs[6]); L.new(b_, mx.inputs[7]); return mx.outputs[2]

    def rgb(c):
        n = N.new("ShaderNodeRGB"); n.outputs[0].default_value = srgb(*c); return n.outputs[0]

    def band(d, w, soft):
        mr = N.new("ShaderNodeMapRange"); mr.inputs[1].default_value = w - soft; mr.inputs[2].default_value = w + soft
        mr.inputs[3].default_value = 1.0; mr.inputs[4].default_value = 0.0; mr.clamp = True
        L.new(d, mr.inputs[0]); return mr.outputs[0]

    sepw = N.new("ShaderNodeSeparateXYZ"); L.new(tc.outputs["Object"], sepw.inputs[0])
    sepr = N.new("ShaderNodeSeparateXYZ"); L.new(rv.outputs[0], sepr.inputs[0])

    def cdist(C):
        ux, uy = math.cos(C["th"]), math.sin(C["th"]); nx, ny = -uy, ux
        dx = _math(N, L, "SUBTRACT", sepw.outputs["X"], vb=C["c0"][0]); dy = _math(N, L, "SUBTRACT", sepw.outputs["Y"], vb=C["c0"][1])
        s = _math(N, L, "ADD", _math(N, L, "MULTIPLY", dx, vb=ux), _math(N, L, "MULTIPLY", dy, vb=uy))
        q = _math(N, L, "ADD", _math(N, L, "MULTIPLY", dx, vb=nx), _math(N, L, "MULTIPLY", dy, vb=ny))
        ph = _math(N, L, "MULTIPLY", s, vb=2 * math.pi / C["lam"])
        w = _math(N, L, "MULTIPLY", _math(N, L, "SINE", ph), vb=C["A"])
        wp = _math(N, L, "MULTIPLY", _math(N, L, "COSINE", ph), vb=C["A"] * 2 * math.pi / C["lam"])
        den = _math(N, L, "SQRT", _math(N, L, "ADD", _math(N, L, "MULTIPLY", wp, wp), vb=1.0))
        return _math(N, L, "DIVIDE", _math(N, L, "ABSOLUTE", _math(N, L, "SUBTRACT", q, w)), den)

    if theme == "farmland":
        scl = N.new("ShaderNodeVectorMath"); scl.operation = "MULTIPLY"; scl.inputs[1].default_value = (1 / 300.0, 1 / 180.0, 0.0)
        L.new(rv.outputs[0], scl.inputs[0])
        vf = N.new("ShaderNodeTexVoronoi"); vf.voronoi_dimensions = "2D"; vf.feature = "F1"; vf.distance = "CHEBYCHEV"
        vf.inputs["Randomness"].default_value = 0.6; vf.inputs["Scale"].default_value = 1.0; L.new(scl.outputs[0], vf.inputs["Vector"])
        ve = N.new("ShaderNodeTexVoronoi"); ve.voronoi_dimensions = "2D"; ve.feature = "DISTANCE_TO_EDGE"; ve.distance = "CHEBYCHEV"
        ve.inputs["Randomness"].default_value = 0.6; ve.inputs["Scale"].default_value = 1.0; L.new(scl.outputs[0], ve.inputs["Vector"])
        sc = N.new("ShaderNodeSeparateColor"); L.new(vf.outputs["Color"], sc.inputs[0])
        ramp = N.new("ShaderNodeValToRGB"); cr = ramp.color_ramp; cr.interpolation = "CONSTANT"
        cols = [(214, 222, 196), (198, 212, 180), (226, 222, 196), (206, 214, 186), (188, 204, 172), (220, 216, 192)]
        cr.elements[0].position = 0.0; cr.elements[0].color = srgb(*cols[0])
        cr.elements[1].position = 1 / 6; cr.elements[1].color = srgb(*cols[1])
        for i in range(2, 6):
            e = cr.elements.new(i / 6); e.color = srgb(*cols[i])
        L.new(sc.outputs[0], ramp.inputs["Fac"])
        hedge = band(ve.outputs["Distance"], 0.011, 0.011)
        col = mix(hedge, ramp.outputs["Color"], rgb((176, 194, 162)))
    elif theme == "city":
        # street grid in the tile frame: blocks (pale) separated by streets (light asphalt) with kerbs
        def street_mask(c):
            f = _math(N, L, "FRACT", _math(N, L, "DIVIDE", c, vb=block))
            d = _math(N, L, "MULTIPLY", _math(N, L, "MINIMUM", f, _math(N, L, "SUBTRACT", va=1.0, b=f)), vb=block)
            return band(d, street / 2, 1.0)
        st = _math(N, L, "MAXIMUM", street_mask(sepr.outputs["X"]), street_mask(sepr.outputs["Y"]))
        col = mix(st, rgb((236, 236, 233)), rgb((214, 216, 220)))
    elif theme == "ocean":
        nz = N.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 0.004; nz.inputs["Detail"].default_value = 4
        L.new(tc.outputs["Object"], nz.inputs["Vector"])
        ramp = N.new("ShaderNodeValToRGB"); ramp.color_ramp.elements[0].color = srgb(150, 192, 222); ramp.color_ramp.elements[1].color = srgb(184, 214, 232)
        L.new(nz.outputs["Fac"], ramp.inputs["Fac"]); col = ramp.outputs["Color"]
        b.inputs["Roughness"].default_value = 0.3
    else:   # abstract: pale plate with a faint grid
        def gl(c, sp=200.0):
            f = _math(N, L, "FRACT", _math(N, L, "DIVIDE", c, vb=sp))
            d = _math(N, L, "MULTIPLY", _math(N, L, "MINIMUM", f, _math(N, L, "SUBTRACT", va=1.0, b=f)), vb=sp)
            return band(d, 1.5, 0.8)
        col = mix(_math(N, L, "MAXIMUM", gl(sepr.outputs["X"]), gl(sepr.outputs["Y"])), rgb((241, 242, 244)), rgb((222, 226, 232)))
    if road is not None:
        col = mix(band(cdist(road), road["w"], 1.5), col, rgb((240, 237, 230)))
    if river is not None:
        dw = cdist(river)
        col = mix(band(dw, river["w"] + river["bank"], 2.0), col, rgb((232, 226, 204)))
        wr = N.new("ShaderNodeMapRange"); wr.inputs[1].default_value = 0.0; wr.inputs[2].default_value = river["w"]; wr.clamp = True
        L.new(dw, wr.inputs[0])
        wramp = N.new("ShaderNodeValToRGB"); wramp.color_ramp.elements[0].color = srgb(138, 182, 216)
        wramp.color_ramp.elements[1].color = srgb(172, 204, 226); L.new(wr.outputs[0], wramp.inputs["Fac"])
        col = mix(band(dw, river["w"], 1.5), col, wramp.outputs["Color"])
        rmix = N.new("ShaderNodeMapRange"); rmix.inputs[3].default_value = b.inputs["Roughness"].default_value; rmix.inputs[4].default_value = 0.35
        L.new(band(dw, river["w"], 1.5), rmix.inputs[0]); L.new(rmix.outputs[0], b.inputs["Roughness"])
        if road is not None:
            col = mix(_math(N, L, "MULTIPLY", band(cdist(road), road["w"] + 3, 1.0), band(dw, river["w"] + river["bank"] + 10, 1.0)), col, rgb((240, 237, 230)))
    nz = N.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 0.0016; nz.inputs["Detail"].default_value = 3.0
    L.new(tc.outputs["Object"], nz.inputs["Vector"])
    tone = N.new("ShaderNodeMapRange"); tone.inputs[3].default_value = 0.95; tone.inputs[4].default_value = 1.04
    L.new(nz.outputs["Fac"], tone.inputs[0])
    hsv = N.new("ShaderNodeHueSaturation"); L.new(col, hsv.inputs["Color"]); L.new(tone.outputs[0], hsv.inputs["Value"])
    L.new(hsv.outputs[0], b.inputs["Base Color"])
    return m


def _plinth_shader(thickness, lip=(184, 204, 168)):
    m = bpy.data.materials.new("k_plinth"); m.use_nodes = True
    nt = m.node_tree; N, L = nt.nodes, nt.links
    b = N["Principled BSDF"]; b.inputs["Roughness"].default_value = 0.8; b.inputs["Specular IOR Level"].default_value = 0.3
    tc = N.new("ShaderNodeTexCoord"); sp = N.new("ShaderNodeSeparateXYZ"); L.new(tc.outputs["Object"], sp.inputs[0])
    ramp = N.new("ShaderNodeValToRGB"); cr = ramp.color_ramp
    cr.elements[0].position = 0.0; cr.elements[0].color = srgb(212, 207, 198)
    cr.elements[1].position = 0.86; cr.elements[1].color = srgb(234, 230, 222)
    e = cr.elements.new(0.885); e.color = srgb(*lip); e = cr.elements.new(1.0); e.color = srgb(*lip)
    mr = N.new("ShaderNodeMapRange"); mr.inputs[1].default_value = -thickness; mr.inputs[2].default_value = 0.0; mr.clamp = True
    L.new(sp.outputs["Z"], mr.inputs[0]); L.new(mr.outputs[0], ramp.inputs["Fac"]); L.new(ramp.outputs["Color"], b.inputs["Base Color"])
    return m


def _tree_mesh():
    crown = bpy.data.materials.new("k_crown"); crown.use_nodes = True
    nt = crown.node_tree; b = nt.nodes["Principled BSDF"]; b.inputs["Roughness"].default_value = 0.85
    oi = nt.nodes.new("ShaderNodeObjectInfo"); tr = nt.nodes.new("ShaderNodeValToRGB")
    tr.color_ramp.elements[0].color = srgb(104, 146, 106); tr.color_ramp.elements[1].color = srgb(138, 170, 118)
    nt.links.new(oi.outputs["Random"], tr.inputs["Fac"]); nt.links.new(tr.outputs["Color"], b.inputs["Base Color"])
    bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    for v in bm.verts:
        v.co.z = v.co.z * 1.18 + 1.55
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.16, radius2=0.13, depth=0.7)
    for v in ret["verts"]:
        v.co.z += 0.35
    trunk = set(f for v in ret["verts"] for f in v.link_faces)
    for f in bm.faces:
        f.material_index = 1 if f in trunk else 0; f.smooth = f not in trunk
    me = bpy.data.meshes.new("k_tree"); bm.to_mesh(me); bm.free()
    me.materials.append(crown); me.materials.append(mat_pbr("k_trunk", srgb(126, 108, 90), rough=0.9))
    return me


def _house_mesh(roof_rgb):
    V = [(-1, -0.6, 0), (1, -0.6, 0), (1, 0.6, 0), (-1, 0.6, 0), (-1, -0.6, 0.9), (1, -0.6, 0.9), (1, 0.6, 0.9), (-1, 0.6, 0.9),
         (-1.06, -0.68, 0.86), (1.06, -0.68, 0.86), (1.06, 0.68, 0.86), (-1.06, 0.68, 0.86), (-1.06, 0, 1.45), (1.06, 0, 1.45)]
    F = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 13, 12), (6, 7, 12, 13), (8, 9, 13, 12), (10, 11, 12, 13), (8, 12, 11), (9, 10, 13)]
    me = bpy.data.meshes.new("k_house"); me.from_pydata(V, [], F); me.update()
    if "wall" not in MAT:
        MAT["wall"] = mat_pbr("k_wall", srgb(246, 244, 238), rough=0.7)
    me.materials.append(MAT["wall"]); me.materials.append(mat_pbr("k_roof", srgb(*roof_rgb), rough=0.6))
    for p, mi in zip(me.polygons, [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]):
        p.material_index = mi; p.use_smooth = False
    return me


def stage_diorama(theme="farmland", size=2700.0, thickness=110.0, radius=210.0, rot_deg=45.0, river=None, road=None,
                  forests=(), villages=(), keepout=(), tree_scale=29.0, scatter_trees=140, city_block=260.0, city_street=46.0,
                  building_h=(25.0, 100.0), park_frac=0.25, seed=None):
    """Floating rounded-square tile (rot 45 deg = diamond) on a transparent background.
    theme: 'farmland' (fields, hedges, trees, villages), 'city' (street grid, buildings, park trees),
           'ocean' (pale water), 'abstract' (pale plate with faint grid).
    river/road: curve(...) dicts; keepout: [(x, y, r), ...] kept free of props (agent footprints, labels)."""
    rng = random.Random(seed) if seed is not None else RNG
    rot = math.radians(rot_deg)
    st = Stage(_rounded_square(size, radius, rot), size, radius, rot)
    st.curves = dict(river=river, road=road)
    nO = len(st.outline)
    V = [(x, y, 0.0) for (x, y) in st.outline] + [(x, y, -thickness) for (x, y) in st.outline]
    F = [tuple(range(nO)), tuple(range(2 * nO - 1, nO - 1, -1))] + [((k + 1) % nO, k, k + nO, (k + 1) % nO + nO) for k in range(nO)]
    lip = {"farmland": (184, 204, 168), "city": (214, 216, 220), "ocean": (168, 200, 222), "abstract": (226, 228, 232)}.get(theme, (226, 228, 232))
    tile = mesh("tile", V, F, [_ground_shader(theme, rot, river, road, city_block, city_street), _plinth_shader(thickness, lip)],
                smooth=False, mat_idx=[0, 1] + [1] * nO, ground=True)
    bv = tile.modifiers.new("bevel", "BEVEL"); bv.width = 7.0; bv.segments = 3; bv.limit_method = "ANGLE"; bv.angle_limit = math.radians(40)
    FRAME.extend([Vector((x, y, z)) for (x, y) in st.outline for z in (0.0, -thickness)])
    keep = list(keepout)

    def free(x, y, r):
        if not st.inside(x, y, 60.0):
            return False
        for C in (river, road):
            if C is not None and curve_dist(x, y, C) < C["w"] + C.get("bank", 0) + r * 0.8:
                return False
        for (vx, vy, vr) in list(villages) + keep:
            if math.hypot(x - vx, y - vy) < vr + r:
                return False
        return True

    trees = []

    def plant(x, y, s):
        if free(x, y, 28 * s) and all(math.hypot(x - a, y - b) > 30 * (s + t) * 0.95 for (a, b, t) in trees[-400:]):
            trees.append((x, y, s))

    if theme == "city":
        c, s_ = math.cos(rot), math.sin(rot); n = int(size / city_block) + 1; inner = city_block - city_street
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                bx, by = (i + 0.5) * city_block, (j + 0.5) * city_block
                x, y = bx * c - by * s_, bx * s_ + by * c
                if not st.inside(x, y, city_block * 0.55):
                    continue
                if rng.random() < park_frac:      # park block
                    for _ in range(6):
                        u, v = rng.uniform(-inner / 2.6, inner / 2.6), rng.uniform(-inner / 2.6, inner / 2.6)
                        trees.append((x + u * c - v * s_, y + u * s_ + v * c, rng.uniform(0.7, 1.0)))
                    continue
                for (u, v, fw, fd) in ((-0.25, -0.25, 0.42, 0.42), (0.25, -0.25, 0.42, 0.42), (-0.25, 0.25, 0.42, 0.42), (0.25, 0.25, 0.42, 0.42)) \
                        if rng.random() < 0.6 else ((0, 0, 0.86, 0.86),):
                    h = rng.uniform(*building_h) * (0.7 if fw < 0.5 else 1.0)
                    px, py = x + (u * c - v * s_) * inner, y + (u * s_ + v * c) * inner
                    if any(math.hypot(px - kx, py - ky) < kr + fw * inner * 0.5 for (kx, ky, kr) in keep):
                        continue
                    tone = rng.choice([(246, 245, 241), (238, 237, 233), (231, 232, 234)])
                    key = "bld_%d" % tone[0]
                    if key not in MAT:
                        MAT[key] = mat_pbr("k_" + key, srgb(*tone), rough=0.6)
                    box(f"bld_{i}_{j}_{u}_{v}", (px, py, h / 2), (fw * inner * 0.92, fd * inner * 0.92, h), MAT[key], rot_z=rot, bevel=2.5, ground=True)
    else:
        for (cx, cy, rr) in forests:
            for _ in range(int(rr * rr / 900)):
                a = rng.uniform(0, 2 * math.pi); d = rr * math.sqrt(rng.random())
                plant(cx + d * math.cos(a), cy + d * math.sin(a), rng.uniform(0.85, 1.25))
        if river is not None and theme == "farmland":
            for side in (-1, 1):
                s = -size
                while s < size:
                    x, y = curve_point(s, side * (river["w"] + river["bank"] + 34 + rng.uniform(-6, 14)), river)
                    if rng.random() < 0.72:
                        plant(x, y, rng.uniform(0.75, 1.05))
                    s += rng.uniform(46, 70)
        if theme == "farmland":
            for _ in range(scatter_trees):
                plant(rng.uniform(-size * 0.75, size * 0.75), rng.uniform(-size * 0.75, size * 0.75), rng.uniform(0.7, 1.0))
            houses = [_house_mesh((196, 128, 104)), _house_mesh((150, 158, 170))]
            k = 0
            for (cx, cy, rv) in villages:
                for i in range(-3, 4):
                    for j in range(-3, 4):
                        if rng.random() < 0.38:
                            continue
                        u, v = i * 86 + rng.uniform(-12, 12), j * 76 + rng.uniform(-12, 12)
                        x = cx + (u * math.cos(rot) - v * math.sin(rot)); y = cy + (u * math.sin(rot) + v * math.cos(rot))
                        if math.hypot(x - cx, y - cy) > rv or not st.inside(x, y, 70) or (river and curve_dist(x, y, river) < river["w"] + 40):
                            continue
                        h = bpy.data.objects.new(f"house_{k}", houses[rng.random() < 0.3]); coll().objects.link(h); k += 1
                        s = rng.uniform(22, 29); h.location = (x, y, 0)
                        h.scale = (s * rng.uniform(1.0, 1.35), s, s * rng.uniform(0.9, 1.25))
                        h.rotation_euler = (0, 0, rot + math.radians(90 * (rng.random() < 0.3)) + rng.uniform(-0.06, 0.06))
                        GROUND.add(h.name)
    if trees:
        tm = _tree_mesh()
        for i, (x, y, s) in enumerate(trees):
            t = bpy.data.objects.new(f"tree_{i}", tm); coll().objects.link(t)
            t.location = (x, y, 0.0); t.scale = (tree_scale * s,) * 3; t.rotation_euler = (0, 0, rng.uniform(0, 6.3))
            GROUND.add(t.name)
    st.n_trees = len(trees)
    return st


def stage_studio(color=(252, 252, 253), radius=9000.0, fade=(1300.0, 3600.0)):
    """Seamless floor that fades into the transparent background (for device / exploded-view figures)."""
    m = bpy.data.materials.new("k_studio"); m.use_nodes = True
    nt = m.node_tree; N, L = nt.nodes, nt.links; b = N["Principled BSDF"]
    b.inputs["Base Color"].default_value = srgb(*color); b.inputs["Roughness"].default_value = 0.85
    tc = N.new("ShaderNodeTexCoord"); vl = N.new("ShaderNodeVectorMath"); vl.operation = "LENGTH"; L.new(tc.outputs["Object"], vl.inputs[0])
    mr = N.new("ShaderNodeMapRange"); mr.inputs[1].default_value = fade[0]; mr.inputs[2].default_value = fade[1]
    mr.inputs[3].default_value = 1.0; mr.inputs[4].default_value = 0.0; mr.clamp = True
    L.new(vl.outputs["Value"], mr.inputs[0]); L.new(mr.outputs[0], b.inputs["Alpha"])
    r = radius
    mesh("studio_floor", [(-r, -r, 0), (r, -r, 0), (r, r, 0), (-r, r, 0)], [(0, 1, 2, 3)], m, smooth=False, ground=True)
    return Stage()


# =============================================================================== light, camera, render
def lighting(sun_dir=(0.45, -0.35, -0.82), sun_energy=1.1, world_low=0.42, world_high=0.92, shadows=False):
    """Soft gradient world + sun.  shadows=False (default): sun casts none, and only GROUND objects occlude
    the world light (soft contact shading for props; airborne/story objects never darken anything)."""
    sc = scene()
    world = bpy.data.worlds.new("k_world"); sc.world = world; world.use_nodes = True
    wn, wl = world.node_tree.nodes, world.node_tree.links; bg = wn["Background"]
    tcw = wn.new("ShaderNodeTexCoord"); spw = wn.new("ShaderNodeSeparateXYZ"); wl.new(tcw.outputs["Generated"], spw.inputs[0])
    rw = wn.new("ShaderNodeValToRGB")
    rw.color_ramp.elements[0].position = 0.0; rw.color_ramp.elements[0].color = (world_low, world_low, world_low + 0.01, 1)
    rw.color_ramp.elements[1].position = 0.55; rw.color_ramp.elements[1].color = (world_high, world_high + 0.01, world_high + 0.03, 1)
    wl.new(spw.outputs["Z"], rw.inputs["Fac"]); wl.new(rw.outputs["Color"], bg.inputs["Color"]); bg.inputs["Strength"].default_value = 1.0
    sd = bpy.data.lights.new("k_sun", type="SUN"); sd.energy = sun_energy; sd.angle = math.radians(8); sd.use_shadow = shadows
    sun = bpy.data.objects.new("k_sun", sd); coll().objects.link(sun)
    sun.rotation_euler = Vector(sun_dir).normalized().to_track_quat("-Z", "Y").to_euler()
    if not shadows:
        for ob in sc.objects:
            if ob.type == "MESH" and ob.name not in GROUND and not (ob.parent and ob.parent.name in GROUND):
                ob.visible_shadow = False


def camera(target=(0, 120, 120), elevation=36.0, azimuth=0.0, dist=7600.0, lens=60.0, ortho=False):
    """Camera looking at target from (elevation, azimuth) in degrees; azimuth 0 looks along +y."""
    cd = bpy.data.cameras.new("k_cam"); cd.lens = lens; cd.sensor_width = 36.0; cd.sensor_fit = "HORIZONTAL"
    cd.clip_start = 1.0; cd.clip_end = 1e6
    if ortho:
        cd.type = "ORTHO"; cd.ortho_scale = dist * 0.6
    cam = bpy.data.objects.new("k_cam", cd); coll().objects.link(cam); scene().camera = cam
    el, az = math.radians(elevation), math.radians(azimuth)
    t = Vector(target)
    cam.location = t + dist * Vector((-math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    look_at(cam, t)
    return cam


def render_settings(mode, aspect=1.8, width_final=4300, width_preview=1290, spp_final=192, spp_preview=40, transparent=True):
    sc = scene()
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"
    sc.render.resolution_x = width_final if mode == "final" else width_preview
    sc.render.resolution_y = int(round(sc.render.resolution_x / aspect)); sc.render.resolution_percentage = 100
    sc.cycles.samples = spp_final if mode == "final" else spp_preview
    sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.006
    sc.cycles.use_denoising = True; sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.transparent_max_bounces = 64; sc.cycles.max_bounces = 6
    sc.render.film_transparent = transparent
    sc.view_settings.view_transform = "Khronos PBR Neutral"; sc.view_settings.look = "None"
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    sc.render.image_settings.color_depth = "16" if mode == "final" else "8"


def autoframe(cam, pts, margins=(0.0, 0.0, 0.012, 0.012), iters=10):
    """Fit points into the frame (left, right, top, bottom margins as image fractions) via lens/ortho scale + shift.
    Call AFTER render_settings (needs the final aspect)."""
    sc = scene(); cd = cam.data
    asp = sc.render.resolution_x / sc.render.resolution_y
    ML, MR, MT, MB = margins
    pts = [Vector(p) for p in pts]
    for _ in range(iters):
        bpy.context.view_layer.update()
        pr = [world_to_camera_view(sc, cam, p) for p in pts]
        x0, x1 = min(q.x for q in pr), max(q.x for q in pr); y0, y1 = min(q.y for q in pr), max(q.y for q in pr)
        s = min((1 - ML - MR) / (x1 - x0), (1 - MT - MB) / (y1 - y0))
        if cd.type == "ORTHO":
            cd.ortho_scale /= s
        else:
            cd.lens *= s
        bpy.context.view_layer.update()
        pr = [world_to_camera_view(sc, cam, p) for p in pts]
        x0, x1 = min(q.x for q in pr), max(q.x for q in pr); y0, y1 = min(q.y for q in pr), max(q.y for q in pr)
        cd.shift_x += (x0 + x1) / 2 - (ML + (1 - ML - MR) / 2)
        cd.shift_y += ((y0 + y1) / 2 - (MB + (1 - MT - MB) / 2)) / asp
    print("FRAMING lens %.2f shift %.4f %.4f bbox x[%.3f %.3f] y[%.3f %.3f]" % (cd.lens, cd.shift_x, cd.shift_y, x0, x1, y0, y1))


def project(cam, p):
    q = world_to_camera_view(scene(), cam, Vector(p)); return [round(q.x, 5), round(q.y, 5)]


def export_anchors(cam, points, path):
    """points: {name: xyz}.  Names must be letters/digits only (they become TikZ coordinates).
    Output coordinates are image fractions with the origin at the BOTTOM-LEFT (TikZ convention)."""
    bpy.context.view_layer.update()
    out = {k: project(cam, v) for k, v in points.items()}
    out["resolution"] = [scene().render.resolution_x, scene().render.resolution_y]
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    return out


def render(path):
    scene().render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("RENDER_DONE", path)


# =============================================================================== data-driven primitives (any field)
# sRGB anchor points of perceptual colour maps (matplotlib); cmap() returns LINEAR RGBA for Blender.
CMAPS = {
    "viridis": [(.267, .005, .329), (.283, .141, .458), (.254, .265, .530), (.207, .372, .553), (.164, .471, .558), (.128, .567, .551),
                (.135, .659, .518), (.267, .749, .441), (.478, .821, .318), (.741, .873, .150), (.993, .906, .144)],
    "magma": [(.001, .000, .014), (.111, .065, .276), (.316, .071, .485), (.512, .128, .504), (.716, .215, .475), (.902, .334, .371),
              (.988, .534, .381), (.996, .761, .534), (.987, .991, .750)],
    "rdbu": [(.020, .188, .380), (.129, .400, .675), (.263, .576, .765), (.573, .773, .871), (.969, .969, .969), (.957, .647, .510),
             (.839, .376, .302), (.698, .094, .169), (.404, .000, .122)],
    "blues": [(.969, .984, 1.0), (.871, .922, .969), (.776, .859, .937), (.620, .792, .882), (.420, .682, .839), (.259, .573, .776),
              (.129, .443, .710), (.031, .318, .612), (.031, .188, .420)],
}


def cmap(x, name="viridis"):
    """x in [0, 1] -> linear RGBA from a perceptual map ('viridis', 'magma', 'rdbu' (diverging), 'blues')."""
    A = CMAPS[name]; x = min(max(float(x), 0.0), 1.0) * (len(A) - 1)
    i = min(int(x), len(A) - 2); f = x - i
    c = [A[i][k] * (1 - f) + A[i + 1][k] * f for k in range(3)]
    return srgb(c[0] * 255, c[1] * 255, c[2] * 255)


def mat_attr(name, attr="Col", rough=0.45, coat=0.2, emission=0.18, alpha=1.0):
    """Material that reads a per-vertex colour attribute (for colour-mapped surfaces, cell arrays, point clouds)."""
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; N, L = nt.nodes, nt.links; b = N["Principled BSDF"]
    at = N.new("ShaderNodeAttribute"); at.attribute_name = attr
    L.new(at.outputs["Color"], b.inputs["Base Color"]); L.new(at.outputs["Color"], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = emission; b.inputs["Roughness"].default_value = rough
    b.inputs["Coat Weight"].default_value = coat; b.inputs["Alpha"].default_value = alpha
    return m


def _color_attr(ob, colors, attr="Col"):
    ca = ob.data.color_attributes.new(name=attr, type="FLOAT_COLOR", domain="POINT")
    for i, c in enumerate(colors):
        ca.data[i].color = c


def _upsample(Z, k):
    """Bilinear upsampling of a 2-D list/array by integer factor k (no SciPy needed)."""
    import numpy as np
    Z = np.asarray(Z, float); ny, nx = Z.shape
    yi = np.linspace(0, ny - 1, (ny - 1) * k + 1); xi = np.linspace(0, nx - 1, (nx - 1) * k + 1)
    tmp = np.array([np.interp(xi, np.arange(nx), row) for row in Z])
    return np.array([np.interp(yi, np.arange(ny), col) for col in tmp.T]).T


def heightfield(name, Z, origin=(0, 0, 0), size=(1000, 1000, 400), z_range=None, cmap_name="viridis", upsample=3,
                skirt=True, skirt_color=None, emission=0.15):
    """Colour-mapped 3-D surface of a 2-D array Z[row=y, col=x] filling the box origin + size (origin = min corner).
    Real data in, honest surface out (z_range clips, e.g. dB floor).  Returns the object and a helper dict."""
    import numpy as np
    Z = _upsample(Z, upsample) if upsample > 1 else np.asarray(Z, float)
    ny, nx = Z.shape
    lo, hi = z_range if z_range else (float(Z.min()), float(Z.max()))
    Zn = np.clip((Z - lo) / (hi - lo), 0, 1)
    ox, oy, oz = origin; sx, sy, sz = size
    V, F, C = [], [], []
    for j in range(ny):
        for i in range(nx):
            V.append((ox + sx * i / (nx - 1), oy + sy * j / (ny - 1), oz + sz * Zn[j, i])); C.append(cmap(Zn[j, i], cmap_name))
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i; F.append((a, a + 1, a + nx + 1, a + nx))
    if skirt:                                     # side walls down to the base: reads as a solid data block
        sc = skirt_color or srgb(214, 218, 224)
        ring = [j * nx for j in range(ny)][::-1] + list(range(nx)) + [j * nx + nx - 1 for j in range(ny)] + [(ny - 1) * nx + i for i in range(nx)][::-1]
        ring = [ring[0]] + [r for k, r in enumerate(ring[1:]) if r != ring[k]]
        base0 = len(V)
        for r in ring:
            V.append((V[r][0], V[r][1], oz)); C.append(sc)
        n = len(ring)
        for k in range(n):
            k2 = (k + 1) % n
            F.append((ring[k], ring[k2], base0 + k2, base0 + k))
    ob = mesh(name, V, F, mat_attr(name + "_m", emission=emission), smooth=True)
    _color_attr(ob, C)
    FRAME.extend([Vector((ox + dx * sx, oy + dy * sy, oz + dz * sz)) for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)])
    jmax, imax = np.unravel_index(np.argmax(Zn), Zn.shape)
    return ob, dict(peak=Vector((ox + sx * imax / (nx - 1), oy + sy * jmax / (ny - 1), oz + sz * Zn[jmax, imax])), lo=lo, hi=hi)


def colored_boxes(name, centers, sizes, colors, bevel=0.0, ground=False):
    """Many boxes in ONE mesh with per-box colour (matrices, attention maps, tile arrays, histograms)."""
    V, F, C = [], [], []
    for c, s, col in zip(centers, sizes, colors):
        sx, sy, sz = [q / 2 for q in s]; b0 = len(V)
        for (x, y, z) in [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz), (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)]:
            V.append((c[0] + x, c[1] + y, c[2] + z)); C.append(col)
        for f in [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]:
            F.append(tuple(b0 + i for i in f))
    ob = mesh(name, V, F, mat_attr(name + "_m"), smooth=False, ground=ground)
    _color_attr(ob, C)
    if bevel > 0:
        bv = ob.modifiers.new("bevel", "BEVEL"); bv.width = bevel; bv.segments = 2; bv.limit_method = "ANGLE"
    return ob


def colored_spheres(name, centers, r, colors, nu=16, nv=8, emission=0.25):
    """Point cloud / ions / graph nodes as ONE mesh with per-sphere colour."""
    V, F, C, M = [], [], [], []
    for c, col in zip(centers, colors):
        n0 = len(V); _uvsphere(V, F, M, tuple(c), r, 0, nu, nv); C.extend([col] * (len(V) - n0))
    ob = mesh(name, V, F, mat_attr(name + "_m", emission=emission), smooth=True)
    _color_attr(ob, C)
    return ob


def helix_pts(p0, p1, radius, turns=4.0, phase=0.0, n=240):
    """Helix around the segment p0->p1 (entanglement, photons, coupling).  Two phases 180 deg apart = double helix."""
    p0, p1 = Vector(p0), Vector(p1); x, y, z = _frame(p0, p1); L = (p1 - p0).length
    out = []
    for i in range(n + 1):
        t = i / n; a = phase + 2 * math.pi * turns * t; env = math.sin(math.pi * t) ** 0.35   # taper at the ends
        out.append(p0 + z * L * t + (x * math.cos(a) + y * math.sin(a)) * radius * env)
    return out


def wave_pts(p0, p1, amp, cycles=6.0, normal=(0, 0, 1), n=240, envelope=True):
    """Sinusoid along p0->p1 displaced along `normal` (signals, photons, carriers)."""
    p0, p1 = Vector(p0), Vector(p1); nv = Vector(normal).normalized()
    return [p0.lerp(p1, t) + nv * amp * math.sin(2 * math.pi * cycles * t) * (math.sin(math.pi * t) if envelope else 1.0)
            for t in [i / n for i in range(n + 1)]]


def frustum(name, quad0, quad1, mat, edges_mat=None, r_edge=1.6):
    """Translucent frustum between two quads (4 corners each; quad1 may be 4 copies of an apex).
    Used for convolution receptive fields, memory-to-compute mappings, beam/footprint projections."""
    q0 = [Vector(p) for p in quad0]; q1 = [Vector(p) for p in quad1]
    V = q0 + q1; F = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    ob = mesh(name, V, F, mat, smooth=False)
    if edges_mat is not None:
        for k in range(4):
            sweep(f"{name}_e{k}", [q0[k], q1[k]], r_edge, edges_mat, n=8)
    return ob


def helix_along(pts, radius, turns=5.0, phase=0.0, taper=True):
    """Wrap a helix around an arbitrary polyline (parallel-transport frame).  Use two phases (0, pi) for a double helix."""
    pts = [Vector(p) for p in pts]; m = len(pts)
    T = [(pts[min(i + 1, m - 1)] - pts[max(i - 1, 0)]).normalized() for i in range(m)]
    Nn = T[0].orthogonal().normalized(); out = []
    for i in range(m):
        if i > 0:
            ax = T[i - 1].cross(T[i])
            if ax.length > 1e-9:
                Nn = Matrix.Rotation(math.acos(max(-1.0, min(1.0, T[i - 1].dot(T[i])))), 3, ax.normalized()) @ Nn
        Bn = T[i].cross(Nn); t = i / (m - 1); a = phase + 2 * math.pi * turns * t
        env = math.sin(math.pi * t) ** 0.5 if taper else 1.0
        out.append(pts[i] + (Nn * math.cos(a) + Bn * math.sin(a)) * radius * env)
    return out
