"""kit_ml -- machine-learning building blocks on top of blender_kit.

    feature_stack(...)    a tensor drawn as a stack of thin feature-map slabs (CNN activations)
    tensor_box(...)       a solid tensor block with a grid on its front face (embeddings, weights, KV cache)
    conv_frustum(...)     translucent receptive-field pyramid from a patch on one tensor to a point on the next
    cnn(...)              lays out a list of layer specs along +x and connects them -> anchors per layer
    matrix_cells(...)     attention / weight / confusion matrix from REAL values (colour + optional height)
    point_cloud(...)      embedding space scatter (per-class colours)
    mlp(...)              fully connected layers as nodes + thin edges
    transformer_block(...) stacked rounded slabs (attention / norm / FFN) with residual arcs -> anchors
Colour roles: input/data = teal; conv/feature maps = blue; attention = orange; FFN/MLP = purple; norm = light;
output/prediction = red or magenta; gradients/backward = slate dashed.
"""
import math
from mathutils import Vector
import blender_kit as bk


def feature_stack(name, center, w, h, n_maps=6, gap=None, thick=None, color=None, axis=(1, 0, 0), grid=True):
    """n thin slabs (w along y, h along z) spaced along `axis` (default +x) around center."""
    c = Vector(center); color = color or bk.PAL["blue"]; a = Vector(axis).normalized()
    thick = thick or max(4.0, 0.03 * h); gap = gap if gap is not None else thick * 1.8
    cs, ss, cols = [], [], []
    for k in range(n_maps):
        off = (k - (n_maps - 1) / 2) * gap
        cs.append(c + a * off); ss.append((thick, w, h)); f = 0.75 + 0.25 * k / max(n_maps - 1, 1)
        cols.append(tuple(min(1.0, ch * f + (1 - f) * 0.85) for ch in color[:3]) + (1.0,))
    bk.colored_boxes(name, cs, ss, cols, bevel=min(2.0, thick * 0.3))
    if grid:                                                      # cell grid on the front-most map
        gm = bk.mat_grid_panel(name + "_grid", line=bk.srgb(255, 255, 255), fill=color, cells=max(4, int(w / 40)), line_w=0.04, fill_alpha=0.0)
        front = c + a * ((n_maps - 1) / 2 * gap + thick / 2 + 0.6)
        V = [front + Vector((0, -w / 2, -h / 2)), front + Vector((0, w / 2, -h / 2)), front + Vector((0, w / 2, h / 2)), front + Vector((0, -w / 2, h / 2))]
        bk.mesh(name + "_gridp", V, [(0, 1, 2, 3)], gm, smooth=False, uvs=[(0, 0), (1, 0), (1, 1), (0, 1)])
    depth = (n_maps - 1) * gap + thick
    bk.FRAME.extend([c + a * (sx * depth / 2) + Vector((0, sy * w / 2, sz * h / 2)) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)])
    return dict(front=c + a * (depth / 2), back=c - a * (depth / 2), top=c + Vector((0, 0, h / 2)), w=w, h=h, depth=depth)


def tensor_box(name, center, size, color=None, cells=(8, 8), alpha=1.0):
    """Solid block (size = (dx, dy, dz)) with a grid panel on its -y (camera-facing) side."""
    c = Vector(center); color = color or bk.PAL["purple"]
    bk.box(name, c, size, bk.mat_pbr(name + "_m", color, rough=0.35, coat=0.5, emission=color, estr=0.15, alpha=alpha), bevel=3)
    gm = bk.mat_grid_panel(name + "_g", line=bk.srgb(255, 255, 255), fill=color, cells=cells[0], line_w=0.05, fill_alpha=0.0)
    y = c.y - size[1] / 2 - 0.8
    V = [Vector((c.x - size[0] / 2, y, c.z - size[2] / 2)), Vector((c.x + size[0] / 2, y, c.z - size[2] / 2)),
         Vector((c.x + size[0] / 2, y, c.z + size[2] / 2)), Vector((c.x - size[0] / 2, y, c.z + size[2] / 2))]
    bk.mesh(name + "_gp", V, [(0, 1, 2, 3)], gm, smooth=False, uvs=[(0, 0), (1, 0), (1, 1), (0, 1)])
    bk.FRAME.extend([c + Vector((sx * size[0] / 2, sy * size[1] / 2, sz * size[2] / 2)) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)])
    return dict(top=c + Vector((0, 0, size[2] / 2)), center=c)


def conv_frustum(name, face_center, patch, apex, color=None, alpha=0.16):
    """Receptive-field pyramid: square patch (side `patch`, in the y-z plane at face_center) -> apex point."""
    color = color or bk.PAL["orange"]; f = Vector(face_center); h = patch / 2
    quad = [f + Vector((0, -h, -h)), f + Vector((0, h, -h)), f + Vector((0, h, h)), f + Vector((0, -h, h))]
    m = bk.mat_emit(name + "_m", color, 1.0, alpha=alpha); em = bk.mat_emit(name + "_e", color, 1.2, alpha=0.9)
    bk.frustum(name, quad, [Vector(apex)] * 4, m, edges_mat=em, r_edge=1.8)
    bk.sweep(name + "_patch", quad + [quad[0]], 2.6, em, n=6, caps=False)


def cnn(name, origin, layers, spacing=260.0, frustums=True):
    """layers: [dict(w, h, maps, color), ...] laid out along +x starting at origin (centres share y, z).
    Returns per-layer anchors (front/back/top).  Frustums link a patch on layer k to a point on layer k+1."""
    o = Vector(origin); x = o.x; out = []
    for k, L in enumerate(layers):
        maps = L.get("maps", 6); thick = max(4.0, 0.03 * L["h"]); gap = thick * 1.8
        depth = (maps - 1) * gap + thick
        cx = x + depth / 2
        an = feature_stack(f"{name}_L{k}", (cx, o.y, o.z), L["w"], L["h"], maps, gap, thick, L.get("color"))
        out.append(an); x = cx + depth / 2 + spacing
    if frustums:
        for k in range(len(out) - 1):
            a, b = out[k], out[k + 1]
            patch = 0.32 * min(a["w"], a["h"])
            fc = a["front"] + Vector((0, 0.12 * a["w"], 0.1 * a["h"]))
            ap = b["back"] + Vector((0, 0.10 * b["w"], 0.08 * b["h"]))
            conv_frustum(f"{name}_F{k}", fc, patch, ap)
    return out


def matrix_cells(name, center, M, cell=40.0, gap=4.0, cmap_name="viridis", v_range=None, height=0.0, base_h=6.0):
    """Matrix of real values as coloured tiles (optionally extruded by value) in the horizontal plane, row 0 at the back."""
    c = Vector(center); n_r = len(M); n_c = len(M[0])
    flat = [v for row in M for v in row]; lo, hi = v_range if v_range else (min(flat), max(flat))
    cs, ss, cols = [], [], []
    for i in range(n_r):
        for j in range(n_c):
            f = (M[i][j] - lo) / (hi - lo) if hi > lo else 0.5
            hgt = base_h + height * f
            cs.append(c + Vector(((j - (n_c - 1) / 2) * (cell + gap), ((n_r - 1) / 2 - i) * (cell + gap), hgt / 2)))
            ss.append((cell, cell, hgt)); cols.append(bk.cmap(f, cmap_name))
    bk.colored_boxes(name, cs, ss, cols, bevel=1.0)
    W = n_c * (cell + gap); H = n_r * (cell + gap)
    bk.FRAME.extend([c + Vector((sx * W / 2, sy * H / 2, 0)) for sx in (1, -1) for sy in (1, -1)])
    return dict(tl=c + Vector((-W / 2, H / 2, 0)), br=c + Vector((W / 2, -H / 2, 0)), center=c)


def point_cloud(name, pts, labels, colors, r=10.0):
    """Embedding scatter: pts list of xyz, labels list of keys into colors {label: linear RGBA}."""
    bk.colored_spheres(name, pts, r, [colors[l] for l in labels], 12, 6, emission=0.35)
    bk.FRAME.extend([Vector(p) for p in pts[:: max(1, len(pts) // 50)]])


def mlp(name, origin, sizes, dx=260.0, dz=70.0, node_r=16.0, colors=None, edge_alpha=0.35):
    """Fully connected layers along +x; nodes spaced along z.  Returns node positions per layer."""
    o = Vector(origin); layers = []
    for k, n in enumerate(sizes):
        layers.append([o + Vector((k * dx, 0, (i - (n - 1) / 2) * dz)) for i in range(n)])
    em = bk.mat_emit(name + "_e", bk.srgb(150, 160, 174), 1.0, alpha=edge_alpha)
    for k in range(len(layers) - 1):
        for a in layers[k]:
            for b in layers[k + 1]:
                bk.sweep(f"{name}_e{k}_{a.z:.0f}_{b.z:.0f}", [a, b], 1.6, em, n=6)
    cols = colors or [bk.PAL["teal"]] + [bk.PAL["purple"]] * (len(sizes) - 2) + [bk.PAL["red"]]
    allp, allc = [], []
    for k, L in enumerate(layers):
        allp += L; allc += [cols[min(k, len(cols) - 1)]] * len(L)
    bk.colored_spheres(name + "_n", allp, node_r, allc, 20, 10, emission=0.3)
    bk.FRAME.extend(allp)
    return layers


def transformer_block(name, center, w=420.0, d=240.0, colors=None, gap=34.0, n_repeat_ghost=0):
    """Encoder block as a tower of rounded slabs (bottom->top): attention, add&norm, FFN, add&norm, with residual arcs.
    Returns slab anchors {attn, norm1, ffn, norm2, top, bottom}.  n_repeat_ghost draws faint copies above (xN layers)."""
    c = Vector(center); colors = colors or {}
    spec = [("attn", 120, colors.get("attn", bk.PAL["orange"])), ("norm1", 34, colors.get("norm", bk.srgb(226, 230, 236))),
            ("ffn", 120, colors.get("ffn", bk.PAL["purple"])), ("norm2", 34, colors.get("norm", bk.srgb(226, 230, 236)))]
    z = c.z; an = {"bottom": Vector((c.x, c.y, z))}
    for key, h, col in spec:
        bk.box(f"{name}_{key}", Vector((c.x, c.y, z + h / 2)), (w, d, h), bk.mat_pbr(f"{name}_{key}_m", col, rough=0.35, coat=0.5,
                                                                                         emission=col, estr=0.15), bevel=12)
        an[key] = Vector((c.x + w / 2, c.y, z + h / 2)); z += h + gap
    an["top"] = Vector((c.x, c.y, z - gap))
    res = bk.mat_line(name + "_res", bk.srgb(96, 106, 120), dash=None)
    for (a, b) in (("bottom", "norm1"), ("norm1", "norm2")):
        p0 = Vector((c.x - w / 2 - 10, c.y, an[a].z + (12 if a == "bottom" else 0))); p1 = Vector((c.x - w / 2 - 10, c.y, an[b].z))
        pts = [p0 + (p1 - p0) * t + Vector((-90 * math.sin(math.pi * t), 0, 0)) for t in [i / 30 for i in range(31)]]
        bk.sweep(f"{name}_res{a}", pts, 4.0, res, n=8)
    for k in range(n_repeat_ghost):
        zz = z + k * 60
        bk.box(f"{name}_ghost{k}", Vector((c.x, c.y, zz + 20)), (w, d, 40), bk.mat_ghost(f"{name}_gm{k}"), bevel=12)
    bk.FRAME.extend([c + Vector((sx * w / 2 + (-120 if sx < 0 else 0), sy * d / 2, zz)) for sx in (1, -1) for sy in (1, -1) for zz in (0, z - c.z + 60 * n_repeat_ghost)])
    return an
