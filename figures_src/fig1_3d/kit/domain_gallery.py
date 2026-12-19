"""Render the building blocks of one domain pack side by side (smoke test + visual catalogue).

    OCIO=... blender -b -P domain_gallery.py -- <out.png> quantum|compute|signal|ml
"""
import math
import os
import random
import sys
sys.path.insert(0, os.environ.get("BKIT", os.path.dirname(os.path.abspath(__file__))))
import blender_kit as bk
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = argv[0] if argv else "gallery.png"; dom = argv[1] if len(argv) > 1 else "quantum"
bk.reset(2); P = bk.PAL
bk.stage_studio()

if dom == "quantum":
    import kit_quantum as kq
    kq.bloch_sphere("bloch", (-1500, 0, 320), 220, theta=0.85, phi=0.7)
    chip = kq.transmon_chip("chip", (-350, 0, 0), 3, 3, 230, highlight={(0, 1): P["orange"], (2, 1): P["orange"]})
    kq.entangle("ent", chip["qubits"][(0, 1)], chip["qubits"][(2, 1)], P["purple"])
    kq.ion_trap("trap", (900, 0, 260), n=7, lasers={2: (0, -1, 1), 4: (0, -1, 1)})
    kq.cryostat("fridge", (2100, 0, 0), stages=5, top_r=300, height=1200)
    kq.circuit3d("qc", (-1700, -900, 60), 3, [(0, 0, "H"), (1, 0, "CX", 1), (2, 1, "CX", 2), (3, 2, "RZ"), (4, 0, "M"), (4, 1, "M"), (4, 2, "M")], step=190)
elif dom == "compute":
    import kit_compute as kc
    pk = kc.package("pkg", (-1500, 0, 0), (1100, 1100), (760, 760))
    kinds = {"clb": bk.srgb(206, 212, 222), "dsp": P["blue"], "bram": P["teal"]}
    kc.tile_array("fpga", (-1500, 0, 0), 10, 10, 70, z=pk["die_top"], kind_fn=lambda i, j: "dsp" if i % 5 == 2 else "bram" if i % 5 == 4 else "clb", kind_colors=kinds)
    tops = kc.tile_array("cgra", (0, 0, 0), 4, 4, 170, height=40, kind_fn=lambda i, j: "on" if (i + j) % 3 == 0 else None, kind_colors={"on": P["blue"]})
    kc.mesh_links("noc", tops, 4, 4, torus=True)
    nodes = {"a": (0, 0, 520), "b": (-150, 0, 380), "c": (150, 0, 380), "d": (0, 0, 240)}
    kc.dfg("dfg", nodes, [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")], {"a": P["orange"], "b": P["blue"], "c": P["cyan"], "d": P["teal"]})
    kc.hbm_stack("hbm", (900, 0, 0), layers=8)
    for k in range(3):
        kc.rack(f"rack{k}", (1500 + k * 190, 0, 0), accent=P["blue"], active={1, 2, 5} if k == 1 else set(), tier="hero" if k == 1 else "context")
elif dom == "signal":
    import kit_signal as ks
    import numpy as np
    x = np.linspace(-3, 3, 40); y = np.linspace(-3, 3, 32); X, Y = np.meshgrid(x, y)
    Z = 20 * np.log10(np.abs(np.sinc(X) * np.sinc(Y)) + 1e-3)
    ks.surface_plot("surf", Z, (-1900, -500, 0), (1100, 900, 420), z_range=(-30, 0))
    ks.waterfall("wf", [list(np.exp(-((np.linspace(0, 1, 120) - (0.3 + 0.08 * k)) / 0.05) ** 2) + 0.05 * np.random.RandomState(k).rand(120)) for k in range(7)],
                 (-400, -500, 0), (900, 900, 300))
    pos = ks.antenna_array("upa", (1100, 0, 0), 8, 8, 50)
    ks.radiation_lobe("lobe", (1100, 0, 20), ks.array_factor_db(8, 8, steer=(0.35, 0.0)), scale=650, direction=(0, 0, 1))
    ks.signal_ribbon("chirp", [math.sin(2 * math.pi * (3 * t + 6 * t * t)) for t in np.linspace(0, 1, 400)], (-400, -900, 60), (600, -900, 60), 60, P["orange"])
elif dom == "ml":
    import kit_ml as km
    km.cnn("cnn", (-2000, 0, 300), [dict(w=320, h=320, maps=3, color=P["teal"]), dict(w=240, h=240, maps=8, color=P["blue"]),
                                    dict(w=160, h=160, maps=12, color=P["blue"]), dict(w=90, h=90, maps=16, color=P["purple"])], spacing=200)
    rs = random.Random(3); M = [[math.exp(-abs(i - j) / 2.0) + 0.15 * rs.random() for j in range(8)] for i in range(8)]
    km.matrix_cells("attn", (300, 0, 0), M, cell=46, cmap_name="magma", height=70)
    km.transformer_block("tf", (1150, 0, 0), n_repeat_ghost=2)
    pts, lab = [], []
    for k, c in enumerate(((0, 0, 0), (260, 120, 160), (-80, 260, 260))):
        for _ in range(60):
            pts.append(Vector((1900 + c[0] + rs.gauss(0, 60), c[1] + rs.gauss(0, 60), 300 + c[2] + rs.gauss(0, 60)))); lab.append(k)
    km.point_cloud("emb", pts, lab, {0: P["blue"], 1: P["orange"], 2: P["teal"]})
    km.mlp("mlp", (-1500, -900, 300), [3, 5, 5, 2])

cam = bk.camera(target=(0, 0, 300), elevation=26, azimuth=-14, dist=9000)
bk.lighting()
bk.render_settings("preview", aspect=2.6, width_preview=1800, spp_preview=40)
bk.autoframe(cam, bk.frame_points(), margins=(0.02, 0.02, 0.05, 0.05))
bk.render(out)
