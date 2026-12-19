"""Render every built-in blender_kit model side by side (hero tier, plus one context and one ghost),
or a close-up of a single model to inspect modelling defects.

    OCIO=... blender -b -P model_gallery.py -- <out.png>                    # gallery
    OCIO=... blender -b -P model_gallery.py -- <out.png> fixed_wing         # close-up of one model
Models: fixed_wing, quadrotor, car, tower, satellite.
"""
import os
import sys
sys.path.insert(0, os.environ.get("BKIT", os.path.dirname(os.path.abspath(__file__))))
import blender_kit as bk
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = argv[0] if argv else "gallery.png"
only = argv[1] if len(argv) > 1 else None
bk.reset(1)
P = bk.PAL
bk.stage_studio()
items = {
    "fixed_wing": lambda x: bk.fixed_wing("fw", (x, 0, 140), (1, -0.6, 0), 240, accent=P["blue"]),
    "quadrotor": lambda x: bk.quadrotor("qr", (x, 0, 140), (1, 0.3, 0), 260, accent=P["cyan"]),
    "car": lambda x: bk.car("car", (x, 0, 0), (1, -0.4, 0), 240, accent=P["orange"]),
    "tower": lambda x: bk.tower("bs", (x, 0, 0), 360, accent=P["blue"]),
    "satellite": lambda x: bk.satellite("sat", (x, 0, 220), 120, accent=P["gold"]),
}
if only:
    items[only](0.0)
else:
    for i, k in enumerate(items):
        items[k](i * 620.0)
    bk.fixed_wing("fw_ctx", (0, -520, 140), (1, -0.6, 0), 240, tier="context")
    bk.car("car_ghost", (1240, -520, 0), (1, -0.4, 0), 240, ghost=True)
cam = bk.camera(target=(1240 if not only else 0, -150, 140), elevation=30, azimuth=-12, dist=6000)
bk.lighting()
bk.render_settings("preview", aspect=3.0 if not only else 1.5, width_preview=1600 if not only else 900, spp_preview=48)
bk.autoframe(cam, bk.frame_points(), margins=(0.03, 0.03, 0.06, 0.06))
bk.render(out)
