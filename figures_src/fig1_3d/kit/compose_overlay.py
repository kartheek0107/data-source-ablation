"""Prepare assets for the TikZ overlay of a blender_kit render.

    python3 compose_overlay.py --render out/render_preview.png --anchors out/anchors_preview.json --out out \
        [--heatmap data.csv|data.npy --hm-range -30 0 --hm-extent xmin xmax ymin ymax [--hm-origin lower|upper]]

Writes into --out:
  scene_<mode>.jpg       render composited on white (JPEG q96, 4:4:4, 600 dpi tag)   <mode> taken from the render name
  anchors_<mode>.tex     \\coordinate (name) at (x,y);  -- unit square, origin bottom-left (TikZ)
  heatmap.png            (optional) viridis image of the matrix, clipped to --hm-range
  heatmap_cbar.png       (optional) vertical colour bar (top = high)
  heatmap_meta.tex       (optional) \\hmxmin \\hmxmax \\hmymin \\hmymax \\hmlo \\hmhi
Line/series data need no processing: pgfplots reads CSV directly (table[col sep=comma]).
"""
import argparse
import json
import os
import re
import numpy as np
from PIL import Image

VIRIDIS = np.array([[0.267, 0.005, 0.329], [0.283, 0.141, 0.458], [0.254, 0.265, 0.530], [0.207, 0.372, 0.553],
                    [0.164, 0.471, 0.558], [0.128, 0.567, 0.551], [0.135, 0.659, 0.518], [0.267, 0.749, 0.441],
                    [0.478, 0.821, 0.318], [0.741, 0.873, 0.150], [0.993, 0.906, 0.144]])


def viridis(x):
    x = np.clip(x, 0, 1) * (len(VIRIDIS) - 1)
    i = np.minimum(np.floor(x).astype(int), len(VIRIDIS) - 2)
    f = (x - i)[..., None]
    return VIRIDIS[i] * (1 - f) + VIRIDIS[i + 1] * f


ap = argparse.ArgumentParser()
ap.add_argument("--render", required=True); ap.add_argument("--anchors", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--heatmap"); ap.add_argument("--hm-range", nargs=2, type=float, default=[-30.0, 0.0])
ap.add_argument("--hm-extent", nargs=4, type=float); ap.add_argument("--hm-origin", default="lower", choices=["lower", "upper"])
ap.add_argument("--upscale", type=int, default=24)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
mode = re.sub(r"^render_|\.png$", "", os.path.basename(a.render))

im = Image.open(a.render).convert("RGBA")
bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
bg.convert("RGB").save(os.path.join(a.out, f"scene_{mode}.jpg"), quality=96, subsampling=0, dpi=(600, 600))

an = json.load(open(a.anchors))
lines = []
for k, v in an.items():
    if k == "resolution" or not isinstance(v, list) or len(v) != 2:
        continue
    if not re.fullmatch(r"[A-Za-z0-9]+", k):
        raise SystemExit(f"anchor name '{k}' must be letters/digits only (it becomes a TikZ coordinate)")
    lines.append(f"\\coordinate ({k}) at ({v[0]:.5f},{v[1]:.5f});")
open(os.path.join(a.out, f"anchors_{mode}.tex"), "w").write("\n".join(lines) + "\n")

if a.heatmap:
    M = np.load(a.heatmap) if a.heatmap.endswith(".npy") else np.loadtxt(a.heatmap, delimiter=",", comments="#")
    lo, hi = a.hm_range
    rgb = (viridis((np.clip(M, lo, hi) - lo) / (hi - lo)) * 255).astype(np.uint8)
    if a.hm_origin == "lower":          # row 0 = smallest y -> must be at the bottom of the image
        rgb = rgb[::-1]
    up = a.upscale
    Image.fromarray(rgb).resize((rgb.shape[1] * up, rgb.shape[0] * up), Image.NEAREST).save(os.path.join(a.out, "heatmap.png"))
    cb = (viridis(np.linspace(1, 0, 256))[:, None, :].repeat(8, axis=1) * 255).astype(np.uint8)
    Image.fromarray(cb).save(os.path.join(a.out, "heatmap_cbar.png"))
    ext = a.hm_extent or [-0.5, M.shape[1] - 0.5, -0.5, M.shape[0] - 0.5]
    with open(os.path.join(a.out, "heatmap_meta.tex"), "w") as f:
        f.write("\\def\\hmxmin{%.4g}\\def\\hmxmax{%.4g}\\def\\hmymin{%.4g}\\def\\hmymax{%.4g}\n" % tuple(ext))
        f.write("\\def\\hmlo{%.4g}\\def\\hmhi{%.4g}\n" % (lo, hi))
print(f"overlay assets written to {a.out} (mode {mode}, {len(lines)} anchors{', heatmap' if a.heatmap else ''})")
