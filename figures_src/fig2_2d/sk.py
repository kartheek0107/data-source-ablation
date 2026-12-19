"""Small SVG kit for systems-paper style figures (Helvetica-like sans + monospace code, pastel
blocks, hatched overhead boxes, black arrowheads). Units: pt. Text is measured with the real font
metrics so every box can be checked for overflow."""
import math
import re

from PIL import ImageFont

FONTS = {
    ("sans", 400, False): "/usr/share/fonts/urw-base35/NimbusSans-Regular.otf",
    ("sans", 700, False): "/usr/share/fonts/urw-base35/NimbusSans-Bold.otf",
    ("sans", 400, True): "/usr/share/fonts/urw-base35/NimbusSans-Italic.otf",
    ("sans", 700, True): "/usr/share/fonts/urw-base35/NimbusSans-BoldItalic.otf",
    ("mono", 400, False): "/usr/share/fonts/adobe-source-code-pro-fonts/SourceCodePro-Regular.otf",
    ("mono", 700, False): "/usr/share/fonts/adobe-source-code-pro-fonts/SourceCodePro-Bold.otf",
    ("mono", 400, True): "/usr/share/fonts/adobe-source-code-pro-fonts/SourceCodePro-It.otf",
    ("mono", 700, True): "/usr/share/fonts/adobe-source-code-pro-fonts/SourceCodePro-BoldIt.otf",
}
FAMILY = {"sans": "Nimbus Sans", "mono": "Source Code Pro"}
_cache = {}
OVERFLOW = []

C = dict(ink=(20, 20, 20), gray=(110, 110, 110), lgray=(190, 190, 190), dash=(150, 150, 150), white=(255, 255, 255),
         tag=(170, 25, 25), red=(200, 30, 30), green=(20, 130, 60), blue=(0, 90, 170), purple=(110, 60, 160),
         kw=(130, 40, 150), cm=(110, 120, 60), st=(170, 60, 30), num=(20, 110, 140), fn=(30, 80, 170),
         # pastel block fills (edge colour is always near-black)
         yellow=(250, 233, 166), green_f=(206, 233, 196), peach=(247, 204, 168), sky=(198, 222, 242),
         lilac=(221, 206, 236), pink=(246, 205, 205), beige=(226, 216, 196), mint=(196, 232, 226),
         mustard=(232, 190, 60), panel=(244, 244, 244))


def col(c):
    if isinstance(c, str):
        c = C.get(c, c)
        if isinstance(c, str):
            return c
    return "#%02x%02x%02x" % tuple(c)


def font(fam, w, it):
    k = (fam, w, it)
    if k not in _cache:
        _cache[k] = ImageFont.truetype(FONTS[k], 1000)
    return _cache[k]


# markup: **bold**  *italic*  [c=key]..[/c] colour  _{sub}  ^{sup}
TOK = re.compile(r"(\*\*|\*|\[c=[^\]]+\]|\[/c\]|_\{[^}]*\}|\^\{[^}]*\})")


TOKC = re.compile(r"(\[c=[^\]]+\]|\[/c\])")


def runs(s, w=400, it=False, color="ink", raw=False):
    out, bold, ital, cs = [], w, it, [color]
    for part in (TOKC if raw else TOK).split(s):
        if not part:
            continue
        if part == "**":
            bold = 700 if bold != 700 else w
        elif part == "*":
            ital = not ital
        elif part.startswith("[c="):
            cs.append(part[3:-1])
        elif part == "[/c]":
            cs.pop()
        elif part.startswith("_{") or part.startswith("^{"):
            out.append((part[2:-1], bold, ital, 1 if part[0] == "_" else -1, cs[-1]))
        else:
            out.append((part, bold, ital, 0, cs[-1]))
    return out


def width(s, size, fam="sans", w=400, it=False, raw=None):
    raw = (fam == "mono") if raw is None else raw
    tot = 0.0
    for t, b, i, sh, c in runs(s, w, it, raw=raw):
        fs = size * (0.7 if sh else 1)
        tot += font(fam, b, i).getlength(t) * fs / 1000
    return tot


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=7, fam="sans", w=400, it=False, color="ink", anchor="start", maxw=None, rot=None, raw=None):
    raw = (fam == "mono") if raw is None else raw
    wd = width(s, size, fam, w, it, raw)
    if maxw is not None and wd > maxw + 0.05:
        OVERFLOW.append((s, round(wd, 1), maxw))
    x0 = x - (wd / 2 if anchor == "middle" else wd if anchor == "end" else 0)
    tr = f' transform="rotate({rot} {x:.2f} {y:.2f})"' if rot else ""
    o = [f'<text xml:space="preserve" x="{x0:.2f}" y="{y:.2f}" font-family="{FAMILY[fam]}" font-size="{size}" '
         f'fill="{col(color)}"{tr}>']
    cur = 0.0
    for t, b, i, sh, c in runs(s, w, it, color, raw):
        target = (0.25 if sh == 1 else -0.38 if sh == -1 else 0) * size
        a = []
        if abs(target - cur) > 1e-6:
            a.append(f'dy="{target - cur:.2f}"')
        cur = target
        if sh:
            a.append(f'font-size="{size * 0.7:.2f}"')
        if b != 400:
            a.append(f'font-weight="{b}"')
        if i:
            a.append('font-style="italic"')
        if c != color:
            a.append(f'fill="{col(c)}"')
        o.append(f'<tspan {" ".join(a)}>{esc(t)}</tspan>' if a else esc(t))
    o.append("</text>")
    return "".join(o), wd


def T(*a, **k):
    return text(*a, **k)[0]


def rect(x, y, w, h, fill="white", stroke="ink", sw=0.8, rx=0, dash=None, op=None, hatch=False):
    f = "url(#hatch)" if hatch else (col(fill) if fill != "none" else "none")
    a = f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx}" fill="{f}"'
    if stroke:
        a += f' stroke="{col(stroke)}" stroke-width="{sw}"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
    if op is not None:
        a += f' fill-opacity="{op}"'
    return a + "/>"


def line(pts, color="ink", sw=0.8, dash=None, cap="butt"):
    d = "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts)
    a = f'<path d="{d}" fill="none" stroke="{col(color)}" stroke-width="{sw}" stroke-linecap="{cap}" stroke-linejoin="round"'
    return a + (f' stroke-dasharray="{dash}"' if dash else "") + "/>"


def curve(d, color="ink", sw=0.8, dash=None):
    a = f'<path d="{d}" fill="none" stroke="{col(color)}" stroke-width="{sw}"'
    return a + (f' stroke-dasharray="{dash}"' if dash else "") + "/>"


def head(tip, ux, uy, color="ink", L=4.2, Wd=3.0):
    tx, ty = tip
    bx, by = tx - ux * L, ty - uy * L
    px, py = -uy, ux
    pts = [(tx, ty), (bx + px * Wd / 2, by + py * Wd / 2), (bx - px * Wd / 2, by - py * Wd / 2)]
    return f'<path d="M{pts[0][0]:.2f},{pts[0][1]:.2f} L{pts[1][0]:.2f},{pts[1][1]:.2f} L{pts[2][0]:.2f},{pts[2][1]:.2f} Z" fill="{col(color)}"/>'


def arrow(pts, color="ink", sw=0.8, dash=None, L=4.2, Wd=3.0):
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    ln = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / ln, (y1 - y0) / ln
    body = pts[:-1] + [(x1 - ux * L * 0.8, y1 - uy * L * 0.8)]
    return line(body, color, sw, dash) + head((x1, y1), ux, uy, color, L, Wd)


def curved_arrow(p0, c0, c1, p1, color="ink", sw=0.8, dash=None, L=4.2, Wd=3.0):
    ux, uy = p1[0] - c1[0], p1[1] - c1[1]
    n = math.hypot(ux, uy)
    ux, uy = ux / n, uy / n
    e = (p1[0] - ux * L * 0.8, p1[1] - uy * L * 0.8)
    d = f"M{p0[0]:.2f},{p0[1]:.2f} C{c0[0]:.2f},{c0[1]:.2f} {c1[0]:.2f},{c1[1]:.2f} {e[0]:.2f},{e[1]:.2f}"
    return curve(d, color, sw, dash) + head(p1, ux, uy, color, L, Wd)


def circle(cx, cy, r, fill="white", stroke="ink", sw=0.8):
    return f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{col(fill)}" stroke="{col(stroke)}" stroke-width="{sw}"/>'


DEFS = ('<defs><pattern id="hatch" patternUnits="userSpaceOnUse" width="3.2" height="3.2" patternTransform="rotate(45)">'
        '<rect width="3.2" height="3.2" fill="#ffffff"/><line x1="0" y1="0" x2="0" y2="3.2" stroke="#8c8c8c" stroke-width="1.1"/>'
        '</pattern></defs>')


def svg(W, H, body, title):
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n<svg xmlns="http://www.w3.org/2000/svg" '
            f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{W}pt" height="{H}pt" '
            f'viewBox="0 0 {W} {H}" version="1.1"><title>{title}</title>{DEFS}'
            f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>{body}</svg>')


def tick(cx, cy, r=3.6, color="green", sw=0.8):
    return (circle(cx, cy, r, "white", color, sw) +
            line([(cx - r * 0.5, cy + r * 0.02), (cx - r * 0.12, cy + r * 0.42), (cx + r * 0.52, cy - r * 0.42)], color, 0.9, cap="round"))


def xmark(cx, cy, r=3.6, color="red", sw=0.8):
    d = r * 0.42
    return (circle(cx, cy, r, "white", color, sw) +
            line([(cx - d, cy - d), (cx + d, cy + d)], color, 0.9, cap="round") +
            line([(cx - d, cy + d), (cx + d, cy - d)], color, 0.9, cap="round"))


def checkmark(cx, cy, s=2.6, color="green", sw=1.0):
    return line([(cx - s, cy), (cx - s * 0.3, cy + s * 0.75), (cx + s, cy - s * 0.85)], color, sw, cap="round")
