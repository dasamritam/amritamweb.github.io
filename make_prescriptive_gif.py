#!/usr/bin/env python3
"""
Generate gif-prescriptive.gif: a dose raised in prescribed steps (staircase) while the
symptom (curve) comes down into the target band and stays there.

Usage:  python make_prescriptive_gif.py
Output: gif-prescriptive.gif  (420x280 px, same dark ground and copper as the other GIFs)
"""
import math
from PIL import Image, ImageDraw, ImageFilter

W, H, S = 420, 280, 3                 # output size, supersampling
BG, COPPER, CREAM = (10, 11, 16), (208, 138, 79), (236, 231, 220)
X0, X1 = 34, 392
STEPS = [(0.00, 0.10), (0.16, 0.34), (0.34, 0.56), (0.54, 0.74), (0.72, 0.66)]   # (time, dose)
N, HOLD = 64, 14

def mix(c, a):
    return tuple(round(BG[i] + (c[i] - BG[i]) * a) for i in range(3))

def dose(t):
    return [d for s, d in STEPS if t >= s][-1]

M = 1200
sym, x = [], 1.0
for i in range(M + 1):
    t = i / M
    goal = 1.08 - 1.18 * dose(t)
    x += (goal - x) * 0.0095
    sym.append(x + 0.045 * math.exp(-2.2 * t) * math.sin(74 * t) + 0.012 * math.sin(41 * t))

px = lambda t: (X0 + (X1 - X0) * t) * S
y_sym = lambda v: (30 + (1.08 - v) * 122) * S
y_dose = lambda d: (258 - d * 62) * S

def frame(k):
    im = Image.new("RGB", (W * S, H * S), BG)
    d = ImageDraw.Draw(im)
    top, bot = y_sym(0.40), y_sym(0.16)
    d.rectangle([px(0), top, px(1), bot], fill=mix(COPPER, .13))
    for y in (top, bot):
        for q in range(0, 60, 2):
            d.line([px(q / 60), y, px((q + 1) / 60), y], fill=mix(COPPER, .55), width=S)
    # the whole prescription is known beforehand: draw it faintly
    pts = []
    for i, (s, v) in enumerate(STEPS):
        e = STEPS[i + 1][0] if i + 1 < len(STEPS) else 1.0
        pts += [(px(s), y_dose(v)), (px(e), y_dose(v))]
    d.line(pts, fill=mix(CREAM, .20), width=S, joint="curve")
    done = [(px(j / M), y_dose(dose(j / M))) for j in range(int(k * M) + 1)]
    if len(done) > 1:
        d.polygon(done + [(done[-1][0], 262 * S), (px(0), 262 * S)], fill=mix(COPPER, .10))
        d.line(done, fill=mix(COPPER, .85), width=round(1.6 * S), joint="curve")
    cur = [(px(j / M), y_sym(sym[j])) for j in range(int(k * M) + 1)]
    if len(cur) > 1:
        glow = Image.new("L", im.size, 0)
        ImageDraw.Draw(glow).line(cur, fill=120, width=7 * S, joint="curve")
        im.paste(Image.new("RGB", im.size, COPPER), mask=glow.filter(ImageFilter.GaussianBlur(5 * S)).point(lambda v: v * 0.55))
        d = ImageDraw.Draw(im)
        d.line(cur, fill=CREAM, width=round(2.2 * S), joint="curve")
        x, y = cur[-1]; r = 4 * S
        d.ellipse([x - r, y - r, x + r, y + r], fill=CREAM)
    return im.resize((W, H), Image.LANCZOS)

if __name__ == "__main__":
    fr = [frame((i + 1) / N) for i in range(N)]
    pal = fr[-1].quantize(48)
    fr = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in fr]
    fr[0].save("gif-prescriptive.gif", save_all=True, append_images=fr[1:],
               duration=[60] * (N - 1) + [60 * HOLD], loop=0, optimize=True)
