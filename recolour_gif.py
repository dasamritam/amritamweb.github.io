#!/usr/bin/env python3
"""
Give a copper-on-black GIF the colours of the dark and the light version of the site.
Only the colour tables in the file change, so every frame stays exactly as it was drawn.

Usage:  python recolour_gif.py gif-nonlinear-bode.gif
Output: gif-nonlinear-bode-dark.gif, gif-nonlinear-bode-light.gif

The three colours per version are ground, accent and highlight; they match index.html.
"""
import sys

VERSIONS = {
    "dark":  [(9, 13, 27), (84, 199, 236), (229, 236, 247)],
    "light": [(246, 246, 243), (200, 25, 25), (24, 26, 34)],
}
BLACK, COPPER, CREAM = 0.045, 0.60, 0.93  # brightness of the three in the original


def recolour(rgb, stops):
    """Place a colour by its brightness between ground, accent and highlight."""
    y = (0.40 * rgb[0] + 0.45 * rgb[1] + 0.15 * rgb[2]) / 255
    if y <= COPPER:
        t, a, b = max(0, (y - BLACK) / (COPPER - BLACK)), stops[0], stops[1]
    else:
        t, a, b = min(1, (y - COPPER) / (CREAM - COPPER)), stops[1], stops[2]
    return bytes(round(p + (q - p) * t) for p, q in zip(a, b))


def tables(data):
    """Start and number of colours of every colour table in a GIF."""
    size = lambda flags: 2 << (flags & 7) if flags & 0x80 else 0
    n, at = size(data[10]), 13
    if n:
        yield at, n
    at += 3 * n
    while data[at] != 0x3B:
        if data[at] == 0x21:            # extension
            at += 2
        else:                           # frame
            n = size(data[at + 9])
            at += 10
            if n:
                yield at, n
            at += 3 * n + 1
        while data[at]:                 # skip the data blocks
            at += data[at] + 1
        at += 1


for source in sys.argv[1:]:
    original = open(source, "rb").read()
    for name, stops in VERSIONS.items():
        out = bytearray(original)
        for start, count in tables(original):
            for i in range(start, start + 3 * count, 3):
                out[i:i + 3] = recolour(original[i:i + 3], stops)
        open(source.replace(".gif", f"-{name}.gif"), "wb").write(out)
