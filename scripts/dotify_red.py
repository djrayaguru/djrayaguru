#!/usr/bin/env python3
"""
dotify_red.py — turns a (already-cutout, transparent-background) photo into a
dot-matrix SVG portrait in a dark red / black theme, with a top-down "reveal"
animation on load.

Usage:
    python3 dotify_red.py cutout.png -o ../assets/portrait --cols 68
"""
import argparse
import numpy as np
from PIL import Image
import cv2


def equalize_masked(gray, alpha, low=1, high=99):
    """Contrast-stretch the grayscale values that actually belong to the
    subject (alpha > 0), ignoring the transparent background so it doesn't
    drag the histogram down."""
    fg = gray[alpha > 20]
    if fg.size == 0:
        return gray
    lo, hi = np.percentile(fg, [low, high])
    if hi <= lo:
        return gray
    out = (gray.astype(np.float32) - lo) / (hi - lo)
    return np.clip(out, 0, 1) * 255


def add_detail(gray, amount=0.5, radius=15):
    blurred = cv2.GaussianBlur(gray, (0, 0), radius)
    sharp = gray + amount * (gray - blurred)
    return np.clip(sharp, 0, 255)


def lerp(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def brightness_to_color(t):
    """3-stop dark red -> ember gradient. t in [0,1]."""
    stops = [
        (0.00, (12, 2, 2)),
        (0.45, (120, 12, 12)),
        (0.75, (205, 35, 22)),
        (1.00, (255, 143, 60)),
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t0 <= t <= t1:
            local_t = 0 if t1 == t0 else (t - t0) / (t1 - t0)
            r, g, b = lerp(c0, c1, local_t)
            return int(r), int(g), int(b)
    return stops[-1][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("-o", "--out", required=True, help="output path prefix (no extension)")
    ap.add_argument("--cols", type=int, default=68)
    ap.add_argument("--detail", type=float, default=0.5)
    ap.add_argument("--reveal-time", type=float, default=2.2, help="total sweep duration (s)")
    ap.add_argument("--reveal-fade", type=float, default=0.5, help="per-row fade duration (s)")
    ap.add_argument("--bg", default="#050203")
    args = ap.parse_args()

    im = Image.open(args.input).convert("RGBA")
    w, h = im.size
    cols = args.cols
    rows = round(cols * h / w)

    arr = np.array(im).astype(np.float32)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2])

    gray = equalize_masked(gray, alpha)
    gray = add_detail(gray, amount=args.detail)

    cell_w = w / cols
    cell_h = h / rows

    cells = []  # (col, row, brightness 0-1, coverage 0-1)
    for r in range(rows):
        y0, y1 = int(r * cell_h), int((r + 1) * cell_h)
        for c in range(cols):
            x0, x1 = int(c * cell_w), int((c + 1) * cell_w)
            a_cell = alpha[y0:y1, x0:x1]
            cov = a_cell.mean() / 255.0
            if cov < 0.08:
                continue
            g_cell = gray[y0:y1, x0:x1]
            w_cell = a_cell / 255.0
            if w_cell.sum() <= 0:
                continue
            b = float((g_cell * w_cell).sum() / w_cell.sum()) / 255.0
            cells.append((c, r, b, cov))

    svg_w, svg_h = 640, round(640 * h / w)
    px_w, px_h = svg_w / cols, svg_h / rows

    delay_per_row = (args.reveal_time - args.reveal_fade) / max(rows - 1, 1)

    rows_svg = {}
    for c, r, b, cov in cells:
        cx = (c + 0.5) * px_w
        cy = (r + 0.5) * px_h
        min_r, max_r = 0.16, 0.50
        radius = (min_r + (max_r - min_r) * b) * min(px_w, px_h) * cov
        if radius < 0.35:
            continue
        color = brightness_to_color(b)
        hexcol = "#%02x%02x%02x" % color
        glow = ' filter="url(#glow)"' if b > 0.72 else ""
        circle = f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{radius:.2f}" fill="{hexcol}"{glow}/>'
        rows_svg.setdefault(r, []).append(circle)

    body = []
    for r in sorted(rows_svg.keys()):
        begin = r * delay_per_row
        group_circles = "".join(rows_svg[r])
        body.append(
            f'<g opacity="0">{group_circles}'
            f'<animate attributeName="opacity" from="0" to="1" '
            f'begin="{begin:.3f}s" dur="{args.reveal_fade:.2f}s" '
            f'fill="freeze" calcMode="spline" keySplines="0.25 0.1 0.25 1"/></g>'
        )

    svg = f'''<svg viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg">
<defs>
<filter id="glow" x="-60%" y="-60%" width="220%" height="220%">
<feGaussianBlur stdDeviation="1.1" result="blur"/>
<feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
</filter>
</defs>
<rect x="0" y="0" width="{svg_w}" height="{svg_h}" fill="{args.bg}"/>
{"".join(body)}
</svg>'''

    out_path = f"{args.out}.svg"
    with open(out_path, "w") as f:
        f.write(svg)
    print(f"wrote {out_path}  ({cols}x{rows} grid, {len(cells)} dots)")


if __name__ == "__main__":
    main()
