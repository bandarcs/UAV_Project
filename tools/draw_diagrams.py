# أداة رسم المخططات: ترسم مخطط معمارية النظام ودورة التطوير ودورة حياة النموذج بصيغة SVG وPNG للتقرير.
"""Draw the project diagrams as SVG (sharp at any size) and PNG (for the report).

Style follows the team's draw.io diagrams: Arial, bold labels, teal / blue / purple palette, large text.
Run:  python tools/draw_diagrams.py        → docs/figures/System_Architecture (.svg, .png)

The use case, data flow and flowchart diagrams are the team's own draw.io diagrams
(docs/figures/*.drawio), updated for the final version; edit them in draw.io.
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"

INK = "#203b38"
TEAL = "#32645c"
TEAL_FILL = "#f1f7f5"
GREEN_FILL = "#e4f0eb"
BLUE = "#285674"
BLUE_FILL = "#edf5fa"
PURPLE = "#55416c"
PURPLE_FILL = "#f4eff8"
GREY = "#7a8a87"
AMBER = "#9a6a12"
AMBER_FILL = "#fbf4e6"


# أداة بسيطة لكتابة ملف SVG: مربعات، أشكال بيضاوية، معيّنات، أسهم ونصوص.
class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.parts = w, h, []
        self.parts.append(
            f'<defs>'
            f'<marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0 0L10 5L0 10z" fill="{TEAL}"/></marker>'
            f'<marker id="ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0 0L10 5L0 10z" fill="{BLUE}"/></marker>'
            f'<marker id="ag" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0 0L10 5L0 10z" fill="{GREY}"/></marker></defs>')

    def text(self, x, y, s, size=30, weight=700, color=INK, anchor="middle", italic=False):
        style = ' font-style="italic"' if italic else ""
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" '
                          f'text-anchor="{anchor}"{style}>{escape(s)}</text>')

    def lines(self, cx, cy, rows, size=30, weight=700, color=INK, gap=1.25):
        """rows: list of str or (str, size, weight, color). Centred block around cy."""
        rows = [(r, size, weight, color) if isinstance(r, str) else r for r in rows]
        total = sum(r[1] * gap for r in rows)
        y = cy - total / 2 + rows[0][1] * 0.9
        for s, sz, wt, col in rows:
            self.text(cx, y, s, sz, wt, col)
            y += sz * gap

    def box(self, x, y, w, h, rows, fill=TEAL_FILL, stroke=TEAL, sw=4, rx=18, size=30, dash=False):
        d = ' stroke-dasharray="14 10"' if dash else ""
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
                          f'stroke-width="{sw}"{d}/>')
        if rows:
            self.lines(x + w / 2, y + h / 2, rows, size)
        return (x, y, w, h)

    def ellipse(self, cx, cy, rx, ry, rows, fill=BLUE_FILL, stroke=BLUE, size=28, dash=False):
        d = ' stroke-dasharray="14 10"' if dash else ""
        self.parts.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="{fill}" stroke="{stroke}" '
                          f'stroke-width="4"{d}/>')
        self.lines(cx, cy, rows, size)

    def diamond(self, cx, cy, w, h, rows, size=28):
        pts = f"{cx},{cy - h / 2} {cx + w / 2},{cy} {cx},{cy + h / 2} {cx - w / 2},{cy}"
        self.parts.append(f'<polygon points="{pts}" fill="{GREEN_FILL}" stroke="{TEAL}" stroke-width="4"/>')
        self.lines(cx, cy, rows, size)

    def terminal(self, cx, cy, w, h, label, size=30):
        self.parts.append(f'<rect x="{cx - w / 2}" y="{cy - h / 2}" width="{w}" height="{h}" rx="{h / 2}" '
                          f'fill="{TEAL}" stroke="{TEAL}" stroke-width="4"/>')
        self.text(cx, cy + size * 0.35, label, size, 700, "#ffffff")

    def arrow(self, pts, label=None, lx=None, ly=None, color=TEAL, sw=4, dash=False, marker="a", lsize=24,
              lanchor="middle", both=False):
        d = "M" + " L".join(f"{x} {y}" for x, y in pts)
        dash_s = ' stroke-dasharray="12 9"' if dash else ""
        start = f' marker-start="url(#{marker})"' if both else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{dash_s}{start} '
                          f'marker-end="url(#{marker})"/>')
        if label:
            if lx is None:
                (x1, y1), (x2, y2) = pts[0], pts[-1]
                lx, ly = (x1 + x2) / 2, (y1 + y2) / 2 - 12
            self.text(lx, ly, label, lsize, 400, INK if color == TEAL else color, lanchor, italic=False)

    def line(self, pts, color=TEAL, sw=4, dash=False):
        d = "M" + " L".join(f"{x} {y}" for x, y in pts)
        dash_s = ' stroke-dasharray="12 9"' if dash else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{dash_s}/>')

    def actor(self, cx, top, label, color=TEAL):
        h = 0
        self.parts.append(f'<circle cx="{cx}" cy="{top + 30}" r="30" fill="#ffffff" stroke="{color}" stroke-width="5"/>')
        self.line([(cx, top + 60), (cx, top + 150)], color, 5)
        self.line([(cx - 55, top + 95), (cx + 55, top + 95)], color, 5)
        self.line([(cx, top + 150), (cx - 45, top + 220)], color, 5)
        self.line([(cx, top + 150), (cx + 45, top + 220)], color, 5)
        self.text(cx, top + 270 + h, label, 36, 700)

    def title(self, s, sub=None):
        self.text(self.w / 2, 70, s, 44, 700)
        if sub:
            self.text(self.w / 2, 118, sub, 26, 400, GREY)

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
               f'height="{self.h}" font-family="Arial, sans-serif"><rect width="100%" height="100%" fill="#ffffff"/>'
               + "".join(self.parts) + "</svg>")
        (OUT / f"{name}.svg").write_text(svg, encoding="utf-8")
        try:
            import cairosvg
            cairosvg.svg2png(bytestring=svg.encode(), write_to=str(OUT / f"{name}.png"), output_width=2400)
        except ImportError:
            print("cairosvg not installed: SVG only")
        print("wrote", OUT / f"{name}.svg")


# ----------------------------------------------------------------------------------------------
# مخطط معمارية النظام.
def architecture():
    """The UAV camera, the ground station (five automatic components in two rows) and the Admin who views the results."""
    s = Svg(2000, 960)
    s.title("System Architecture")
    w, h, gap = 440, 230, 90
    cols = [400 + i * (w + gap) for i in range(3)]
    y1, y2 = 220, 620
    s.box(340, 140, 1620, 760, None, fill="#ffffff", stroke=TEAL, sw=5, rx=24)
    s.text(1150, 190, "Ground station (all steps automatic)", 36, 700)
    sub = lambda t: (t, 32, 400, INK)
    parts = {(0, 0): ["Frame reader", sub("live stream or video")], (0, 1): ["Model Manager", sub("model, size, frames")],
             (0, 2): ["YOLO11n detector", sub("four classes")], (1, 2): ["Tracker", sub("track IDs")],
             (1, 1): ["Recorder", sub("video, CSV, logs")]}
    for (r, c), rows in parts.items():
        s.box(cols[c], (y1, y2)[r], w, h, [rows[0], (" ", 12, 400, INK), rows[1]],
              fill=GREEN_FILL if (r, c) == (0, 1) else TEAL_FILL, size=44)
    for c in (1, 2):
        s.arrow([(cols[c] - gap, y1 + h / 2), (cols[c], y1 + h / 2)])
    s.arrow([(cols[2] + w / 2, y1 + h), (cols[2] + w / 2, y2)])
    s.arrow([(cols[2], y2 + h / 2), (cols[1] + w, y2 + h / 2)])
    s.box(40, y1 + 10, 230, h - 20, ["UAV", ("camera", 32, 400, INK)], fill="#F4F6F5", stroke="#1D2B2A", size=44)
    s.arrow([(270, y1 + h / 2), (cols[0], y1 + h / 2)], "video", 305, y1 + h / 2 - 18, lsize=30)
    s.arrow([(cols[1], y2 + h / 2), (275, y2 + h / 2)], "results", 600, y2 + h / 2 - 18, lsize=30)
    s.actor(155, y2 - 20, "Admin")
    s.text(155, y2 + 290, "views results", 30, 400, GREY)
    s.save("System_Architecture")


# مخطط دورة التطوير التي اتبعناها في كل نسخة.
def development_cycle():
    """The cycle every version of the project followed, from data to results and back."""
    s = Svg(1800, 1010)
    s.title("Development Cycle")
    steps = [("1", "Data collection", "Halmstad, DroneNet"), ("2", "Data preparation", "cleaning, scene split"),
             ("3", "Model training", "YOLO11n"), ("4", "Evaluation", "validation split"),
             ("5", "Deployment", "Model Manager"), ("6", "Results", "logs and accuracy")]
    w, h, gap = 470, 240, 125
    x0 = (1800 - (3 * w + 2 * gap)) / 2
    ys = (150, 640)
    pos = {}
    for i, (n, name, detail) in enumerate(steps):
        row, col = (0, i) if i < 3 else (1, 5 - i)
        x, y = x0 + col * (w + gap), ys[row]
        pos[i] = (x, y)
        fill = GREEN_FILL if i in (2, 3) else TEAL_FILL
        s.box(x, y, w, h, [(f"Step {n}", 34, 400, TEAL), (" ", 12, 400, INK), name, (" ", 12, 400, INK),
                           (detail, 34, 400, INK)], fill=fill, size=46)
    for i in (1, 2):
        x, y = pos[i]
        s.arrow([(x - gap, y + h / 2), (x, y + h / 2)])
    x, y = pos[2]
    s.arrow([(x + w / 2, y + h), (x + w / 2, ys[1])])
    for i in (4, 5):
        x, y = pos[i]
        s.arrow([(x + w + gap, y + h / 2), (x + w, y + h / 2)])
    x, y = pos[5]
    s.arrow([(x + w / 2, y), (x + w / 2, ys[0] + h)], "next version", x + w / 2 + 150, (ys[0] + h + y) / 2 + 12, lsize=34)
    s.save("Development_Cycle")


# مخطط دورة حياة النموذج: البيانات ← التدريب ← التقييم ← التشغيل.
def lifecycle():
    s = Svg(2000, 900)
    s.title("Machine-Learning Lifecycle", "Offline lab (top) produces what the runtime system (bottom) uses")
    top = [("Data", "collection", "Halmstad V + IR"), ("Data", "preparation", "MAT decode, dedup"),
           ("Leakage-safe", "split", "by scene"), ("Training", "(offline)", "YOLO11n"), ("Validation", "per size", "mAP, latency")]
    x = 60
    for i, (a, b, c) in enumerate(top):
        s.box(x, 200, 330, 190, [a, b, (c, 24, 400, INK)])
        if i:
            s.arrow([(x - 50, 295), (x, 295)])
        x += 380
    bottom = [("Testing", "unseen scenes", ""), ("Validation", "profiles", "SHA-256 matched"),
              ("Model Manager", "(runtime)", "auto selection"), ("Detection +", "tracking", "adaptive"),
              ("Monitoring", "+ scoring", "logs, accuracy")]
    x = 1580
    for i, (a, b, c) in enumerate(bottom):
        fill = GREEN_FILL if i in (1, 2) else TEAL_FILL
        s.box(x, 560, 330, 190, [a, b] + ([(c, 24, 400, INK)] if c else []), fill=fill)
        if i:
            s.arrow([(x + 380, 655), (x + 330, 655)])
        x -= 380
    s.arrow([(1745, 390), (1745, 560)])
    s.arrow([(225, 750), (225, 820), (40, 820), (40, 295), (60, 295)], "new data and failure cases feed the next round",
            460, 860, color=GREY, dash=True, marker="ag")
    s.save("ML_Lifecycle")


if __name__ == "__main__":
    architecture()
    development_cycle()
