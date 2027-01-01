"""Writes the method figure as a draw.io file from the panels of method_panels.py."""

from __future__ import annotations

import base64
import json
import os
from xml.sax.saxutils import escape

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT = "Times New Roman"

# Okabe-Ito accents, one per stage
BLUE, ORANGE, GREEN, VERM, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#4D4D4D"


class Page:
    def __init__(self):
        self.cells = []
        self.n = 1

    def _id(self):
        self.n += 1
        return f"c{self.n}"

    def add(self, style, x, y, w, h, value="", parent="1"):
        value = value.replace("<sub>", '<sub style="font-size:11.5px">')
        cid = self._id()
        self.cells.append(
            f'<mxCell id="{cid}" value="{escape(value, {chr(34): "&quot;"})}" style="{style}" vertex="1" '
            f'parent="{parent}"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
        )
        return cid

    def text(
        self,
        x,
        y,
        w,
        h,
        s,
        size=12,
        color="#000000",
        align="center",
        bold=False,
        italic=False,
        valign="middle",
    ):
        st = 1 * bold + 2 * italic
        return self.add(
            f"text;html=1;whiteSpace=wrap;fontFamily={FONT};fontSize={size};fontColor={color};align={align};"
            f"verticalAlign={valign};fontStyle={st};spacing=0;",
            x,
            y,
            w,
            h,
            s,
        )

    def image(self, path, x, y, w, h, stroke="#000000", sw=0.75):
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        return self.add(
            f"shape=image;html=1;imageAspect=0;aspect=fixed;image=data:image/png,{b64};"
            f"imageBorder={stroke};strokeWidth={sw};",
            x,
            y,
            w,
            h,
        )

    def box(
        self,
        x,
        y,
        w,
        h,
        fill="#FFFFFF",
        stroke="#000000",
        rounded=1,
        dashed=0,
        sw=0.75,
        value="",
        size=12,
        extra="",
    ):
        return self.add(
            f"rounded={rounded};arcSize=6;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
            f"strokeWidth={sw};dashed={dashed};fontFamily={FONT};fontSize={size};{extra}",
            x,
            y,
            w,
            h,
            value,
        )

    def edge(
        self,
        pts,
        color="#000000",
        sw=1.0,
        end="block",
        start="none",
        dashed=0,
        curved=0,
        value="",
        size=12,
        extra="",
    ):
        """Polyline through absolute points."""
        cid = self._id()
        (x0, y0), (x1, y1) = pts[0], pts[-1]
        mids = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts[1:-1])
        self.cells.append(
            f'<mxCell id="{cid}" value="{escape(value)}" style="endArrow={end};startArrow={start};endFill=1;'
            f"endSize=5;html=1;strokeColor={color};strokeWidth={sw};dashed={dashed};curved={curved};rounded=1;"
            f'fontFamily={FONT};fontSize={size};{extra}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
            f'<mxPoint x="{x0}" y="{y0}" as="sourcePoint"/><mxPoint x="{x1}" y="{y1}" as="targetPoint"/>'
            f'<Array as="points">{mids}</Array></mxGeometry></mxCell>'
        )
        return cid

    def badge(self, x, y, n, color):
        self.add(
            f"ellipse;html=1;fillColor={color};strokeColor=none;fontColor=#FFFFFF;fontFamily={FONT};fontSize=12;"
            f"fontStyle=1;",
            x,
            y,
            16,
            16,
            str(n),
        )

    def xml(self, w, h):
        body = "".join(self.cells)
        return (
            f'<mxfile host="drawio"><diagram id="method" name="method"><mxGraphModel dx="800" dy="400" grid="0" '
            f'gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" '
            f'pageWidth="{w}" pageHeight="{h}" math="0" shadow="0"><root><mxCell id="0"/>'
            f'<mxCell id="1" parent="0"/>{body}</root></mxGraphModel></diagram></mxfile>'
        )


def vessel(g, pts, w=7, color="#404040"):
    g.edge(pts, color=color, sw=w, end="none", extra="endFill=0;startFill=0;jumpStyle=none;")


def build(pd):
    info = json.load(open(os.path.join(pd, "panels.json")))
    P = lambda n: os.path.join(pd, n)  # noqa: E731
    g = Page()

    bands = [
        (4, 122, BLUE, "input"),
        (130, 170, ORANGE, "encode, predict geometry"),
        (304, 244, GREEN, "propagate along the vessels"),
        (552, 160, VERM, "segment"),
    ]
    for i, (x, w, c, name) in enumerate(bands, 1):
        g.box(x, 4, w, H - 8, fill=c, stroke="none", extra="opacity=8;arcSize=4;")
        g.badge(x + 6, 10, i, c)
        g.text(x + 26, 10, w - 30, 16, name, size=12, color=c, align="left", bold=True)

    # 1. input: whole image with the crop marked, and the crop
    g.image(P("input_full.png"), 15, 40, 100, 100)
    g.text(9, 141, 112, 14, info["image"], size=12)
    g.image(P("input_crop.png"), 15, 196, 100, 100)
    g.text(9, 298, 112, 28, "crop shown in<br>every panel", size=12)
    s, half = 100 / 2048, info["size"] / 2
    cy, cx = info["centre"]
    for px, qx in ((cx - half, 15), (cx + half, 115)):
        g.edge(
            [(15 + px * s, 40 + (cy + half) * s), (qx, 196)], color="#7F7F7F", sw=0.6, end="none", dashed=1
        )

    # 2. U-Net glyph and the three heads
    ux, uy = 138, 150
    hs = [64, 48, 34, 22, 34, 48, 64]
    for k, h_ in enumerate(hs):
        c = "#9EC3E0" if k == 3 else ("#CFE2F1" if k < 3 else "#E4EEF7")
        g.box(ux + k * 9, uy + (64 - h_) / 2, 7, h_, fill=c, stroke=BLUE, rounded=0, sw=0.5)
    for k in range(3):
        y_ = uy + (64 - hs[k]) / 2 - 4 - 3 * k
        g.edge(
            [
                (ux + k * 9 + 3.5, y_ + 4 + 3 * k),
                (ux + k * 9 + 3.5, y_),
                (ux + (6 - k) * 9 + 3.5, y_),
                (ux + (6 - k) * 9 + 3.5, y_ + 4 + 3 * k),
            ],
            color=BLUE,
            sw=0.5,
            end="none",
            dashed=1,
        )
    g.text(130, 218, 76, 28, "U-Net,<br>ResNet-34", size=12)
    g.edge([(115, 246), (124, 246), (124, 182), (ux - 2, 182)], color=GREY, sw=1.0)

    hx = 216
    rows = [
        ("head_p.png", "<i>p</i>  vessel", 32),
        ("head_o.png", "<i>o</i>  orientation", 136),
        ("head_r.png", "<i>r</i>  radius", 240),
    ]
    for fn, lab, y in rows:
        g.text(hx - 4, y - 6 if "orient" in lab else y + 2, 90, 14, lab, size=12, align="left")
        g.edge([(ux + 63, 182), (206, 182), (206, y + 56), (hx, y + 56)], color=GREY, sw=0.8)
    for j, k in enumerate((9, 6, 3, 0)):
        off = (3 - j) * 4
        g.image(P(f"head_o_bin{k:02d}.png"), hx + off, 136 + 18 - off, 76, 76, stroke="#000000", sw=0.5)
    for fn, lab, y in rows:
        g.image(P(fn), hx, y + 18, 76, 76)
    g.image(P("wheel.png"), hx + 56, 136 + 74, 18, 18, stroke="none", sw=0)
    g.text(hx + 2, 136 + 78, 50, 14, f"{info['K']} bins", size=12, color="#FFFFFF", align="left")
    lo, hi = info["radius_range_px"]
    g.text(128, 266, 76, 28, "dark = thin,<br>bright = thick", size=12)
    g.image(P("radius_bar.png"), 136, 318, 62, 6, stroke="#000000", sw=0.4)
    g.text(128, 302, 30, 14, f"{lo:.1f}", size=12, align="left")
    g.text(160, 302, 44, 14, f"{hi:.1f} px", size=12, align="right")

    x0 = 312
    g.text(
        x0,
        30,
        236,
        16,
        "<i>u<sub>k</sub></i> = <i>p</i> · <i>o<sub>k</sub></i>, averaged ahead (<i>F</i>) and behind (<i>B</i>)",
        size=12,
        align="left",
    )
    # gap: both sides see vessel, so the middle is supported
    gy0 = 80
    vessel(g, [(x0 + 6, gy0), (x0 + 44, gy0)])
    vessel(g, [(x0 + 66, gy0), (x0 + 104, gy0)])
    g.add(f"ellipse;html=1;fillColor={GREEN};strokeColor=none;opacity=35;", x0 + 46, gy0 - 9, 18, 18)
    g.edge([(x0 + 30, gy0 - 13), (x0 + 55, gy0 - 13)], color=GREEN, sw=1.4)
    g.edge([(x0 + 80, gy0 + 13), (x0 + 55, gy0 + 13)], color=BLUE, sw=1.4)
    g.text(x0 + 18, gy0 - 30, 30, 14, "<i>F</i>", size=12, color=GREEN)
    g.text(x0 + 66, gy0 + 16, 30, 14, "<i>B</i>", size=12, color=BLUE)
    g.text(
        x0,
        gy0 + 32,
        112,
        28,
        "gap: <i>F</i> and <i>B</i> both high,<br>support <i>C</i> high: bridge",
        size=12,
    )
    tx = x0 + 124
    vessel(g, [(tx + 6, gy0), (tx + 50, gy0)])
    g.add(
        "ellipse;html=1;fillColor=none;strokeColor=#7F7F7F;dashed=1;strokeWidth=0.8;",
        tx + 56,
        gy0 - 9,
        18,
        18,
    )
    g.edge([(tx + 34, gy0 - 13), (tx + 65, gy0 - 13)], color=GREEN, sw=1.4)
    g.edge([(tx + 100, gy0 + 13), (tx + 76, gy0 + 13)], color=BLUE, sw=1.4, dashed=1)
    g.text(tx + 80, gy0 + 15, 30, 14, "<i>B</i> = 0", size=12, color=BLUE)
    g.text(tx - 4, gy0 + 32, 112, 28, "tip: <i>B</i> = 0, support 0:<br>no growth past the end", size=12)
    g.box(
        x0 + 4,
        140,
        228,
        22,
        fill="#FFFFFF",
        stroke=GREEN,
        sw=0.6,
        size=12,
        value="<i>C<sub>k</sub></i> = √(<i>F<sub>k</sub></i> · <i>B<sub>k</sub></i>),  reach ℓ grows with radius <i>r</i>",
    )

    g.image(P("support_C.png"), x0 + 8, 186, 96, 96)
    g.text(x0 + 4, 283, 104, 14, "support max<sub><i>k</i></sub> <i>C<sub>k</sub></i>", size=12)
    g.edge([(x0 + 56, 162), (x0 + 56, 186)], color=GREEN, sw=0.9)
    g.box(
        x0 + 124,
        206,
        104,
        56,
        fill="#FFFFFF",
        stroke=GREEN,
        sw=0.8,
        size=12,
        value="refine the logit<br><i>z</i> ← <i>z</i> + <i>g</i>(<i>z</i>, <i>u</i>, <i>C</i>, <i>r</i>)",
    )
    g.edge([(x0 + 104, 234), (x0 + 124, 234)], color=GREEN, sw=0.9)
    g.edge(
        [(x0 + 176, 262), (x0 + 176, 300), (x0 + 236, 300), (x0 + 236, 151), (x0 + 232, 151)],
        color=GREEN,
        sw=0.9,
        dashed=1,
    )
    g.text(x0 + 180, 302, 56, 16, "<b>× 2</b>", size=12, color=GREEN)
    # heads into the operator
    for _, _, y in rows:
        g.edge([(hx + 76, y + 56), (306, y + 56)], color=GREY, sw=0.8, end="none")
    g.edge([(306, 88), (306, 151), (x0 + 4, 151)], color=GREY, sw=0.8)
    g.edge([(306, 296), (306, 151)], color=GREY, sw=0.8, end="none")

    # 4. output, with the recovered gap enlarged
    ox = 562
    g.image(P("output.png"), ox + 10, 32, 120, 120)
    zc, zs, up = info["zoom_centre"], info["zoom_size"], 120 / info["size"]
    zx0, zy0 = ox + 10 + (zc[1] - zs / 2) * up, 32 + (zc[0] - zs / 2) * up
    g.box(zx0, zy0, zs * up, zs * up, fill="none", stroke=VERM, rounded=0, sw=1.2)
    g.edge([(x0 + 228, 234), (556, 234), (556, 92), (ox + 10, 92)], color=GREY, sw=1.0)
    g.image(P("zoom_unet.png"), ox, 176, 66, 66)
    g.image(P("zoom_a5.png"), ox + 74, 176, 66, 66)
    g.edge([(zx0, zy0 + zs * up), (ox, 176)], color=VERM, sw=0.6, end="none", dashed=1)
    g.edge([(zx0 + zs * up, zy0 + zs * up), (ox + 140, 176)], color=VERM, sw=0.6, end="none", dashed=1)
    g.text(ox - 4, 160, 74, 14, "U-Net", size=12)
    g.text(ox + 70, 160, 74, 14, "TangentNet", size=12)
    legend = (
        (GREY, "vessel found"),
        ("#E3C000", "missed"),
        (VERM, "found by TangentNet,<br>missed by U-Net"),
    )
    for k, (c, t) in enumerate(legend):
        g.box(ox, 252 + 16 * k, 9, 9, fill=c, stroke="none", rounded=0)
        g.text(ox + 13, 249 + 16 * k, 140, 28 if "<br>" in t else 14, t, size=12, align="left", valign="top")
    return g.xml(W, H)


W, H = 716, 340
VIEWER = "https://viewer.diagrams.net/js/viewer-static.min.js"
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "google-chrome",
    "chromium",
]


def export_pdf(drawio, browser=None):
    """PDF (and a 600 dpi PNG) of the .drawio file, drawn by draw.io's viewer."""
    import html
    import re
    import shutil
    import subprocess

    browser = browser or next(b for b in BROWSERS if os.path.exists(b) or shutil.which(b))
    d = os.path.dirname(os.path.abspath(drawio))
    xml = open(drawio, encoding="utf-8").read()
    W, H = (int(re.search(rf'{k}="(\d+)"', xml).group(1)) for k in ("pageWidth", "pageHeight"))
    cfg = json.dumps(
        {"xml": xml, "zoom": 1, "toolbar": "", "nav": False, "resize": False, "lightbox": False, "border": 0}
    )
    page = os.path.join(d, "_viewer.html")
    with open(page, "w", encoding="utf-8") as f:
        f.write(
            f'<!DOCTYPE html><html><head><meta charset="utf-8"></head><body style="margin:0">'
            f'<div style="width:{W}px;height:{H}px"><div class="mxgraph" data-mxgraph="{html.escape(cfg)}"></div>'
            f'</div><script src="{VIEWER}"></script></body></html>'
        )
    run = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--virtual-time-budget=30000",
        "--run-all-compositor-stages-before-draw",
    ]
    dom = subprocess.run(
        run + ["--dump-dom", "file:///" + page.replace("\\", "/")],
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    svg = dom[dom.index("<svg") : dom.index("</svg>", dom.index("<svg")) + 6]
    svg = re.sub(
        r"^<svg[^>]*>",
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-3 -3 {W} {H}" '
        f'style="display:block;width:100%;height:100%">',
        svg,
        count=1,
    )
    with open(page, "w", encoding="utf-8") as f:
        f.write(
            f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>@page{{size:{W / 100}in {H / 100}in;margin:0}}'
            f"html,body{{margin:0}} .page{{width:{W / 100}in;height:{H / 100}in;overflow:hidden}}</style></head>"
            f'<body><div class="page">{svg}</div></body></html>'
        )
    pdf = os.path.splitext(drawio)[0] + ".pdf"
    subprocess.run(
        run + ["--no-pdf-header-footer", "--print-to-pdf=" + pdf, "file:///" + page.replace("\\", "/")],
        capture_output=True,
    )
    os.remove(page)
    try:
        import pymupdf
    except ImportError:
        return pdf
    doc = pymupdf.open(pdf)
    box = pymupdf.Rect(0, 0, W / 100 * 72, H / 100 * 72)
    doc[0].set_mediabox(box)
    doc.set_metadata({"title": "TangentNet method", "creator": "draw.io"})
    doc[0].get_pixmap(dpi=600).save(os.path.splitext(pdf)[0] + ".png")
    doc.save(pdf + ".tmp")
    doc.close()
    os.replace(pdf + ".tmp", pdf)
    return pdf


def build_detailed(pd):
    """Architecture-style version."""
    info = json.load(open(os.path.join(pd, "panels.json")))
    P = lambda n: os.path.join(pd, n)  # noqa: E731
    g = Page()
    BB, BBs = "#E3EBF5", "#8FA9C9"  # backbone
    HD, HDs = "#ECE4F3", "#9B85BF"  # field head
    CG, CGs = "#FCEBDD", "#D99A5B"  # CGCP
    ARR = "#333333"

    def learned(x, y):
        g.add("triangle;direction=north;html=1;fillColor=#E8741E;strokeColor=none;", x, y, 7, 7)

    def fixed(x, y):  # marker on parameter-free operations
        g.add("ellipse;html=1;fillColor=#FFFFFF;strokeColor=#7F7F7F;strokeWidth=0.8;", x, y, 7, 7)

    def vbox(x, y, w, h, text, fill, stroke, size=12):
        return g.box(
            x,
            y,
            w,
            h,
            fill=fill,
            stroke=stroke,
            sw=0.75,
            value=text,
            size=size,
            extra="horizontal=0;arcSize=10;",
        )

    # top row
    g.text(4, 22, 92, 14, "<b>input</b>", size=12)
    g.image(P("input_full.png"), 10, 56, 80, 80)
    g.text(2, 138, 96, 42, "fundus image,<br>960 px field of<br>view, CLAHE", size=12)
    g.edge([(90, 96), (104, 96)], color=ARR, sw=0.9)

    # U-Net
    g.box(104, 20, 218, 178, fill=BB, stroke=BBs, sw=0.75, extra="arcSize=4;opacity=60;")
    g.text(108, 22, 210, 14, "<b>U-Net</b>, ResNet-34 encoder", size=12, align="left")
    learned(312, 24)
    enc = [("stem", 112), ("64", 100), ("128", 84), ("256", 68), ("512", 52)]
    dec = [("256", 60), ("128", 76), ("64", 92), ("32", 108), ("32", 120)]
    x, cy = 110, 104
    xs = []
    for k, (lab, h_) in enumerate(enc + dec):
        fill = "#FFFFFF" if k < 5 else "#F4F7FB"
        vbox(x, cy - h_ / 2, 17, h_, lab, fill, BBs)
        xs.append((x, h_))
        if k < 9:
            g.edge([(x + 17, cy), (x + 21, cy)], color=ARR, sw=0.6, extra="endSize=3;")
        x += 21
    for k in range(4):
        (xa, ha), (xb, hb) = xs[k], xs[8 - k]
        top = cy - max(ha, hb) / 2 - 4 - 2 * (3 - k)
        g.edge(
            [(xa + 8.5, cy - ha / 2), (xa + 8.5, top), (xb + 8.5, top), (xb + 8.5, cy - hb / 2)],
            color=BBs,
            sw=0.6,
            dashed=1,
            extra="endSize=3;",
        )
    g.text(
        108,
        170,
        210,
        26,
        "numbers: channels; dashed: skips<br>out: 32 maps, full resolution",
        size=12,
        align="left",
    )
    g.edge([(316, 104), (330, 104)], color=ARR, sw=0.9)

    # field head
    g.box(330, 20, 160, 178, fill=HD, stroke=HDs, sw=0.75, extra="arcSize=4;opacity=60;")
    g.text(334, 22, 150, 14, "<b>field head</b>", size=12, align="left")
    vbox(336, 42, 18, 148, "3×3 conv · BN · GELU", "#FFFFFF", HDs)
    learned(347, 44)
    heads = [
        ("vessel <i>p</i>", "head_p.png", 40),
        ("orientation <i>o</i><br>12 bins", "head_o.png", 92),
        ("radius <i>r</i> (px)", "head_r.png", 144),
    ]
    for t, fn, y in heads:
        g.edge([(354, y + 23), (362, y + 23)], color=ARR, sw=0.6, extra="endSize=3;")
        g.box(362, y + 6, 76, 34, fill="#FFFFFF", stroke=HDs, sw=0.75, value=t, size=12)
        learned(431, y + 8)
        g.image(P(fn), 442, y + 2, 42, 42, sw=0.5)

    # CGCP block (detail below)
    g.box(496, 20, 92, 178, fill=CG, stroke=CGs, sw=0.75, extra="arcSize=4;opacity=60;")
    g.text(500, 22, 86, 14, "<b>completion</b>", size=12, align="left")
    cg = (504, 70, 76, 64)
    g.box(*cg, fill="#FFFFFF", stroke=CGs, sw=0.9, size=12, value="completion<br>propagation<br>step")
    for _, _, y in heads:
        g.edge(
            [(484, y + 23), (492, y + 23), (492, 102), (cg[0], 102)], color=ARR, sw=0.6, extra="endSize=3;"
        )
    g.edge(
        [(cg[0] + 50, cg[1]), (cg[0] + 50, 56), (cg[0] + 26, 56), (cg[0] + 26, cg[1])],
        color=CGs,
        sw=0.8,
        extra="endSize=4;",
    )
    g.text(cg[0] + 52, 44, 30, 14, "× 2", size=12, color=CGs, bold=True)
    g.text(500, 140, 86, 42, "refines the<br>vessel logit <i>z</i><br>along vessels", size=12)
    g.edge([(cg[0] + 76, 102), (600, 102)], color=ARR, sw=0.9)

    # output
    g.text(600, 22, 112, 14, "<b>segmentation</b>", size=12)
    g.image(P("output.png"), 620, 40, 72, 72)
    zc, zs, up = info["zoom_centre"], info["zoom_size"], 72 / info["size"]
    zx0, zy0 = 620 + (zc[1] - zs / 2) * up, 40 + (zc[0] - zs / 2) * up
    g.box(zx0, zy0, zs * up, zs * up, fill="none", stroke=VERM, rounded=0, sw=1.0)
    g.text(598, 116, 60, 14, "U-Net", size=12)
    g.text(650, 116, 66, 14, "TangentNet", size=12)
    g.image(P("zoom_unet.png"), 602, 132, 52, 52)
    g.image(P("zoom_a5.png"), 658, 132, 52, 52)
    g.edge([(zx0, zy0 + zs * up), (602, 132)], color=VERM, sw=0.5, end="none", dashed=1)
    g.edge([(zx0 + zs * up, zy0 + zs * up), (710, 132)], color=VERM, sw=0.5, end="none", dashed=1)

    # zoom lines from the CGCP block to its detail
    g.edge([(496, 198), (104, 212)], color="#9A9A9A", sw=0.6, end="none", dashed=1)
    g.edge([(588, 198), (490, 212)], color="#9A9A9A", sw=0.6, end="none", dashed=1)

    # CGCP detail
    g.box(104, 212, 386, 186, fill=CG, stroke=CGs, sw=0.75, extra="arcSize=3;opacity=45;")
    g.text(
        108,
        214,
        378,
        14,
        "<b>one completion step</b>, for each orientation <i>k</i> = 1…12 (direction <i>d<sub>k</sub></i>)",
        size=12,
        align="left",
    )
    W_ = "#FFFFFF"
    g.box(
        110,
        238,
        78,
        46,
        fill=W_,
        stroke=CGs,
        sw=0.75,
        size=12,
        value="evidence<br><i>u<sub>k</sub></i> = <i>p</i> · <i>o<sub>k</sub></i>",
    )
    fixed(180, 240)
    g.box(
        204,
        232,
        96,
        26,
        fill=W_,
        stroke=CGs,
        sw=0.75,
        size=12,
        value="mean ahead <i>F</i><sub><i>k</i>,ℓ</sub>",
    )
    g.box(
        204,
        264,
        96,
        26,
        fill=W_,
        stroke=CGs,
        sw=0.75,
        size=12,
        value="mean behind <i>B</i><sub><i>k</i>,ℓ</sub>",
    )
    fixed(292, 234)
    fixed(292, 266)
    g.text(196, 290, 116, 14, "ℓ = 4, 8, 16, 32 px", size=12)
    for y in (245, 277):
        g.edge([(188, 261), (196, 261), (196, y), (204, y)], color=ARR, sw=0.6, extra="endSize=3;")
    g.box(
        316, 238, 72, 46, fill=W_, stroke=CGs, sw=0.75, size=12, value="two-sided<br>√(<i>F</i> · <i>B</i>)"
    )
    fixed(380, 240)
    for y in (245, 277):
        g.edge([(300, y), (308, y), (308, 261), (316, 261)], color=ARR, sw=0.6, extra="endSize=3;")
    g.box(
        404,
        232,
        80,
        58,
        fill=W_,
        stroke=CGs,
        sw=0.75,
        size=12,
        value="radius gate<br>weights peak at<br>ℓ* ≈ κ<i>r</i> (≥ 12)",
    )
    learned(476, 234)
    g.edge([(388, 261), (404, 261)], color=ARR, sw=0.6, extra="endSize=3;")

    # gap / tip schematic
    def vessel(pts):
        g.edge(pts, color="#404040", sw=5, end="none")

    y0 = 328
    vessel([(114, y0), (140, y0)])
    vessel([(158, y0), (184, y0)])
    g.add(f"ellipse;html=1;fillColor={GREEN};strokeColor=none;opacity=40;", 142, y0 - 7, 14, 14)
    g.edge([(126, y0 - 10), (149, y0 - 10)], color=GREEN, sw=1.1, extra="endSize=4;")
    g.edge([(172, y0 + 10), (149, y0 + 10)], color=BLUE, sw=1.1, extra="endSize=4;")
    g.text(108, y0 + 16, 84, 28, "gap: <i>F</i>, <i>B</i> &gt; 0<br>→ bridged", size=12)
    vessel([(200, y0), (228, y0)])
    g.add("ellipse;html=1;fillColor=none;strokeColor=#7F7F7F;dashed=1;strokeWidth=0.7;", 232, y0 - 7, 14, 14)
    g.edge([(212, y0 - 10), (238, y0 - 10)], color=GREEN, sw=1.1, extra="endSize=4;")
    g.text(196, y0 + 16, 84, 28, "tip: <i>B</i> = 0<br>→ no growth", size=12)
    g.text(108, 302, 90, 14, "why two-sided:", size=12, align="left", italic=True)

    g.image(P("support_C.png"), 286, 306, 64, 64, sw=0.5)
    g.text(278, 372, 80, 14, "support <i>C</i>", size=12)
    g.edge([(444, 290), (444, 298), (318, 298), (318, 306)], color=ARR, sw=0.6, extra="endSize=3;")
    g.box(
        362,
        308,
        100,
        60,
        fill=W_,
        stroke=CGs,
        sw=0.75,
        size=12,
        value="refiner <i>g<sub>ψ</sub></i><br>3×3, 3×3, 1×1 conv<br>on <i>z</i>, <i>u</i>, <i>C</i>, log <i>r</i>",
    )
    learned(454, 310)
    g.edge([(350, 338), (362, 338)], color=ARR, sw=0.6, extra="endSize=3;")
    g.add(
        "ellipse;html=1;fillColor=#FFFFFF;strokeColor=#333333;strokeWidth=0.8;fontSize=12;"
        f"fontFamily={FONT};",
        470,
        331,
        14,
        14,
        "+",
    )
    g.edge([(462, 338), (470, 338)], color=ARR, sw=0.6, extra="endSize=3;")
    g.text(410, 372, 80, 14, "<i>z</i> ← <i>z</i> + Δ<i>z</i>", size=12)

    # training
    g.box(496, 212, 120, 186, fill="#FFFFFF", stroke="#BBBBBB", sw=0.75, extra="arcSize=3;")
    g.text(500, 214, 112, 14, "<b>training</b>", size=12, align="left")
    g.text(
        500,
        230,
        114,
        166,
        "BCE + Dice on <i>z</i> after<br>head and each step<br>(weights ¼, ¼, ½)"
        "<br>+ 0.5 BCE on <i>o</i><br>+ 0.5 smooth-L1<br>&nbsp;&nbsp;&nbsp;on log <i>r</i>"
        "<br><br>targets <i>o</i>*, <i>r</i>*<br>from the mask's<br>skeleton",
        size=12,
        align="left",
        valign="top",
    )

    # legend
    lx, ly = 622, 214
    items = [
        ("tri", "learned"),
        ("circ", "no parameters"),
        ("#E3C000", "missed"),
        (VERM, "found by<br>TangentNet,<br>missed by<br>U-Net"),
    ]
    for k, (kind, t) in enumerate(items):
        y = ly + 14 + 34 * k
        if kind == "tri":
            learned(lx + 2, y + 3)
        elif kind == "circ":
            fixed(lx + 2, y + 3)
        else:
            g.box(lx, y + 1, 11, 11, fill=kind, stroke="#888888", sw=0.5, rounded=0)
        g.text(lx + 16, y - 1, 76, 14 * (t.count("<br>") + 1), t, size=12, align="left", valign="top")
    return g.xml(716, 385)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("panels", nargs="?", default="results_eval/method_v4")
    ap.add_argument("--pdf", action="store_true", help="also export PDF/PNG through draw.io's viewer")
    ap.add_argument("--style", choices=("overview", "detailed"), default="detailed")
    a = ap.parse_args()
    pd = os.path.join(ROOT, a.panels)
    name = "method_figure" if a.style == "overview" else "method_figure_detailed"
    out = os.path.join(pd, name + ".drawio")
    with open(out, "w", encoding="utf-8") as f:
        f.write((build if a.style == "overview" else build_detailed)(pd))
    print(out)
    if a.pdf:
        print(export_pdf(out))


if __name__ == "__main__":
    main()
