#!/usr/bin/env python3
"""Generate v6 faithful 5-action, minimal, 5-stage animated Figure 2 SVG with distinct blue held-out color."""
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUT_SVG = ROOT / "dist" / "assets" / "figure2-remade.svg"

PURPLE_DARK = "#4b2e83"
PURPLE = "#654fa1"
LAVENDER = "#f1ebf9"
LAVENDER_STROKE = "#c5b4e3"

SALMON = "#e67c63"
SALMON_DARK = "#be5138"
SALMON_TINT = "#fdf3f0"

AMBER_DARK = "#8e6210"
AMBER_TINT = "#fbf5df"

BLUE = "#3b6ea5"
BLUE_DARK = "#244973"
BLUE_TINT = "#eef4fb"
BLUE_HI = "#dce9f8"

SLATE = "#6d677a"
SLATE_LIGHT = "#f2f0f6"
SLATE_STROKE = "#ccc6d6"

INK = "#201e2a"
MUTED = "#6d677a"
HAIRLINE = "#e7e2ee"
WHITE = "#ffffff"

FONT = "Albert, 'Albert Sans', Arial, sans-serif"


def sub(base: str, s: str, italic: bool = False) -> str:
    st = ' font-style="italic"' if italic else ""
    return (
        f'<tspan{st}>{escape(base)}</tspan>'
        f'<tspan dy="3" font-size="74%">{escape(s)}</tspan>'
        f'<tspan dy="-3">&#8203;</tspan>'
    )


def tr(x, y, markup, size=13, weight="400", fill=INK, anchor="start"):
    return (
        f'<text x="{x}" y="{y}" font-family="{FONT}" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">'
        f"{markup}</text>"
    )


def t(x, y, text, size=13, weight="400", fill=INK, anchor="start"):
    return tr(x, y, escape(text), size=size, weight=weight, fill=fill, anchor=anchor)


def r(x, y, w, h, rx=6, fill=WHITE, stroke="none", sw=1, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'


def build_svg() -> str:
    W, H = 840, 504
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'class="figure2-remade" role="img" '
        f'aria-label="Five candidate actions compared under Pre-execution, Outcome Oracle, Lookahead H=4, and Student ADM.">',
        "<defs>",
        f'<marker id="f2-ap" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M1,1.5 L8.5,5 L1,8.5 z" fill="{PURPLE}"/></marker>',
        f'<marker id="f2-as" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M1,1.5 L8.5,5 L1,8.5 z" fill="{SALMON_DARK}"/></marker>',
        f'<marker id="f2-aa" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M1,1.5 L8.5,5 L1,8.5 z" fill="{AMBER_DARK}"/></marker>',
        f'<marker id="f2-ag" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M1,1.5 L8.5,5 L1,8.5 z" fill="{SLATE}"/></marker>',
        f'<marker id="f2-ab" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M1,1.5 L8.5,5 L1,8.5 z" fill="{BLUE}"/></marker>',
        "</defs>",
        r(0, 0, W, H, rx=0, fill=WHITE),
    ]

    # =========================================================================
    # TOP: PRESENT -> 5 CANDIDATE ACTIONS -> LOOKAHEAD (H=4) -> FULL ROLLOUTS
    # =========================================================================
    row_ys = [62, 98, 134, 170, 206]
    ch = 26

    # STAGE 1 (0ms): Present state + 5 actions
    p.append('<g class="f2-stage" data-f2-stage="1" data-f2-part="shared-present" style="--f2-delay:0ms">')
    p.append(t(52, 24, "Present", size=12.5, weight="700", fill=BLUE_DARK, anchor="middle"))
    sx, sy, sw, sh = 14, 104, 76, 86
    p.append(r(sx, sy, sw, sh, rx=9, fill=BLUE_TINT, stroke=BLUE, sw=1.6))
    p.append(r(sx + 8, sy + 9, sw - 16, 10, rx=2.5, fill="#d4e4f5"))
    p.append(r(sx + 10, sy + 26, 40, 4.5, rx=2, fill=BLUE))
    p.append(r(sx + 10, sy + 35, 54, 3.5, rx=1.5, fill="#9cbde0"))
    p.append(r(sx + 10, sy + 43, 44, 3.5, rx=1.5, fill="#9cbde0"))
    p.append(tr(sx + sw / 2, sy + 72, sub("s", "t", True), size=15, weight="700", fill=BLUE_DARK, anchor="middle"))

    ax, aw = 132, 54
    p.append(t(ax + aw / 2, 24, "5 actions", size=12.5, weight="700", fill=PURPLE_DARK, anchor="middle"))
    for idx, ry in enumerate(row_ys):
        cy = ry + ch / 2
        best = idx == 2
        x0, y0 = sx + sw, sy + sh / 2
        x1, y1 = ax - 4, cy
        cpx = (x0 + x1) / 2
        p.append(
            f'<path d="M{x0},{y0} C{cpx},{y0} {cpx},{y1} {x1},{y1}" '
            f'fill="none" stroke="{PURPLE if best else "#b3a5cd"}" stroke-width="{1.7 if best else 1.15}" marker-end="url(#f2-ap)"/>'
        )
        p.append(r(ax, ry, aw, ch, rx=6, fill="#e4d8f7" if best else LAVENDER, stroke=PURPLE_DARK if best else LAVENDER_STROKE, sw=1.7 if best else 1.1))
        p.append(tr(ax + aw / 2, ry + 17.5, sub("a", str(idx + 1), True), size=13, weight="700", fill=PURPLE_DARK, anchor="middle"))
    p.append("</g>")

    # STAGE 2 (700ms): Lookahead (H = 4) for all 5 actions
    lx, ly, lw, lh = 214, 10, 304, 236
    p.append('<g class="f2-stage" data-f2-stage="2" data-f2-part="lookahead-prefix" style="--f2-delay:700ms">')
    p.append(r(lx, ly, lw, lh, rx=10, fill=SALMON_TINT, stroke=SALMON, sw=1.4, dash="5 4"))
    p.append(t(lx + lw / 2, ly + 20, "Lookahead (H = 4)", size=12.5, weight="700", fill=SALMON_DARK, anchor="middle"))
    p.append(t(lx + lw / 2, ly + 36, "no final outcome", size=12, fill="#9f5a4a", anchor="middle"))

    sxs = [232, 302, 372, 442]
    sw2, sh2 = 52, 24
    for idx, ry in enumerate(row_ys):
        cy = ry + ch / 2
        p.append(f'<line x1="{ax + aw}" y1="{cy}" x2="{sxs[0] - 4}" y2="{cy}" stroke="{SALMON_DARK}" stroke-width="1.2" marker-end="url(#f2-as)"/>')
        for si, stx in enumerate(sxs):
            good_end = idx == 2 and si == 3
            p.append(r(stx, ry + 1, sw2, sh2, rx=5, fill=BLUE_HI if good_end else WHITE, stroke=BLUE if good_end else SALMON, sw=1.6 if good_end else 1.15))
            p.append(tr(stx + sw2 / 2, ry + 17, sub("s", f"t+{si + 1}", True), size=12, weight="700" if good_end else "400", fill=BLUE_DARK if good_end else INK, anchor="middle"))
            if si < 3:
                p.append(f'<line x1="{stx + sw2}" y1="{cy}" x2="{sxs[si + 1] - 4}" y2="{cy}" stroke="{SALMON_DARK}" stroke-width="1.15" marker-end="url(#f2-as)"/>')
    p.append("</g>")

    # STAGE 3 (1500ms): Full rollouts (label-rollout estimates from paper Figure 2, not held-out scores)
    ox, oy, ow, oh = 546, 10, 278, 236
    p.append('<g class="f2-stage" data-f2-stage="3" data-f2-part="oracle-rollouts" style="--f2-delay:1500ms">')
    p.append(r(ox, oy, ow, oh, rx=10, fill=AMBER_TINT))
    p.append(t(ox + ow / 2, oy + 20, "Full rollouts", size=12.5, weight="700", fill=AMBER_DARK, anchor="middle"))
    p.append(t(ox + ow / 2, oy + 36, "Label rollouts 1–3", size=12, fill="#8a6c27", anchor="middle"))

    outcomes = [("66.7%", False), ("33.3%", False), ("100%", True), ("0%", False), ("33.3%", False)]
    for idx, (ry, (pct, is_best)) in enumerate(zip(row_ys, outcomes)):
        cy = ry + ch / 2
        p.append(f'<line x1="{lx + lw}" y1="{cy}" x2="{ox + 72}" y2="{cy}" stroke="{AMBER_DARK}" stroke-width="1.3" stroke-dasharray="4 4" marker-end="url(#f2-aa)"/>')
        p.append(r(ox + 80, ry, 178, ch, rx=6, fill=BLUE_HI if is_best else WHITE, stroke=BLUE if is_best else "#e3d5a5", sw=1.4 if is_best else 1.1))
        if is_best:
            p.append(f'<circle cx="{ox + 104}" cy="{cy}" r="5.2" fill="{BLUE}"/>')
        else:
            p.append(f'<circle cx="{ox + 104}" cy="{cy}" r="4.6" fill="{WHITE}" stroke="{SLATE}" stroke-width="1.5"/>')
        p.append(t(ox + 124, cy + 4.8, pct, size=14, weight="700", fill=BLUE_DARK if is_best else SLATE))
    p.append("</g>")

    # Hairline divider
    p.append(f'<line x1="14" y1="266" x2="{W - 14}" y2="266" stroke="{HAIRLINE}" stroke-width="1"/>')

    p.append(t(752, 287, "Held-out", size=12, weight="700", fill=BLUE_DARK, anchor="middle"))

    # =========================================================================
    # BOTTOM: 3 REGIMES + STUDENT ADM
    # =========================================================================
    regimes = [
        {
            "part": "row-pre-exec",
            "y": 296,
            "accent": SLATE,
            "name": "Pre-execution",
            "sees_bg": SLATE_LIGHT,
            "sees_fg": SLATE,
            "sees": "Context + candidates",
            "pick": "1",
            "score": "60%",
            "marker": "f2-ag",
        },
        {
            "part": "row-oracle",
            "y": 340,
            "accent": AMBER_DARK,
            "name": "Outcome Oracle",
            "sees_bg": AMBER_TINT,
            "sees_fg": AMBER_DARK,
            "sees": "Outcomes from rollouts 1–3",
            "pick": "3",
            "score": "80%",
            "marker": "f2-aa",
        },
        {
            "part": "row-lookahead",
            "y": 384,
            "accent": SALMON_DARK,
            "name": "Lookahead (H = 4)",
            "sees_bg": SALMON_TINT,
            "sees_fg": SALMON_DARK,
            "sees": "Context + 4 future states",
            "pick": "3",
            "score": "80%",
            "marker": "f2-as",
        },
    ]

    for row in regimes:
        ry = row["y"]
        cy = ry + 17
        is_best = row["pick"] == "3"
        p.append(f'<g class="f2-stage" data-f2-stage="4" data-f2-part="{row["part"]}" style="--f2-delay:2350ms">')
        if row["part"] == "row-lookahead":
            p.append(r(14, ry - 4, W - 28, 41, rx=8, fill="#fff8f6"))
        p.append(f'<circle cx="28" cy="{cy}" r="4.5" fill="{row["accent"]}"/>')
        p.append(t(44, cy + 4.5, row["name"], size=14, weight="700", fill=row["accent"] if row["part"] != "row-pre-exec" else INK))

        p.append(r(214, ry + 2, 304, 30, rx=6, fill=row["sees_bg"]))
        p.append(t(366, cy + 4.5, row["sees"], size=12.5, weight="700" if row["part"] != "row-pre-exec" else "400", fill=row["sees_fg"], anchor="middle"))

        p.append(f'<line x1="532" y1="{cy}" x2="588" y2="{cy}" stroke="{row["accent"]}" stroke-width="1.5" marker-end="url(#{row["marker"]})"/>')

        p.append(r(596, ry + 3, 52, 28, rx=6, fill="#e4d8f7" if is_best else SLATE_LIGHT, stroke=PURPLE_DARK if is_best else SLATE_STROKE, sw=1.5 if is_best else 1.1))
        p.append(tr(622, cy + 4.5, sub("a", row["pick"], True), size=13.5, weight="700", fill=PURPLE_DARK if is_best else SLATE, anchor="middle"))

        p.append(f'<line x1="658" y1="{cy}" x2="714" y2="{cy}" stroke="{BLUE}" stroke-width="1.5" marker-end="url(#f2-ab)"/>')
        p.append(t(752, cy + 5.5, row["score"], size=16.5, weight="700", fill=BLUE_DARK if is_best else SLATE, anchor="middle"))
        p.append("</g>")

    # STAGE 5 (3300ms): Student ADM distills Lookahead pick back to present-only
    p.append('<g class="f2-stage" data-f2-stage="5" data-f2-part="student-distill" style="--f2-delay:3300ms">')
    p.append(
        f'<line x1="622" y1="415" x2="622" y2="444" '
        f'stroke="{PURPLE_DARK}" stroke-width="1.8" stroke-dasharray="3 3" marker-end="url(#f2-ap)"/>'
    )
    p.append(t(634, 434, "distill", size=12, weight="700", fill=PURPLE))

    sy_b = 450
    p.append(r(14, sy_b, W - 28, 42, rx=9, fill=LAVENDER))
    p.append(f'<circle cx="32" cy="{sy_b + 21}" r="4.5" fill="{PURPLE_DARK}"/>')
    p.append(t(46, sy_b + 25.5, "Student ADM", size=14, weight="700", fill=PURPLE_DARK))

    p.append(r(214, sy_b + 6, 170, 30, rx=6, fill=WHITE))
    p.append(t(299, sy_b + 25.5, "Context + candidates", size=12.5, weight="700", fill=BLUE_DARK, anchor="middle"))

    p.append(f'<line x1="394" y1="{sy_b + 21}" x2="546" y2="{sy_b + 21}" stroke="{PURPLE_DARK}" stroke-width="1.5" marker-end="url(#f2-ap)"/>')

    p.append(r(554, sy_b + 6, 136, 30, rx=6, fill=PURPLE_DARK))
    p.append(t(622, sy_b + 25.5, "Trained ADM", size=12.5, weight="700", fill=WHITE, anchor="middle"))

    p.append(f'<line x1="700" y1="{sy_b + 21}" x2="722" y2="{sy_b + 21}" stroke="{PURPLE_DARK}" stroke-width="1.5" marker-end="url(#f2-ap)"/>')

    p.append(t(730, sy_b + 25.5, "Zero rollouts", size=13, weight="700", fill=PURPLE_DARK))
    p.append("</g>")

    p.append("</svg>")
    return "\n".join(p)


if __name__ == "__main__":
    import re
    svg_text = build_svg()
    OUT_SVG.write_text(svg_text, encoding="utf-8")
    print(f"Wrote {OUT_SVG} ({len(svg_text)} bytes)")
    index_path = ROOT / "dist" / "index.html"
    if index_path.exists():
        html = index_path.read_text(encoding="utf-8")
        pattern = r"(<!-- FIGURE2_START -->).*?(<!-- FIGURE2_END -->)"
        if re.search(pattern, html, flags=re.DOTALL):
            updated = re.sub(
                pattern,
                lambda m: f"{m.group(1)}\n{svg_text}\n            {m.group(2)}",
                html,
                count=1,
                flags=re.DOTALL,
            )
            index_path.write_text(updated, encoding="utf-8")
            print(f"Injected remade Figure 2 inline into {index_path}")
