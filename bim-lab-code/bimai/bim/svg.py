"""SVG-план этажа по списку BIMCommand (гл. 13): оси с марками, стены с толщиной, проёмы, колонны,
помещения с названием и площадью. Нужен, чтобы глазами проверить результат без Revit."""
from __future__ import annotations

from xml.sax.saxutils import escape

from bimai.schemas import BIMCommand

from .commands import wall_length


def plan_svg(commands: list[BIMCommand], level: str, *, scale: float = 25.0, margin: float = 70.0,
             title: str | None = None) -> str:
    """scale — пикселей на метр. Ось Y направлена вверх (север сверху), как на чертеже."""
    grids = [c for c in commands if c.op == "create_grid"]
    walls = {c.id: c for c in commands if c.op == "create_wall" and c.params["level"] == level}
    if not walls:
        raise ValueError(f"на уровне {level} нет стен")
    pts = [(g.params[k]["x"], g.params[k]["y"]) for g in grids for k in ("start", "end")]
    pts += [(w.params[k]["x"], w.params[k]["y"]) for w in walls.values() for k in ("start", "end")]
    xmin, xmax = min(p[0] for p in pts), max(p[0] for p in pts)
    ymin, ymax = min(p[1] for p in pts), max(p[1] for p in pts)
    W = (xmax - xmin) * scale + 2 * margin
    H = (ymax - ymin) * scale + 2 * margin + 30

    def X(x: float) -> float:
        return round(margin + (x - xmin) * scale, 2)

    def Y(y: float) -> float:
        return round(margin + 30 + (ymax - y) * scale, 2)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.0f}" height="{H:.0f}" '
           f'viewBox="0 0 {W:.0f} {H:.0f}" font-family="Arial, sans-serif">',
           f'<rect width="{W:.0f}" height="{H:.0f}" fill="white"/>',
           f'<text x="{margin}" y="28" font-size="16" font-weight="bold">{escape(title or f"План этажа {level}")}</text>']
    # оси: штрихпунктир и марки в кружках на обоих концах
    out.append('<g stroke="#c0392b" stroke-width="0.8" stroke-dasharray="12,3,2,3" fill="none">')
    for g in grids:
        s, e = g.params["start"], g.params["end"]
        out.append(f'<line x1="{X(s["x"])}" y1="{Y(s["y"])}" x2="{X(e["x"])}" y2="{Y(e["y"])}"/>')
    out.append('</g><g font-size="12" text-anchor="middle" fill="#c0392b">')
    for g in grids:
        for k in ("start", "end"):
            p = g.params[k]
            vertical = g.params["start"]["x"] == g.params["end"]["x"]
            if vertical:   # вертикальная ось (цифровая): start внизу, кружок за концом линии
                cx, cy = X(p["x"]), Y(p["y"]) + (11 if k == "start" else -11)
            else:          # горизонтальная ось (буквенная): start слева
                cx, cy = X(p["x"]) + (-11 if k == "start" else 11), Y(p["y"])
            out.append(f'<circle cx="{cx}" cy="{cy}" r="11" fill="white" stroke="#c0392b"/>'
                       f'<text x="{cx}" y="{cy + 4}">{escape(g.params["name"])}</text>')
    out.append('</g>')
    # помещения (под стенами): заливка и подпись
    out.append('<g font-size="10" text-anchor="middle">')
    for c in commands:
        if c.op == "create_room" and c.params["level"] == level:
            poly = c.params["polygon"]
            pts_s = " ".join(f"{X(p['x'])},{Y(p['y'])}" for p in poly)
            fill = "#eef5fb" if c.params["name"].startswith("Кв.") else "#f6f1e7"
            out.append(f'<polygon points="{pts_s}" fill="{fill}" stroke="none"/>')
            cx = sum(p["x"] for p in poly) / len(poly)
            cy = sum(p["y"] for p in poly) / len(poly)
            bw = max(p["x"] for p in poly) - min(p["x"] for p in poly)
            bh = max(p["y"] for p in poly) - min(p["y"] for p in poly)
            if bw > 4 * bh:       # длинный коридор: подпись между дверями, а не по центру (там дверь)
                cx += bw / 12
            name = escape(c.params["name"])
            out.append(f'<text x="{X(cx)}" y="{Y(cy) - 2}">{name}</text>'
                       f'<text x="{X(cx)}" y="{Y(cy) + 11}" fill="#555">{c.params["area_m2"]:.1f} м²</text>')
    out.append('</g>')
    # стены: прямоугольник вокруг оси стены
    for w in walls.values():
        p = w.params
        s, e, t = p["start"], p["end"], p["thickness_m"]
        L = wall_length(p)
        ux, uy = (e["x"] - s["x"]) / L, (e["y"] - s["y"]) / L
        nx, ny = -uy * t / 2, ux * t / 2
        corners = [(s["x"] + nx, s["y"] + ny), (e["x"] + nx, e["y"] + ny), (e["x"] - nx, e["y"] - ny), (s["x"] - nx, s["y"] - ny)]
        fill = "#4d4d4d" if p["kind"] == "exterior" else "#9a9a9a"
        out.append(f'<polygon points="{" ".join(f"{X(a)},{Y(b)}" for a, b in corners)}" fill="{fill}"/>')
    # проёмы: «вырез» в стене + условное обозначение окна/двери
    for c in commands:
        if c.op != "create_opening" or c.params["wall"] not in walls:
            continue
        p, wp = c.params, walls[c.params["wall"]].params
        s, e, t = wp["start"], wp["end"], wp["thickness_m"]
        L = wall_length(wp)
        ux, uy = (e["x"] - s["x"]) / L, (e["y"] - s["y"]) / L
        a = (s["x"] + ux * p["offset_m"], s["y"] + uy * p["offset_m"])
        b = (a[0] + ux * p["width_m"], a[1] + uy * p["width_m"])
        nx, ny = -uy * (t / 2 + 0.02), ux * (t / 2 + 0.02)
        quad = [(a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny), (b[0] - nx, b[1] - ny), (a[0] - nx, a[1] - ny)]
        out.append(f'<polygon points="{" ".join(f"{X(x)},{Y(y)}" for x, y in quad)}" fill="white"/>')
        if p["kind"] == "window":
            out.append(f'<line x1="{X(a[0])}" y1="{Y(a[1])}" x2="{X(b[0])}" y2="{Y(b[1])}" stroke="#2e86c1" stroke-width="2"/>')
        else:
            # полотно двери, открытое на 90°, и дуга открывания
            r = p["width_m"]
            tip = (a[0] - uy * r, a[1] + ux * r)
            out.append(f'<line x1="{X(a[0])}" y1="{Y(a[1])}" x2="{X(tip[0])}" y2="{Y(tip[1])}" stroke="#7d6608" stroke-width="1.5"/>')
            sweep = 1   # в модели полотно повёрнуто против часовой; в SVG ось Y вниз — значит по часовой
            out.append(f'<path d="M {X(b[0])} {Y(b[1])} A {r * scale:.1f} {r * scale:.1f} 0 0 {sweep} {X(tip[0])} {Y(tip[1])}" '
                       f'fill="none" stroke="#7d6608" stroke-width="0.7"/>')
    # колонны
    for c in commands:
        if c.op == "create_column" and c.params["level"] == level:
            a, b = c.params["section_m"]
            out.append(f'<rect x="{X(c.params["x"] - a / 2)}" y="{Y(c.params["y"] + b / 2)}" '
                       f'width="{a * scale:.1f}" height="{b * scale:.1f}" fill="black"/>')
    # масштабная линейка 5 м
    x0, y0 = margin, H - 18
    out.append(f'<line x1="{x0}" y1="{y0}" x2="{x0 + 5 * scale}" y2="{y0}" stroke="black" stroke-width="2"/>'
               f'<text x="{x0 + 5 * scale + 6}" y="{y0 + 4}" font-size="11">5 м</text>')
    out.append('</svg>')
    return "\n".join(out)
