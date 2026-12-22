#!/usr/bin/env python3
"""Dibuixa els esbossos de disseny (mapa i minijocs) a disseny/*.png.

    python3 tools/esbossos.py

Cada imatge són les dues pantalles de la DS (256x192 cadascuna) amb la paleta, la
lletra i els sprites del joc. Són esbossos per implementar, no captures.
"""
import contextlib
import io
import math
import os
import random
import runpy

from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "disseny")

with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path(os.path.join(ROOT, "tools", "gen_assets.py"))
C = {name: color for name, color in G["PALETTE"]}
TEX = dict(G["TEXTURES"])
FLAT = [v for _, color in G["PALETTE"] for v in color]
FLAT += [0] * (768 - len(FLAT))
INK = C["outline"]


# ------------------------------------------------------------------- eines
def sprite(name, scale=1, flip=False):
    src = TEX[name]
    img = src.copy()
    img.putpalette(FLAT)
    img = img.convert("RGBA")
    img.putalpha(Image.frombytes("L", src.size, bytes(0 if v == 0 else 255 for v in src.tobytes())))
    if flip:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


def stamp(img, name, cx, bottom, scale=1, flip=False):
    """Enganxa un sprite centrat en cx amb la base (fila 31 de 32) a `bottom`."""
    s = sprite(name, scale, flip)
    img.paste(s, (cx - s.width // 2, bottom - s.height + scale), s)


def text_width(s, scale=1):
    return G["text_width"](s) * scale


def text(img, x, y, s, color, scale=1):
    w = G["text_width"](s) + 8
    mask = Image.new("L", (w, 16), 0)
    px = 0
    for ch in s:
        rows = G["FONT"][ch]
        first, adv = G["glyph_metrics"](rows)
        for ry, bits in enumerate(rows):
            for rx in range(8):
                if bits >> rx & 1:
                    mask.putpixel((px + rx - first, ry), 255)
        px += adv
    mask = mask.resize((w * scale, 16 * scale), Image.NEAREST)
    img.paste(C[color] if isinstance(color, str) else color,
              (x, y - G["ABOVE"] * scale), mask)


def center(img, cx, y, s, color, scale=1):
    text(img, cx - text_width(s, scale) // 2, y, s, color, scale)


def box(d, x, y, w, h, fill, edge="outline"):
    d.rectangle([x, y, x + w - 1, y + h - 1], fill=C[edge])
    d.rectangle([x + 1, y + 1, x + w - 2, y + h - 2], fill=C[fill])


def screen(color):
    img = Image.new("RGB", (256, 192), C[color])
    return img, ImageDraw.Draw(img)


def save(name, top, bottom):
    img = Image.new("RGB", (256, 388), INK)
    img.paste(top, (0, 0))
    img.paste(bottom, (0, 196))
    img.save(os.path.join(OUT, name + ".png"))


def heart(d, x, y, color):
    for dy, row in enumerate(("0110110", "1111111", "1111111", "0111110", "0011100", "0001000")):
        for dx, v in enumerate(row):
            if v == "1":
                d.point((x + dx, y + dy), fill=C[color])


def arrow(d, x, y, direction, color="white", s=6):
    pts = {"l": [(x - s, y), (x + s, y - s), (x + s, y + s)],
           "r": [(x + s, y), (x - s, y - s), (x - s, y + s)],
           "u": [(x, y - s), (x - s, y + s), (x + s, y + s)],
           "d": [(x, y + s), (x - s, y - s), (x + s, y - s)]}[direction]
    d.polygon(pts, fill=C[color])


# -------------------------------------------------------------------- mapa
VIETNAM = [(102.1, 22.4), (104.0, 22.8), (105.3, 23.3), (106.5, 22.8), (106.7, 22.0), (108.0, 21.5),
           (106.8, 20.7), (105.9, 19.9), (105.7, 18.9), (106.4, 18.1), (107.0, 17.1), (108.2, 16.1),
           (108.9, 15.4), (109.3, 13.9), (109.4, 12.5), (109.2, 11.6), (108.2, 11.0), (107.0, 10.4),
           (106.7, 9.6), (105.4, 9.0), (104.8, 8.6), (104.8, 9.9), (104.5, 10.4), (105.1, 10.9),
           (106.0, 11.1), (105.9, 11.7), (107.4, 12.3), (107.5, 14.0), (107.6, 15.3), (106.6, 16.6),
           (105.6, 17.6), (105.1, 18.6), (104.0, 19.3), (104.9, 20.2), (103.6, 20.7), (102.8, 21.7)]
THAILAND = [(97.8, 19.5), (99.5, 20.4), (100.1, 20.4), (100.6, 19.5), (101.3, 19.5), (101.0, 17.5),
            (102.1, 18.2), (103.1, 18.3), (104.0, 18.3), (104.8, 17.4), (105.0, 16.2), (105.6, 15.4),
            (105.2, 14.2), (103.0, 14.3), (102.4, 13.6), (102.9, 11.7), (101.7, 12.6), (100.9, 12.7),
            (100.9, 13.5), (100.0, 13.4), (99.9, 12.5), (99.6, 11.6), (99.2, 10.5), (99.9, 9.2),
            (100.3, 8.4), (100.5, 7.2), (101.6, 6.8), (102.1, 6.2), (101.1, 5.6), (100.1, 6.4),
            (99.0, 7.6), (98.3, 8.0), (98.2, 9.0), (98.6, 9.9), (98.9, 11.1), (99.2, 12.2),
            (99.1, 13.2), (98.2, 15.1), (98.9, 16.1), (97.6, 17.6)]
OTHERS = [(96, 25), (111, 25), (111, 21.7), (108, 21.5), (106.6, 20.2), (105.7, 18.9), (107, 16.8),
          (107.5, 14), (106.5, 11.7), (104.5, 10.4), (103.4, 10.6), (102.9, 11.7), (101.5, 13.5),
          (99.5, 13.5), (98.6, 11), (97.6, 16.5), (96, 17)]
SOUTH = [(100.1, 6.4), (101.1, 5.6), (102.1, 6.2), (103.4, 4.6), (99.6, 4.6)]

# Un punt per dia (longitud, latitud). La ruta és provisional.
NODES = [(105.8, 21.1), (107.1, 21.0), (105.6, 19.9), (106.2, 17.7), (107.5, 16.5),
         (108.5, 15.3), (108.9, 13.8), (108.9, 12.2), (107.6, 11.3), (106.4, 10.5),
         (100.5, 13.9), (101.9, 13.4), (102.9, 14.9), (103.6, 16.9), (101.5, 17.2),
         (99.1, 18.8), (99.7, 16.4), (99.5, 12.2), (99.4, 9.4), (98.6, 8.2)]

DIGITS = ("111101101101111", "010110010010111", "111001111100111", "111001111001111",
          "101101111001001", "111100111001111", "111100111101111", "111001001001001",
          "111101111101111", "111101111001111")


def tiny_number(d, cx, cy, n, color):
    s = str(n)
    x = cx - (len(s) * 4 - 1) // 2
    for ch in s:
        for i, v in enumerate(DIGITS[int(ch)]):
            if v == "1":
                d.point((x + i % 3, cy - 2 + i // 3), fill=C[color])
        x += 4


def xy(lon, lat):
    return int(round((lon - 97) * 16 + 22)), int(round((23.6 - lat) * 10.2 + 3))


def land(d, poly, fill, cliff):
    pts = [xy(*p) for p in poly]
    d.polygon([(x, y + 4) for x, y in pts], fill=C[cliff], outline=INK)
    d.polygon(pts, fill=C[fill], outline=INK)


def mini_tree(d, x, y):
    for i, w in enumerate((5, 4, 3)):
        d.polygon([(x - w, y - i * 3), (x + w, y - i * 3), (x, y - i * 3 - 6)],
                  fill=C["pine" if i % 2 else "pine_lt"], outline=INK)


def mini_temple(d, x, y):
    box(d, x - 5, y - 6, 11, 7, "red")
    d.polygon([(x - 9, y - 6), (x - 4, y - 11), (x + 4, y - 11), (x + 9, y - 6)],
              fill=C["rock"], outline=INK)
    d.line([x - 9, y - 6, x + 9, y - 6], fill=C["yellow"])


def mini_mountain(d, x, y):
    d.polygon([(x - 8, y), (x - 2, y - 13), (x + 3, y - 13), (x + 8, y)], fill=C["pine_dk"], outline=INK)
    d.polygon([(x - 4, y - 9), (x - 2, y - 13), (x + 3, y - 13), (x + 4, y - 9)], fill=C["pine"])


def world_map(current=1, done=0):
    img, d = screen("water")
    rnd = random.Random(3)
    for _ in range(150):
        x, y = rnd.randrange(252), rnd.randrange(190)
        d.line([x, y, x + 3, y], fill=C["water_lt" if rnd.random() < 0.6 else "water_dk"])
    land(d, OTHERS, "grass_dk", "rock_dk")
    land(d, SOUTH, "grass_dk", "rock_dk")
    land(d, THAILAND, "grass_lt", "rock")
    land(d, VIETNAM, "grass", "rock")
    for lon, lat, r in ((109.8, 19.1, 6), (104.0, 10.2, 3), (100.0, 9.7, 3)):
        x, y = xy(lon, lat)
        d.ellipse([x - r, y - r + 3, x + r, y + r + 3], fill=C["rock_dk"], outline=INK)
        d.ellipse([x - r, y - r, x + r, y + r], fill=C["grass_dk"], outline=INK)

    for lon, lat in ((103.6, 21.8), (104.3, 21.5), (98.6, 17.8), (100.2, 18.6), (107.0, 13.0),
                     (103.6, 20.0), (104.2, 16.0)):
        mini_mountain(d, *xy(lon, lat))
    for lon, lat in ((102.6, 17.0), (101.6, 15.6), (100.2, 15.0), (99.6, 17.8), (103.4, 13.0),
                     (105.0, 13.0), (102.0, 20.3), (108.0, 13.2), (105.4, 10.0), (98.9, 9.2)):
        mini_tree(d, *xy(lon, lat))
    mini_temple(d, *xy(101.2, 15.0))
    mini_temple(d, *xy(106.9, 16.0))
    for lon, lat in ((108.0, 19.0), (101.0, 10.0), (103.0, 8.0)):  # barquetes
        x, y = xy(lon, lat)
        d.polygon([(x - 6, y), (x + 6, y), (x + 3, y + 4), (x - 3, y + 4)], fill=C["wood"], outline=INK)
        d.polygon([(x, y - 9), (x, y - 1), (x + 5, y - 1)], fill=C["cream"], outline=INK)

    # camí entre els dies; el salt Vietnam-Tailàndia és en avió
    for i in range(19):
        a, b = xy(*NODES[i]), xy(*NODES[i + 1])
        if i == 9:  # el vol, en arc per sobre del golf de Tailàndia
            def arc(t):
                return (a[0] + (b[0] - a[0]) * t,
                        a[1] + (b[1] - a[1]) * t + 46 * math.sin(math.pi * t))
            for k in range(1, 14):
                x, y = arc(k / 14)
                d.rectangle([x - 2, y - 2, x + 1, y + 1], fill=C["white"], outline=INK)
            px, py = (int(v) for v in arc(0.5))
            d.polygon([(px - 2, py - 1), (px + 3, py - 10), (px + 6, py - 9), (px + 4, py - 1)],
                      fill=C["cream"], outline=INK)
            d.polygon([(px - 2, py + 2), (px + 3, py + 11), (px + 6, py + 10), (px + 4, py + 2)],
                      fill=C["cream"], outline=INK)
            d.polygon([(px - 12, py), (px - 8, py - 3), (px + 9, py - 3), (px + 11, py - 8),
                       (px + 13, py - 8), (px + 12, py + 1), (px + 9, py + 3), (px - 8, py + 3)],
                      fill=C["white"], outline=INK)
            d.point((px - 8, py), fill=C["glass"])
        else:
            d.line([a, b], fill=INK, width=5)
            d.line([a, b], fill=C["sand"], width=3)

    for i, node in enumerate(NODES):
        day = i + 1
        x, y = xy(*node)
        fill = "yellow" if day == current else (("red" if day <= 10 else "teal") if day <= done else "cream")
        d.ellipse([x - 6, y - 5, x + 6, y + 5], fill=C[fill], outline=INK)
        tiny_number(d, x, y, day, "white" if fill in ("red", "teal") else "outline")

    for label, x, y in (("VIETNAM", 196, 14), ("TAILÀNDIA", 6, 6)):
        w = text_width(label) + 10
        box(d, x, y, w, 15, "cream")
        text(img, x + 5, y + 4, label, "red_dk" if label == "VIETNAM" else "teal_dk")

    x, y = xy(*NODES[current - 1])
    stamp(img, "P2_DOWN_0", x - 22, y + 4)
    stamp(img, "P1_DOWN_0", x - 9, y + 5)
    return img


def polaroid(d, img, x, y, w, h, label):
    d.rectangle([x + 3, y + 3, x + w + 2, y + h + 2], fill=C["pave_dk"])
    box(d, x, y, w, h, "white")
    d.rectangle([x + 4, y + 4, x + w - 5, y + h - 17], fill=C["pave"])
    center(img, x + w // 2, y + h - 11, label, "outline")
    d.rectangle([x + w // 2 - 9, y - 3, x + w // 2 + 8, y + 3], fill=C["yellow"])


def sketch_map():
    top, d = screen("cream")
    for y in range(40, 192, 12):
        d.line([0, y, 255, y], fill=C["pave"])
    box(d, 8, 8, 240, 30, "red_dk")
    text(top, 16, 16, "DIA 1", "yellow", 2)
    text(top, 240 - text_width("Hanoi", 2), 16, "Hanoi", "white", 2)
    polaroid(d, top, 16, 56, 96, 92, "Per recuperar")
    center(top, 64, 84, "?", "pave_dk", 3)
    text(top, 126, 58, "Minijoc", "teal_dk")
    text(top, 126, 72, "El tren del", "outline", 2)
    text(top, 126, 92, "carreró", "outline", 2)
    text(top, 126, 120, "Corre entre les cases", "outline")
    text(top, 126, 132, "abans que passi!", "outline")
    stamp(top, "P1_DOWN_0", 190, 172)
    stamp(top, "P2_DOWN_0", 212, 172)
    box(d, 0, 176, 256, 16, "outline")
    center(top, 128, 181, "A jugar · Creueta o llapis: triar dia", "white")
    save("mapa", top, world_map(current=1, done=0))


# ---------------------------------------------------------- tren del carreró
def sketch_train():
    top, d = screen("water_lt")
    vx, vy = 128, 52

    def px(x, depth):  # x lateral en el pla de la càmera; depth 1 = a prop
        return vx + x / depth, vy + 150 / depth

    d.rectangle([0, vy, 255, 191], fill=C["pave"])
    walls = ("coral", "mint", "ochre", "blue", "pink", "ochre", "mint", "coral")
    depths = [0.7, 1.0, 1.4, 1.9, 2.6, 3.5, 4.8, 6.5, 9.0]
    for side in (-1, 1):
        for i in range(len(depths) - 2, -1, -1):
            near, far = depths[i], depths[i + 1]
            x0, y0 = px(side * 135, near)
            x1, y1 = px(side * 135, far)
            h0, h1 = 190 / near, 190 / far
            name = walls[(i + (side > 0) * 3) % len(walls)]
            d.polygon([(x0, y0), (x1, y1), (x1, y1 - h1), (x0, y0 - h0)], fill=C[name], outline=INK)
            for fy, fh, col in ((0.55, 0.28, "shutter"), (0.08, 0.34, "wood_dk")):
                a, b = 0.2, 0.8
                xa, xb = x0 + (x1 - x0) * a, x0 + (x1 - x0) * b
                ya, yb = y0 + (y1 - y0) * a, y0 + (y1 - y0) * b
                ha, hb = h0 + (h1 - h0) * a, h0 + (h1 - h0) * b
                d.polygon([(xa, ya - ha * fy), (xb, yb - hb * fy), (xb, yb - hb * (fy + fh)),
                           (xa, ya - ha * (fy + fh))], fill=C[col], outline=INK)
            lx, ly = (x0 + x1) / 2, (y0 + y1) / 2 - (h0 + h1) / 2 * 0.47
            r = max(1, int(7 / near))
            d.ellipse([lx - r, ly - r, lx + r, ly + r], fill=C["red" if i % 2 else "yellow"], outline=INK)

    # balast, travesses i vies
    d.polygon([px(-52, 0.7), px(52, 0.7), px(52, 9), px(-52, 9)], fill=C["asphalt"])
    depth = 0.75
    while depth < 9:
        a, b = px(-46, depth), px(46, depth)
        d.line([a, b], fill=C["wood_dk"], width=max(1, int(8 / depth)))
        depth *= 1.17
    for x in (-32, 32):
        d.line([px(x, 0.7), px(x, 9)], fill=C["outline"], width=4)
        d.line([px(x, 0.7), px(x, 9)], fill=C["metal"], width=2)

    # el tren, al fons
    box(d, 106, 36, 45, 44, "red")
    d.rectangle([108, 38, 148, 43], fill=C["red_dk"])
    for x in (110, 130):
        box(d, x, 46, 17, 13, "glass")
    d.rectangle([107, 63, 149, 68], fill=C["cream"])
    for x in (112, 141):
        d.ellipse([x, 71, x + 5, 76], fill=C["yellow"], outline=INK)

    # obstacles: tamborets i tauleta, venedora
    def stool(x, y, s):
        for dx in (1, s - 3):
            box(d, x + dx, y - s + 4, 4, s - 4, "red_dk")
        box(d, x, y - s, s + 2, 6, "red")

    stool(52, 168, 18)
    stool(76, 158, 14)
    box(d, 176, 126, 34, 7, "metal")
    box(d, 190, 132, 6, 16, "metal_dk")
    box(d, 180, 118, 8, 9, "white")
    box(d, 196, 120, 8, 7, "white")
    stamp(top, "VENDOR_0", 70, 134)
    stamp(top, "P2_UP_1", 108, 188, 2)
    stamp(top, "P1_UP_0", 148, 190, 2)

    box(d, 6, 6, 56, 16, "cream")
    text(top, 13, 11, "320 m", "outline")
    for i in range(3):
        heart(d, 214 + i * 11, 9, "red" if i < 2 else "pave_dk")
    box(d, 90, 6, 76, 16, "yellow")
    center(top, 128, 11, "EL TREN VE!", "outline")

    bot, d = screen("outline")
    box(d, 8, 8, 240, 52, "cream")
    text(bot, 16, 14, "El tren del carreró", "red_dk", 2)
    text(bot, 16, 36, "Arriba al cafè abans que passi.", "outline")
    text(bot, 16, 48, "Xoques 3 cops: tornes a començar.", "outline")
    for x, direction, label in ((48, "l", "esquerra"), (110, "u", "saltar"), (172, "r", "dreta")):
        box(d, x - 26, 74, 52, 46, "teal_dk", "cream")
        arrow(d, x, 92, direction, "white", 9)
        center(bot, x, 108, label, "white")
    box(d, 202, 74, 46, 46, "teal_dk", "cream")
    arrow(d, 225, 92, "d", "white", 9)
    center(bot, 225, 108, "ajup-te", "white")
    center(bot, 128, 128, "Creueta, o llisca el llapis", "cream")
    box(d, 16, 148, 224, 12, "pave")
    d.rectangle([17, 149, 150, 158], fill=C["teal"])
    box(d, 20, 138, 22, 14, "red")
    box(d, 26, 141, 9, 6, "glass")
    stamp(bot, "P1_UP_0", 150, 160)
    text(bot, 16, 170, "tren", "cream")
    text(bot, 240 - text_width("cafè"), 170, "cafè", "cream")
    save("minijoc-tren", top, bot)


# ---------------------------------------------------------------- cafè d'ou
def steps_bar(d, img, steps, active):
    w = 252 // len(steps)
    for i, label in enumerate(steps):
        fill = "yellow" if i == active else "teal" if i < active else "pave"
        box(d, 2 + i * w, 3, w - 2, 15, fill)
        center(img, 2 + i * w + w // 2, 7, label, "outline" if i >= active else "white")


def sketch_coffee():
    top, d = screen("teal_dk")
    for x in range(0, 256, 32):
        d.line([x, 22, x, 130], fill=C["teal"])
    for y, n in ((46, 6), (76, 5)):
        d.rectangle([10, y, 96, y + 3], fill=C["wood"], outline=INK)
        for i in range(n):
            box(d, 14 + i * 14, y - 11, 10, 11, ("white", "coral", "cream")[i % 3])
    box(d, 168, 30, 74, 34, "shutter_dk")
    center(top, 205, 38, "CÀ PHÊ", "cream")
    center(top, 205, 50, "D'OU", "yellow")
    stamp(top, "VENDOR_0", 60, 144, 3)
    d.rectangle([0, 138, 255, 191], fill=C["wood"])
    d.rectangle([0, 138, 255, 144], fill=C["wood_dk"])
    for x in range(10, 256, 40):
        d.line([x, 152, x + 18, 152], fill=C["wood_dk"])
    # el got amb les capes
    d.polygon([(128, 62), (206, 62), (196, 172), (138, 172)], fill=C["glass_lt"], outline=INK)
    d.polygon([(135, 124), (199, 124), (195, 169), (139, 169)], fill=C["wood_dk"])
    d.polygon([(134, 112), (200, 112), (199, 124), (135, 124)], fill=C["cream"])
    d.polygon([(131, 86), (203, 86), (200, 112), (134, 112)], fill=C["yellow"])
    for x in (142, 160, 180, 195):
        d.ellipse([x - 9, 79, x + 9, 93], fill=C["yellow"])
    d.arc([150, 82, 184, 102], 20, 320, fill=C["yellow_dk"], width=2)
    d.line([206, 62, 196, 172], fill=C["white"], width=2)
    d.ellipse([118, 168, 216, 182], outline=C["white"], width=2)
    steps_bar(d, top, ("Rovell", "Batre", "Cafè", "Servir"), 1)

    bot, d = screen("wood")
    for y in range(0, 192, 24):
        d.line([0, y, 255, y], fill=C["wood_dk"])
    d.ellipse([46, 22, 210, 172], fill=C["pave_dk"])
    d.ellipse([42, 18, 206, 168], fill=C["white"], outline=INK, width=2)
    d.ellipse([58, 34, 190, 152], fill=C["cream"], outline=C["pave"], width=3)
    d.ellipse([72, 46, 176, 140], fill=C["yellow"])
    for r, col in ((40, "yellow_dk"), (27, "cream"), (14, "yellow_dk")):
        d.arc([124 - r, 93 - r, 124 + r, 93 + r], 40, 330, fill=C[col], width=4)
    d.line([124, 93, 214, 30], fill=C["outline"], width=7)
    d.line([124, 93, 214, 30], fill=C["metal"], width=4)
    for dx in (-10, 0, 10):
        d.arc([106 + dx, 78, 142 + dx, 112], 0, 360, fill=C["metal_dk"], width=1)
    d.arc([22, 2, 226, 186], 110, 215, fill=C["white"], width=5)
    arrow(d, 40, 52, "u", "white", 9)
    box(d, 216, 34, 28, 132, "cream")
    d.rectangle([219, 66, 240, 162], fill=C["yellow"])
    d.line([217, 56, 242, 56], fill=C["red"], width=2)
    center(bot, 230, 40, "punt", "red_dk")
    box(d, 6, 172, 244, 16, "outline")
    center(bot, 128, 177, "Fes cercles amb el llapis fins al punt!", "white")
    box(d, 6, 4, 46, 16, "cream")
    text(bot, 16, 9, "0:18", "outline")
    save("minijoc-cafe", top, bot)


# ----------------------------------------------------------------- regateig
def sketch_haggle():
    top, d = screen("ochre")
    for x in range(0, 256, 16):
        col = "red" if x // 16 % 2 else "cream"
        d.rectangle([x, 0, x + 15, 24], fill=C[col])
        d.ellipse([x, 18, x + 15, 31], fill=C[col])
    for x, name in ((20, "LANTERN_RED"), (44, "LANTERN_YELLOW"), (222, "LANTERN_RED"), (240, "LANTERN_YELLOW")):
        d.line([x, 24, x, 44], fill=INK)
        stamp(top, name, x, 72, 2)
    stamp(top, "VENDOR_0", 76, 150, 3)
    d.rectangle([0, 138, 255, 191], fill=C["wood"])
    d.rectangle([0, 138, 255, 145], fill=C["wood_dk"])
    d.polygon([(148, 150), (176, 124), (204, 150)], fill=C["cream"], outline=INK)  # barret
    d.line([160, 143, 192, 143], fill=C["yellow_dk"])
    box(d, 212, 126, 32, 26, "coral")  # bossa
    d.arc([218, 114, 238, 136], 180, 360, fill=INK, width=2)
    for x in (26, 38, 52, 62):  # elefantet de record
        box(d, x, 168, 9, 16, "asphalt_dk")
    d.ellipse([22, 146, 70, 176], fill=C["asphalt"], outline=INK)
    d.ellipse([54, 138, 90, 170], fill=C["asphalt"], outline=INK)
    d.line([(82, 158), (90, 172), (96, 170)], fill=INK, width=8)
    d.line([(82, 158), (90, 172), (96, 170)], fill=C["asphalt"], width=5)
    d.ellipse([46, 142, 66, 166], fill=C["asphalt_dk"], outline=INK)
    d.ellipse([50, 147, 62, 161], fill=C["pink_sh"])
    box(d, 72, 147, 5, 7, "outline")
    d.point((73, 148), fill=C["white"])
    d.line([78, 165, 84, 170], fill=C["cream"], width=3)
    box(d, 36, 146, 14, 14, "red")
    box(d, 124, 44, 118, 46, "white")
    d.polygon([(126, 72), (108, 92), (132, 84)], fill=C["white"], outline=INK)
    d.line([126, 73, 132, 83], fill=C["white"], width=3)
    center(top, 183, 52, "200.000!", "red_dk", 2)
    center(top, 183, 76, "És molt bo, molt bo!", "outline")
    box(d, 126, 172, 124, 16, "cream")
    text(top, 132, 177, "Paciència", "outline")
    for i in range(4):
        heart(d, 196 + i * 12, 177, "red" if i < 3 else "pave_dk")

    bot, d = screen("cream")
    for y in range(12, 192, 12):
        d.line([0, y, 255, y], fill=C["pave"])
    center(bot, 128, 10, "La teva oferta", "teal_dk")
    box(d, 62, 24, 132, 44, "white")
    center(bot, 128, 36, "80.000", "outline", 3)
    for x, sign in ((30, "-"), (226, "+")):
        d.ellipse([x - 22, 24, x + 22, 68], fill=C["teal"], outline=INK, width=2)
        center(bot, x, 36, sign, "white", 3)
    box(d, 14, 84, 110, 40, "red", "outline")
    center(bot, 69, 97, "OFERIR", "white", 2)
    box(d, 132, 84, 110, 40, "teal_dk", "outline")
    center(bot, 187, 97, "MARXAR", "white", 2)
    text(bot, 14, 136, "Demanava 250.000, ara 200.000.", "outline")
    text(bot, 14, 150, "Massa baix i perd la paciència.", "outline")
    text(bot, 14, 164, "Si fas veure que marxes, et crida!", "red_dk")
    save("minijoc-regateig", top, bot)


# -------------------------------------------------------------- la foto
def sketch_reward():
    top, d = screen("teal_dk")
    rnd = random.Random(5)
    for _ in range(90):
        x, y = rnd.randrange(250), rnd.randrange(30, 186)
        d.rectangle([x, y, x + 3, y + 2], fill=C[rnd.choice(["yellow", "coral", "cream", "leaf_lt"])])
    center(top, 128, 10, "Record recuperat!", "white", 2)
    box(d, 48, 34, 160, 146, "white")
    d.rectangle([56, 42, 199, 150], fill=C["glass_lt"])
    d.ellipse([168, 52, 188, 72], fill=C["yellow"])
    d.polygon([(56, 150), (100, 92), (140, 150)], fill=C["pine"])
    d.polygon([(100, 150), (156, 108), (199, 150)], fill=C["pine_dk"])
    box(d, 74, 78, 108, 28, "cream")
    center(top, 128, 84, "Aquí va la vostra", "outline")
    center(top, 128, 95, "foto de veritat", "outline")
    center(top, 128, 160, "Dia 1 · Hanoi", "outline")
    d.rectangle([112, 30, 144, 38], fill=C["yellow"])
    stamp(top, "P2_DOWN_0", 24, 184, 2)
    stamp(top, "P1_DOWN_0", 232, 184, 2)

    bot, d = screen("cream")
    text(bot, 12, 8, "ÀLBUM", "red", 2)
    text(bot, 244 - text_width("1/20", 2), 8, "1/20", "outline", 2)
    for i in range(20):
        x, y = 12 + (i % 5) * 48, 30 + (i // 5) * 36
        box(d, x, y, 42, 32, "white")
        d.rectangle([x + 3, y + 3, x + 38, y + 24], fill=C["glass_lt" if i == 0 else "pave"])
        if i == 0:
            d.polygon([(x + 3, y + 24), (x + 15, y + 9), (x + 28, y + 24)], fill=C["pine"])
        else:
            center(bot, x + 21, y + 11, str(i + 1), "pave_dk")
        d.line([x + 8, y + 28, x + 33, y + 28], fill=C["red" if i < 10 else "teal"])
    center(bot, 128, 180, "A: tornar al mapa", "outline")
    save("recompensa", top, bot)


os.makedirs(OUT, exist_ok=True)
sketch_map()
sketch_train()
sketch_coffee()
sketch_haggle()
sketch_reward()
print("esbossos a disseny/")
