#!/usr/bin/env python3
"""Genera tot el pixel art del joc (textures, sprites i tipografia).

    python3 tools/gen_assets.py [--preview fitxer.png]

Escriu source/assets.c i source/assets.h. No els editis a mà.
Tot surt d'UNA sola paleta mestra (PALETTE): així l'estil es manté coherent.
"""
import os
import random
import sys

from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ----------------------------------------------------------------- paleta mestra
PALETTE = [
    ("none", (255, 0, 255)),  # índex 0: transparent
    ("outline", (48, 30, 52)), ("white", (248, 244, 232)), ("cream", (244, 227, 188)),
    ("skin", (248, 200, 160)), ("skin_sh", (217, 150, 118)),
    ("hair_dk", (58, 42, 52)), ("hair_br", (124, 74, 50)), ("hair_lt", (172, 108, 60)),
    ("red", (222, 70, 58)), ("red_dk", (156, 46, 60)), ("orange", (240, 140, 52)),
    ("yellow", (248, 200, 66)), ("yellow_dk", (208, 142, 46)),
    ("ochre", (236, 184, 92)), ("ochre_sh", (200, 138, 62)),
    ("mint", (144, 206, 180)), ("mint_sh", (92, 156, 140)),
    ("coral", (234, 134, 106)), ("coral_sh", (188, 90, 82)),
    ("blue", (142, 180, 218)), ("blue_sh", (100, 134, 178)),
    ("pink", (236, 170, 170)), ("pink_sh", (196, 120, 138)),
    ("shutter", (48, 128, 94)), ("shutter_dk", (30, 86, 70)),
    ("leaf_dk", (48, 108, 66)), ("leaf", (88, 164, 74)), ("leaf_lt", (146, 206, 92)),
    ("wood", (170, 104, 62)), ("wood_dk", (114, 68, 46)),
    ("metal", (156, 166, 176)), ("metal_dk", (90, 100, 114)),
    ("asphalt", (108, 106, 118)), ("asphalt_dk", (92, 90, 104)), ("road_line", (232, 214, 122)),
    ("pave", (210, 194, 166)), ("pave_dk", (176, 158, 134)), ("curb", (232, 224, 206)),
    ("water", (62, 152, 166)), ("water_dk", (46, 118, 146)), ("water_lt", (134, 202, 196)),
    ("glass", (70, 92, 122)), ("glass_lt", (130, 164, 190)),
    ("teal", (46, 156, 148)), ("teal_dk", (34, 110, 114)),
    ("jeans", (76, 108, 156)), ("jeans_dk", (50, 74, 118)),
]
P = {name: i for i, (name, _) in enumerate(PALETTE)}

TEXTURES = []  # (nom, imatge en mode P)


def new(w, h, fill="none"):
    return Image.new("P", (w, h), P[fill])


def add(name, img):
    TEXTURES.append((name, img))
    return img


def rect(d, x, y, w, h, c):
    d.rectangle([x, y, x + w - 1, y + h - 1], fill=P[c])


def box(d, x, y, w, h, fill, edge="outline"):
    d.rectangle([x, y, x + w - 1, y + h - 1], fill=P[fill], outline=P[edge])


def speckle(img, c, n, seed, only=None):
    rnd = random.Random(seed)
    for _ in range(n):
        x, y = rnd.randrange(img.width), rnd.randrange(img.height)
        if only is None or img.getpixel((x, y)) == P[only]:
            img.putpixel((x, y), P[c])


def from_art(rows, legend, size=(32, 32), ox=None, oy=None):
    """Sprite dibuixat amb text. Cada lletra és un color de `legend`."""
    w = len(rows[0])
    for r in rows:
        assert len(r) == w, (r, len(r), w)
    img = new(*size)
    ox = (size[0] - w) // 2 if ox is None else ox
    oy = size[1] - len(rows) - 1 if oy is None else oy
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch != "." and 0 <= y + oy < size[1]:
                img.putpixel((x + ox, y + oy), P[legend[ch]])
    return img


# ------------------------------------------------------------------ tipografia
# 5x7 clàssica, per columnes (bit 0 = fila de dalt, bit 7 = descendent).
_FONT5 = """
0000000000 00005F0000 0007000700 147F147F14 242A7F2A12 2313086462 3649562050 0008070300
001C224100 0041221C00 2A1C7F1C2A 08083E0808 0080703000 0808080808 0000606000 2010080402
3E5149453E 00427F4000 7249494946 2141494D33 1814127F10 2745454539 3C4A494931 4121110907
3649494936 464949291E 0000140000 0040340000 0008142241 1414141414 0041221408 0201590906
3E415D594E 7C1211127C 7F49494936 3E41414122 7F4141413E 7F49494941 7F09090901 3E41415173
7F0808087F 00417F4100 2040413F01 7F08142241 7F40404040 7F021C027F 7F0408107F 3E4141413E
7F09090906 3E4151215E 7F09192946 2649494932 03017F0103 3F4040403F 1F2040201F 3F4038403F
6314081463 0304780403 6159494D43 007F414141 0204081020 004141417F 0402010204 4040404040
0003070800 2054547840 7F28444438 3844444428 384444287F 3854545418 00087E0902 18A4A49C78
7F08040478 00447D4000 2040403D00 7F10284400 00417F4000 7C04780478 7C08040478 3844444438
FC18242418 18242418FC 7C08040408 4854545424 04043F4424 3C4040207C 1C2040201C 3C4030403C
4428102844 4C9090907C 4464544C44 0008364100 0000770000 0041360800 0201020402
""".split()
ABOVE = 3        # files lliures per als accents
GLYPH_H = 11


def _glyph(cols):
    rows = [0] * GLYPH_H
    for x, bits in enumerate(cols):
        for y in range(8):
            if bits >> y & 1:
                rows[y + ABOVE] |= 1 << x
    return rows


FONT = {chr(32 + i): _glyph([int(h[j:j + 2], 16) for j in range(0, 10, 2)])
        for i, h in enumerate(_FONT5)}

_MARKS = {  # (columna, fila) relatives a la primera fila de la lletra
    "grave": [(1, -2), (2, -1)], "acute": [(3, -2), (2, -1)],
    "diaer": [(1, -2), (3, -2)], "circ": [(1, -1), (2, -2), (3, -1)],
    "hook": [(1, -3), (2, -3), (3, -2), (2, -1)],
}


def _accent(ch, base, marks, below=()):
    rows = list(FONT[base])
    if base == "i":
        rows[ABOVE] = 0  # treu el punt
    top = ABOVE + (2 if base.islower() else 0)
    for mark in marks:
        for x, y in _MARKS[mark]:
            if 0 <= top + y < GLYPH_H:
                rows[top + y] |= 1 << x
    for x, y in below:
        rows[ABOVE + y] |= 1 << x
    FONT[ch] = rows


for _ch, _base, _mark in [
    ("à", "a", "grave"), ("è", "e", "grave"), ("ò", "o", "grave"), ("é", "e", "acute"),
    ("í", "i", "acute"), ("ó", "o", "acute"), ("ú", "u", "acute"), ("á", "a", "acute"),
    ("ì", "i", "grave"), ("ï", "i", "diaer"), ("ü", "u", "diaer"), ("ê", "e", "circ"),
    ("À", "A", "grave"), ("È", "E", "grave"), ("Ò", "O", "grave"), ("É", "E", "acute"),
    ("Í", "I", "acute"), ("Ó", "O", "acute"), ("Ú", "U", "acute"), ("Á", "A", "acute"),
    ("Ì", "I", "grave"), ("Ê", "E", "circ"), ("Ở", "O", "hook"),
]:
    _accent(_ch, _base, [_mark])
_accent("ç", "c", [], below=[(2, 7)])
_accent("Ç", "C", [], below=[(2, 7)])
FONT["·"] = _glyph([0, 0, 0x10, 0, 0])


def glyph_metrics(rows):
    used = [x for x in range(8) if any(r >> x & 1 for r in rows)]
    if not used:
        return 0, 3
    return used[0], used[-1] - used[0] + 2


def text_width(s):
    return sum(glyph_metrics(FONT[c])[1] for c in s)


def draw_text(img, x, y, s, c):
    for ch in s:
        rows = FONT[ch]
        first, adv = glyph_metrics(rows)
        for ry, bits in enumerate(rows):
            for rx in range(8):
                if bits >> rx & 1:
                    px, py = x + rx - first, y + ry - ABOVE
                    if 0 <= px < img.width and 0 <= py < img.height:
                        img.putpixel((px, py), P[c])
        x += adv


# ------------------------------------------------------------------------ terra
def ground():
    img = new(16, 16, "pave")
    d = ImageDraw.Draw(img)
    for y in (0, 8):
        d.line([0, y, 15, y], fill=P["pave_dk"])
    for x, y in ((4, 1), (12, 9)):
        d.line([x, y, x, y + 6], fill=P["pave_dk"])
    speckle(img, "curb", 8, 1, only="pave")
    add("PAVE", img)

    img = new(16, 16, "curb")
    d = ImageDraw.Draw(img)
    d.line([0, 12, 15, 12], fill=P["pave_dk"])
    rect(d, 0, 13, 16, 3, "metal")
    d.line([7, 0, 7, 11], fill=P["pave_dk"])
    add("CURB", img)

    img = new(16, 16, "asphalt")
    speckle(img, "asphalt_dk", 30, 2)
    add("ROAD", img)
    img2 = img.copy()
    rect(ImageDraw.Draw(img2), 2, 6, 11, 3, "road_line")
    add("ROAD_LINE", img2)
    img3 = img.copy()
    d = ImageDraw.Draw(img3)
    for x in (1, 9):
        rect(d, x, 0, 5, 16, "curb")
    speckle(img3, "pave", 14, 3, only="curb")
    add("ZEBRA", img3)

    img = new(32, 32, "water")
    d = ImageDraw.Draw(img)
    rnd = random.Random(4)
    for y in range(1, 32, 5):
        for _ in range(3):
            x, ln = rnd.randrange(32), rnd.randrange(3, 9)
            c = rnd.choice(["water_dk", "water_dk", "water_lt"])
            for i in range(ln):
                img.putpixel(((x + i) % 32, (y + rnd.randrange(2)) % 32), P[c])
    add("WATER", img)


# ---------------------------------------------------------------------- façanes
WALLS = ["ochre", "mint", "coral", "blue", "pink"]


def wall_base(col, seed):
    img = new(32, 32, col)
    speckle(img, col + "_sh", 14, seed)
    d = ImageDraw.Draw(img)
    rect(d, 0, 30, 32, 2, col + "_sh")
    return img, d


def shutter(d, x, y, h):
    box(d, x, y, 6, h, "shutter", "shutter_dk")
    for yy in range(y + 3, y + h - 2, 3):
        d.line([x + 1, yy, x + 4, yy], fill=P["shutter_dk"])


def window(d, x, y, w, h):
    box(d, x, y, w, h, "glass", "outline")
    d.line([x + 2, y + h - 4, x + w - 4, y + 2], fill=P["glass_lt"])
    d.line([x + w // 2, y + 1, x + w // 2, y + h - 2], fill=P["cream"])
    d.line([x + 1, y + h // 3, x + w - 2, y + h // 3], fill=P["cream"])


def facades():
    for i, col in enumerate(WALLS):
        key = col.upper()
        # finestra amb porticons
        img, d = wall_base(col, 10 + i)
        window(d, 10, 7, 12, 18)
        shutter(d, 3, 7, 18)
        shutter(d, 23, 7, 18)
        box(d, 8, 25, 16, 3, "cream", col + "_sh")
        add("WIN_" + key, img)
        # porta de balcó (la barana és una peça 3D a part)
        img, d = wall_base(col, 20 + i)
        box(d, 8, 4, 16, 27, "cream", col + "_sh")
        window(d, 10, 6, 12, 25)
        rect(d, 10, 20, 12, 10, "shutter")
        d.line([16, 20, 16, 29], fill=P["shutter_dk"])
        shutter(d, 2, 6, 24)
        shutter(d, 24, 6, 24)
        add("BALC_" + key, img)
        # dues finestres d'arc
        img, d = wall_base(col, 30 + i)
        for x in (4, 19):
            d.ellipse([x, 6, x + 8, 15], fill=P["glass"], outline=P["outline"])
            box(d, x, 11, 9, 14, "glass", "outline")
            rect(d, x + 1, 11, 7, 1, "glass")
            d.line([x + 4, 8, x + 4, 23], fill=P["cream"])
            d.line([x + 1, 15, x + 7, 15], fill=P["cream"])
            rect(d, x - 1, 25, 11, 2, "cream")
        add("ARCH_" + key, img)
        # porta de fusta (planta baixa)
        img, d = wall_base(col, 40 + i)
        box(d, 7, 5, 18, 27, "cream", col + "_sh")
        box(d, 9, 7, 14, 25, "wood", "outline")
        d.line([16, 8, 16, 31], fill=P["wood_dk"])
        for x in (11, 18):
            box(d, x, 10, 4, 7, "wood", "wood_dk")
            box(d, x, 20, 4, 8, "wood", "wood_dk")
        img.putpixel((14, 21), P["yellow"])
        img.putpixel((18, 21), P["yellow"])
        box(d, 2, 10, 4, 6, "yellow", "outline")
        add("DOOR_" + key, img)
        # botiga oberta
        img, d = wall_base(col, 50 + i)
        box(d, 1, 3, 30, 29, "outline", "wood_dk")
        rect(d, 2, 4, 28, 3, "metal")
        d.line([2, 6, 29, 6], fill=P["metal_dk"])
        rnd = random.Random(60 + i)
        for shelf in (15, 23):
            d.line([3, shelf, 28, shelf], fill=P["wood"])
            x = 4
            while x < 27:
                w, h = rnd.choice([2, 3]), rnd.randrange(3, 7)
                c = rnd.choice(["red", "yellow", "teal", "cream", "orange", "leaf_lt", "blue"])
                rect(d, x, shelf - h, w, h, c)
                x += w + 1
        box(d, 4, 26, 9, 6, "wood", "outline")
        box(d, 18, 27, 7, 5, "yellow_dk", "outline")
        add("SHOP_" + key, img)
        # cafeteria amb taulell
        img, d = wall_base(col, 70 + i)
        box(d, 2, 5, 28, 18, "wood_dk", "outline")
        rect(d, 4, 7, 24, 14, "outline")
        for x in (7, 15, 23):
            d.line([x, 7, x, 10], fill=P["metal_dk"])
            rect(d, x - 2, 11, 5, 3, "yellow")
        for x in (6, 11, 20):
            rect(d, x, 17, 3, 4, "cream")
        box(d, 1, 22, 30, 4, "wood", "outline")
        rect(d, 3, 26, 26, 6, "wood_dk")
        for x in range(6, 28, 6):
            d.line([x, 26, x, 31], fill=P["wood"])
        add("CAFE_" + key, img)
        # mitgera (cares laterals)
        img = new(16, 32, col + "_sh")
        speckle(img, col, 8, 80 + i)
        rect(ImageDraw.Draw(img), 0, 30, 16, 2, "outline")
        add("SIDE_" + key, img)

    img = new(16, 16, "coral_sh")
    d = ImageDraw.Draw(img)
    for y in range(0, 16, 4):
        d.line([0, y, 15, y], fill=P["red_dk"])
        for x in range((y // 4) % 2 * 2, 16, 4):
            d.line([x, y + 1, x, y + 3], fill=P["coral"])
    add("ROOF_TILE", img)

    img = new(16, 16, "pave_dk")
    speckle(img, "metal", 20, 5)
    add("ROOF_FLAT", img)

    img = new(16, 8, "cream")
    d = ImageDraw.Draw(img)
    d.line([0, 0, 15, 0], fill=P["white"])
    rect(d, 0, 5, 16, 3, "pave_dk")
    for x in range(2, 16, 4):
        rect(d, x, 3, 2, 2, "pave_dk")
    add("CORNICE", img)


def details():
    for name, a, b in (("RED", "red", "white"), ("TEAL", "teal", "cream"), ("YELLOW", "yellow", "orange")):
        img = new(32, 16, a)
        d = ImageDraw.Draw(img)
        for x in range(0, 32, 8):
            rect(d, x, 0, 4, 16, b)
        rect(d, 0, 12, 32, 1, "outline")
        for x in range(32):
            for y in range(13, 16):
                if (x % 8) in (0, 7) and y > 13 or (x % 8) in (1, 6) and y > 14:
                    img.putpixel((x, y), P["none"])
        add("AWNING_" + name, img)

    img = new(32, 16)
    d = ImageDraw.Draw(img)
    rect(d, 0, 2, 32, 2, "outline")
    for x in range(1, 32, 4):
        rect(d, x, 4, 1, 10, "outline")
    rect(d, 0, 14, 32, 2, "metal_dk")
    for x, c in ((5, "red"), (22, "yellow")):
        d.ellipse([x - 3, 0, x + 4, 5], fill=P["leaf"])
        img.putpixel((x, 1), P[c])
        img.putpixel((x + 2, 3), P[c])
    add("RAIL", img)

    img = new(32, 16)
    d = ImageDraw.Draw(img)
    box(d, 0, 3, 32, 3, "red", "outline")
    box(d, 0, 9, 32, 3, "red_dk", "outline")
    for x in (2, 18):
        box(d, x, 1, 4, 15, "red", "outline")
        rect(d, x + 1, 2, 2, 1, "orange")
    add("LAKE_RAIL", img)

    for name, text, bg, fg in (("PHO", "PHỞ", "red", "yellow"),
                               ("CAPHE", "CÀ PHÊ", "shutter_dk", "cream"),
                               ("BANHMI", "BÁNH MÌ", "yellow", "red_dk")):
        w = text_width(text) + 7
        img = new(64, 16)
        d = ImageDraw.Draw(img)
        box(d, 0, 0, w, 15, bg, "outline")
        draw_text(img, 4, 5, text, fg)
        add("SIGN_" + name, img)
        SIGN_WIDTHS[name] = w

    img = new(16, 16)
    d = ImageDraw.Draw(img)
    box(d, 0, 0, 16, 12, "red", "red_dk")
    d.polygon([(8, 2), (9, 5), (12, 5), (10, 7), (11, 10), (8, 8), (5, 10), (6, 7), (4, 5), (7, 5)],
              fill=P["yellow"])
    add("FLAG", img)

    for name, c, sh in (("RED", "red", "red_dk"), ("YELLOW", "yellow", "orange")):
        add("LANTERN_" + name, from_art([
            "...oo...", "..oyyo..", ".occcco.", "occscsco", "occscsco", "occscsco",
            ".occcco.", "..oyyo..", "...yy...", "...y....",
        ], {"o": "outline", "c": c, "s": sh, "y": "yellow_dk"}, size=(8, 16), ox=0, oy=2))

    add("PLANT", from_art([
        ".....gg.........", "...gGGg..gg.....", "..gGgGGggGGg....", "..dgGGgGGgGg....",
        "...dgGGgGgd.....", "....ddGgdd......", ".....odgo.......", "...oooooooo.....",
        "...occccccs.....", "....occccs......", "....occccs......", ".....oooo.......",
    ], {"o": "outline", "g": "leaf", "G": "leaf_lt", "d": "leaf_dk", "c": "coral", "s": "coral_sh"},
        size=(16, 16)))

    img = new(64, 64)
    d = ImageDraw.Draw(img)
    blobs = [(20, 24, 17), (42, 22, 18), (32, 14, 14), (14, 38, 13), (50, 37, 13), (32, 36, 18)]
    for x, y, r in blobs:
        d.ellipse([x - r - 1, y - r - 1, x + r + 1, y + r + 1], fill=P["outline"])
    for x, y, r in blobs:
        d.ellipse([x - r, y - r, x + r, y + r], fill=P["leaf_dk"])
    for x, y, r in blobs:
        d.ellipse([x - r + 1, y - r, x + r - 5, y + r - 6], fill=P["leaf"])
    rnd = random.Random(9)
    for _ in range(90):
        x, y = rnd.randrange(4, 60), rnd.randrange(2, 48)
        if img.getpixel((x, y)) == P["leaf"]:
            rect(d, x, y, 2, 1, "leaf_lt")
    add("CANOPY", img)

    img = new(32, 16, "red")
    d = ImageDraw.Draw(img)
    box(d, 0, 0, 32, 16, "wood", "outline")
    box(d, 3, 2, 17, 10, "glass_lt", "outline")
    for x in (5, 10, 15):
        d.arc([x, 6, x + 4, 12], 180, 360, fill=P["cream"])
        d.line([x, 10, x + 4, 10], fill=P["yellow"])
    d.line([4, 3, 9, 3], fill=P["white"])
    box(d, 23, 3, 7, 9, "red", "outline")
    rect(d, 25, 5, 3, 5, "yellow")
    add("CART", img)

    img = new(16, 16)
    d = ImageDraw.Draw(img)
    d.ellipse([1, 4, 14, 12], fill=P["leaf"], outline=P["leaf_dk"])
    d.polygon([(8, 8), (15, 4), (15, 9)], fill=P["none"])
    d.ellipse([5, 2, 9, 7], fill=P["pink"], outline=P["pink_sh"])
    add("LOTUS", img)

    cat = [
        "................", "..o...o.........", ".owo.owo........", ".owwowwo........",
        ".owwwwwo........", ".oewwweo....oo..", ".owwpwwo...oro..", "..owwwo....oro..",
        "..orrrrooooro...", "..orrwrrrrrro...", "..orwwwrrrrro...", "..orwwwrrrrro...",
        "..owwowwoowwo...", "...oo.oo..oo....",
    ]
    lg = {"o": "outline", "w": "white", "e": "shutter_dk", "p": "pink_sh", "r": "orange"}
    add("CAT_0", from_art(cat, lg, size=(16, 16), ox=0))
    cat2 = list(cat)
    cat2[5] = ".owwwwwo....oo.."
    add("CAT_1", from_art(cat2, lg, size=(16, 16), ox=0))


SIGN_WIDTHS = {}


def motorbikes():
    for k, (body, shirt, helmet) in enumerate((("red", "blue", "yellow"), ("teal", "pink", "white"))):
        for frame in range(2):
            img = new(32, 32)
            d = ImageDraw.Draw(img)
            for cx in (7, 24):  # rodes
                d.ellipse([cx - 5, 21, cx + 5, 31], fill=P["outline"])
                d.ellipse([cx - 2, 24, cx + 2, 28], fill=P["metal"])
                d.point((cx + (1 if frame else -1), 23), fill=P["metal_dk"])
            d.polygon([(2, 22), (5, 18), (15, 18), (18, 23), (22, 23), (24, 16), (27, 16),
                       (28, 23), (20, 27), (9, 27), (7, 22)], fill=P[body], outline=P["outline"])
            box(d, 7, 16, 10, 3, "hair_dk", "outline")        # seient
            d.line([25, 16, 23, 12], fill=P["outline"], width=2)  # manillar
            rect(d, 28, 18, 2, 3, "yellow")                   # far
            # pilot
            d.polygon([(14, 18), (20, 19), (22, 25), (19, 25), (17, 21), (12, 19)],
                      fill=P["jeans"], outline=P["outline"])
            d.polygon([(10, 17), (11, 9), (17, 8), (18, 17)], fill=P[shirt], outline=P["outline"])
            d.line([15, 11, 23, 13], fill=P["skin"], width=2)
            d.ellipse([11, 1, 20, 10], fill=P[helmet], outline=P["outline"])
            rect(d, 16, 6, 4, 3, "skin")
            d.point((18, 7), fill=P["outline"])
            add(f"MOTO{k}_{frame}", img)


# ------------------------------------------------------------------ personatges
HEAD_FRONT = [
    "......oooooo......", "....oohhHHHhoo....", "...ohhHHHhhhhho...", "..ohhHHhhhhhhhho..",
    "..ohhhhhhhhhhhho..", ".ohhhhhhhhhhhhhho.", ".ohhhhsshhhhshhho.", ".ohhsssssssssshho.",
    ".ohssssssssssssho.", ".ohssessssssessho.", ".ooSsessssssesSoo.", "..ooSssssssssSoo..",
    "....ooSssssSoo....",
]
TORSO_FRONT = [
    "...otbttwwttbto...", "..ottbttttttbtto..", "..osTbttttttbTso..", "..osobttttttboso..",
    "...oooTTTTTTooo...",
]
LEGS_FRONT = [
    ["....ojjjjjjjjo....", "....ojjjJJjjjo....", "....ojjjoojjjo....", "....okkkookkko....",
     "....oooo..oooo...."],
    ["....ojjjjjjjjo....", "....ojjjJJjjjo....", "....okkkoojjjo....", ".....ooo.okkko....",
     "..........oooo...."],
    ["....ojjjjjjjjo....", "....ojjjJJjjjo....", "....ojjjookkko....", "....okkko.ooo.....",
     "....oooo.........."],
]
HEAD_BACK = HEAD_FRONT[:6] + [
    ".ohhhhhhhhhhhhhho.", ".ohhhhhhhhhhhhhho.", ".ohhhhhhhhhhhhhho.", ".ohhHhhhhhhhhhhho.",
    ".oohhhhhhhhhhhhoo.", "..oohhhhhhhhhhoo..", "....ooShhhhSoo....",
]
TORSO_BACK = [
    "...ottooooootto...", "..ottobbbbbbotto..", "..osTobBBBBboTso..", "..osoobbbbbbooso..",
    "...oooooooooooo...",
]
HEAD_SIDE = [
    "......oooooo......", "....oohhHHhhoo....", "...ohhHHHhhhhho...", "..ohhHHhhhhhhhho..",
    "..ohhhhhhhhhhhho..", "..ohhhhhhhhhhhhho.", "..ohhhhhhhhhhshho.", "..ohhhhhhhsssssso.",
    "..ohhhhhhssssssso.", "..ohhhhSssssessso.", "..oohhhSsssseSsso.", "...oohhSsssssssSo.",
    ".....ooSssssSoo...",
]
TORSO_SIDE = [
    "...obboottttto....", "..obbbBotttttto...", "..obbBBottssTto...", "..obbbBottssTto...",
    "...oooooTTTTTo....",
]
LEGS_SIDE = [
    ["......ojjjjjo.....", "......ojjJjjo.....", "......ojjJjjo.....", "......okkkkkko....",
     "......ooooooo....."],
    [".....ojjjjjjo.....", "....ojjjo.ojjo....", "...ojjo.....ojjo..", "...okko.....okkko.",
     "...oooo.....ooooo."],
    [".....oJJjjjjo.....", "....oJJJo.ojjo....", "...oJJo.....ojjo..", "...okko.....okkko.",
     "...oooo.....ooooo."],
]

LOOKS = {
    "P1": {"o": "outline", "h": "hair_br", "H": "hair_lt", "s": "skin", "S": "skin_sh", "e": "outline",
           "t": "teal", "T": "teal_dk", "w": "white", "b": "orange", "B": "yellow",
           "j": "jeans", "J": "jeans_dk", "k": "hair_dk"},
    "P2": {"o": "outline", "h": "hair_dk", "H": "hair_br", "s": "skin", "S": "skin_sh", "e": "outline",
           "t": "coral", "T": "coral_sh", "w": "cream", "b": "shutter", "B": "leaf",
           "j": "cream", "J": "pave_dk", "k": "wood_dk"},
}

# Cabells llargs del segon personatge: (fila, columna) a repintar.
LONG_HAIR = {
    "down": [(y, x) for y in range(10, 16) for x in (2, 3, 14, 15)],
    "up": [(y, x) for y in range(12, 16) for x in range(5, 13)],
    "side": [(y, x) for y in range(11, 17) for x in (3, 4, 5)],
}


def characters():
    views = {"down": (HEAD_FRONT, TORSO_FRONT, LEGS_FRONT),
             "up": (HEAD_BACK, TORSO_BACK, LEGS_FRONT),
             "side": (HEAD_SIDE, TORSO_SIDE, LEGS_SIDE)}
    for who, look in LOOKS.items():
        for view, (head, torso, legs) in views.items():
            upper = [list(r) for r in head + torso]
            if who == "P2":
                for y, x in LONG_HAIR[view]:
                    upper[y][x] = "o" if x in (2, 15) else "h"
            upper = ["".join(r) for r in upper]
            for f in range(3):
                leg = legs[f]
                if f == 0:
                    rows = upper + leg
                else:  # en caminar el cos baixa 1 píxel
                    merged = ["".join(a if a != "." else b for a, b in zip(upper[-1], leg[0]))]
                    rows = ["." * 18] + upper[:-1] + merged + leg[1:]
                add(f"{who}_{view.upper()}_{f}", from_art(rows, look))

    vendor = [
        "........oo........", ".......oyyo.......", "......oyyYyo......", "....ooyyYyyyoo....",
        "...oyyyYyyyyyyo...", "..oyyyYyyyyyyyyo..", ".oyyyYyyyyyyyyyyo.", "oooooooooooooooooo",
        "..ohssssssssssho..", "..ohsseesssseesho.", "..ohsssssssssssho.", "...ohSsssmmssSho..",
        "....ooSssssSoo....", "...otttttwwtttto..", "..ottttttwtttttto.", "..ostTttttttttTso.",
        "..osotttttttttoso.", "...ooTTTTTTTToo...", "....ojjjjjjjjo....", "....ojjjJJjjjo....",
        "....ojjjoojjjo....", "....okkkookkko....", "....oooo..oooo....",
    ]
    look = {"o": "outline", "h": "hair_dk", "s": "skin", "S": "skin_sh", "e": "outline", "m": "red_dk",
            "y": "cream", "Y": "yellow_dk", "t": "pink", "T": "pink_sh", "w": "white",
            "j": "hair_dk", "J": "outline", "k": "wood"}
    vendor[9] = "..ohssesssssessho."
    add("VENDOR_0", from_art(vendor, look))
    blink = list(vendor)
    blink[9] = "..ohsSSsssssSSsho."
    add("VENDOR_1", from_art(blink, look))


# ----------------------------------------------------------------------- sortida
def rgb15(c):
    r, g, b = c
    return (r >> 3) | (g >> 3) << 5 | (b >> 3) << 10


def write_c():
    h = ["// Generat per tools/gen_assets.py. No editar.", "#pragma once", "#include <stdint.h>", ""]
    h += ["enum {"] + [f"    TEX_{n}," for n, _ in TEXTURES] + ["    TEX_COUNT", "};", ""]
    h += ["enum {"] + [f"    COL_{n.upper()} = {i}," for i, (n, _) in enumerate(PALETTE)] + ["};", ""]
    h += [f"#define SIGN_{n}_W {w}" for n, w in SIGN_WIDTHS.items()]
    h += [f"#define WALL_COUNT {len(WALLS)}", f"#define GLYPH_H {GLYPH_H}", f"#define GLYPH_ABOVE {ABOVE}",
          "typedef struct { uint16_t w, h; const uint8_t *data; } Tex;",
          "typedef struct { uint16_t code; uint8_t first, adv; uint8_t rows[GLYPH_H]; } Glyph;",
          "extern const uint16_t master_palette[256];",
          "extern const Tex textures[TEX_COUNT];",
          "extern const Glyph font_glyphs[];",
          "extern const int font_glyph_count;", ""]

    c = ["// Generat per tools/gen_assets.py. No editar.", '#include "assets.h"', ""]
    pal = [rgb15(col) for _, col in PALETTE] + [0] * (256 - len(PALETTE))
    c.append("const uint16_t master_palette[256] = {" + ",".join(f"0x{v:04x}" for v in pal) + "};")
    for name, img in TEXTURES:
        data = ",".join(str(v) for v in img.tobytes())
        c.append(f"static const uint8_t d_{name}[] __attribute__((aligned(4))) = {{{data}}};")
    c.append("const Tex textures[TEX_COUNT] = {")
    c += [f"    {{{img.width}, {img.height}, d_{n}}}," for n, img in TEXTURES]
    c.append("};")
    c.append("const Glyph font_glyphs[] = {")
    for ch in sorted(FONT, key=ord):
        first, adv = glyph_metrics(FONT[ch])
        c.append(f"    {{{ord(ch)}, {first}, {adv}, {{{','.join(map(str, FONT[ch]))}}}}},")
    c.append("};")
    c.append(f"const int font_glyph_count = {len(FONT)};")

    for fname, lines in (("assets.h", h), ("assets.c", c)):
        with open(os.path.join(ROOT, "source", fname), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def preview(path, scale=4, cols=10):
    cell = 68
    rows = (len(TEXTURES) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * cell), (90, 96, 120))
    flat = [v for _, col in PALETTE for v in col] + [0] * (768 - 3 * len(PALETTE))
    for i, (_, img) in enumerate(TEXTURES):
        im = img.copy()
        im.putpalette(flat)
        rgba = im.convert("RGB")
        mask = Image.frombytes("L", img.size, bytes(0 if v == 0 else 255 for v in img.tobytes()))
        sheet.paste(rgba, (i % cols * cell + 2, i // cols * cell + 2), mask)
    sheet.resize((sheet.width * scale, sheet.height * scale), Image.NEAREST).save(path)


def icon():
    """Icona del menú de la DS (32x32, màxim 16 colors)."""
    src = dict(TEXTURES)["P1_DOWN_0"]
    used = sorted(set(src.tobytes()) - {0})
    assert len(used) <= 14
    img = Image.new("P", (32, 32), 0)
    for y in range(32):
        for x in range(32):
            v = src.getpixel((x, y))
            img.putpixel((x, y), used.index(v) + 1 if v else 15)
    pal = [255, 0, 255] + [c for v in used for c in PALETTE[v][1]]
    pal += [0] * (45 - len(pal)) + list(PALETTE[P["cream"]][1])
    img.putpalette(pal)
    img.save(os.path.join(ROOT, "icon.gif"))


ground()
facades()
details()
motorbikes()
characters()
icon()
os.makedirs(os.path.join(ROOT, "source"), exist_ok=True)
write_c()
if "--preview" in sys.argv:
    preview(sys.argv[sys.argv.index("--preview") + 1])
print(f"{len(TEXTURES)} textures, {sum(i.width * i.height for _, i in TEXTURES) // 1024} KB, "
      f"{len(PALETTE)} colors, {len(FONT)} glifs")
