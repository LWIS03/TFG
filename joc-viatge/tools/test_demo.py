#!/usr/bin/env python3
"""Executa la ROM en DeSmuME sense pantalla, prem botons i fa captures.

    pip install py-desmume pillow
    python3 tools/test_demo.py 20dies.nds carpeta_captures
"""
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from desmume.controls import Keys, keymask  # noqa: E402
from desmume.emulator import DeSmuME  # noqa: E402

rom, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
emu = DeSmuME()
emu.open(rom)


def run(frames, *keys):
    for k in keys:
        emu.input.keypad_add_key(keymask(k))
    for _ in range(frames):
        emu.cycle(False)
    for k in keys:
        emu.input.keypad_rm_key(keymask(k))


def press(key, after=12):
    run(4, key)
    run(after)


def shot(name):
    emu.screenshot().save(os.path.join(out, name + ".png"))


def touch(x, y):
    emu.input.touch_set_pos(x, y)
    run(6)
    emu.input.touch_release()
    run(20)


def talk_until_closed(presses):
    for _ in range(presses):
        press(Keys.KEY_A, 90)


run(120)
shot("01_titol")
press(Keys.KEY_A, 60)
shot("02_carrer")

# caminar fins a la venedora (a la dreta i amunt) i parlar-hi
run(14, Keys.KEY_UP)
run(6, Keys.KEY_RIGHT)
run(4)
shot("03_venedora_prop")
press(Keys.KEY_A, 90)
shot("04_dialeg")
talk_until_closed(3)

# foto del pho
press(Keys.KEY_X, 30)
shot("05_visor")
press(Keys.KEY_A, 60)
shot("06_primera_foto")

# gat
run(16, Keys.KEY_DOWN)
run(72, Keys.KEY_LEFT)
run(30, Keys.KEY_UP)
run(10)
shot("07_gat")
press(Keys.KEY_X, 20)
press(Keys.KEY_A, 60)

# travessar fins al llac
run(20, Keys.KEY_DOWN)
run(30, Keys.KEY_RIGHT)
run(40, Keys.KEY_DOWN)
shot("08_travessant")
run(70, Keys.KEY_DOWN)
run(10)
press(Keys.KEY_X, 20)
press(Keys.KEY_A, 60)
shot("09_llac")

# de nit
press(Keys.KEY_Y, 20)
run(95, Keys.KEY_UP)
run(20, Keys.KEY_LEFT)
run(30)
shot("10_nit")
press(Keys.KEY_X, 20)
press(Keys.KEY_A, 90)
shot("11_album_ple")
talk_until_closed(3)
touch(80, 80)
shot("12_foto_ampliada")
