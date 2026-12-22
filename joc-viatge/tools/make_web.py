#!/usr/bin/env python3
"""Prepara web/ (la versió jugable al navegador) a partir de 20dies.nds."""
import base64
import os
import shutil
import subprocess
import tarfile
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "web")
CORE = os.path.join(WEB, "core")

with open(os.path.join(ROOT, "20dies.nds"), "rb") as f:
    rom = base64.b64encode(f.read()).decode()
with open(os.path.join(WEB, "rom.js"), "w") as f:
    f.write(f'window.ROM_B64 = "{rom}";\n')

# L'emulador no es desa al repositori: es baixa de npm (cal py7zr).
if not os.path.exists(os.path.join(CORE, "desmume2015_libretro.wasm")):
    import py7zr
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["npm", "pack", "@emulatorjs/core-desmume2015@4.2.3", "--silent"], cwd=tmp, check=True)
        with tarfile.open(os.path.join(tmp, "emulatorjs-core-desmume2015-4.2.3.tgz")) as tar:
            data = tar.extractfile("package/desmume2015-wasm.data")
            with open(os.path.join(tmp, "core.7z"), "wb") as f:
                shutil.copyfileobj(data, f)
        os.makedirs(CORE, exist_ok=True)
        with py7zr.SevenZipFile(os.path.join(tmp, "core.7z")) as z:
            z.extract(CORE, ["desmume2015_libretro.js", "desmume2015_libretro.wasm"])
print("web/ preparat")
