#!/bin/sh
# Compila 20dies.nds amb BlocksDS dins de Docker. Ús: ./build.sh [clean]
set -e
cd "$(dirname "$0")"
IMG=${BLOCKSDS_IMAGE:-mirror.gcr.io/skylyrac/blocksds:slim-latest}
python3 tools/gen_assets.py
docker run --rm -v "$PWD":/work -w /work "$IMG" make -j4 "$@"
