#!/bin/bash
# Recette de la roue WebAssembly voisine : manifold3d 4.0.0 (licence Apache 2.0) pour Pyodide 0.29.
# Inutile pour publier le site : la roue est fournie. À relancer seulement pour changer de version.
# Demande Python 3.13 (celui de Pyodide 0.29) et environ 2 Go de disque.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${1:?Usage : vendor/manifold3d/build.sh DOSSIER_DE_TRAVAIL}
mkdir -p "$WORK" && cd "$WORK"
python3.13 -m venv venv && . venv/bin/activate
pip install pyodide-build==0.39.4 pyodide-cli==0.5.0
pyodide xbuildenv install 0.29.5
git clone --depth 1 https://github.com/emscripten-core/emsdk.git
./emsdk/emsdk install 4.0.9 && ./emsdk/emsdk activate 4.0.9 && . ./emsdk/emsdk_env.sh
curl -LO https://files.pythonhosted.org/packages/0c/be/f2f46848bc490adc1823d843152bcc5a4f0fda78a329f68163cb9df89e53/manifold3d-4.0.0.tar.gz
echo "376129bc33ab3dcbde27ab01b123981765014c1a6681f5a1f5975b308a168ecc  manifold3d-4.0.0.tar.gz" | shasum -a 256 -c
tar xf manifold3d-4.0.0.tar.gz && cd manifold3d-4.0.0
patch -p1 < "$HERE/pyodide.patch"
pyodide build . -o ../dist
