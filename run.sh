#!/bin/bash
# Construit le site et l'ouvre sur cet ordinateur : http://127.0.0.1:8000 (PORT=... pour changer).
set -e
cd "$(dirname "$0")"
PORT=${PORT:-8000}
python3 scripts/build.py --url "http://127.0.0.1:$PORT/"
echo "Ouvrez http://127.0.0.1:$PORT (Ctrl-C pour arrêter)"
exec python3 -m http.server "$PORT" --bind 127.0.0.1 --directory site
