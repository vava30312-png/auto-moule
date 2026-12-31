#!/bin/bash
# Lance toute la suite en lots indépendants et parallèles (12 processus au plus). Code de sortie non nul au premier lot en échec.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
LOGS=$(mktemp -d)
M=tests/test_molds.py
run() { name=$1; shift; "$PY" -m pytest --tb=short "$@" >"$LOGS/$name.log" 2>&1; echo $? >"$LOGS/$name.code"; }
run noyau tests/test_core.py &
run etancheite $M -k "printable" &
run rigide $M -k "not printable and not savings and not exactly_the_void and not fill_neck and not pull_apart and not without_support and not extreme" &
run silicone $M -k "savings or exactly_the_void or fill_neck or pull_apart or without_support" &
run extremes $M -k "extreme" &
run critique tests/test_critique.py &
run reste tests/test_loader.py tests/test_analysis.py &
run langues tests/test_i18n.py &
run plots tests/test_studs.py -k "hold" &
run decoupe tests/test_studs.py -k "not hold" &
run souples tests/test_soft_molds.py &
run site tests/test_site.py tests/test_session.py &
wait
status=0
for code in "$LOGS"/*.code; do
  name=$(basename "$code" .code)
  if [ "$(cat "$code")" != 0 ]; then status=1; grep -vE "^\.|^$" "$LOGS/$name.log" | cut -c1-300 | tail -${TAIL:-45}; fi
  echo "[$name] $(grep -E "passed|failed|error" "$LOGS/$name.log" | tail -1)"
done
rm -rf "$LOGS"
exit $status
