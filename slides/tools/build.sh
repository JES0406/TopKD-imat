#!/usr/bin/env bash
# Build the slides: PDF, one PNG per page (small + large) and the manifest of `diapo` slides.
# Usage (from anywhere): bash slides/tools/build.sh
# Output: artifacts/slides-build/ (gitignored)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/artifacts/slides-build"
rm -rf "$OUT"
mkdir -p "$OUT/png" "$OUT/png_big"
cd "$ROOT/slides"
typst compile --font-path fonts main.typ "$OUT/slides.pdf" 2> "$OUT/warnings.txt" || { cat "$OUT/warnings.txt"; exit 1; }
typst compile --font-path fonts --format png --ppi 60 main.typ "$OUT/png/{0p}.png" 2>/dev/null
typst compile --font-path fonts --format png --ppi 110 main.typ "$OUT/png_big/{0p}.png" 2>/dev/null
typst eval --font-path fonts --in main.typ "query(<diapo>).map(it => it.value)" > "$OUT/manifest.json"
python3 -I - "$OUT" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
m = json.loads((out / "manifest.json").read_text())
ids = [s["id"] for s in m]
dup = {i for i in ids if ids.count(i) > 1}
assert not dup, f"duplicate ids: {dup}"
print(f"slides in manifest: {len(m)} · pages: {len(list((out / 'png').glob('*.png')))}")
PY
if [ -s "$OUT/warnings.txt" ]; then echo "WARNINGS:"; cat "$OUT/warnings.txt"; fi
echo "PDF: $OUT/slides.pdf"
