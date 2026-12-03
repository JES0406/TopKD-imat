"""Build the review dashboard page from the slides build.

Usage: python3 -I slides/tools/dashboard/build_page.py <version>
  <version>: a short label for this build; use the short commit hash (e.g. 70573e9).
Reads artifacts/slides-build/ (run slides/tools/build.sh first) and writes artifacts/dashboard/:
index.html, thumbs/<version>/<id>.png, big/<version>/<id>.png and borrador-<version>.pdf,
plus files.json (the paths to publish next to index.html).
"""

import datetime
import json
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
BUILD = ROOT / "artifacts/slides-build"
OUT = ROOT / "artifacts/dashboard"
HERE = pathlib.Path(__file__).resolve().parent

# Spoken-time estimate per slide (seconds), for the 7-minute talk. Realistic pace for dense
# technical slides: ~30 s for a short text slide, 45-50 s with a table or figure to read out,
# ~60 s when a formula or diagram must be walked through. Title/closing slides: 10 s each.
# A new content slide needs an entry here, or it counts as 0 s.
SECS = {
    "ahumada-01-motivacion": 30,
    "ahumada-02-resumen": 45,
    "ahumada-03-nube": 35,
    "ahumada-04-vr": 60,
    "ahumada-05-persistencia": 45,
    "ahumada-06-mst": 60,
    "ahumada-07-pi": 45,
    "mario-08-datos": 35,
    "mario-09-estudiante": 50,
    "marcos-10-kd": 30,
    "marcos-11-topkd": 50,
    "marcos-12-ripsnet": 40,
    "marcos-13-diferenciable": 60,
    "marcos-14-permutacion": 45,
    "marcos-15-matched": 60,
    "escobar-16-diseno": 45,
    "escobar-16b-protocolo": 35,
    "escobar-17-grafico": 50,
    "pedro-18-pi": 45,
    "pedro-19-clases": 50,
    "pedro-20-dimension": 40,
    "pedro-21-sin-etiquetas": 50,
    "pedro-22-conclusiones": 40,
}
MONTHS = "ene feb mar abr may jun jul ago sep oct nov dic".split()


def section(sid: str) -> str:
    if sid.startswith("comun-portada"):
        return "portada"
    if sid.startswith("comun-despedida"):
        return "despedida"
    if sid.startswith("q-"):
        return "anexo"
    return "contenido"


def main() -> None:
    version = sys.argv[1]
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / f"thumbs/{version}").mkdir(parents=True)
    (OUT / f"big/{version}").mkdir(parents=True)
    manifest = json.loads((BUILD / "manifest.json").read_text())
    slides, files = [], []
    for s in manifest:
        page, sid = s["page"], s["id"]
        for kind, src in (("thumbs", "png"), ("big", "png_big")):
            shutil.copy(BUILD / f"{src}/{page:02d}.png", OUT / f"{kind}/{version}/{sid}.png")
            files.append(f"{kind}/{version}/{sid}.png")
        sec = s.get("parte") or section(sid)
        slides.append(
            {
                "id": sid,
                "owner": s["owner"],
                "title": s["title"],
                "page": page,
                "section": sec,
                "secs": SECS.get(sid, 10 if sec in ("portada", "despedida") else 0),
                "thumb": f"thumbs/{version}/{sid}.png",
                "thumb_big": f"big/{version}/{sid}.png",
            }
        )
    pdf = f"borrador-{version}.pdf"
    shutil.copy(BUILD / "slides.pdf", OUT / pdf)
    files.append(pdf)
    today = datetime.date.today()
    deck = {
        "version": version,
        "commit": version,
        "date": f"{today.day} {MONTHS[today.month - 1]} {today.year}",
        "pdf": pdf,
        "slides": slides,
    }
    payload = json.dumps(deck, ensure_ascii=False).replace("<", "\\u003c")
    (OUT / "index.html").write_text(
        (HERE / "template.html").read_text().replace("__DECK_JSON__", payload)
    )
    (OUT / "files.json").write_text(json.dumps(files, indent=0))
    missing = [s["id"] for s in slides if s["section"] == "contenido" and not s["secs"]]
    print(f"{len(slides)} slides · {len(files)} files · out: {OUT}")
    if missing:
        print("WARNING: no time estimate in SECS for:", ", ".join(missing))


if __name__ == "__main__":
    main()
