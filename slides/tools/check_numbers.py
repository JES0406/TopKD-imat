"""Check that every decimal number and percentage on the slides comes from the report.

Usage: python3 -I slides/tools/check_numbers.py [<slides_dir> <report.typ> <allowlist.txt>]
Defaults: slides/, report/memoria/main.typ, slides/tools/allowlist.txt (paths from the repo root).
Exit 1 and list `file:line number` for each number missing from report and allowlist.
Allowlist format: one number per line, `85,83  # source`.
"""

import pathlib
import re
import sys

DEC = re.compile(r"(?<![\w.,])(\d{1,3}(?:\.\d{3})+|\d+),(\d+)")  # 85,30 · 855.770,5
PCT = re.compile(r"(?<![\w.,])(\d+(?:,\d+)?)\s*(?:~|\\,| | )?\s*\\?%")


def norm(text: str) -> str:
    return text.replace("~", " ").replace(" ", " ").replace(" ", " ")


CODE_ARG = re.compile(r"[:(,]\s*$")  # `width: 90%`, `lighten(90%)`: layout, not data


def numbers(text: str, skip_code_args: bool = False) -> set[str]:
    text = norm(text)
    found = {m.group(0) for m in DEC.finditer(text)}
    for m in PCT.finditer(text):
        if skip_code_args and CODE_ARG.search(text[: m.start()]):
            continue
        found.add(m.group(1))
    return found


def main() -> int:
    root = pathlib.Path(__file__).resolve().parents[2]
    args = sys.argv[1:4] or [
        root / "slides",
        root / "report/memoria/main.typ",
        root / "slides/tools/allowlist.txt",
    ]
    slides_dir, report, allow = map(pathlib.Path, args)
    known = numbers(report.read_text())
    known |= set(re.findall(r"\d+(?:,\d+)?", norm(report.read_text())))
    if allow.exists():
        for line in allow.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                known.add(line)
    bad = []
    for f in sorted(p for p in slides_dir.rglob("*.typ") if "tools" not in p.parts):
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if line.lstrip().startswith("//"):
                continue
            for n in sorted(numbers(line, skip_code_args=True)):
                if n not in known:
                    bad.append(f"{f}:{i} {n}")
    for b in bad:
        print(b)
    print(f"checked · {len(bad)} unknown numbers")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
