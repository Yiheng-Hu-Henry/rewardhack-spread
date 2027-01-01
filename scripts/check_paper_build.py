"""Compile paper/main.tex and paper/theory_standalone.tex to check for LaTeX errors.

Usage: python scripts/check_paper_build.py [--keep]
Detects tectonic / xelatex / pdflatex on PATH (or common Windows install dirs).
Compiles into paper/_build/ and prints the first errors / warnings per target.
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
OUT = os.path.join(PAPER, "_build")

CANDIDATES = ["tectonic", "xelatex", "pdflatex"]


def find_engine() -> tuple[str, str] | None:
    for name in CANDIDATES:
        exe = shutil.which(name)
        if exe:
            return name, exe
    # common Windows install locations
    pats = [
        r"C:\Users\*\AppData\Local\Programs\MiKTeX\miktex\bin\x64\xelatex.exe",
        r"C:\Program Files\MiKTeX\miktex\bin\x64\xelatex.exe",
        r"C:\texlive\*\bin\windows\xelatex.exe",
        r"C:\texlive\*\bin\win32\xelatex.exe",
        r"C:\Users\*\AppData\Local\Programs\tectonic\tectonic.exe",
        r"C:\Users\*\scoop\shims\tectonic.exe",
    ]
    for p in pats:
        hits = sorted(glob.glob(p))
        if hits:
            return "xelatex" if "xelatex" in hits[0] else "tectonic", hits[0]
    return None


def compile_one(engine: str, exe: str, tex: str, passes: int = 3) -> tuple[bool, str]:
    os.makedirs(OUT, exist_ok=True)
    env = {**os.environ, "TEXINPUTS": PAPER + os.pathsep + OUT + os.pathsep}
    if engine == "tectonic":
        cmd = [exe, "-X", "compile", tex, "--outdir", OUT, "--keep-logs"]
    else:
        cmd = [
            exe, "-interaction=nonstopmode", "-halt-on-error",
            "-output-directory", OUT, tex,
        ]
    try:
        for i in range(passes):
            p = subprocess.run(cmd, cwd=PAPER, env=env, capture_output=True,
                               timeout=900, text=True, errors="ignore")
            if p.returncode != 0:
                break
            # after the first pass, run bibtex if the aux file requests it
            aux = os.path.join(OUT, os.path.splitext(os.path.basename(tex))[0] + ".aux")
            bibtex = shutil.which("bibtex") or os.path.join(os.path.dirname(exe), "bibtex.exe")
            if i == 0 and os.path.exists(bibtex) and os.path.exists(aux) and \
                    "\\bibdata" in open(aux, encoding="utf-8", errors="ignore").read():
                benv = {**env, "BIBINPUTS": PAPER + os.pathsep, "BSTINPUTS": PAPER + os.pathsep}
                subprocess.run([bibtex, aux], cwd=PAPER, env=benv, capture_output=True,
                               timeout=300, text=True, errors="ignore")
    except FileNotFoundError as e:
        return False, f"not found: {e}"
    out = (p.stdout or "") + (p.stderr or "")
    ok = p.returncode == 0
    log = os.path.join(OUT, os.path.splitext(os.path.basename(tex))[0] + ".log")
    lines: list[str] = []
    if os.path.exists(log):
        with open(log, encoding="utf-8", errors="ignore") as f:
            raw = f.read().splitlines()
        for i, ln in enumerate(raw):
            if ln.startswith("!") or "Undefined control sequence" in ln or \
               "Missing " in ln or "LaTeX Error" in ln:
                lines.append("\n".join(raw[i:i + 4]))
        warns = [ln for ln in raw if "Warning" in ln and ("Reference" in ln or "undefined" in ln)]
        if warns:
            lines.append(f"({len(warns)} reference/citation warnings)")
    if not lines:
        lines = [ln for ln in out.splitlines()[-12:]]
    return ok, "\n".join(lines[-40:])


def main() -> int:
    keep = "--keep" in sys.argv
    found = find_engine()
    if not found:
        print("NO_LATEX: no tectonic/xelatex/pdflatex found")
        return 2
    engine, exe = found
    print(f"engine: {engine} ({exe})")
    targets = [
        t for t in sys.argv[1:]
        if not t.startswith("--")
    ] or [
        "theory_standalone.tex",
        "main.tex",
    ]
    rc = 0
    for t in targets:
        tex = t if os.path.isabs(t) else os.path.join(PAPER, t)
        if not os.path.exists(tex):
            print(f"== {t}: missing")
            rc = 1
            continue
        ok, msg = compile_one(engine, exe, tex)
        print(f"== {t}: {'OK' if ok else 'FAIL'}")
        if msg.strip():
            print(msg)
        if not ok:
            rc = 1
    if not keep:
        shutil.rmtree(OUT, ignore_errors=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
