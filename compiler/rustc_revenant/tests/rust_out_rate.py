#!/usr/bin/env python3
"""Per-function Rust compile-rate harness for the Revenant rustc frontend.

Picks N random functions (seed S) from a parity PE, emits Rust source per
function with the copied revenant-decompile binary, compiles each emitted
file with the stage-1 rustc as a lib crate, and records pass/fail plus the
first error per function.

The full `--lang rust --emit source` pipeline currently crashes IR-side in
`revenant-lift-structs` (DIBuilder CU assertion), so each function goes
through `--emit ir-raw` and then the stage-1 frontend flag directly:
the measured artifact (emitted Rust compiled by stage-1 rustc) is identical.

Usage:
    python rust_out_rate.py --pe <exe> --n 200 --seed 211009 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]


DEFAULT_DECOMPILE = (
    REPO / "llvm-project" / "build-rv" / "tools" / "revenant-decompile"
    / "revenant-decompile.exe"
)
DEFAULT_RUSTC = (
    REPO / "rust" / "build" / "host" / "stage1-rustc" / "x86_64-pc-windows-msvc"
    / "release" / "rustc-main.exe"
)
DEFAULT_SYSROOT = REPO / "rust" / "build" / "host" / "stage1"
DEFAULT_LIBDB = REPO / "target" / "fidelity-tools" / "libdb.json"


def clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = ";".join(
        p for p in env.get("PATH", "").split(";") if "strawberry" not in p.lower()
    )
    return env


def list_functions(
    decompile: Path, pe: Path, libdb: Path, env: dict[str, str]
) -> list[str]:
    out = subprocess.run(
        [str(decompile), "--libdb", str(libdb), str(pe), "--list"],
        capture_output=True, text=True, env=env, check=False,
    )
    if out.returncode != 0:
        raise SystemExit(f"--list failed: {out.stderr.strip()[:300]}")
    vas = [l.split("\t")[0] for l in out.stdout.splitlines() if l.startswith("0x")]
    if not vas:
        raise SystemExit("--list returned no functions")
    return vas


def sanitize(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not s or s[0].isdigit():
        s = "_" + s
    return s


def first_errors(text: str, limit: int = 3) -> list[str]:
    errs = []
    for line in text.splitlines():
        if "error" in line.lower():
            e = re.sub(r"^.*?error(\[[A-Z0-9]+\])?:\s*", "", line).strip()[:140]
            if e:
                errs.append(e)
        if len(errs) >= limit:
            break
    return errs


def one(va: str, args: argparse.Namespace, env: dict[str, str]) -> dict:
    outdir = Path(args.out)
    base = outdir / f"f{va}"
    ll = base.with_suffix(".ll")
    rs = base.with_suffix(".rs")
    rec: dict = {"va": va, "emit_ok": False, "compile_ok": False, "errors": []}

    emit = subprocess.run(
        [str(args.decompile), "--libdb", str(args.libdb), str(args.pe_copy),
         "--emit", "ir-raw", "--func", va, "-o", str(base)],
        capture_output=True, text=True, env=env, check=False,
    )
    raw_ll = base.with_name(base.name + ".ir-raw.ll")
    if emit.returncode != 0 or not raw_ll.is_file():
        rec["errors"] = first_errors(emit.stderr, 1) or ["emit failed"]
        return rec
    shutil.move(str(raw_ll), str(ll))
    for junk in (base.with_name(base.name + ".asm.txt"),
                 base.with_name(base.name + ".manifest.txt")):
        junk.unlink(missing_ok=True)

    src = subprocess.run(
        [str(args.rustc), "--sysroot", str(args.sysroot),
         f"-Zrevenant-decompile={ll}", "-"],
        input="", capture_output=True, text=True, env=env, check=False,
    )
    if src.returncode != 0 or not src.stdout.strip():
        rec["errors"] = first_errors(src.stderr, 1) or ["frontend emit failed"]
        return rec
    rec["emit_ok"] = True
    rs.write_text(src.stdout, encoding="utf-8")

    crate_name = "rv_" + sanitize(va)
    comp = subprocess.run(
        [str(args.rustc), "--sysroot", str(args.sysroot), "--crate-type", "lib",
         "--edition=2021", "--crate-name", crate_name, "--emit=metadata",
         "-o", str(base.with_suffix(".rmeta")), str(rs)],
        capture_output=True, text=True, env=env, check=False,
    )
    rec["compile_ok"] = comp.returncode == 0
    if comp.returncode != 0:
        rec["errors"] = first_errors(comp.stderr)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pe", required=True, type=Path)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=211009)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--decompile", type=Path, default=DEFAULT_DECOMPILE)
    ap.add_argument("--rustc", type=Path, default=DEFAULT_RUSTC)
    ap.add_argument("--sysroot", type=Path, default=DEFAULT_SYSROOT)
    ap.add_argument("--libdb", type=Path, default=DEFAULT_LIBDB)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--min-rate", type=float, default=0.99)
    args = ap.parse_args()

    if not args.decompile.is_file():
        ap.error(f"decompiler not found: {args.decompile}")
    if not args.rustc.is_file():
        ap.error(f"stage-1 rustc not found: {args.rustc}")
    if not args.libdb.is_file():
        ap.error(f"static-library database not found: {args.libdb}")
    if not args.pe.is_file():
        ap.error(f"PE not found: {args.pe}")

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    scratch = outdir / "work"
    scratch.mkdir(exist_ok=True)
    tools = scratch / "tools"
    tools.mkdir(exist_ok=True)
    for executable in (args.decompile, args.rustc):
        shutil.copy2(executable, tools / executable.name)
        for dll in executable.parent.glob("*.dll"):
            shutil.copy2(dll, tools / dll.name)
    args.decompile = tools / args.decompile.name
    args.rustc = tools / args.rustc.name
    args.pe_copy = scratch / (args.pe.stem + "-copy" + args.pe.suffix)
    shutil.copyfile(args.pe, args.pe_copy)
    args.out = scratch

    env = clean_env()
    vas = list_functions(args.decompile, args.pe_copy, args.libdb, env)
    rng = random.Random(args.seed)
    sample = rng.sample(vas, min(args.n, len(vas)))
    (scratch / "sample.txt").write_text("\n".join(sample) + "\n", encoding="utf-8")

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        recs = list(ex.map(lambda va: one(va, args, env), sample))

    ok = sum(1 for r in recs if r["compile_ok"])
    total = len(recs)
    emit_ok = sum(1 for r in recs if r["emit_ok"])
    clusters = Counter(
        e for r in recs if not r["compile_ok"] for e in r["errors"][:1]
    )

    report = {
        "pe": str(args.pe),
        "n": total,
        "seed": args.seed,
        "min_rate": args.min_rate,
        "emit_ok": emit_ok,
        "compile_ok": ok,
        "rate": ok / total if total else 0.0,
        "clusters": clusters.most_common(15),
        "failures": [r for r in recs if not r["compile_ok"]],
    }
    (outdir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"{ok}/{total} compile ({100.0 * ok / total:.1f}%), emit {emit_ok}/{total}")
    for err, count in clusters.most_common(15):
        print(f"  {count:4d}x  {err}")
    print(f"report: {outdir / 'report.json'}")
    return 0 if total and ok / total >= args.min_rate else 1


if __name__ == "__main__":
    raise SystemExit(main())
