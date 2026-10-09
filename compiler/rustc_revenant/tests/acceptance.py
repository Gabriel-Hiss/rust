#!/usr/bin/env python3
"""Run every contract .ll module through rustc's Revenant frontend."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def run_module(rustc: Path, module: Path, fixtures: Path) -> tuple[bool, bool, str]:
    relative = module.relative_to(fixtures).with_suffix("")
    crate_name = "revenant_" + re.sub(r"[^A-Za-z0-9_]", "_", "_".join(relative.parts))
    with tempfile.TemporaryDirectory(prefix="revenant-accept-") as temp_dir:
        temp = Path(temp_dir)
        source = temp / f"{crate_name}.rs"
        metadata = temp / f"lib{crate_name}.rmeta"

        decompile = subprocess.run(
            [str(rustc), f"-Zrevenant-decompile={module}", "-", "--crate-name", crate_name],
            input=b"",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if decompile.returncode != 0:
            return False, False, decompile.stderr.decode(errors="replace")
        if not decompile.stdout.strip():
            return False, False, "rustc printed no Rust source"

        source.write_bytes(decompile.stdout)
        compile_result = subprocess.run(
            [
                str(rustc),
                "--crate-type",
                "lib",
                "--edition=2024",
                "--crate-name",
                crate_name,
                "--emit=metadata",
                "-o",
                str(metadata),
                str(source),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        diagnostics = compile_result.stderr.decode(errors="replace")
        if compile_result.returncode != 0:
            diagnostics += "\n--- generated Rust ---\n" + decompile.stdout.decode(errors="replace")
        return True, compile_result.returncode == 0, diagnostics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rustc", required=True, type=Path, help="stage-1 rustc executable")
    parser.add_argument("--fixtures", required=True, type=Path, help="directory containing contract .ll modules")
    args = parser.parse_args()

    modules = sorted(args.fixtures.rglob("*.ll"))
    if not modules:
        parser.error(f"no .ll modules found in {args.fixtures}")
    if not args.rustc.is_file():
        parser.error(f"rustc executable not found: {args.rustc}")

    results: list[tuple[str, bool, bool, str]] = []
    for module in modules:
        decompiled, compiled, diagnostics = run_module(args.rustc, module, args.fixtures)
        results.append((module.relative_to(args.fixtures).as_posix(), decompiled, compiled, diagnostics))

    print(f"{'module':<24} {'decompile':<12} compile")
    print(f"{'-' * 24} {'-' * 12} {'-' * 8}")
    for name, decompiled, compiled, _ in results:
        print(f"{name:<24} {'PASS' if decompiled else 'FAIL':<12} {'PASS' if compiled else 'FAIL'}")

    failures = [(name, diagnostics) for name, dec, comp, diagnostics in results if not dec or not comp]
    for name, diagnostics in failures:
        print(f"\n[{name}]", file=sys.stderr)
        if diagnostics:
            print(diagnostics, file=sys.stderr, end="" if diagnostics.endswith("\n") else "\n")

    passed = len(results) - len(failures)
    print(f"\n{passed}/{len(results)} modules decompiled and compiled")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
