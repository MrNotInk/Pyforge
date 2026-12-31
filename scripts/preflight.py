#!/usr/bin/env python3
"""Preflight check — copy this file into any Python tool you ship.

Run it before building/installing:

    python preflight.py            # from the tool's project root

It catches the two failures that bite uv/system-Python mixes hardest:

1. Toolchain mismatch — headers/libpython/compiler flags must belong to
   the interpreter that will run (or embed) the code, never to whatever
   `python3-config` happens to be first on PATH.
2. Broken build backends — an isolated build can float `setuptools>=61`
   to a version incompatible with a brand-new Python (the classic
   `_distutils_hack` / `distutils.compat.py39` explosion on 3.14).
   Prefer hatchling/flit-core, and pin build deps in bounds.

Exit code 0 = safe to build. Warnings are non-fatal; errors are not.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent if Path(__file__).parent.name == "scripts" else Path.cwd()
errors: list[str] = []
warnings: list[str] = []


def ok(msg: str) -> None:
    print(f"  ✓ {msg}")


def warn(msg: str) -> None:
    warnings.append(msg)
    print(f"  ⚠ {msg}")


def fail(msg: str) -> None:
    errors.append(msg)
    print(f"  ✗ {msg}")


def check_interpreter() -> None:
    print("\ninterpreter")
    print(f"  python      : {sys.version.split()[0]}")
    print(f"  executable  : {sys.executable}")
    print(f"  prefix      : {sys.prefix}")
    if sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        ok("running inside a virtualenv (good isolation)")
        venv_bin = Path(sys.prefix) / "bin"
        if Path(sys.executable).resolve().parent != venv_bin.resolve() and sys.platform != "win32":
            warn(f"sys.executable is not in the venv bin dir ({venv_bin}) — check your PATH")
    else:
        warn("not in a virtualenv — system/other Pythons on PATH can leak in; "
             "prefer `uv venv` + `uv pip install` or `uv run`")
    # .python-version pin (uv reads this) vs running interpreter
    pin = ROOT / ".python-version"
    if pin.is_file():
        want = pin.read_text().strip()
        running = f"{sys.version_info.major}.{sys.version_info.minor}"
        if want.startswith(running):
            ok(f".python-version pins {want} and matches the running interpreter")
        else:
            warn(f".python-version pins {want} but interpreter is {running} — "
                 "use `uv python pin` / the pinned interpreter for this tool")


def check_toolchain() -> None:
    print("\ntoolchain (headers / libpython / compiler)")
    include = Path(sysconfig.get_config_var("INCLUDEPY") or sysconfig.get_paths()["include"])
    if (include / "Python.h").is_file():
        ok(f"Python.h for the running interpreter: {include}")
    else:
        fail(f"Python.h NOT found in {include} — this Python has no dev headers; "
             "compiled tools cannot build against it")
    libdir = Path(sysconfig.get_config_var("LIBDIR") or "")
    ldlib = sysconfig.get_config_var("LDLIBRARY") or ""
    if ldlib and (libdir / ldlib).exists():
        ok(f"libpython for this interpreter: {ldlib} in {libdir}")
    else:
        warn(f"shared libpython {ldlib or '?'} not found in {libdir} "
             "(static build? embed linking needs the dev package)")
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if cc:
        ok(f"C compiler: {cc}")
    else:
        warn("no gcc/clang/cc found — needed only for compiled tools (Cython/Nuitka/JIT)")

    # The trap that broke onefile: PATH python3-config != running interpreter
    pc = shutil.which("python3-config") or shutil.which("python-config")
    if pc:
        import re

        ver = "?"
        # `--extension-suffix` (e.g. .cpython-313-x86_64-linux-gnu.so) is the
        # reliable probe; older python3-config has no --version at all.
        proc = subprocess.run([pc, "--extension-suffix"], capture_output=True, text=True)
        m = re.search(r"cpython-(\d)(\d+)", proc.stdout or "")
        if m:
            ver = f"{m.group(1)}.{m.group(2)}"
        else:
            proc = subprocess.run([pc, "--version"], capture_output=True, text=True)
            m = re.search(r"Python\s+(\d+\.\d+)", (proc.stdout or "") + (proc.stderr or ""))
            if m:
                ver = m.group(1)
        want = f"{sys.version_info.major}.{sys.version_info.minor}"
        if ver == want:
            ok(f"PATH python3-config matches ({pc}, Python {ver})")
        else:
            warn(f"PATH python3-config is Python {ver} but interpreter is {want} ({pc}) — "
                 "your tool must derive flags from sysconfig of the running "
                 "interpreter, NEVER from PATH python3-config")
    else:
        ok("no python3-config on PATH (fine — sysconfig is the reliable source)")


def check_build_backend() -> None:
    print("\nbuild backend (pyproject.toml)")
    proj = ROOT / "pyproject.toml"
    backend = ""
    requires: list[str] = []
    if proj.is_file():
        try:
            data = tomllib.loads(proj.read_text(encoding="utf-8"))
            bs = data.get("build-system", {})
            backend = bs.get("build-backend", "")
            requires = bs.get("requires", [])
        except Exception as exc:  # noqa: BLE001
            fail(f"pyproject.toml does not parse: {exc}")
            return
    else:
        warn("no pyproject.toml — legacy setup.py builds float with whatever ambient tools exist")
        return

    if "setuptools" in backend:
        warn("setuptools backend: its distutils hack breaks regularly on brand-new "
             "Pythons (see the 3.14 failure). Prefer hatchling/flit-core for new tools, "
             "or pin setuptools to a range you have TESTED on this Python.")
        # Simulate the actual failure mode in a clean subprocess
        code = "import distutils.core; print('distutils ok')"
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        if proc.returncode != 0:
            fail("importing distutils fails in this env (broken _distutils_hack) — "
                 "setuptools builds will explode; upgrade/pin setuptools or switch backend")
        else:
            ok("distutils import works in this environment (still verify in an isolated build)")
    elif "hatchling" in backend or "flit" in backend:
        ok(f"pure-Python backend ({backend}) — no distutils exposure, good on new Pythons")
    elif backend:
        ok(f"backend: {backend}")
    else:
        warn("no build-backend declared — builds will use legacy defaults; declare one explicitly")

    for req in requires:
        if ">=" in req and "<" not in req and "~" not in req and "==" not in req:
            warn(f"build dep floats unbounded: {req!r} — pin it with an upper bound "
                 "after testing (e.g. 'hatchling>=1.25,<2') or commit a lockfile; "
                 "unbounded build deps are how a working tool breaks a year later")


def check_locking() -> None:
    print("\nreproducibility")
    if (ROOT / "uv.lock").is_file():
        ok("uv.lock present — installs can be reproduced with `uv pip install --frozen` / CI locks")
    elif (ROOT / "requirements.txt").is_file() or (ROOT / "poetry.lock").is_file():
        ok("a lock/requirements file is present")
    else:
        warn("no lockfile (uv.lock / requirements.txt) — every install re-resolves "
             "to the newest versions; commit one so 'works on my machine' stays true")


def main() -> int:
    print(f"preflight: {ROOT}")
    check_interpreter()
    check_toolchain()
    check_build_backend()
    check_locking()
    print()
    for w in warnings:
        print(f"⚠ {w}")
    for e in errors:
        print(f"✗ {e}")
    if errors:
        print("\nNOT SAFE TO BUILD — fix the ✗ items above.")
        return 1
    print("\n✓ safe to build (warnings above are worth fixing soon).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
