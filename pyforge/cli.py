"""PyForge command-line interface.

    pyforge compile app.py                 plain binary  -> ./dist/app
    pyforge compile app.py --onefile       standalone    -> ./dist/app
    pyforge compile lib.py --mode module   extension     -> ./dist/lib.so
    pyforge run script.py                  run with @jit enabled
    pyforge bench                          CPython vs JIT vs binary (+Nuitka)
    pyforge doctor                         environment check
    pyforge init myapp                     scaffold a project
    pyforge clean                          remove build artefacts
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from . import __version__, ui
from .compiler import BuildConfig, BuildError, build


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-q", "--quiet", action="store_true", help="less output")


def _cmd_build_project(args: argparse.Namespace) -> int:
    """`pyforge build <dir>`: build the project described by its pyproject.toml."""
    from .project import build_project, load_project

    root = Path(args.input)
    mode = "onefile" if (args.onefile or args.standalone) else "binary"
    out = Path(args.output) if args.output else None

    def log(message: str) -> None:
        if not args.quiet:
            ui.step(message)

    if not args.quiet:
        ui.banner()
    try:
        kind = load_project(root).kind
        if not args.quiet:
            ui.info(f"project: {root.resolve()}  ·  "
                    + ("tool → executables" if kind == "tool" else "library → .so wheel"))
        with ui.spinner(f"Building {root.name or root.resolve().name} …") if not args.quiet else _nullcontext():
            outputs = build_project(root, out_dir=out, mode=mode, aggressive=not args.no_type
                                    and not args.safe_types, safe_types=args.safe_types,
                                    keep_build=args.keep_build, log=log)
    except BuildError as exc:
        ui.error(str(exc))
        return 1
    if not args.quiet:
        ui.show_table("PyForge project build complete", ["", ""],
                      [[str(i + 1), str(path.resolve())] for i, path in enumerate(outputs)])
        if kind == "library":
            ui.panel("Install it",
                     f"  pip install {outputs[0].resolve()}\n"
                     "  # or: python3 -m pip install --force-reinstall <wheel>")
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    entry = Path(args.input)
    if entry.is_dir():
        return _cmd_build_project(args)
    if not args.quiet:
        ui.banner()
    if args.onefile:
        args.mode = "onefile"
    if args.standalone:
        args.mode = "onefile"
    cfg = BuildConfig(
        entry=entry,
        output=Path(args.output) if args.output else None,
        mode=args.mode,
        backend=args.backend,
        aggressive_types=not args.no_type and not args.safe_types,
        safe_types=args.safe_types,
        boundscheck=args.safe,
        follow_imports=not args.no_follow_imports,
        lto=args.lto,
        fastmath=args.fastmath,
        native=args.native,
        strip=args.strip,
        data_files=args.data or [],
        keep_build=args.keep_build,
    )
    def log(message: str) -> None:
        if not args.quiet:
            ui.step(message)

    mode_label = {"binary": "plain binary (links system libpython)",
                  "onefile": "standalone onefile (bundled runtime)",
                  "module": "CPython extension module"}[cfg.mode]
    if not args.quiet:
        ui.info(f"mode: {mode_label}  ·  backend: {cfg.backend}  ·  "
                f"types: {'off' if args.no_type else 'safe (annotations only)' if args.safe_types else 'auto-inferred'}")
    try:
        with ui.spinner(f"Compiling {entry.name} …") if not args.quiet else _nullcontext():
            result = build(cfg, log=log)
    except BuildError as exc:
        ui.error(str(exc))
        return 1

    if args.report:
        report_path = Path(args.report) if args.report != "pyforge-report.json" else Path("pyforge-report.json")
        report_path.write_text(json.dumps(result.report, indent=2), encoding="utf-8")
        if not args.quiet:
            ui.success(f"Report written to {report_path}")

    if not args.quiet:
        ui.show_table("PyForge build complete", ["", ""], [
            ["mode", result.mode],
            ["backend", cfg.backend],
            ["output", str(result.output.resolve())],
            ["size", ui.human_size(result.size_bytes)],
            ["build time", f"{result.build_seconds:.1f}s"],
            ["modules compiled", ", ".join(result.report.get("modules", [])) or "(entry only)"],
            ["typed functions", str(result.report.get("typed_functions", "—"))],
            ["typed locals", str(result.report.get("typed_locals", "—"))],
            ["constants folded", str(result.report.get("constants_folded", "—"))],
        ])
        display_out = result.output
        try:
            display_out = Path(os.path.relpath(result.output.resolve()))
        except Exception:
            pass
        if args.verbose and result.pyx_preview:
            ui.syntax_preview(result.pyx_preview)
        if result.mode == "module":
            mod = result.output.resolve()
            ui.panel("Run it",
                     f"  python3 -c \"import sys; sys.path.insert(0, '{mod.parent}'); "
                     f"import {mod.name.split('.')[0]}; print({mod.name.split('.')[0]})\"\n"
                     "  # or copy the .so next to your code and import normally")
        elif result.mode == "onefile":
            ui.panel("Run it (standalone, no Python install needed)",
                     f"  ./{display_out} [args...]\n"
                     "  # first run unpacks the payload to $TMPDIR/pyforge-onefile, then it's instant")
        else:
            ui.panel("Run it",
                     f"  ./{display_out} [args...]\n"
                     "  # plain binary: needs the system libpython (same machine/Python build)")
    return 0


class _nullcontext:
    def __enter__(self): return None
    def __exit__(self, *a): return False


def _cmd_run(args: argparse.Namespace) -> int:
    script = Path(args.script)
    if not script.is_file():
        ui.error(f"script not found: {script}")
        return 1
    if not args.quiet:
        ui.banner()
        ui.step(f"Running {script} with JIT enabled (set PYFORGE_JIT_VERBOSE=1 for compile logs)")
    env = dict(os.environ)
    package_parent = str(Path(__file__).resolve().parent.parent)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = package_parent + (os.pathsep + existing if existing else "")
    env.setdefault("PYFORGE_JIT_VERBOSE", "1" if args.verbose else "0")
    proc = subprocess.run([sys.executable, str(script.resolve()), *args.rest], env=env)
    return proc.returncode


def _cmd_bench(args: argparse.Namespace) -> int:
    from .bench import benchmark, speedup

    if not args.quiet:
        ui.banner()
    only = [s.strip() for s in args.only.split(",")] if args.only else None
    try:
        rows = benchmark(only=only, runs=args.runs, skip_binary=args.skip_binary,
                         use_nuitka=args.nuitka,
                         log=(lambda m: None if args.quiet else ui.step(m)))
    except Exception as exc:
        ui.error(f"benchmark failed: {exc}")
        return 1

    table_rows = []
    for row in rows:
        base = row["cpython"]
        def fmt(key):
            val = row.get(key)
            if val is None:
                return "—"
            sp = speedup(base, val)
            bar = "█" * max(1, min(24, int(sp * 4))) if sp else ""
            return f"{val:.3f}s ({sp:.2f}× {bar})" if sp else f"{val:.3f}s"
        table_rows.append([
            row["workload"],
            f"{base:.3f}s (1.00×)",
            fmt("jit_cython"),
            fmt("binary"),
            fmt("nuitka") if args.nuitka else "—",
        ])
    ui.show_table("Benchmarks — median time, speedup vs CPython",
                  ["workload", "CPython", "JIT / typed Cython ext", "PyForge binary", "Nuitka (--nuitka)"],
                  table_rows)
    ui.info("Note: subprocess rows (CPython/binary) include interpreter/binary startup; "
            "the extension row is in-process. I/O- and library-bound code speeds up far less — profile first.")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        ui.success(f"JSON results written to {args.json}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    if not args.quiet:
        ui.banner()
    rows = []
    ok_all = True

    def check(name, ok, detail, required=True):
        nonlocal ok_all
        if required and not ok:
            ok_all = False
        rows.append([name, "✓" if ok else ("✗" if required else "⚠"), detail])

    py_ok = sys.version_info >= (3, 9)
    check("Python", py_ok, f"{sys.version.split()[0]} at {sys.executable}")
    include = Path(sysconfig.get_paths()["include"])
    check("Python.h", (include / "Python.h").is_file(), str(include))
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    check("C compiler (gcc/clang)", bool(cc), cc or "NOT FOUND — install gcc/clang")
    cython_exe = shutil.which("cython")
    try:
        import Cython
        cython_ver = Cython.__version__
    except Exception:
        cython_ver = ""
    cython_major = int(cython_ver.split(".")[0]) if cython_ver[:1].isdigit() else 0
    check("Cython >= 3", cython_major >= 3 or (not cython_ver and bool(cython_exe)),
          f"v{cython_ver}" if cython_ver else (cython_exe or "NOT FOUND — pip install 'Cython>=3'"))
    # libpython embed-linkability of the *running* interpreter (sysconfig),
    # not whatever python3-config happens to be first on PATH.
    ldlib = sysconfig.get_config_var("LDLIBRARY") or ""
    libdir = Path(sysconfig.get_config_var("LIBDIR") or "")
    embed_ok = bool(ldlib) and (libdir / ldlib).exists()
    check("libpython (embed link)", embed_ok,
          f"{ldlib} in {libdir}" if ldlib else "unknown")
    check("Rich (fancy UI)", importlib.util.find_spec("rich") is not None,
          "installed" if importlib.util.find_spec("rich") else "missing — UI falls back to plain", required=False)
    check("Nuitka (optional backend)", importlib.util.find_spec("nuitka") is not None,
          "installed" if importlib.util.find_spec("nuitka") else "not installed — pip install nuitka (only for --backend nuitka)", required=False)
    exe = shutil.which("python3-config") or shutil.which("python-config")
    pc_detail = "not found — fine, PyForge uses sysconfig of the running interpreter"
    if exe:
        proc = subprocess.run([exe, "--version"], capture_output=True, text=True)
        pc_ver = (proc.stdout or proc.stderr).strip().split()[-1] if (proc.stdout or proc.stderr).strip() else ""
        want = f"{sys.version_info.major}.{sys.version_info.minor}"
        if pc_ver == want:
            pc_detail = f"{exe} (Python {pc_ver}, matches running interpreter)"
        elif pc_ver:
            pc_detail = (f"{exe} (Python {pc_ver}, running interpreter is {want} — "
                         "mismatch ignored, sysconfig is used instead)")
        else:
            pc_detail = exe
    check("python3-config (optional)", True, pc_detail, required=False)

    ui.show_table("PyForge doctor", ["check", "status", "detail"], rows)
    if ok_all:
        ui.success("All required checks passed — you're ready to compile.")
        return 0
    ui.error("Some required checks failed — see above.")
    return 1


_MAIN_TEMPLATE = '''#!/usr/bin/env python3
"""{name} — scaffolded by PyForge. Compile me:

    pyforge compile main.py              # plain binary -> ./dist/main
    pyforge compile main.py --onefile    # standalone    -> ./dist/main
    pyforge run main.py                  # run now, with @jit
"""
import argparse

try:
    from pyforge import jit
except ImportError:  # compiled binary without pyforge installed: pure-Python fallback
    def jit(func=None, **_kw):
        return func if func is not None else (lambda f: f)


@jit
def fib(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def main():
    parser = argparse.ArgumentParser(description="{name}")
    parser.add_argument("-n", type=int, default=40, help="fibonacci number to compute")
    args = parser.parse_args()
    print(f"fib({{args.n}}) = {{fib(args.n)}}")


if __name__ == "__main__":
    main()
'''

_README_TEMPLATE = """# {name}

Scaffolded by `pyforge init`.

## Run / compile

```bash
python3 main.py            # plain CPython
pyforge run main.py        # with @jit compiled hot functions
pyforge compile main.py    # -> ./dist/main   (plain binary)
pyforge compile main.py --onefile   # -> ./dist/main (standalone single file)
pyforge bench              # compare CPython vs compiled speed
```

The `@jit` function above is automatically typed (Cython `cpdef int fib(int)`)
and compiled to native code on first call; the AOT compiler does the same
whole-program transformation ahead of time.
"""


def _cmd_init(args: argparse.Namespace) -> int:
    dest = Path(args.name)
    if dest.exists() and any(dest.iterdir()) and not args.force:
        ui.error(f"{dest} already exists and is not empty (use --force to overwrite)")
        return 1
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "main.py").write_text(_MAIN_TEMPLATE.format(name=dest.name), encoding="utf-8")
    (dest / "README.md").write_text(_README_TEMPLATE.format(name=dest.name), encoding="utf-8")
    (dest / ".gitignore").write_text("build/\ndist/\n__pycache__/\n*.so\n*.c\n", encoding="utf-8")
    if not args.quiet:
        ui.banner()
        ui.success(f"Project scaffolded in {dest}/")
        ui.panel("Next steps",
                 f"  cd {dest}\n  pyforge run main.py -n 40\n"
                 "  pyforge compile main.py --onefile\n  ./dist/main -n 50")
    return 0


def _cmd_clean(args: argparse.Namespace) -> int:
    root = Path(args.path or ".").resolve()
    removed = []
    for target in (root / "build", root / ".pyforge-cache"):
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
            removed.append(str(target))
    for pycache in root.rglob("__pycache__"):
        shutil.rmtree(pycache, ignore_errors=True)
        removed.append(str(pycache))
    if args.cache:
        from .compiler import clear_build_cache
        from .jit import cache_dir, clear_cache
        clear_cache()
        removed.append(str(cache_dir()))
        removed.extend(clear_build_cache())
    if not args.quiet:
        if removed:
            for item in removed:
                ui.success(f"removed {item}")
        else:
            ui.info("nothing to clean")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyforge",
        description="PyForge — JIT + Typed Cython + Nuitka-style AOT compiler for Python.",
        epilog="examples:\n"
               "  pyforge build .                        # project: tools -> executables, libraries -> .so wheel\n"
               "  pyforge compile app.py                 # plain binary -> ./dist/app\n"
               "  pyforge compile app.py --onefile       # standalone single file\n"
               "  pyforge compile lib.py --mode module   # .so extension\n"
               "  pyforge bench --only fib,mandelbrot\n"
               "  pyforge doctor",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"PyForge {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_compile = sub.add_parser("compile", aliases=["build"],
                               help="compile a program (file) or a whole project (directory)")
    p_compile.add_argument("input", nargs="?", default=".",
                           help="entry .py file, or a project directory (default: .)")
    p_compile.add_argument("-o", "--output", help="output path (default: ./dist/<name>)")
    p_compile.add_argument("--mode", choices=["binary", "onefile", "module"], default="binary",
                           help="binary = plain executable (default); module = .so extension")
    p_compile.add_argument("--onefile", action="store_true",
                           help="standalone single file (binary + bundled libpython/stdlib)")
    p_compile.add_argument("--standalone", action="store_true", help="alias for --onefile")
    p_compile.add_argument("--backend", choices=["cython", "nuitka"], default="cython",
                           help="cython = built-in PyForge engine (default); nuitka = delegate (experimental)")
    p_compile.add_argument("--no-type", action="store_true", help="plain Cython, no auto-typing")
    p_compile.add_argument("--safe-types", action="store_true",
                           help="only type what you annotated (no inference from literals)")
    p_compile.add_argument("--safe", action="store_true", help="keep bounds/wraparound checks (safer, slower)")
    p_compile.add_argument("--no-follow-imports", action="store_true", help="compile entry module only")
    p_compile.add_argument("--lto", action="store_true", help="link-time optimization (-flto)")
    p_compile.add_argument("--fastmath", action="store_true", help="compile with -ffast-math")
    p_compile.add_argument("--native", action="store_true", help="compile with -march=native (not portable)")
    p_compile.add_argument("--strip", action="store_true", help="strip the output binary")
    p_compile.add_argument("--data", action="append", metavar="SRC[:DEST]",
                           help="extra file to bundle (onefile mode); repeatable")
    p_compile.add_argument("--keep-build", action="store_true", help="keep intermediate build/ files (.pyx/.c/.o)")
    p_compile.add_argument("--report", nargs="?", const="pyforge-report.json",
                           help="write a JSON build report (default: pyforge-report.json)")
    p_compile.add_argument("-v", "--verbose", action="store_true", help="show generated .pyx preview")
    _add_common(p_compile)
    p_compile.set_defaults(func=_cmd_compile)

    p_run = sub.add_parser("run", help="run a script with @jit enabled")
    p_run.add_argument("script")
    p_run.add_argument("rest", nargs=argparse.REMAINDER)
    p_run.add_argument("-v", "--verbose", action="store_true")
    _add_common(p_run)
    p_run.set_defaults(func=_cmd_run)

    p_bench = sub.add_parser("bench", help="benchmark CPython vs JIT vs binary")
    p_bench.add_argument("--only", help="comma-separated workloads: fib,primes,mandelbrot,wordcount")
    p_bench.add_argument("--runs", type=int, default=3, help="repetitions per measurement (default 3)")
    p_bench.add_argument("--skip-binary", action="store_true", help="skip the AOT binary measurement")
    p_bench.add_argument("--nuitka", action="store_true", help="also compile & time with real Nuitka if installed")
    p_bench.add_argument("--json", help="write results JSON to this path")
    _add_common(p_bench)
    p_bench.set_defaults(func=_cmd_bench)

    p_doctor = sub.add_parser("doctor", help="check toolchain (gcc, Cython, libpython...)")
    _add_common(p_doctor)
    p_doctor.set_defaults(func=_cmd_doctor)

    p_init = sub.add_parser("init", help="scaffold a new PyForge project")
    p_init.add_argument("name")
    p_init.add_argument("--force", action="store_true")
    _add_common(p_init)
    p_init.set_defaults(func=_cmd_init)

    p_clean = sub.add_parser("clean", help="remove build artefacts")
    p_clean.add_argument("path", nargs="?", default=".")
    p_clean.add_argument("--cache", action="store_true", help="also clear the JIT and build caches (~/.cache/pyforge)")
    _add_common(p_clean)
    p_clean.set_defaults(func=_cmd_clean)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except KeyboardInterrupt:
        ui.warn("interrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
