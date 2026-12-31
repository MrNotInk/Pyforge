"""PyForge benchmark: CPython vs JIT/typed-Cython extension vs AOT binary.

Each workload is a small self-contained script defining `workload()`.
We time: (1) CPython subprocess, (2) compiled extension module in-process
(the same code path the JIT decorator uses), (3) the compiled binary
subprocess.  If Nuitka is installed and `--nuitka` is passed, (4) Nuitka too.
"""
from __future__ import annotations

import importlib.util
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .compiler import BuildConfig, build

WORKLOADS: dict[str, str] = {
    "fib": '''
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

def workload():
    total = 0
    for _ in range(3):
        total += fib(30)
    return total

if __name__ == "__main__":
    print(workload())
''',
    "primes": '''
def count_primes(limit):
    sieve = bytearray(b"\\x01") * (limit + 1)
    sieve[0:2] = b"\\x00\\x00"
    i = 2
    while i * i <= limit:
        if sieve[i]:
            step = i
            start = i * i
            sieve[start:limit + 1:step] = b"\\x00" * ((limit - start) // step + 1)
        i += 1
    return sum(sieve)

def workload():
    return count_primes(1500000)

if __name__ == "__main__":
    print(workload())
''',
    "mandelbrot": '''
def mandel_count(width, height, max_iter):
    count = 0
    for py in range(height):
        y0 = py / height * 2.0 - 1.0
        for px in range(width):
            x0 = px / width * 3.0 - 2.0
            x = 0.0
            y = 0.0
            it = 0
            while x * x + y * y <= 4.0 and it < max_iter:
                xt = x * x - y * y + x0
                y = 2.0 * x * y + y0
                x = xt
                it += 1
            count += it
    return count

def workload():
    return mandel_count(420, 320, 80)

if __name__ == "__main__":
    print(workload())
''',
    "wordcount": '''
def count_words(text):
    counts = {}
    for word in text.split():
        counts[word] = counts.get(word, 0) + 1
    return len(counts)

def workload():
    text = ("the quick brown fox jumps over the lazy dog " * 6000)
    return count_words(text)

if __name__ == "__main__":
    print(workload())
''',
}


def _time_callable(fn, runs: int) -> float:
    times = []
    for _ in range(runs):
        started = time.perf_counter()
        fn()
        times.append(time.perf_counter() - started)
    return statistics.median(times)


def _time_subprocess(cmd: list[str], runs: int) -> tuple[float, str]:
    times, output = [], ""
    for _ in range(runs):
        started = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        times.append(time.perf_counter() - started)
        output = proc.stdout.strip()
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip()[-800:])
    return statistics.median(times), output


def _load_extension(so_path: Path, stem: str):
    # PyInit_<stem> must match file stem (e.g. fib_bench.so -> PyInit_fib_bench)
    file_stem = so_path.name.split(".")[0]
    spec = importlib.util.spec_from_file_location(file_stem, so_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def benchmark(only: list[str] | None = None, runs: int = 3, skip_binary: bool = False,
              use_nuitka: bool = False, log=lambda m: None) -> list[dict]:
    names = [n for n in WORKLOADS if only is None or n in only]
    if not names:
        raise ValueError(f"no workloads matched {only}; choices: {', '.join(WORKLOADS)}")
    has_nuitka = importlib.util.find_spec("nuitka") is not None
    results: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="pyforge-bench-") as tmp:
        tmp_path = Path(tmp)
        for name in names:
            log(f"Benchmarking '{name}' …")
            script = tmp_path / f"{name}_bench.py"
            script.write_text(WORKLOADS[name], encoding="utf-8")
            row: dict = {"workload": name}

            # CPython
            t_py, expected = _time_subprocess([sys.executable, str(script)], runs)
            row["cpython"] = t_py
            log(f"  CPython: {t_py:.3f}s (result {expected})")

            # Typed-Cython extension (= what @jit produces)
            so_out = tmp_path / f"{name}_bench.so"
            build(BuildConfig(entry=script, output=so_out, mode="module",
                              work_dir=tmp_path / f"build-{name}-mod", keep_build=True),
                  log=lambda _m: None)
            ext = _load_extension(so_out, name)
            got = str(ext.workload())
            if got != expected:
                raise RuntimeError(f"{name}: extension result {got} != CPython {expected}")
            t_ext = _time_callable(ext.workload, runs)
            row["jit_cython"] = t_ext
            log(f"  JIT/typed-Cython extension: {t_ext:.3f}s")

            # AOT binary
            if not skip_binary:
                bin_out = tmp_path / f"{name}_bin"
                r = build(BuildConfig(entry=script, output=bin_out, mode="binary",
                                      work_dir=tmp_path / f"build-{name}-bin", keep_build=True),
                          log=lambda _m: None)
                t_bin, got_bin = _time_subprocess([str(bin_out)], runs)
                if got_bin != expected:
                    raise RuntimeError(f"{name}: binary result {got_bin} != CPython {expected}")
                row["binary"] = t_bin
                row["binary_size_mb"] = round(r.size_bytes / 1e6, 2)
                log(f"  PyForge binary: {t_bin:.3f}s")

            # optional Nuitka
            if use_nuitka:
                if not has_nuitka:
                    row["nuitka"] = None
                    log("  Nuitka: not installed (pip install nuitka) — skipped")
                else:
                    nout = tmp_path / f"{name}_nuitka_bin"
                    build(BuildConfig(entry=script, output=nout, mode="binary",
                                      backend="nuitka",
                                      work_dir=tmp_path / f"build-{name}-nuitka", keep_build=True),
                          log=lambda _m: None)
                    t_nk, got_nk = _time_subprocess([str(nout)], runs)
                    if got_nk != expected:
                        raise RuntimeError(f"{name}: Nuitka result {got_nk} != CPython {expected}")
                    row["nuitka"] = t_nk
                    log(f"  Nuitka: {t_nk:.3f}s")
            results.append(row)
    return results


def speedup(base: float, other: float | None) -> float | None:
    if not other:
        return None
    return base / other
