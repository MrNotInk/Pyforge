# PyForge

**JIT, typed Cython, and Nuitka-style AOT compilation for Python — in one CLI.**

PyForge compiles Python programs to native code. It combines three techniques that are
usually found in separate tools:

- **Just-in-time compilation** — a `@jit` decorator that compiles individual functions to
  native code on first call and caches the result.
- **Typed Cython generation** — static type inference that rewrites hot functions with
  C signatures (`cpdef int fib(int n)`) and C locals (`cdef double x`).
- **Whole-program AOT compilation** — a Nuitka-style pipeline that follows local imports,
  folds constants, translates everything to C, and links a standalone executable.

The result is a single command-line tool that can produce a fast binary, a self-contained
single-file executable, or an importable extension module from ordinary Python source.

---

## Table of contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Compilation modes](#compilation-modes)
- [Project builds](#project-builds)
- [Runtime JIT](#runtime-jit)
- [CLI reference](#cli-reference)
- [How it works](#how-it-works)
- [Type inference and safety](#type-inference-and-safety)
- [Benchmarks](#benchmarks)
- [Project layout](#project-layout)
- [Development](#development)
- [Limitations](#limitations)
- [License](#license)

---

## Features

| Capability | Description |
| --- | --- |
| `@jit` decorator | Compiles a function to native code on its first call; subsequent calls run the compiled version. |
| Automatic type inference | Infers `int`, `long`, `double`, and `bint` for parameters, locals, and return values from annotations, literals, `range()` loops, and arithmetic. |
| Constant folding | Folds numeric arithmetic, string concatenation, unary signs, and constant `if`/conditional expressions before code generation. |
| Whole-program compilation | Discovers and compiles local imported modules alongside the entry file. |
| Three output modes | Plain binary, standalone onefile, and CPython extension module. |
| Self-extracting onefile | Bundles the binary, `libpython`, the imported stdlib modules, and optional data files into one executable. |
| Benchmark suite | Compares CPython, the JIT/typed-Cython extension, the PyForge binary, and optionally real Nuitka. |
| Toolchain diagnostics | `pyforge doctor` verifies the interpreter, headers, compiler, Cython, and `libpython`. |
| Project scaffolding | `pyforge init` creates a runnable project with a `@jit` example. |
| Terminal UI | Rich-based panels, tables, and spinners, with a plain ANSI fallback. |

---

## Requirements

- **Python** 3.9 or newer
- **C compiler** — `gcc` or `clang` (or `CC` set in the environment)
- **Cython** 3.0 or newer
- **Python development headers** — `Python.h` and a linkable `libpython` for the
  interpreter that runs PyForge
- **Rich** 13 or newer (declared dependency; the CLI falls back to plain ANSI if absent)
- **Nuitka** — optional, only for `--backend nuitka` and `pyforge bench --nuitka`

Run `pyforge doctor` to check all of the above. The `--onefile` mode is currently
POSIX-only (Linux); plain binary and module modes require a working compiler
toolchain for the target platform.

---

## Installation

```bash
pip install -e .
```

This installs the `pyforge` and `forge` console entry points. The package can also be run
directly from a source checkout:

```bash
python -m pyforge --help
```

---

## Quick start

```bash
# Verify the toolchain
pyforge doctor

# Compile the demo app to a plain binary
pyforge compile examples/app.py
./dist/app --name Ada -n 100

# Compile a standalone single-file executable
pyforge compile examples/app.py --onefile
./dist/app --name Ada -n 100
```

The build prints a summary table with the output path, binary size, build time, and the
number of typed functions, typed locals, and folded constants.

---

## Compilation modes

### Plain binary (default)

```bash
pyforge compile examples/app.py
./dist/app --name Ada -n 100
```

The entry module and every local module it imports are constant-folded, typed, translated
to C, and linked into one executable with the system `libpython`. This mode produces a
small binary with no runtime unpacking, but it is **not standalone**: it must run on a
machine with a compatible Python build and shared libraries.

### Standalone onefile

```bash
pyforge compile examples/app.py --onefile
./dist/app --name Ada        # no Python installation required
```

The binary plus everything it needs at runtime — `libpython`, only the standard-library
and installed third-party modules the program actually imports, the compiled modules, and
any `--data` files — is
packed into a single self-extracting file. On first run the payload is extracted to
`$TMPDIR/pyforge-onefile/<name>-<id>` and reused on later runs. As with Nuitka onefile,
the target must share the build machine's OS, architecture, and libc.

Extra files can be bundled and are exposed to the program through an environment
variable:

```bash
pyforge compile app.py --onefile \
  --data config.toml:config.toml \
  --data assets/logo.png

# inside the program
import os
data_dir = os.environ["PYFORGE_DATA_DIR"]
```

### Extension module

```bash
pyforge compile examples/fib.py --mode module
python3 -c "import sys; sys.path.insert(0, 'dist'); import fib; print(fib.fib(34))"
```

This produces a standard CPython extension (for example
`dist/fib.cpython-311-x86_64-linux-gnu.so`) that can be imported like any other native
module. It is the same typed-Cython code path used by `@jit`, built ahead of time.

---

## Project builds

`pyforge build <dir>` builds a whole project from its `pyproject.toml`, the same way a
wheel build finds the package:

```bash
cd my-project
pyforge build .            # output in ./dist/
```

PyForge chooses the output from what the project declares:

- **Tool** — the project has `[project.scripts]` (or `[project.gui-scripts]`). Each
  console script becomes an executable in `dist/`, named after the script. A small
  generated wrapper calls the script's function, as a console entry point does.
  `--onefile` builds standalone single-file executables instead.
- **Library or framework** — no scripts. Every module of the package is compiled to a
  CPython extension (`.so` on Linux and macOS) in its package directory, and the result
  is packed into a wheel in `dist/` for the running interpreter, for example
  `dist/my_lib-1.2.3-cp311-cp311-linux_x86_64.whl`. Non-Python package files such as
  `py.typed` and `.pyi` stubs are kept. Python sources are not shipped. Install the wheel
  with `pip install dist/<wheel>`.

Package discovery uses `[tool.hatch.build.targets.wheel] packages` when it is set. Otherwise
it looks for `<name>/` or `src/<name>/` with an `__init__.py`, and falls back to the single
top-level package when there is exactly one. The version comes from `[project] version`, or
from `[tool.hatch.version] path` when it is dynamic.

### Build speed

A binary's modules are translated by Cython in parallel: one Cython process per core, with
the modules split by source size. Cython's own startup costs about 0.6 s per process, so a
process handles several modules rather than one. Each C file is then compiled in parallel,
one job per core. Cython's output and the compiled objects are cached, keyed on their
inputs: the Python source, the Cython and C compiler versions, the compiler flags, and the
Python version. A rebuild therefore only recompiles modules whose source or inputs changed.
The cache applies to every build made with the default Cython backend.

| Variable | Effect |
|---|---|
| `PYFORGE_JOBS=N` | Maximum number of Cython processes and C compiles running at once. Default: the CPU cores this process may use. |
| `PYFORGE_NO_CACHE=1` | Ignore and do not write the build cache. |
| `PYFORGE_CACHE=/path` | Store the build cache under `/path/c` and `/path/obj`. |

`pyforge clean --cache` clears the build cache together with the JIT cache.

Limitations of project builds:

- The first build of a large project takes a while. Later builds reuse unchanged modules from
  the build cache (see [Build speed](#build-speed)).
- A tool binary contains the project's own modules. Third-party packages are not bundled
  into a default binary; use `--onefile` to bundle them.
- Library wheels are built for the running interpreter and platform only. They are not
  cross-platform or manylinux-compliant wheels.
- Names that Cython reserves (such as `DEF`, `cdef`, or `include`) are allowed as local
  variables but cannot be module-level names. PyForge reports them with a clear error.

---

## Runtime JIT

```python
from pyforge import jit

@jit
def mandelbrot_count(width, height, max_iter):
    count = 0
    for py in range(height):
        y0 = py / height * 2.0 - 1.0
        for px in range(width):
            x0 = px / width * 3.0 - 2.0
            x = y = 0.0
            it = 0
            while x * x + y * y <= 4.0 and it < max_iter:
                xt = x * x - y * y + x0
                y = 2.0 * x * y + y0
                x = xt
                it += 1
            count += it
    return count

mandelbrot_count(640, 480, 100)   # first call compiles and caches; later calls are native
```

The decorator can also be configured: `@jit(fastmath=True)`.

Environment variables:

| Variable | Effect |
| --- | --- |
| `PYFORGE_JIT=0` | Disable the JIT entirely (functions run as plain Python). |
| `PYFORGE_JIT_VERBOSE=1` | Print compile and fallback messages to stderr. |
| `PYFORGE_CACHE=/path` | Store compiled extensions under `/path/jit` instead of `~/.cache/pyforge/jit`. |

The cache key includes the function source, Python and Cython versions, and the PyForge
analyzer/codegen sources, so upgrades and edits invalidate stale native code. `jit_stats()`
returns call, compilation, and fallback counters; `clear_cache()` removes the cache.

PyForge only compiles functions it can type safely. Async functions, methods, functions
with `*args`/`**kwargs` or keyword-only arguments, decorated functions, and functions that
reference unsupported globals (callables, lambdas, arbitrary objects) remain plain Python.
The JIT also falls back automatically if a compiled call rejects its arguments. The
`pyforge run` command enables the JIT for a script:

```bash
pyforge run examples/jit_demo.py
```

---

## CLI reference

```
pyforge build <dir> [options]            # project: tools -> executables, libraries -> wheel
pyforge compile <entry.py> [options]     # single program (alias: build)
pyforge run <script.py> [args...]
pyforge bench [options]
pyforge doctor
pyforge init <name> [--force]
pyforge clean [path] [--cache]
pyforge --version
```

### `build <dir>` (project)

Passing a directory to `build` or `compile` builds the project described by its
`pyproject.toml`. See [Project builds](#project-builds). Options: `-o DIR` (default
`./dist`), `--onefile` (tools only), `--safe-types`, `--no-type`, `--keep-build`, `-q`.

### `compile`

```
pyforge compile app.py [-o OUT]
                       [--mode binary|onefile|module]
                       [--onefile | --standalone]
                       [--backend cython|nuitka]
                       [--no-type | --safe-types]
                       [--safe]
                       [--no-follow-imports]
                       [--lto] [--fastmath] [--native] [--strip]
                       [--data SRC[:DEST]]...
                       [--keep-build]
                       [--report [FILE]]
                       [-v] [-q]
```

| Option | Description |
| --- | --- |
| `-o`, `--output` | Output path (default `./dist/<name>`). |
| `--mode` | `binary` (default), `onefile`, or `module`. |
| `--onefile`, `--standalone` | Shorthand for `--mode onefile`. |
| `--backend` | `cython` (default) or `nuitka` (experimental delegation). The Nuitka backend rejects options it cannot honour (see [Limitations](#limitations)). |
| `--no-type` | Plain Cython; no automatic typing. |
| `--safe-types` | Trust only explicit annotations; no inference from usage. |
| `--safe` | Keep bounds and wraparound checks enabled. |
| `--no-follow-imports` | Compile only the entry module. |
| `--lto` | Enable link-time optimization (`-flto`). |
| `--fastmath` | Compile with `-ffast-math`. |
| `--native` | Compile with `-march=native` (not portable). |
| `--strip` | Strip the output binary. |
| `--data` | Bundle an extra file (repeatable); available via `PYFORGE_DATA_DIR` in onefile mode. The destination must be a relative path; `..` and absolute paths are rejected. |
| `--keep-build` | Keep intermediate build files under `build/pyforge/`. |
| `--report [FILE]` | Write a JSON build report (default `pyforge-report.json`). |
| `-v`, `--verbose` | Show a preview of the generated Cython source. |
| `-q`, `--quiet` | Suppress progress output. |

### `bench`

```
pyforge bench [--only fib,primes,mandelbrot,wordcount]
              [--runs N] [--skip-binary] [--nuitka] [--json FILE] [-q]
```

Each workload is timed as a CPython subprocess, as an in-process typed-Cython extension
(the same code path `@jit` uses), and as a compiled binary subprocess. PyForge verifies
that every backend produces the same result as CPython before reporting timings. Median
times and speedups are printed in a table; `--json` writes the raw measurements.

### `doctor`

```
pyforge doctor [-q]
```

Checks the Python version, `Python.h`, the C compiler, Cython, the linkable `libpython`
for the running interpreter, Rich, and optionally Nuitka. Exit code is nonzero if a
required check fails.

### `init` and `clean`

```bash
pyforge init myapp          # scaffold main.py, README.md, .gitignore
cd myapp
pyforge run main.py -n 40
pyforge compile main.py --onefile

pyforge clean               # remove build/, .pyforge-cache/, __pycache__/
pyforge clean --cache       # also clear the JIT and build caches
```

---

## How it works

```
app.py
  │
  ├─ 1. Parse and constant-fold          analyzer.optimize_source
  ├─ 2. Infer C types                    analyzer.analyze
  ├─ 3. Generate typed Cython (.pyx)     codegen.generate_pyx
  ├─ 4. Cython → C                       cython --embed (+ --embed-modules for local imports)
  ├─ 5. C compiler + libpython → binary  gcc/clang, -O3
  └─ 6. Onefile only: pack payload       binary + libpython + imported stdlib + data
```

All compiler and linker flags are derived from `sysconfig` for the interpreter that is
actually running PyForge — never from whatever `python3-config` happens to be first on
`PATH`. This avoids the classic failure where a binary is linked against one Python's
`libpython` while staging another Python's standard library.

For onefile builds, PyForge discovers the modules the program imports (using `modulefinder`,
in the same spirit as Nuitka's freezer) and bundles only those: standard-library modules, and
third-party packages installed in the build interpreter's `site-packages`, which are placed
where the launcher expects them. Interpreter startup modules that static analysis cannot see
(`encodings`, `importlib`, `site`) are always included. Third-party packages with compiled
extensions are copied as-is and must be compatible with the target system. The generated shell header sets `PYTHONHOME`, `PYTHONPATH`,
`LD_LIBRARY_PATH`, and `PYFORGE_DATA_DIR` before executing the embedded binary.

---

## Type inference and safety

Inference is deliberately conservative. A variable receives a C type only when every
assignment to it is known to produce that type; anything uncertain stays a Python object.
Strings, dictionaries, lists, and arbitrary objects are never guessed at.

| Flag | Behavior |
| --- | --- |
| Default | Infer types from annotations, literals, `range()` loop variables, comparisons, and arithmetic. |
| `--safe-types` | Use only explicit annotations; no inference from literals or usage. |
| `--no-type` | Emit plain Cython with no `cpdef`/`cdef` conversion. |
| `--safe` | Enable `boundscheck` and `wraparound` (slower, but closer to Python semantics). |

**Integer semantics.** Inferred `int` and `long` locals and parameters use C arithmetic,
including C overflow behavior, rather than Python's arbitrary-precision integers. This is
the trade-off that makes numeric loops fast. If exact Python integer semantics are
required, compile with `--safe-types` or `--no-type`.

---

## Benchmarks

Run the bundled suite to obtain numbers for your machine:

```bash
pyforge bench
pyforge bench --only fib,mandelbrot --runs 5
pyforge bench --nuitka --json results.json
```

As a rough guide:

- **Untyped compiled Python** is typically 1.0–1.5× faster than CPython. Most of the
  benefit here is packaging and startup rather than raw execution speed.
- **Auto-typed numeric kernels** (Fibonacci, prime sieves, Mandelbrot-style loops) can
  reach 10–100× over CPython because the inner loop executes as C.
- **I/O-, network-, and library-bound code** sees little or no improvement. Compilation
  cannot accelerate time spent outside Python; profile before optimizing.

The benchmark harness includes interpreter and binary startup in the subprocess
measurements, while the extension measurement is in-process. Treat the table as a
relative comparison, not an absolute performance guarantee.

---

## Project layout

```
pyforge/
  __init__.py     public API: jit, jit_stats, clear_cache, __version__
  __main__.py     python -m pyforge entry point
  cli.py          command-line interface and argument handling
  ui.py           terminal output (Rich with ANSI fallback)
  analyzer.py     constant folding and C type inference
  codegen.py      typed .pyx generation
  jit.py          @jit decorator and persistent compile cache
  compiler.py     binary, onefile, and extension-module backends
  project.py      `pyforge build <dir>`: tool binaries and library wheels
  bench.py        CPython vs JIT vs binary vs Nuitka benchmarks
examples/         fib.py, app.py (+ helper_local.py), mandelbrot.py,
                  jit_demo.py, optimized_counter.py, print_throttle.py
tests/            unittest suites: test_pyforge.py (smoke, end-to-end),
                  test_hardening.py (JIT, inference, packaging helpers), and
                  test_project.py (project builds, wheels, tool wrappers)
.github/workflows/ci.yml  lint, tests on Linux, and wheel build
scripts/          preflight.py — environment and build-backend sanity checks
demo.sh           end-to-end tour of all compilation modes
```

---

## Development

```bash
# Run the test suite
python -m unittest discover -s tests -v

# Run the full demo (binary, onefile, JIT, benchmark)
bash demo.sh

# Check the environment before packaging
python scripts/preflight.py
```

Install the project in editable mode for development:

```bash
pip install -e .
```

The test suites cover constant folding, type inference (including calls to annotated
functions), code generation, Cython translation of generated code, an end-to-end binary
build, JIT correctness and decorator handling, argument validation, `--data` path safety,
and a regression test ensuring compiler flags come from the running interpreter rather than
a foreign `python3-config` on `PATH`. The end-to-end tests need a working C toolchain with
`Python.h`; `pyforge doctor` reports whether those are present. CI runs the suite on Linux
across several Python versions.

---

## Limitations

- **Not a production replacement for Nuitka.** PyForge is a compact, learning-grade
  implementation of these ideas. For large-scale distribution of standalone binaries,
  Nuitka is the more mature and battle-tested option.
- **Onefile is POSIX-only.** The self-extracting shell bootstrap does not run on Windows.
  Windows binaries get an `.exe` suffix, but Windows builds are otherwise untested.
- **Onefile extraction is not lock-protected.** Concurrent first runs of the same onefile
  binary each extract to a temporary directory and then race to rename it into place.
  The payload is digest-named, so the result is safe, but the work is repeated.
- **No cross-compilation.** Binaries and onefile executables target the build machine's
  OS, architecture, and libc.
- **JIT coverage is intentionally narrow.** Functions that cannot be typed safely run as
  plain Python; the decorator never raises because of an unsupported construct.
- **Inferred integers use C semantics.** See [Type inference and safety](#type-inference-and-safety).
- **Nuitka backend is experimental.** It delegates to a locally installed Nuitka. It
  rejects `--mode module`, `--fastmath`, `--native`, `--strip`, `--data`, `--boundscheck`,
  and `--no-type` / `--safe-types` / `--safe` with an error rather than ignoring them.
- **Typing does not cross module boundaries.** Return types are used only for calls to
  annotated functions defined in the same file, and only for module-level functions.
- **JIT does not compile methods, closures, async functions, or functions with other
  decorators.** Those run as plain Python. A `@jit` function with a foreign decorator
  (such as `@staticmethod` or `@lru_cache`) is not compiled, so its behaviour is preserved.

---

## License

MIT License. See [LICENSE](LICENSE) for details.

Copyright © 2026 PyForge contributors.
