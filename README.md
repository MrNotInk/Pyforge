# 🔥 PyForge

```
 ██████╗ ██╗   ██╗███████╗ ██████╗ ██████╗  ██████╗ ███████╗
 ██╔══██╗╚██╗ ██╔╝██╔════╝██╔═══██╝ ██╔══██╗██╔════╝ ██╔════╝
 ██████╔╝ ╚████╔╝ ███████╗██║     ██████╔╝██║  ███╗█████╗
 ██╔═══╝   ╚██╔╝  ╚════██║██║     ██╔══██╗██║   ██║██╔══╝
 ██║        ██║   ███████║╚██████╗██║  ██║╚██████╔╝███████╗
 ╚═╝        ╚═╝   ╚══════╝ ╚═════╝╚═╝  ╚═╝ ╚═════╝ ╚══════╝
```

### JIT × Typed Cython × Nuitka-style AOT — one fancy compiler, in pure Python

PyForge smashes three ideas together into a single Python CLI:

| Idea | Where it lives in PyForge |
|---|---|
| **JIT** | `@jit` decorator — compiles a function to native code on first call, caches the `.so`, then runs at C speed (`pyforge/jit.py`) |
| **Typed Cython** | Static type inference → generated `.pyx` with `cpdef int f(int n)`, `cdef double x` locals, `boundscheck=False, cdivision=True` (`pyforge/analyzer.py`, `pyforge/codegen.py`) |
| **Nuitka-style AOT** | Whole-program compile: constant folding optimizer, `--follow-imports`, Cython `--embed` + `--embed-modules`, standalone packaging (`pyforge/compiler.py`) |

```bash
pip install -e .            # or: pip install Cython rich  +  run `python -m pyforge`
pyforge doctor              # check gcc / Cython / libpython
pyforge compile app.py      # plain binary   -> ./dist/app
pyforge compile app.py --onefile   # standalone -> ./dist/app  (no Python needed)
pyforge bench               # CPython vs JIT extension vs binary (+ real Nuitka with --nuitka)
```

---

## ⚡ Modes

### 1. Plain binary (default)
```bash
pyforge compile examples/app.py
./dist/app --name Ada -n 100
```
Your program — **plus every local module it imports** — is constant-folded,
auto-typed, translated to C by Cython, and linked into one executable with
`gcc`. It links the system `libpython`, so it runs on machines with the same
Python build. Fast, small (~400 KB + libpython), zero runtime unpacking.

### 2. Standalone onefile (`--onefile`)
```bash
pyforge compile examples/app.py --onefile
./dist/app --name Ada        # anywhere, no Python install needed
```
Everything the binary needs at runtime — `libpython`, **only the stdlib
modules your program actually imports** (found with `modulefinder`, like
Nuitka's freezer), your compiled code, plus any `--data` files — is packed
into a single self-extracting file. First run unpacks to
`$TMPDIR/pyforge-onefile/…` (cached afterwards). Same OS/arch/libc assumed,
exactly like a Nuitka onefile.

```bash
pyforge compile app.py --onefile --data config.toml:config.toml --data assets/logo.png
# inside the app:  os.environ["PYFORGE_DATA_DIR"]  ->  extracted data/ dir
```

### 3. Extension module
```bash
pyforge compile mymath.py --mode module      # -> ./dist/mymath.cpython-313-….so
python3 -c "import mymath"                   # drop it next to your code
```

### 4. JIT in-process
```python
from pyforge import jit

@jit
def mandelbrot_count(width, height, max_iter):
    ...  # plain Python — PyForge infers the C types, compiles, caches

mandelbrot_count(640, 480, 100)   # 1st call compiles (~1s), rest are native
```
Env knobs: `PYFORGE_JIT=0` disables, `PYFORGE_JIT_VERBOSE=1` shows compile
logs, `PYFORGE_CACHE=/path` moves the cache. Anything the JIT can't handle
(callables as globals, lambdas, exotic objects) silently falls back to
plain Python.

---

## 🧬 How it works

```
app.py ──(1) constant folding──▶ optimized.py
       ──(2) type inference───▶ typed .pyx        cpdef/cdef injection
       ──(3) Cython --embed───▶ .c                + --embed-modules (local imports)
       ──(4) gcc ─────────────▶ binary            -O3, libpython, -flto/--fast-math optional
       ──(5) --onefile only───▶ payload tar.gz    binary + libpython + imported stdlib + data
```

Type inference is deliberately conservative: annotations, literals,
`range()` loop variables and simple arithmetic get C types (`int`, `long`,
`double`, `bint`); strings, dicts, lists and anything uncertain stay Python
objects. `--safe-types` trusts *only* your annotations; `--no-type` is plain
Cython; `--safe` keeps bounds-checking on.

## 🎛️ CLI reference

```
pyforge compile app.py [-o OUT] [--mode binary|onefile|module] [--onefile|--standalone]
                       [--backend cython|nuitka] [--no-type|--safe-types|--safe]
                       [--no-follow-imports] [--lto] [--fastmath] [--native] [--strip]
                       [--data SRC[:DEST]]... [--keep-build] [--report [FILE]] [-v] [-q]

pyforge run script.py [args...]     run a script with @jit enabled
pyforge bench [--only fib,primes,mandelbrot,wordcount] [--runs N] [--nuitka] [--skip-binary] [--json F]
pyforge doctor                      toolchain check (gcc, Cython, libpython, ...)
pyforge init myapp                  scaffold a project
pyforge clean [--cache]             remove build/ artefacts (+ JIT cache)
```

`--backend nuitka` delegates the AOT step to real Nuitka when installed
(experimental); the default `cython` backend is PyForge's own engine.

## 📊 What speed do you get?

Honest numbers (see `pyforge bench` on your machine):

- **Untyped** compiled Python: ~1.0–1.5× (still boxed PyObjects — this is
  mostly a *packaging* win, like Nuitka's ~1.3–3.7×)
- **Auto-typed numeric loops**: 10–100× on kernels like mandelbrot/fib —
  the loop literally becomes C
- **I/O, network, NumPy-bound code**: ~1× — compilation can't beat time
  spent outside Python. Profile first.

⚠️ **C-type caveat:** inferred `int`/`double` locals are C types with C
overflow semantics, not Python bigints. That's the Cython trade-off that
buys the speed. Use `--safe-types`/`--no-type` if you need exact Python
number semantics everywhere.

## 🧪 Try it

```bash
bash demo.sh                                    # full tour: binary, onefile, jit, bench
python3 -m unittest discover -s tests -v        # smoke tests
pyforge compile examples/app.py --onefile -v --report
```

## 📁 Layout

```
pyforge/
  cli.py        fancy CLI (Rich panels, spinners, tables)
  ui.py         terminal UI (Rich + ANSI fallback)
  analyzer.py   constant folding + type inference
  codegen.py    typed .pyx generation
  jit.py        @jit decorator + persistent compile cache
  compiler.py   binary / onefile / module backends, import following
  bench.py      CPython vs JIT vs binary (+ optional Nuitka) benchmarks
examples/       fib.py · app.py (+ helper_local.py) · mandelbrot.py · jit_demo.py
tests/          unittest smoke tests (analyzer → codegen → binary → jit)
```

Requirements: Python ≥ 3.9, a C compiler (gcc/clang/MSVC-on-Windows for
`--mode module`… POSIX for `--onefile`), Cython ≥ 3, and Python dev headers
(`Python.h`, libpython). `pyforge doctor` checks all of it.

MIT licensed. Built as a learning-grade fusion of JIT + typed Cython +
Nuitka-style whole-program compilation — for production standalone binaries
at scale, real Nuitka remains the battle-tested choice.
