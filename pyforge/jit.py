"""PyForge JIT — compile hot Python functions to native code on first call.

Usage::

    from pyforge import jit

    @jit
    def mandelbrot_count(...):
        ...pure numeric loops...

    mandelbrot_count(...)   # 1st call: analyse -> type -> compile (cached)
    mandelbrot_count(...)   # later calls: native speed

How it works: on first call the function's source is analysed, rewritten as
typed Cython (same codegen as the AOT compiler), compiled to a shared
library in `~/.cache/pyforge/jit/<hash>/`, and loaded.  The cache key is a
hash of the source + Python/Cython versions, so restarts stay fast.
If compilation is impossible (exotic globals, lambdas, ...) the decorator
transparently falls back to plain Python.
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import importlib.util
import inspect
import os
import shutil
import subprocess
import sys
import sysconfig
import textwrap
import threading
import time
from pathlib import Path

from .codegen import generate_pyx

_LOCK = threading.Lock()
_STATS = {"jit_calls": 0, "python_calls": 0, "fallbacks": 0, "compilations": 0}
_VERBOSE = bool(os.environ.get("PYFORGE_JIT_VERBOSE"))


def _log(message: str) -> None:
    if _VERBOSE:
        print(f"[pyforge-jit] {message}", file=sys.stderr)


def cache_dir() -> Path:
    override = os.environ.get("PYFORGE_CACHE")
    if override:
        return Path(override) / "jit"
    return Path.home() / ".cache" / "pyforge" / "jit"


def _is_jit_decorator(node: ast.expr) -> bool:
    """True for `@jit`, `@jit(...)`, `@pyforge.jit` and `@pyforge.jit(...)`."""
    target = node.func if isinstance(node, ast.Call) else node
    if isinstance(target, ast.Name):
        return target.id == "jit"
    if isinstance(target, ast.Attribute):
        return target.attr == "jit"
    return False


def _strip_decorators(source: str) -> str:
    """Return the function definition starting at its `def` line.

    Only `@jit` decorators are removed. Any other decorator changes what the
    callable does (e.g. `@staticmethod`, `@lru_cache`, custom wrappers), so
    compiling the bare body would silently drop that behaviour; those cases
    raise `_Unsupported` so the caller falls back to plain Python.
    """
    tree = ast.parse(textwrap.dedent(source))
    fn_node = next((n for n in tree.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if fn_node is None:
        raise _Unsupported("not a function definition")
    for dec in fn_node.decorator_list:
        if not _is_jit_decorator(dec):
            raise _Unsupported(
                f"decorator '{ast.unparse(dec)}' changes the function's behaviour; "
                "only @jit may be combined with JIT compilation")
    lines = textwrap.dedent(source).splitlines()
    # In Python 3.8+ fn_node.lineno points at the `def` line (not the decorators).
    return "\n".join(lines[fn_node.lineno - 1:])


class _Unsupported(Exception):
    pass


def _build_module_source(func, clean_source: str) -> str:
    """Wrap a function's source with the globals it needs, for compilation."""
    tree = ast.parse(clean_source)
    fn_node = next((n for n in ast.walk(tree)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if fn_node is None or isinstance(fn_node, ast.AsyncFunctionDef):
        raise _Unsupported("not a plain function def")
    if isinstance(tree.body[0], ast.AsyncFunctionDef):
        raise _Unsupported("async functions are not JIT-compiled yet")

    bound = {a.arg for a in list(fn_node.args.posonlyargs) + list(fn_node.args.args)
             + list(fn_node.args.kwonlyargs)}
    if fn_node.args.vararg:
        bound.add(fn_node.args.vararg.arg)
    if fn_node.args.kwarg:
        bound.add(fn_node.args.kwarg.arg)
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            bound.add(sub.id)

    referenced = {n.id for n in ast.walk(fn_node)
                  if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    free_names = referenced - bound - set(dir(builtins))

    header_lines = []
    module_globals = getattr(func, "__globals__", {}) or {}
    for name in sorted(free_names):
        if name not in module_globals:
            raise _Unsupported(f"unknown global '{name}'")
        value = module_globals[name]
        if inspect.ismodule(value):
            header_lines.append(f"import {value.__name__} as {name}")
        elif value is None or isinstance(value, (bool, int, float, str, bytes)):
            header_lines.append(f"{name} = {value!r}")
        elif isinstance(value, (list, tuple, set)) and all(
                isinstance(v, (bool, int, float, str, type(None))) for v in value):
            header_lines.append(f"{name} = {value!r}")
        else:
            raise _Unsupported(
                f"'{name}' is a {type(value).__name__}; JIT only supports numeric/"
                "string constants, modules and simple literal collections as globals")

    return "\n".join(header_lines) + ("\n\n" if header_lines else "") + clean_source + "\n"


def _cython_and_cc_flags(fastmath: bool) -> tuple[list[str], list[str]]:
    cflags = shlex_split_config("--cflags")
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc:
        raise _Unsupported("no C compiler found (install gcc/clang)")
    opt = ["-O3", "-fPIC"] + (["-ffast-math"] if fastmath else [])
    return [cc] + opt + cflags, cflags


def shlex_split_config(flag: str) -> list[str]:
    # Always the running interpreter's headers (see compiler._python3_config):
    # a PATH python3-config may belong to a different Python version.
    include = sysconfig.get_config_var("INCLUDEPY") or sysconfig.get_paths()["include"]
    return [f"-I{include}"]


def _compile_source(module_source: str, stem: str, fastmath: bool):
    """Compile a module source string -> loaded module object."""
    cython_exe = shutil.which("cython")
    if not cython_exe and not _module_available("Cython"):
        raise _Unsupported("Cython is not installed (pip install Cython)")

    key_src = module_source + sys.version + str(sysconfig.get_config_var("EXT_SUFFIX"))
    # typing/codegen changes must invalidate cached native code
    _here = Path(__file__).resolve().parent
    for _part in ("analyzer.py", "codegen.py", "jit.py"):
        try:
            key_src += (_here / _part).read_bytes().decode("utf-8", "ignore")
        except OSError:
            pass
    try:
        import Cython
        key_src += Cython.__version__
    except Exception:
        pass
    digest = hashlib.sha256(key_src.encode()).hexdigest()[:20]
    folder = cache_dir() / digest
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    # Extension init functions must match the module name (PyInit_<name>),
    # so the file stem itself must be the unique loaded-module name.
    unique_stem = f"_pyforge_jit_{stem}_{digest[:8]}"
    so_path = folder / f"{unique_stem}{ext_suffix}"

    if so_path.exists():
        return _load_module(unique_stem, so_path)

    folder.mkdir(parents=True, exist_ok=True)
    pyx_path = folder / f"{unique_stem}.pyx"
    c_path = folder / f"{unique_stem}.c"
    pyx_path.write_text(module_source, encoding="utf-8")

    if cython_exe:
        cmd = [cython_exe, "-3", "-o", str(c_path), str(pyx_path)]
    else:
        cmd = [sys.executable, "-m", "cython", "-3", "-o", str(c_path), str(pyx_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise _Unsupported(f"Cython failed:\n{proc.stderr.strip()[-1200:]}")

    cc_cmd, _ = _cython_and_cc_flags(fastmath)
    proc = subprocess.run([*cc_cmd, "-shared", str(c_path), "-o", str(so_path)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise _Unsupported(f"C compiler failed:\n{proc.stderr.strip()[-1200:]}")

    if not so_path.exists():  # never cache nothing
        raise _Unsupported("compiler produced no output")
    module = _load_module(unique_stem, so_path)
    _STATS["compilations"] += 1
    return module


def _module_available(name: str) -> bool:
    import importlib.util as _ilu
    return _ilu.find_spec(name) is not None


def _load_module(stem: str, so_path: Path):
    mod_name = stem
    spec = importlib.util.spec_from_file_location(mod_name, so_path)
    if spec is None or spec.loader is None:
        raise _Unsupported(f"cannot load compiled module {so_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


class JitFunction:
    """Callable wrapper produced by @jit. Compiles lazily on first call."""

    def __init__(self, func, *, fastmath: bool = False, aggressive: bool = True):
        self._func = func
        self._fastmath = fastmath
        self._aggressive = aggressive
        self._compiled = None
        self._failed = False
        self._lock = threading.Lock()
        self.__name__ = getattr(func, "__name__", "jit")
        self.__doc__ = getattr(func, "__doc__", None)
        self.__wrapped__ = func
        try:
            self._signature = inspect.signature(func)
        except (TypeError, ValueError):
            self._signature = None

    def _compile(self):
        source = inspect.getsource(self._func)
        clean = _strip_decorators(source)
        module_source_plain = _build_module_source(self._func, clean)
        result = generate_pyx(module_source_plain, aggressive=self._aggressive,
                              boundscheck=False)
        stem = re_stem(self.__name__)
        module = _compile_source(result.pyx_source, stem, self._fastmath)
        compiled = getattr(module, self.__name__)
        return compiled

    def __call__(self, *args, **kwargs):
        if self._compiled is None and not self._failed:
            with self._lock:
                if self._compiled is None and not self._failed:
                    try:
                        started = time.perf_counter()
                        self._compiled = self._compile()
                        _log(f"{self.__name__}: compiled in "
                             f"{time.perf_counter() - started:.2f}s (typed Cython/JIT)")
                    except Exception as exc:  # fall back to Python forever
                        self._failed = True
                        _STATS["fallbacks"] += 1
                        _log(f"{self.__name__}: JIT unavailable ({exc}); using Python")
        if self._compiled is not None:
            # Validate the call against the real signature first. A bad call
            # must raise the same error Python would, not be masked by the
            # compiled code (and never executed twice).
            try:
                if self._signature is not None:
                    self._signature.bind(*args, **kwargs)
            except TypeError:
                _STATS["python_calls"] += 1
                return self._func(*args, **kwargs)
            try:
                result = self._compiled(*args, **kwargs)
                _STATS["jit_calls"] += 1
                return result
            except TypeError:
                # Typed Cython rejected an argument type (e.g. str for int).
                # Python produces the authoritative result for this call.
                _STATS["fallbacks"] += 1
                _log(f"{self.__name__}: typed call rejected args, falling back to Python")
                _STATS["python_calls"] += 1
                return self._func(*args, **kwargs)
        _STATS["python_calls"] += 1
        return self._func(*args, **kwargs)

    def __repr__(self):
        state = "compiled" if self._compiled else ("python-fallback" if self._failed else "pending")
        return f"<pyforge.jit {self.__name__} [{state}]>"


def re_stem(name: str) -> str:
    import re
    cleaned = re.sub(r"\W", "_", name)
    return cleaned if cleaned and cleaned[0].isalpha() else f"f_{cleaned}"


def jit(_func=None, *, fastmath: bool = False, aggressive: bool = True):
    """Decorator: `@jit` or `@jit(fastmath=True)`.

    Disable entirely with env var PYFORGE_JIT=0 (e.g. for debugging).
    """
    if os.environ.get("PYFORGE_JIT") == "0":
        return _func if _func is not None else (lambda f: f)

    def wrap(func):
        return JitFunction(func, fastmath=fastmath, aggressive=aggressive)

    if _func is not None and callable(_func):
        return wrap(_func)
    return wrap


def jit_stats() -> dict:
    return dict(_STATS)


def clear_cache() -> None:
    folder = cache_dir()
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=True)
    _STATS.update({"jit_calls": 0, "python_calls": 0, "fallbacks": 0, "compilations": 0})
