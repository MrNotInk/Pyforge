"""PyForge AOT compiler backends.

Modes
-----
binary    (default)  A single ELF/Mach-O executable with the program compiled
                     in via Cython `--embed`.  Links the system libpython, so
                     it is *not* standalone — it is just a fast binary.
onefile   (--onefile) The binary plus everything it needs at runtime
                     (libpython + the stdlib modules actually imported +
                     any `--data` files) packed into ONE self-extracting
                     file.  First run extracts to a cache dir in $TMPDIR,
                     later runs reuse it.  No Python install required on
                     the target (same OS/arch/libc assumed, like Nuitka).
module               A `.so` CPython extension module you can `import`.

All modes share the Nuitka-style front-end: constant-folding optimizer,
typed-Cython codegen, whole-program import following (`--embed-modules`),
then Cython -> C -> gcc.
"""
from __future__ import annotations

import ast
import functools
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import partial
from typing import Callable
from pathlib import Path, PurePosixPath

from . import __version__
from .codegen import generate_pyx
from .errors import BuildError

LogFn = object  # callable[[str], None] | None




@dataclass
class BuildConfig:
    entry: Path
    output: Path | None = None
    mode: str = "binary"                 # binary | onefile | module
    backend: str = "cython"              # cython | nuitka (experimental)
    aggressive_types: bool = True
    safe_types: bool = False
    boundscheck: bool = False
    follow_imports: bool = True
    lto: bool = False
    fastmath: bool = False
    native: bool = False
    strip: bool = False
    data_files: list[str] = field(default_factory=list)   # "src[:dest]"
    work_dir: Path | None = None
    keep_build: bool = False
    # Dotted import name for module mode (e.g. "pkg.sub", or "pkg" for __init__.py).
    module_name: str | None = None
    # Extra directories searched for local imports (e.g. a project's src/ dir).
    search_path: list[Path] = field(default_factory=list)


@dataclass
class BuildResult:
    output: Path
    mode: str
    size_bytes: int
    build_seconds: float
    report: dict
    pyx_preview: str = ""


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
# Upper bound for any single external tool (cython, cc, ld, nuitka, ...). A hung
# tool must not hang PyForge forever; override with PYFORGE_TOOL_TIMEOUT (seconds).
TOOL_TIMEOUT = float(os.environ.get("PYFORGE_TOOL_TIMEOUT", "1800"))


def _run(cmd: list[str], cwd: Path | None = None, what: str = "command") -> str:
    try:
        proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None,
                              capture_output=True, text=True, timeout=TOOL_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        raise BuildError(f"{what} timed out after {TOOL_TIMEOUT:.0f}s: "
                         f"{' '.join(map(shlex.quote, cmd))}") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-2000:]
        raise BuildError(f"{what} failed: {' '.join(map(shlex.quote, cmd))}\n{tail}")
    return proc.stdout


def _python3_config(*flags: str) -> list[str]:
    """Compiler/linker flags derived from the *running* interpreter.

    Deliberately NOT via a `python3-config` found on PATH: on machines with
    several Pythons (uv venvs, system Python, ...) PATH's python3-config may
    belong to a different version than the interpreter running PyForge.
    Linking against that libpython while staging this interpreter's stdlib
    produces a binary whose embedded interpreter parses a foreign-version
    stdlib (the classic "SyntaxError in annotationlib.py" onefile failure).
    sysconfig always describes the interpreter we are actually running.
    """
    flag = flags[0] if flags else "--cflags"
    include = sysconfig.get_config_var("INCLUDEPY") or sysconfig.get_paths()["include"]
    if flag.startswith("--cflags") or flag.startswith("--includes"):
        return [f"-I{include}"]
    # --ldflags (with or without --embed): link the shared libpython
    libdir = sysconfig.get_config_var("LIBDIR") or ""
    ldlib = sysconfig.get_config_var("LDLIBRARY") or "libpython3.13.so"
    name = ldlib
    if name.startswith("lib"):
        name = name[3:]
    name = re.sub(r"\.(so|dylib|a)(\..*)?$", "", name)
    flags_out = [f"-L{libdir}", f"-l{name}"]
    if platform.system() != "Darwin":
        flags_out += ["-ldl", "-lm"]
    return flags_out


def _cc() -> str:
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc:
        raise BuildError("no C compiler found — install gcc (Linux), clang (macOS) or set $CC")
    return cc


def _cython_cmd() -> list[str]:
    exe = shutil.which("cython")
    if exe:
        return [exe]
    if importlib_find("Cython"):
        return [sys.executable, "-m", "cython"]
    raise BuildError("Cython is not installed — run: pip install \"Cython>=3.0\"")


def importlib_find(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None


def _opt_flags(cfg: BuildConfig) -> list[str]:
    flags = ["-O3"]
    if cfg.fastmath:
        flags.append("-ffast-math")
    if cfg.native:
        flags.append("-march=native")
    if cfg.lto:
        flags.append("-flto")
    return flags


def _safe_module_name(stem: str) -> str:
    cleaned = re.sub(r"\W", "_", stem)
    if cleaned and cleaned[0].isdigit():
        cleaned = "m_" + cleaned
    return cleaned or "app"


# --------------------------------------------------------------------------
# whole-program import discovery (Nuitka --follow-imports, simplified)
# --------------------------------------------------------------------------
@dataclass
class ModuleMap:
    modules: dict[str, Path] = field(default_factory=dict)  # dotted name -> file


def _resolve_import(dotted: str, search_dirs: list[Path]) -> tuple[Path, Path] | None:
    """Return (file, search_dir_it_was_found_in) for a dotted module name."""
    parts = dotted.split(".")
    for base in search_dirs:
        candidate = base.joinpath(*parts)
        if candidate.with_suffix(".py").is_file():
            return candidate.with_suffix(".py"), base
        if (candidate / "__init__.py").is_file():
            return candidate / "__init__.py", base
    return None


def _dotted_name(path: Path, base: Path) -> str:
    """Import name of `path` when `base` is on sys.path (pkg/__init__.py -> pkg)."""
    parts = list(path.resolve().relative_to(base.resolve()).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(_safe_module_name(p) for p in parts)


def discover_modules(entry: Path, follow: bool = True,
                     search_path: list[Path] | None = None) -> ModuleMap:
    entry = entry.resolve()
    stem = "pyforge_main" if entry.stem == "__main__" else _safe_module_name(entry.stem)
    result = ModuleMap(modules={stem: entry})
    if not follow:
        return result
    # entry named __main__.py still works: it is compiled under its safe
    # alias inside the binary and re-labelled __main__ at startup (see build).
    search_dirs = [entry.parent, *(p.resolve() for p in (search_path or []))]
    seen_files = {entry}
    queue: list[tuple[str, Path]] = [(stem, entry)]

    def _add(name: str, found: Path) -> None:
        seen_files.add(found.resolve())
        result.modules[name] = found
        queue.append((name, found))

    while queue:
        dotted, path = queue.pop(0)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        package_parts = dotted.split(".")[:-1]
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = package_parts[: len(package_parts) - node.level + 1] if node.level <= len(package_parts) else []
                    root = ".".join(base + ([node.module] if node.module else []))
                else:
                    root = node.module or ""
                targets = [root] if root else []
                # `from pkg import submodule`
                if root and node.module:
                    targets += [f"{root}.{a.name}" for a in node.names]
            for target in targets:
                hit = _resolve_import(target, search_dirs)
                if not hit:
                    continue
                found, base = hit
                if found.resolve() in seen_files:
                    continue
                mod_name = _dotted_name(found, base)
                _add(mod_name, found)
                # importing pkg.sub also runs pkg/__init__.py: bundle the parents too
                parts = mod_name.split(".")
                for i in range(1, len(parts)):
                    prefix = ".".join(parts[:i])
                    parent_hit = _resolve_import(prefix, search_dirs)
                    if parent_hit and parent_hit[0].name == "__init__.py" \
                            and parent_hit[0].resolve() not in seen_files:
                        _add(prefix, parent_hit[0])
    return result


# --------------------------------------------------------------------------
# core builders
# --------------------------------------------------------------------------
def _generate_sources(cfg: BuildConfig, modules: ModuleMap, src_dir: Path,
                      log) -> tuple[dict[str, Path], dict, str]:
    """Write typed .pyx files for every module. Returns (name->pyx, report bits, entry preview)."""
    src_dir.mkdir(parents=True, exist_ok=True)
    pyx_files: dict[str, Path] = {}
    total_typed_fns = total_typed_locals = total_folded = 0
    entry_preview = ""
    entry_name = next(iter(modules.modules))
    for dotted, path in modules.modules.items():
        source = path.read_text(encoding="utf-8")
        result = generate_pyx(
            source,
            aggressive=cfg.aggressive_types and not cfg.safe_types,
            safe_types=cfg.safe_types,
            boundscheck=cfg.boundscheck,
        )
        text = result.pyx_source
        if dotted == entry_name and path.stem == "__main__":
            # compiled under alias; restore __name__ after the directive
            # comment lines but before any user code runs
            text_lines = text.splitlines()
            insert_at = 0
            while insert_at < len(text_lines) and (
                    not text_lines[insert_at].strip()
                    or text_lines[insert_at].lstrip().startswith("#")):
                insert_at += 1
            text_lines.insert(insert_at, '__name__ = "__main__"')
            text = "\n".join(text_lines) + "\n"
        flat = dotted.replace(".", "__") + ".pyx"
        pyx_path = src_dir / flat
        pyx_path.write_text(text, encoding="utf-8")
        pyx_files[dotted] = pyx_path
        rep = result.report
        total_typed_fns += rep["functions_converted_to_cpdef"]
        total_typed_locals += rep["locals_typed"]
        total_folded += rep["constants_folded"]
        if dotted == entry_name:
            entry_preview = "\n".join(text.splitlines()[:60])
    log(f"Typed {total_typed_fns} function(s), {total_typed_locals} local(s); "
        f"folded {total_folded} constant(s)")
    report_bits = {
        "typed_functions": total_typed_fns,
        "typed_locals": total_typed_locals,
        "constants_folded": total_folded,
    }
    return pyx_files, report_bits, entry_preview


# --------------------------------------------------------------------------
# build cache and parallel jobs
#
# Cython output and compiled objects are stored under a content key: a hash of
# every input that can change the result. An unchanged module is reused on the
# next build instead of being translated and compiled again. Set
# PYFORGE_NO_CACHE=1 to disable it, and PYFORGE_CACHE=<dir> to move it.
# --------------------------------------------------------------------------

def _cache_enabled() -> bool:
    return os.environ.get("PYFORGE_NO_CACHE", "").strip().lower() not in ("1", "true", "yes")


def _cache_root() -> Path:
    env = os.environ.get("PYFORGE_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "pyforge"


def _cache_key(*parts: object) -> str:
    h = hashlib.sha256()
    for part in parts:
        data = part if isinstance(part, bytes) else str(part).encode("utf-8")
        h.update(len(data).to_bytes(8, "big"))   # length-prefixed: no ambiguous joins
        h.update(data)
    return h.hexdigest()


def _cache_get(kind: str, key: str) -> Path | None:
    if not _cache_enabled():
        return None
    path = _cache_root() / kind / key[:2] / key
    return path if path.is_file() else None


def _cache_put(kind: str, key: str, src: Path) -> None:
    if not _cache_enabled():
        return
    dest = _cache_root() / kind / key[:2] / key
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{key}.{os.getpid()}.{threading.get_ident()}.tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dest)   # atomic: parallel builds never see a partial file
    except OSError:
        pass                    # a cache that cannot be written must not fail the build


def clear_build_cache() -> list[str]:
    """Remove the build cache (translated C and compiled objects). Returns removed paths."""
    removed = []
    for kind in ("c", "obj"):
        folder = _cache_root() / kind
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
            removed.append(str(folder))
    return removed


@functools.lru_cache(maxsize=8)
def _cc_version(cc: str) -> str:
    """First line of `cc --version`, looked up once per compiler per process."""
    try:
        out = subprocess.run([cc, "--version"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        out = ""
    return out.splitlines()[0] if out.strip() else "unknown"


def _cc_identity() -> str:
    cc = _cc()
    return f"{cc}|{_cc_version(cc)}"


def _python_identity() -> str:
    return f"{sys.version}|{sysconfig.get_config_var('EXT_SUFFIX') or ''}"


def _cython_identity() -> str:
    try:
        from importlib.metadata import version
        return version("Cython")
    except Exception:
        return "unknown"


def _cython_key(args: list[str], post_tag: str, pyx: Path) -> str:
    return _cache_key("cython", _cython_identity(), " ".join(args), post_tag, pyx.read_bytes())


# Cython keeps --embed settings in module-level globals, so it is not safe to share a
# process between an embedded entry and plain modules. This driver translates a batch of
# plain modules in one process: Cython's per-process setup costs about 0.6 s, so one
# process for N modules is much faster than N processes. Its output is identical to
# `cython -3 --module-name=<module>` for each module.
_CYTHON_DRIVER = """\
import json, sys
from Cython.Compiler import Options
from Cython.Compiler.Main import CompilationOptions, compile as cy_compile, default_options

with open(sys.argv[1], encoding="utf-8") as fh:
    specs = json.load(fh)
failed = 0
for spec in specs:
    try:
        if spec.get("embed") is not None:      # the entry module: same as `cython --embed`
            Options.embed = "main"
            Options.embed_modules = list(spec["embed"])
        opts = CompilationOptions(default_options, language_level=3,
                                  module_name=spec["module"], output_file=spec["out"])
        if cy_compile(spec["pyx"], options=opts, full_module_name=spec["module"]).num_errors:
            failed += 1
    except Exception as exc:
        print("Cython(" + spec["module"] + "): " + type(exc).__name__ + ": " + str(exc), file=sys.stderr)
        failed += 1
    finally:
        Options.embed = None                    # embed settings are global: never leak them
        Options.embed_modules = []
sys.exit(1 if failed else 0)
"""


@dataclass
class _Translation:
    module: str
    pyx: Path
    c_out: Path
    args: list[str]                     # Cython command-line arguments (also part of the cache key)
    post_tag: str                       # identifies `post` in the cache key
    post: Callable[[str], str]          # applied to Cython's output before it is used
    embed: list[str] | None = None      # entry module: names of embedded modules (None = plain)


def _partition(items: list[_Translation], groups: int) -> list[list[_Translation]]:
    """Split modules into `groups` lists of similar total source size (largest first)."""
    groups = max(1, min(groups, len(items)))
    buckets: list[list[_Translation]] = [[] for _ in range(groups)]
    loads = [0] * groups
    for item in sorted(items, key=lambda it: -it.pyx.stat().st_size):
        i = loads.index(min(loads))
        buckets[i].append(item)
        loads[i] += item.pyx.stat().st_size
    return [b for b in buckets if b]


def _run_all(jobs: list, fn) -> None:
    """Call fn(job) for every job on up to PYFORGE_JOBS / CPU-count threads; raise the first failure."""
    if len(jobs) == 1:
        fn(jobs[0])
        return
    with ThreadPoolExecutor(max_workers=_jobs_count(len(jobs))) as pool:
        futures = [pool.submit(fn, job) for job in jobs]
        try:
            for fut in as_completed(futures):
                fut.result()
        except BaseException:
            for fut in futures:
                fut.cancel()
            raise


def _translate_batch(items: list[_Translation], what: str = "Cython") -> None:
    """Write the C for every module. Cache hits are copied; the rest are translated in parallel.

    Cython's translator is CPU-bound Python, so threads inside one process cannot use
    several cores (the GIL). Instead the misses are split into one group per core, and
    each group runs in its own Cython process; the threads only wait on those processes.
    The entry module (with --embed) is one of the items, so it needs no extra process.
    """
    pending: list[tuple[_Translation, str]] = []
    for item in items:
        key = _cython_key(item.args, item.post_tag, item.pyx)
        hit = _cache_get("c", key)
        if hit is not None:
            shutil.copyfile(hit, item.c_out)
        else:
            pending.append((item, key))
    if not pending:
        return
    todo = [item for item, _ in pending]
    if importlib_find("Cython"):
        with tempfile.TemporaryDirectory() as tmp:
            driver = Path(tmp) / "cython_driver.py"
            driver.write_text(_CYTHON_DRIVER, encoding="utf-8")

            def translate_group(indexed: tuple[int, list[_Translation]]) -> None:
                idx, group = indexed
                spec_file = Path(tmp) / f"specs{idx}.json"
                spec_file.write_text(json.dumps([
                    {"module": it.module, "pyx": str(it.pyx), "out": str(it.c_out), "embed": it.embed}
                    for it in group]), encoding="utf-8")
                _run([sys.executable, str(driver), str(spec_file)], what=what)

            _run_all(list(enumerate(_partition(todo, _jobs_count(len(todo))))), translate_group)
    else:
        def translate_one(item: _Translation) -> None:
            _run([*_cython_cmd(), *item.args, "-o", str(item.c_out), str(item.pyx)],
                 what=f"{what}({item.module})")

        _run_all(todo, translate_one)
    for item, key in pending:
        item.c_out.write_text(item.post(item.c_out.read_text(encoding="utf-8")), encoding="utf-8")
        _cache_put("c", key, item.c_out)


def _cc_to_file(c_file: Path, out: Path, args: list[str], what: str) -> None:
    """Run `cc <args> c_file -o out`, reusing a cached object when the inputs are unchanged."""
    key = _cache_key("cc", _cc_identity(), _python_identity(), " ".join(args), c_file.read_bytes())
    hit = _cache_get("obj", key)
    if hit is not None:
        shutil.copyfile(hit, out)
        return
    _run([_cc(), *args, str(c_file), "-o", str(out)], what=what)
    _cache_put("obj", key, out)


def _cpu_count() -> int:
    """Cores this process may run on (respects affinity masks and container CPU sets)."""
    try:
        return len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _jobs_count(n_tasks: int) -> int:
    try:
        limit = int(os.environ.get("PYFORGE_JOBS", "") or 0)
    except ValueError:
        limit = 0
    if limit <= 0:
        limit = _cpu_count()
    return max(1, min(limit, n_tasks))


def _rename_init_symbol(c_text: str, old: str, new: str) -> str:
    """Rename the C init symbol `PyInit_<old>` to `PyInit_<new>`.

    A dotted module such as `pkg.cli` must keep its dotted name in the import table
    (the name Python imports), but C identifiers cannot contain dots. Cython's embed
    code uses the dotted name as a symbol, so the symbol is given a valid name
    (`PyInit_pkg__cli`) in both the module's C file and the embedding C file.
    """
    if old == new:
        return c_text
    return re.sub(r"PyInit_" + re.escape(old) + r"(?!\w)", "PyInit_" + new, c_text)


def _insert_after_directives(pyx: Path, code: str) -> None:
    """Insert `code` after the leading comment/blank lines (Cython directives stay effective)."""
    lines = pyx.read_text(encoding="utf-8").splitlines()
    at = 0
    while at < len(lines) and (not lines[at].strip() or lines[at].lstrip().startswith("#")):
        at += 1
    lines[at:at] = code.splitlines()
    pyx.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _embedded_registration_code(names: list[str]) -> str:
    """Python that makes embedded (built-in) submodules importable before any user import.

    Whether the built-in importer finds a dotted name depends on the Python version.
    A meta-path finder that only claims the embedded names works the same everywhere:
    each module is created and its body run by _imp.create_builtin / _imp.exec_builtin
    when it is first imported, as CPython does for built-ins. Bodies therefore run in
    import order, so a sibling import inside a body resolves.
    """
    parts = [n.split(".")[:i] for n in names for i in range(1, len(n.split(".")))]
    packages = sorted({".".join(p) for p in parts})   # names that have embedded children
    return (
        "import sys as _pf_sys\n"
        "import _imp as _pf_imp\n"
        "import importlib.machinery as _pf_machinery\n"
        f"_pf_names = frozenset({tuple(sorted(names))!r})\n"
        f"_pf_packages = frozenset({tuple(packages)!r})\n"
        "class _PFLoader:\n"
        "    def create_module(self, spec):\n"
        "        return _pf_imp.create_builtin(spec)\n"
        "    def exec_module(self, module):\n"
        "        _pf_imp.exec_builtin(module)\n"
        "class _PFFinder:\n"
        "    @classmethod\n"
        "    def find_spec(cls, fullname, path=None, target=None):\n"
        "        if fullname in _pf_names:\n"
        "            return _pf_machinery.ModuleSpec(fullname, _PFLoader(), origin='built-in',"
        "                is_package=fullname in _pf_packages)\n"
        "        return None\n"
        "_pf_sys.meta_path.insert(0, _PFFinder)\n"
        "\n"
    )


def _build_binary_at(cfg: BuildConfig, modules: ModuleMap, work: Path, log) -> tuple[Path, dict, str]:
    """Build a plain (non-standalone) executable into work/'app'. Returns path.

    All modules, the entry included, are translated first by one Cython process per core.
    Then every C file is compiled in parallel, and the link waits for all of them.
    """
    src_dir = work / "src"
    pyx_files, report_bits, preview = _generate_sources(cfg, modules, src_dir, log)
    entry_name = next(iter(modules.modules))
    extra_names = [n for n in modules.modules if n != entry_name]

    obj_dir = work / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)
    compile_args = [*_opt_flags(cfg), "-fPIC", *_python3_config("--cflags"), "-c"]

    if extra_names:
        # the entry's own pyx is compiled into the binary's main module: register the
        # embedded submodules before its first import (before any translation reads it)
        _insert_after_directives(pyx_files[entry_name],
                                 _embedded_registration_code(extra_names))

    def flat(dotted: str) -> str:
        return dotted.replace(".", "__")

    items: list[_Translation] = []
    for dotted in extra_names:
        last = dotted.split(".")[-1]
        items.append(_Translation(
            dotted, pyx_files[dotted], obj_dir / f"{flat(dotted)}.c",
            args=["-3", f"--module-name={dotted}"],
            post_tag=f"rename:{last}->{flat(dotted)}",
            post=partial(_rename_init_symbol, old=last, new=flat(dotted))))

    def rename_embedded(text: str) -> str:
        for dotted in extra_names:
            text = _rename_init_symbol(text, dotted, flat(dotted))
        return text

    entry_c = obj_dir / "entry_embed.c"
    items.append(_Translation(
        entry_name, pyx_files[entry_name], entry_c,
        args=["--embed", *([f"--embed-modules={','.join(extra_names)}"] if extra_names else []), "-3"],
        post_tag="embed:" + ",".join(extra_names), post=rename_embedded,
        embed=list(extra_names)))

    if extra_names:
        log(f"Translating {len(items)} module(s) with Cython, one process per core")
    _translate_batch(items, what="Cython")

    # the C for every module now exists: compile them all in parallel
    def compile_one(c_file: Path) -> Path:
        obj = c_file.with_suffix(".o")
        _cc_to_file(c_file, obj, compile_args, what="C compilation")
        return obj

    c_files = [item.c_out for item in items]
    with ThreadPoolExecutor(max_workers=_jobs_count(len(c_files))) as pool:
        futures = [pool.submit(compile_one, c) for c in c_files]
        try:
            objects = [fut.result() for fut in futures]
        except BaseException:
            for fut in futures:
                fut.cancel()
            raise
    # entry object first: it provides main()
    objects = [obj_dir / "entry_embed.o"] + [o for o in objects if o.name != "entry_embed.o"]

    log("Linking executable against libpython")
    out_bin = work / "app"
    link_cmd = [_cc(), *[str(o) for o in objects], *_opt_flags(cfg),
                *_python3_config("--ldflags", "--embed")]
    if platform.system() == "Linux":
        libdir = sysconfig.get_config_var("LIBDIR")
        if libdir:
            link_cmd.append(f"-Wl,-rpath,{libdir}")
    elif platform.system() == "Darwin":
        link_cmd.append("-Wl,-rpath,@loader_path/../lib")
    link_cmd += ["-o", str(out_bin)]
    _run(link_cmd, what="linking")
    if cfg.strip and shutil.which("strip"):
        _run([shutil.which("strip"), str(out_bin)], what="strip")
    return out_bin, report_bits, preview


def _build_module_at(cfg: BuildConfig, entry: Path, work: Path, log) -> tuple[Path, dict, str]:
    name = cfg.module_name or _safe_module_name(entry.stem)
    modules = ModuleMap(modules={name: entry})
    src_dir = work / "src"
    pyx_files, report_bits, preview = _generate_sources(cfg, modules, src_dir, log)
    last = name.split(".")[-1]
    c_file = work / f"{last}.c"
    log("Generating C and building extension module")
    _translate_batch([_Translation(name, pyx_files[name], c_file, ["-3", f"--module-name={name}"],
                                   "none", lambda text: text)], what="Cython")
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    # a package's __init__ is stored as __init__<suffix> inside the package directory
    file_stem = "__init__" if entry.stem == "__init__" else last
    out = work / f"{file_stem}{suffix}"
    _cc_to_file(c_file, out,
                [*_opt_flags(cfg), "-fPIC", "-shared", *_python3_config("--cflags")],
                what="C compilation")
    return out, report_bits, preview


# --------------------------------------------------------------------------
# onefile packaging
# --------------------------------------------------------------------------
def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _site_roots() -> list[Path]:
    """Installed-package directories of the running interpreter (excluding PyForge)."""
    roots: set[Path] = set()
    for key in ("purelib", "platlib"):
        value = sysconfig.get_paths().get(key)
        if value and Path(value).is_dir():
            roots.add(Path(value).resolve())
    return sorted(roots)


def _collect_runtime_files(entry: Path) -> list[tuple[Path, Path]]:
    """Files the program needs at runtime, as (source, path-under-lib/pythonX.Y).

    Stdlib files keep their stdlib-relative layout. Third-party files installed
    in site-packages are placed under `site-packages/` in the payload, which the
    onefile launcher already puts on PYTHONPATH.
    """
    pairs = _collect_stdlib_files(entry)
    site_roots = _site_roots()
    own_pkg = Path(__file__).resolve().parent
    stdlib = Path(sysconfig.get_paths()["stdlib"]).resolve()
    out: list[tuple[Path, Path]] = []
    for f in pairs:
        try:
            out.append((f, f.relative_to(stdlib)))
            continue
        except ValueError:
            pass
        for root in site_roots:
            try:
                rel = f.relative_to(root)
            except ValueError:
                continue
            if rel.parts and rel.parts[0] == own_pkg.name:
                break  # PyForge itself is copied separately
            out.append((f, Path("site-packages") / rel))
            break
    return out


def _collect_stdlib_files(entry: Path) -> list[Path]:
    from modulefinder import ModuleFinder

    stdlib = Path(sysconfig.get_paths()["stdlib"]).resolve()
    finder = ModuleFinder(path=[str(entry.resolve().parent), *sys.path])
    try:
        finder.run_script(str(entry.resolve()))
    except Exception:
        pass
    files: set[Path] = set()
    wanted_tops = set()
    for name, mod in finder.modules.items():
        wanted_tops.add(name.split(".")[0])
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        if "__pycache__" in p.parts:
            continue
        # keep stdlib files, and third-party files installed in site-packages
        if not any(_is_under(p, root) for root in [stdlib, *_site_roots()]):
            continue
        if p.suffix in (".py", ".so", ".pyc"):
            files.add(p)
    # Modules/packages loaded dynamically by *name* at interpreter startup
    # (codecs via encodings.*, site.py) are invisible to static following —
    # always bundle them whole.
    for top in ("encodings", "importlib"):
        pkg = stdlib / top
        if pkg.is_dir():
            files.update(f.resolve() for f in pkg.rglob("*.py"))
    if (stdlib / "site.py").is_file():
        files.add((stdlib / "site.py").resolve())

    # extension modules under lib-dynload that the finder may have missed
    dynload = stdlib / "lib-dynload"
    if dynload.is_dir():
        for so in dynload.glob("*.so"):
            stem = so.name.split(".")[0]
            if stem in wanted_tops:
                files.add(so.resolve())
    return sorted(files)


def _needed_libpython(binary: Path) -> str | None:
    """The libpython soname the built binary actually links (Linux `ldd`)."""
    if platform.system() != "Linux":
        return None
    ldd = shutil.which("ldd")
    if not ldd:
        return None
    proc = subprocess.run([ldd, str(binary)], capture_output=True, text=True)
    match = re.search(r"(libpython[^\s=>]+)", proc.stdout or "")
    return match.group(1) if match else None


def _libpython_paths(work_lib: Path, needed_soname: str | None = None) -> Path:
    """Copy the build machine's libpython into the payload lib/ dir.

    If the binary's DT_NEEDED soname is known, stage exactly that library
    (resolving symlinks) under that name — and fail loudly if it is not the
    running interpreter's libpython, instead of shipping a version-mismatched
    payload that fails at interpreter startup on the target.
    """
    libdir = Path(sysconfig.get_config_var("LIBDIR") or "/usr/local/lib")
    work_lib.mkdir(parents=True, exist_ok=True)
    if needed_soname:
        candidate = libdir / needed_soname
        matches = [candidate] if candidate.exists() else sorted(libdir.glob(needed_soname + "*"))
        if not matches:
            raise BuildError(
                f"linked binary needs {needed_soname}, but it was not found in {libdir} "
                f"(running interpreter: Python {sys.version_info.major}.{sys.version_info.minor}, "
                f"LDLIBRARY={sysconfig.get_config_var('LDLIBRARY')}). "
                "This usually means headers/libs from a different Python were used at link time; "
                "PyForge now derives flags via sysconfig — please report this if it persists.")
        real = matches[0].resolve()
        dest = work_lib / needed_soname
        shutil.copy2(real, dest)
        return dest
    ldlib = sysconfig.get_config_var("LDLIBRARY") or "libpython3.13.so"
    candidate = libdir / ldlib
    real = candidate.resolve() if candidate.exists() else candidate
    if not real.is_file():
        # last resort: glob for any libpython in LIBDIR
        matches = sorted(libdir.glob("libpython*.so*"))
        real = next((m for m in matches if not m.is_symlink()), matches[0] if matches else real)
    dest = work_lib / real.name
    shutil.copy2(real, dest)
    return dest


def _safe_data_dest(src: Path, dest_str: str) -> Path:
    """Relative destination under the program's data dir; refuses escapes."""
    rel = PurePosixPath(dest_str.replace("\\", "/") if dest_str else src.name)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts or rel.parts[0] == "":
        raise BuildError("--data destination must be a relative path inside the "
                         f"program's data dir, got: {dest_str!r}")
    return Path(*rel.parts)


def _build_onefile(cfg: BuildConfig, binary: Path, modules: ModuleMap,
                   work: Path, log) -> tuple[Path, dict]:
    if platform.system() == "Windows":
        raise BuildError("--onefile shell bootstrap is POSIX-only for now; "
                         "use --backend nuitka on Windows, or plain --mode binary")
    log("Collecting runtime payload (libpython + imported stdlib modules)")
    payload = work / "payload"
    lib_dir = payload / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(binary, payload / "app")
    (payload / "app").chmod(0o755)
    needed = _needed_libpython(binary)
    _libpython_paths(lib_dir, needed)

    py_rel = f"python{sys.version_info.major}.{sys.version_info.minor}"
    runtime_files = _collect_runtime_files(cfg.entry)
    stdlib_files = [src for src, _ in runtime_files]
    for src, rel in runtime_files:
        dest = payload / "lib" / py_rel / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)

    # local pure-Python modules as a safety net (compiled copies win at import)
    local_py = payload / "local_modules"
    local_py.mkdir(parents=True, exist_ok=True)
    for path in set(modules.modules.values()):
        shutil.copy2(path, local_py / path.name)

    # PyForge itself, if the program uses @jit at runtime in binary mode
    import pyforge as _pf_pkg
    pf_dir = Path(_pf_pkg.__file__).resolve().parent
    site_dest = payload / "lib" / py_rel / "site-packages" / "pyforge"
    site_dest.mkdir(parents=True, exist_ok=True)
    for f in pf_dir.glob("*.py"):
        shutil.copy2(f, site_dest / f.name)

    # user data files
    for spec in cfg.data_files:
        src_str, _, dest_str = spec.partition(":")
        src = Path(src_str)
        if not src.is_file():
            raise BuildError(f"--data file not found: {src}")
        dest = payload / "data" / _safe_data_dest(src, dest_str)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)

    log(f"Packing payload ({len(stdlib_files)} stdlib files + libpython + binary)")
    tar_path = work / "payload.tar.gz"
    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tar:
        for item in sorted(payload.rglob("*")):
            if item.is_file():
                tar.add(item, arcname=str(item.relative_to(payload)))
    payload_bytes = tar_path.read_bytes()
    digest = hashlib.sha256(payload_bytes).hexdigest()[:16]

    header_template = """#!/bin/sh
# PyForge onefile standalone {version} -- payload id {digest}
# Self-extracting: binary + libpython + imported stdlib modules below.
APP_NAME="{app_name}"
CACHE_ROOT="${{TMPDIR:-/tmp}}/pyforge-onefile"
CACHE="$CACHE_ROOT/$APP_NAME-{digest}"
if [ ! -x "$CACHE/app" ]; then
  mkdir -p "$CACHE_ROOT"
  TMP_EXTRACT="$CACHE_ROOT/.extract.$$"
  rm -rf "$TMP_EXTRACT"
  mkdir -p "$TMP_EXTRACT"
  tail -n "+{offset}" "$0" | tar xz -C "$TMP_EXTRACT"
  chmod +x "$TMP_EXTRACT/app" 2>/dev/null || true
  rm -rf "$CACHE.new"
  mv "$TMP_EXTRACT" "$CACHE.new"
  mv "$CACHE.new" "$CACHE" 2>/dev/null || rm -rf "$CACHE.new"
fi
export LD_LIBRARY_PATH="$CACHE/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
export PYTHONHOME="$CACHE"
export PYTHONPATH="$CACHE/lib/{py_rel}/lib-dynload:$CACHE/local_modules:$CACHE/lib/{py_rel}:$CACHE/lib/{py_rel}/site-packages${{PYTHONPATH:+:$PYTHONPATH}}"
export PYFORGE_ONEFILE=1
export PYFORGE_DATA_DIR="$CACHE/data"
exec "$CACHE/app" "$@"
# __PYFORGE_PAYLOAD_BELOW__
"""
    stem = _safe_module_name(cfg.entry.stem)
    # offset = first payload line; line count is digit-independent, so a
    # placeholder pass is exact.
    probe = header_template.format(version=__version__, digest=digest, app_name=stem,
                                   offset=0, py_rel=py_rel)
    offset = len(probe.splitlines()) + 1
    header = header_template.format(version=__version__, digest=digest, app_name=stem,
                                    offset=offset, py_rel=py_rel)
    assert len(header.splitlines()) == len(probe.splitlines())
    out = work / "app_onefile"
    out.write_bytes(header.encode() + payload_bytes)
    out.chmod(0o755)
    info = {
        "onefile_payload_id": digest,
        "onefile_payload_bytes": len(payload_bytes),
        "onefile_stdlib_files": len(stdlib_files),
    }
    return out, info


# --------------------------------------------------------------------------
# Nuitka delegation backend (experimental, used only with --backend nuitka)
# --------------------------------------------------------------------------
def _build_with_nuitka(cfg: BuildConfig, work: Path, log) -> tuple[Path, dict, str]:
    if not importlib_find("nuitka"):
        raise BuildError("--backend nuitka needs Nuitka: pip install nuitka")
    log("Delegating to Nuitka backend")
    out_dir = work / "nuitka-out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "nuitka", str(cfg.entry.resolve()),
           f"--output-dir={out_dir}", "--assume-yes-for-downloads", "--quiet"]
    if cfg.mode == "onefile":
        cmd.append("--onefile")
    if cfg.follow_imports:
        cmd.append("--follow-imports")
    if cfg.lto:
        cmd.append("--lto=yes")
    _run(cmd, what="Nuitka")
    candidates = [p for p in out_dir.rglob("*")
                  if p.is_file() and not p.suffix in (".py", ".c", ".h", ".const", ".so")]
    if not candidates:
        raise BuildError("Nuitka build produced no executable")
    result = max(candidates, key=lambda p: p.stat().st_size)
    result.chmod(0o755)
    return result, {"backend": "nuitka"}, ""


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def build(cfg: BuildConfig, log=None) -> BuildResult:
    log = log or (lambda _msg: None)
    started = time.perf_counter()
    entry = cfg.entry.resolve()
    if not entry.is_file():
        raise BuildError(f"entry file not found: {entry}")
    if entry.suffix != ".py":
        raise BuildError(f"entry must be a .py file: {entry}")
    if cfg.mode not in ("binary", "onefile", "module"):
        raise BuildError(f"unknown mode: {cfg.mode}")
    if cfg.backend == "nuitka":
        # The Nuitka backend only honours a subset of PyForge's options. Fail
        # on the rest instead of silently producing a build that ignores them.
        unsupported = []
        if cfg.mode == "module":
            unsupported.append("--mode module")
        if cfg.safe_types or not cfg.aggressive_types:
            unsupported.append("--no-type / --safe-types / --safe")
        if cfg.boundscheck:
            unsupported.append("--boundscheck")
        if cfg.fastmath:
            unsupported.append("--fastmath")
        if cfg.native:
            unsupported.append("--native")
        if cfg.strip:
            unsupported.append("--strip")
        if cfg.data_files:
            unsupported.append("--data")
        if unsupported:
            raise BuildError("--backend nuitka does not support: " + ", ".join(unsupported)
                             + " (use the default cython backend for these)")

    work = cfg.work_dir or (entry.parent / "build" / "pyforge" / f"{_safe_module_name(entry.stem)}-{cfg.mode}")
    work.mkdir(parents=True, exist_ok=True)
    try:
        extra_info: dict = {}
        preview = ""
        if cfg.backend == "nuitka":
            built, extra_info, preview = _build_with_nuitka(cfg, work, log)
            modules_map: ModuleMap | None = None
        elif cfg.mode == "module":
            built, report_bits, preview = _build_module_at(cfg, entry, work, log)
            extra_info = report_bits
            modules_map = ModuleMap(modules={cfg.module_name or _safe_module_name(entry.stem): entry})
        else:
            log("Discovering local imports (whole-program)" if cfg.follow_imports
                else "Using entry module only (--no-follow-imports)")
            modules_map = discover_modules(entry, follow=cfg.follow_imports,
                                           search_path=cfg.search_path)
            for dotted in modules_map.modules:
                log(f"  module: {dotted}")
            built, report_bits, preview = _build_binary_at(cfg, modules_map, work, log)
            extra_info = report_bits
            if cfg.mode == "onefile":
                built, onefile_info = _build_onefile(cfg, built, modules_map, work, log)
                extra_info.update(onefile_info)

        # place output
        output = cfg.output
        if output is None:
            output = Path.cwd() / "dist" / _default_output_name(entry, cfg.mode)
        elif output.is_dir() or str(output).endswith(("/", os.sep)):
            output = output / _default_output_name(entry, cfg.mode)
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built, output)
        if cfg.mode != "module":
            output.chmod(0o755)

        try:
            import Cython
            cython_version = Cython.__version__
        except Exception:
            cython_version = "unknown"
        report = {
            "tool": "PyForge",
            "version": __version__,
            "entry": str(entry),
            "mode": cfg.mode,
            "backend": cfg.backend,
            "python": sys.version.split()[0],
            "cython": cython_version,
            "platform": platform.platform(),
            "modules": sorted(modules_map.modules) if modules_map else [],
            "output": str(output.resolve()),
            "size_bytes": output.stat().st_size,
            "build_seconds": round(time.perf_counter() - started, 2),
            **extra_info,
        }
        return BuildResult(output=output, mode=cfg.mode, size_bytes=report["size_bytes"],
                           build_seconds=report["build_seconds"], report=report,
                           pyx_preview=preview)
    finally:
        if not cfg.keep_build and cfg.work_dir is None:
            shutil.rmtree(work, ignore_errors=True)


def _default_output_name(entry: Path, mode: str) -> str:
    if entry.stem == "__main__":
        stem = _safe_module_name(entry.resolve().parent.name) or "app"
    else:
        stem = _safe_module_name(entry.stem)
    if mode == "module":
        return stem + (sysconfig.get_config_var("EXT_SUFFIX") or ".so")
    if platform.system() == "Windows" and not stem.lower().endswith(".exe"):
        return stem + ".exe"
    return stem


def build_module_to(entry: Path, output: Path, *, aggressive: bool = True,
                    boundscheck: bool = False) -> BuildResult:
    """Convenience: compile a single .py file to an importable extension."""
    cfg = BuildConfig(entry=entry, output=output, mode="module",
                      aggressive_types=aggressive, boundscheck=boundscheck,
                      keep_build=True,
                      work_dir=output.parent / ".pyforge-build" / entry.stem)
    return build(cfg)
