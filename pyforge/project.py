"""Project builds: `pyforge build <dir>`.

PyForge reads the project's `pyproject.toml` and decides what to produce:

* **Tool** (the project declares `[project.scripts]` or `[project.gui-scripts]`):
  one executable per console script, built with the binary (or onefile) backend.
  A small generated wrapper calls the script's function, the same way a console
  entry point does.
* **Library / framework** (no scripts): every module of the package(s) is compiled
  to a CPython extension (`.so` on Linux/macOS), laid out as in the source tree,
  and packed into a wheel for the running interpreter. Non-Python package data
  (for example `py.typed`, `.pyi` stubs, data files) is copied into the wheel.

Package discovery uses `[tool.hatch.build.targets.wheel] packages` when present,
otherwise `<name>/` or `src/<name>/` with an `__init__.py`.
"""
from __future__ import annotations

import base64
import hashlib
import re
import shutil
import sys
import sysconfig
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import __version__
from .compiler import BuildConfig, BuildError, BuildResult, _safe_module_name, _dotted_name, build

try:  # Python 3.11+
    import tomllib as _toml
except ModuleNotFoundError:  # pragma: no cover - Python 3.9/3.10
    import tomli as _toml  # type: ignore[no-redef]

# Files that never go into a compiled package's wheel.
_SKIP_SUFFIXES = {".py", ".pyc", ".pyo", ".so", ".pyd", ".c", ".h", ".pyx", ".pxd"}


@dataclass
class Project:
    root: Path
    name: str
    version: str
    summary: str = ""
    requires_python: str | None = None
    dependencies: list[str] = field(default_factory=list)
    scripts: dict[str, str] = field(default_factory=dict)     # console name -> "module:attr"
    package_dirs: list[Path] = field(default_factory=list)    # absolute package directories
    search_roots: list[Path] = field(default_factory=list)    # dirs that make modules importable

    @property
    def kind(self) -> str:
        return "tool" if self.scripts else "library"


def _hatch_table(data: dict) -> dict:
    return (((data.get("tool") or {}).get("hatch") or {}).get("build") or {}).get("targets") or {}


def _dynamic_version(root: Path, data: dict) -> str | None:
    path = ((((data.get("tool") or {}).get("hatch") or {}).get("version") or {}).get("path"))
    if not path:
        return None
    source = (root / path).read_text(encoding="utf-8")
    match = re.search(r"""__version__\s*=\s*["']([^"']+)["']""", source)
    return match.group(1) if match else None


def _find_packages(root: Path, name: str, data: dict) -> list[Path]:
    listed = (_hatch_table(data).get("wheel") or {}).get("packages") or []
    found: list[Path] = []
    for entry in listed:
        candidate = (root / entry).resolve()
        if not (candidate / "__init__.py").is_file():
            raise BuildError(f"[tool.hatch.build.targets.wheel] packages: {entry!r} "
                             "is not a package directory (no __init__.py)")
        found.append(candidate)
    if found:
        return found
    norm = re.sub(r"[-.]+", "_", name)
    for base in (root, root / "src"):
        candidate = base / norm
        if (candidate / "__init__.py").is_file():
            return [candidate.resolve()]
    # no name match: accept the single top-level package if there is exactly one
    tops = []
    for base in (root, root / "src"):
        if base.is_dir():
            tops += [d.resolve() for d in base.iterdir()
                     if d.is_dir() and (d / "__init__.py").is_file()
                     and d.name not in ("tests", "test", "docs", "examples", "scripts")]
    return tops if len(tops) == 1 else []


def load_project(root: Path) -> Project:
    """Read `pyproject.toml` under `root` and work out what to build."""
    root = root.resolve()
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        raise BuildError(f"no pyproject.toml in {root}")
    data = _toml.loads(pyproject.read_text(encoding="utf-8"))
    table = data.get("project") or {}
    name = table.get("name")
    if not name:
        raise BuildError("pyproject.toml has no [project] name")
    version = table.get("version") or _dynamic_version(root, data)
    if not version:
        raise BuildError("cannot determine the version: set [project] version "
                         "or [tool.hatch.version] path")

    scripts = {**(table.get("scripts") or {}), **(table.get("gui-scripts") or {})}
    packages = _find_packages(root, name, data)
    if not packages and not scripts:
        raise BuildError(f"no package found for '{name}': add a <name>/ or src/<name>/ "
                         "directory with __init__.py, or [project.scripts]")

    roots: list[Path] = [root]
    if (root / "src").is_dir():
        roots.append((root / "src").resolve())
    for pkg in packages:
        if pkg.parent not in roots:
            roots.append(pkg.parent)

    return Project(
        root=root,
        name=name,
        version=str(version),
        summary=str(table.get("description") or ""),
        requires_python=table.get("requires-python"),
        dependencies=list(table.get("dependencies") or []),
        scripts=dict(scripts),
        package_dirs=packages,
        search_roots=roots,
    )


# --------------------------------------------------------------------------
# wheel writing
# --------------------------------------------------------------------------
def _platform_tag() -> str:
    return re.sub(r"[-.]", "_", sysconfig.get_platform())


def _python_tag() -> str:
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def _record_hash(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256(path.read_bytes()).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={encoded}", path.stat().st_size


def _write_wheel(stage: Path, proj: Project, out_dir: Path) -> Path:
    """Pack the staged tree into a wheel for the running interpreter."""
    dist = re.sub(r"[-.]+", "_", proj.name)
    dist_info = stage / f"{dist}-{proj.version}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    py_tag, plat = _python_tag(), _platform_tag()
    tag = f"{py_tag}-{py_tag}-{plat}"

    metadata = ["Metadata-Version: 2.1", f"Name: {proj.name}", f"Version: {proj.version}"]
    if proj.summary:
        metadata.append(f"Summary: {proj.summary}")
    if proj.requires_python:
        metadata.append(f"Requires-Python: {proj.requires_python}")
    metadata += [f"Requires-Dist: {dep}" for dep in proj.dependencies]
    (dist_info / "METADATA").write_text("\n".join(metadata) + "\n", encoding="utf-8")
    (dist_info / "WHEEL").write_text(
        "Wheel-Version: 1.0\n"
        f"Generator: pyforge {__version__}\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {tag}\n", encoding="utf-8")

    files = sorted(p for p in stage.rglob("*") if p.is_file())
    record_lines = []
    for path in files:
        digest, size = _record_hash(path)
        record_lines.append(f"{path.relative_to(stage).as_posix()},{digest},{size}")
    record_name = f"{dist_info.name}/RECORD"
    record_lines.append(f"{record_name},,")
    (dist_info / "RECORD").write_text("\n".join(record_lines) + "\n", encoding="utf-8")

    out_dir.mkdir(parents=True, exist_ok=True)
    wheel = out_dir / f"{dist}-{proj.version}-{tag}.whl"
    if wheel.exists():
        wheel.unlink()
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(stage).as_posix())
    return wheel


# --------------------------------------------------------------------------
# builds
# --------------------------------------------------------------------------
Builder = Callable[[BuildConfig], BuildResult]


def _ext_suffix() -> str:
    return sysconfig.get_config_var("EXT_SUFFIX") or ".so"


def _build_library(proj: Project, out_dir: Path, work: Path, *, aggressive: bool,
                   safe_types: bool, keep_build: bool, log, builder: Builder) -> list[Path]:
    stage = work / "stage"
    stage.mkdir(parents=True, exist_ok=True)
    compiled = 0
    for pkg in proj.package_dirs:
        base = pkg.parent
        for src in sorted(pkg.rglob("*.py")):
            if "__pycache__" in src.parts:
                continue
            dotted = _dotted_name(src, base)
            last = dotted.split(".")[-1]
            file_stem = "__init__" if src.stem == "__init__" else last
            dest_dir = stage / src.parent.relative_to(base)
            dest = dest_dir / f"{file_stem}{_ext_suffix()}"
            log(f"compiling {dotted}")
            builder(BuildConfig(
                entry=src, output=dest, mode="module", module_name=dotted,
                aggressive_types=aggressive, safe_types=safe_types,
                work_dir=work / "modules" / dotted.replace(".", "__"),
                keep_build=keep_build))
            compiled += 1
        # non-Python package data goes into the wheel unchanged
        for path in sorted(pkg.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix in _SKIP_SUFFIXES:
                continue
            target = stage / path.relative_to(base)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    if compiled == 0:
        raise BuildError("no Python modules found in the package(s)")
    return [_write_wheel(stage, proj, out_dir)]


def _build_tools(proj: Project, out_dir: Path, work: Path, *, mode: str,
                 aggressive: bool, safe_types: bool, keep_build: bool, log,
                 builder: Builder) -> list[Path]:
    outputs: list[Path] = []
    for console, target in sorted(proj.scripts.items()):
        module, _, attr = target.partition(":")
        module, attr = module.strip(), (attr.strip() or "main")
        if not module or "." in attr:
            raise BuildError(f"unsupported entry point for '{console}': {target!r} "
                             "(expected 'module:function')")
        entry_dir = work / "entries" / _safe_module_name(console)
        entry_dir.mkdir(parents=True, exist_ok=True)
        wrapper = entry_dir / f"_pyforge_entry_{_safe_module_name(console)}.py"
        wrapper.write_text(
            "import sys\n"
            f"from {module} import {attr} as _entry\n\n"
            "if __name__ == \"__main__\":\n"
            "    sys.exit(_entry())\n", encoding="utf-8")
        name = console + (".exe" if sys.platform == "win32" else "")
        log(f"building tool '{console}' from {target}")
        result = builder(BuildConfig(
            entry=wrapper, output=out_dir / name, mode=mode,
            aggressive_types=aggressive, safe_types=safe_types,
            search_path=list(proj.search_roots),
            work_dir=work / "tools" / _safe_module_name(console),
            keep_build=keep_build))
        outputs.append(result.output)
    return outputs


def build_project(root: Path | str, *, out_dir: Path | str | None = None, mode: str = "binary",
                  aggressive: bool = True, safe_types: bool = False, keep_build: bool = False,
                  log=None, builder: Builder = build) -> list[Path]:
    """Build the project at `root` and return the produced files.

    Tools produce executables (`mode` = "binary" or "onefile"). Libraries produce
    a wheel containing the compiled extension modules; `mode` is ignored for them.
    """
    log = log or (lambda _msg: None)
    if mode not in ("binary", "onefile"):
        raise BuildError(f"project builds support binary or onefile, not {mode!r}")
    proj = load_project(Path(root))
    out = Path(out_dir).resolve() if out_dir else proj.root / "dist"
    out.mkdir(parents=True, exist_ok=True)
    log(f"{proj.name} {proj.version}: {proj.kind} project")

    scratch = proj.root / "build" / "pyforge" if keep_build else None
    work = Path(tempfile.mkdtemp(prefix="pyforge-project-")) if scratch is None else scratch
    if scratch is not None:
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        if proj.kind == "tool":
            return _build_tools(proj, out, work, mode=mode, aggressive=aggressive,
                                safe_types=safe_types, keep_build=keep_build, log=log,
                                builder=builder)
        return _build_library(proj, out, work, aggressive=aggressive, safe_types=safe_types,
                              keep_build=keep_build, log=log, builder=builder)
    finally:
        if not keep_build:
            shutil.rmtree(work, ignore_errors=True)
