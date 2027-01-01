"""Tests for `pyforge build <dir>` (project builds).

Most tests use a fake builder, so they run without a C toolchain. The end-to-end
tests compile real code and are skipped when Python.h is not installed (CI has it).

Run:  python3 -m unittest discover -s tests -v
"""
import base64
import hashlib
import importlib.util
import subprocess
import sys
import sysconfig
import tempfile
import textwrap
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pyforge.compiler import BuildError, BuildResult, _dotted_name, discover_modules
from pyforge.project import build_project, load_project

_HAS_CYTHON = importlib.util.find_spec("Cython") is not None
_HAS_PYTHON_H = (Path(sysconfig.get_paths()["include"]) / "Python.h").is_file()


def _write(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def _library_project(root: Path, name: str = "demo-lib", pkg: str = "demo") -> Path:
    _write(root / "pyproject.toml", f"""\
        [project]
        name = "{name}"
        version = "1.2.3"
        description = "A demo library"
        requires-python = ">=3.9"
        dependencies = ["rich>=13"]
        """)
    _write(root / pkg / "__init__.py", "from .core import add\n")
    _write(root / pkg / "core.py", "def add(a: int, b: int) -> int:\n    return a + b\n")
    _write(root / pkg / "py.typed")
    return root


def _fake_builder(cfg):
    """Stands in for the C compiler: writes a placeholder at the output path."""
    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    cfg.output.write_bytes(b"fake extension " + (cfg.module_name or "").encode())
    return BuildResult(output=cfg.output, mode=cfg.mode, size_bytes=0,
                       build_seconds=0.0, report={})


class TestLoadProject(unittest.TestCase):
    def test_library_from_flat_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = load_project(_library_project(Path(tmp)))
            self.assertEqual(proj.kind, "library")
            self.assertEqual(proj.name, "demo-lib")
            self.assertEqual(proj.version, "1.2.3")
            self.assertEqual(proj.dependencies, ["rich>=13"])
            self.assertEqual([p.name for p in proj.package_dirs], ["demo"])

    def test_src_layout_is_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "pyproject.toml", '[project]\nname = "srcy"\nversion = "0.1"\n')
            _write(root / "src" / "srcy" / "__init__.py", "")
            proj = load_project(root)
            self.assertEqual(proj.package_dirs, [(root / "src" / "srcy").resolve()])
            self.assertIn((root / "src").resolve(), proj.search_roots)

    def test_scripts_make_it_a_tool(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _library_project(Path(tmp))
            text = (root / "pyproject.toml").read_text()
            (root / "pyproject.toml").write_text(
                text + '\n[project.scripts]\ndemo = "demo.core:add"\n')
            proj = load_project(root)
            self.assertEqual(proj.kind, "tool")
            self.assertEqual(proj.scripts, {"demo": "demo.core:add"})

    def test_hatch_packages_list_is_honoured(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "pyproject.toml", """\
                [project]
                name = "odd"
                version = "0.1"
                [tool.hatch.build.targets.wheel]
                packages = ["lib/oddpkg"]
                """)
            _write(root / "lib" / "oddpkg" / "__init__.py", "")
            proj = load_project(root)
            self.assertEqual(proj.package_dirs, [(root / "lib" / "oddpkg").resolve()])

    def test_dynamic_version_from_hatch_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "pyproject.toml", """\
                [project]
                name = "dyn"
                dynamic = ["version"]
                [tool.hatch.version]
                path = "dyn/__init__.py"
                """)
            _write(root / "dyn" / "__init__.py", '__version__ = "4.5.6"\n')
            self.assertEqual(load_project(root).version, "4.5.6")

    def test_errors_are_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(BuildError):
                load_project(root)  # no pyproject.toml
            _write(root / "pyproject.toml", '[project]\nname = "empty"\nversion = "1"\n')
            with self.assertRaisesRegex(BuildError, "no package found"):
                load_project(root)


class TestModuleNames(unittest.TestCase):
    def test_dotted_names(self):
        base = Path("/x/src")
        self.assertEqual(_dotted_name(base / "pkg" / "__init__.py", base), "pkg")
        self.assertEqual(_dotted_name(base / "pkg" / "sub" / "mod.py", base), "pkg.sub.mod")
        self.assertEqual(_dotted_name(base / "pkg" / "sub" / "__init__.py", base), "pkg.sub")


class TestDiscoveryAcrossPackages(unittest.TestCase):
    def test_package_modules_and_parents_are_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "src" / "demo" / "__init__.py", "")
            _write(root / "src" / "demo" / "cli.py", "from demo.core import run\n")
            _write(root / "src" / "demo" / "core.py", "def run():\n    return 1\n")
            wrapper = _write(root / "entries" / "_entry.py",
                             "from demo.cli import main\n")
            mods = discover_modules(wrapper, follow=True,
                                    search_path=[root / "src"]).modules
            self.assertIn("demo.cli", mods)
            self.assertIn("demo.core", mods)
            self.assertIn("demo", mods)  # parent package is bundled too
            self.assertEqual(mods["demo.core"].resolve(),
                             (root / "src" / "demo" / "core.py").resolve())

    def test_without_search_path_package_is_not_followed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "src" / "demo" / "__init__.py", "")
            wrapper = _write(root / "entries" / "_entry.py", "from demo import x\n")
            self.assertEqual(set(discover_modules(wrapper).modules), {"_entry"})


class TestLibraryWheel(unittest.TestCase):
    def test_wheel_layout_metadata_and_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _library_project(Path(tmp) / "proj")
            out = Path(tmp) / "out"
            artifacts = build_project(root, out_dir=out, builder=_fake_builder)
            self.assertEqual(len(artifacts), 1)
            wheel = artifacts[0]
            py = f"cp{sys.version_info.major}{sys.version_info.minor}"
            self.assertTrue(wheel.name.startswith(f"demo_lib-1.2.3-{py}-{py}-"), wheel.name)

            with zipfile.ZipFile(wheel) as zf:
                names = set(zf.namelist())
                ext = sysconfig.get_config_var("EXT_SUFFIX")
                self.assertIn(f"demo/__init__{ext}", names)
                self.assertIn(f"demo/core{ext}", names)
                self.assertIn("demo/py.typed", names)          # package data kept
                self.assertFalse(any(n.endswith(".py") for n in names))  # no source shipped
                meta = zf.read("demo_lib-1.2.3.dist-info/METADATA").decode()
                self.assertIn("Name: demo-lib", meta)
                self.assertIn("Requires-Dist: rich>=13", meta)
                record = zf.read("demo_lib-1.2.3.dist-info/RECORD").decode().splitlines()
                # every file's recorded hash matches its content
                for line in record:
                    path, digest, size = line.rsplit(",", 2)
                    if not digest:
                        continue
                    data = zf.read(path)
                    expected = base64.urlsafe_b64encode(
                        hashlib.sha256(data).digest()).rstrip(b"=").decode()
                    self.assertEqual(digest, f"sha256={expected}", path)
                    self.assertEqual(int(size), len(data), path)

    def test_module_names_are_passed_to_the_builder(self):
        seen = []

        def recording(cfg):
            seen.append((cfg.entry.name, cfg.module_name, cfg.mode))
            return _fake_builder(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            build_project(_library_project(Path(tmp) / "p"), out_dir=Path(tmp) / "o",
                          builder=recording)
        self.assertIn(("__init__.py", "demo", "module"), seen)
        self.assertIn(("core.py", "demo.core", "module"), seen)


class TestToolBuild(unittest.TestCase):
    def test_each_script_gets_a_wrapper_and_binary(self):
        seen = []

        def recording(cfg):
            # the scratch dir is deleted after the build, so read the wrapper now
            seen.append((cfg, cfg.entry.read_text(encoding="utf-8")))
            return _fake_builder(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            root = _library_project(Path(tmp) / "p")
            (root / "pyproject.toml").write_text(
                (root / "pyproject.toml").read_text()
                + '\n[project.scripts]\ndemo = "demo.core:add"\n')
            out = Path(tmp) / "out"
            artifacts = build_project(root, out_dir=out, mode="binary", builder=recording)
            self.assertEqual(artifacts, [out / "demo"])
            cfg, wrapper = seen[0]
            self.assertEqual(cfg.mode, "binary")
            self.assertTrue(cfg.entry.name.startswith("_pyforge_entry_"))
            self.assertIn("from demo.core import add as _entry", wrapper)
            self.assertIn("sys.exit(_entry())", wrapper)
            self.assertIn(root.resolve(), [p.resolve() for p in cfg.search_path])

    def test_bad_entry_point_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _library_project(Path(tmp) / "p")
            (root / "pyproject.toml").write_text(
                (root / "pyproject.toml").read_text() + '\n[project.scripts]\nx = "demo.core:a.b"\n')
            with self.assertRaisesRegex(BuildError, "unsupported entry point"):
                build_project(root, out_dir=Path(tmp) / "o", builder=_fake_builder)


@unittest.skipUnless(_HAS_CYTHON, "Cython not installed")
class TestCythonModuleNames(unittest.TestCase):
    def test_dotted_module_name_sets_init_symbol(self):
        """A module compiled as `pkg.core` must export PyInit_core (the last component)."""
        from pyforge.codegen import generate_pyx
        with tempfile.TemporaryDirectory() as tmp:
            pyx = Path(tmp) / "pkg__core.pyx"
            pyx.write_text(generate_pyx("def add(a: int, b: int) -> int:\n    return a + b\n").pyx_source,
                           encoding="utf-8")
            c_file = Path(tmp) / "core.c"
            proc = subprocess.run([sys.executable, "-m", "cython", "-3",
                                   "--module-name=pkg.core", "-o", str(c_file), str(pyx)],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("PyInit_core", c_file.read_text(encoding="utf-8", errors="ignore"))


@unittest.skipUnless(_HAS_CYTHON, "Cython not installed")
class TestEmbeddedDottedModules(unittest.TestCase):
    """Tool binaries embed package modules; C symbols must be valid identifiers."""

    def test_registration_code_compiles_and_is_placed_after_directives(self):
        from pyforge.compiler import _embedded_registration_code, _insert_after_directives
        with tempfile.TemporaryDirectory() as tmp:
            pyx = Path(tmp) / "entry.pyx"
            pyx.write_text("# Generated by PyForge\n# cython: language_level=3\n"
                           "import sys\nprint(sys.argv[0])\n", encoding="utf-8")
            _insert_after_directives(pyx, _embedded_registration_code(["greet.cli", "greet"]))
            lines = pyx.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], "# Generated by PyForge")
            self.assertIn("# cython: language_level=3", lines[:2])
            self.assertTrue(lines[2].startswith("import sys as _pf_sys"))
            # parents are registered before children, regardless of input order
            code = _embedded_registration_code(["greet.cli", "greet"])
            self.assertIn("('greet', 'greet.cli')", code)
            proc = subprocess.run([sys.executable, "-m", "cython", "-3", "-o",
                                   str(Path(tmp) / "entry.c"), str(pyx)],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr[-600:])

    def test_registration_makes_submodule_imports_work(self):
        """Simulate the embedded builtins with fake _imp.create_builtin modules."""
        from pyforge.compiler import _embedded_registration_code
        code = _embedded_registration_code(["greet", "greet.cli", "greet.text"])
        harness = textwrap.dedent("""\
            import sys, types
            fake = types.ModuleType("_imp")
            def create_builtin(spec):
                return types.ModuleType(spec.name)   # created, body not yet run
            def exec_builtin(m):
                if m.__name__ == "greet.cli":          # body runs here, as in CPython
                    # like `from greet.text import message`: the sibling must already exist
                    assert "greet.text" in sys.modules, "sibling not registered yet"
                    m.main = lambda: "ran"
            fake.create_builtin = create_builtin
            fake.exec_builtin = exec_builtin
            sys.modules["_imp"] = fake
            """) + code + textwrap.dedent("""\
            from greet.cli import main
            from greet import cli, text
            assert main() == "ran"
            assert cli.main is main and text.__name__ == "greet.text"
            print("registration ok")
            """)
        proc = subprocess.run([sys.executable, "-c", harness], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("registration ok", proc.stdout)

    def test_embed_c_has_no_dotted_symbols(self):
        from pyforge.compiler import BuildConfig, _generate_sources, _rename_init_symbol
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "greet" / "__init__.py", "")
            _write(root / "greet" / "cli.py", "from greet.text import message\n")
            _write(root / "greet" / "text.py", "def message(n):\n    return n\n")
            entry = _write(root / "entry.py", "from greet.cli import message\n")
            mm = discover_modules(entry, follow=True, search_path=[root])
            pyx, _, _ = _generate_sources(BuildConfig(entry=entry, output=None), mm,
                                          root / "src", lambda _m: None)
            extra = [n for n in mm.modules if n != "entry"]
            c_text = ""
            for dotted in extra:
                flat = dotted.replace(".", "__")
                c_file = root / f"{flat}.c"
                subprocess.run([sys.executable, "-m", "cython", "-3", f"--module-name={dotted}",
                                "-o", str(c_file), str(pyx[dotted])], check=True,
                               capture_output=True)
                c_file.write_text(_rename_init_symbol(c_file.read_text(encoding="utf-8"),
                                                      dotted.split(".")[-1], flat))
            embed = root / "embed.c"
            subprocess.run([sys.executable, "-m", "cython", "--embed",
                            "--embed-modules=" + ",".join(extra), "-3", "-o", str(embed),
                            str(pyx["entry"])], check=True, capture_output=True)
            c_text = embed.read_text(encoding="utf-8")
            for dotted in extra:
                c_text = _rename_init_symbol(c_text, dotted, dotted.replace(".", "__"))
            self.assertNotRegex(c_text, r"PyInit_\w+\.\w")
            self.assertIn('PyImport_AppendInittab("greet.cli"', c_text)
            self.assertIn("PyInit_greet__cli", c_text)


@unittest.skipUnless(_HAS_CYTHON and _HAS_PYTHON_H, "needs Cython and Python.h")
class TestEndToEndProjectBuild(unittest.TestCase):
    """Compiles real code, imports/runs the result. Runs in CI where Python.h exists."""

    def test_library_wheel_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _library_project(Path(tmp) / "proj")
            wheel = build_project(root, out_dir=Path(tmp) / "out")[0]
            site = Path(tmp) / "site"
            with zipfile.ZipFile(wheel) as zf:
                zf.extractall(site)
            proc = subprocess.run(
                [sys.executable, "-c", "import demo; print(demo.add(2, 3))"],
                cwd=str(site), capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), "5")

    def test_tool_binary_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "proj"
            _write(root / "pyproject.toml", """\
                [project]
                name = "greet"
                version = "0.1"
                [project.scripts]
                greet = "greet.cli:main"
                """)
            _write(root / "greet" / "__init__.py", "")
            _write(root / "greet" / "cli.py", """\
                import sys
                from greet.text import message
                def main():
                    print(message(sys.argv[1] if len(sys.argv) > 1 else "world"))
                    return 0
                """)
            _write(root / "greet" / "text.py", "def message(name):\n    return 'hello ' + name\n")
            artifacts = build_project(root, out_dir=Path(tmp) / "out")
            proc = subprocess.run([str(artifacts[0]), "pyforge"], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), "hello pyforge")


if __name__ == "__main__":
    unittest.main()
