"""Tests for the codegen fixes and the build cache / parallel build steps.

The C compiler is replaced by a small stub script, so these tests run without
Python.h. Cython is real (it only translates Python to C, no headers needed).
"""
import importlib.util
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pyforge import compiler
from pyforge.codegen import generate_pyx
from pyforge.compiler import (BuildConfig, BuildError, _Translation, _cache_key, _partition,
                              _translate_batch, build)

_HAS_CYTHON = importlib.util.find_spec("Cython") is not None
_POSIX = os.name == "posix"

STUB_CC = """#!/bin/sh
if [ "$1" = "--version" ]; then echo "stub-cc 1.0"; exit 0; fi
echo "$@" >> "$STUB_LOG"
out=""; prev=""
for a in "$@"; do
  if [ "$prev" = "-o" ]; then out="$a"; fi
  prev="$a"
done
echo "stub output" > "$out"
"""


def _compile_count(log: Path) -> int:
    """C compile invocations (`-c`) recorded by the stub. Link steps are not counted."""
    if not log.exists():
        return 0
    return sum(1 for line in log.read_text().splitlines() if " -c " in f" {line} ")


class TestCodegenFixes(unittest.TestCase):
    def _cython_errors(self, source: str) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            pyx = Path(tmp) / "m.pyx"
            pyx.write_text(generate_pyx(source).pyx_source, encoding="utf-8")
            proc = subprocess.run([sys.executable, "-m", "cython", "-3", "-o",
                                   str(Path(tmp) / "m.c"), str(pyx)],
                                  capture_output=True, text=True)
            return "" if proc.returncode == 0 else proc.stderr

    @unittest.skipUnless(_HAS_CYTHON, "Cython not installed")
    def test_nested_function_is_not_cpdef(self):
        src = textwrap.dedent("""\
            def outer(n: int) -> int:
                def inner(x: int) -> int:
                    return x + 1
                return inner(n)
            """)
        self.assertEqual(self._cython_errors(src), "")

    @unittest.skipUnless(_HAS_CYTHON, "Cython not installed")
    def test_lambda_is_not_cpdef(self):
        src = textwrap.dedent("""\
            def scale(n: int) -> int:
                g = lambda: n * 2
                return g()
            """)
        self.assertEqual(self._cython_errors(src), "")

    def test_wraparound_stays_on_for_negative_indices(self):
        header = generate_pyx("def f(x: int) -> int:\n    return x\n").pyx_source.splitlines()[1]
        self.assertIn("wraparound=True", header)
        self.assertNotIn("wraparound=False", header)
        safe = generate_pyx("def f(x: int) -> int:\n    return x\n", boundscheck=True).pyx_source
        self.assertIn("wraparound=True", safe.splitlines()[1])


class TestCacheKeys(unittest.TestCase):
    def test_key_changes_with_any_part(self):
        base = _cache_key("cython", "3.3", "-3", b"print(1)")
        self.assertNotEqual(base, _cache_key("cython", "3.4", "-3", b"print(1)"))
        self.assertNotEqual(base, _cache_key("cython", "3.3", "-3", b"print(2)"))
        self.assertEqual(base, _cache_key("cython", "3.3", "-3", b"print(1)"))

    def test_parts_are_not_ambiguous(self):
        # without length prefixes ("ab","c") and ("a","bc") would collide
        self.assertNotEqual(_cache_key("ab", "c"), _cache_key("a", "bc"))


@unittest.skipUnless(_HAS_CYTHON and _POSIX, "needs Cython and a POSIX shell")
class TestCacheBehaviour(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.log = self.tmp / "cc.log"
        self.cc = self.tmp / "stub-cc"
        self.cc.write_text(STUB_CC)
        self.cc.chmod(self.cc.stat().st_mode | stat.S_IEXEC)
        self.env = mock.patch.dict(os.environ, {
            "CC": str(self.cc), "STUB_LOG": str(self.log),
            "PYFORGE_CACHE": str(self.tmp / "cache"), "PYFORGE_NO_CACHE": "",
        })
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def _project(self, root: Path) -> Path:
        (root / "tools").mkdir(parents=True)
        (root / "tools" / "__init__.py").write_text("")
        for i in range(3):
            (root / "tools" / f"m{i}.py").write_text(
                f"def f{i}(n: int) -> int:\n    t = 0\n    for k in range(n):\n"
                f"        t += k * {i + 1}\n    return t\n")
        (root / "main.py").write_text(
            "from tools.m0 import f0\nfrom tools.m1 import f1\nfrom tools.m2 import f2\n"
            "if __name__ == '__main__':\n    print(f0(3) + f1(3) + f2(3))\n")
        return root / "main.py"

    def test_unchanged_project_rebuild_compiles_nothing(self):
        entry = self._project(self.tmp / "proj")
        cfg = dict(entry=entry, mode="binary", output=self.tmp / "out1", keep_build=False)
        build(BuildConfig(**cfg))
        first = _compile_count(self.log)
        self.assertGreater(first, 0)

        build(BuildConfig(**{**cfg, "output": self.tmp / "out2"}))
        self.assertEqual(_compile_count(self.log), first,
                         "second build of an unchanged project must not run the C compiler")
        self.assertTrue((self.tmp / "out2").is_file())

    def test_editing_one_module_recompiles_only_that_module(self):
        root = self.tmp / "proj"
        entry = self._project(root)
        cfg = dict(entry=entry, mode="binary", keep_build=False)
        build(BuildConfig(**{**cfg, "output": self.tmp / "a"}))
        before = _compile_count(self.log)

        (root / "tools" / "m1.py").write_text(
            "def f1(n: int) -> int:\n    return n * 99\n")
        build(BuildConfig(**{**cfg, "output": self.tmp / "b"}))
        recompiled = _compile_count(self.log) - before
        self.assertEqual(recompiled, 1, "only the changed module should be compiled again")

    def test_cache_disabled_recompiles(self):
        entry = self._project(self.tmp / "proj")
        cfg = dict(entry=entry, mode="binary", keep_build=False)
        with mock.patch.dict(os.environ, {"PYFORGE_NO_CACHE": "1"}):
            build(BuildConfig(**{**cfg, "output": self.tmp / "a"}))
            first = _compile_count(self.log)
            build(BuildConfig(**{**cfg, "output": self.tmp / "b"}))
        self.assertGreater(_compile_count(self.log), first)

    def _modules(self, n: int) -> list:
        items = []
        for i in range(n):
            pyx = self.tmp / f"mod{i}.pyx"
            pyx.write_text(f"def f{i}(int n):\n    return n + {i}\n")
            items.append(_Translation(f"mod{i}", pyx, self.tmp / f"mod{i}.c", ["-3", f"--module-name=mod{i}"], "none", lambda t: t))
        return items

    def test_batch_uses_one_process_per_core_at_most(self):
        items = self._modules(5)
        real_run = compiler._run
        calls = []

        def counting_run(cmd, *a, **k):
            calls.append(cmd)
            return real_run(cmd, *a, **k)

        with mock.patch.dict(os.environ, {"PYFORGE_JOBS": "3"}), \
                mock.patch.object(compiler, "_run", side_effect=counting_run):
            _translate_batch(items)
        self.assertEqual(len(calls), 3, "5 modules on 3 jobs -> 3 Cython processes")
        self.assertTrue(all(i.c_out.is_file() for i in items))

    def test_batch_single_job_uses_one_process(self):
        items = self._modules(5)
        real_run = compiler._run
        calls = []

        def counting_run(cmd, *a, **k):
            calls.append(cmd)
            return real_run(cmd, *a, **k)

        with mock.patch.dict(os.environ, {"PYFORGE_JOBS": "1"}), \
                mock.patch.object(compiler, "_run", side_effect=counting_run):
            _translate_batch(items)
        self.assertEqual(len(calls), 1)

    def test_batch_cache_hit_skips_cython(self):
        items = self._modules(3)
        _translate_batch(items)
        first = [i.c_out.read_text() for i in items]
        for i in items:
            i.c_out.unlink()
        real_run = compiler._run
        calls = []

        def counting_run(cmd, *a, **k):
            calls.append(cmd)
            return real_run(cmd, *a, **k)

        with mock.patch.object(compiler, "_run", side_effect=counting_run):
            _translate_batch(items)
        self.assertEqual(calls, [], "identical inputs must come from the cache")
        self.assertEqual([i.c_out.read_text() for i in items], first)

    @unittest.skipUnless(_HAS_CYTHON, "Cython not installed")
    def test_batch_output_matches_cython_command_line(self):
        items = self._modules(1)
        _translate_batch(items)
        reference = self.tmp / "reference.c"
        subprocess.run([sys.executable, "-m", "cython", "-3", "--module-name=mod0",
                        "-o", str(reference), str(items[0].pyx)], check=True)
        self.assertEqual(items[0].c_out.read_bytes(), reference.read_bytes())

    @unittest.skipUnless(_HAS_CYTHON, "Cython not installed")
    def test_batch_entry_embed_matches_cython_command_line(self):
        entry_pyx = self.tmp / "main.pyx"
        entry_pyx.write_text("def f():\n    return 1\n")
        embedded = ["helper"]
        item = _Translation("main", entry_pyx, self.tmp / "main_embed.c",
                            ["--embed", "--embed-modules=helper", "-3"], "embed:helper",
                            lambda t: t, embed=embedded)
        plain_pyx = self.tmp / "plain.pyx"
        plain_pyx.write_text("def g():\n    return 2\n")
        plain = _Translation("plain", plain_pyx, self.tmp / "plain.c", ["-3", "--module-name=plain"],
                             "none", lambda t: t)
        _translate_batch([item, plain])
        reference = self.tmp / "reference_embed.c"
        subprocess.run([sys.executable, "-m", "cython", "--embed", "--embed-modules=helper", "-3",
                        "-o", str(reference), str(entry_pyx)], check=True)
        self.assertEqual(item.c_out.read_bytes(), reference.read_bytes())
        # the embed setting must not leak into the plain module in the same process
        # the embed setting must not leak: the plain module matches the plain cython command
        plain_ref = self.tmp / "plain_ref.c"
        subprocess.run([sys.executable, "-m", "cython", "-3", "--module-name=plain",
                        "-o", str(plain_ref), str(plain_pyx)], check=True)
        self.assertEqual(plain.c_out.read_bytes(), plain_ref.read_bytes())

    @unittest.skipUnless(_HAS_CYTHON, "Cython not installed")
    def test_batch_reports_a_broken_module(self):
        bad = self.tmp / "bad.pyx"
        bad.write_text("def f(:\n    return 1\n")
        with self.assertRaises(BuildError):
            _translate_batch([_Translation("bad", bad, self.tmp / "bad.c", ["-3", "--module-name=bad"], "none", lambda t: t)])


class TestClearBuildCache(unittest.TestCase):
    def test_clear_removes_only_build_cache(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
                os.environ, {"PYFORGE_CACHE": tmp}):
            for kind in ("c", "obj"):
                (Path(tmp) / kind / "ab").mkdir(parents=True)
                (Path(tmp) / kind / "ab" / "entry").write_text("x")
            (Path(tmp) / "jit").mkdir()
            removed = compiler.clear_build_cache()
            self.assertEqual(len(removed), 2)
            self.assertFalse((Path(tmp) / "c").exists())
            self.assertFalse((Path(tmp) / "obj").exists())
            self.assertTrue((Path(tmp) / "jit").exists(), "JIT cache must be left alone")


class TestPartition(unittest.TestCase):
    def _items(self, sizes):
        tmp = Path(tempfile.mkdtemp())
        items = []
        for i, n in enumerate(sizes):
            pyx = tmp / f"m{i}.pyx"
            pyx.write_text("x" * n)
            items.append(_Translation(f"m{i}", pyx, tmp / f"m{i}.c", ["-3"], "none", lambda t: t))
        return items

    def test_every_module_in_exactly_one_group(self):
        items = self._items([10, 500, 30, 20, 700, 5, 90])
        groups = _partition(items, 3)
        flat = [it.module for g in groups for it in g]
        self.assertEqual(sorted(flat), sorted(it.module for it in items))
        self.assertEqual(len(groups), 3)

    def test_groups_are_balanced_by_size(self):
        items = self._items([800, 700, 100, 100, 100, 100])
        loads = sorted(sum(it.pyx.stat().st_size for it in g) for g in _partition(items, 2))
        self.assertLessEqual(loads[1] - loads[0], 200)

    def test_never_more_groups_than_modules(self):
        self.assertEqual(len(_partition(self._items([1, 2]), 8)), 2)


class TestJobsCount(unittest.TestCase):
    def test_jobs_env_override(self):
        with mock.patch.dict(os.environ, {"PYFORGE_JOBS": "1"}):
            self.assertEqual(compiler._jobs_count(8), 1)
        with mock.patch.dict(os.environ, {"PYFORGE_JOBS": "junk"}):
            self.assertGreaterEqual(compiler._jobs_count(8), 1)

    def test_never_more_jobs_than_tasks(self):
        with mock.patch.dict(os.environ, {"PYFORGE_JOBS": "64"}):
            self.assertEqual(compiler._jobs_count(3), 3)


if __name__ == "__main__":
    unittest.main()
