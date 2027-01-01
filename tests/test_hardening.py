"""Tests for the hardening changes. These avoid the C toolchain where possible.

Run:  python3 -m unittest discover -s tests -v
"""
import importlib
import importlib.util
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pyforge.codegen import generate_pyx
from pyforge.compiler import (BuildConfig, BuildError, _default_output_name,
                              _is_under, _safe_data_dest, build)

jit_mod = importlib.import_module("pyforge.jit")  # `pyforge.jit` is also the decorator
_HAS_CYTHON = importlib.util.find_spec("Cython") is not None


class TestJitDecoratorHandling(unittest.TestCase):
    def test_only_jit_decorator_is_stripped(self):
        src = "@pyforge.jit(fastmath=True)\ndef f(n):\n    return n\n"
        self.assertEqual(jit_mod._strip_decorators(src), "def f(n):\n    return n")

    def test_foreign_decorator_is_refused(self):
        src = "@jit\n@functools.lru_cache\ndef f(n):\n    return n\n"
        with self.assertRaises(jit_mod._Unsupported):
            jit_mod._strip_decorators(src)

    def test_decorator_text_inside_body_is_left_alone(self):
        src = "@jit\ndef f(n):\n    s = '@('\n    return n\n"
        self.assertIn("s = '@('", jit_mod._strip_decorators(src))

    def test_wrong_arity_goes_to_python_not_compiled(self):
        calls = {"compiled": 0}

        def fake_compiled(*args, **kwargs):
            calls["compiled"] += 1
            return -1

        def add(a, b):
            return a + b

        jf = jit_mod.JitFunction(add)
        jf._compiled = fake_compiled  # pretend compilation succeeded
        with self.assertRaises(TypeError):
            jf(1)  # missing argument: Python's own error, surfaced as-is
        self.assertEqual(calls["compiled"], 0)
        self.assertEqual(jf(2, 3), -1)
        self.assertEqual(calls["compiled"], 1)


class TestInterproceduralTyping(unittest.TestCase):
    def test_call_result_of_annotated_function_is_typed(self):
        src = textwrap.dedent("""\
            def g(n: int) -> int:
                return n + 1

            def f(n: int) -> int:
                x = g(n)
                return x
            """)
        pyx = generate_pyx(src).pyx_source
        self.assertIn("cdef int x", pyx)

    def test_shadowed_callee_is_not_typed(self):
        src = textwrap.dedent("""\
            def g(n: int) -> int:
                return n + 1

            def f(n, g):
                x = g(n)
                return x
            """)
        pyx = generate_pyx(src).pyx_source
        self.assertNotIn("cdef int x", pyx)

    @unittest.skipUnless(_HAS_CYTHON, "Cython not installed")
    def test_generated_pyx_translates_to_c(self):
        src = textwrap.dedent("""\
            def g(n: int) -> int:
                return n * 2

            def f(n: int) -> int:
                total = 0
                for i in range(n):
                    total += g(i)
                return total
            """)
        with tempfile.TemporaryDirectory() as tmp:
            pyx = Path(tmp) / "m.pyx"
            pyx.write_text(generate_pyx(src).pyx_source, encoding="utf-8")
            proc = subprocess.run([sys.executable, "-m", "cython", "-3", str(pyx),
                                   "-o", str(Path(tmp) / "m.c")],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)


class TestCythonReservedNames(unittest.TestCase):
    def test_reserved_local_is_renamed(self):
        from pyforge.codegen import rename_cython_reserved
        src = "def f(n):\n    include = n\n    return include\n"
        out = rename_cython_reserved(src)
        self.assertNotRegex(out, r"(?<!_pf_)include = n")
        self.assertIn("_pf_include = n", out)
        self.assertIn("return _pf_include", out)

    def test_attribute_named_like_keyword_is_untouched(self):
        from pyforge.codegen import rename_cython_reserved
        src = "def f(obj):\n    x = obj.include\n    return x\n"
        self.assertEqual(rename_cython_reserved(src), src)

    def test_module_level_reserved_name_is_a_clear_error(self):
        from pyforge.codegen import generate_pyx
        from pyforge.errors import BuildError
        with self.assertRaisesRegex(BuildError, "'DEF' is a Cython keyword"):
            generate_pyx("DEF = 3\ndef f():\n    return DEF\n")

    @unittest.skipUnless(_HAS_CYTHON, "Cython not installed")
    def test_cli_module_translates_through_cython(self):
        """pyforge/cli.py uses `include` as a local and `nonlocal` in a nested def."""
        from pyforge.codegen import generate_pyx
        src = (Path(__file__).resolve().parent.parent / "pyforge" / "cli.py").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            pyx = Path(tmp) / "cli.pyx"
            pyx.write_text(generate_pyx(src).pyx_source, encoding="utf-8")
            proc = subprocess.run([sys.executable, "-m", "cython", "-3", "-o",
                                   str(Path(tmp) / "cli.c"), str(pyx)],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr[-800:])


class TestNonlocal(unittest.TestCase):
    def test_nonlocal_is_not_redeclared_in_inner_function(self):
        src = textwrap.dedent("""\
            def outer(n):
                ok = True
                def check(x):
                    nonlocal ok
                    if x:
                        ok = False
                    return ok
                check(n)
                return ok
            """)
        pyx = generate_pyx(src).pyx_source
        self.assertNotIn("cdef bint ok", pyx)
        self.assertNotIn("cdef int ok", pyx)


class TestPackagingHelpers(unittest.TestCase):
    def test_data_destination_cannot_escape(self):
        src = Path("x.txt")
        self.assertEqual(_safe_data_dest(src, "sub/a.txt"), Path("sub", "a.txt"))
        self.assertEqual(_safe_data_dest(src, ""), Path("x.txt"))
        for bad in ("../evil", "a/../../evil", "/etc/passwd"):
            with self.subTest(dest=bad), self.assertRaises(BuildError):
                _safe_data_dest(src, bad)

    def test_windows_default_name_gets_exe(self):
        from unittest import mock
        with mock.patch("pyforge.compiler.platform.system", return_value="Windows"):
            self.assertEqual(_default_output_name(Path("app.py"), "binary"), "app.exe")
        with mock.patch("pyforge.compiler.platform.system", return_value="Linux"):
            self.assertEqual(_default_output_name(Path("app.py"), "binary"), "app")

    def test_is_under(self):
        self.assertTrue(_is_under(Path("/a/b/c.py"), Path("/a/b")))
        self.assertFalse(_is_under(Path("/a/bc/c.py"), Path("/a/b")))


class TestNuitkaBackendRefusesUnsupportedFlags(unittest.TestCase):
    def test_unsupported_flags_are_rejected_up_front(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "app.py"
            entry.write_text("print('hi')\n", encoding="utf-8")
            cfg = BuildConfig(entry=entry, output=Path(tmp) / "app", backend="nuitka",
                              fastmath=True, strip=True)
            with self.assertRaises(BuildError) as ctx:
                build(cfg)
            self.assertIn("--fastmath", str(ctx.exception))
            self.assertIn("--strip", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
