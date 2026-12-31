"""Smoke tests:  python3 -m unittest discover -s tests -v"""
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pyforge.analyzer import analyze, optimize_source
from pyforge.codegen import generate_pyx

_HAS_CYTHON = importlib.util.find_spec("Cython") is not None


class TestAnalyzer(unittest.TestCase):
    def test_infers_int_and_long(self):
        src = (
            "def fib(n):\n"
            "    a, b = 0, 1\n"
            "    for i in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n"
        )
        fn = analyze(src).functions[0]
        self.assertIn(fn.return_type, ("int", "long"))
        self.assertIn("i", fn.local_types)

    def test_annotations_respected(self):
        src = "def f(x: float, n: int) -> float:\n    return x * n\n"
        fn = analyze(src).functions[0]
        self.assertEqual(fn.arg_types_annotated.get("x"), "double")
        self.assertEqual(fn.arg_types_annotated.get("n"), "int")
        self.assertEqual(fn.return_type_annotated, "double")

    def test_string_vars_not_typed(self):
        src = "def g():\n    s = 'hi'\n    return s\n"
        fn = analyze(src).functions[0]
        self.assertNotIn("s", fn.local_types)
        self.assertIsNone(fn.return_type)


class TestOptimizer(unittest.TestCase):
    def test_constant_folding(self):
        out, folded = optimize_source("X = 2 + 3 * 4\n")
        self.assertIn("14", out)
        self.assertGreaterEqual(folded, 2)


class TestCodegen(unittest.TestCase):
    def test_typed_pyx_generated(self):
        src = (
            "def fib(n):\n"
            "    a, b = 0, 1\n"
            "    for i in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n"
        )
        result = generate_pyx(src)
        self.assertIn("cdef", result.pyx_source)
        self.assertIn("language_level=3", result.pyx_source)
        self.assertGreaterEqual(result.report["functions_converted_to_cpdef"], 1)

    def test_no_type_mode_is_plain(self):
        result = generate_pyx("def f(n):\n    return n + 1\n", aggressive=False)
        self.assertNotIn("cpdef", result.pyx_source)


@unittest.skipUnless(_HAS_CYTHON, "Cython not installed")
class TestEndToEnd(unittest.TestCase):
    def test_compile_and_run_binary(self):
        from pyforge.compiler import BuildConfig, build

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            script = tmp_path / "hello.py"
            script.write_text(
                "def total(n):\n"
                "    s = 0\n"
                "    for i in range(n):\n"
                "        s += i\n"
                "    return s\n\n"
                "if __name__ == '__main__':\n"
                "    print(total(100))\n"
            )
            out = tmp_path / "hello_bin"
            build(BuildConfig(entry=script, output=out, mode="binary",
                              work_dir=tmp_path / "build", keep_build=True))
            proc = subprocess.run([str(out)], capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.stdout.strip(), "4950", proc.stderr)

    def test_jit_matches_python(self):
        import pyforge

        @pyforge.jit
        def sum_to(n):
            total = 0
            for i in range(n):
                total += i
            return total

        self.assertEqual(sum_to(1000), 499500)
        self.assertEqual(sum_to(10), 45)


class TestSysconfigFlags(unittest.TestCase):
    """Regression: a foreign python3-config on PATH must never be used.

    Bug: uv Python 3.14 + /usr/bin/python3-config (system Python) produced
    a binary linked to the wrong libpython while the onefile payload staged
    the running interpreter's stdlib -> SyntaxError in annotationlib.py.
    """

    def test_flags_come_from_running_interpreter(self):
        import os
        import sysconfig

        from pyforge.compiler import _python3_config
        from pyforge.jit import shlex_split_config

        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "python3-config"
            fake.write_text("#!/bin/sh\necho '-I/BOGUS -lpython9.99'\n")
            fake.chmod(0o755)
            old_path = os.environ.get("PATH", "")
            os.environ["PATH"] = tmp + os.pathsep + old_path
            try:
                cflags = _python3_config("--cflags")
                ldflags = _python3_config("--ldflags", "--embed")
                jit_cflags = shlex_split_config("--cflags")
            finally:
                os.environ["PATH"] = old_path

        include = sysconfig.get_config_var("INCLUDEPY")
        self.assertEqual(cflags, [f"-I{include}"])
        self.assertEqual(jit_cflags, [f"-I{include}"])
        self.assertNotIn("9.99", " ".join(ldflags))
        ldlib = sysconfig.get_config_var("LDLIBRARY") or ""
        libname = ldlib[3:] if ldlib.startswith("lib") else ldlib
        for suffix in (".so", ".dylib", ".a"):
            if libname.endswith(suffix):
                libname = libname[: -len(suffix)]
        self.assertIn(f"-l{libname}", ldflags)


if __name__ == "__main__":
    unittest.main()
