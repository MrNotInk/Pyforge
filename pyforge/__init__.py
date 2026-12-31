"""PyForge — JIT + Typed Cython + Nuitka-style AOT compilation for Python.

    from pyforge import jit

    @jit
    def hot_loop(...):
        ...

Or compile whole programs from the CLI:

    pyforge compile app.py              # -> ./dist/app        (plain binary)
    pyforge compile app.py --onefile    # -> ./dist/app        (standalone)
    pyforge compile app.py --mode module  # -> ./dist/app.so   (extension)
"""
from .jit import clear_cache, jit, jit_stats

__version__ = "0.1.1"
__all__ = ["jit", "jit_stats", "clear_cache", "__version__"]
