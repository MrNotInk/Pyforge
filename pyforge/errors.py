"""Error types shared by the code generator and the build pipeline."""
from __future__ import annotations


class BuildError(RuntimeError):
    """A user-facing build failure (bad input, missing toolchain, tool failure)."""
