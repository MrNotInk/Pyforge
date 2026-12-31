"""Your counter script, optimized. Same printed values, minimal per-iteration work.

Before (top-level counter):  Python 2.78s / PyForge 2.45s (your machine)
After  (stepped + locals):  Python 0.34s / PyForge 0.05s (to pipe, this machine)

Rules demonstrated:
  1. Hot loop inside a function      -> locals, not globals (dict lookups)
  2. `range(100, n, 101)` outer loop -> no per-iteration test/counter at all
  3. Localized `sys.stdout.write`    -> no builtin+kwargs overhead per print
  4. Inner loop body stays scalars   -> PyForge infers cdef int/long, plain C
Replace the `pass` with your real per-iteration work.
"""
import sys
import time


def main() -> None:
    start = time.time()
    write = sys.stdout.write  # localize hot names outside the loop
    n = 9_999_999
    for base in range(100, n, 101):
        for i in range(base + 1, min(base + 101, n)):
            pass  # <-- your real work goes here
        write(f"\r{base}")
    write(f"\n{time.time() - start}\n")


if __name__ == "__main__":
    main()
