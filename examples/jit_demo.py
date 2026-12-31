"""JIT demo: @jit compiles on first call, then runs at native speed.

    python3 examples/jit_demo.py
    pyforge run examples/jit_demo.py        # same, via the CLI
    PYFORGE_JIT_VERBOSE=1 python3 examples/jit_demo.py
"""
import time

from pyforge import jit, jit_stats


@jit
def mandelbrot_count(width, height, max_iter):
    count = 0
    for py in range(height):
        y0 = py / height * 2.0 - 1.0
        for px in range(width):
            x0 = px / width * 3.0 - 2.0
            x = 0.0
            y = 0.0
            it = 0
            while x * x + y * y <= 4.0 and it < max_iter:
                xt = x * x - y * y + x0
                y = 2.0 * x * y + y0
                x = xt
                it += 1
            count += it
    return count


def plain_count(width, height, max_iter):
    """Identical pure-Python twin, for comparison."""
    count = 0
    for py in range(height):
        y0 = py / height * 2.0 - 1.0
        for px in range(width):
            x0 = px / width * 3.0 - 2.0
            x = 0.0
            y = 0.0
            it = 0
            while x * x + y * y <= 4.0 and it < max_iter:
                xt = x * x - y * y + x0
                y = 2.0 * x * y + y0
                x = xt
                it += 1
            count += it
    return count


def timed(fn, label, reps=2):
    best = float("inf")
    result = None
    for _ in range(reps):
        start = time.perf_counter()
        result = fn(420, 320, 80)
        best = min(best, time.perf_counter() - start)
    print(f"  {label:<28} {best:.3f}s  (result={result})")
    return best, result


def main():
    print("Mandelbrot 420x320 — cold call compiles, warm calls fly:")
    t_plain, r_plain = timed(plain_count, "pure Python")
    print("  first @jit call (cold, includes compile):")
    t_cold, r_jit = timed(mandelbrot_count, "@jit (1st call)", reps=1)
    t_warm, _ = timed(mandelbrot_count, "@jit (warm)", reps=3)
    assert r_plain == r_jit, "results differ!"
    print(f"  speedup (warm): {t_plain / t_warm:.1f}x")
    print(f"  stats: {jit_stats()}")


if __name__ == "__main__":
    main()
