"""Fibonacci — the classic typed-Cython demo.

PyForge infers `cpdef int fib(int n)` + `cdef long i`-style locals, so the
loop becomes plain C. Run it three ways:

    python3 examples/fib.py
    pyforge compile examples/fib.py && ./dist/fib
    pyforge compile examples/fib.py --onefile && ./dist/fib
"""
import argparse
import time


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def fib_timed(n):
    start = time.perf_counter()
    total = 0
    for _ in range(20):
        total += fib(n)
    return total, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description="Fibonacci (PyForge demo)")
    parser.add_argument("-n", type=int, default=34)
    args = parser.parse_args()
    total, elapsed = fib_timed(args.n)
    print(f"20 x fib({args.n}) = {total}  in {elapsed:.3f}s")


if __name__ == "__main__":
    main()
