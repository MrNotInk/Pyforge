"""Multi-file app demo: exercises whole-program compilation.

    pyforge compile examples/app.py && ./dist/app --name Ada -n 100
    pyforge compile examples/app.py --onefile && ./dist/app --name Ada

helper_local is discovered by import-following and compiled into the
binary (via `cython --embed-modules`), so the result needs no .py files
next to it. Note sys.argv works in the compiled binary.
"""
import argparse
import math
import sys

from helper_local import greet, sum_range


def area_of_circle(radius):
    return math.pi * radius * radius


def main():
    parser = argparse.ArgumentParser(description="PyForge demo app")
    parser.add_argument("--name", default="world")
    parser.add_argument("-n", type=int, default=10, help="sum 0..n-1")
    parser.add_argument("--radius", type=float, default=2.0)
    args = parser.parse_args()

    print(greet(args.name))
    print(f"sum_range({args.n}) = {sum_range(args.n)}")
    print(f"area(r={args.radius}) = {area_of_circle(args.radius):.4f}")
    print(f"argv[0] = {sys.argv[0]}")
    print(f"onefile = {bool(__import__('os').environ.get('PYFORGE_ONEFILE'))}")


if __name__ == "__main__":
    main()
