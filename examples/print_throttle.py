"""Print-throttle challenge: same loop, but only print every 100th iteration.

    python3 examples/print_throttle.py
    pyforge compile examples/print_throttle.py && ./dist/print_throttle

100x fewer format+print calls and 100x fewer terminal redraws than printing
every iteration. The loop itself (typed `long` + C modulo inside a function)
then becomes the_pyforge-visible part, instead of print machinery.
`flush=True` is now affordable (10k flushes) and makes the progress
actually appear live — the original per-iteration version never flushed,
so its "progress" arrived in buffered chunks anyway.
"""
import time


def main():
    start = time.time()
    for i in range(999999):
        if i % 100 == 0:
            print(f'\r{i}', end="", flush=True)
    print(f"\n{time.time() - start:.3f}s")


if __name__ == "__main__":
    main()
