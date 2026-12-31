"""Mandelbrot counter — nested-loop workload where typing shines (~20-100x).

    pyforge compile examples/mandelbrot.py && time ./dist/mandelbrot
    python3 examples/mandelbrot.py
"""
import time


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


def main():
    start = time.perf_counter()
    result = mandelbrot_count(640, 480, 100)
    print(f"mandelbrot total iterations = {result}  in {time.perf_counter() - start:.3f}s")


if __name__ == "__main__":
    main()
