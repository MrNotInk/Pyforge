"""Local helper module — compiled into the binary by --follow-imports."""


def greet(name):
    return f"hello, {name}!"


def sum_range(n):
    total = 0
    for i in range(n):
        total += i
    return total
