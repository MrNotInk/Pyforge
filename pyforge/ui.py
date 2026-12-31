"""Fancy terminal UI for PyForge.

Uses Rich when available (pretty panels, tables, spinners) and falls back
to a plain ANSI implementation so the CLI still looks decent without it.
"""
from __future__ import annotations

import sys
import threading
import time
from contextlib import contextmanager

try:  # pragma: no cover - exercised implicitly
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
    from rich.syntax import Syntax
    from rich.table import Table
    from rich.text import Text

    _console = Console()
    HAS_RICH = True
except Exception:  # pragma: no cover
    _console = None
    HAS_RICH = False

BANNER = r"""
 ██████╗ ██╗   ██╗███████╗ ██████╗ ██████╗  ██████╗ ███████╗
 ██╔══██╗╚██╗ ██╔╝██╔════╝██╔═══██╝ ██╔══██╗██╔════╝ ██╔════╝
 ██████╔╝ ╚████╔╝ ███████╗██║     ██████╔╝██║  ███╗█████╗
 ██╔═══╝   ╚██╔╝  ╚════██║██║     ██╔══██╗██║   ██║██╔══╝
 ██║        ██║   ███████║╚██████╗██║  ██║╚██████╔╝███████╗
 ╚═╝        ╚═╝   ╚══════╝ ╚═════╝╚═╝  ╚═╝ ╚═════╝ ╚══════╝
"""
TAGLINE = "JIT  ×  Typed Cython  ×  Nuitka-style AOT  —  one fancy compiler"

# ANSI helpers for the fallback path
_CYAN, _GREEN, _YELLOW, _RED, _DIM, _RESET = "\033[36m", "\033[32m", "\033[33m", "\033[31m", "\033[2m", "\033[0m"


def banner() -> None:
    if HAS_RICH:
        body = Text(BANNER, style="bold cyan")
        body.append("  " + TAGLINE + "\n", style="italic magenta")
        body.append("  compile Python → native binary  ·  --onefile for standalone  ·  @jit for runtime speed",
                    style="dim")
        _console.print(Panel(body, border_style="bright_cyan", padding=(0, 2), expand=False))
    else:
        print(_CYAN + BANNER + _RESET)
        print("  " + TAGLINE)
        print(_DIM + "  compile Python → native binary  ·  --onefile for standalone  ·  @jit for runtime speed" + _RESET)


def _emit(text: str) -> None:
    if HAS_RICH:
        _console.print(text)
    else:
        print(text)


def step(message: str) -> None:
    _emit(f"[bold cyan]✦[/bold cyan] {message}" if HAS_RICH else f"{_CYAN}✦{_RESET} {message}")


def success(message: str) -> None:
    _emit(f"[bold green]✓[/bold green] {message}" if HAS_RICH else f"{_GREEN}✓{_RESET} {message}")


def warn(message: str) -> None:
    _emit(f"[yellow]⚠ {message}[/yellow]" if HAS_RICH else f"{_YELLOW}⚠ {message}{_RESET}")


def error(message: str) -> None:
    _emit(f"[bold red]✗ {message}[/bold red]" if HAS_RICH else f"{_RED}✗ {message}{_RESET}")


def info(message: str) -> None:
    _emit(f"[dim]{message}[/dim]" if HAS_RICH else f"{_DIM}{message}{_RESET}")


def panel(title: str, body: str) -> None:
    if HAS_RICH:
        _console.print(Panel(body, title=title, border_style="cyan", expand=False))
    else:
        print(f"\n-- {title} --\n{body}\n")


def show_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    if HAS_RICH:
        table = Table(title=title, header_style="bold cyan", show_lines=False)
        for h in headers:
            table.add_column(h)
        for row in rows:
            table.add_row(*row)
        _console.print(table)
    else:
        print(f"\n{title}")
        widths = [len(h) for h in headers]
        for row in rows:
            for i, cell in enumerate(row):
                widths[i] = max(widths[i], len(str(cell)))
        fmt = "  ".join("{:<" + str(w) + "}" for w in widths)
        print(fmt.format(*headers))
        print(fmt.format(*["-" * w for w in widths]))
        for row in rows:
            print(fmt.format(*row))
        print()


def syntax_preview(code: str, title: str = "generated Cython (.pyx)") -> None:
    if HAS_RICH:
        _console.print(Panel(Syntax(code, "python", theme="monokai", line_numbers=True),
                               title=title, border_style="magenta", expand=False))
    else:
        print(f"\n-- {title} --\n{code}\n")


@contextmanager
def spinner(label: str):
    """Spinner context manager (Rich progress or a tiny fallback thread)."""
    if HAS_RICH:
        with Progress(SpinnerColumn("dots", style="cyan"), TextColumn("[cyan]{task.description}[/cyan]"),
                      BarColumn(bar_width=40), transient=False) as progress:
            progress.add_task(label, total=None)
            yield
        return
    stop = threading.Event()

    def _spin() -> None:  # pragma: no cover - fallback only
        frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        i = 0
        while not stop.is_set():
            sys.stderr.write(f"\r{_CYAN}{frames[i % len(frames)]}{_RESET} {label}   ")
            sys.stderr.flush()
            i += 1
            time.sleep(0.08)
        sys.stderr.write("\r" + " " * (len(label) + 6) + "\r")
        sys.stderr.flush()

    thread = threading.Thread(target=_spin, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1)


def human_size(num_bytes: int | float) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GB"  # pragma: no cover
