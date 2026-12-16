#!/usr/bin/env python3
"""Wasteland Command - a post-apocalyptic real-time strategy game.

Run ``python main.py`` (``--help`` lists the command-line options).
"""
import os
import sys

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

MIN_PYTHON = (3, 10)


def _fail(message):
    """Explain why the game cannot start (and keep a double-clicked window open)."""
    if sys.stderr is not None:
        print("\n" + message + "\n", file=sys.stderr)
        if os.name == "nt" and sys.stdin is not None and sys.stdin.isatty():
            try:
                input("Press Enter to close this window...")
            except (EOFError, KeyboardInterrupt):
                pass
    sys.exit(1)


def _check_environment():
    """Clear messages instead of tracebacks for the two common setup problems."""
    install = "install.bat" if os.name == "nt" else "./install.sh"
    start = "start.bat" if os.name == "nt" else "./start.sh"
    if sys.version_info[:2] < MIN_PYTHON:
        _fail("Wasteland Command needs Python {}.{} or newer, but this is Python {}.{}\n"
              "({}).".format(MIN_PYTHON[0], MIN_PYTHON[1], sys.version_info[0],
                             sys.version_info[1], sys.executable))
    try:
        import pygame  # noqa: F401
    except ImportError:
        _fail("pygame is not installed for this Python ({}).\n\n"
              "Run {} once and then start the game with {}\n"
              "(or install it for this Python: {} -m pip install -r requirements.txt)."
              .format(sys.executable, install, start, os.path.basename(sys.executable)))


if __name__ == "__main__":
    _check_environment()
    from wasteland.app import main
    main()
