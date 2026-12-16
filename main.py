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


def _redirect_output_of_windowed_exe():
    """A windowed .exe has no console (sys.stdout/stderr are None): send the
    game's messages and error reports to a log file in the user folder."""
    if sys.stderr is not None and sys.stdout is not None:
        return
    try:
        from wasteland.settings import user_dir
        log = open(os.path.join(user_dir(), "wasteland.log"), "w",
                   encoding="utf-8", buffering=1)
    except OSError:
        return
    if sys.stdout is None:
        sys.stdout = log
    if sys.stderr is None:
        sys.stderr = log


if __name__ == "__main__":
    if sys.argv[1:2] == ["--compose-music"]:
        # a music generator process of the packaged game (see wasteland/music.py)
        from wasteland.music import compose_main
        sys.exit(compose_main(sys.argv[2:]))
    _redirect_output_of_windowed_exe()
    _check_environment()
    from wasteland.app import main
    main()
