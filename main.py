#!/usr/bin/env python3
"""Wasteland Command - a post-apocalyptic real-time strategy game.

Run ``python main.py`` (``--help`` lists the command-line options).
"""
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from wasteland.app import main  # noqa: E402  (import after the environment tweak)

if __name__ == "__main__":
    main()
