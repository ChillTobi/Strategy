#!/usr/bin/env python3
"""Installer for Wasteland Command (Windows and Linux).

The standard installation creates a virtual environment in ``.venv`` next to
this script and installs the game's dependencies into it::

    python install.py                  # standard installation into .venv
    python install.py --exe            # also build a standalone executable
                                       # (dist/WastelandCommand.exe on Windows)
    python install.py --recreate       # delete and rebuild the virtual environment
    python install.py --venv DIR       # use another virtual environment folder
    python install.py --no-venv        # install into the running Python instead
    python install.py --run            # start the game when the installation is done

Only the Python standard library is used, so this script runs before anything
is installed. The shell scripts ``install.sh`` / ``install.bat`` run it with the
defaults, ``start.sh`` / ``start.bat`` start the installed game.
"""
from __future__ import print_function

import argparse
import os
import shutil
import struct
import subprocess
import sys
import tempfile

MIN_PYTHON = (3, 10)
ROOT = os.path.dirname(os.path.abspath(__file__))
REQUIREMENTS = os.path.join(ROOT, "requirements.txt")
ENTRY_SCRIPT = os.path.join(ROOT, "main.py")
DEFAULT_VENV = os.path.join(ROOT, ".venv")
EXE_NAME = "WastelandCommand"
PYINSTALLER_REQ = "pyinstaller>=6.0"
ICON_SIZES = (256, 64, 48, 32, 16)
IS_WINDOWS = os.name == "nt"


class InstallError(Exception):
    """A step failed; the message tells the user what to do."""


# ---------------------------------------------------------------------------
# output helpers
# ---------------------------------------------------------------------------

def step(msg):
    print("\n==> " + msg, flush=True)


def info(msg):
    print("    " + msg, flush=True)


def run(cmd, cwd=ROOT, quiet=False):
    """Run ``cmd`` (a list); return its exit code. Output goes to the console
    unless ``quiet`` (then it is captured and only shown on failure)."""
    if quiet:
        proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, universal_newlines=True)
        if proc.returncode != 0 and proc.stdout:
            print(proc.stdout.rstrip())
        return proc.returncode
    return subprocess.call(cmd, cwd=cwd)


# ---------------------------------------------------------------------------
# checks and paths
# ---------------------------------------------------------------------------

def check_python(version=None):
    """Raise InstallError if the running Python is too old."""
    version = tuple(version or sys.version_info[:3])
    if version[:2] < MIN_PYTHON:
        raise InstallError(
            "Python {}.{} or newer is required, but this is Python {}.{}.\n"
            "Install a newer Python from https://www.python.org/downloads/ "
            "(Linux: your package manager, e.g. 'sudo apt install python3.12') "
            "and run the installer with it.".format(
                MIN_PYTHON[0], MIN_PYTHON[1], version[0], version[1]))


def venv_python(venv_dir, windows=IS_WINDOWS):
    """Path of the Python interpreter inside a virtual environment."""
    if windows:
        return os.path.join(venv_dir, "Scripts", "python.exe")
    return os.path.join(venv_dir, "bin", "python")


def in_virtualenv():
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix)


def exe_path(dist_dir, onefile=True, windows=IS_WINDOWS):
    """Where PyInstaller puts the built game."""
    name = EXE_NAME + (".exe" if windows else "")
    if onefile:
        return os.path.join(dist_dir, name)
    return os.path.join(dist_dir, EXE_NAME, name)


# ---------------------------------------------------------------------------
# installation steps
# ---------------------------------------------------------------------------

def create_venv(venv_dir, recreate=False):
    """Create the virtual environment (or reuse a working one); return its python."""
    py = venv_python(venv_dir)
    if recreate and os.path.isdir(venv_dir):
        step("Removing the old virtual environment " + venv_dir)
        shutil.rmtree(venv_dir)
    if os.path.isfile(py) and run([py, "-c", "import sys"], quiet=True) == 0:
        step("Using the existing virtual environment " + venv_dir)
        return py
    if os.path.exists(venv_dir):
        # half-built or moved environment: start over
        step("The virtual environment in " + venv_dir + " is broken - rebuilding it")
        shutil.rmtree(venv_dir)
    step("Creating the virtual environment " + venv_dir)
    if run([sys.executable, "-m", "venv", venv_dir], quiet=True) != 0 or not os.path.isfile(py):
        hint = ""
        if not IS_WINDOWS:
            hint = ("\nOn Debian/Ubuntu the venv module is a separate package: "
                    "sudo apt install python3-venv  (or python{}.{}-venv)".format(
                        *sys.version_info[:2]))
        raise InstallError("Could not create the virtual environment." + hint)
    return py


def ensure_pip(python):
    if run([python, "-m", "pip", "--version"], quiet=True) == 0:
        return
    step("Installing pip")
    if run([python, "-m", "ensurepip", "--upgrade"], quiet=True) != 0:
        raise InstallError("pip is not available for " + python + ".\n"
                           "Linux: install it with your package manager "
                           "(e.g. 'sudo apt install python3-pip').")


def pip_install(python, args, user=False, what="packages"):
    cmd = [python, "-m", "pip", "install", "--disable-pip-version-check"]
    if user:
        cmd.append("--user")
    if run(cmd + list(args)) != 0:
        hints = ["Check your internet connection (and proxy settings)."]
        if not IS_WINDOWS:
            hints.append("If pip tried to compile pygame-ce from source, there is no "
                         "ready-made package for this Python version: use Python 3.10-3.13, "
                         "or install the SDL2 development packages first.")
        if user:
            hints.append("If pip reports an 'externally-managed-environment', run the "
                         "installer without --no-venv.")
        raise InstallError("Installing " + what + " failed.\n" + "\n".join(hints))


def install_requirements(python, user=False):
    step("Installing the game's dependencies (" + os.path.basename(REQUIREMENTS) + ")")
    ensure_pip(python)
    if not user:   # never touch a system-wide pip
        run([python, "-m", "pip", "install", "--disable-pip-version-check",
             "--upgrade", "pip"], quiet=True)
    pip_install(python, ["-r", REQUIREMENTS], user=user, what="the dependencies")


def verify(python):
    step("Checking the installation")
    code = ("import pygame, wasteland; "
            "print('pygame', pygame.version.ver, '- game', wasteland.__version__)")
    proc = subprocess.run([python, "-c", code], cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True,
                          env=dict(os.environ, PYGAME_HIDE_SUPPORT_PROMPT="1"))
    if proc.returncode != 0:
        print(proc.stdout.rstrip())
        raise InstallError("The game's modules could not be imported.")
    info(proc.stdout.strip())


# ---------------------------------------------------------------------------
# standalone executable (PyInstaller)
# ---------------------------------------------------------------------------

def ico_bytes(png_images):
    """An .ico file holding the given ``[(size, png_bytes), ...]`` images.

    Windows Vista and newer read PNG-compressed icon entries, so no bitmap
    conversion is needed.
    """
    count = len(png_images)
    header = struct.pack("<HHH", 0, 1, count)
    offset = 6 + 16 * count
    entries, blobs = [], []
    for size, png in png_images:
        dim = 0 if size >= 256 else size     # 0 means 256 in the ICO format
        entries.append(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png), offset))
        blobs.append(png)
        offset += len(png)
    return header + b"".join(entries) + b"".join(blobs)


def write_icon(out_path):
    """Render the game icon (needs pygame, so it runs inside the venv)."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    sys.path.insert(0, ROOT)
    import pygame
    pygame.display.init()
    pygame.display.set_mode((1, 1))
    from wasteland.sprites import SpriteBank
    big = SpriteBank().icon("coalition", "main_building", (256, 256))
    images = []
    tmp_dir = tempfile.mkdtemp(prefix="wasteland_icon_")
    try:
        for size in ICON_SIZES:
            img = big if size == 256 else pygame.transform.smoothscale(big, (size, size))
            path = os.path.join(tmp_dir, "icon{}.png".format(size))
            pygame.image.save(img, path)
            with open(path, "rb") as fh:
                images.append((size, fh.read()))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    with open(out_path, "wb") as fh:
        fh.write(ico_bytes(images))
    pygame.quit()


def pyinstaller_command(python, build_dir, dist_dir, onefile=True, icon=None,
                        windows=IS_WINDOWS):
    """The PyInstaller command line (all paths absolute: PyInstaller resolves
    relative --icon paths against --specpath)."""
    cmd = [python, "-m", "PyInstaller", "--noconfirm", "--clean",
           "--name", EXE_NAME,
           "--onefile" if onefile else "--onedir",
           "--distpath", dist_dir,
           "--workpath", os.path.join(build_dir, "work"),
           "--specpath", build_dir,
           "--paths", ROOT,
           "--collect-submodules", "wasteland"]
    if windows:
        cmd.append("--windowed")             # no console window behind the game
        if icon:
            cmd += ["--icon", icon]
    cmd.append(ENTRY_SCRIPT)
    return cmd


def build_exe(python, onefile=True):
    step("Building the standalone executable with PyInstaller")
    pip_install(python, [PYINSTALLER_REQ], what="PyInstaller")
    build_dir = os.path.join(ROOT, "build")
    dist_dir = os.path.join(ROOT, "dist")
    if not os.path.isdir(build_dir):
        os.makedirs(build_dir)
    icon = None
    if IS_WINDOWS:
        icon = os.path.join(build_dir, EXE_NAME + ".ico")
        if run([python, os.path.abspath(__file__), "--_write-icon", icon], quiet=True) != 0:
            info("(could not render the program icon - building without one)")
            icon = None
    if run(pyinstaller_command(python, build_dir, dist_dir, onefile, icon)) != 0:
        raise InstallError("PyInstaller could not build the executable (see the output above).")
    target = exe_path(dist_dir, onefile)
    if not os.path.isfile(target):
        raise InstallError("PyInstaller finished but " + target + " is missing.")
    return target


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Install Wasteland Command. By default a virtual environment "
                    "is created in .venv and the dependencies are installed into it.")
    p.add_argument("--venv", metavar="DIR", default=DEFAULT_VENV,
                   help="virtual environment folder (default: .venv next to this script)")
    p.add_argument("--no-venv", action="store_true",
                   help="install into the Python running this script instead of a "
                        "virtual environment (user site-packages outside a venv)")
    p.add_argument("--recreate", action="store_true",
                   help="delete and rebuild the virtual environment")
    p.add_argument("--exe", action="store_true",
                   help="also build a standalone executable with PyInstaller: "
                        "dist/WastelandCommand.exe on Windows (a native binary on Linux)")
    p.add_argument("--onedir", action="store_true",
                   help="with --exe: build a folder with the program and its files "
                        "instead of a single file (starts faster)")
    p.add_argument("--run", action="store_true", help="start the game when done")
    p.add_argument("--_write-icon", dest="write_icon", metavar="PATH", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.no_venv and args.recreate:
        p.error("--recreate only applies to a virtual environment")
    if args.onedir and not args.exe:
        p.error("--onedir only applies together with --exe")
    args.venv = os.path.abspath(args.venv)
    return args


def start_hint(args, python):
    if args.no_venv:
        return "python main.py"
    if os.path.normcase(args.venv) == os.path.normcase(DEFAULT_VENV):
        return "start.bat  (or double-click it)" if IS_WINDOWS else "./start.sh"
    return '"{}" main.py'.format(python)


def install(args):
    check_python()
    if args.no_venv:
        python = sys.executable
        install_requirements(python, user=not in_virtualenv())
    else:
        python = create_venv(args.venv, recreate=args.recreate)
        install_requirements(python)
    verify(python)
    exe = build_exe(python, onefile=not args.onedir) if args.exe else None

    step("Done - Wasteland Command is installed")
    info("Start the game with:  " + start_hint(args, python))
    if exe:
        info("Standalone executable: " + exe)
        if args.onedir:
            info("(keep the whole " + os.path.dirname(exe) + " folder together)")
    if args.run:
        step("Starting the game")
        return run([python, ENTRY_SCRIPT])
    return 0


def main(argv=None):
    args = parse_args(argv)
    if args.write_icon:
        write_icon(args.write_icon)
        return 0
    try:
        return install(args)
    except InstallError as exc:
        print("\nERROR: " + str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInstallation cancelled.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
