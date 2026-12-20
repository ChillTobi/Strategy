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
INSTALLED_MARKER = ".wasteland-installed"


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

def marker_path(venv_dir):
    """File written into the venv once the installation fully succeeded; the
    start scripts look for it (a venv whose pip step failed has no marker)."""
    return os.path.join(venv_dir, INSTALLED_MARKER)


def is_venv_dir(path):
    return os.path.isfile(os.path.join(path, "pyvenv.cfg"))


def check_venv_location(venv_dir):
    """Refuse folders that must never be (re)built as a virtual environment."""
    target = os.path.normcase(os.path.realpath(venv_dir))
    protected = {os.path.normcase(os.path.realpath(p))
                 for p in (os.path.expanduser("~"), os.path.abspath(os.sep))}
    root = os.path.normcase(os.path.realpath(ROOT))
    if target in protected or root == target or root.startswith(target.rstrip(os.sep) + os.sep):
        raise InstallError(venv_dir + " cannot be used for the virtual environment - "
                           "choose a new folder, e.g. the default .venv")
    if os.path.exists(venv_dir) and not os.path.isdir(venv_dir):
        raise InstallError(venv_dir + " is a file, not a folder - choose another --venv path")
    if os.path.isdir(venv_dir) and os.listdir(venv_dir) and not is_venv_dir(venv_dir):
        raise InstallError(venv_dir + " already exists and is not a virtual environment.\n"
                           "Choose another folder with --venv (nothing was deleted).")


def remove_venv(venv_dir):
    """Delete a virtual environment folder (only ever one with pyvenv.cfg, or empty)."""
    if not os.path.isdir(venv_dir):
        return
    if os.listdir(venv_dir) and not is_venv_dir(venv_dir):
        raise InstallError("Refusing to delete " + venv_dir + ": it is not a virtual environment.")
    try:
        shutil.rmtree(venv_dir)
    except OSError as exc:
        raise InstallError("Could not delete " + venv_dir + ":\n    " + str(exc) + "\n"
                           "Close the game and any window that uses the virtual environment, "
                           "then run the installer again with --recreate.")


def venv_hint():
    if IS_WINDOWS:
        return ""
    return ("\nOn Debian/Ubuntu the venv module and its pip are a separate package: "
            "sudo apt install python3-venv  (or python{}.{}-venv), then run the installer "
            "again.".format(*sys.version_info[:2]))


def create_venv(venv_dir, recreate=False):
    """Create the virtual environment (or reuse a working one).

    Returns ``(python, created)``.
    """
    check_venv_location(venv_dir)
    py = venv_python(venv_dir)
    if recreate and os.path.isdir(venv_dir):
        step("Removing the old virtual environment " + venv_dir)
        remove_venv(venv_dir)
    if (os.path.isfile(py) and run([py, "-c", "import sys"], quiet=True) == 0
            and run([py, "-m", "pip", "--version"], quiet=True) == 0):
        step("Using the existing virtual environment " + venv_dir)
        return py, False
    if os.path.isdir(venv_dir) and os.listdir(venv_dir):
        # half-built (no pip) or moved environment: start over
        step("The virtual environment in " + venv_dir + " is incomplete - rebuilding it")
        remove_venv(venv_dir)
    step("Creating the virtual environment " + venv_dir)
    if run([sys.executable, "-m", "venv", venv_dir], quiet=True) != 0 or not os.path.isfile(py):
        try:
            remove_venv(venv_dir)        # do not leave a half-built venv behind
        except InstallError:
            pass
        raise InstallError("Could not create the virtual environment." + venv_hint())
    return py, True


def ensure_pip(python, in_venv=True):
    if run([python, "-m", "pip", "--version"], quiet=True) == 0:
        return
    step("Installing pip")
    if run([python, "-m", "ensurepip", "--upgrade"], quiet=True) != 0:
        if in_venv:
            raise InstallError("pip is not available in the virtual environment." + venv_hint())
        raise InstallError("pip is not available for " + python + ".\n"
                           "Linux: install it with your package manager "
                           "(e.g. 'sudo apt install python3-pip').")


def pip_install(python, args, user=False, what="packages"):
    cmd = [python, "-m", "pip", "install", "--disable-pip-version-check", "--prefer-binary"]
    if user:
        cmd.append("--user")
    if run(cmd + list(args)) != 0:
        hints = ["Check your internet connection (and proxy settings)."]
        if IS_WINDOWS:
            hints.append("If pip tried to compile pygame-ce from source, there is no "
                         "ready-made package for this Python: install the 64-bit Python "
                         "from python.org (a version listed on "
                         "https://pypi.org/project/pygame-ce/#files).")
        else:
            hints.append("If pip tried to compile pygame-ce from source, there is no "
                         "ready-made package for this Python version (see "
                         "https://pypi.org/project/pygame-ce/#files): use another Python "
                         "version, or install the SDL2 development packages first.")
        if user:
            hints.append("If pip reports an 'externally-managed-environment', run the "
                         "installer without --no-venv.")
        raise InstallError("Installing " + what + " failed.\n" + "\n".join(hints))


def install_requirements(python, user=False, in_venv=True, update_pip=False):
    step("Installing the game's dependencies (" + os.path.basename(REQUIREMENTS) + ")")
    ensure_pip(python, in_venv=in_venv)
    if update_pip:   # only in a freshly created venv; never a system-wide pip
        info("Updating pip (skipped when offline)")
        run([python, "-m", "pip", "install", "--disable-pip-version-check", "--retries", "1",
             "--timeout", "10", "--upgrade", "pip"], quiet=True)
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
           "--collect-submodules", "wasteland",
           # recorded radio voice lines (wasteland/sound.py reads them at start-up)
           "--add-data", os.path.join(ROOT, "wasteland", "assets", "voices") + os.pathsep
           + os.path.join("wasteland", "assets", "voices")]
    if windows:
        cmd.append("--windowed")             # no console window behind the game
        if icon:
            cmd += ["--icon", icon]
    cmd.append(ENTRY_SCRIPT)
    return cmd


def unsafe_path_for_exe(path, windows=IS_WINDOWS):
    """PyInstaller on Linux mis-parses library paths containing parentheses
    and then silently leaves SDL out of the bundle."""
    return not windows and ("(" in path or ")" in path)


def smoke_test(target):
    """Run the built program with --help; raise InstallError if it cannot start."""
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    try:
        proc = subprocess.run([target, "--help"], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, universal_newlines=True, timeout=180)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise InstallError("The built executable could not be started: " + str(exc))
    if proc.returncode != 0:
        print(proc.stdout.rstrip())
        raise InstallError("The built executable does not start (see the output above).")


def check_exe_paths(python):
    if unsafe_path_for_exe(ROOT) or unsafe_path_for_exe(python):
        raise InstallError("The executable cannot be built in a folder whose path contains "
                           "parentheses:\n    " + ROOT + "\nRename or move the game folder "
                           "(e.g. 'Strategy-main (1)' -> 'Strategy') and run the installer "
                           "again.")


def build_exe(python, onefile=True, user=False):
    step("Building the standalone executable with PyInstaller")
    check_exe_paths(python)
    pip_install(python, [PYINSTALLER_REQ], user=user, what="PyInstaller")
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
    smoke_test(target)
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
    if not os.path.isabs(args.venv):
        # install.sh / install.bat change into the game folder first; resolve a
        # relative --venv against the folder the user started them from
        base = os.environ.get("WASTELAND_CALLER_CWD") or os.getcwd()
        args.venv = os.path.join(base, args.venv)
    args.venv = os.path.abspath(args.venv)
    return args


def quote(path):
    return '"{}"'.format(path) if " " in path else path


def start_hint(args, python):
    """How to start the game after this installation (absolute paths)."""
    if not args.no_venv and os.path.normcase(args.venv) == os.path.normcase(DEFAULT_VENV):
        script = os.path.join(ROOT, "start.bat" if IS_WINDOWS else "start.sh")
        return quote(script) + ("  (or double-click it)" if IS_WINDOWS else "")
    return quote(python) + " " + quote(ENTRY_SCRIPT)


def install(args):
    check_python()
    if args.exe:   # fail before spending minutes on the installation
        check_exe_paths(sys.executable if args.no_venv else venv_python(args.venv))
    user = args.no_venv and not in_virtualenv()
    if args.no_venv:
        python = sys.executable
        install_requirements(python, user=user, in_venv=in_virtualenv())
    else:
        python, created = create_venv(args.venv, recreate=args.recreate)
        marker = marker_path(args.venv)
        if os.path.exists(marker):
            os.remove(marker)            # until this run has succeeded
        install_requirements(python, update_pip=created)
    verify(python)
    if not args.no_venv:
        with open(marker_path(args.venv), "w") as fh:
            fh.write("installed\n")
    exe = build_exe(python, onefile=not args.onedir, user=user) if args.exe else None

    step("Done - Wasteland Command is installed")
    info("Start the game with:  " + start_hint(args, python))
    if not args.no_venv and os.path.normcase(args.venv) != os.path.normcase(DEFAULT_VENV):
        info("(start.bat / start.sh only use the default .venv)")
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
    except OSError as exc:
        print("\nERROR: " + str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInstallation cancelled.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
