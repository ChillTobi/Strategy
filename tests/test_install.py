"""Tests for the installer (install.py) and the start/install scripts."""
import os
import struct
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import install  # noqa: E402


def test_python_version_check():
    install.check_python((3, 10, 0))
    install.check_python((3, 13, 1))
    with pytest.raises(install.InstallError, match="3.10 or newer"):
        install.check_python((3, 9, 18))


def test_venv_python_paths_per_platform():
    assert install.venv_python("v", windows=True) == os.path.join("v", "Scripts", "python.exe")
    assert install.venv_python("v", windows=False) == os.path.join("v", "bin", "python")


def test_exe_paths_per_platform():
    assert install.exe_path("dist", onefile=True, windows=True) == os.path.join(
        "dist", "WastelandCommand.exe")
    assert install.exe_path("dist", onefile=False, windows=True) == os.path.join(
        "dist", "WastelandCommand", "WastelandCommand.exe")
    assert install.exe_path("dist", onefile=True, windows=False) == os.path.join(
        "dist", "WastelandCommand")


def test_default_arguments_mean_standard_venv_install():
    args = install.parse_args([])
    assert args.venv == install.DEFAULT_VENV
    assert not (args.no_venv or args.exe or args.recreate or args.run or args.onedir)


@pytest.mark.parametrize("argv", [["--no-venv", "--recreate"], ["--onedir"]])
def test_conflicting_arguments_are_rejected(argv):
    with pytest.raises(SystemExit):
        install.parse_args(argv)


def test_pyinstaller_command_windows_is_windowed_with_icon():
    cmd = install.pyinstaller_command("py", "/b", "/d", onefile=True, icon="/b/i.ico",
                                      windows=True)
    assert cmd[:3] == ["py", "-m", "PyInstaller"]
    assert "--onefile" in cmd and "--windowed" in cmd
    assert cmd[cmd.index("--icon") + 1] == "/b/i.ico"
    assert cmd[-1] == install.ENTRY_SCRIPT and os.path.isabs(cmd[-1])
    assert cmd[cmd.index("--collect-submodules") + 1] == "wasteland"


def test_pyinstaller_command_linux_and_onedir():
    cmd = install.pyinstaller_command("py", "/b", "/d", onefile=False, icon="x.ico",
                                      windows=False)
    assert "--onedir" in cmd
    assert "--windowed" not in cmd and "--icon" not in cmd


def test_ico_file_layout():
    pngs = [(256, b"\x89PNGbig"), (32, b"\x89PNGsmall!")]
    data = install.ico_bytes(pngs)
    reserved, kind, count = struct.unpack("<HHH", data[:6])
    assert (reserved, kind, count) == (0, 1, 2)
    offset = 6 + 16 * count
    for i, (size, png) in enumerate(pngs):
        w, h, _, _, planes, bpp, length, off = struct.unpack(
            "<BBBBHHII", data[6 + 16 * i:22 + 16 * i])
        assert w == h == (0 if size == 256 else size)
        assert (planes, bpp, length, off) == (1, 32, len(png), offset)
        assert data[off:off + length] == png
        offset += length


def test_help_runs_without_dependencies():
    out = subprocess.run([sys.executable, os.path.join(ROOT, "install.py"), "--help"],
                         stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout
    for flag in ("--exe", "--venv", "--no-venv", "--recreate", "--onedir", "--run"):
        assert flag in out


def test_scripts_exist_with_correct_line_endings():
    for name in ("install.sh", "start.sh"):
        with open(os.path.join(ROOT, name), "rb") as fh:
            data = fh.read()
        assert data.startswith(b"#!/bin/sh") and b"\r\n" not in data
    for name in ("install.bat", "start.bat"):
        with open(os.path.join(ROOT, name), "rb") as fh:
            data = fh.read()
        assert data.startswith(b"@echo off")
        assert data.count(b"\n") == data.count(b"\r\n")   # CRLF only


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell syntax check")
def test_shell_scripts_parse():
    for name in ("install.sh", "start.sh"):
        subprocess.run(["sh", "-n", os.path.join(ROOT, name)], check=True)
