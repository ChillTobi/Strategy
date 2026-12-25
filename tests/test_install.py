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


def test_game_icon_is_shipped_and_packed_into_the_executable():
    with open(install.ICON_FILE, "rb") as fh:
        data = fh.read()
    reserved, kind, count = struct.unpack("<HHH", data[:6])
    assert (reserved, kind) == (0, 1)
    sizes = {data[6 + 16 * i] or 256 for i in range(count)}
    assert {16, 32, 48, 256} <= sizes
    assert os.path.isfile(os.path.join(install.ICON_DIR, "icon.png"))
    cmd = install.pyinstaller_command("py", "/b", "/d")
    assert any(a.startswith(install.ICON_DIR + os.pathsep) for a in cmd)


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


# --- safety of the virtual-environment folder (review findings) -----------

def test_venv_location_refuses_the_game_folder_and_its_parents():
    for path in (install.ROOT, os.path.dirname(install.ROOT), os.path.expanduser("~")):
        with pytest.raises(install.InstallError, match="cannot be used"):
            install.check_venv_location(path)


def test_venv_location_refuses_a_folder_that_is_not_a_venv(tmp_path):
    (tmp_path / "thesis.txt").write_text("important")
    with pytest.raises(install.InstallError, match="not a virtual environment"):
        install.check_venv_location(str(tmp_path))
    with pytest.raises(install.InstallError):
        install.remove_venv(str(tmp_path))
    assert (tmp_path / "thesis.txt").read_text() == "important"


def test_venv_location_refuses_a_file(tmp_path):
    f = tmp_path / "venv"
    f.write_text("x")
    with pytest.raises(install.InstallError, match="is a file"):
        install.check_venv_location(str(f))


def test_venv_location_accepts_new_empty_and_existing_venv(tmp_path):
    install.check_venv_location(str(tmp_path / "new"))
    empty = tmp_path / "empty"
    empty.mkdir()
    install.check_venv_location(str(empty))
    venv = tmp_path / "venv"
    venv.mkdir()
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    install.check_venv_location(str(venv))
    install.remove_venv(str(venv))
    assert not venv.exists()


def test_relative_venv_resolves_against_the_callers_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_CALLER_CWD", str(tmp_path))
    assert install.parse_args(["--venv", "myenv"]).venv == os.path.join(str(tmp_path), "myenv")


def test_start_hint_uses_absolute_paths():
    default = install.parse_args([])
    assert install.start_hint(default, "py").startswith(
        install.quote(os.path.join(install.ROOT, "start.bat" if install.IS_WINDOWS
                                   else "start.sh")))
    no_venv = install.parse_args(["--no-venv"])
    hint = install.start_hint(no_venv, sys.executable)
    assert install.quote(sys.executable) in hint and install.quote(install.ENTRY_SCRIPT) in hint


def test_parentheses_in_path_block_linux_exe_builds_only():
    assert install.unsafe_path_for_exe("/home/u/Strategy-main (1)", windows=False)
    assert not install.unsafe_path_for_exe("/home/u/Strategy main", windows=False)
    assert not install.unsafe_path_for_exe(r"C:\Games\Strategy (1)", windows=True)


def test_start_scripts_require_the_install_marker():
    with open(os.path.join(ROOT, "start.sh")) as fh:
        assert install.INSTALLED_MARKER in fh.read()
    with open(os.path.join(ROOT, "start.bat")) as fh:
        assert install.INSTALLED_MARKER in fh.read()
