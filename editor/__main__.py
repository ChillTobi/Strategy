"""``python -m editor``"""
import os
import signal
import sys


def main() -> int:
    try:
        from PySide6.QtGui import QIcon
        from PySide6.QtWidgets import QApplication, QMessageBox
    except ImportError as e:
        print(f"The editor needs PySide6 ({e}).\nInstall it with:  "
              f"{os.path.basename(sys.executable)} -m pip install -r editor/requirements.txt", file=sys.stderr)
        return 1
    from wasteland import stats
    if sys.platform == "win32":                 # its own entry in the taskbar
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("WastelandCommand.Editor")
    app = QApplication(sys.argv)
    app.setApplicationName("Wasteland Command - Editor")
    icon = os.path.join(os.path.dirname(stats.STATS_DIR), "icon")
    if os.path.isdir(icon):
        for name in sorted(os.listdir(icon)):
            if name.endswith((".ico", ".png")):
                app.setWindowIcon(QIcon(os.path.join(icon, name)))
                break
    try:
        from .window import EditorWindow
    except stats.StatsError as e:               # a file was broken by hand
        QMessageBox.critical(None, "Wasteland Command - Editor", f"The stats files hold a mistake:\n\n{e}\n\n"
                             f"Correct it in {stats.STATS_DIR} and start the editor again.")
        return 1
    win = EditorWindow()
    win.show()
    signal.signal(signal.SIGINT, signal.SIG_DFL)        # Ctrl+C in the terminal
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
