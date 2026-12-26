#!/bin/sh
# Start the unit editor from the game's virtual environment (.venv).
# Installs the game and the editor's PySide6 first if they are missing.

# change into the game folder, also when started through a symlink
SCRIPT=$0
while [ -L "$SCRIPT" ]; do
    LINK=$(readlink "$SCRIPT")
    case $LINK in
        /*) SCRIPT=$LINK ;;
        *) SCRIPT=$(dirname "$SCRIPT")/$LINK ;;
    esac
done
cd "$(dirname "$SCRIPT")/.." || exit 1

if [ ! -x .venv/bin/python ] || [ ! -f .venv/.wasteland-installed ]; then
    echo "Wasteland Command is not installed yet - running the standard installation first."
    sh ./install.sh || exit 1
fi

if ! .venv/bin/python -c "import PySide6.QtWidgets" 2>/dev/null; then
    echo "Installing the editor's window library (PySide6)."
    .venv/bin/python -m pip install --disable-pip-version-check -r editor/requirements.txt || exit 1
fi

exec .venv/bin/python -m editor "$@"
