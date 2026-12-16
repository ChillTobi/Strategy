#!/bin/sh
# Start Wasteland Command from its virtual environment (.venv).
# Runs the standard installation first if the game is not (completely) installed.
# Extra arguments are passed to the game, e.g.  ./start.sh --quickstart raiders

# change into the game folder, also when started through a symlink
SCRIPT=$0
while [ -L "$SCRIPT" ]; do
    LINK=$(readlink "$SCRIPT")
    case $LINK in
        /*) SCRIPT=$LINK ;;
        *) SCRIPT=$(dirname "$SCRIPT")/$LINK ;;
    esac
done
cd "$(dirname "$SCRIPT")" || exit 1

if [ ! -x .venv/bin/python ] || [ ! -f .venv/.wasteland-installed ]; then
    echo "Wasteland Command is not installed yet - running the standard installation first."
    sh ./install.sh || exit 1
fi

exec .venv/bin/python main.py "$@"
