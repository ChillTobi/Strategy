#!/bin/sh
# Start Wasteland Command from its virtual environment (.venv).
# Runs the standard installation first if the game is not installed yet.
# Extra arguments are passed to the game, e.g.  ./start.sh --quickstart raiders
cd "$(dirname "$0")" || exit 1

if [ ! -x .venv/bin/python ]; then
    echo "Wasteland Command is not installed yet - running the standard installation first."
    sh ./install.sh || exit 1
fi

exec .venv/bin/python main.py "$@"
