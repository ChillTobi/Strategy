#!/bin/sh
# Standard installation of Wasteland Command on Linux:
# creates the virtual environment .venv and installs the dependencies into it.
# Extra arguments are passed to install.py, e.g.  ./install.sh --exe   (see --help)

# change into the game folder, also when started through a symlink
SCRIPT=$0
while [ -L "$SCRIPT" ]; do
    LINK=$(readlink "$SCRIPT")
    case $LINK in
        /*) SCRIPT=$LINK ;;
        *) SCRIPT=$(dirname "$SCRIPT")/$LINK ;;
    esac
done
WASTELAND_CALLER_CWD=${WASTELAND_CALLER_CWD:-$PWD}
export WASTELAND_CALLER_CWD
cd "$(dirname "$SCRIPT")" || exit 1

# newest suitable Python 3.10+ (python3 first, it is what most systems provide)
PYTHON=""
for candidate in python3 python3.14 python3.13 python3.12 python3.11 python3.10 python; do
    if command -v "$candidate" >/dev/null 2>&1 &&
       "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        PYTHON="$candidate"
        break
    fi
done
if [ -z "$PYTHON" ]; then
    echo "Python 3.10 or newer was not found." >&2
    echo "Install it with your package manager, e.g.  sudo apt install python3 python3-venv" >&2
    exit 1
fi

exec "$PYTHON" install.py "$@"
