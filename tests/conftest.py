import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
# keep tests away from the real user directory
os.environ.setdefault("WASTELAND_HOME", os.path.join(os.path.dirname(__file__), ".wasteland_home"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
