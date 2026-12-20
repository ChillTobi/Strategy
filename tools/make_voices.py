"""Record the radio voice lines with eSpeak NG (open source, GPL-3; the audio it
produces is not covered by the GPL).

Writes dry 22050 Hz mono 16-bit WAV files to ``wasteland/assets/voices``; the
game itself adds the field-radio sound (band limit, drive, hiss, squelch,
roger beep) when it builds the sound bank (``wasteland.sound``).

Usage:  python tools/make_voices.py      (needs the ``espeak-ng`` program)
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "wasteland", "assets", "voices")

#: (voice+variant, words per minute, pitch 0-99) - several speakers per faction
SPEAKERS = {
    "coalition": [("en-us+m3", 165, 42), ("en-us+m1", 158, 34), ("en-gb+m4", 168, 46)],
    "raiders": [("en+croak", 172, 24), ("en+m7", 182, 20), ("en-us+m6", 178, 30)],
}

LINES = {
    "coalition": {
        "select": ["Standing by.", "Awaiting orders, commander.", "Unit ready.", "Yes, sir?"],
        "move": ["Moving out.", "Roger, on our way.", "Copy, moving.", "Affirmative."],
        "attack": ["Engaging target!", "Weapons free!", "Target acquired. Firing!", "Open fire!"],
    },
    "raiders": {
        "select": ["Yeah, boss?", "What do you want?", "Ready to roll.", "Talk to me."],
        "move": ["Let's roll!", "Out of my way!", "Moving, moving!", "On it, boss."],
        "attack": ["Burn them down!", "Rip them apart!", "Scrap them all!", "Light them up!"],
    },
}


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    for fac, kinds in LINES.items():
        for kind, lines in kinds.items():
            for i, text in enumerate(lines):
                voice, wpm, pitch = SPEAKERS[fac][i % len(SPEAKERS[fac])]
                path = os.path.join(OUT, f"{fac}_{kind}_{i}.wav")
                subprocess.run(["espeak-ng", "-v", voice, "-s", str(wpm), "-p", str(pitch),
                                "-a", "170", "-w", path, text], check=True)
                print(path, "-", text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
