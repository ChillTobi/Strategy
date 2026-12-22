"""Section 86: F12 saves a screenshot."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

from test_content_ui import bank  # noqa: F401
from test_v7_front import make_app  # noqa: F401
from wasteland import settings


def _press(app):
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F12, mod=0, unicode=""))
    app.step(1 / 60)
    pygame.event.post(pygame.event.Event(pygame.KEYUP, key=pygame.K_F12, mod=0))
    app.step(1 / 60)


def _shots():
    d = settings.screenshots_dir()
    return sorted(os.path.join(d, f) for f in os.listdir(d))


def test_f12_saves_a_picture_in_the_game_and_in_a_menu(make_app):  # noqa: F811
    app = make_app()
    _press(app)
    assert len(_shots()) == 1
    img = pygame.image.load(_shots()[0])
    assert img.get_size() == app.screen.get_size()
    assert app._shot_note[0].startswith("Screenshot saved")
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F10, mod=0, unicode=""))
    app.step(1 / 60)
    assert app.top is not app.scenes[0] or len(app.scenes) > 1      # the pause menu is open
    _press(app)
    assert len(_shots()) == 2                   # no overwrite within one second


def test_a_failed_screenshot_does_not_stop_the_game(make_app, monkeypatch):  # noqa: F811
    app = make_app()

    def boom(*a):
        raise OSError("disk full")
    monkeypatch.setattr(pygame.image, "save", boom)
    _press(app)
    assert app.running and "failed" in app._shot_note[0]
