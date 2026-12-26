"""The game's look for Qt: its colours, its rusty metal and its unit pictures.

Plates and pictures are drawn by the game's own code (pygame, without a window), so
the editor always looks like the game's menus."""
from __future__ import annotations

import os
from functools import lru_cache

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ["SDL_VIDEODRIVER"] = "dummy"         # (Qt owns the window)
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["SDL_NO_SIGNAL_HANDLERS"] = "1"      # (else Ctrl+C would not end the editor)

import pygame                                                       # noqa: E402
from PySide6.QtCore import QPoint, QRect, Qt                        # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QPolygon   # noqa: E402
from PySide6.QtWidgets import QCheckBox, QComboBox, QFrame, QLabel, QPushButton, QWidget  # noqa: E402

from wasteland import ui_widgets, upgrade_icons                     # noqa: E402
from wasteland.data import FACTIONS                                 # noqa: E402
from wasteland.ui_widgets import Theme                              # noqa: E402


def css(c) -> str:
    return "#%02x%02x%02x" % tuple(c[:3])


def pixmap(surf: pygame.Surface) -> QPixmap:
    w, h = surf.get_size()
    img = QImage(pygame.image.tobytes(surf, "RGBA"), w, h, w * 4, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(img)           # (copies the pixels)


_bank = None


def _sprites():
    global _bank
    if _bank is None:
        pygame.init()
        if pygame.display.get_surface() is None:
            pygame.display.set_mode((1, 1))
        from wasteland.sprites import SpriteBank
        _bank = SpriteBank()
    return _bank


@lru_cache(maxsize=None)
def picture(kind: str, faction: str, role: str, w: int, h: int) -> QPixmap:
    """The sidebar picture of a unit, building or upgrade (empty: it has none)."""
    if kind == "weapons":
        return QPixmap()
    bank = _sprites()
    try:
        if kind == "upgrades":
            return pixmap(upgrade_icons.render(role, faction, (w, h)))
        return pixmap(bank.icon(faction, role, (w, h)))
    except (KeyError, ValueError):
        return QPixmap()


def faction_color(fid: str) -> str:
    return css(FACTIONS[fid].color)


class MetalPanel(QWidget):
    """Background of the window: the riveted plate of the game's menus."""
    _plate = None

    def paintEvent(self, _ev):
        if self._plate is None or self._plate.size() != self.size():
            if not pygame.font.get_init():
                pygame.init()
            self._plate = pixmap(ui_widgets.metal_panel(max(8, self.width()), max(8, self.height())))
            ui_widgets._panel_cache.clear()     # (else every size of the window stays there)
        QPainter(self).drawPixmap(0, 0, self._plate)


class Inset(QFrame):
    """A dark field sunk into the metal."""


class Title(QLabel):
    """Title strip with the amber line below it."""

    def paintEvent(self, ev):
        super().paintEvent(ev)
        p = QPainter(self)
        p.setPen(QColor(*Theme.AMBER_DIM))
        p.drawLine(8, self.height() - 6, self.width() - 9, self.height() - 6)


class MetalButton(QPushButton):
    """The big buttons of the menus: metal with four rivets."""

    def paintEvent(self, ev):
        super().paintEvent(ev)
        p = QPainter(self)
        p.setPen(QPen(QColor(*(Theme.EDGE_HI if self.isEnabled() else Theme.PANEL_LIGHT))))
        for x in (5, self.width() - 6):
            for y in (5, self.height() - 6):
                p.setBrush(QColor(*Theme.PANEL_DARK))
                p.drawEllipse(QPoint(x, y), 1, 1)


class Switch(QCheckBox):
    """The ON / OFF switch of the menus."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(92, 24)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def paintEvent(self, _ev):
        p = QPainter(self)
        on = self.isChecked()
        box = QRect(0, 1, 46, 21)
        p.fillRect(box, QColor(*(Theme.AMBER_DIM if on else Theme.INSET)))
        p.setPen(QColor(*(Theme.AMBER if self.hasFocus() else Theme.PANEL_LIGHT)))
        p.drawRect(box)
        p.fillRect(QRect(30 if on else 2, 3, 15, 18), QColor(*Theme.EDGE_HI))
        p.setPen(QColor(*(Theme.AMBER if on else Theme.TEXT_DIM)))
        f = self.font()
        f.setBold(True)
        p.setFont(f)
        p.drawText(QRect(54, 0, 38, 24), Qt.AlignmentFlag.AlignVCenter, "ON" if on else "OFF")


class Combo(QComboBox):
    """Drop-down list with the game's amber arrow; the mouse wheel scrolls the page
    instead of changing the value."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def wheelEvent(self, ev):
        ev.ignore()

    def paintEvent(self, ev):
        super().paintEvent(ev)
        p = QPainter(self)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(*Theme.AMBER))
        x, y = self.width() - 18, self.height() // 2 - 3
        p.drawPolygon(QPolygon([QPoint(x, y), QPoint(x + 11, y), QPoint(x + 5, y + 6)]))


def stylesheet() -> str:
    T = Theme
    c = {k.lower(): css(v) for k, v in vars(T).items() if k.isupper()}
    return """
* {{ font-family: "DejaVu Sans", "Liberation Sans", Arial, Helvetica; font-size: 13px; color: {text}; }}
QMainWindow, QDialog, QMessageBox {{ background: {panel_dark}; }}
QToolTip {{ background: {panel_dark}; color: {text}; border: 1px solid {amber_dim}; padding: 5px; }}
Title {{ background: {inset}; border: 1px solid {panel_light}; color: {amber}; font-size: 21px;
        font-weight: bold; padding-bottom: 4px; }}
Inset {{ background: {inset}; border: 1px solid; border-color: {edge_lo} {panel_light} {panel_light} {edge_lo}; }}
QLabel#dim, QLabel#help {{ color: {text_dim}; }}
QLabel#help {{ font-size: 11px; }}
QLabel#head {{ color: {amber_dim}; font-weight: bold; font-size: 12px; }}
QLabel#name {{ color: {amber}; font-size: 19px; font-weight: bold; }}
QLabel#good {{ color: {good}; }}
QLabel#bad {{ color: {bad}; font-weight: bold; }}
QLabel#warn {{ color: {warn}; }}
QLabel[changed="true"] {{ color: {amber}; font-weight: bold; }}
QPushButton {{ background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {panel_light}, stop:0.15 {panel}, stop:1 {panel_dark});
        border: 1px solid; border-color: {edge_hi} {edge_lo} {edge_lo} {edge_hi}; padding: 6px 14px; font-weight: bold; }}
QPushButton:hover, QPushButton:focus {{ color: {amber_glow}; border-color: {amber_dim}; }}
QPushButton:pressed {{ background: {panel_dark}; }}
QPushButton:disabled {{ color: {text_disabled}; }}
QPushButton#go {{ color: {amber}; font-size: 16px; }}
QPushButton#go:disabled {{ color: {text_disabled}; }}
QPushButton[seg="true"] {{ background: {inset}; border: 1px solid {panel_light}; color: {text_dim};
        font-weight: normal; padding: 7px 16px; }}
QPushButton[seg="true"]:hover, QPushButton[seg="true"]:focus {{ color: {text}; }}
QPushButton[seg="true"]:checked {{ background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {rust_dark}, stop:1 {rust});
        border: 2px solid {amber}; color: {amber_glow}; font-weight: bold; }}
QPushButton#link {{ background: transparent; border: none; border-left: 2px solid {amber_dim}; color: {info};
        text-align: left; padding: 3px 8px; font-weight: normal; }}
QPushButton#link:hover, QPushButton#link:focus {{ color: {amber_glow}; border-left-color: {amber}; }}
QPushButton#reset {{ padding: 2px 6px; font-size: 11px; color: {amber}; }}
QPushButton#pick {{ background: {inset}; text-align: left; font-weight: normal; border: 1px solid {panel_light}; padding: 5px 8px; }}
QLineEdit, QPlainTextEdit, QComboBox {{ background: {inset}; border: 1px solid {panel_light}; padding: 4px 7px;
        selection-background-color: {rust}; selection-color: {amber_glow}; }}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus {{ border: 1px solid {amber}; }}
QLineEdit[bad="true"] {{ border: 1px solid {bad}; color: {bad}; }}
QLineEdit:read-only {{ color: {text_dim}; background: {panel_dark}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox::down-arrow {{ image: none; }}
QComboBox QAbstractItemView, QListWidget {{ background: {inset}; border: 1px solid {amber_dim};
        selection-background-color: {rust}; selection-color: {amber_glow}; outline: 0; }}
QListWidget::item {{ padding: 3px; }}
QListView::indicator {{ width: 13px; height: 13px; border: 1px solid {panel_light}; background: {inset}; }}
QListView::indicator:checked {{ background: {amber}; }}
QTableView {{ background: transparent; border: none; gridline-color: {panel_dark}; outline: 0;
        alternate-background-color: #1b1916; selection-background-color: {rust_dark}; selection-color: {amber_glow}; }}
QTableView::item:focus {{ border: 1px solid {amber}; }}
QTableView::item {{ padding: 0 4px; }}
QTableView QLineEdit {{ padding: 0 3px; border: 1px solid {amber}; }}
QHeaderView {{ background: {panel_dark}; }}
QHeaderView::section {{ background: {panel_dark}; color: {amber_dim}; border: none; font-size: 12px;
        border-right: 1px solid {inset}; border-bottom: 1px solid {amber_dim}; padding: 6px 2px; font-weight: bold; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: {inset}; width: 14px; margin: 0; }}
QScrollBar:horizontal {{ background: {inset}; height: 14px; margin: 0; }}
QScrollBar::handle {{ background: {panel}; border: 1px solid {panel_light}; min-height: 28px; min-width: 28px; }}
QScrollBar::handle:hover {{ background: {amber_dim}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
QSplitter::handle {{ background: transparent; }}
""".format(**c)
