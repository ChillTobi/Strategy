"""The MAPS page of the editor: tools on the left, the map, its state on the right."""
from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile
from functools import partial
from typing import Dict, List, Optional

import shiboken6
from PySide6.QtCore import QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QPushButton, QScrollArea, QVBoxLayout, QWidget)

from wasteland import custommap as cm
from wasteland import data
from wasteland.custommap import MapError, MapSource
from wasteland.preview import render_preview
from wasteland.settings import (MAP_SIZES, MAP_TYPE_NAMES, MAP_TYPES, WATER_LEVELS, WATER_NAMES, max_players)
from wasteland.ui_widgets import Theme

from . import look, mapdoc
from .look import Combo, Inset, MetalButton
from .mapdoc import BRUSHES, FILL, MapDocument, brush, line
from .mapview import MapView, icons, owner_look

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: (tool, label, what it does), by group
TOOLS = (
    ("CHANGE", (
        ("move", "Move", "Drag an object to another place."),
        ("erase", "Erase", "Takes away objects, scenery, ramps and rails. The ground stays."))),
    ("PLAYERS", (
        ("start", "Start", "Where a player's main building stands. The first one is yours."),
        ("building", "Building", "A building the player has from the beginning. Choose it and its player below."),
        ("unit", "Unit", "A unit the player has from the beginning. Choose it and its player below."))),
    ("OIL", (
        ("oil", "Oil field", "For an oil rig. Harvesters can also collect here without one."),
        ("oil_deep", "Deep oil", "An oil field that always needs a rig."),
        ("oil_rich", "Rich oil", "Twice the oil, and it flows faster."),
        ("oil_sea", "Sea oil", "For an oil rig at sea. Paint water first: it needs 4 x 4 tiles of it."),
        ("barrel", "Oil barrel", "Harvesters and tankers can load it. Explodes when it is shot at."))),
    ("GROUND", (
        ("sand", "Sand", "Open ground to drive and build on. A little slower than dirt or rock."),
        ("dirt", "Dirt", "Open ground to drive and build on."),
        ("rock", "Rock", "Open, stony ground to drive and build on."),
        ("road", "Road", "Ground units are faster here."),
        ("rubble", "Rubble", "The remains of a city: slows ground units down."),
        ("water", "Water", "Ships only. Ground units need a bridge or a ford."),
        ("ford", "Ford", "Shallow water: ground units and ships both pass, nobody can build."),
        ("mountain", "Mountain", "Only aircraft get past."))),
    ("SCENERY", (
        ("dunes", "Dunes", "Slow ground units down. For sand, dirt and rock."),
        ("forest", "Dead forest", "Slows ground units down. For sand, dirt and rock."),
        ("wrecks", "Wrecks", "Slow ground units down the most. For sand, dirt and rock."))),
    ("HEIGHT", (
        ("plateau", "Plateau", "High ground with cliffs all round. Units need a ramp to get up."),
        ("high", "Second level", "A plateau on a plateau. Leave three tiles to the edge of the lower one for a ramp."),
        ("ramp", "Ramp", "Click on the straight edge of a plateau."),
        ("flat", "Flatten", "Back to level ground."))),
    ("OBJECTS", (
        ("ruin", "Ruin", "A wrecked building. The game makes a few of them forts that infantry can enter."),
        ("landmark", "Landmark", "A compound of the old world that infantry can take."),
        ("bridge", "Bridge", "Click on water up to 8 tiles wide."),
        ("rail", "Railway", "Drag to lay tracks. Ground units are faster on them."))),
)
TEXTS = {t: (label, tip) for _g, tools in TOOLS for t, label, tip in tools}

#: tools that are a stamp of the document with a fixed option
FIXED = {"oil": ("oil", "normal"), "oil_deep": ("oil", "deep"), "oil_rich": ("oil", "rich"),
         "oil_sea": ("oil", "sea")}
OIL_NAMES = {"normal": "normal", "deep": "deep", "rich": "rich", "sea": "sea"}
OPTIONS = {
    "barrel": ("Oil", ((200, "200"), (500, "500"), (800, "800"), (1000, "1000")), ""),
    "ruin": ("Tiles", tuple((s, f"{s[0]} x {s[1]}") for s in mapdoc.RUINS), ""),
    "landmark": ("Kind", (("military", "Military base"), ("hospital", "Hospital"), ("airport", "Airport"),
                          ("station", "Train station"), ("nuclear", "Nuclear plant")), ""),
    "bridge": ("Lanes", ((1, "1"), (2, "2")), ""),
}
KIND_NAMES = {"starts": "start", "oil": "oil field", "barrels": "oil barrel", "ruins": "ruin",
              "landmarks": "landmark", "bridges": "bridge", "buildings": "building", "units": "unit"}


def role_name(kind: str, role: str) -> str:
    """The names of a unit or building in both factions."""
    defs = [(f, (data.unit_def if kind == "unit" else data.building_def)(f, role)) for f in data.FACTION_IDS]
    have = [(f, d) for f, d in defs if d.available]
    if len(have) == 1:
        return f"{have[0][1].name} ({data.FACTIONS[have[0][0]].name} only)"
    return " / ".join(dict.fromkeys(d.name for _f, d in have))


def _head(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("head")
    return lab


def _dim(text: str = "") -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("dim")
    lab.setWordWrap(True)
    return lab


class Minimap(QWidget):
    """The game's preview of the map with the visible part; a click goes there."""
    clicked = Signal(float, float)

    def __init__(self, view: MapView):
        super().__init__()
        self.view = view
        self.setFixedSize(260, 260)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pix = None

    def show_map(self, m) -> None:
        self.pix = look.pixmap(render_preview(m, self.width()))
        self.update()

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(*Theme.INSET))
        if self.pix is None:
            return
        p.drawPixmap(0, 0, self.pix)
        k = self.width() / self.view.map.width
        x, y, w, h = self.view.shown()
        p.setPen(QPen(QColor(*Theme.AMBER_GLOW), 1))
        p.drawRect(QRectF(x * k, y * k, w * k, h * k).intersected(QRectF(0, 0, self.width() - 1, self.height() - 1)))

    def _go(self, ev) -> None:
        if self.view.map is not None:
            k = self.view.map.width / self.width()
            self.clicked.emit(ev.position().x() * k, ev.position().y() * k)

    def mousePressEvent(self, ev):
        self._go(ev)

    def mouseMoveEvent(self, ev):
        self._go(ev)


def _combo(options, value=None) -> Combo:
    c = Combo()
    for v, label in options:
        c.addItem(label, v)
    if value is not None:
        c.setCurrentIndex(max(0, c.findData(value)))
    return c


class NewMapDialog(QDialog):
    """Name, size and what the new map starts from."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("New map")
        self.setMinimumWidth(440)
        grid = QGridLayout(self)
        grid.setContentsMargins(18, 16, 18, 16)
        grid.setVerticalSpacing(9)
        self.name = QLineEdit(maxLength=cm.MAX_NAME, placeholderText="for example River Crossing")
        self.size_c = _combo([(n, f"{k.title()} {n} x {n} - up to {max_players(n)} players")
                              for k, n in MAP_SIZES.items()], 96)
        self.kind = _combo((("random", "A generated map"), ("empty", "Empty sand")))
        self.players = _combo([(n, str(n)) for n in range(2, 7)])
        self.type = _combo([(t, MAP_TYPE_NAMES[t]) for t in MAP_TYPES], "mixed")
        self.water = _combo([(w, WATER_NAMES.get(w, w.title())) for w in WATER_LEVELS], "normal")
        self.seed = QLineEdit(str(random.randrange(1, 999999)), maxLength=9)
        row = QHBoxLayout()
        row.addWidget(self.seed, 1)
        roll = QPushButton("ROLL")
        roll.setAutoDefault(False)
        roll.clicked.connect(lambda: self.seed.setText(str(random.randrange(1, 999999))))
        row.addWidget(roll)
        self._random: List[QWidget] = []
        for i, (text, w) in enumerate((("Name", self.name), ("Size", self.size_c), ("Start from", self.kind),
                                       ("Players", self.players), ("Map type", self.type),
                                       ("Water", self.water), ("Seed", row))):
            lab = QLabel(text)
            grid.addWidget(lab, i, 0)
            if isinstance(w, QWidget):
                grid.addWidget(w, i, 1)
            else:
                grid.addLayout(w, i, 1)
            if i > 2:
                self._random += [lab] + ([w] if isinstance(w, QWidget) else [self.seed, roll])
        note = _dim("A generated map is a good start: change whatever you like on it afterwards.")
        grid.addWidget(note, 7, 0, 1, 2)
        foot = QHBoxLayout()
        no, yes = MetalButton("CANCEL"), MetalButton("CREATE")
        yes.setObjectName("go")
        yes.setDefault(True)
        no.clicked.connect(self.reject)
        yes.clicked.connect(self.accept)
        foot.addWidget(no)
        foot.addStretch()
        foot.addWidget(yes)
        grid.addLayout(foot, 8, 0, 1, 2)
        grid.setColumnStretch(1, 1)
        self.kind.currentIndexChanged.connect(self._sync)
        self.size_c.currentIndexChanged.connect(self._sync)
        self._sync()

    def _sync(self, *_a) -> None:
        for w in self._random:
            w.setEnabled(self.kind.currentData() == "random")
        top, now = max_players(self.size_c.currentData()), self.players.currentData()
        self.players.clear()
        for n in range(2, top + 1):
            self.players.addItem(str(n), n)
        self.players.setCurrentIndex(max(0, self.players.findData(min(now or 2, top))))


class OpenMapDialog(QDialog):
    """The maps in the maps folder with their pictures."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Load a map")
        self.resize(560, 480)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        self.list = QListWidget()
        self.list.setIconSize(QSize(72, 72))
        look._sprites()
        for path in cm.map_files() + cm.map_files(cm.SHIPPED_DIR):
            it = QListWidgetItem()
            try:
                s = MapSource.load(path)
                n = len(s.starts)
                it.setText(f"{s.name}\n{cm.size_name(s.size).title()} {s.size} x {s.size}  -  "
                           + (f"{n} players" if n >= 2 else "not playable yet")
                           + ("  -  comes with the game" if cm.is_shipped(path) else ""))
                it.setIcon(QIcon(look.pixmap(render_preview(s.build(), 72))))
                it.setData(Qt.ItemDataRole.UserRole, path)
            except MapError as e:
                it.setText(f"{os.path.basename(path)}\nCannot be used: {e}")
                it.setFlags(Qt.ItemFlag.NoItemFlags)
            self.list.addItem(it)
        self.list.itemDoubleClicked.connect(lambda _it: self._take())
        lay.addWidget(self.list, 1)
        lay.addWidget(_dim("Changes to a map that comes with the game are saved as your own copy.\n"
                           "Your maps: " + cm.maps_dir() + "\nCopy a map file there to use it, for example one from a friend."))
        foot = QHBoxLayout()
        folder, no, yes = MetalButton("SHOW FOLDER"), MetalButton("CANCEL"), MetalButton("LOAD")
        yes.setObjectName("go")
        yes.setDefault(True)
        folder.setAutoDefault(False)
        folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(cm.maps_dir())))
        no.clicked.connect(self.reject)
        yes.clicked.connect(self._take)
        foot.addWidget(folder)
        foot.addStretch()
        foot.addWidget(no)
        foot.addWidget(yes)
        lay.addLayout(foot)
        self.path: Optional[str] = None
        if self.list.count():
            self.list.setCurrentRow(0)

    def _take(self) -> None:
        it = self.list.currentItem()
        if it is not None and it.data(Qt.ItemDataRole.UserRole):
            self.path = it.data(Qt.ItemDataRole.UserRole)
            self.accept()


class MapPage(QWidget):
    """Everything about maps; the window's UNDO, REDO and SAVE come here while it is shown."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.doc = MapDocument()
        self.tool = "sand"
        self.size_ = 3
        self.option: Dict[str, object] = {t: o[1][0][0] for t, o in OPTIONS.items()}
        self.option["bridge"] = 2
        self.role = {"unit": "soldier", "building": "power_plant"}
        self.owner = 0                      # number of the start the next unit or building is for
        self.quarter = 0                    # how a landmark is turned
        self._mouse = (-99, -99)
        self._last = None                   # last tile of the stroke
        self._track: List[tuple] = []       # tiles of a railway being laid
        self._held = None                   # (list, object, tile it was taken at)
        self._game = None
        self.problems: list = []
        self._check = QTimer(self, singleShot=True, interval=350)
        self._check.timeout.connect(self._show_problems)
        self._build()
        self._ready = False

    # -- construction -------------------------------------------------------------------
    def _build(self) -> None:
        main = QHBoxLayout(self)
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(10)

        left = Inset()
        left.setFixedWidth(262)
        lay = QVBoxLayout(left)
        lay.setContentsMargins(8, 8, 4, 8)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        self.palette_ = QVBoxLayout(inner)
        self.palette_.setContentsMargins(0, 0, 4, 0)
        self.palette_.setSpacing(4)
        area.setWidget(inner)
        lay.addWidget(area, 1)
        self.options = QWidget()
        self.options_lay = QVBoxLayout(self.options)
        self.options_lay.setContentsMargins(2, 6, 4, 0)
        lay.addWidget(self.options)
        main.addWidget(left)

        mid = QVBoxLayout()
        mid.setSpacing(8)
        bar = QHBoxLayout()
        self.try_b = MetalButton("TRY IT")
        self.try_b.setToolTip("Start the game on this map, against computer players. Nothing needs to be saved.")
        self.try_b.clicked.connect(lambda _c=False: self.try_it())
        bar.addWidget(self.try_b)
        bar.addSpacing(14)
        bar.addWidget(QLabel("Symmetry"))
        row, self.sym_group = self.win._segments(((1, "Off"), (2, "2"), (4, "4")), self._set_symmetry)
        for b, tip in zip(self.sym_group.buttons(), (
                "Every change only happens where you make it.",
                "Every change is repeated on the opposite side: fair for two players.",
                "Every change is repeated in all four corners: fair for four players.")):
            b.setMinimumWidth(48)
            b.setToolTip(tip)
        self.sym_group.buttons()[0].setChecked(True)
        bar.addLayout(row)
        bar.addStretch()
        bar.addWidget(QLabel("Grid"))
        self.grid_s = look.Switch()
        self.grid_s.clicked.connect(self._set_grid)
        bar.addWidget(self.grid_s)
        for text, tip, f in (("-", "Zoom out (mouse wheel)", lambda: self.view.step_zoom(-1)),
                             ("+", "Zoom in (mouse wheel)", lambda: self.view.step_zoom(1)),
                             ("ALL", "Show the whole map", lambda: self.view.fit())):
            b = MetalButton(text)
            b.setToolTip(tip)
            b.setFixedWidth(56 if len(text) > 1 else 38)
            b.setStyleSheet("padding: 6px 2px;")
            b.clicked.connect(lambda _c=False, f=f: f())
            bar.addWidget(b)
        mid.addLayout(bar)
        box = Inset()
        inner = QVBoxLayout(box)
        inner.setContentsMargins(1, 1, 1, 1)
        self.view = v = MapView()
        v.pressed.connect(self._press)
        v.dragged.connect(self._drag)
        v.released.connect(self._release)
        v.hovered.connect(self._hover)
        inner.addWidget(v)
        mid.addWidget(box, 1)
        self.where = _dim()
        self.where.setFixedHeight(18)
        self.where.setWordWrap(False)
        mid.addWidget(self.where)
        main.addLayout(mid, 1)

        right = Inset()
        right.setFixedWidth(286)
        lay = QVBoxLayout(right)
        lay.setContentsMargins(12, 12, 12, 10)
        lay.addWidget(_head("NAME"))
        self.name = QLineEdit(maxLength=cm.MAX_NAME, placeholderText="Give the map a name")
        self.name.editingFinished.connect(self._renamed)
        lay.addWidget(self.name)
        lay.addWidget(_head("SIZE"))
        self.size_c = _combo([(n, f"{k.title()}  {n} x {n}") for k, n in MAP_SIZES.items()])
        self.size_c.setToolTip("Changes the size of this map. The middle stays the middle; a smaller map loses its edges.")
        self.size_c.activated.connect(lambda _i: self._resize(self.size_c.currentData()))
        lay.addWidget(self.size_c)
        self.info = _dim()
        lay.addWidget(self.info)
        self.mini = Minimap(v)
        self.mini.clicked.connect(v.centre)
        v.scrolled.connect(self.mini.update)
        lay.addWidget(self.mini)
        self.type_c = _combo([(t, MAP_TYPE_NAMES[t]) for t in MAP_TYPES])
        self.type_c.activated.connect(lambda _i: self._info(map_type=self.type_c.currentData()))
        look_b = QPushButton("OTHER LOOK")
        look_b.setToolTip("Roll the colours, stones and small things of the ground anew. The map stays the same.")
        look_b.clicked.connect(lambda: self._info(seed=random.randrange(1, 10 ** 6)))
        row = QHBoxLayout()
        self.type_c.setToolTip("Colours and small things on the ground")
        row.addWidget(self.type_c, 1)
        row.addWidget(look_b)
        lay.addLayout(row)
        lay.addSpacing(4)
        lay.addWidget(_head("CHECK"))
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.checks = QWidget()
        self.checks_lay = QVBoxLayout(self.checks)
        self.checks_lay.setContentsMargins(0, 0, 4, 0)
        area.setWidget(self.checks)
        lay.addWidget(area, 1)
        main.addWidget(right)
        for key, f in (("[", lambda: self._step_size(-1)), ("]", lambda: self._step_size(1)),
                       ("R", self._turn), ("G", self.grid_s.click)):
            QShortcut(QKeySequence(key), self.view, activated=f, context=Qt.ShortcutContext.WidgetShortcut)

    def _tools(self) -> None:
        """The palette (once: its pictures take a moment)."""
        pics = icons()
        self.tool_group = QButtonGroup(self)
        self.tool_b = {}
        for title, tools in TOOLS:
            self.palette_.addWidget(_head(title))
            grid = QGridLayout()
            grid.setSpacing(4)
            for i, (t, label, tip) in enumerate(tools):
                b = QPushButton(label)
                b.setCheckable(True)
                b.setProperty("seg", True)
                b.setStyleSheet("text-align: left; padding: 2px 4px; font-size: 11px;")
                b.setIcon(QIcon(pics[t]))
                b.setIconSize(QSize(30, 30))
                b.setFixedHeight(38)
                b.setToolTip(tip)
                b.setCursor(Qt.CursorShape.PointingHandCursor)
                b.clicked.connect(partial(self.choose, t))
                self.tool_group.addButton(b)
                self.tool_b[t] = b
                grid.addWidget(b, i // 2, i % 2)
            self.palette_.addLayout(grid)
            self.palette_.addSpacing(4)
        self.palette_.addStretch()

    def enter(self) -> None:
        """The page comes up."""
        if not self._ready:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self._tools()
                self._ready = True
                self.choose(self.tool)
                self.show_map()
            finally:
                QApplication.restoreOverrideCursor()
        self.refresh()

    # -- tools --------------------------------------------------------------------------------
    def choose(self, tool: str, *_a) -> None:
        self.tool = tool
        self.tool_b[tool].setChecked(True)
        self._options()
        self._hover(*self._mouse)
        self.refresh()

    def _options(self) -> None:
        """What the chosen tool can be set to."""
        lay = self.options_lay
        while lay.count():
            w = lay.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.deleteLater()
        if self.tool in BRUSHES:
            lay.addWidget(_head("BRUSH (keys [ and ])"))
            box = QWidget()
            row, self.size_group = self.win._segments(
                [(s, str(s)) for s in mapdoc.SIZES] + [(FILL, "FILL")], self._set_size)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(2)
            for b in self.size_group.buttons():
                b.setMinimumWidth(0)
                b.setStyleSheet("padding: 5px 5px; font-size: 11px;")
                b.setChecked(b.key == self.size_)
                if b.key == FILL:
                    b.setToolTip("Fill all connected ground of the same kind")
            box.setLayout(row)
            lay.addWidget(box)
        elif self.tool in self.role:
            self._role_options(lay)
        elif self.tool in OPTIONS:
            label, opts, tip = OPTIONS[self.tool]
            lay.addWidget(_head(label.upper()))
            c = _combo(opts)
            c.setCurrentIndex([v for v, _t in opts].index(self.option[self.tool]))
            t = self.tool
            c.activated.connect(lambda i, t=t, opts=opts: self._set_option(t, opts[i][0]))
            lay.addWidget(c)
            if tip:
                lay.addWidget(_dim(tip))
            if t == "landmark":
                b = QPushButton("TURN (key R)")
                b.setToolTip("Train stations turn by quarters, airports half way round. The others stay as they are.")
                b.clicked.connect(self._turn)
                lay.addWidget(b)

    def _role_options(self, lay) -> None:
        """Whose unit or building, and which one (a list with pictures)."""
        t = self.tool
        lay.addWidget(_head("FOR PLAYER (number of the start)"))
        box = QWidget()
        n = max(2, len(self.doc.src.starts))
        self.owner = min(self.owner, n - 1)
        row, self.owner_group = self.win._segments([(i, str(i + 1)) for i in range(n)], self._set_owner)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        for b in self.owner_group.buttons():
            b.setMinimumWidth(0)
            b.setStyleSheet("padding: 5px 5px; font-size: 11px;")
            b.setChecked(b.key == self.owner)
        box.setLayout(row)
        lay.addWidget(box)
        lay.addWidget(_head(t.upper()))
        lst = QListWidget()
        lst.setIconSize(QSize(48, 32))
        lst.setFixedHeight(230)
        lst.setWordWrap(True)
        lst.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lst.setStyleSheet("font-size: 11px;")
        for role in cm.UNIT_ROLES if t == "unit" else cm.BUILDING_ROLES:
            fid, _col = owner_look(data.unit_def if t == "unit" else data.building_def, role, self.owner)
            pix = look.picture(t + "s", fid, role, 48, 32)
            icon = QIcon(pix)
            icon.addPixmap(pix, QIcon.Mode.Selected)        # (Qt would tint it blue)
            it = QListWidgetItem(icon, role_name(t, role))
            it.setData(Qt.ItemDataRole.UserRole, role)
            it.setToolTip(role_name(t, role))
            lst.addItem(it)
            if role == self.role[t]:
                lst.setCurrentItem(it)
        lst.currentItemChanged.connect(lambda it, _old, t=t: self._set_role(t, it.data(Qt.ItemDataRole.UserRole)))
        lay.addWidget(lst)
        QTimer.singleShot(0, lambda: lst.scrollToItem(lst.currentItem()) if shiboken6.isValid(lst) else None)

    def _set_owner(self, k, *_a) -> None:
        self.owner = k
        self._hover(*self._mouse)

    def _set_role(self, tool: str, role: str) -> None:
        self.role[tool] = role
        self._hover(*self._mouse)

    def _is_wall(self) -> bool:
        return self.tool == "building" and self.role["building"] in cm.WALLS

    def _resize(self, size: int) -> None:
        self._flush()
        if size == self.doc.src.size:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            lost = self.doc.resize(size)
            self.show_map()
        finally:
            QApplication.restoreOverrideCursor()
        self.refresh()
        self.win.say(f"The map is {size} x {size} now." + (
            f" {lost} object{'s' if lost > 1 else ''} at the edge did not fit and went. UNDO brings them back."
            if lost else ""), "warn" if lost else "good")

    def _set_size(self, k, *_a) -> None:
        self.size_ = k
        self._hover(*self._mouse)

    def _step_size(self, d: int) -> None:
        if self.tool in BRUSHES:
            i = mapdoc.SIZES.index(self.size_) if self.size_ in mapdoc.SIZES else len(mapdoc.SIZES)
            self.size_ = mapdoc.SIZES[max(0, min(len(mapdoc.SIZES) - 1, i + d))]
            for b in self.size_group.buttons():
                b.setChecked(b.key == self.size_)
            self._hover(*self._mouse)

    def _set_option(self, tool: str, v) -> None:
        self.option[tool] = v
        self._hover(*self._mouse)

    def _turn(self) -> None:
        self.quarter = (self.quarter + (2 if self.option["landmark"] == "airport" else 1)) % 4
        self._hover(*self._mouse)

    def _opt(self):
        v = self.option.get(self.tool)
        if self.tool in FIXED:
            return FIXED[self.tool][1]
        if self.tool in self.role:
            return self.role[self.tool], self.owner
        return (v, self.quarter) if self.tool == "landmark" else v

    def _stamp(self) -> str:
        """The document's name of the chosen tool."""
        return FIXED[self.tool][0] if self.tool in FIXED else self.tool

    def _set_symmetry(self, k, *_a) -> None:
        self.doc.symmetry = k
        self._hover(*self._mouse)

    def _set_grid(self, on: bool) -> None:
        self.view.grid = on
        self.view.update()

    # -- mouse ----------------------------------------------------------------------------------
    def _press(self, x: int, y: int) -> None:
        self._flush()
        t = self.tool
        if t in BRUSHES:
            if self.size_ == FILL:
                self._wet(self.doc.area(t, x, y), t)
                self._release()
            else:
                self._last = (x, y)
                self._wet(brush(x, y, self.size_), t)
        elif t == "rail" or self._is_wall():
            self._last = (x, y)
            self._track = [(x, y)]
            self.view.wet = [(self._track, t)]
        elif t == "move":
            f = self.doc.grab(x, y)
            self._held = (*f, (x, y)) if f else None
            if f is None:
                self.win.say("There is nothing to move here.", "warn")
        else:
            self._done(self.doc.stamp(self._stamp(), x, y, self._opt()))
            if t == "start" and self.doc.src.starts:
                self.owner = len(self.doc.src.starts) - 1       # (what is placed next is his)
        self._hover(x, y)

    def _wet(self, tiles, tool: str) -> None:
        got = self.doc.paint(tool, tiles)
        if got:
            self.view.wet.append((got, tool))
            self.view.update()

    def _drag(self, x: int, y: int) -> None:
        if self._last is None or (x, y) == self._last:
            return
        way = line(self._last, (x, y))[1:]
        self._last = (x, y)
        if self._track:
            self._track += way
            self.view.update()
        else:
            self._wet(dict.fromkeys(t for a, b in way for t in brush(a, b, self.size_)), self.tool)

    def _release(self) -> None:
        t, self._last = self.tool, None
        if t in BRUSHES:
            if self.view.wet:
                QTimer.singleShot(0, lambda: self._done(self.doc.end()))
        elif self._track:
            track, self._track = self._track, []
            self._done(self.doc.rail(track) if t == "rail" else
                       self.doc.wall(self.role["building"], self.owner, track))
        elif self._held is not None:
            kind, it, (x0, y0) = self._held
            self._held = None
            self._done(self.doc.move(kind, it, self._mouse[0] - x0, self._mouse[1] - y0))

    def _done(self, changed: bool) -> None:
        """A step is over: show it and what the tool had to say."""
        if changed:
            self.show_map()
        else:
            self.view.wet = []
        self._hover(*self._mouse)
        self.refresh()
        if self.doc.message:
            self.win.say(self.doc.message, "warn")
            self.doc.message = ""

    def _hover(self, x: int, y: int) -> None:
        """Show what a click here would do."""
        self._mouse = (x, y)
        d, n, t = self.doc, self.doc.src.size, self.tool
        rects: list = []
        inside = 0 <= x < n and 0 <= y < n
        if self._held is not None:
            kind, it, (x0, y0) = self._held
            rects = [d.src.rect(kind, d.moved(kind, it, x - x0, y - y0))]
        elif not inside:
            pass
        elif t in BRUSHES:
            k = max(1, self.size_)
            rects = d.copies((x - (k - 1) // 2, y - (k - 1) // 2, k, k))
        elif t == "move":
            f = d.grab(x, y)
            rects = [d.src.rect(*f)] if f else []
        elif t == "ramp":
            r = d.ramp_at(x, y)
            rects = [(a, b, 1, 1) for a, b in r]
        elif t == "rail":
            rects = d.copies((x, y, 1, 1))
        else:
            it = d.item(self._stamp(), x, y, self._opt())
            rects = d.copies(d.src.rect(*it)) if it else []
        self.view.outline = [(r, i == 0) for i, r in enumerate(rects)][::-1]
        self.view.update()
        self.where.setText(self._what(x, y) if inside else
                           "Mouse wheel: zoom.  Right mouse button or arrow keys: move the map.")

    def _what(self, x: int, y: int) -> str:
        s = self.doc.src
        i = y * s.size + x
        ground = next(k for k, v in mapdoc.GROUND.items() if v == s.ground[i])
        parts = [f"{x}, {y}", TEXTS["ford" if s.fords[i] else ground][0]]
        parts += [TEXTS[k][0] for k, v in mapdoc.SCENERY.items() if s.scenery[i] == v]
        if s.levels[i]:
            parts.append(f"height {s.levels[i]}")
        for kind, it in s.at(x, y):
            text = KIND_NAMES[kind]
            if kind == "starts":
                text += f" {s.starts.index(it) + 1}"
            elif kind == "oil":
                text = OIL_NAMES["deep" if it[3] else it[2]] + " " + text
            elif kind == "landmarks":
                text = dict(OPTIONS["landmark"][1])[it[0]].lower()
            elif kind in ("buildings", "units"):
                text = f"{role_name(kind[:-1], it[2])} of player {it[3] + 1}"
            elif kind == "barrels":
                text += f" with {it[2]}"
            parts.append(text)
        return "  -  ".join(parts)

    # -- the map ------------------------------------------------------------------------------------
    def show_map(self) -> None:
        m = self.doc.build()
        self.view.show_map(m)
        self.mini.show_map(m)
        self._check.start()

    def _flush(self) -> None:
        """Finish a stroke that is still open and a name being typed."""
        if self._track:
            self._track, self._last, self.view.wet = [], None, []
        if self.view.wet:
            self._done(self.doc.end())
        if self.name.hasFocus():
            self._renamed()

    flush = _flush

    def _renamed(self) -> None:
        if cm.clean_name(self.name.text()) != self.doc.src.name:
            self.doc.set_info(name=self.name.text())
            self.refresh()

    def _info(self, **kw) -> None:
        if self.doc.set_info(**kw):
            self.show_map()
        self.refresh()

    def _show_problems(self) -> None:
        self.problems = cm.check(self.view.map)
        lay = self.checks_lay
        while lay.count():
            w = lay.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.deleteLater()
        for kind, text, at in self.problems:
            lab = QLabel(text)
            lab.setObjectName("bad" if kind == "error" else "warn")
            lab.setWordWrap(True)
            if at:
                lab.setToolTip("Click to go there")
                lab.setCursor(Qt.CursorShape.PointingHandCursor)
                lab.mousePressEvent = lambda _ev, at=at: self.view.centre(at[0] + 0.5, at[1] + 0.5)
            lay.addWidget(lab)
        if not self.problems:
            lab = QLabel("Everything can be reached and the starts are even.")
            lab.setObjectName("good")
            lab.setWordWrap(True)
            lay.addWidget(lab)
        lay.addStretch()

    # -- for the window --------------------------------------------------------------------------------
    @property
    def dirty(self) -> bool:
        return self.doc.dirty

    def undo(self) -> None:
        self._flush()
        if self.doc.undo():
            self.show_map()
        self.refresh()

    def redo(self) -> None:
        self._flush()
        if self.doc.redo():
            self.show_map()
        self.refresh()

    def refresh(self) -> None:
        w, d = self.win, self.doc
        if not self.name.hasFocus() or self.name.text() != d.src.name:
            self.name.setText(d.src.name)
        self.type_c.setCurrentIndex(self.type_c.findData(d.src.map_type))
        self.size_c.setCurrentIndex(self.size_c.findData(d.src.size))
        if self._ready and self.tool in self.role and len(self.owner_group.buttons()) != max(2, len(d.src.starts)):
            QTimer.singleShot(0, self._options)         # (another number of players)
        n = len(d.src.starts)
        self.info.setText(f"{n} start{'s' if n != 1 else ''} (up to {max_players(d.src.size)})")
        if w.page() is not self:
            return
        w.undo_b.setEnabled(d.can_undo)
        w.redo_b.setEnabled(d.can_redo)
        w.save_b.setEnabled(d.dirty)
        if self._ready:
            w.say(f"{TEXTS[self.tool][0]}: {TEXTS[self.tool][1]}" + ("  (not saved yet)" if d.dirty else ""))

    def save(self) -> bool:
        self._flush()
        d = self.doc
        if not d.src.name:
            self.name.setFocus()
            self.win.say("Give the map a name first (top right).", "warn")
            return False
        other = d.replaces()
        if other and not self.win.ask("Replace a map", f"There already is a map called \"{d.src.name}\".",
                                      "REPLACE IT"):
            return False
        try:
            path = d.save()
        except OSError as e:
            self.win.say(f"Not saved: {e}", "bad")
            return False
        self.refresh()
        if len(d.src.starts) < 2:
            self.win.say("Saved. The game offers this map once it has two starts.", "warn")
        else:
            self.win.say(f"Saved as {os.path.basename(path)}. In the game: New Game, Map type, "
                         f"\u00bb {d.src.name}.", "good")
        return True

    def may_leave(self) -> bool:
        """Ask about unsaved changes before another map takes the place of this one."""
        self._flush()
        return not self.doc.dirty or self.win.ask(
            "Unsaved changes", "The changes to this map are not saved yet.", "DISCARD THEM")

    def new(self) -> None:
        if not self.may_leave():
            return
        dlg = NewMapDialog(self.win)
        if not dlg.exec():
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            name, size = dlg.name.text(), dlg.size_c.currentData()
            if dlg.kind.currentData() == "empty":
                self.doc.new(name, size)
            else:
                text = dlg.seed.text().strip()
                self.doc.generate(name, size, dlg.players.currentData(), dlg.type.currentData(),
                                  dlg.water.currentData(), int(text) if text.isdecimal() else
                                  random.randrange(1, 999999))
            self._fresh()
        finally:
            QApplication.restoreOverrideCursor()

    def open(self, path: Optional[str] = None) -> None:
        if not self.may_leave():
            return
        if path is None:
            dlg = OpenMapDialog(self.win)
            if not dlg.exec():
                return
            path = dlg.path
        try:
            self.doc.open(path)
        except MapError as e:
            self.win.say(f"{os.path.basename(path)} cannot be used: {e}", "bad")
            return
        self._fresh()

    def _fresh(self) -> None:
        """Another map is there."""
        self.view.map = None
        self.show_map()
        self.refresh()

    def try_it(self) -> None:
        """Start the game on the map as it is now."""
        self._flush()
        n = len(self.doc.src.starts)
        if n < 2:
            self.win.say("The map needs at least two starts first.", "warn")
            return
        if self._game is not None and self._game.poll() is None:
            self.win.say("The game is still running. Close it first.", "warn")
            return
        path = os.path.join(tempfile.mkdtemp(prefix="wasteland-map-"), "map.json")
        self.doc.src.save(path)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SDL_", "PYGAME_"))}
        try:
            self._game = subprocess.Popen(
                [sys.executable, os.path.join(ROOT, "main.py"), "--quickstart", "coalition", "--map", path,
                 "--players", str(n)], cwd=ROOT, env=env)
        except OSError as e:
            self.win.say(f"The game does not start: {e}", "bad")
            return
        self.win.say("The game starts on this map.", "good")
