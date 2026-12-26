"""The MAPS page of the editor: tools on the left, the map, its state on the right."""
from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile
from functools import partial
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QDialog, QGridLayout, QHBoxLayout, QInputDialog, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QPushButton, QScrollArea,
                               QStackedWidget, QVBoxLayout, QWidget)

from wasteland import custommap as cm
from wasteland import data
from wasteland.custommap import MapError, MapSource
from wasteland.mapgen import snap45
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
        ("start", "Start", "Where a player's main building stands. The first one is yours."),)),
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
        ("road", "Road", "Ground units are faster here. Drag: a straight road, also at 45 degrees. Click: a patch."),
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
        ("bridge_high", "High bridge", "Ships pass under it. Click on water, or drag from bank to bank for one at 45 degrees (2 lanes)."),
        ("bridge_low", "Low bridge", "Ships cannot pass while it stands. Click on water, or drag from bank to bank for one at 45 degrees (2 lanes)."),
        ("rail", "Railway", "Drag to lay a straight track, also at 45 degrees; start at its end to go on. Units are faster on it."))),
)
#: the tabs of the panel on the right after "Map": (tool, tab, label, what it does)
PLACE = (("unit", "Units", "Unit", "A unit the player has from the beginning."),
         ("building", "Buildings", "Building", "A building the player has from the beginning."),
         ("landmark", "Landmarks", "Landmark", "A compound of the old world that infantry can take."))
TEXTS = {t: (label, tip) for _g, tools in TOOLS for t, label, tip in tools}
TEXTS.update({t: (label, tip) for t, _tab, label, tip in PLACE})
LANDMARKS = {"military": "Military base", "hospital": "Hospital", "airport": "Airport",
             "station": "Train station", "nuclear": "Nuclear plant"}

#: tools that are a stamp of the document with a fixed option
FIXED = {"oil": ("oil", "normal"), "oil_deep": ("oil", "deep"), "oil_rich": ("oil", "rich"),
         "oil_sea": ("oil", "sea"), "bridge_high": ("bridge", True), "bridge_low": ("bridge", False)}
OIL_NAMES = {"normal": "normal", "deep": "deep", "rich": "rich", "sea": "sea"}
OPTIONS = {
    "barrel": ("Oil", ((200, "200"), (500, "500"), (800, "800"), (1000, "1000")), ""),
    "ruin": ("Tiles", tuple((s, f"{s[0]} x {s[1]}") for s in mapdoc.RUINS), ""),
    "bridge_high": ("Lanes", ((1, "1"), (2, "2")), ""),
    "bridge_low": ("Lanes", ((1, "1"), (2, "2")), ""),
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
        self.setFixedSize(240, 240)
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
        self.option["bridge_high"] = self.option["bridge_low"] = 2
        self.longest = 12                   # tiles of water under a new bridge at most
        self.role = {"unit": "soldier", "building": "power_plant", "landmark": "military"}
        self.owner = 0                      # number of the start the next unit or building is for
        self.quarter = 0                    # how a landmark is turned
        self._mouse = (-99, -99)
        self._last = None                   # last tile of the stroke
        self._track: List[tuple] = []       # tiles of a railway being laid
        self._held = None                   # (list, object, tile it was taken at)
        self._bank: Optional[Tuple[int, int]] = None        # where a bridge, road or railway begins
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
        left.setFixedWidth(274)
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
        self.bar = QWidget()                    # (the window shows it beside UNITS and MAPS)
        bar = QHBoxLayout(self.bar)
        bar.setContentsMargins(0, 0, 0, 0)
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
        box = Inset()
        inner = QVBoxLayout(box)
        inner.setContentsMargins(1, 1, 1, 1)
        self.view = v = MapView()
        v.pressed.connect(self._press)
        v.dragged.connect(self._drag)
        v.released.connect(self._release)
        v.canceled.connect(self.cancel)
        v.hovered.connect(self._hover)
        inner.addWidget(v)
        mid.addWidget(box, 1)
        self.where = _dim()
        self.where.setFixedHeight(18)
        self.where.setWordWrap(False)
        self.where.setMinimumWidth(1)               # (a long line must not widen the window)
        mid.addWidget(self.where)
        main.addLayout(mid, 1)

        main.addWidget(self._side_panel())
        right = self.cards.widget(0)
        lay = QVBoxLayout(right)
        lay.setContentsMargins(4, 4, 4, 2)
        self.name = QLineEdit(maxLength=cm.MAX_NAME, placeholderText="Give the map a name")
        self.name.editingFinished.connect(self._renamed)
        grid = QGridLayout()
        grid.addWidget(_head("NAME"), 0, 0)
        grid.addWidget(self.name, 0, 1)
        grid.addWidget(_head("SIZE"), 1, 0)
        self.size_c = _combo([(n, f"{k.title()}  {n} x {n}") for k, n in MAP_SIZES.items()])
        self.size_c.setToolTip("Changes the size of this map. The middle stays the middle; a smaller map loses its edges.")
        self.size_c.activated.connect(lambda _i: self._resize(self.size_c.currentData()))
        grid.addWidget(self.size_c, 1, 1)
        lay.addLayout(grid)
        self.info = _dim()
        lay.addWidget(self.info)
        self.mini = Minimap(v)
        self.mini.clicked.connect(v.centre)
        v.scrolled.connect(self.mini.update)
        lay.addWidget(self.mini, 0, Qt.AlignmentFlag.AlignHCenter)
        self.type_c = _combo([(t, MAP_TYPE_NAMES[t]) for t in MAP_TYPES])
        self.type_c.activated.connect(lambda _i: self._info(map_type=self.type_c.currentData()))
        look_b = QPushButton("OTHER LOOK")
        look_b.setStyleSheet("padding: 6px 4px;")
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
        for key, f in (("[", lambda: self._step_size(-1)), ("]", lambda: self._step_size(1)),
                       ("R", self._turn), ("G", self.grid_s.click)):
            QShortcut(QKeySequence(key), self.view, activated=f, context=Qt.ShortcutContext.WidgetShortcut)

    def _side_panel(self) -> QWidget:
        """The panel on the right: cards on top of each other with a tab for each.  The map
        itself, then units, buildings and landmarks to choose from."""
        panel = Inset()
        panel.setFixedWidth(286)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)
        row, self.tab_group = self.win._segments([("map", "Map")] + [(t, tab) for t, tab, _l, _tip in PLACE],
                                                 lambda t, *_: self.show_tab(t))
        row.setSpacing(2)
        for b in self.tab_group.buttons():
            b.setFixedWidth({"map": 46, "unit": 56, "building": 74, "landmark": 84}[b.key])
            b.setStyleSheet("padding: 7px 1px; font-size: 11px;")
            b.setToolTip(TEXTS[b.key][1] if b.key in TEXTS else "Name, size, small map and what is wrong with it")
        lay.addLayout(row)
        self.cards = QStackedWidget()
        self.cards.addWidget(QWidget())             # (filled by _build)
        place = QWidget()
        self.cards.addWidget(place)
        lay.addWidget(self.cards, 1)
        lay = QVBoxLayout(place)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.owner_box = QWidget()
        self.owner_lay = QVBoxLayout(self.owner_box)
        self.owner_lay.setContentsMargins(0, 0, 0, 0)
        self.owner_group = None
        lay.addWidget(self.owner_box)
        self.lists = QStackedWidget()
        self.list: Dict[str, QListWidget] = {}
        for t, *_x in PLACE:
            lst = self.list[t] = QListWidget()
            lst.setIconSize(QSize(54, 36))
            lst.setWordWrap(True)
            lst.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            lst.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
            lst.setStyleSheet("QListWidget {border: none;} * {font-size: 11px;}")
            lst.currentItemChanged.connect(partial(self._picked, t))
            self.lists.addWidget(lst)
        lay.addWidget(self.lists, 1)
        self.turn_b = QPushButton("TURN (key R)")
        self.turn_b.setToolTip("Train stations turn by quarters, airports half way round. The others stay as they are.")
        self.turn_b.clicked.connect(self._turn)
        lay.addWidget(self.turn_b)
        return panel

    def show_tab(self, t: str) -> None:
        """A tab was clicked: "map", or one of the tools of the panel."""
        if t != "map":
            self.choose(t)
            return
        self.cards.setCurrentIndex(0)
        for b in self.tab_group.buttons():
            b.setChecked(b.key == "map")

    def _owners(self) -> None:
        """A button for the player of every start (two at least)."""
        n = max(2, len(self.doc.src.starts))
        self.owner = min(self.owner, n - 1)
        if self.owner_group is None or len(self.owner_group.buttons()) != n:
            while self.owner_lay.count():
                w = self.owner_lay.takeAt(0).widget()
                w.hide()
                w.deleteLater()
            self.owner_lay.addWidget(_head("FOR PLAYER"))
            box = QWidget()
            row, self.owner_group = self.win._segments([(i, str(i + 1)) for i in range(n)], self._set_owner)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(2)
            for b in self.owner_group.buttons():
                b.setMinimumWidth(0)
                b.setStyleSheet("padding: 5px 5px; font-size: 11px;")
            box.setLayout(row)
            self.owner_lay.addWidget(box)
        self.owner_group.buttons()[self.owner].setChecked(True)

    def _fill(self, t: str) -> None:
        """The list of a tab, in the look of the chosen player's side."""
        lst = self.list[t]
        side = 0 if t == "landmark" else self.owner % 2
        if lst.property("side") == side:
            return
        lst.setProperty("side", side)
        lst.blockSignals(True)
        lst.clear()
        for role in {"unit": cm.UNIT_ROLES, "building": cm.BUILDING_ROLES, "landmark": LANDMARKS}[t]:
            if t == "landmark":
                name, pix = LANDMARKS[role], look.picture("buildings", "coalition", "garrison_" + role, 54, 36)
            else:
                fid, _col = owner_look(data.unit_def if t == "unit" else data.building_def, role, side)
                name, pix = role_name(t, role), look.picture(t + "s", fid, role, 54, 36)
            icon = QIcon(pix)
            icon.addPixmap(pix, QIcon.Mode.Selected)        # (Qt would tint it blue)
            it = QListWidgetItem(icon, name)
            it.setData(Qt.ItemDataRole.UserRole, role)
            it.setToolTip(name)
            lst.addItem(it)
        lst.blockSignals(False)

    def _place_marks(self) -> None:
        """Show in the panel what is chosen (nothing, while a tool on the left is)."""
        t = self.tool
        if t in self.role:
            for b in self.tab_group.buttons():
                b.setChecked(b.key == t)
            self.cards.setCurrentIndex(1)
            self.lists.setCurrentWidget(self.list[t])
            self.owner_box.setVisible(t != "landmark")
            self.turn_b.setVisible(t == "landmark")
            self._fill(t)
        for k, lst in self.list.items():
            lst.blockSignals(True)
            if k != t:
                lst.setCurrentItem(None)
            for i in range(lst.count() if k == t else 0):
                if lst.item(i).data(Qt.ItemDataRole.UserRole) == self.role[t]:
                    lst.setCurrentRow(i)
            lst.blockSignals(False)

    def _picked(self, t: str, it, _old=None) -> None:
        if it is not None:
            self.role[t] = it.data(Qt.ItemDataRole.UserRole)
            self.choose(t)

    def _tools(self) -> None:
        """The palette (once: its pictures take a moment)."""
        pics = icons()
        self.tool_group = QButtonGroup(self)
        self.tool_b = {}
        for title, tools in TOOLS:
            self.palette_.addWidget(_head(title))
            grid = QGridLayout()
            grid.setSpacing(4)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 1)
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
                self._owners()
                self.choose("unit")                 # (fills the first tab)
                self.choose("sand")
                self.show_tab("map")
                self.show_map()
            finally:
                QApplication.restoreOverrideCursor()
        self.refresh()

    # -- tools --------------------------------------------------------------------------------
    def choose(self, tool: str, *_a) -> None:
        self.tool = tool
        self.tool_group.setExclusive(False)         # (none is on while something of the panel is chosen)
        for t, b in self.tool_b.items():
            b.setChecked(t == tool)
        self.tool_group.setExclusive(True)
        self._options()
        self._place_marks()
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
            if self._stamp() == "bridge":
                lay.addWidget(_head("LONGEST (TILES)"))
                box = QWidget()                 # (one widget: it goes when the options change)
                row = QHBoxLayout(box)
                row.setContentsMargins(0, 0, 0, 0)
                self.long_b = QLabel(str(self.longest))
                self.long_b.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self.long_b.setToolTip("How many tiles of water a new bridge may cross: "
                                       f"1 to {cm.BRIDGE_LONGEST}")
                for text, d in (("-", -1), ("", 0), ("+", 1)):
                    if not d:
                        row.addWidget(self.long_b, 1)
                        continue
                    b = MetalButton(text)
                    b.setFixedWidth(38)
                    b.setStyleSheet("padding: 6px 2px;")
                    b.setAutoRepeat(True)
                    b.clicked.connect(lambda _c=False, d=d: self._set_longest(self.longest + d))
                    row.addWidget(b)
                lay.addWidget(box)

    def _set_longest(self, n: int) -> None:
        self.longest = max(1, min(cm.BRIDGE_LONGEST, n))
        self.long_b.setText(str(self.longest))

    def _set_owner(self, k, *_a) -> None:
        self.owner = k
        self._owners()
        self._place_marks()
        self._hover(*self._mouse)

    def _set_role(self, tool: str, role: str) -> None:
        self.role[tool] = role
        self._place_marks()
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
        self.quarter = (self.quarter + (2 if self.role["landmark"] == "airport" else 1)) % 4
        self._hover(*self._mouse)

    def _opt(self):
        v = self.option.get(self.tool)
        if self.tool in FIXED:
            return (v, FIXED[self.tool][1], self.longest) if self.tool in OPTIONS else FIXED[self.tool][1]
        if self.tool in self.role:
            return self.role[self.tool], self.quarter if self.tool == "landmark" else self.owner
        return v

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
        if t == "rail" or self._stamp() == "bridge" or (t == "road" and self.size_ != FILL):
            self._last = self._bank = (x, y)    # (a straight line to where the button goes up)
        elif t in BRUSHES:
            if self.size_ == FILL:
                self._wet(self.doc.area(t, x, y), t)
                self._release()
            else:
                self._last = (x, y)
                self._wet(brush(x, y, self.size_), t)
        elif self._is_wall():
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
                self._set_owner(len(self.doc.src.starts) - 1)   # (what is placed next is theirs)
        self._hover(x, y)

    def _wet(self, tiles, tool: str) -> None:
        got = self.doc.paint(tool, tiles)
        if got:
            self.view.wet.append((got, tool))
            self.view.update()

    def _drag(self, x: int, y: int) -> None:
        if self._bank:
            x, y = snap45(self._bank, (x, y), self.doc.src.size)
        if self._last is None or (x, y) == self._last:
            return
        way = line(self._last, (x, y))[1:]
        self._last = (x, y)
        if self._bank:
            if self.tool == "rail":             # (_hover shows bridges and roads)
                self.view.wet = [(line(self._bank, (x, y)), "rail")]
        elif self._track:
            self._track += way
            self.view.update()
        else:
            self._wet(dict.fromkeys(t for a, b in way for t in brush(a, b, self.size_)), self.tool)

    def _release(self) -> None:
        t, b, self._last = self.tool, self._last, None
        if self._bank:
            a, self._bank = self._bank, None
            if t == "rail":
                self._done(self.doc.rail(line(a, b)))
            elif t != "road":
                self._done(self.doc.stamp("bridge", *a, self._opt(), b if b != a else None))
            elif a != b:
                self._done(self.doc.street(a, b, self.size_))
            else:                               # (a click: a patch of road)
                self._wet(brush(*a, self.size_), t)
                self._done(self.doc.end())
        elif t in BRUSHES:
            if self.view.wet:
                QTimer.singleShot(0, lambda: self._done(self.doc.end()))
        elif self._track:
            track, self._track = self._track, []
            self._done(self.doc.wall(self.role["building"], self.owner, track))
        elif self._held is not None:
            kind, it, (x0, y0) = self._held
            self._held = None
            self._done(self.doc.move(kind, it, self._mouse[0] - x0, self._mouse[1] - y0))

    def cancel(self) -> None:
        """Right click or Esc while drawing or moving: nothing of it stays."""
        if self._last is None and self._held is None:
            return                          # (a click that is already done)
        self._last, self._held, self._track, self.view.wet = None, None, [], []
        self._bank = None
        self.doc.cancel()
        self.view.update()
        self._hover(*self._mouse)
        self.refresh()
        self.win.say("Cancelled. Nothing was changed.")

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
        it = None
        if self._bank:                      # (bridges, roads and tracks go in steps of 45 degrees)
            x, y = snap45(self._bank, (x, y), n)
        inside = 0 <= x < n and 0 <= y < n
        if self._held is not None:
            kind, it, (x0, y0) = self._held
            rects = [d.src.outline(kind, d.moved(kind, it, x - x0, y - y0))]
        elif not inside:
            pass
        elif t == "road" and self._bank not in (None, (x, y)):
            e = 0.0 if self.size_ % 2 else 0.5
            rects = [cm.strip(tuple(v + e for v in (*self._bank, x, y)), self.size_)]
        elif t in BRUSHES:
            k = max(1, self.size_)
            rects = d.copies((x - (k - 1) // 2, y - (k - 1) // 2, k, k))
        elif t == "move":
            f = d.grab(x, y)
            rects = [d.src.outline(*f)] if f else []
        elif t == "ramp":
            r = d.ramp_at(x, y)
            rects = [(a, b, 1, 1) for a, b in r]
        elif t == "rail":
            rects = d.copies((x, y, 1, 1))
        else:
            a = self._bank or (x, y)
            it = d.item(self._stamp(), *a, self._opt(), (x, y) if a != (x, y) else None)
            if it and it[0] == "bridges":
                rects = [d.src.outline(*it[:1], b) for b in d._turned_items(*it)]
            else:
                rects = d.copies(d.src.rect(*it)) if it else []
            if self._bank:                      # the line that was dragged
                rects.append([(p[0] + 0.5, p[1] + 0.5) for p in (a, (x, y))])
        self.view.outline = [(r, i == 0) for i, r in enumerate(rects)][::-1]
        self.view.update()
        text = self._what(x, y) if inside else ""
        if inside and self._held is None and self._stamp() == "bridge":
            a, to = self._bank or (x, y), (x, y) if self._bank not in (None, (x, y)) else None
            if it:
                text += f"  -  new bridge: {cm.bridge_length(it[1])} tiles long (longest: {self.longest})"
            elif self._bank or d.src.ground[y * n + x] == cm.WATER:
                text += "  -  " + d.why_no_bridge(*a, self._opt(), to)
        self.where.setText(text if inside else
                           "Mouse wheel: zoom.  Right mouse button or arrow keys: move the map.  "
                           "While drawing: right click or Esc cancels.")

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
            elif kind == "bridges":
                text = ("high" if it[5] else "low") + f" bridge, {cm.bridge_length(it)} tiles long: " + \
                    ("ships pass under it" if it[5] else "ships cannot pass")
            elif kind == "landmarks":
                text = LANDMARKS[it[0]].lower()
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
        self.tab_group.buttons()[0].setText("Map !" if self.problems else "Map")     # (seen from every tab)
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
        if self._ready:
            self._owners()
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
            self.show_tab("map")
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

    def save_as(self, name: Optional[str] = None) -> bool:
        """Save the map under another name; the old file stays."""
        self._flush()
        d = self.doc
        if name is None:
            name, ok = QInputDialog.getText(self.win, "Save as", "Name of the map:", text=d.src.name)
            if not ok:
                return False
        if not cm.clean_name(name):
            self.win.say("The map needs a name.", "warn")
            return False
        renamed = d.set_info(name=name)
        self.name.setText(d.src.name)           # (the field may still be open)
        if self.save():
            return True
        if renamed:
            d.undo()
            why = self.win.status.text(), self.win.status.objectName()
            self.refresh()
            self.win.say(*why)
        return False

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
