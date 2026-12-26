"""The editor's window: list on the left, all values of the chosen entry on the right."""
from __future__ import annotations

import copy
import os
from functools import partial
from typing import Dict, List, Optional

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSize, QSortFilterProxyModel, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetrics, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton,
                               QScrollArea, QSplitter, QStackedWidget, QStyledItemDelegate, QTableView, QVBoxLayout,
                               QWidget)

from wasteland.data import FACTIONS, FACTION_IDS
from wasteland.stats import StatsError

from . import fields, look, texts
from .look import Inset, MetalButton, MetalPanel, Theme
from .mappage import MapPage
from .model import (CLASSES, MISSING, PLACE_FIELDS, WHOLE, Conflict, Document, fields_of, new_part, number_text,
                    parse_number, settings_dir)

#: the two parts of the editor, and the sections of the first one
PARTS = (("stats", "UNITS"), ("maps", "MAPS"))
KINDS = (("units", "Units"), ("buildings", "Buildings"), ("weapons", "Weapons"), ("upgrades", "Upgrades"))
SORT_ROLE = Qt.ItemDataRole.UserRole + 1
PLACE_ROLE = Qt.ItemDataRole.UserRole + 2


class EntryTable(QAbstractTableModel):
    """The entries of one file (and faction) with their main numbers."""

    def __init__(self, window: "EditorWindow"):
        super().__init__(window)
        self.win, self.doc = window, window.doc
        self.kind, self.places, self.columns = "units", [], ()

    def show(self, kind: str, faction: str, everything: bool) -> None:
        self.beginResetModel()
        self.kind, self.columns = kind, texts.COLUMNS[kind]
        self.places = [p for p in self.doc.entries(kind) if kind == "weapons" or (
            p[1] == faction and (everything or self.doc.value(p + ("available",))))]
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.places)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else 1 + len(self.columns)

    def headerData(self, i, orient, role=Qt.ItemDataRole.DisplayRole):
        if orient != Qt.Orientation.Horizontal:
            return None
        col = "name" if i == 0 else self.columns[i - 1]
        if role == Qt.ItemDataRole.DisplayRole:
            return texts.WORKED_OUT[col][0] if col[0] == "@" else texts.label(col)
        if role == Qt.ItemDataRole.ToolTipRole:
            return texts.WORKED_OUT[col][1] if col[0] == "@" else texts.UNITS.get(col)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int((Qt.AlignmentFlag.AlignLeft if i == 0 else Qt.AlignmentFlag.AlignRight)
                       | Qt.AlignmentFlag.AlignVCenter)
        return None

    def path(self, index):
        """Path of the cell's value (None: worked out)."""
        col = "name" if index.column() == 0 else self.columns[index.column() - 1]
        return None if col[0] == "@" else self.places[index.row()] + (col,)

    def _cell(self, index):
        path = self.path(index)
        if path is not None:
            return self.doc.value(path)
        return self.win.worked_out(self.places[index.row()], self.columns[index.column() - 1])

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        place, first = self.places[index.row()], index.column() == 0
        path = self.path(index)
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            v = self._cell(index)
            if v is None:
                return "-"
            if isinstance(v, str):
                return v if first else self.win.name_for(path, v)
            return number_text(v)
        if role == SORT_ROLE:
            v = self._cell(index)
            return -1.0 if v is None else v.lower() if isinstance(v, str) else float(v)
        if role == PLACE_ROLE:
            return place
        if role == Qt.ItemDataRole.DecorationRole and first:
            pix = look.picture(place[0], place[1], place[-1], 54, 36)
            if pix.isNull():
                return None
            icon = QIcon(pix)
            icon.addPixmap(pix, QIcon.Mode.Selected)        # (Qt would tint it blue)
            return icon
        changed = self.doc.entry_changed(place) if first else path is not None and self.doc.is_changed(path)
        if role == Qt.ItemDataRole.ForegroundRole:
            if changed:
                return QColor(*Theme.AMBER)
            if path is None:
                return QColor(*Theme.TEXT_DIM)
            if place[0] != "weapons" and not self.doc.value(place + ("available",)):
                return QColor(*Theme.TEXT_DISABLED)
        if role == Qt.ItemDataRole.FontRole and (changed or first):
            f = QFont(self.win.font())
            f.setBold(True)
            return f
        if role == Qt.ItemDataRole.TextAlignmentRole and not first:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.ToolTipRole:
            if changed and not first:
                return f"Saved: {number_text(self.doc.saved_value(path)) or self.doc.saved_value(path)}"
            return place[-1] if first else None
        return None

    def flags(self, index):
        f = super().flags(index)
        path = self.path(index)
        if path is not None and self.doc.field(path).kind in ("int", "float"):
            f |= Qt.ItemFlag.ItemIsEditable
        return f

    def setData(self, index, text, role=Qt.ItemDataRole.EditRole):
        path = self.path(index)
        if role != Qt.ItemDataRole.EditRole or path is None or text == self.data(index):
            return False
        try:
            v = parse_number(text, self.doc.value(path), self.doc.field(path).kind == "int")
        except ValueError as e:
            self.win.say(f"{texts.label(path[-1])}: {e}", "warn")
            return False
        self.win.change(path, v)
        return True

    def refresh(self) -> None:
        if self.places:
            self.dataChanged.emit(self.index(0, 0), self.index(len(self.places) - 1, len(self.columns)))


class NumberDelegate(QStyledItemDelegate):
    def createEditor(self, parent, option, index):
        ed = QLineEdit(parent)
        ed.setAlignment(Qt.AlignmentFlag.AlignRight)
        return ed

    def setEditorData(self, ed, index):
        ed.setText(index.data(Qt.ItemDataRole.EditRole))
        ed.selectAll()

    def setModelData(self, ed, model, index):
        model.setData(index, ed.text(), Qt.ItemDataRole.EditRole)


class ChangesDialog(QDialog):
    def __init__(self, win: "EditorWindow"):
        super().__init__(win)
        self.setWindowTitle("Changes")
        self.resize(760, 460)
        lay = QVBoxLayout(self)
        head = QLabel("CHANGES SINCE THE LAST SAVE")
        head.setObjectName("name")
        lay.addWidget(head)
        area, body = QScrollArea(), QWidget()
        area.setWidgetResizable(True)
        rows = QGridLayout(body)
        rows.setColumnStretch(3, 1)
        for i, (path, old, new) in enumerate(win.doc.changes()):
            place, rest = win.doc._split(path)
            who = win.doc.name_of(place) + ("" if place[0] == "weapons" else f" ({FACTIONS[place[1]].name})")
            what = " / ".join(texts.label(x) for x in rest)
            for col, (text, name) in enumerate(((who, ""), (what, "dim"), (win.short(path, old), "dim"),
                                                (win.short(path, new), "warn"))):
                lab = QLabel(text)
                lab.setObjectName(name)
                lab.setWordWrap(col > 1)
                rows.addWidget(lab, i, col, Qt.AlignmentFlag.AlignTop)
        rows.setRowStretch(rows.rowCount(), 1)
        area.setWidget(body)
        lay.addWidget(area)
        close = MetalButton("CLOSE")
        close.clicked.connect(self.accept)
        lay.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)


class EditorWindow(QMainWindow):
    def __init__(self, doc: Optional[Document] = None):
        super().__init__()
        self.doc = doc or Document()
        self.kind, self.faction = "units", FACTION_IDS[0]
        self.place = None
        self.all_fields = False
        self._section = "units"                 # last section of the UNITS part
        self._rows: Dict[tuple, tuple] = {}     # path -> (label, editor, reset button)
        self._last: Dict[tuple, tuple] = {}     # (kind, faction) -> last chosen entry
        self.setWindowTitle("Wasteland Command - Editor")
        self.setStyleSheet(look.stylesheet())
        self.resize(1460, 860)
        self._build()
        self.show_kind("units")
        self.refresh()

    # -- construction --------------------------------------------------------
    def _segments(self, items, clicked) -> tuple:
        row, group = QHBoxLayout(), QButtonGroup(self)
        row.setSpacing(4)
        for key, text in items:
            b = QPushButton(text)
            b.setCheckable(True)
            b.setProperty("seg", True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(partial(clicked, key))
            b.key = key
            bold = QFont(self.font())
            bold.setPixelSize(13)
            bold.setBold(True)
            b.setMinimumWidth(QFontMetrics(bold).horizontalAdvance(text) + 56)
            group.addButton(b)
            row.addWidget(b)
        return row, group

    def _menu(self) -> QWidget:
        """The menu strip at the very top: the same buttons for both parts, grey where one has no use."""
        strip = Inset()
        row = QHBoxLayout(strip)
        row.setContentsMargins(4, 2, 4, 2)
        row.setSpacing(2)
        self.new_b, self.load_b, self.save_b, self.as_b, self.default_b, self.undo_b, self.redo_b, self.try_b = [
            QPushButton(t) for t in ("NEW", "LOAD", "SAVE", "SAVE AS", "DEFAULT", "UNDO", "REDO", "TRY IT")]
        self.new_b.setToolTip("Maps: start another one, generated or empty")
        self.default_b.setToolTip("Units: back to the values the game comes with: this entry or everything")
        self.try_b.setToolTip("Maps: start the game on this map, against computer players. Nothing needs to be saved.")
        for b, f in ((self.new_b, lambda: self.maps.new()), (self.load_b, self.load), (self.save_b, self.save),
                     (self.as_b, self.save_as), (self.default_b, self.default), (self.undo_b, self.undo),
                     (self.redo_b, self.redo), (self.try_b, lambda: self.maps.try_it())):
            b.setObjectName("menu")
            b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _c=False, f=f: f())
            if b in (self.undo_b, self.try_b):
                line = QFrame()
                line.setObjectName("line")
                line.setFixedSize(1, 18)
                row.addSpacing(6)
                row.addWidget(line)
                row.addSpacing(6)
            row.addWidget(b)
        row.addStretch()
        title = QLabel("EDITOR")
        title.setObjectName("name")
        row.addWidget(title)
        row.addSpacing(8)
        return strip

    def _build(self) -> None:
        plate = MetalPanel()
        self.setCentralWidget(plate)
        main = QVBoxLayout(plate)
        main.setContentsMargins(16, 14, 16, 14)
        main.setSpacing(10)
        main.addWidget(self._menu())
        head = QHBoxLayout()
        row, self.part_group = self._segments(PARTS, lambda k, *_: self.show_part(k))
        for b in self.part_group.buttons():
            b.setFixedSize(112, 42)
            b.setStyleSheet("font-size: 16px; font-weight: bold;")
        head.addLayout(row)
        head.addSpacing(18)
        main.addLayout(head)

        self.sections = QWidget()
        top = QHBoxLayout(self.sections)
        top.setContentsMargins(0, 0, 0, 0)
        row, self.kind_group = self._segments(KINDS, lambda k, *_: self.show_kind(k))
        top.addLayout(row)
        top.addStretch()
        self.faction_box = QWidget()
        row, self.faction_group = self._segments([(f, FACTIONS[f].name) for f in FACTION_IDS],
                                                 lambda f, *_: self.show_faction(f))
        row.setContentsMargins(0, 0, 0, 0)
        self.faction_box.setLayout(row)
        top.addWidget(self.faction_box)
        head.addWidget(self.sections, 1)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setHandleWidth(12)
        split.setChildrenCollapsible(False)
        self.pages = QStackedWidget()
        self.pages.addWidget(split)
        main.addWidget(self.pages, 1)
        self.maps = MapPage(self)
        self.pages.addWidget(self.maps)
        head.addWidget(self.maps.bar, 1)

        left = QWidget()
        lay = QVBoxLayout(left)
        lay.setContentsMargins(0, 0, 0, 0)
        tools = QHBoxLayout()
        self.search = QLineEdit(placeholderText="Search")
        self.search.setClearButtonEnabled(True)
        tools.addWidget(self.search, 1)
        self.every_label = QLabel("Show those the faction cannot build")
        self.every_label.setObjectName("dim")
        self.every = look.Switch()
        self.every.clicked.connect(lambda _on: self.show_kind(self.kind))
        tools.addSpacing(10)
        tools.addWidget(self.every_label)
        tools.addWidget(self.every)
        lay.addLayout(tools)
        box = Inset()
        inner = QVBoxLayout(box)
        inner.setContentsMargins(1, 1, 1, 1)
        self.table = EntryTable(self)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.table)
        self.proxy.setSortRole(SORT_ROLE)
        self.proxy.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.proxy.setDynamicSortFilter(False)      # (a row must not jump away while it is edited)
        self.search.textChanged.connect(self.proxy.setFilterFixedString)
        self.view = v = QTableView()
        v.setModel(self.proxy)
        v.setItemDelegate(NumberDelegate(v))
        v.setSortingEnabled(True)
        v.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        v.setAlternatingRowColors(True)
        v.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        v.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        v.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed
                          | QAbstractItemView.EditTrigger.AnyKeyPressed)
        v.setIconSize(QSize(54, 36))
        v.verticalHeader().hide()
        v.verticalHeader().setDefaultSectionSize(42)
        v.setShowGrid(False)
        v.setWordWrap(False)
        v.selectionModel().currentRowChanged.connect(self._row_chosen)
        inner.addWidget(v)
        lay.addWidget(box, 1)
        split.addWidget(left)

        right = Inset()
        lay = QVBoxLayout(right)
        lay.setContentsMargins(12, 12, 6, 6)
        head = QHBoxLayout()
        self.pic = QLabel()
        head.addWidget(self.pic)
        names = QVBoxLayout()
        self.name = QLabel()
        self.name.setObjectName("name")
        self.sub = QLabel()
        self.sub.setObjectName("dim")
        self.note = QLabel()
        self.note.setObjectName("warn")
        self.note.setWordWrap(True)
        for w in (self.name, self.sub, self.note):
            names.addWidget(w)
        names.addStretch()
        head.addSpacing(8)
        head.addLayout(names, 1)
        col = QVBoxLayout()
        lab = QLabel("Every field")
        lab.setObjectName("dim")
        self.full = look.Switch()
        self.full.setToolTip("Also show fields that only have their default value here")
        self.full.clicked.connect(self._toggle_all)
        col.addWidget(lab)
        col.addWidget(self.full)
        col.addStretch()
        head.addLayout(col)
        lay.addLayout(head)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lay.addWidget(self.area, 1)
        split.addWidget(right)
        split.setSizes([860, 560])

        foot = QHBoxLayout()
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(32)
        foot.addWidget(self.status, 1)
        self.list_b = MetalButton("CHANGES")
        self.list_b.clicked.connect(lambda: ChangesDialog(self).exec())
        foot.addWidget(self.list_b)
        main.addLayout(foot)
        for keys, slot in ((QKeySequence.StandardKey.Save, self.save), (QKeySequence.StandardKey.Undo, self.undo),
                           (QKeySequence.StandardKey.Redo, self.redo),
                           (QKeySequence.StandardKey.Find, self.search.setFocus)):
            QShortcut(QKeySequence(keys), self, activated=slot)

    def page(self):
        """What UNDO, REDO and SAVE are about: the map page or this window (the stats)."""
        return self.maps if self.kind == "maps" else self

    # -- names and worked out values -------------------------------------------
    def name_for(self, path, value) -> str:
        """Name of what a field's value stands for (a building role, a weapon ...)."""
        fid = path[1] if path[0] != "weapons" else self.faction
        if path[-1] in ("weapons", "fortified_weapons", "weapon", "gun", "barrel"):
            table = [("weapons", value)]
        elif path[-1] == "researches":
            table = [("upgrades", fid, value)]
        elif path[-1] in ("produced_at", "prereqs", "researched_at", "requires", "produces", "free_unit",
                          "water_free_unit", "roles", "armor_by_role"):
            table = [("units", fid, value), ("buildings", fid, value)]
        else:
            table = []
        for place in table:
            if self.doc.get(place) is not MISSING:
                return self.doc.name_of(place)
        return "all" if value == "*" else str(value).replace("_", " ")

    def short(self, path, v) -> str:
        """A value as text for the list of changes."""
        if v is None or v == []:
            return "none"
        if isinstance(v, bool):
            return "on" if v else "off"
        if isinstance(v, (int, float)):
            return number_text(v)
        if isinstance(v, dict):
            return "yes"
        if isinstance(v, list):
            return ", ".join(self.name_for(path, x) if isinstance(x, str)
                             else " x".join(number_text(y) or str(y) for y in x) if isinstance(x, list)
                             else str(x) for x in v)
        return v if path[-1] in ("name", "description") else self.name_for(path, v)

    def worked_out(self, place, what: str):
        value = self.doc.value
        if what == "@dps":
            cd = value(place + ("cooldown",))
            if not cd:
                return None
            return round(value(place + ("damage",)) * value(place + ("burst",)) / cd, 1)
        weapons = [w for w in value(place + ("weapons",)) if w in self.doc.raw["weapons"]]
        if not weapons:
            return None
        w = ("weapons", weapons[0])
        if what == "@range":
            return value(w + ("range",))
        return round(value(w + ("damage",)) * value(place + ("damage_mult",)), 2)

    # -- choosing ----------------------------------------------------------------
    def flush(self) -> None:
        """Take over what is still being typed on the right."""
        for _lab, ed, _reset in list(self._rows.values()):
            if isinstance(ed, fields.LongText):
                ed.flush()
        w = self.focusWidget()
        if isinstance(w, (fields.NumberEdit, fields.LineText)):
            w._finish()

    def show_part(self, part: str) -> None:
        self.show_kind("maps" if part == "maps" else self._section)

    def show_kind(self, kind: str) -> None:
        self.flush()
        self.kind = kind
        if kind != "maps":
            self._section = kind
        for b in self.part_group.buttons():
            b.setChecked((b.key == "maps") == (kind == "maps"))
        self.sections.setVisible(kind != "maps")
        self.maps.bar.setVisible(kind == "maps")
        (self.maps.view if kind == "maps" else self.view).setFocus()
        for b, on in ((self.new_b, kind == "maps"), (self.try_b, kind == "maps"), (self.default_b, kind != "maps")):
            b.setEnabled(on)
        self.load_b.setToolTip("Open one of your maps or one that comes with the game" if kind == "maps" else
                               "Load values that were kept with SAVE AS")
        self.as_b.setToolTip("Save this map under another name" if kind == "maps" else
                             "Keep all values in a file of their own, to load them again later or on another computer")
        for b in self.kind_group.buttons():
            b.setChecked(b.key == kind)
        for b in self.faction_group.buttons():
            b.setChecked(b.key == self.faction)
        self.faction_box.setVisible(kind not in ("weapons", "maps"))
        self.list_b.setVisible(kind != "maps")
        self.pages.setCurrentIndex(int(kind == "maps"))
        if kind == "maps":
            self.maps.enter()
            return
        self.refresh()
        self.every.setVisible(kind != "weapons")
        self.every_label.setVisible(kind != "weapons")
        last = self._last.get((kind, self.faction))
        self.table.show(kind, self.faction, self.every.isChecked())
        self.view.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.proxy.sort(-1)
        self._fit_columns()
        self.select(last if last in self.table.places else
                    self.table.places[0] if self.table.places else None)

    def _fit_columns(self) -> None:
        """The name takes the room the numbers leave (at least its own width)."""
        h = self.view.horizontalHeader()
        h.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        h.setMinimumSectionSize(54)
        name = max([self.view.sizeHintForColumn(0) + 6, 200])
        others = sum(h.sectionSize(i) for i in range(1, h.count()))
        if name + others < self.view.viewport().width():
            h.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        else:
            h.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
            h.resizeSection(0, name)

    def showEvent(self, ev):
        super().showEvent(ev)
        QTimer.singleShot(0, self._fit_columns)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        QTimer.singleShot(0, self._fit_columns)

    def show_faction(self, fid: str) -> None:
        """The same unit of the other faction, if the list has it."""
        self.flush()
        self.faction = fid
        if self.place is not None and self.place[0] != "weapons":
            self._last[(self.kind, fid)] = (self.kind, fid, self.place[-1])
        self.show_kind(self.kind)

    def select(self, place) -> None:
        """Choose an entry in the list that is shown."""
        for i in range(self.proxy.rowCount()):
            idx = self.proxy.index(i, 0)
            if idx.data(PLACE_ROLE) == place:
                if self.view.currentIndex().row() != i:
                    self.view.setCurrentIndex(idx)
                self.view.scrollTo(idx)
                break
        self.show_entry(place)

    def go_to(self, place) -> None:
        """Jump to an entry of any list."""
        self.flush()
        self.search.clear()
        if place[0] != "weapons":
            self.faction = place[1]
            if not self.doc.value(place + ("available",)):
                self.every.setChecked(True)
        self._last[(place[0], self.faction)] = place
        self.show_kind(place[0])

    def _row_chosen(self, idx, _old) -> None:
        if idx.isValid():
            self.flush()
            self.show_entry(idx.data(PLACE_ROLE))

    # -- the right side ------------------------------------------------------------
    def _toggle_all(self, on: bool) -> None:
        self.flush()
        self.all_fields = on
        self.show_entry(self.place, keep=True)

    def show_entry(self, place, keep: bool = False) -> None:
        at = self.area.verticalScrollBar().value() if keep else 0
        self.place = place
        self._rows = {}
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 4, 10, 10)
        lay.setSpacing(5)
        if place is not None:
            self._last[(self.kind, self.faction)] = place
            known = fields_of(CLASSES[place[0]])
            used = set(PLACE_FIELDS[place[0]])
            for title, names in texts.GROUPS[place[0]]:
                always = {n[:-1] for n in names if n.endswith("*")}
                names = [n.rstrip("*") for n in names]
                used.update(names)
                self._group(lay, title, place, [n for n in names if n in known], always)
            rest = [n for n in known if n not in used]
            self._group(lay, "OTHER", place, [n for n in rest if known[n].kind != "part"], set())
            for n in rest:
                if known[n].kind == "part":
                    self._part(lay, place + (n,), known[n])
            if place[0] == "weapons":
                self._carriers(lay, place[1])
        lay.addStretch()
        self.area.setWidget(body)
        if keep:
            body.adjustSize()
            self.area.verticalScrollBar().setValue(at)
        self._head()
        self._marks()

    def _heading(self, lay, text: str) -> None:
        lab = QLabel(text)
        lab.setObjectName("head")
        lay.addSpacing(8)
        lay.addWidget(lab)
        line = QFrame()
        line.setFixedHeight(1)
        line.setStyleSheet(f"background: {look.css(Theme.RUST)};")
        lay.addWidget(line)

    def _group(self, lay, title: str, base, names: List[str], always) -> None:
        shown = [n for n in names if n in always or self.all_fields or self.doc.get(base + (n,)) is not MISSING
                 or self.doc.is_changed(base + (n,))]
        if not shown:
            return
        self._heading(lay, title)
        for n in shown:
            self._row(lay, base + (n,))
            if n == "weapons":
                self._weapon_links(lay, base)

    def _part(self, lay, path, field) -> None:
        """An ability with values of its own: a switch, and its fields when it is there."""
        value = self.doc.value(path)
        if value is None and not self.doc.is_changed(path):
            # offered only where the other faction's version has it: the game's code and
            # the 3D model must know what to do with an ability
            place, rest = self.doc._split(path)
            twins = [(place[0], f, place[-1]) + rest for f in FACTION_IDS] if place[0] != "weapons" else []
            if not self.all_fields or all(self.doc.saved_value(t) is None for t in twins):
                return
        self._heading(lay, texts.label(path[-1]).upper())
        self._row(lay, path, lambda on: self.change(path, new_part(field.part) if on else None, rebuild=True))
        if value is not None:
            for n, f in fields_of(field.part).items():
                if f.kind == "part":
                    self._part(lay, path + (n,), f)
                else:
                    self._row(lay, path + (n,))

    def _editor(self, path, commit):
        f, v = self.doc.field(path), self.doc.value(path)
        names = partial(self.name_for, path)
        title = texts.label(path[-1])
        if f.kind == "part":
            return fields.OnOff(v is not None, commit)
        if f.kind == "bool":
            return fields.OnOff(v, commit)
        if f.kind in ("int", "float"):
            return fields.NumberEdit(v, f.kind == "int", commit)
        if f.kind == "names":
            return fields.Names(title, v, self.doc.choices(path) or [], names, commit)
        if f.kind == "pairs":
            from wasteland.data import ARMOR_TYPES, DAMAGE_TABLE
            keys = {"vs_armor": ARMOR_TYPES, "warhead_mult": DAMAGE_TABLE}.get(path[-1]) \
                or self.doc.value(path[:-1] + ("roles",))
            return fields.Pairs(v, keys, names, commit)
        if f.kind == "str":
            choices = self.doc.choices(path)
            if choices is not None:
                return fields.Choice(v, choices, names, commit, optional=f.optional)
            if path[-1] == "description":
                return fields.LongText(v, commit)
            return fields.LineText(v, commit)
        lab = QLineEdit(str(v).replace("[", "").replace("]", "").replace(", ", " x ", 1)
                        if path[-1] == "footprint" else str(v), readOnly=True)
        lab.setToolTip("Belongs to the 3D model and cannot be changed here")
        return lab

    def _row(self, lay, path, commit=None) -> None:
        f = self.doc.field(path)
        row = QHBoxLayout()
        row.setSpacing(8)
        lab = QLabel("Has it" if f.kind == "part" else texts.label(path[-1]))
        lab.setFixedWidth(146)
        lab.setWordWrap(True)
        ed = self._editor(path, commit or partial(self.change, path))
        lab.setToolTip(f"{f.help}\n\n{path[-1]}" if f.help else path[-1])
        row.addWidget(lab, 0, Qt.AlignmentFlag.AlignTop if f.kind in ("pairs",) or path[-1] == "description"
                      else Qt.AlignmentFlag.AlignVCenter)
        wide = isinstance(ed, (fields.LongText, fields.LineText, fields.Names, fields.Pairs, QLineEdit)) \
            and not isinstance(ed, fields.NumberEdit)
        row.addWidget(ed, 1 if wide else 0)
        if not wide:
            unit = QLabel(texts.UNITS.get(path[-1], "") if f.kind in ("int", "float") else "")
            unit.setObjectName("dim")
            unit.setFixedWidth(40)
            row.addWidget(unit)
            tip = QLabel(texts.help_for(f, path[0]))
            tip.setObjectName("help")
            tip.setWordWrap(True)
            row.addWidget(tip, 1)
        reset = QPushButton("RESET")
        reset.setObjectName("reset")
        reset.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        keep = reset.sizePolicy()
        keep.setRetainSizeWhenHidden(True)
        reset.setSizePolicy(keep)
        reset.clicked.connect(partial(self._reset, path))
        row.addWidget(reset, 0, Qt.AlignmentFlag.AlignTop)
        lay.addLayout(row)
        self._rows[path] = (lab, ed, reset)

    def _reset(self, path, *_args) -> None:
        self.change(path, copy.deepcopy(self.doc.saved_value(path)), rebuild=True)

    def _link(self, lay, text: str, place, tip: str = "") -> None:
        b = QPushButton(text)
        b.setObjectName("link")
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setToolTip(tip)
        b.clicked.connect(lambda: self.go_to(place))
        lay.addWidget(b)

    def _weapon_links(self, lay, place) -> None:
        mult = self.doc.value(place + ("damage_mult",)) if place[0] == "units" else 1
        for wid in self.doc.value(place + ("weapons",)):
            w = ("weapons", wid)
            if self.doc.get(w) is MISSING:
                continue
            dmg, rng, cd = (self.doc.value(w + (n,)) for n in ("damage", "range", "cooldown"))
            n = len(self.doc.carriers(wid))
            self._link(lay, f"{self.doc.name_of(w)}: {number_text(round(float(dmg * mult), 2))} damage, "
                            f"{number_text(rng)} tiles, every {number_text(cd)} s", w,
                       "Open the weapon" + (f". {n} units and buildings use it" if n > 1 else ""))

    def _carriers(self, lay, wid: str) -> None:
        self._heading(lay, "USED BY - A CHANGE HERE AFFECTS ALL OF THEM")
        places = self.doc.carriers(wid)
        for p in places:
            off = "" if self.doc.value(p + ("available",)) else ", cannot be built"
            self._link(lay, f"{self.doc.name_of(p)}  ({FACTIONS[p[1]].name}{off})", p)
        if not places:
            lab = QLabel("No unit or building")
            lab.setObjectName("dim")
            lay.addWidget(lab)

    # -- changing --------------------------------------------------------------------
    def change(self, path, value, rebuild: bool = False) -> None:
        place, _rest = self.doc._split(path)
        if self.doc.set(path, value):
            if place == self.place and (rebuild or path[-1] in ("weapons", "roles", "damage_mult")):
                self._later(rebuild)
        self.refresh()

    def _later(self, _rebuild) -> None:
        """Build the right side again once the widget that changed is done."""
        QTimer.singleShot(0, lambda: self.show_entry(self.place, keep=True))

    def undo(self) -> None:
        if self.kind == "maps":
            self.maps.undo()
            return
        self.flush()
        self._step(self.doc.undo())

    def redo(self) -> None:
        if self.kind == "maps":
            self.maps.redo()
            return
        self.flush()
        self._step(self.doc.redo())

    def _step(self, path) -> None:
        if path is None:
            return
        if path == WHOLE:
            self.show_kind(self.kind)
            return
        place, _rest = self.doc._split(path)
        if place != self.place:
            self.go_to(place)
        else:
            self.show_entry(place, keep=True)
        self.refresh()

    def _head(self) -> None:
        p = self.place
        if p is None:
            for w in (self.name, self.sub, self.note):
                w.clear()
            self.pic.hide()
            return
        self.name.setText(self.doc.name_of(p))
        self.sub.setText(p[-1] if p[0] == "weapons" else f"{FACTIONS[p[1]].name}  -  {p[-1]}")
        pix = look.picture(p[0], p[1], p[-1], 132, 88)
        self.pic.setPixmap(pix)
        self.pic.setVisible(not pix.isNull())
        note = self.doc.sale_gap(p)
        if note:
            pass
        elif p[0] != "weapons" and not self.doc.value(p + ("available",)):
            note = f"The {FACTIONS[p[1]].name} cannot build this."
        elif self.doc.outdated_text(p):
            note = "Values changed: check whether the description still names the old numbers."
        elif any(q[:3] == p and (self.doc.field(q).kind == "part" or q[3] in ("abilities", "category"))
                 for q, _a, _b in self.doc.changes()):
            note = "Abilities are tied to the game's code: try this one in a game before you keep it."
        self.note.setText(note)
        self.note.setVisible(bool(note))

    def _marks(self) -> None:
        """Highlight changed fields and offer to reset them."""
        for path, (lab, ed, reset) in self._rows.items():
            f = self.doc.field(path)
            changed = (self.doc.value(path) is None) != (self.doc.saved_value(path) is None) \
                if f.kind == "part" else self.doc.is_changed(path)
            if bool(lab.property("changed")) != changed:
                lab.setProperty("changed", changed)
                fields.restyle(lab)
            reset.setVisible(changed)
            if changed and f.kind != "part":
                reset.setToolTip("Back to " + self.short(path, self.doc.saved_value(path)))
            v = self.doc.value(path)
            if hasattr(ed, "show_value") and not ed.hasFocus():
                ed.show_value(v is not None if f.kind == "part" else v)

    def say(self, text: str, kind: str = "dim") -> None:
        self.status.setText(text)
        self.status.setObjectName(kind)
        fields.restyle(self.status)

    def refresh(self) -> None:
        """After a change: list, marks, buttons and the check of the whole."""
        if self.kind == "maps":
            self.maps.refresh()
            return
        self.table.refresh()
        self._head()
        self._marks()
        n = len(self.doc.changes())
        why = self.doc.problem()
        self.undo_b.setEnabled(self.doc.can_undo)
        self.redo_b.setEnabled(self.doc.can_redo)
        self.list_b.setEnabled(n > 0)
        self.list_b.setText(f"CHANGES ({n})" if n else "CHANGES")
        self.save_b.setEnabled(self.doc.dirty and not why)
        if why:
            self.say("The game would not start with this: " + why, "bad")
        elif n:
            self.say(f"{n} change{'s' if n > 1 else ''} not saved yet", "warn")
        else:
            self.say("Double-click a number in the list to change it. Percentages work too: +10%")

    # -- saving --------------------------------------------------------------------------
    def ask(self, title: str, text: str, yes: str, no: str = "CANCEL") -> bool:
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setText(text)
        y = box.addButton(yes, QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(box.addButton(no, QMessageBox.ButtonRole.RejectRole))
        box.exec()
        return box.clickedButton() is y

    def default(self) -> None:
        """DEFAULT: one entry or everything as the game comes with it."""
        self.flush()
        box = QMessageBox(self)
        box.setWindowTitle("Default")
        box.setText("Go back to the values the game comes with?\n\nUNDO takes it back. "
                    "The game only changes when you press SAVE.")
        one = box.addButton(f"ONLY {self.doc.name_of(self.place).upper()}", QMessageBox.ButtonRole.AcceptRole) \
            if self.place is not None else None
        every = box.addButton("EVERYTHING", QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(box.addButton("CANCEL", QMessageBox.ButtonRole.RejectRole))
        box.exec()
        b = box.clickedButton()
        if b is not None and b in (one, every):
            self.to_default(None if b is every else self.place)

    def to_default(self, place=None) -> None:
        name = "Everything" if place is None else self.doc.name_of(place)
        try:
            changed = self.doc.set_default(place)
        except StatsError as e:
            self.say(f"The default values cannot be read: {e}", "bad")
            return
        self.show_kind(self.kind)
        self.say(f"{name} has its default values again. Press SAVE to use them in the game." if changed else
                 f"{name} already has its default values.", "good" if changed else "dim")

    def load(self) -> None:
        if self.kind == "maps":
            self.maps.open()
            return
        self.flush()
        path, _f = QFileDialog.getOpenFileName(self, "Load settings", settings_dir(), "Settings (*.json)")
        if path:
            self.load_settings(path)

    def load_settings(self, path: str) -> None:
        name = os.path.basename(path)
        try:
            changed, kept, dropped = self.doc.load_from(path)
        except StatsError as e:
            self.say(f"{name} cannot be used: {e}", "bad")
            return
        self.show_kind(self.kind)
        text = f"{name} is loaded. Press SAVE to use it in the game." if changed else \
            f"{name} holds the values that are here already."
        if kept:
            text += f" {kept} entries are not in the file and have their default values."
        if dropped:
            text += f" {dropped} values of it are unknown to this version of the game."
        self.say(text, "warn" if kept or dropped else "good")

    def save_as(self) -> None:
        if self.kind == "maps":
            self.maps.save_as()
            return
        self.flush()
        path, _f = QFileDialog.getSaveFileName(self, "Save settings as", os.path.join(settings_dir(), "my balance.json"),
                                               "Settings (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            self.doc.save_as(path)
        except OSError as e:
            self.say(f"Not saved: {e}", "bad")
            return
        self.say(f"All values are in {os.path.basename(path)} now. The game itself uses what SAVE writes.", "good")

    def save(self, overwrite: bool = False) -> bool:
        return self.maps.save() if self.kind == "maps" else self.save_stats(overwrite)

    def save_stats(self, overwrite: bool = False) -> bool:
        self.flush()
        if not self.doc.dirty:
            return True
        try:
            names = self.doc.save(overwrite is True)
        except Conflict as e:
            if self.ask("Changed on disk", f"{e} was changed by another program since the editor read it.\n\n"
                        "Saving replaces those changes with yours.", "REPLACE IT"):
                return self.save_stats(True)
            return False
        except (StatsError, OSError) as e:
            self.refresh()
            self.say(f"Not saved: {e}", "bad")
            return False
        self.refresh()
        self.say("Saved " + ", ".join(n + ".json" for n in names) + ". The game uses it at its next start.", "good")
        return True

    def closeEvent(self, ev):
        self.flush()
        self.maps.flush()
        what = [f"{len(self.doc.changes())} changed values"] if self.doc.dirty else []
        if self.maps.dirty:
            what.append(f"the map \"{self.maps.doc.src.name or 'without a name'}\"")
        if not what:
            ev.accept()
            return
        box = QMessageBox(self)
        box.setWindowTitle("Unsaved changes")
        box.setText("Not saved yet: " + " and ".join(what) + ".")
        save = box.addButton("SAVE", QMessageBox.ButtonRole.AcceptRole)
        drop = box.addButton("DISCARD", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("CANCEL", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        b = box.clickedButton()
        ok = b is drop
        if b is save:
            ok = not self.doc.dirty or self.save_stats()
            if ok and self.maps.dirty:
                self.show_kind("maps")
                ok = self.maps.save()
        ev.setAccepted(ok)
