"""One editing widget per kind of field.  Each calls ``commit(new value)``."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)

from . import model
from .look import Combo, MetalButton, Switch


def restyle(w) -> None:
    w.style().unpolish(w)
    w.style().polish(w)


class NumberEdit(QLineEdit):
    """Takes a number or a change of it (+10%, *1.2); Up / Down go in small steps."""

    def __init__(self, value, whole, commit, parent=None):
        super().__init__(parent)
        self.whole, self.commit = whole, commit
        self.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.setFixedWidth(120)
        self.editingFinished.connect(self._finish)
        self.textEdited.connect(self._typed)
        self.show_value(value)

    def show_value(self, value) -> None:
        self.old = value
        self.setText(model.number_text(value))
        self._mark("")

    def _mark(self, why: str) -> None:
        self.setToolTip(why or "Type a number or a change: +10%  -5%  *1.2")
        if bool(self.property("bad")) != bool(why):
            self.setProperty("bad", bool(why))
            restyle(self)

    def _typed(self, _text) -> None:
        try:
            model.parse_number(self.text(), self.old, self.whole)
            self._mark("")
        except ValueError as e:
            self._mark(str(e))

    def _finish(self) -> None:
        if self.text() == model.number_text(self.old):
            return
        try:
            v = model.parse_number(self.text(), self.old, self.whole)
        except ValueError:
            self.show_value(self.old)           # not a number: back to what it was
            return
        self.show_value(v)
        self.commit(v)

    def keyPressEvent(self, ev):
        k = ev.key()
        if k == Qt.Key.Key_Escape and self.text() != model.number_text(self.old):
            self.show_value(self.old)
        elif k in (Qt.Key.Key_Up, Qt.Key.Key_Down) and isinstance(self.old, (int, float)):
            step = 1 if self.whole or abs(self.old) >= 10 else 0.1
            self._finish()                      # (what is typed counts first)
            v = round(self.old + (step if k == Qt.Key.Key_Up else -step), 4)
            self.show_value(v)
            self.commit(v)
        else:
            super().keyPressEvent(ev)


class LineText(QLineEdit):
    def __init__(self, value, commit, parent=None):
        super().__init__(parent)
        self.commit = commit
        self.show_value(value)
        self.editingFinished.connect(self._finish)

    def show_value(self, value) -> None:
        self.old = value
        self.setText(value or "")
        self.setCursorPosition(0)

    def _finish(self) -> None:
        if self.text() != (self.old or ""):
            self.old = self.text()
            self.commit(self.old)


class LongText(QPlainTextEdit):
    """The description; ``{building_role}`` stands for the faction's name of a building."""

    def __init__(self, value, commit, parent=None):
        super().__init__(parent)
        self.commit = commit
        self.setTabChangesFocus(True)
        self.setFixedHeight(92)
        self.show_value(value)

    def show_value(self, value) -> None:
        self.old = value
        self.setPlainText(value or "")

    def flush(self) -> None:
        text = " ".join(self.toPlainText().split("\n"))
        if text != self.old:
            self.old = text
            self.commit(text)

    def focusOutEvent(self, ev):
        super().focusOutEvent(ev)
        self.flush()


class Choice(Combo):
    def __init__(self, value, choices, names, commit, optional=False, parent=None):
        super().__init__(parent)
        if optional:
            self.addItem("none", None)
        if value is not None and value not in choices:
            choices = list(choices) + [value]
        for c in choices:
            self.addItem(names(c), c)
        self.setFixedWidth(168)                 # (as wide as a number with its unit)
        self.show_value(value)
        self.activated.connect(lambda _i: commit(self.currentData()))

    def show_value(self, value) -> None:
        self.setCurrentIndex(max(0, self.findData(value)))


class OnOff(Switch):
    def __init__(self, value, commit, parent=None):
        super().__init__(parent)
        self.show_value(value)
        self.clicked.connect(lambda on: commit(bool(on)))

    def show_value(self, value) -> None:
        self.setChecked(bool(value))


class PickDialog(QDialog):
    """Tick the entries of a list field.  Ticked ones keep their order (the first weapon
    is the main one); new ones come last."""

    def __init__(self, title, value, choices, names, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(420, 520)
        self.value = list(value)
        lay = QVBoxLayout(self)
        head = QLabel(title.upper())
        head.setObjectName("name")
        find = QLineEdit(placeholderText="Search")
        self.list = QListWidget()
        every = list(dict.fromkeys(list(value) + list(choices)))
        texts = [names(c) for c in every]
        for c, text in zip(every, texts):
            it = QListWidgetItem(text if texts.count(text) == 1 else f"{text}  ({c})")
            it.setData(Qt.ItemDataRole.UserRole, c)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if c in value else Qt.CheckState.Unchecked)
            self.list.addItem(it)
        find.textChanged.connect(self._filter)
        row = QHBoxLayout()
        ok, cancel = MetalButton("OK"), MetalButton("CANCEL")
        ok.setObjectName("go")
        ok.setDefault(True)
        ok.clicked.connect(self.accept)
        cancel.clicked.connect(self.reject)
        row.addWidget(cancel)
        row.addStretch()
        row.addWidget(ok)
        for w in (head, find, self.list):
            lay.addWidget(w)
        lay.addLayout(row)

    def _filter(self, text: str) -> None:
        for i in range(self.list.count()):
            it = self.list.item(i)
            it.setHidden(text.lower() not in it.text().lower())

    def picked(self) -> list:
        on = [self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())
              if self.list.item(i).checkState() == Qt.CheckState.Checked]
        return [v for v in self.value if v in on] + [v for v in on if v not in self.value]


class Names(QPushButton):
    """A list field: shows the names, a click opens :class:`PickDialog`."""

    def __init__(self, title, value, choices, names, commit, parent=None):
        super().__init__(parent)
        self.setObjectName("pick")
        self.title, self.choices, self.names, self.commit = title, choices, names, commit
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clicked.connect(self._pick)
        self.show_value(value)

    def show_value(self, value) -> None:
        self.old = list(value or ())
        self._elide()

    def _elide(self) -> None:
        text = ", ".join(self.names(v) for v in self.old) or "none"
        self.setText(self.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, max(60, self.width() - 22)))
        self.setToolTip(text)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._elide()

    def minimumSizeHint(self):
        s = super().minimumSizeHint()
        s.setWidth(80)
        return s

    def sizeHint(self):
        s = super().sizeHint()
        s.setWidth(220)
        return s

    def _pick(self) -> None:
        dlg = PickDialog(self.title, self.old, self.choices, self.names, self.window())
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.picked() != self.old:
            self.show_value(dlg.picked())
            self.commit(list(self.old))


class Pairs(QWidget):
    """Factors per armour class, damage type or role: one number each, empty = none."""

    def __init__(self, value, choices, names, commit, parent=None):
        super().__init__(parent)
        self.commit = commit
        self.edits = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        for c in dict.fromkeys([k for k, _v in value] + list(choices)):
            row = QHBoxLayout()
            ed = QLineEdit()
            ed.setFixedWidth(80)
            ed.setAlignment(Qt.AlignmentFlag.AlignRight)
            ed.editingFinished.connect(self._finish)
            row.addWidget(ed)
            lab = QLabel("x  " + names(c))
            lab.setObjectName("dim")
            row.addWidget(lab, 1)
            lay.addLayout(row)
            self.edits[c] = ed
        self.show_value(value)

    def show_value(self, value) -> None:
        self.old = [list(p) for p in value]
        have = dict(self.old)
        for c, ed in self.edits.items():
            ed.setText(model.number_text(have[c]) if c in have else "")

    def _finish(self) -> None:
        have, out = dict(self.old), []
        for c, ed in self.edits.items():
            if ed.text().strip():
                if c in have and ed.text() == model.number_text(have[c]):
                    out.append([c, have[c]])
                    continue
                try:
                    out.append([c, model.parse_number(ed.text(), have.get(c, 1.0), False)])
                except ValueError:
                    self.show_value(self.old)
                    return
        if out != self.old:
            self.show_value(out)
            self.commit(out)
