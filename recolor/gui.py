"""PNG Recolor Tool - PySide6 GUI.

Run:  python -m recolor.gui [image.png]
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QAction, QBrush, QColor, QConicalGradient, QIcon, QImage,
                           QKeySequence, QPainter, QPen, QPixmap, QRadialGradient)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout,
                               QGraphicsPixmapItem, QGraphicsScene, QGraphicsView,
                               QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QPushButton, QScrollArea, QSlider, QSpinBox, QSplitter,
                               QToolButton, QVBoxLayout, QWidget)

from .core import ImageData, Recipe, Rule, analyze_palette, color_lch, recolor_file

PROXY_MAX = 2048      # interactive preview resolution (long side)
FULL_DELAY_MS = 350   # full-res render after the user stops dragging


# ----------------------------------------------------------------------------
# Widgets
# ----------------------------------------------------------------------------

class ColorWheel(QWidget):
    """Hue = angle, saturation = radius. Value comes from an external slider."""
    colorChanged = Signal(QColor)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(180, 180)
        self.h, self.s, self.v = 0.0, 1.0, 1.0
        self.setCursor(Qt.CrossCursor)

    def color(self) -> QColor:
        return QColor.fromHsvF(self.h / 360.0, self.s, self.v)

    def setColor(self, c: QColor):
        h, s, v, _ = c.getHsvF()
        if h >= 0:          # achromatic colors report hue -1: keep current hue
            self.h = h * 360.0
        self.s, self.v = s, v
        self.update()

    def setValue(self, v: float):
        self.v = v
        self.update()
        self.colorChanged.emit(self.color())

    def _geom(self):
        r = min(self.width(), self.height()) / 2 - 6
        return QPointF(self.width() / 2, self.height() / 2), r

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c, r = self._geom()
        cg = QConicalGradient(c, 0)
        for i in range(13):
            cg.setColorAt(i / 12, QColor.fromHsvF((i / 12) % 1.0, 1, 1))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(cg))
        p.drawEllipse(c, r, r)
        rg = QRadialGradient(c, r)
        rg.setColorAt(0, QColor(255, 255, 255, 255))
        rg.setColorAt(1, QColor(255, 255, 255, 0))
        p.setBrush(QBrush(rg))
        p.drawEllipse(c, r, r)
        if self.v < 1:
            p.setBrush(QColor(0, 0, 0, int((1 - self.v) * 255)))
            p.drawEllipse(c, r, r)
        a = math.radians(self.h)
        m = QPointF(c.x() + math.cos(a) * self.s * r, c.y() - math.sin(a) * self.s * r)
        p.setBrush(self.color())
        p.setPen(QPen(Qt.white if self.v < 0.6 else Qt.black, 2))
        p.drawEllipse(m, 7, 7)

    def _pick(self, pos):
        c, r = self._geom()
        dx, dy = pos.x() - c.x(), c.y() - pos.y()
        self.h = (math.degrees(math.atan2(dy, dx)) + 360) % 360
        self.s = min(math.hypot(dx, dy) / r, 1.0)
        self.update()
        self.colorChanged.emit(self.color())

    def mousePressEvent(self, e):
        self._pick(e.position())

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self._pick(e.position())


class Swatch(QToolButton):
    def __init__(self, hex_color="#FFFFFF", size=28, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.setColor(hex_color)

    def setColor(self, hex_color: str):
        self.hex = hex_color
        self.setStyleSheet(f"QToolButton{{background:{hex_color};border:1px solid #555;border-radius:4px}}"
                           f"QToolButton:hover{{border:2px solid #0af}}")
        self.setToolTip(hex_color)


class ImageView(QGraphicsView):
    picked = Signal(int, int)  # image pixel coords

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.item = QGraphicsPixmapItem()
        self.item.setTransformationMode(Qt.FastTransformation)
        self.scene().addItem(self.item)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QColor(60, 60, 60))
        self.picking = False
        self.full_size = (1, 1)

    def setPicking(self, on: bool):
        self.picking = on
        self.setDragMode(QGraphicsView.NoDrag if on else QGraphicsView.ScrollHandDrag)
        self.viewport().setCursor(Qt.CrossCursor if on else Qt.OpenHandCursor)

    def setImage(self, qimg: QImage, full_size):
        """qimg may be a downscaled proxy; it is scaled so scene units = full-res pixels."""
        self.full_size = full_size
        self.item.setPixmap(QPixmap.fromImage(qimg))
        self.item.setScale(full_size[0] / qimg.width())
        self.scene().setSceneRect(QRectF(0, 0, *full_size))

    def fit(self):
        self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)

    def wheelEvent(self, e):
        f = 1.25 if e.angleDelta().y() > 0 else 0.8
        self.scale(f, f)

    def mousePressEvent(self, e):
        if self.picking and e.button() == Qt.LeftButton:
            p = self.mapToScene(e.position().toPoint())
            self.picked.emit(int(p.x()), int(p.y()))
            return
        super().mousePressEvent(e)


def labeled_slider(lo, hi, val, suffix=""):
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(val)
    lab = QLabel()
    lab.setMinimumWidth(44)
    lab.setText(f"{val}{suffix}")
    s.valueChanged.connect(lambda v: lab.setText(f"{v}{suffix}"))
    lay.addWidget(s)
    lay.addWidget(lab)
    return w, s


def to_qimage(arr: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(arr)
    h, w, _ = arr.shape
    return QImage(arr.data, w, h, w * 4, QImage.Format_RGBA8888).copy()


# ----------------------------------------------------------------------------
# Main window
# ----------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PNG Recolor Tool")
        self.resize(1500, 900)
        self.setAcceptDrops(True)

        self.path: Path | None = None
        self.data: ImageData | None = None
        self.proxy: ImageData | None = None
        self.rules: list[Rule] = [Rule(mode="palette")]
        self.variants: list[Recipe] = []
        self._sync = False
        self.show_original = False

        self.full_timer = QTimer(self, singleShot=True, interval=FULL_DELAY_MS)
        self.full_timer.timeout.connect(lambda: self.render(full=True))

        self.view = ImageView()
        self.view.picked.connect(self.on_picked)

        panel = QWidget()
        pl = QVBoxLayout(panel)
        pl.addWidget(self._build_file_box())
        pl.addWidget(self._build_palette_box())
        pl.addWidget(self._build_rules_box())
        pl.addWidget(self._build_editor_box())
        pl.addWidget(self._build_variant_box())
        pl.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(480)

        split = QSplitter()
        split.addWidget(self.view)
        split.addWidget(scroll)
        split.setStretchFactor(0, 1)
        split.setSizes([1020, 480])
        self.setCentralWidget(split)
        self.statusBar().showMessage("PNG를 열거나 창에 끌어다 놓으세요.  휠: 확대/축소  드래그: 이동  Space 누르고 있기: 원본 비교")

        for key, fn in [(QKeySequence.Open, self.open_dialog), (QKeySequence.Save, self.export_current),
                        ("F", lambda: self.view.fit())]:
            a = QAction(self)
            a.setShortcut(key)
            a.triggered.connect(fn)
            self.addAction(a)

        self.refresh_rule_list()
        self.load_rule_to_editor()

    # ---------- UI builders ----------
    def _build_file_box(self):
        box = QGroupBox("파일")
        lay = QHBoxLayout(box)
        for text, fn in [("열기", self.open_dialog), ("화면 맞춤 (F)", lambda: self.view.fit())]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            lay.addWidget(b)
        self.btn_orig = QPushButton("원본 보기")
        self.btn_orig.setCheckable(True)
        self.btn_orig.toggled.connect(self.set_show_original)
        lay.addWidget(self.btn_orig)
        return box

    def _build_palette_box(self):
        box = QGroupBox("색 분석 (클릭하면 현재 규칙의 원본 색으로 지정)")
        self.palette_grid = QGridLayout(box)
        self.palette_grid.setSpacing(4)
        return box

    def _build_rules_box(self):
        box = QGroupBox("변경 규칙 (위에서부터 적용, 각 규칙은 원본 색 기준)")
        lay = QVBoxLayout(box)
        self.rule_list = QListWidget()
        self.rule_list.setMaximumHeight(110)
        self.rule_list.currentRowChanged.connect(lambda _: self.load_rule_to_editor())
        lay.addWidget(self.rule_list)
        row = QHBoxLayout()
        for text, fn in [("+ 추가", self.add_rule), ("복제", self.dup_rule), ("삭제", self.del_rule)]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)
        return box

    def _build_editor_box(self):
        box = QGroupBox("규칙 편집")
        lay = QVBoxLayout(box)

        # source
        src_row = QHBoxLayout()
        src_row.addWidget(QLabel("원본 색"))
        self.src_swatch = Swatch()
        src_row.addWidget(self.src_swatch)
        self.src_hex = QLineEdit()
        self.src_hex.setMaximumWidth(90)
        self.src_hex.editingFinished.connect(self.on_src_hex)
        src_row.addWidget(self.src_hex)
        self.btn_pick = QPushButton("스포이드")
        self.btn_pick.setCheckable(True)
        self.btn_pick.toggled.connect(self.view.setPicking)
        src_row.addWidget(self.btn_pick)
        self.chk_enabled = QCheckBox("사용")
        self.chk_enabled.toggled.connect(self.on_editor_changed)
        src_row.addWidget(self.chk_enabled)
        src_row.addStretch(1)
        lay.addLayout(src_row)

        # target: wheel + value + rgb + hex
        tgt_row = QHBoxLayout()
        self.wheel = ColorWheel()
        self.wheel.colorChanged.connect(self.on_wheel)
        tgt_row.addWidget(self.wheel, 1)
        self.val_slider = QSlider(Qt.Vertical)
        self.val_slider.setRange(0, 100)
        self.val_slider.setToolTip("명도 (Value)")
        self.val_slider.valueChanged.connect(lambda v: (not self._sync) and self.wheel.setValue(v / 100))
        tgt_row.addWidget(self.val_slider)
        side = QVBoxLayout()
        side.addWidget(QLabel("바꿀 색"))
        self.tgt_swatch = Swatch(size=48)
        side.addWidget(self.tgt_swatch)
        form = QFormLayout()
        self.spin = []
        for ch in "RGB":
            sp = QSpinBox()
            sp.setRange(0, 255)
            sp.valueChanged.connect(self.on_rgb_spin)
            form.addRow(ch, sp)
            self.spin.append(sp)
        self.tgt_hex = QLineEdit()
        self.tgt_hex.setMaximumWidth(90)
        self.tgt_hex.editingFinished.connect(self.on_tgt_hex)
        form.addRow("HEX", self.tgt_hex)
        side.addLayout(form)
        side.addStretch(1)
        tgt_row.addLayout(side)
        lay.addLayout(tgt_row)

        quick = QHBoxLayout()
        quick.addWidget(QLabel("빠른 색"))
        for hx in ["#FFFFFF", "#2B2B2B", "#8A8A8A", "#D93030", "#F08A24", "#3A6FE0",
                   "#3BAA5C", "#9B59B6", "#F2A7C3", "#7A4A2A"]:
            sw = Swatch(hx, 22)
            sw.clicked.connect(lambda _=False, h=hx: self.set_target(h))
            quick.addWidget(sw)
        quick.addStretch(1)
        lay.addLayout(quick)

        f2 = QFormLayout()
        self.cb_mode = QComboBox()
        self.cb_mode.addItem("팔레트 (정확 교체, 눈/귀처럼 비슷한 색 분리)", "palette")
        self.cb_mode.addItem("색상 범위 (그라데이션/칠이 많은 그림)", "hue")
        self.cb_mode.currentIndexChanged.connect(self.on_editor_changed)
        f2.addRow("선택 방식", self.cb_mode)
        w, self.sl_tol = labeled_slider(0, 90, 25, "°")
        f2.addRow("색상 범위", w)
        w, self.sl_fea = labeled_slider(1, 60, 15, "°")
        f2.addRow("부드러움", w)
        w, self.sl_chroma = labeled_slider(0, 200, 200, "%")
        f2.addRow("채도 상한", w)
        w, self.sl_str = labeled_slider(0, 100, 100, "%")
        f2.addRow("강도", w)
        for s in (self.sl_tol, self.sl_fea, self.sl_chroma, self.sl_str):
            s.valueChanged.connect(self.on_editor_changed)
        lay.addLayout(f2)
        hint = QLabel("팔레트 방식: 원본 색 그 자체와 외곽선 경계의 중간색만 바꿉니다. 범위/부드러움/채도 상한은 "
                      "색상 범위 방식에서만 쓰입니다.\n"
                      "안전 범위: 바꿀 색은 너무 흰색/검정보다 중간 밝기(파스텔~중간 톤)가 깔끔합니다.")
        hint.setStyleSheet("color:#888")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        return box

    def _build_variant_box(self):
        box = QGroupBox("버전 (레시피)")
        lay = QVBoxLayout(box)
        row = QHBoxLayout()
        self.var_name = QLineEdit("red")
        row.addWidget(self.var_name)
        b = QPushButton("현재 상태를 버전으로 저장")
        b.clicked.connect(self.add_variant)
        row.addWidget(b)
        lay.addLayout(row)
        self.var_list = QListWidget()
        self.var_list.setMaximumHeight(120)
        self.var_list.setSelectionMode(QListWidget.ExtendedSelection)
        self.var_list.itemDoubleClicked.connect(self.load_variant)
        lay.addWidget(self.var_list)
        grid = QGridLayout()
        btns = [("불러오기 (더블클릭)", lambda: self.load_variant(self.var_list.currentItem())),
                ("버전 삭제", self.del_variant),
                ("선택 버전 내보내기", lambda: self.export_variants(selected=True)),
                ("전체 버전 내보내기", lambda: self.export_variants(selected=False)),
                ("레시피 파일 열기", self.import_recipe),
                ("현재 결과 PNG 저장 (Ctrl+S)", self.export_current),
                ("여러 파일에 일괄 적용", self.batch_apply)]
        for i, (t, fn) in enumerate(btns):
            b = QPushButton(t)
            b.clicked.connect(fn)
            grid.addWidget(b, i // 2, i % 2)
        lay.addLayout(grid)
        return box

    # ---------- file ----------
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            self.open_image(urls[0].toLocalFile())

    def open_dialog(self):
        p, _ = QFileDialog.getOpenFileName(self, "이미지 열기", str(self.path.parent if self.path else ""),
                                           "Images (*.png *.gif *.jpg *.jpeg *.webp *.tga *.bmp)")
        if p:
            self.open_image(p)

    def open_image(self, p):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.path = Path(p)
            with Image.open(p) as im:
                im.seek(0)
                rgba = im.convert("RGBA")
            self.data = ImageData(rgba)
            w, h = rgba.size
            sc = min(1.0, PROXY_MAX / max(w, h))
            self.proxy = ImageData(rgba.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.LANCZOS)) \
                if sc < 1 else self.data
            self.build_palette()
        finally:
            QApplication.restoreOverrideCursor()
        self.setWindowTitle(f"PNG Recolor Tool - {self.path.name}")
        self.render(full=False)
        self.full_timer.start()
        self.view.fit()
        self.statusBar().showMessage(f"{self.path.name}  {self.data.size[0]}x{self.data.size[1]}  "
                                     f"고유 색 {len(self.data.colors):,}개")

    def build_palette(self):
        while self.palette_grid.count():
            self.palette_grid.takeAt(0).widget().deleteLater()
        pal = analyze_palette(self.data, k=12)
        # chromatic colors first (those are what you usually want to change)
        pal.sort(key=lambda t: (color_lch(t[0])[1] < 0.035, -t[1]))
        for i, (hx, share) in enumerate(pal):
            cell = QWidget()
            v = QVBoxLayout(cell)
            v.setContentsMargins(0, 0, 0, 0)
            v.setSpacing(0)
            sw = Swatch(hx, 34)
            sw.setToolTip(f"{hx}  {share * 100:.2f}%")
            sw.clicked.connect(lambda _=False, h=hx: self.set_source(h))
            v.addWidget(sw, alignment=Qt.AlignHCenter)
            lab = QLabel(f"{share * 100:.1f}%")
            lab.setStyleSheet("font-size:10px;color:#888")
            v.addWidget(lab, alignment=Qt.AlignHCenter)
            self.palette_grid.addWidget(cell, i // 6, i % 6)
        # first open: point the default rule at the dominant chromatic color
        chroma = [hx for hx, _ in pal if color_lch(hx)[1] >= 0.035]
        if chroma and len(self.rules) == 1 and self.rules[0].source == Rule().source:
            self.rules[0].source = chroma[0]
            self.refresh_rule_list()
            self.load_rule_to_editor()

    # ---------- rendering ----------
    def schedule_render(self):
        self.render(full=False)
        self.full_timer.start()

    def render(self, full: bool):
        if not self.data:
            return
        src = self.data if full else self.proxy
        rules = [] if self.show_original else self.rules
        self.view.setImage(to_qimage(src.render_array(rules)), self.data.size)

    def set_show_original(self, on):
        self.show_original = on
        self.render(full=True)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self.btn_orig.setChecked(True)
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self.btn_orig.setChecked(False)
        super().keyReleaseEvent(e)

    # ---------- rules ----------
    def cur_rule(self) -> Rule | None:
        i = self.rule_list.currentRow()
        return self.rules[i] if 0 <= i < len(self.rules) else None

    def _rule_icon(self, r: Rule):
        pm = QPixmap(40, 18)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.fillRect(0, 0, 18, 18, QColor(r.source))
        p.fillRect(22, 0, 18, 18, QColor(r.target))
        p.end()
        return QIcon(pm)

    def refresh_rule_list(self):
        row = max(self.rule_list.currentRow(), 0)
        self.rule_list.blockSignals(True)
        self.rule_list.clear()
        for i, r in enumerate(self.rules):
            it = QListWidgetItem(self._rule_icon(r),
                                 f"{i + 1}. {r.source} → {r.target}" + ("" if r.enabled else "  (꺼짐)"))
            self.rule_list.addItem(it)
        self.rule_list.setCurrentRow(min(row, len(self.rules) - 1))
        self.rule_list.blockSignals(False)

    def update_current_item(self):
        r, i = self.cur_rule(), self.rule_list.currentRow()
        if r is None:
            return
        it = self.rule_list.item(i)
        it.setIcon(self._rule_icon(r))
        it.setText(f"{i + 1}. {r.source} → {r.target}" + ("" if r.enabled else "  (꺼짐)"))

    def add_rule(self):
        self.rules.append(Rule(source=self.cur_rule().source if self.cur_rule() else Rule().source, mode="palette"))
        self.refresh_rule_list()
        self.rule_list.setCurrentRow(len(self.rules) - 1)
        self.schedule_render()

    def dup_rule(self):
        r = self.cur_rule()
        if r:
            self.rules.append(copy.deepcopy(r))
            self.refresh_rule_list()
            self.rule_list.setCurrentRow(len(self.rules) - 1)

    def del_rule(self):
        i = self.rule_list.currentRow()
        if 0 <= i < len(self.rules) and len(self.rules) > 1:
            del self.rules[i]
            self.refresh_rule_list()
            self.load_rule_to_editor()
            self.schedule_render()

    def load_rule_to_editor(self):
        r = self.cur_rule()
        if not r:
            return
        self._sync = True
        self.src_swatch.setColor(r.source)
        self.src_hex.setText(r.source)
        self.chk_enabled.setChecked(r.enabled)
        self.sl_tol.setValue(int(r.tolerance))
        self.sl_fea.setValue(int(r.feather))
        self.sl_chroma.setValue(int(r.chroma_limit))
        self.sl_str.setValue(int(r.strength * 100))
        self.cb_mode.setCurrentIndex(max(self.cb_mode.findData(r.mode), 0))
        for s in (self.sl_tol, self.sl_fea, self.sl_chroma):
            s.parentWidget().setEnabled(r.mode == "hue")
        self._show_target(r.target, update_wheel=True)
        self._sync = False

    def _show_target(self, hx, update_wheel):
        c = QColor(hx)
        self.tgt_swatch.setColor(hx)
        self.tgt_hex.setText(hx)
        for sp, v in zip(self.spin, (c.red(), c.green(), c.blue())):
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)
        if update_wheel:
            self.wheel.setColor(c)
            self.val_slider.blockSignals(True)
            self.val_slider.setValue(int(round(self.wheel.v * 100)))
            self.val_slider.blockSignals(False)

    def on_editor_changed(self, *_):
        r = self.cur_rule()
        if self._sync or not r:
            return
        r.enabled = self.chk_enabled.isChecked()
        r.tolerance = float(self.sl_tol.value())
        r.feather = float(self.sl_fea.value())
        r.chroma_limit = float(self.sl_chroma.value())
        r.strength = self.sl_str.value() / 100
        r.mode = self.cb_mode.currentData()
        for s in (self.sl_tol, self.sl_fea, self.sl_chroma):
            s.parentWidget().setEnabled(r.mode == "hue")
        self.update_current_item()
        self.schedule_render()

    def set_target(self, hx, update_wheel=True):
        r = self.cur_rule()
        if not r:
            return
        r.target = QColor(hx).name().upper()
        self._sync = True
        self._show_target(r.target, update_wheel)
        self._sync = False
        self.update_current_item()
        self.schedule_render()

    def set_source(self, hx):
        r = self.cur_rule()
        if not r:
            return
        r.source = QColor(hx).name().upper()
        self.src_swatch.setColor(r.source)
        self.src_hex.setText(r.source)
        self.update_current_item()
        self.schedule_render()

    def on_wheel(self, c: QColor):
        if not self._sync:
            self.set_target(c.name(), update_wheel=False)

    def on_rgb_spin(self):
        if not self._sync:
            self.set_target(QColor(*[s.value() for s in self.spin]).name())

    def on_tgt_hex(self):
        if QColor.isValidColorName(self.tgt_hex.text()):
            self.set_target(self.tgt_hex.text())

    def on_src_hex(self):
        if QColor.isValidColorName(self.src_hex.text()):
            self.set_source(self.src_hex.text())

    def on_picked(self, x, y):
        if self.data:
            self.set_source(self.data.pixel_color(x, y))
            self.btn_pick.setChecked(False)

    # ---------- variants / export ----------
    def out_dir(self) -> Path:
        d = (self.path.parent if self.path else Path.cwd()) / "recolor_output"
        d.mkdir(exist_ok=True)
        return d

    def add_variant(self):
        name = self.var_name.text().strip() or f"v{len(self.variants) + 1}"
        rec = Recipe(rules=copy.deepcopy(self.rules), name=name,
                     source_image=self.path.name if self.path else "")
        existing = [i for i, v in enumerate(self.variants) if v.name == name]
        if existing:
            self.variants[existing[0]] = rec
        else:
            self.variants.append(rec)
        self.refresh_variants()
        self.statusBar().showMessage(f"버전 '{name}' 저장됨 (아직 파일로 내보내지 않음)")

    def refresh_variants(self):
        self.var_list.clear()
        for v in self.variants:
            first = v.rules[0] if v.rules else Rule()
            self.var_list.addItem(QListWidgetItem(self._rule_icon(first), f"{v.name}  ({len(v.rules)}개 규칙)"))

    def load_variant(self, item):
        if item is None:
            return
        v = self.variants[self.var_list.row(item)]
        self.rules = copy.deepcopy(v.rules) or [Rule(mode="palette")]
        self.var_name.setText(v.name)
        self.refresh_rule_list()
        self.rule_list.setCurrentRow(0)
        self.load_rule_to_editor()
        self.schedule_render()

    def del_variant(self):
        for it in sorted(self.var_list.selectedItems(), key=self.var_list.row, reverse=True):
            del self.variants[self.var_list.row(it)]
        self.refresh_variants()

    def _export(self, rec: Recipe) -> Path:
        stem = self.path.stem
        ext = ".gif" if self.path.suffix.lower() == ".gif" else ".png"
        dst = self.out_dir() / f"{stem}__{rec.name}{ext}"
        if ext == ".gif":
            recolor_file(self.path, dst, rec.rules)
        else:
            self.data.render(rec.rules).save(dst)
        rec.save(dst.with_suffix(".json"))
        return dst

    def export_current(self):
        if not self.data:
            return
        name = self.var_name.text().strip() or "edit"
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            dst = self._export(Recipe(rules=copy.deepcopy(self.rules), name=name, source_image=self.path.name))
        finally:
            QApplication.restoreOverrideCursor()
        self.statusBar().showMessage(f"저장됨: {dst}  (+ 레시피 .json)")

    def export_variants(self, selected: bool):
        if not self.data:
            return
        idx = [self.var_list.row(i) for i in self.var_list.selectedItems()] if selected \
            else list(range(len(self.variants)))
        if not idx:
            QMessageBox.information(self, "버전", "내보낼 버전이 없습니다. 먼저 '현재 상태를 버전으로 저장'을 누르세요.")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            outs = [self._export(self.variants[i]) for i in idx]
        finally:
            QApplication.restoreOverrideCursor()
        self.statusBar().showMessage(f"{len(outs)}개 내보냄 → {self.out_dir()}")

    def import_recipe(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "레시피 열기", str(self.out_dir() if self.path else ""),
                                                "Recipe (*.json)")
        for p in paths:
            rec = Recipe.load(p)
            self.variants.append(rec)
        self.refresh_variants()

    def batch_apply(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "현재 규칙을 적용할 파일들", str(self.path.parent if self.path else ""),
                                                "Images (*.png *.gif)")
        if not paths:
            return
        name = self.var_name.text().strip() or "edit"
        rec = Recipe(rules=copy.deepcopy(self.rules), name=name)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for p in paths:
                p = Path(p)
                dst = p.parent / "recolor_output" / f"{p.stem}__{name}{p.suffix.lower()}"
                recolor_file(p, dst, rec.rules)
                rec.source_image = p.name
                rec.save(dst.with_suffix(".json"))
                self.statusBar().showMessage(f"처리 중: {p.name}")
                QApplication.processEvents()
        finally:
            QApplication.restoreOverrideCursor()
        self.statusBar().showMessage(f"{len(paths)}개 파일 일괄 적용 완료 → 각 폴더의 recolor_output/")


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    w = MainWindow()
    w.show()
    if len(sys.argv) > 1:
        w.open_image(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
