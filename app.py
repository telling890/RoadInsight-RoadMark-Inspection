"""RoadInsight 路面标线缺失智能巡检平台。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QDragEnterEvent, QDropEvent, QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QStatusBar,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QToolBar,
    QVBoxLayout,
    QWidget,
)
from ultralytics import YOLO

from models.register_ultralytics import register_custom_modules


ROOT = Path(__file__).resolve().parent
APP_NAME = "RoadInsight"
APP_VERSION = "1.0.0"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
DEFAULT_MODEL_CANDIDATES = (
    ROOT / "runs" / "train" / "exp_full_wise_iou" / "weights" / "best.pt",
    ROOT / "runs" / "train" / "best.pt",
    ROOT / "weights" / "best.pt",
    ROOT / "weights" / "yolo26n.pt",
    ROOT / "yolo26n.pt",
)


@dataclass(frozen=True)
class DetectionRecord:
    timestamp: str
    source: str
    frame: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


def resolve_weights(requested: str | Path | None = None) -> tuple[Path | str, bool]:
    """Resolve a model without silently substituting a missing requested file."""

    if requested:
        path = Path(requested).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"未找到指定模型权重: {path}")
        return path, path.name.lower() == "yolo26n.pt"

    env_path = os.getenv("ROADMARK_WEIGHTS")
    if env_path:
        path = Path(env_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"ROADMARK_WEIGHTS 指向的文件不存在: {path}")
        return path, path.name.lower() == "yolo26n.pt"

    for path in DEFAULT_MODEL_CANDIDATES:
        if path.exists():
            return path, path.name.lower() == "yolo26n.pt"
    return "yolo26n.pt", True


def export_detection_records(
    records: list[DetectionRecord], target: str | Path, metadata: dict[str, Any] | None = None
) -> Path:
    """Export the current inspection session as CSV or JSON."""

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".json":
        payload = {"metadata": metadata or {}, "detections": [asdict(record) for record in records]}
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    elif target.suffix.lower() == ".csv":
        fields = list(DetectionRecord.__dataclass_fields__)
        with target.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(asdict(record) for record in records)
    else:
        raise ValueError("检测报告只支持 .csv 或 .json")
    return target


def read_image(path: str | Path) -> np.ndarray | None:
    """Read image paths containing non-ASCII characters on Windows."""

    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, ValueError):
        return None


def write_image(path: str | Path, frame: np.ndarray) -> bool:
    suffix = Path(path).suffix.lower() or ".jpg"
    ok, encoded = cv2.imencode(suffix, frame)
    if not ok:
        return False
    try:
        encoded.tofile(str(path))
        return True
    except OSError:
        return False


def select_device() -> str:
    return "0" if torch.cuda.is_available() else "cpu"


def cv_to_pixmap(frame: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width, channels = rgb.shape
    image = QImage(rgb.data, width, height, channels * width, QImage.Format_RGB888)
    return QPixmap.fromImage(image.copy())


class ImagePane(QFrame):
    def __init__(self, title: str, empty_text: str) -> None:
        super().__init__()
        self.setObjectName("imagePane")
        self.setMinimumSize(360, 270)
        self._pixmap: QPixmap | None = None

        title_label = QLabel(title)
        title_label.setObjectName("paneTitle")
        self.image_label = QLabel(empty_text)
        self.image_label.setObjectName("imageCanvas")
        self.image_label.setAlignment(Qt.AlignCenter)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(title_label)
        layout.addWidget(self.image_label, stretch=1)

    def set_frame(self, frame: np.ndarray) -> None:
        self._pixmap = cv_to_pixmap(frame)
        self._refresh()

    def clear_frame(self, text: str) -> None:
        self._pixmap = None
        self.image_label.clear()
        self.image_label.setText(text)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        if self._pixmap is None:
            return
        size = self.image_label.size()
        self.image_label.setPixmap(self._pixmap.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation))


class MetricTile(QFrame):
    def __init__(self, label: str, value: str, accent: str) -> None:
        super().__init__()
        self.setObjectName("metricTile")
        self.setStyleSheet(f"QFrame#metricTile {{ border-top: 3px solid {accent}; }}")
        self.value_label = QLabel(value)
        self.value_label.setObjectName("metricValue")
        label_widget = QLabel(label)
        label_widget.setObjectName("metricLabel")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(2)
        layout.addWidget(self.value_label)
        layout.addWidget(label_widget)

    def set_value(self, value: str) -> None:
        self.value_label.setText(value)


class RoadMarkDemo(QMainWindow):
    """Competition-ready desktop inspection console."""

    def __init__(self, weights: str | Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} - 路面标线缺失智能巡检平台")
        self.resize(1480, 900)
        self.setMinimumSize(1120, 720)
        self.setAcceptDrops(True)

        register_custom_modules()
        self.device = select_device()
        self.model_path, self.using_baseline_model = resolve_weights(weights)
        self.model = self._load_model(self.model_path)
        self.cap: cv2.VideoCapture | None = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._next_frame)
        self.paused = False
        self.source_name = "未选择"
        self.source_kind = "idle"
        self.frame_index = 0
        self.last_raw_frame: np.ndarray | None = None
        self.last_result_frame: np.ndarray | None = None
        self.session_records: list[DetectionRecord] = []
        self.latencies: deque[float] = deque(maxlen=30)

        self._build_ui()
        self._apply_style()
        self._refresh_model_status()
        self._set_state("就绪", "请选择道路图片、视频或摄像头开始巡检")

    def _build_ui(self) -> None:
        self._build_toolbar()

        title = QLabel(APP_NAME)
        title.setObjectName("brandTitle")
        subtitle = QLabel("路面标线缺失智能巡检平台  /  COMPETITION CONSOLE")
        subtitle.setObjectName("brandSubtitle")
        title_stack = QVBoxLayout()
        title_stack.setSpacing(0)
        title_stack.addWidget(title)
        title_stack.addWidget(subtitle)

        self.state_badge = QLabel("就绪")
        self.state_badge.setObjectName("stateBadge")
        header = QHBoxLayout()
        header.addLayout(title_stack)
        header.addStretch()
        header.addWidget(self.state_badge)

        self.sidebar = self._build_sidebar()
        workspace = self._build_workspace()

        body = QHBoxLayout()
        body.setSpacing(14)
        body.addWidget(self.sidebar)
        body.addWidget(workspace, stretch=1)

        root_layout = QVBoxLayout()
        root_layout.setContentsMargins(18, 14, 18, 14)
        root_layout.setSpacing(14)
        root_layout.addLayout(header)
        root_layout.addLayout(body, stretch=1)

        central = QWidget()
        central.setLayout(root_layout)
        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar())
        self.statusBar().setSizeGripEnabled(False)

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("巡检工具")
        toolbar.setObjectName("mainToolbar")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.addToolBar(toolbar)
        style = self.style()

        self._add_action(toolbar, "图片", style.standardIcon(QStyle.SP_FileIcon), self.open_image)
        self._add_action(toolbar, "视频", style.standardIcon(QStyle.SP_MediaPlay), self.open_video)
        self._add_action(toolbar, "摄像头", style.standardIcon(QStyle.SP_ComputerIcon), self.open_camera)
        toolbar.addSeparator()
        self.pause_action = self._add_action(
            toolbar, "暂停", style.standardIcon(QStyle.SP_MediaPause), self.toggle_pause
        )
        self.stop_action = self._add_action(
            toolbar, "停止", style.standardIcon(QStyle.SP_MediaStop), self.stop_stream
        )
        toolbar.addSeparator()
        self.snapshot_action = self._add_action(
            toolbar, "保存快照", style.standardIcon(QStyle.SP_DialogSaveButton), self.save_snapshot
        )
        self.report_action = self._add_action(
            toolbar, "导出报告", style.standardIcon(QStyle.SP_DriveFDIcon), self.export_report
        )
        self.snapshot_action.setEnabled(False)
        self.report_action.setEnabled(False)

    def _build_sidebar(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("sidebarContent")
        panel.setMinimumHeight(680)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        model_group = QGroupBox("模型状态")
        model_layout = QVBoxLayout(model_group)
        self.model_name_label = QLabel()
        self.model_name_label.setObjectName("primaryText")
        self.model_name_label.setWordWrap(True)
        self.model_detail_label = QLabel()
        self.model_detail_label.setObjectName("secondaryText")
        self.model_detail_label.setWordWrap(True)
        load_button = QPushButton("  更换模型")
        load_button.setIcon(self.style().standardIcon(QStyle.SP_DialogOpenButton))
        load_button.clicked.connect(self.load_model)
        model_layout.addWidget(self.model_name_label)
        model_layout.addWidget(self.model_detail_label)
        model_layout.addWidget(load_button)

        settings_group = QGroupBox("推理参数")
        settings = QGridLayout(settings_group)
        self.confidence_label = QLabel("0.25")
        self.confidence_label.setObjectName("valuePill")
        self.confidence_slider = QSlider(Qt.Horizontal)
        self.confidence_slider.setRange(5, 95)
        self.confidence_slider.setValue(25)
        self.confidence_slider.valueChanged.connect(
            lambda value: self.confidence_label.setText(f"{value / 100:.2f}")
        )
        self.image_size_combo = QComboBox()
        self.image_size_combo.addItems(["320", "480", "640", "768", "960"])
        self.image_size_combo.setCurrentText("640")
        self.show_labels_check = QCheckBox("显示类别与置信度")
        self.show_labels_check.setChecked(True)
        settings.addWidget(QLabel("置信度阈值"), 0, 0)
        settings.addWidget(self.confidence_label, 0, 1, alignment=Qt.AlignRight)
        settings.addWidget(self.confidence_slider, 1, 0, 1, 2)
        settings.addWidget(QLabel("输入尺寸"), 2, 0)
        settings.addWidget(self.image_size_combo, 2, 1)
        settings.addWidget(self.show_labels_check, 3, 0, 1, 2)

        source_group = QGroupBox("当前任务")
        source_layout = QVBoxLayout(source_group)
        self.source_label = QLabel("未选择数据源")
        self.source_label.setObjectName("primaryText")
        self.source_label.setWordWrap(True)
        self.progress_label = QLabel("等待开始")
        self.progress_label.setObjectName("secondaryText")
        self.progress_label.setWordWrap(True)
        source_layout.addWidget(self.source_label)
        source_layout.addWidget(self.progress_label)

        integrity_group = QGroupBox("结果可信度")
        integrity_layout = QVBoxLayout(integrity_group)
        integrity = QLabel("正式答辩请加载人工复核数据训练的 best.pt。显示“演示模型”时，结果不得作为项目指标。")
        integrity.setWordWrap(True)
        integrity.setObjectName("noticeText")
        integrity_layout.addWidget(integrity)

        layout.addWidget(model_group)
        layout.addWidget(settings_group)
        layout.addWidget(source_group)
        layout.addWidget(integrity_group)
        layout.addStretch()
        version = QLabel(f"{APP_NAME} v{APP_VERSION}\n{self._device_display_name()}")
        version.setObjectName("secondaryText")
        version.setWordWrap(True)
        layout.addWidget(version)

        scroll = QScrollArea()
        scroll.setObjectName("sidebar")
        scroll.setFixedWidth(286)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(panel)
        return scroll

    def _build_workspace(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        metrics = QHBoxLayout()
        metrics.setSpacing(10)
        self.count_tile = MetricTile("当前目标", "0", "#2dd4bf")
        self.fps_tile = MetricTile("实时 FPS", "0.0", "#60a5fa")
        self.latency_tile = MetricTile("平均延迟", "0 ms", "#fbbf24")
        self.confidence_tile = MetricTile("平均置信度", "--", "#a78bfa")
        for tile in (self.count_tile, self.fps_tile, self.latency_tile, self.confidence_tile):
            metrics.addWidget(tile)

        self.raw_view = ImagePane("原始画面", "拖入图片或视频\n也可从顶部工具栏选择数据源")
        self.result_view = ImagePane("智能分析结果", "检测结果将在这里显示")
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.raw_view)
        splitter.addWidget(self.result_view)
        splitter.setSizes([560, 560])

        self.table = QTableWidget(0, 4)
        self.table.setObjectName("resultTable")
        self.table.setHorizontalHeaderLabels(["目标类别", "置信度", "位置坐标 xyxy", "帧号"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(180)

        layout.addLayout(metrics)
        layout.addWidget(splitter, stretch=5)
        layout.addWidget(self.table, stretch=2)
        return container

    def _apply_style(self) -> None:
        QApplication.instance().setFont(QFont("Microsoft YaHei UI", 9))
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #0f1318; color: #e5e7eb; }
            QToolBar#mainToolbar { background: #171c23; border: 0; border-bottom: 1px solid #303844; spacing: 5px; padding: 6px 10px; }
            QToolButton { background: transparent; border: 0; border-radius: 4px; padding: 7px 10px; color: #d9e0e8; }
            QToolButton:hover { background: #28313b; }
            QToolButton:pressed { background: #343f4b; }
            QLabel#brandTitle { font-size: 25px; font-weight: 700; color: #f8fafc; }
            QLabel#brandSubtitle { color: #7f8b98; font-size: 10px; }
            QLabel#stateBadge, QLabel#valuePill { background: #173b35; color: #5eead4; border: 1px solid #285e56; border-radius: 4px; padding: 5px 10px; font-weight: 600; }
            QScrollArea#sidebar { background: #171c23; border: 1px solid #303844; border-radius: 6px; }
            QWidget#sidebarContent { background: #171c23; }
            QGroupBox { border: 1px solid #303844; border-radius: 5px; margin-top: 9px; padding-top: 10px; font-weight: 600; color: #cbd5e1; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QLabel#primaryText { color: #f1f5f9; font-weight: 600; }
            QLabel#secondaryText { color: #84909d; }
            QLabel#noticeText { color: #d7b96e; background: #2c271a; border-radius: 4px; padding: 8px; }
            QPushButton { background: #27313b; border: 1px solid #3b4652; border-radius: 4px; padding: 7px 10px; color: #e5e7eb; text-align: left; }
            QPushButton:hover { background: #33404c; border-color: #566472; }
            QComboBox { background: #222a33; border: 1px solid #3b4652; border-radius: 4px; padding: 5px 8px; min-width: 70px; min-height: 20px; }
            QComboBox QAbstractItemView { background: #222a33; selection-background-color: #315b55; }
            QSlider::groove:horizontal { height: 4px; background: #39424d; border-radius: 2px; }
            QSlider::sub-page:horizontal { background: #2dd4bf; border-radius: 2px; }
            QSlider::handle:horizontal { background: #e2e8f0; width: 14px; margin: -5px 0; border-radius: 7px; }
            QCheckBox { spacing: 8px; color: #b8c1cb; }
            QFrame#metricTile { background: #171c23; border: 1px solid #303844; border-radius: 5px; min-height: 65px; }
            QLabel#metricValue { font-size: 21px; font-weight: 700; color: #f8fafc; }
            QLabel#metricLabel { color: #84909d; }
            QFrame#imagePane { background: #171c23; border: 1px solid #303844; border-radius: 5px; }
            QLabel#paneTitle { background: #1d232b; color: #cbd5e1; font-weight: 600; padding: 9px 12px; border-bottom: 1px solid #303844; }
            QLabel#imageCanvas { background: #0a0d11; color: #6f7b87; font-size: 12px; }
            QTableWidget#resultTable { background: #171c23; alternate-background-color: #1b222a; border: 1px solid #303844; border-radius: 5px; gridline-color: #2b333d; selection-background-color: #25534d; }
            QHeaderView::section { background: #222a33; color: #aeb8c3; border: 0; border-right: 1px solid #35404b; padding: 8px; font-weight: 600; }
            QStatusBar { background: #171c23; color: #8e9aa6; border-top: 1px solid #303844; }
            QSplitter::handle { background: #252d36; width: 5px; }
            QMessageBox { background: #171c23; }
            """
        )

    @staticmethod
    def _add_action(toolbar: QToolBar, text: str, icon, callback) -> QAction:
        action = QAction(icon, text, toolbar)
        action.triggered.connect(callback)
        toolbar.addAction(action)
        return action

    def _load_model(self, model_path: Path | str) -> YOLO:
        return YOLO(str(model_path))

    def _device_display_name(self) -> str:
        if self.device == "cpu":
            return "CPU 推理"
        return torch.cuda.get_device_name(0)

    def _refresh_model_status(self) -> None:
        model_path = Path(str(self.model_path))
        self.model_name_label.setText(model_path.name)
        if self.using_baseline_model:
            self.model_detail_label.setText("通用 YOLO26 基线\n仅用于验证软件链路")
            self.state_badge.setText("演示模型")
            self.state_badge.setStyleSheet("background:#3a2c15;color:#fbbf24;border:1px solid #6c5224;")
        else:
            self.model_detail_label.setText(f"路面标线模型 / {self._device_display_name()}")
            self.state_badge.setText("模型已就绪")
            self.state_badge.setStyleSheet("")
        self.statusBar().showMessage(f"模型: {self.model_path}  |  设备: {self._device_display_name()}")

    def _set_state(self, state: str, detail: str) -> None:
        if not self.using_baseline_model or state not in {"就绪", "模型已就绪"}:
            self.state_badge.setText(state)
        self.progress_label.setText(detail)

    def load_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择模型权重", str(ROOT), "模型权重 (*.pt *.onnx *.engine);;模型结构 (*.yaml *.yml)"
        )
        if not path:
            return
        self._set_state("加载中", "正在初始化模型")
        QApplication.processEvents()
        try:
            model = self._load_model(path)
        except Exception as exc:  # pragma: no cover
            QMessageBox.critical(self, "模型加载失败", str(exc))
            self._set_state("异常", "模型加载失败")
            return
        self.model = model
        self.model_path = Path(path)
        self.using_baseline_model = self.model_path.name.lower() == "yolo26n.pt"
        self._refresh_model_status()

    def open_image(self, path: str | Path | None = None) -> None:
        self.stop_stream()
        if path is None or isinstance(path, bool):
            selected, _ = QFileDialog.getOpenFileName(
                self, "选择道路图片", str(ROOT), "道路图片 (*.jpg *.jpeg *.png *.bmp *.webp)"
            )
            if not selected:
                return
            path = selected
        frame = read_image(path)
        if frame is None:
            QMessageBox.warning(self, "读取失败", str(path))
            return
        self._begin_source(Path(path).name, "image")
        self._process_frame(frame)

    def open_video(self, path: str | Path | None = None) -> None:
        self.stop_stream()
        if path is None or isinstance(path, bool):
            selected, _ = QFileDialog.getOpenFileName(
                self, "选择道路视频", str(ROOT), "道路视频 (*.mp4 *.avi *.mov *.mkv *.wmv)"
            )
            if not selected:
                return
            path = selected
        self._begin_source(Path(path).name, "video")
        self._open_capture(str(path))

    def open_camera(self) -> None:
        self.stop_stream()
        self._begin_source("本机摄像头 0", "camera")
        self._open_capture(0)

    def _open_capture(self, source: str | int) -> None:
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            QMessageBox.warning(self, "数据源打开失败", str(source))
            self.cap = None
            self._set_state("异常", "无法打开视频或摄像头")
            return
        self.paused = False
        self.pause_action.setText("暂停")
        self.timer.start(1)
        self._set_state("分析中", "正在读取实时画面")

    def _begin_source(self, name: str, kind: str) -> None:
        self.source_name = name
        self.source_kind = kind
        self.frame_index = 0
        self.session_records.clear()
        self.latencies.clear()
        self.table.setRowCount(0)
        self.source_label.setText(name)
        self.report_action.setEnabled(False)
        self._update_metrics([], 0.0)

    def toggle_pause(self) -> None:
        if self.cap is None:
            return
        self.paused = not self.paused
        if self.paused:
            self.timer.stop()
            self.pause_action.setText("继续")
            self._set_state("已暂停", f"停留在第 {self.frame_index} 帧")
        else:
            self.timer.start(1)
            self.pause_action.setText("暂停")
            self._set_state("分析中", "正在读取实时画面")

    def stop_stream(self) -> None:
        self.timer.stop()
        self.paused = False
        self.pause_action.setText("暂停")
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            self._set_state("已停止", f"已处理 {self.frame_index} 帧")

    def _next_frame(self) -> None:
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            self.stop_stream()
            self._set_state("已完成", f"共处理 {self.frame_index} 帧，发现 {len(self.session_records)} 条记录")
            return
        self._process_frame(frame)

    def _process_frame(self, frame: np.ndarray) -> None:
        self.frame_index += 1
        started = time.perf_counter()
        try:
            result = self.model.predict(
                frame,
                imgsz=int(self.image_size_combo.currentText()),
                conf=self.confidence_slider.value() / 100,
                device=self.device,
                verbose=False,
            )[0]
        except Exception as exc:  # pragma: no cover
            self.stop_stream()
            QMessageBox.critical(self, "推理失败", str(exc))
            self._set_state("异常", "模型推理失败")
            return

        latency = (time.perf_counter() - started) * 1000
        self.latencies.append(latency)
        annotated = result.plot(
            labels=self.show_labels_check.isChecked(), conf=self.show_labels_check.isChecked()
        )
        self.last_raw_frame = frame.copy()
        self.last_result_frame = annotated.copy()
        self.raw_view.set_frame(frame)
        self.result_view.set_frame(annotated)
        confidences = self._update_table_and_records(result)
        self._update_metrics(confidences, latency)
        self.snapshot_action.setEnabled(True)
        self.report_action.setEnabled(bool(self.session_records))
        if self.source_kind == "image":
            self._set_state("已完成", f"图片分析完成 / 本次记录 {len(self.session_records)} 条")
        else:
            self._set_state("分析中", f"第 {self.frame_index} 帧 / 本次记录 {len(self.session_records)} 条")

    def _update_table_and_records(self, result) -> list[float]:
        boxes = result.boxes
        count = 0 if boxes is None else len(boxes)
        self.table.setRowCount(count)
        confidences: list[float] = []
        now = datetime.now().isoformat(timespec="seconds")
        for row, box in enumerate(boxes or []):
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            coords = [float(value) for value in box.xyxy[0].tolist()]
            class_name = str(result.names[class_id])
            confidences.append(confidence)
            record = DetectionRecord(
                timestamp=now,
                source=self.source_name,
                frame=self.frame_index,
                class_name=class_name,
                confidence=round(confidence, 6),
                x1=round(coords[0], 2),
                y1=round(coords[1], 2),
                x2=round(coords[2], 2),
                y2=round(coords[3], 2),
            )
            self.session_records.append(record)
            self.table.setItem(row, 0, QTableWidgetItem(class_name))
            self.table.setItem(row, 1, QTableWidgetItem(f"{confidence:.1%}"))
            self.table.setItem(row, 2, QTableWidgetItem(", ".join(f"{value:.0f}" for value in coords)))
            self.table.setItem(row, 3, QTableWidgetItem(str(self.frame_index)))
        return confidences

    def _update_metrics(self, confidences: list[float], latency: float) -> None:
        average_latency = sum(self.latencies) / len(self.latencies) if self.latencies else latency
        fps = 1000 / average_latency if average_latency > 0 else 0.0
        self.count_tile.set_value(str(len(confidences)))
        self.fps_tile.set_value(f"{fps:.1f}")
        self.latency_tile.set_value(f"{average_latency:.0f} ms")
        self.confidence_tile.set_value(
            f"{sum(confidences) / len(confidences):.1%}" if confidences else "--"
        )

    def save_snapshot(self) -> None:
        if self.last_result_frame is None:
            return
        export_dir = ROOT / "runs" / "demo_exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        suggested = export_dir / f"roadinsight_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        path, _ = QFileDialog.getSaveFileName(self, "保存检测快照", str(suggested), "JPEG (*.jpg);;PNG (*.png)")
        if not path:
            return
        if write_image(path, self.last_result_frame):
            self.statusBar().showMessage(f"快照已保存: {path}", 8000)
        else:
            QMessageBox.warning(self, "保存失败", path)

    def export_report(self) -> None:
        if not self.session_records:
            QMessageBox.information(self, "暂无报告", "当前任务还没有检测记录。")
            return
        export_dir = ROOT / "runs" / "demo_exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        suggested = export_dir / f"inspection_{datetime.now():%Y%m%d_%H%M%S}.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, "导出巡检报告", str(suggested), "CSV 表格 (*.csv);;JSON 数据 (*.json)"
        )
        if not path:
            return
        if not Path(path).suffix:
            path += ".csv"
        try:
            exported = export_detection_records(
                self.session_records,
                path,
                {
                    "application": APP_NAME,
                    "version": APP_VERSION,
                    "model": str(self.model_path),
                    "device": self._device_display_name(),
                    "source": self.source_name,
                    "frames_processed": self.frame_index,
                    "confidence_threshold": self.confidence_slider.value() / 100,
                    "image_size": int(self.image_size_combo.currentText()),
                    "baseline_model": self.using_baseline_model,
                },
            )
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "导出失败", str(exc))
            return
        self.statusBar().showMessage(f"报告已导出: {exported}", 8000)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            suffix = Path(event.mimeData().urls()[0].toLocalFile()).suffix.lower()
            if suffix in IMAGE_SUFFIXES | VIDEO_SUFFIXES:
                event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        path = Path(event.mimeData().urls()[0].toLocalFile())
        if path.suffix.lower() in IMAGE_SUFFIXES:
            self.open_image(path)
        elif path.suffix.lower() in VIDEO_SUFFIXES:
            self.open_video(path)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.stop_stream()
        super().closeEvent(event)


def main() -> None:
    parser = argparse.ArgumentParser(description="RoadInsight 路面标线缺失智能巡检平台")
    parser.add_argument("--weights", default=None, help="启动时加载的模型权重")
    parser.add_argument("--ui-check", default=None, help="离屏渲染界面并保存截图后退出")
    args, qt_args = parser.parse_known_args()
    if args.ui_check:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication([sys.argv[0], *qt_args])
    window = RoadMarkDemo(args.weights)
    window.show()
    if args.ui_check:
        target = Path(args.ui_check).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)

        def capture_and_exit() -> None:
            if not window.grab().save(str(target)):
                raise RuntimeError(f"界面截图保存失败: {target}")
            window.close()
            app.quit()

        QTimer.singleShot(500, capture_and_exit)
        sys.exit(app.exec_())
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
