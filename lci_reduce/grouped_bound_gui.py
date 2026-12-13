"""GUI for fixed-bin grouped-bound evaluation."""
from __future__ import annotations

import json
import threading
from decimal import Decimal
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar,
    QPushButton, QScrollArea, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .grouped_bound_evaluation import GroupedBoundConfig, INTERPRETATION, evaluate_grouped_bounds


class GroupedBoundWorker(QObject):
    progress = Signal(str)
    succeeded = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.stop = threading.Event()

    @Slot()
    def run(self):
        try:
            self.succeeded.emit(evaluate_grouped_bounds(self.config, progress=self.progress.emit, cancelled=self.stop.is_set))
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


class GroupedBoundPanel(QWidget):
    finished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.thread = self.worker = self.report = None
        self.last_output = None
        self.database_edit, self.priority_edit, self.metadata_edit = QLineEdit(), QLineEdit(), QLineEdit()
        self.methods_edit, self.output_edit = QLineEdit(), QLineEdit()
        self.assessment = QPlainTextEdit()
        self.assessment.setReadOnly(True)
        self.assessment.setMaximumHeight(85)
        self.assessment.setPlaceholderText("Load metadata to display the selected LCIA methods/categories and unit settings. These must match the Priority File.")
        self.plots_check = QCheckBox("Export interval and width figures (PNG/PDF)")
        self.plots_check.setChecked(True)
        self.run_button, self.cancel_button = QPushButton("Evaluate grouped bounds"), QPushButton("Cancel")
        self.open_button = QPushButton("Open results folder")
        self.cancel_button.setEnabled(False)
        self.open_button.setEnabled(False)
        self.status_label = QLabel("Select the source ZIP, Priority File and associated metadata.")
        self.status_label.setWordWrap(True)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(["Share bin", "Flows", "Max-only lower", "Priority lower L", "Exact reference E",
                                             "Priority upper U", "Max-only upper", "Raw ordering", "Validation status"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.intervals_image, self.widths_image = QLabel("No evaluation yet."), QLabel("No evaluation yet.")
        self._build()

    @property
    def running(self):
        return self.thread is not None

    def _build(self):
        root = QVBoxLayout(self)
        explanation = QLabel(INTERPRETATION)
        explanation.setWordWrap(True)
        root.addWidget(explanation)
        self.inputs = QGroupBox("Source assessment — methods and categories must match the Priority File")
        form = QFormLayout(self.inputs)
        for label, edit, kind in (("Source JSON-LD ZIP", self.database_edit, "zip"), ("Priority CSV", self.priority_edit, "csv"),
                                  ("Priority metadata JSON", self.metadata_edit, "json"), ("External LCIA source (if used)", self.methods_edit, "zip"),
                                  ("New results folder", self.output_edit, "folder")):
            row = QHBoxLayout()
            row.addWidget(edit)
            button = QPushButton("Browse")
            button.clicked.connect(lambda checked=False, e=edit, k=kind: self.pick(e, k))
            row.addWidget(button)
            if edit is self.methods_edit:
                folder = QPushButton("Folder")
                folder.clicked.connect(lambda: self.pick(self.methods_edit, "folder"))
                row.addWidget(folder)
            form.addRow(label, row)
        form.addRow("Stored LCIA selection", self.assessment)
        form.addRow(self.plots_check)
        root.addWidget(self.inputs)
        controls = QHBoxLayout()
        for widget in (self.run_button, self.cancel_button, self.open_button, self.progress_bar):
            controls.addWidget(widget)
        root.addLayout(controls)
        root.addWidget(self.status_label)
        tabs = QTabWidget()
        tabs.addTab(self.table, "Five-quantity comparison")
        for title, image in (("Grouped intervals", self.intervals_image), ("Interval widths", self.widths_image)):
            scroll = QScrollArea()
            image.setAlignment(Qt.AlignCenter)
            scroll.setWidget(image)
            scroll.setWidgetResizable(True)
            tabs.addTab(scroll, title)
        tabs.addTab(self.details, "Diagnostics and exports")
        root.addWidget(tabs, 1)
        self.metadata_edit.editingFinished.connect(self.preview_metadata)
        self.run_button.clicked.connect(self.run_evaluation)
        self.cancel_button.clicked.connect(self.cancel)
        self.open_button.clicked.connect(self.open_results)

    def pick(self, edit, kind):
        if kind == "folder":
            path = QFileDialog.getExistingDirectory(self, "Select folder", edit.text())
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Select input", edit.text(), {"zip": "JSON-LD ZIP (*.zip)", "csv": "CSV (*.csv)", "json": "JSON (*.json)"}[kind])
        if path:
            edit.setText(path)
            if edit is self.priority_edit:
                metadata = Path(path).with_name("lcia_flow_priority_metadata.json")
                if metadata.exists():
                    self.metadata_edit.setText(str(metadata))
                    self.preview_metadata()
            elif edit is self.metadata_edit:
                self.preview_metadata()

    def preview_metadata(self):
        try:
            data = json.loads(Path(self.metadata_edit.text()).read_text(encoding="utf-8"))
            lines = [f"LCIA source: {data.get('lcia_method_source', '?')}; unit policy: {data.get('unit_policy', '?')}"]
            lines.extend(f"{c.get('method_name', '')} [{c.get('method_id', '')}] / {c.get('category_name', '')} [{c.get('category_id', '')}]"
                         for c in data.get("selected_impact_categories", []))
            lines.append("CF assessment settings are restored from this metadata and verified against the source.")
            self.assessment.setPlainText("\n".join(lines))
        except Exception as exc:
            self.assessment.setPlainText("Cannot read metadata: " + str(exc))

    def configuration(self):
        if any(not edit.text().strip() for edit in (self.database_edit, self.priority_edit, self.metadata_edit, self.output_edit)):
            raise ValueError("Select the database, Priority CSV, metadata JSON and results folder.")
        return GroupedBoundConfig(self.database_edit.text().strip(), self.priority_edit.text().strip(),
                                  self.metadata_edit.text().strip(), self.output_edit.text().strip(),
                                  self.methods_edit.text().strip() or None, self.plots_check.isChecked())

    def run_evaluation(self):
        if self.running:
            return
        try:
            config = self.configuration()
        except Exception as exc:
            QMessageBox.warning(self, "Check evaluation inputs", str(exc))
            return
        self.report = None
        self.last_output = config.output_dir
        self.table.setRowCount(0)
        self.details.clear()
        for image in (self.intervals_image, self.widths_image):
            image.clear()
            image.setText("Evaluation in progress…")
        self.inputs.setEnabled(False)
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.open_button.setEnabled(False)
        self.progress_bar.setRange(0, 0)
        self.thread = QThread(self)
        self.worker = GroupedBoundWorker(config)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.status_label.setText)
        self.worker.succeeded.connect(self.show_result)
        self.worker.failed.connect(self.show_error)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self._finished)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def cancel(self):
        if self.worker:
            self.worker.stop.set()
            self.cancel_button.setEnabled(False)
            self.status_label.setText("Cancelling at the next assessment checkpoint…")

    @Slot(object)
    def show_result(self, report):
        self.report = report
        self.table.setRowCount(10)
        keys = ("bin_label", "flow_count", "maximum_only_lower", "priority_lower", "exact_grouped_share",
                "priority_upper", "maximum_only_upper", "raw_ordering_holds", "status")
        for index, row in enumerate(report["results"]):
            for column, key in enumerate(keys):
                raw = row[key]
                value = "Unavailable" if raw == "" else str(raw)
                if 2 <= column <= 6 and raw != "":
                    value = format(Decimal(raw), ".8g")
                if key == "raw_ordering_holds" and raw != "":
                    value = "Yes" if raw else "No"
                if key == "status":
                    value = value.replace("_", " ")
                item = QTableWidgetItem(value)
                item.setToolTip(str(raw) + "\nNumerical exports retain 25 significant digits; checks precede display rounding.")
                if row["status"] == "validation_failure":
                    item.setBackground(QColor("#F8D7DA"))
                elif row["raw_ordering_holds"] is False:
                    item.setBackground(QColor("#FFF1CF"))
                self.table.setItem(index, column, item)
        self.details.setPlainText(json.dumps(report, indent=2, ensure_ascii=False))
        for key, image in (("intervals_png", self.intervals_image), ("widths_png", self.widths_image)):
            if key in report["outputs"]:
                image.setPixmap(QPixmap(report["outputs"][key]).scaledToWidth(1050, Qt.SmoothTransformation))
            else:
                image.setText("Figure export was disabled.")
        population = report["population"]
        self.status_label.setText(
            f"{report['status'].replace('_', ' ').capitalize()}: {population['eligible_flow_count']} occurring flows; "
            f"{population['unused_flow_count']} unused definitions excluded; {report['active_context_count']} active contexts. "
            f"Raw ordering discrepancies in {len(report['validation']['raw_ordering_failure_bins'])} bins. "
            "Empty groups are identified separately; see diagnostics for numerical status.")
        self.open_button.setEnabled(True)

    @Slot(str)
    def show_error(self, message):
        self.status_label.setText(message)
        self.details.setPlainText(message + "\nFailure details: " + str(Path(self.last_output) / "grouped_bound_evaluation_metadata.json"))
        for image in (self.intervals_image, self.widths_image):
            image.setText("No completed evaluation.")
        self.open_button.setEnabled(Path(self.last_output).is_dir())

    @Slot()
    def _finished(self):
        self.thread = self.worker = None
        self.inputs.setEnabled(True)
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(1 if self.report else 0)
        self.finished.emit()

    def open_results(self):
        if self.last_output:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.last_output).resolve())))
