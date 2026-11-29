"""Mapping-repair experiment panel; the engine is independent of Qt."""
from __future__ import annotations

import json
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QTabWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from .mapping_repair import INTERPRETATION, STRATEGY_LABELS, RepairConfig, evaluate_mapping_repair, parse_thresholds, read_flow_ids


class RepairWorker(QObject):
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
            report = evaluate_mapping_repair(self.config, progress=self.progress.emit, cancelled=self.stop.is_set)
            self.succeeded.emit(report)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


class MappingRepairPanel(QWidget):
    finished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.thread = None
        self.worker = None
        self.report = None
        self.database_edit = QLineEdit()
        self.priority_edit = QLineEdit()
        self.metadata_edit = QLineEdit()
        self.methods_edit = QLineEdit()
        self.output_edit = QLineEdit()
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Selected-flow repair — supplied unresolved IDs", "selected")
        self.mode_combo.addItem("Full inventory — occurring flows only (stress test)", "full_inventory")
        self.flow_ids_edit = QPlainTextEdit()
        self.flow_ids_edit.setPlaceholderText("Unresolved source elementary-flow UUIDs, one per line")
        self.flow_ids_edit.setMaximumHeight(85)
        self.thresholds_edit = QLineEdit("0.90,0.95,0.99")
        self.plots_check = QCheckBox("Export coverage and bound-width figures (PNG and PDF)")
        self.plots_check.setChecked(True)
        self.assessment_label = QLabel("LCIA methods, categories, units and CF settings are restored from the priority metadata.")
        self.assessment_label.setWordWrap(True)
        self.status_label = QLabel("Select the source database and its corresponding priority files.")
        self.status_label.setWordWrap(True)
        self.population_label = QLabel("")
        self.population_label.setWordWrap(True)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.run_button = QPushButton("Evaluate repair strategies")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.open_button = QPushButton("Open results folder")
        self.open_button.setEnabled(False)
        self.summary_table = QTableWidget(0, 7)
        self.summary_table.setHorizontalHeaderLabels(["Strategy", "Coverage target", "Reference repairs",
                                                     "Compact certified repairs", "Max-only certified repairs",
                                                     "Extra repairs to certify", "Status"])
        self.summary_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.summary_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.coverage_image = QLabel("Run an evaluation to view the reference coverage curve.")
        self.bounds_image = QLabel("Run an evaluation to compare compact interval widths.")
        self._build()

    @property
    def running(self):
        return self.thread is not None

    def _build(self):
        layout = QVBoxLayout(self)
        text = QLabel(INTERPRETATION)
        text.setWordWrap(True)
        layout.addWidget(text)
        self.inputs = QGroupBox("Source assessment and repair population")
        form = QFormLayout(self.inputs)
        for label, edit, kind in (("Source JSON-LD ZIP", self.database_edit, "zip"),
                                  ("Priority CSV", self.priority_edit, "csv"),
                                  ("Priority metadata JSON", self.metadata_edit, "json"),
                                  ("External LCIA source (if used)", self.methods_edit, "methods"),
                                  ("New results folder", self.output_edit, "output")):
            row = QHBoxLayout()
            row.addWidget(edit)
            button = QPushButton("Browse")
            button.clicked.connect(lambda checked=False, e=edit, k=kind: self.pick(e, k))
            row.addWidget(button)
            if kind == "methods":
                folder = QPushButton("Folder")
                folder.clicked.connect(lambda: self.pick(self.methods_edit, "folder"))
                row.addWidget(folder)
            form.addRow(label, row)
        form.addRow(self.assessment_label)
        form.addRow("Experiment", self.mode_combo)
        ids = QHBoxLayout()
        ids.addWidget(self.flow_ids_edit)
        self.import_button = QPushButton("Import IDs…")
        self.import_button.clicked.connect(self.import_ids)
        ids.addWidget(self.import_button)
        form.addRow("Initial unresolved flows", ids)
        form.addRow("Coverage thresholds (fractions)", self.thresholds_edit)
        form.addRow(self.plots_check)
        layout.addWidget(self.inputs)
        controls = QHBoxLayout()
        for widget in (self.run_button, self.cancel_button, self.open_button, self.progress_bar):
            controls.addWidget(widget)
        layout.addLayout(controls)
        layout.addWidget(self.status_label)
        layout.addWidget(self.population_label)
        tabs = QTabWidget()
        tabs.addTab(self.summary_table, "Threshold comparisons")
        for title, label in (("Reference coverage", self.coverage_image), ("Bound widths", self.bounds_image)):
            scroll = QScrollArea()
            label.setAlignment(Qt.AlignCenter)
            scroll.setWidget(label)
            scroll.setWidgetResizable(True)
            tabs.addTab(scroll, title)
        tabs.addTab(self.details, "Validation and output files")
        layout.addWidget(tabs, 1)
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        self.metadata_edit.editingFinished.connect(self.preview_metadata)
        self.run_button.clicked.connect(self.run_evaluation)
        self.cancel_button.clicked.connect(self.cancel)
        self.open_button.clicked.connect(self.open_results)

    def _mode_changed(self):
        selected = self.mode_combo.currentData() == "selected"
        self.flow_ids_edit.setEnabled(selected)
        self.import_button.setEnabled(selected)

    def pick(self, edit, kind):
        if kind in ("folder", "output"):
            path = QFileDialog.getExistingDirectory(self, "Select folder", edit.text())
        else:
            filters = {"csv": "CSV (*.csv)", "json": "JSON (*.json)", "zip": "JSON-LD ZIP (*.zip)", "methods": "JSON-LD ZIP (*.zip)"}
            path, _ = QFileDialog.getOpenFileName(self, "Select input", edit.text(), filters[kind])
        if not path:
            return
        edit.setText(path)
        if edit is self.priority_edit:
            metadata = Path(path).with_name("lcia_flow_priority_metadata.json")
            if metadata.exists():
                self.metadata_edit.setText(str(metadata))
                self.preview_metadata()
        if edit is self.metadata_edit:
            self.preview_metadata()

    def preview_metadata(self):
        try:
            metadata = json.loads(Path(self.metadata_edit.text()).read_text(encoding="utf-8"))
            categories = metadata.get("selected_impact_categories", [])
            labels = [str(c.get("category_name") or c.get("category_id")) for c in categories]
            self.assessment_label.setText(
                f"Stored assessment: {metadata.get('lcia_method_source', '?')} LCIA; "
                f"{len(labels)} categories; units: {metadata.get('unit_policy', '?')}. " + ", ".join(labels[:6]) + (" …" if len(labels) > 6 else ""))
        except Exception as exc:
            self.assessment_label.setText("Metadata could not be read: " + str(exc))

    def import_ids(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select unresolved source IDs", "", "Flow IDs (*.txt *.csv)")
        if path:
            try:
                self.flow_ids_edit.setPlainText("\n".join(read_flow_ids(path)))
            except Exception as exc:
                QMessageBox.warning(self, "Cannot load flow IDs", str(exc))

    def configuration(self):
        required = (self.database_edit, self.priority_edit, self.metadata_edit, self.output_edit)
        if any(not edit.text().strip() for edit in required):
            raise ValueError("Select the database, priority CSV, metadata JSON and results folder.")
        thresholds = [value.strip() for value in self.thresholds_edit.text().split(",")]
        parse_thresholds(thresholds)
        ids = [line.strip() for line in self.flow_ids_edit.toPlainText().splitlines() if line.strip()]
        mode = self.mode_combo.currentData()
        if mode == "selected" and not ids:
            raise ValueError("Enter or import the unresolved source flow IDs, or explicitly choose the full-inventory stress test.")
        return RepairConfig(database=self.database_edit.text().strip(), priority_csv=self.priority_edit.text().strip(),
                            metadata_json=self.metadata_edit.text().strip(), output_dir=self.output_edit.text().strip(),
                            methods=self.methods_edit.text().strip() or None, mode=mode,
                            flow_ids=ids if mode == "selected" else [], thresholds=thresholds, plots=self.plots_check.isChecked())

    def run_evaluation(self):
        if self.running:
            return
        try:
            config = self.configuration()
        except Exception as exc:
            QMessageBox.warning(self, "Check experiment inputs", str(exc))
            return
        self.report = None
        self.summary_table.setRowCount(0)
        self.details.clear()
        self.population_label.clear()
        for image in (self.coverage_image, self.bounds_image):
            image.clear()
            image.setText("Evaluation in progress…")
        self.inputs.setEnabled(False)
        self.run_button.setEnabled(False)
        self.open_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress_bar.setRange(0, 0)
        self.thread = QThread(self)
        self.worker = RepairWorker(config)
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
        rows = report["threshold_summary"]
        self.summary_table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            for column, key in enumerate(("strategy", "threshold", "reference_repairs", "compact_repairs", "baseline_repairs", "compact_certification_extra_repairs", "status")):
                value = row[key]
                if key == "strategy":
                    value = STRATEGY_LABELS[value]
                elif key == "threshold":
                    value = f"{float(value) * 100:g}%"
                elif key in ("reference_repairs", "compact_repairs", "baseline_repairs") and value != "":
                    percentage = row[key.replace("_repairs", "_repair_percent")]
                    value = f"{value} ({float(percentage):.1f}%)"
                self.summary_table.setItem(index, column, QTableWidgetItem(str(value) if value != "" else "Unavailable"))
        self.details.setPlainText(json.dumps({"status": report["status"], "population": report["population"],
                                             "validation": report["validation"], "outputs": report["outputs"],
                                             "numerical_policy": report["numerical_policy"]}, indent=2))
        for key, image in (("coverage_png", self.coverage_image), ("bounds_png", self.bounds_image)):
            if key in report["outputs"]:
                pixmap = QPixmap(report["outputs"][key])
                image.setPixmap(pixmap.scaledToWidth(1050, Qt.SmoothTransformation))
            else:
                image.setText("Figure export was disabled.")
        self.open_button.setEnabled(True)
        violations = report["validation"]["raw_bound_violation_count"]
        population = report["population"]
        initial = report.get("initial_reference_coverage")
        unused_note = f"Unused elementary-flow definitions: {len(population['unused_flow_ids'])}"
        unused_note += " (excluded from repairs and percentages). " if report["mode"] == "full_inventory" else ". "
        self.population_label.setText(
            unused_note + (
            f"Initial unresolved flows: {population['initial_unresolved_count']}; "
            f"uncharacterised: {len(population['uncharacterised_flow_ids'])}; "
            f"flows dominating a single-flow context: {len(population['singleton_context_flow_ids'])}. "
            f"Initial minimum retained coverage: {float(initial) * 100:.3g}%." if initial is not None else
            f"Initial unresolved flows: {population['initial_unresolved_count']}. No active LCIA contexts; coverage is unavailable."))
        self.status_label.setText(
            f"{report['status'].replace('_', ' ').capitalize()}: {report['population']['active_context_count']} active contexts. "
            f"{violations} raw numeric bound discrepancies; see validation details. "
            "Threshold certification uses conservative bounds.")

    @Slot(str)
    def show_error(self, message):
        self.status_label.setText(message)
        self.details.setPlainText(message + "\nCheck mapping_repair_metadata.json in the results folder for failure details.")
        for image in (self.coverage_image, self.bounds_image):
            image.setText("No completed evaluation.")

    @Slot()
    def _finished(self):
        self.thread = None
        self.worker = None
        self.inputs.setEnabled(True)
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(1 if self.report else 0)
        self.finished.emit()

    def open_results(self):
        if self.report:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.report["outputs"]["metadata_json"]).parent)))
