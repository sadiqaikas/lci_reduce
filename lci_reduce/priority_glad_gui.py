"""PySide6 panel for direct priority-to-GLAD target matching."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .manifest import write_manifest_csv
from .priority_analyser import PriorityAnalysisError, PriorityDataset
from .priority_glad import (
    PriorityGladRowResult,
    build_priority_glad_rows,
    priority_glad_output_columns,
    priority_glad_target_keys,
    serialise_priority_glad_row,
    write_priority_glad_outputs,
)


_TARGET_KEYS = priority_glad_target_keys()
_MATCHED_STATUSES = {"exact_consensus", "exact_uuid", "exact_name_context_unit"}
_UNRESOLVED_STATUSES = {"conflict", "ambiguous", "unmatched"}


class PriorityGladPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.dataset: PriorityDataset | None = None
        self.row_results: list[PriorityGladRowResult] = []
        self.filtered_results: list[PriorityGladRowResult] = []
        self.asset_manifest: dict[str, object] | None = None

        self.priority_csv_edit = QLineEdit()
        self.metadata_json_edit = QLineEdit()
        self.output_dir_edit = QLineEdit()
        self.target_filter_combo = QComboBox()
        self.target_filter_combo.addItem("All targets", "all")
        for target_key in _TARGET_KEYS:
            self.target_filter_combo.addItem(target_key, target_key)
        self.status_filter_combo = QComboBox()
        self.status_filter_combo.addItem("All rows", "all")
        self.status_filter_combo.addItem("Matched only", "matched")
        self.status_filter_combo.addItem("Unmatched only", "unmatched")
        self.status_filter_combo.addItem("Ambiguous/conflict only", "problem")
        self.exposed_only_checkbox = QCheckBox("exposure > 0")
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Find by flow name or UUID")
        self.status_label = QLabel("Load a priority CSV to start.")
        self.status_label.setWordWrap(True)
        self.summary_label = QLabel("No priority file loaded.")
        self.summary_label.setWordWrap(True)
        self.table = QTableWidget(0, 11)
        self.table.setHorizontalHeaderLabels(
            [
                "flow_name",
                "flow_id",
                "max_local_share",
                "outside_peak",
                "ecoinventEFv3.7",
                "ILCD_EFv3.0",
                "FEDEFLv1.0.3",
                "IDEA_EFv2.3",
                "matched_target_uuid",
                "matched_target_name",
                "candidate_count",
            ]
        )
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.detail_box = QPlainTextEdit()
        self.detail_box.setReadOnly(True)
        self.detail_box.setMaximumBlockCount(512)

        self._build()
        self._wire_events()
        self._configure_table()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        csv_row = QHBoxLayout()
        csv_row.addWidget(QLabel("Priority CSV"))
        csv_row.addWidget(self.priority_csv_edit)
        browse_csv = QPushButton("Browse")
        browse_csv.clicked.connect(self.pick_priority_csv)
        csv_row.addWidget(browse_csv)
        root.addLayout(csv_row)

        metadata_row = QHBoxLayout()
        metadata_row.addWidget(QLabel("Metadata JSON"))
        metadata_row.addWidget(self.metadata_json_edit)
        browse_metadata = QPushButton("Browse")
        browse_metadata.clicked.connect(self.pick_metadata_json)
        metadata_row.addWidget(browse_metadata)
        root.addLayout(metadata_row)

        output_row = QHBoxLayout()
        output_row.addWidget(QLabel("Output folder"))
        output_row.addWidget(self.output_dir_edit)
        browse_output = QPushButton("Browse")
        browse_output.clicked.connect(self.pick_output_dir)
        output_row.addWidget(browse_output)
        root.addLayout(output_row)

        controls = QHBoxLayout()
        load_button = QPushButton("Load and match")
        load_button.clicked.connect(self.load_and_match)
        write_button = QPushButton("Write outputs")
        write_button.clicked.connect(self.write_outputs)
        export_button = QPushButton("Export visible rows")
        export_button.clicked.connect(self.export_visible_rows)
        controls.addWidget(load_button)
        controls.addWidget(self.target_filter_combo)
        controls.addWidget(self.status_filter_combo)
        controls.addWidget(self.exposed_only_checkbox)
        controls.addWidget(self.search_edit)
        controls.addWidget(export_button)
        controls.addWidget(write_button)
        root.addLayout(controls)

        root.addWidget(self.status_label)
        root.addWidget(self.summary_label)
        root.addWidget(self.table, 1)
        root.addWidget(self.detail_box)

    def _wire_events(self) -> None:
        self.target_filter_combo.currentIndexChanged.connect(self.apply_filters)
        self.status_filter_combo.currentIndexChanged.connect(self.apply_filters)
        self.exposed_only_checkbox.toggled.connect(self.apply_filters)
        self.search_edit.textChanged.connect(self.apply_filters)
        self.table.itemSelectionChanged.connect(self.update_detail)

    def _configure_table(self) -> None:
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

    def pick_priority_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select lcia_flow_priority.csv", "", "CSV files (*.csv);;All files (*)")
        if path:
            self.priority_csv_edit.setText(path)

    def pick_metadata_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select metadata JSON", "", "JSON files (*.json);;All files (*)")
        if path:
            self.metadata_json_edit.setText(path)

    def pick_output_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select output folder")
        if path:
            self.output_dir_edit.setText(path)

    def load_and_match(self) -> None:
        try:
            csv_path = self.priority_csv_edit.text().strip()
            metadata_path = self.metadata_json_edit.text().strip() or None
            if not csv_path:
                raise PriorityAnalysisError("Select `lcia_flow_priority.csv` first.")
            self.dataset, self.row_results, self.asset_manifest = build_priority_glad_rows(
                csv_path,
                metadata_json=metadata_path,
            )
            self.status_label.setText(f"Matched {len(self.row_results):,} priority rows from {Path(csv_path).name}.")
            self.apply_filters()
        except Exception as exc:
            QMessageBox.warning(self, "GLAD matching failed", str(exc))

    def apply_filters(self) -> None:
        if self.dataset is None:
            self.table.setRowCount(0)
            return
        target_filter = self.target_filter_combo.currentData()
        status_filter = self.status_filter_combo.currentData()
        search = self.search_edit.text().strip().casefold()
        rows: list[PriorityGladRowResult] = []
        for item in self.row_results:
            row = item.priority_row
            if search and search not in row.flow_name.casefold() and search not in row.flow_id.casefold():
                continue
            if self.exposed_only_checkbox.isChecked() and row.exposure_max <= 0:
                continue
            results = (
                [item.target_results[target_filter]]
                if target_filter in item.target_results
                else list(item.target_results.values())
            )
            if status_filter == "matched" and not any(result.match_status in _MATCHED_STATUSES for result in results):
                continue
            if status_filter == "unmatched" and not any(result.match_status in _UNRESOLVED_STATUSES for result in results):
                continue
            if status_filter == "problem" and not any(result.match_status in {"ambiguous", "conflict"} for result in results):
                continue
            rows.append(item)
        rows.sort(key=lambda item: (-item.priority_row.exposure_max, -item.priority_row.outside_peak_context_max, item.priority_row.flow_id))
        self.filtered_results = rows
        self._render_rows(rows)
        self.summary_label.setText(f"Visible rows: {len(rows):,} / {len(self.row_results):,}")

    def update_detail(self) -> None:
        selected = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not selected:
            self.detail_box.clear()
            return
        index = selected[0].row()
        if index < 0 or index >= len(self.filtered_results):
            return
        item = self.filtered_results[index]
        row = item.priority_row
        lines = [
            f"{row.flow_name} ({row.flow_id})",
            f"max_local_share={_format_metric(row.exposure_max)}",
            f"outside_peak_context_max={_format_metric(row.outside_peak_context_max)}",
            f"peak_context={row.peak_lcia_context_names}",
            "",
        ]
        for target_key in _TARGET_KEYS:
            result = item.target_results[target_key]
            lines.append(f"{target_key}: {result.match_status} | {result.match_rule} | candidates={result.candidate_count}")
            if result.notes:
                lines.append(f"  {result.notes}")
        self.detail_box.setPlainText("\n".join(lines))

    def write_outputs(self) -> None:
        csv_path = self.priority_csv_edit.text().strip()
        metadata_path = self.metadata_json_edit.text().strip() or None
        output_dir = self.output_dir_edit.text().strip()
        if not csv_path or not output_dir:
            QMessageBox.warning(self, "Missing input", "Select priority CSV and output folder first.")
            return
        try:
            summary = write_priority_glad_outputs(
                priority_csv=csv_path,
                metadata_json=metadata_path,
                output_dir=output_dir,
            )
            self.status_label.setText(f"GLAD outputs written to {summary.compact_summary_csv_path}.")
        except Exception as exc:
            QMessageBox.warning(self, "Write failed", str(exc))

    def export_visible_rows(self) -> None:
        if not self.filtered_results:
            QMessageBox.warning(self, "No rows", "No visible rows to export.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save visible GLAD matches", "priority_glad_visible.csv", "CSV files (*.csv)")
        if not path:
            return
        target_filter = self.target_filter_combo.currentData()
        rows = []
        for item in self.filtered_results:
            target_keys = [target_filter] if target_filter in item.target_results else list(_TARGET_KEYS)
            for target_key in target_keys:
                rows.append(serialise_priority_glad_row(item, item.target_results[target_key]))
        write_manifest_csv(Path(path), rows, priority_glad_output_columns())

    def _render_rows(self, rows: list[PriorityGladRowResult]) -> None:
        self.table.setRowCount(len(rows))
        for row_index, item in enumerate(rows):
            row = item.priority_row
            first_match = next(iter(item.target_results.values()))
            values = [
                row.flow_name,
                row.flow_id,
                _format_metric(row.exposure_max),
                _format_metric(row.outside_peak_context_max),
                item.target_results["ecoinventEFv3.7"].match_status,
                item.target_results["ILCD_EFv3.0"].match_status,
                item.target_results["FEDEFLv1.0.3"].match_status,
                item.target_results["IDEA_EFv2.3"].match_status,
                first_match.matched_target_uuid,
                first_match.matched_target_flow_name,
                str(max(result.candidate_count for result in item.target_results.values())),
            ]
            for col_index, value in enumerate(values):
                self.table.setItem(row_index, col_index, QTableWidgetItem(value))


def _format_metric(value: float | None) -> str:
    if value is None:
        return "-"
    return format(float(value), ".6g")
