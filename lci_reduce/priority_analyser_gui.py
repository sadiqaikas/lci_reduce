"""PySide6 panel for analysing compact LCIA flow-priority CSV files."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .priority_analyser import (
    PriorityAnalysisError,
    PriorityDataset,
    PriorityRecord,
    analyse_selected_group,
    build_priority_summary,
    load_priority_dataset,
    parse_multiline_items,
    rank_rows_by_exposure,
    write_ranked_csv,
    write_summary_json,
)


HEADERS = [
    "flow_name",
    "flow_id",
    "max_local_share",
    "outside_peak",
    "peak_ties",
    "cf_status",
    "peak_context",
]


class PriorityAnalyserPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.dataset: PriorityDataset | None = None
        self.top_rows: list[PriorityRecord] = []
        self.selected_rows: list[PriorityRecord] = []

        self.priority_csv_edit = QLineEdit()
        self.metadata_json_edit = QLineEdit()
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Find by flow name or UUID")
        self.top_n_spin = QSpinBox()
        self.top_n_spin.setRange(1, 1000)
        self.top_n_spin.setValue(50)
        self.status_label = QLabel("No priority file loaded.")
        self.status_label.setWordWrap(True)
        self.summary_label = QLabel("No priority file loaded.")
        self.summary_label.setWordWrap(True)
        self.top_table = QTableWidget(0, len(HEADERS))
        self.top_table.setHorizontalHeaderLabels(HEADERS)
        self.top_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.top_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.top_table.verticalHeader().setVisible(False)
        self.selection_edit = QPlainTextEdit()
        self.selection_edit.setPlaceholderText("Optional flow IDs or names, one per line")
        self.selection_result_box = QPlainTextEdit()
        self.selection_result_box.setReadOnly(True)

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

        controls = QHBoxLayout()
        load_button = QPushButton("Load")
        load_button.clicked.connect(self.load_priority_file)
        export_button = QPushButton("Export ranked CSV")
        export_button.clicked.connect(self.export_ranked_csv)
        summary_button = QPushButton("Export summary JSON")
        summary_button.clicked.connect(self.export_summary_json)
        controls.addWidget(load_button)
        controls.addWidget(QLabel("Top rows"))
        controls.addWidget(self.top_n_spin)
        controls.addWidget(self.search_edit)
        controls.addWidget(export_button)
        controls.addWidget(summary_button)
        root.addLayout(controls)

        root.addWidget(self.status_label)
        root.addWidget(self.summary_label)
        root.addWidget(self.top_table, 1)

        selection_controls = QHBoxLayout()
        analyse_button = QPushButton("Analyse selected flows")
        analyse_button.clicked.connect(self.analyse_selected_text)
        selection_controls.addWidget(QLabel("Selected flows"))
        selection_controls.addWidget(analyse_button)
        root.addLayout(selection_controls)
        root.addWidget(self.selection_edit)
        root.addWidget(self.selection_result_box)

    def _wire_events(self) -> None:
        self.search_edit.textChanged.connect(self.refresh_top_flows)
        self.top_n_spin.valueChanged.connect(self.refresh_top_flows)

    def _configure_table(self) -> None:
        self.top_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

    def pick_priority_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select lcia_flow_priority.csv", "", "CSV files (*.csv);;All files (*)")
        if path:
            self.priority_csv_edit.setText(path)

    def pick_metadata_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select metadata JSON", "", "JSON files (*.json);;All files (*)")
        if path:
            self.metadata_json_edit.setText(path)

    def load_priority_file(self) -> None:
        try:
            csv_path = self.priority_csv_edit.text().strip()
            metadata_path = self.metadata_json_edit.text().strip() or None
            if not csv_path:
                raise PriorityAnalysisError("Select `lcia_flow_priority.csv` first.")
            self.dataset = load_priority_dataset(csv_path, metadata_path)
            overview = self.dataset and build_priority_summary(self.dataset, top_n=self.top_n_spin.value())["overview"]
            self.status_label.setText(f"Loaded {len(self.dataset.rows):,} flows from {Path(csv_path).name}.")
            self.summary_label.setText(
                f"Exposed flows: {overview['exposed_flows']:,} | "
                f"max exposure: {_format_metric(overview['max_exposure'])} | "
                f"tied peak flows: {overview['tied_peak_flows']:,}"
            )
            self.refresh_top_flows()
        except Exception as exc:
            QMessageBox.warning(self, "Priority load failed", str(exc))

    def refresh_top_flows(self) -> None:
        if self.dataset is None:
            self.top_table.setRowCount(0)
            return
        search = self.search_edit.text().strip().casefold()
        rows = self.dataset.rows
        if search:
            rows = [
                row
                for row in rows
                if search in row.flow_id.casefold() or search in row.flow_name.casefold()
            ]
        self.top_rows = rank_rows_by_exposure(rows)[: self.top_n_spin.value()]
        self._render_table(self.top_rows)

    def analyse_selected_text(self) -> None:
        if self.dataset is None:
            QMessageBox.warning(self, "No priority file", "Load a priority CSV first.")
            return
        items = parse_multiline_items(self.selection_edit.toPlainText())
        if not items:
            self.selected_rows = []
            self.selection_result_box.setPlainText("No selected flows.")
            return
        rows: list[PriorityRecord] = []
        unmatched: list[str] = []
        for item in items:
            row = self.dataset.rows_by_flow_id.get(item)
            if row is None:
                matches = self.dataset.rows_by_folded_name.get(item.casefold(), [])
                row = matches[0] if len(matches) == 1 else None
            if row is None:
                unmatched.append(item)
                continue
            if row.flow_id not in {existing.flow_id for existing in rows}:
                rows.append(row)
        self.selected_rows = rows
        result = analyse_selected_group(rows)
        lines = [
            result.interval_text,
            f"Selected: {result.selected_count}",
        ]
        if unmatched:
            lines.append("Unmatched: " + ", ".join(unmatched))
        for message in result.interpretation:
            lines.append(message)
        self.selection_result_box.setPlainText("\n".join(lines))

    def export_ranked_csv(self) -> None:
        if self.dataset is None:
            QMessageBox.warning(self, "No priority file", "Load a priority CSV first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save ranked priority CSV", "priority_ranked.csv", "CSV files (*.csv)")
        if path:
            write_ranked_csv(path, self.top_rows or self.dataset.rows)

    def export_summary_json(self) -> None:
        if self.dataset is None:
            QMessageBox.warning(self, "No priority file", "Load a priority CSV first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save priority summary JSON", "priority_summary.json", "JSON files (*.json)")
        if path:
            summary = build_priority_summary(
                self.dataset,
                top_n=self.top_n_spin.value(),
                selected_rows=self.selected_rows or None,
            )
            write_summary_json(path, summary)

    def _render_table(self, rows: list[PriorityRecord]) -> None:
        self.top_table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            values = [
                row.flow_name,
                row.flow_id,
                _format_metric(row.exposure_max),
                _format_metric(row.outside_peak_context_max),
                str(row.peak_tie_count),
                row.effective_cf_status,
                row.peak_lcia_context_names,
            ]
            for col_index, value in enumerate(values):
                self.top_table.setItem(row_index, col_index, QTableWidgetItem(value))


def _format_metric(value: float | None) -> str:
    if value is None:
        return "-"
    return format(float(value), ".6g")
