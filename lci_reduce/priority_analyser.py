"""Analyse compact LCIA flow-priority CSV files."""

from __future__ import annotations

import csv
import json
import math
from fractions import Fraction
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .errors import LciReduceError
from .manifest import write_manifest_csv


BASE_PRIORITY_COLUMNS = [
    "flow_id",
    "flow_name",
    "compartment",
    "subcompartment",
    "reference_unit",
    "occurrence_count",
    "characterised_occurrence_count",
    "max_local_share",
    "peak_process_id",
    "peak_process_name",
    "peak_method_id",
    "peak_method_name",
    "peak_category_id",
    "peak_category_name",
    "peak_cf_context_kind",
    "peak_cf_context_id",
    "peak_side",
    "peak_tie_count",
    "outside_peak_context_max",
]

RANKED_EXPORT_COLUMNS = [
    "rank",
    *BASE_PRIORITY_COLUMNS,
    "cf_status",
]

_EPSILON = 1e-12


class PriorityAnalysisError(LciReduceError):
    """Raised when a priority CSV cannot be analysed safely."""


@dataclass
class PriorityRecord:
    row_number: int
    original_order: int
    raw: dict[str, str]
    flow_id: str
    flow_name: str
    compartment: str
    subcompartment: str
    reference_unit: str
    occurrence_count: int
    characterised_occurrence_count: int
    exposure_max: float
    peak_process_id: str
    peak_process_name: str
    peak_method_id: str
    peak_method_name: str
    peak_category_id: str
    peak_category_name: str
    peak_cf_context_kind: str
    peak_cf_context_id: str
    peak_side: str
    peak_tie_count: int
    outside_peak_context_max: float
    cf_status: str

    @property
    def has_explicit_cf_status(self) -> bool:
        return bool(self.cf_status)

    @property
    def effective_cf_status(self) -> str:
        if self.cf_status:
            return self.cf_status
        if self.characterised_occurrence_count <= 0:
            return "uncharacterised"
        if self.characterised_occurrence_count < self.occurrence_count:
            return "partly_characterised"
        return "characterised"

    @property
    def display_cf_status(self) -> str:
        if self.cf_status:
            return self.cf_status
        return f"{self.effective_cf_status} (derived)"

    @property
    def is_uncharacterised(self) -> bool:
        if self.cf_status:
            return self.cf_status == "uncharacterised"
        return self.characterised_occurrence_count <= 0

    @property
    def peak_context_key(self) -> tuple[str, str, str, str, str]:
        return (
            self.peak_process_id,
            self.peak_method_id,
            self.peak_category_id,
            self.peak_cf_context_id,
            self.peak_side,
        )

    @property
    def peak_context_display(self) -> str:
        parts = [
            self.peak_process_name or self.peak_process_id,
            self.peak_method_name or self.peak_method_id,
            self.peak_category_name or self.peak_category_id,
            self.peak_cf_context_kind or self.peak_cf_context_id,
            self.peak_side,
        ]
        return " | ".join(part for part in parts if part)

    @property
    def peak_lcia_context_id(self) -> str:
        if not any(self.peak_context_key):
            return ""
        return "|".join(self.peak_context_key)

    @property
    def peak_lcia_context_names(self) -> str:
        return self.peak_context_display


@dataclass
class PriorityDataset:
    source_path: str
    fieldnames: list[str]
    rows: list[PriorityRecord]
    metadata_path: str | None = None
    metadata: dict[str, Any] | None = None
    rows_by_flow_id: dict[str, PriorityRecord] = field(init=False, default_factory=dict)
    rows_by_exact_name: dict[str, list[PriorityRecord]] = field(init=False, default_factory=dict)
    rows_by_folded_name: dict[str, list[PriorityRecord]] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.rows_by_flow_id = {row.flow_id: row for row in self.rows}
        for row in self.rows:
            self.rows_by_exact_name.setdefault(row.flow_name, []).append(row)
            self.rows_by_folded_name.setdefault(row.flow_name.casefold(), []).append(row)


@dataclass
class SelectionMatchResult:
    matched_rows: list[PriorityRecord]
    matched_flow_ids: list[str]
    unmatched_items: list[str]
    ambiguous_items: dict[str, list[str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched_count": len(self.matched_rows),
            "matched_flow_ids": list(self.matched_flow_ids),
            "unmatched_items": list(self.unmatched_items),
            "ambiguous_items": dict(self.ambiguous_items),
            "matched_flows": [serialise_row(row) for row in self.matched_rows],
        }


@dataclass
class GroupExposureBoundResult:
    selected_count: int
    lower_bound: float | None
    upper_bound: float | None
    exact_exposure: float | None
    exact_reason: str | None
    interval_text: str
    interpretation: list[str]
    ranked_by_exposure: list[PriorityRecord]
    ranked_by_outside_peak: list[PriorityRecord]

    def to_dict(self, top_n: int = 20) -> dict[str, Any]:
        return {
            "selected_count": self.selected_count,
            "lower_bound_exposure": self.lower_bound,
            "upper_bound_exposure": self.upper_bound,
            "exact_exposure": self.exact_exposure,
            "exact_reason": self.exact_reason,
            "interval": self.interval_text,
            "interpretation": list(self.interpretation),
            "top_selected_by_exposure": [
                serialise_row(row, rank=index)
                for index, row in enumerate(self.ranked_by_exposure[:top_n], start=1)
            ],
            "top_selected_by_outside_peak": [
                serialise_row(row, rank=index)
                for index, row in enumerate(self.ranked_by_outside_peak[:top_n], start=1)
            ],
        }


def load_priority_dataset(
    priority_csv: str | Path,
    metadata_json: str | Path | None = None,
) -> PriorityDataset:
    csv_path = Path(priority_csv)
    if not csv_path.exists():
        raise PriorityAnalysisError(f"Priority CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        # Accept existing priority files while exporting only the new column name.
        if "max_local_share" not in fieldnames and "exposure_max" in fieldnames:
            fieldnames = ["max_local_share" if name == "exposure_max" else name for name in fieldnames]
            reader.fieldnames = fieldnames
        if not fieldnames:
            raise PriorityAnalysisError("Priority CSV is empty or missing a header row.")
        _validate_priority_fieldnames(fieldnames)
        rows: list[PriorityRecord] = []
        seen_flow_ids: set[str] = set()
        for original_order, raw_row in enumerate(reader):
            cleaned = {
                field: ((raw_row.get(field) if raw_row is not None else "") or "").strip()
                for field in fieldnames
            }
            if not any(cleaned.values()):
                continue
            row_number = original_order + 2
            flow_id = cleaned["flow_id"]
            if not flow_id:
                raise PriorityAnalysisError(f"Row {row_number} is missing flow_id.")
            if flow_id in seen_flow_ids:
                raise PriorityAnalysisError(f"Priority CSV contains duplicate flow_id values: {flow_id}")
            seen_flow_ids.add(flow_id)

            exposure_max = _parse_required_float(cleaned["max_local_share"], row_number, "max_local_share")
            outside_peak = _parse_required_float(
                cleaned["outside_peak_context_max"],
                row_number,
                "outside_peak_context_max",
            )
            if exposure_max < -_EPSILON:
                raise PriorityAnalysisError(f"Row {row_number} has negative max_local_share.")
            if outside_peak < -_EPSILON:
                raise PriorityAnalysisError(f"Row {row_number} has negative outside_peak_context_max.")
            if exposure_max > 1.0 + _EPSILON:
                raise PriorityAnalysisError(f"Row {row_number} has max_local_share greater than 1.")
            if outside_peak > exposure_max + _EPSILON:
                raise PriorityAnalysisError(
                    f"Row {row_number} has outside_peak_context_max greater than max_local_share."
                )

            rows.append(
                PriorityRecord(
                    row_number=row_number,
                    original_order=original_order,
                    raw=cleaned,
                    flow_id=flow_id,
                    flow_name=cleaned["flow_name"],
                    compartment=cleaned["compartment"],
                    subcompartment=cleaned["subcompartment"],
                    reference_unit=cleaned["reference_unit"],
                    occurrence_count=_parse_int(cleaned["occurrence_count"], row_number, "occurrence_count"),
                    characterised_occurrence_count=_parse_int(
                        cleaned["characterised_occurrence_count"],
                        row_number,
                        "characterised_occurrence_count",
                    ),
                    exposure_max=max(exposure_max, 0.0),
                    peak_process_id=cleaned["peak_process_id"],
                    peak_process_name=cleaned["peak_process_name"],
                    peak_method_id=cleaned["peak_method_id"],
                    peak_method_name=cleaned["peak_method_name"],
                    peak_category_id=cleaned["peak_category_id"],
                    peak_category_name=cleaned["peak_category_name"],
                    peak_cf_context_kind=cleaned["peak_cf_context_kind"],
                    peak_cf_context_id=cleaned["peak_cf_context_id"],
                    peak_side=cleaned["peak_side"],
                    peak_tie_count=_parse_int(cleaned["peak_tie_count"], row_number, "peak_tie_count"),
                    outside_peak_context_max=max(outside_peak, 0.0),
                    cf_status=cleaned.get("cf_status", ""),
                )
            )

    metadata_payload = load_priority_metadata(metadata_json) if metadata_json else None
    return PriorityDataset(
        source_path=str(csv_path),
        fieldnames=fieldnames,
        rows=rows,
        metadata_path=str(metadata_json) if metadata_json else None,
        metadata=metadata_payload,
    )


def load_priority_metadata(metadata_json: str | Path) -> dict[str, Any]:
    metadata_path = Path(metadata_json)
    if not metadata_path.exists():
        raise PriorityAnalysisError(f"Metadata JSON not found: {metadata_path}")
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PriorityAnalysisError(f"Metadata JSON is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise PriorityAnalysisError("Metadata JSON must contain a single JSON object.")
    return payload


def build_priority_overview(dataset: PriorityDataset) -> dict[str, Any]:
    exposed_rows = [row for row in dataset.rows if row.exposure_max > _EPSILON]
    return {
        "total_flows": len(dataset.rows),
        "characterised_flows": sum(row.effective_cf_status == "characterised" for row in dataset.rows),
        "partly_characterised_flows": sum(row.effective_cf_status == "partly_characterised" for row in dataset.rows),
        "uncharacterised_flows": sum(row.is_uncharacterised for row in dataset.rows),
        "exposed_flows": len(exposed_rows),
        "max_exposure": max((row.exposure_max for row in dataset.rows), default=0.0),
        "tied_peak_flows": sum(row.peak_tie_count > 1 for row in dataset.rows),
    }


def filter_priority_rows(
    dataset: PriorityDataset,
    *,
    search_text: str = "",
    cf_status: str = "all",
    exposed_only: bool = False,
    tied_peak_only: bool = False,
) -> list[PriorityRecord]:
    search = search_text.strip().casefold()
    rows: list[PriorityRecord] = []
    for row in dataset.rows:
        if search and search not in row.flow_id.casefold() and search not in row.flow_name.casefold():
            continue
        if cf_status != "all" and row.effective_cf_status != cf_status:
            continue
        if exposed_only and row.exposure_max <= _EPSILON:
            continue
        if tied_peak_only and row.peak_tie_count <= 1:
            continue
        rows.append(row)
    return rows


def rank_rows_by_exposure(rows: Sequence[PriorityRecord]) -> list[PriorityRecord]:
    return sorted(rows, key=_exposure_sort_key)


def rank_rows_by_outside_peak(rows: Sequence[PriorityRecord]) -> list[PriorityRecord]:
    return sorted(rows, key=_outside_peak_sort_key)


def match_flow_ids(dataset: PriorityDataset, flow_ids: Sequence[str]) -> SelectionMatchResult:
    matched_rows: list[PriorityRecord] = []
    matched_flow_ids: list[str] = []
    unmatched_items: list[str] = []
    seen_flow_ids: set[str] = set()
    for item in flow_ids:
        token = item.strip()
        if not token:
            continue
        row = dataset.rows_by_flow_id.get(token)
        if row is None:
            unmatched_items.append(token)
            continue
        if row.flow_id not in seen_flow_ids:
            seen_flow_ids.add(row.flow_id)
            matched_rows.append(row)
            matched_flow_ids.append(row.flow_id)
    return SelectionMatchResult(
        matched_rows=matched_rows,
        matched_flow_ids=matched_flow_ids,
        unmatched_items=unmatched_items,
        ambiguous_items={},
    )


def match_flow_names(dataset: PriorityDataset, names: Sequence[str]) -> SelectionMatchResult:
    matched_rows: list[PriorityRecord] = []
    matched_flow_ids: list[str] = []
    unmatched_items: list[str] = []
    ambiguous_items: dict[str, list[str]] = {}
    seen_flow_ids: set[str] = set()
    for item in names:
        token = item.strip()
        if not token:
            continue
        exact = dataset.rows_by_exact_name.get(token, [])
        if len(exact) == 1:
            row = exact[0]
            if row.flow_id not in seen_flow_ids:
                seen_flow_ids.add(row.flow_id)
                matched_rows.append(row)
                matched_flow_ids.append(row.flow_id)
            continue
        if len(exact) > 1:
            ambiguous_items[token] = [_candidate_text(row) for row in exact]
            continue
        folded = dataset.rows_by_folded_name.get(token.casefold(), [])
        if len(folded) == 1:
            row = folded[0]
            if row.flow_id not in seen_flow_ids:
                seen_flow_ids.add(row.flow_id)
                matched_rows.append(row)
                matched_flow_ids.append(row.flow_id)
            continue
        if len(folded) > 1:
            ambiguous_items[token] = [_candidate_text(row) for row in folded]
            continue
        unmatched_items.append(token)
    return SelectionMatchResult(
        matched_rows=matched_rows,
        matched_flow_ids=matched_flow_ids,
        unmatched_items=unmatched_items,
        ambiguous_items=ambiguous_items,
    )


def match_mixed_flow_items(dataset: PriorityDataset, items: Sequence[str]) -> SelectionMatchResult:
    id_items: list[str] = []
    name_items: list[str] = []
    for item in items:
        token = item.strip()
        if not token:
            continue
        if token in dataset.rows_by_flow_id:
            id_items.append(token)
        else:
            name_items.append(token)
    return _combine_selection_results(match_flow_ids(dataset, id_items), match_flow_names(dataset, name_items))


def analyse_selected_group(rows: Sequence[PriorityRecord]) -> GroupExposureBoundResult:
    ranked_by_exposure = rank_rows_by_exposure(rows)
    ranked_by_outside_peak = rank_rows_by_outside_peak(rows)
    if not rows:
        return GroupExposureBoundResult(
            selected_count=0,
            lower_bound=None,
            upper_bound=None,
            exact_exposure=None,
            exact_reason=None,
            interval_text="No flows selected.",
            interpretation=["No flows selected."],
            ranked_by_exposure=ranked_by_exposure,
            ranked_by_outside_peak=ranked_by_outside_peak,
        )

    peak_totals: dict[tuple[str, str, str, str, str], Fraction] = {}
    uplift_totals: dict[tuple[str, str, str, str, str], Fraction] = {}
    outside_sum = Fraction(0)
    for row in rows:
        peak_context = row.peak_context_key
        u = Fraction(row.raw.get("max_local_share") or str(row.exposure_max))
        v = Fraction(row.raw.get("outside_peak_context_max") or str(row.outside_peak_context_max))
        peak_totals[peak_context] = peak_totals.get(peak_context, Fraction(0)) + u
        outside_sum += v
        uplift = max(u - v, Fraction(0))
        uplift_totals[peak_context] = uplift_totals.get(peak_context, Fraction(0)) + uplift

    exact_lower = min(Fraction(1), max(peak_totals.values(), default=Fraction(0)))
    exact_upper = min(Fraction(1), outside_sum + max(Fraction(0), max(uplift_totals.values(), default=Fraction(0))))
    lower_bound, upper_bound = float(exact_lower), float(exact_upper)
    exact_exposure: float | None = None
    exact_reason: str | None = None
    if len(rows) == 1:
        exact_exposure = rows[0].exposure_max
        exact_reason = "Single selected flow: grouped exposure equals that flow's max_local_share."
    elif exact_lower == exact_upper:
        exact_exposure = lower_bound
        exact_reason = "Lower and upper bounds coincide exactly for the stored decimal CSV values; source-arithmetic rounding is not assessed by this compact analyser."

    interpretation: list[str] = []
    if exact_reason is not None:
        interpretation.append(exact_reason)
    if any(row.peak_tie_count > 1 for row in rows):
        interpretation.append("At least one selected flow has tied peak contexts; the interval may be wider.")
    if upper_bound - lower_bound > 0.25:
        interpretation.append(
            "The compact interval is wide; exact grouped exposure would require the full context-by-flow matrix."
        )
    if not interpretation:
        interpretation.append("Grouped exposure interval computed from compact peak and outside-peak summaries.")

    lower_text = _format_metric(lower_bound)
    upper_text = _format_metric(upper_bound)
    interval_text = (
        f"Grouped exposure is bounded by [{lower_text}, {upper_text}]. "
        "This is a compact screening interval, not an exact grouped-failure calculation."
    )
    return GroupExposureBoundResult(
        selected_count=len(rows),
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        exact_exposure=exact_exposure,
        exact_reason=exact_reason,
        interval_text=interval_text,
        interpretation=interpretation,
        ranked_by_exposure=ranked_by_exposure,
        ranked_by_outside_peak=ranked_by_outside_peak,
    )


def serialise_row(row: PriorityRecord, *, rank: int | None = None) -> dict[str, Any]:
    payload = {
        "flow_id": row.flow_id,
        "flow_name": row.flow_name,
        "compartment": row.compartment,
        "subcompartment": row.subcompartment,
        "reference_unit": row.reference_unit,
        "occurrence_count": row.occurrence_count,
        "characterised_occurrence_count": row.characterised_occurrence_count,
        "max_local_share": row.exposure_max,
        "peak_process_id": row.peak_process_id,
        "peak_process_name": row.peak_process_name,
        "peak_method_id": row.peak_method_id,
        "peak_method_name": row.peak_method_name,
        "peak_category_id": row.peak_category_id,
        "peak_category_name": row.peak_category_name,
        "peak_cf_context_kind": row.peak_cf_context_kind,
        "peak_cf_context_id": row.peak_cf_context_id,
        "peak_side": row.peak_side,
        "peak_tie_count": row.peak_tie_count,
        "outside_peak_context_max": row.outside_peak_context_max,
        "cf_status": row.effective_cf_status,
    }
    if rank is not None:
        payload["rank"] = rank
    return payload


def build_priority_summary(
    dataset: PriorityDataset,
    *,
    top_n: int = 20,
    filtered_rows: Sequence[PriorityRecord] | None = None,
    selected_rows: Sequence[PriorityRecord] | None = None,
    selection_match: SelectionMatchResult | None = None,
) -> dict[str, Any]:
    filtered = list(filtered_rows if filtered_rows is not None else dataset.rows)
    ranked_by_exposure = rank_rows_by_exposure(filtered)
    ranked_by_outside_peak = rank_rows_by_outside_peak(filtered)
    top_n = max(int(top_n), 1)
    summary: dict[str, Any] = {
        "priority_csv": dataset.source_path,
        "metadata_json": dataset.metadata_path or "",
        "schema_validation": {
            "status": "ok",
            "required_base_columns": list(BASE_PRIORITY_COLUMNS),
            "optional_columns_present": [column for column in ["cf_status"] if column in dataset.fieldnames],
            "row_count": len(dataset.rows),
        },
        "metadata_summary": _metadata_summary(dataset.metadata),
        "overview": build_priority_overview(dataset),
        "filtered_row_count": len(filtered),
        "top_n": top_n,
        "top_by_exposure": [
            serialise_row(row, rank=index)
            for index, row in enumerate(ranked_by_exposure[:top_n], start=1)
        ],
        "top_by_outside_peak": [
            serialise_row(row, rank=index)
            for index, row in enumerate(ranked_by_outside_peak[:top_n], start=1)
        ],
    }
    if selection_match is not None:
        summary["selection_match"] = selection_match.to_dict()
    if selected_rows is not None:
        group_result = analyse_selected_group(selected_rows)
        summary["selected_flow_analysis"] = group_result.to_dict(top_n=top_n)
    return summary


def write_ranked_csv(output_path: str | Path, rows: Sequence[PriorityRecord]) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        serialise_ranked_csv_row(row, rank=index)
        for index, row in enumerate(rank_rows_by_exposure(rows), start=1)
    ]
    write_manifest_csv(path, payload, RANKED_EXPORT_COLUMNS)


def write_selected_rows_csv(output_path: str | Path, rows: Sequence[PriorityRecord]) -> None:
    write_ranked_csv(output_path, rows)


def write_summary_json(output_path: str | Path, summary: dict[str, Any]) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")


def parse_repeated_option_items(values: Sequence[str] | None) -> list[str]:
    items: list[str] = []
    for value in values or []:
        text = value.strip()
        if not text:
            continue
        try:
            parsed = next(csv.reader([text], skipinitialspace=True))
        except Exception:
            parsed = text.split(",")
        for item in parsed:
            candidate = item.strip()
            if candidate:
                items.append(candidate)
    return items


def parse_multiline_items(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def serialise_ranked_csv_row(row: PriorityRecord, *, rank: int) -> dict[str, Any]:
    payload = serialise_row(row, rank=rank)
    return {column: payload.get(column, "") for column in RANKED_EXPORT_COLUMNS}


def _validate_priority_fieldnames(fieldnames: Sequence[str]) -> None:
    duplicates = sorted({field for field in fieldnames if fieldnames.count(field) > 1})
    if duplicates:
        raise PriorityAnalysisError(
            f"Priority CSV header contains duplicate columns: {', '.join(duplicates)}"
        )
    missing = [column for column in BASE_PRIORITY_COLUMNS if column not in fieldnames]
    if missing:
        raise PriorityAnalysisError(
            "Priority CSV is missing required exposure columns: " + ", ".join(missing)
        )


def _parse_int(value: str, row_number: int, column: str) -> int:
    if value == "":
        raise PriorityAnalysisError(f"Row {row_number} is missing required integer column {column}.")
    try:
        parsed = float(value)
    except ValueError as exc:
        raise PriorityAnalysisError(
            f"Row {row_number} has an invalid integer in {column}: {value}"
        ) from exc
    if not parsed.is_integer():
        raise PriorityAnalysisError(
            f"Row {row_number} has a non-integer value in {column}: {value}"
        )
    return int(parsed)


def _parse_optional_float(value: str, row_number: int, column: str) -> float | None:
    if value == "":
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise PriorityAnalysisError(
            f"Row {row_number} has an invalid numeric value in {column}: {value}"
        ) from exc


def _parse_required_float(value: str, row_number: int, column: str) -> float:
    parsed = _parse_optional_float(value, row_number, column)
    if parsed is None:
        raise PriorityAnalysisError(f"Row {row_number} is missing required numeric column {column}.")
    if not math.isfinite(parsed):
        raise PriorityAnalysisError(f"Row {row_number} requires a finite value in {column}.")
    return parsed


def _metadata_summary(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    if not metadata:
        return None
    selected_categories = metadata.get("selected_impact_categories")
    return {
        "file_type": metadata.get("file_type", ""),
        "database_name": metadata.get("database_name", ""),
        "selected_impact_category_count": len(selected_categories) if isinstance(selected_categories, list) else None,
        "algorithm": metadata.get("algorithm", ""),
    }


def _exposure_sort_key(row: PriorityRecord) -> tuple[Any, ...]:
    return (
        -row.exposure_max,
        -row.outside_peak_context_max,
        -row.peak_tie_count,
        -row.characterised_occurrence_count,
        row.flow_id,
        row.original_order,
    )


def _outside_peak_sort_key(row: PriorityRecord) -> tuple[Any, ...]:
    return (
        -row.outside_peak_context_max,
        -row.exposure_max,
        -row.peak_tie_count,
        -row.characterised_occurrence_count,
        row.flow_id,
        row.original_order,
    )


def _candidate_text(row: PriorityRecord) -> str:
    parts = [row.flow_id, row.flow_name]
    location = "/".join(part for part in [row.compartment, row.subcompartment] if part)
    if location:
        parts.append(location)
    if row.reference_unit:
        parts.append(row.reference_unit)
    return " | ".join(parts)


def _format_metric(value: float | None) -> str:
    if value is None:
        return "-"
    return format(float(value), ".6g")


def _combine_selection_results(*results: SelectionMatchResult) -> SelectionMatchResult:
    matched_rows: list[PriorityRecord] = []
    matched_flow_ids: list[str] = []
    unmatched_items: list[str] = []
    ambiguous_items: dict[str, list[str]] = {}
    seen_flow_ids: set[str] = set()
    for result in results:
        for row in result.matched_rows:
            if row.flow_id in seen_flow_ids:
                continue
            seen_flow_ids.add(row.flow_id)
            matched_rows.append(row)
            matched_flow_ids.append(row.flow_id)
        unmatched_items.extend(result.unmatched_items)
        ambiguous_items.update(result.ambiguous_items)
    return SelectionMatchResult(
        matched_rows=matched_rows,
        matched_flow_ids=matched_flow_ids,
        unmatched_items=unmatched_items,
        ambiguous_items=ambiguous_items,
    )
