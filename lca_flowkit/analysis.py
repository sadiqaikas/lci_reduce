"""Compact priority-file analysis for notebooks, scripts, and tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .errors import AnalysisError
from .models import FlowAnalysisResult, PriorityDataset, PriorityRow
from .utils import fold_text


_ALL_RESULT_TYPES = (
    "exposure_bounds",
    "exposure_flows",
    "peak_contexts",
    "top_n_repair",
    "least_n_repair",
    "coverage_summary",
)
_RESULT_TYPE_ALIASES = {
    "selected_flows": "exposure_flows",
}
_REQUIRED_COLUMNS = [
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


def _load_priority_dataset(priority_file: str | Path, metadata_file: str | Path | None) -> PriorityDataset:
    csv_path = Path(priority_file)
    if not csv_path.exists():
        raise AnalysisError(f"Priority file not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        # Accept existing priority files while exporting only the new column name.
        if "max_local_share" not in fieldnames and "exposure_max" in fieldnames:
            fieldnames = ["max_local_share" if name == "exposure_max" else name for name in fieldnames]
            reader.fieldnames = fieldnames
        if not fieldnames:
            raise AnalysisError("Priority CSV is empty")
        missing = [column for column in _REQUIRED_COLUMNS if column not in fieldnames]
        if missing:
            raise AnalysisError("Priority CSV is missing required exposure columns: " + ", ".join(missing))
        rows: list[PriorityRow] = []
        for raw in reader:
            cleaned = {key: (raw.get(key) or "").strip() for key in fieldnames}
            exposure = float(cleaned["max_local_share"] or 0.0)
            outside_peak = float(cleaned["outside_peak_context_max"] or 0.0)
            if exposure < -1e-12 or exposure > 1.0 + 1e-12:
                raise AnalysisError(f"Invalid max_local_share for flow {cleaned.get('flow_id', '')}")
            if outside_peak < -1e-12 or outside_peak > exposure + 1e-12:
                raise AnalysisError(
                    f"outside_peak_context_max greater than max_local_share for flow {cleaned.get('flow_id', '')}"
                )
            rows.append(
                PriorityRow(
                    raw=cleaned,
                    flow_id=cleaned["flow_id"],
                    flow_name=cleaned["flow_name"],
                    compartment=cleaned["compartment"],
                    subcompartment=cleaned["subcompartment"],
                    reference_unit=cleaned["reference_unit"],
                    occurrence_count=int(float(cleaned["occurrence_count"] or 0)),
                    characterised_occurrence_count=int(float(cleaned["characterised_occurrence_count"] or 0)),
                    exposure_max=max(exposure, 0.0),
                    peak_process_id=cleaned["peak_process_id"],
                    peak_process_name=cleaned["peak_process_name"],
                    peak_method_id=cleaned["peak_method_id"],
                    peak_method_name=cleaned["peak_method_name"],
                    peak_category_id=cleaned["peak_category_id"],
                    peak_category_name=cleaned["peak_category_name"],
                    peak_cf_context_kind=cleaned["peak_cf_context_kind"],
                    peak_cf_context_id=cleaned["peak_cf_context_id"],
                    peak_side=cleaned["peak_side"],
                    peak_tie_count=int(float(cleaned["peak_tie_count"] or 0)),
                    outside_peak_context_max=max(outside_peak, 0.0),
                )
            )
    metadata = {}
    metadata_path = ""
    if metadata_file:
        metadata_path = str(metadata_file)
        metadata = json.loads(Path(metadata_file).read_text(encoding="utf-8"))
    return PriorityDataset(csv_path=str(csv_path), rows=rows, metadata_path=metadata_path, metadata=metadata)


def _normalise_result_types(result_types: list[str] | None) -> list[str]:
    if result_types is None:
        return list(_ALL_RESULT_TYPES)
    cleaned = [str(item).strip() for item in result_types if str(item).strip()]
    if not cleaned or any(item == "all" for item in cleaned):
        return list(_ALL_RESULT_TYPES)
    allowed = set(_ALL_RESULT_TYPES)
    normalised: list[str] = []
    for item in cleaned:
        token = _RESULT_TYPE_ALIASES.get(item, item)
        if token not in allowed:
            raise AnalysisError(
                f"Unsupported result type {item!r}. Supported values are: {', '.join(_ALL_RESULT_TYPES)}"
            )
        if token not in normalised:
            normalised.append(token)
    return normalised


def _resolve_requested_rows(
    dataset: PriorityDataset,
    flow_ids: list[str],
    flow_names: list[str],
    *,
    all_flows: bool,
) -> tuple[list[PriorityRow], list[str], list[str], dict[str, list[str]]]:
    if all_flows:
        if flow_ids or flow_names:
            raise AnalysisError("all_flows=True cannot be combined with flow_ids or flow_names")
        return list(dataset.rows), [], [], {}
    if not flow_ids and not flow_names:
        raise AnalysisError("Provide flow_ids or flow_names, or set all_flows=True")
    return _match_rows(dataset, flow_ids, flow_names)


def _match_rows(dataset: PriorityDataset, flow_ids: list[str], flow_names: list[str]) -> tuple[list[PriorityRow], list[str], list[str], dict[str, list[str]]]:
    rows_by_id = {row.flow_id: row for row in dataset.rows}
    rows_by_name: dict[str, list[PriorityRow]] = {}
    for row in dataset.rows:
        rows_by_name.setdefault(fold_text(row.flow_name), []).append(row)
    matched: list[PriorityRow] = []
    unmatched_ids: list[str] = []
    unmatched_names: list[str] = []
    ambiguous_names: dict[str, list[str]] = {}
    seen_ids: set[str] = set()
    for flow_id in flow_ids:
        row = rows_by_id.get(flow_id)
        if row is None:
            unmatched_ids.append(flow_id)
            continue
        if row.flow_id not in seen_ids:
            matched.append(row)
            seen_ids.add(row.flow_id)
    for flow_name in flow_names:
        candidates = rows_by_name.get(fold_text(flow_name), [])
        if not candidates:
            unmatched_names.append(flow_name)
            continue
        if len(candidates) > 1:
            ambiguous_names[flow_name] = [candidate.flow_id for candidate in candidates]
            continue
        candidate = candidates[0]
        if candidate.flow_id not in seen_ids:
            matched.append(candidate)
            seen_ids.add(candidate.flow_id)
    return matched, unmatched_ids, unmatched_names, ambiguous_names


def _rank_rows(rows: list[PriorityRow], *, reverse: bool) -> list[PriorityRow]:
    return sorted(
        rows,
        key=lambda row: (
            row.exposure_max,
            row.outside_peak_context_max,
            row.peak_tie_count,
            row.flow_name.casefold(),
            row.flow_id,
        ),
        reverse=reverse,
    )


def _group_bounds(rows: list[PriorityRow]) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    if not rows:
        return {
            "selected_count": 0,
            "lower_bound_exposure": 0.0,
            "upper_bound_exposure": 0.0,
            "exact_exposure": 0.0,
        }, warnings
    peak_totals: dict[tuple[str, str, str, str, str], float] = {}
    uplift_totals: dict[tuple[str, str, str, str, str], float] = {}
    outside_sum = 0.0
    for row in rows:
        peak_context = row.peak_context_key
        peak_totals[peak_context] = peak_totals.get(peak_context, 0.0) + row.exposure_max
        outside_sum += row.outside_peak_context_max
        uplift_totals[peak_context] = uplift_totals.get(peak_context, 0.0) + max(
            row.exposure_max - row.outside_peak_context_max,
            0.0,
        )
    lower = min(1.0, max(peak_totals.values(), default=0.0))
    upper = min(1.0, outside_sum + max(uplift_totals.values(), default=0.0))
    exact = None
    if len(rows) == 1:
        exact = rows[0].exposure_max
    elif abs(lower - upper) <= 1e-12:
        exact = lower
    else:
        warnings.append("Grouped exposure is conservative only; exact grouped exposure requires the full context-by-flow matrix.")
    return {
        "selected_count": len(rows),
        "lower_bound_exposure": lower,
        "upper_bound_exposure": upper,
        "exact_exposure": exact,
    }, warnings


def analyse_flows(
    priority_file: str,
    metadata_file: str | None = None,
    flow_ids: list[str] | None = None,
    flow_names: list[str] | None = None,
    all_flows: bool = False,
    result_types: list[str] | None = None,
    top_n: int = 20,
) -> FlowAnalysisResult:
    """Analyse selected flows from a compact exposure priority file."""
    dataset = _load_priority_dataset(priority_file, metadata_file)
    requested_result_types = _normalise_result_types(result_types)
    resolved_flow_ids = list(flow_ids or [])
    resolved_flow_names = list(flow_names or [])
    matched, unmatched_ids, unmatched_names, ambiguous_names = _resolve_requested_rows(
        dataset,
        resolved_flow_ids,
        resolved_flow_names,
        all_flows=all_flows,
    )
    warnings: list[str] = []
    bounds = None
    if "exposure_bounds" in requested_result_types:
        bounds, warnings = _group_bounds(matched)
    flow_rows = [
        _flow_payload(row)
        for row in matched
    ] if "exposure_flows" in requested_result_types else None
    peak_contexts = [
        {
            "flow_id": row.flow_id,
            "flow_name": row.flow_name,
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
        }
        for row in matched
        if row.peak_cf_context_id
    ] if ("peak_contexts" in requested_result_types or "coverage_summary" in requested_result_types) else None
    ranked_high = _rank_rows(matched, reverse=True)[:top_n] if "top_n_repair" in requested_result_types else []
    ranked_low = _rank_rows(matched, reverse=False)[:top_n] if "least_n_repair" in requested_result_types else []
    coverage_summary = None
    if "coverage_summary" in requested_result_types:
        coverage_summary = {
            "matched_count": len(matched),
            "characterised_occurrence_count": sum(row.characterised_occurrence_count for row in matched),
            "occurrence_count": sum(row.occurrence_count for row in matched),
            "peak_context_count": len(
                {
                    (
                        row["peak_process_id"],
                        row["peak_method_id"],
                        row["peak_category_id"],
                        row["peak_cf_context_id"],
                        row["peak_side"],
                    )
                    for row in (peak_contexts or [])
                }
            ),
        }
    return FlowAnalysisResult(
        requested_flow_ids=resolved_flow_ids,
        requested_flow_names=resolved_flow_names,
        requested_result_types=requested_result_types,
        matched_flow_ids=[row.flow_id for row in matched],
        unmatched_flow_ids=unmatched_ids,
        unmatched_flow_names=unmatched_names,
        ambiguous_names=ambiguous_names,
        exposure_flows=flow_rows,
        selected_flows=flow_rows,
        exposure_bounds=bounds,
        peak_contexts=peak_contexts if "peak_contexts" in requested_result_types else None,
        top_n_repair=[_flow_payload(row) for row in ranked_high] if "top_n_repair" in requested_result_types else None,
        least_n_repair=[_flow_payload(row) for row in ranked_low] if "least_n_repair" in requested_result_types else None,
        coverage_summary=coverage_summary,
        warnings=warnings,
    )


def _flow_payload(row: PriorityRow) -> dict[str, Any]:
    return {
        "flow_id": row.flow_id,
        "flow_name": row.flow_name,
        "compartment": row.compartment,
        "subcompartment": row.subcompartment,
        "reference_unit": row.reference_unit,
        "max_local_share": row.exposure_max,
        "outside_peak_context_max": row.outside_peak_context_max,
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
    }
