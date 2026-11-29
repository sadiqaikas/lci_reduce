"""Public priority-file workflow for compact LCIA-critical flow auditing.

The priority workflow is a sidecar analysis.  It does not rewrite the source
database and it does not remove exchanges.  Its job is to answer a narrower
question:

``Which elementary flows can dominate at least one selected LCIA context?``

The output CSV is intentionally compact: one row per elementary flow, with
exposure metrics aggregated over all of that flow's occurrences across all
processes.  Because of that compactness, grouped-flow exposure analysis later
needs conservative bounds unless the full context-by-flow matrix is available.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from heapq import heappop, heappush
from pathlib import Path
from typing import Any

import numpy as np

from .inputs import load_bundle, resolve_categories
from .models import PriorityResult, ScenarioRow, WarningRecord, ensure_directory
from .reporting import warnings_to_rows, write_csv, write_json
from .scenarios import build_process_contribution_bundle
from .utils import emit_progress, unique_preserve_order


_PRIORITY_COLUMNS = [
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


@dataclass
class _FlowAggregate:
    """Running aggregate for one elementary flow across all processes.

    The public CSV stores one row per flow, not one row per occurrence.  This
    dataclass accumulates the per-occurrence evidence needed to compute that
    compact summary without reopening earlier processes.
    """
    flow_id: str
    flow_name: str
    compartment: str
    subcompartment: str
    reference_unit: str
    occurrence_count: int = 0
    characterised_occurrence_count: int = 0
    exposure_max: float = 0.0
    peak_process_id: str = ""
    peak_process_name: str = ""
    peak_method_id: str = ""
    peak_method_name: str = ""
    peak_category_id: str = ""
    peak_category_name: str = ""
    peak_cf_context_kind: str = ""
    peak_cf_context_id: str = ""
    peak_side: str = ""
    peak_tie_count: int = 0
    outside_peak_context_max: float = 0.0
    _near_peak_shares: list[tuple[float, tuple[str, str, str, str, str]]] = field(default_factory=list, repr=False)
    _near_peak_contexts: set[tuple[str, str, str, str, str]] = field(default_factory=set, repr=False)


def _format_float(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return ""
    return format(float(value), ".15g")


def _peak_context_key(aggregate: _FlowAggregate) -> tuple[str, str, str, str, str]:
    return (
        aggregate.peak_process_id,
        aggregate.peak_method_id,
        aggregate.peak_category_id,
        aggregate.peak_cf_context_id,
        aggregate.peak_side,
    )


def _context_parts(
    process_name: str,
    process_id: str,
    row: ScenarioRow,
    sign: str,
) -> tuple[tuple[str, str, str, str, str], tuple[str, str, str, str, str, str]]:
    cf_context_kind = str(row.scenario_type or "exact")
    if row.scenario_type == "exact" and row.category_id:
        cf_context_id = f"{row.category_id}::exact"
    else:
        cf_context_id = row.row_id or row.scenario_label or row.scenario_type or "exact"
    context_key = (
        process_id or "-",
        row.method_id or "-",
        row.category_id or "-",
        cf_context_id or "-",
        sign or "-",
    )
    context_names = (
        process_name or process_id or "-",
        row.method_name or row.method_id or "-",
        row.category_name or row.category_id or "-",
        cf_context_kind or "-",
        cf_context_id or "-",
        sign or "-",
    )
    return context_key, context_names


def _update_peak_exposure(
    aggregate: _FlowAggregate,
    *,
    exposure: float,
    context_key: tuple[str, str, str, str, str],
    context_names: tuple[str, str, str, str, str, str],
    tol: float = 1e-12,
) -> None:
    if not np.isfinite(exposure) or exposure <= 0.0:
        return
    current = aggregate.exposure_max
    current_key = _peak_context_key(aggregate)
    # Tolerance affects the near-tie count only, never the maximum or witness.
    if (
        not aggregate.peak_cf_context_id
        or exposure > current
        or (exposure == current and context_key < current_key)
    ):
        if aggregate.peak_cf_context_id and context_key != current_key:
            aggregate.outside_peak_context_max = max(aggregate.outside_peak_context_max, current)
        aggregate.exposure_max = float(exposure)
        (
            aggregate.peak_process_id,
            aggregate.peak_method_id,
            aggregate.peak_category_id,
            aggregate.peak_cf_context_id,
            aggregate.peak_side,
        ) = context_key
        (
            aggregate.peak_process_name,
            aggregate.peak_method_name,
            aggregate.peak_category_name,
            aggregate.peak_cf_context_kind,
            _,
            _,
        ) = context_names
    elif context_key != current_key:
        aggregate.outside_peak_context_max = max(aggregate.outside_peak_context_max, float(exposure))

    # Keep only distinct contexts within tolerance of the running maximum.
    # Discarded contexts can never re-enter: the maximum only increases.
    # A heap avoids rescanning all near ties every time the maximum rises.
    while aggregate._near_peak_shares and aggregate.exposure_max - aggregate._near_peak_shares[0][0] > tol:
        _, expired_key = heappop(aggregate._near_peak_shares)
        aggregate._near_peak_contexts.remove(expired_key)
    if aggregate.exposure_max - exposure <= tol and context_key not in aggregate._near_peak_contexts:
        heappush(aggregate._near_peak_shares, (float(exposure), context_key))
        aggregate._near_peak_contexts.add(context_key)
    aggregate.peak_tie_count = len(aggregate._near_peak_contexts)


def _update_exposures_for_sign(
    matrix: np.ndarray,
    flow_ids: list[str],
    row_metadata: list[ScenarioRow],
    aggregates: dict[str, _FlowAggregate],
    *,
    process_name: str,
    process_id: str,
    sign: str,
    tol: float = 1e-12,
) -> None:
    """Update exposure metrics for one non-negative sign-split matrix."""
    if matrix.size == 0:
        return
    full = matrix.sum(axis=1)
    if not np.all(np.isfinite(full)):
        raise ValueError("Priority context totals are non-finite; cannot calculate flow shares.")
    active = full > 0.0
    if not active.any():
        return
    active_indices = np.flatnonzero(active)
    columns_by_flow: dict[str, list[int]] = {}
    for local_index, flow_id in enumerate(flow_ids):
        columns_by_flow.setdefault(flow_id, []).append(local_index)
    for flow_id, columns in columns_by_flow.items():
        vector = matrix[:, columns].sum(axis=1)
        exposure = vector[active] / full[active]
        for active_position in np.flatnonzero(exposure > 0.0):
            row_index = int(active_indices[active_position])
            context_key, context_names = _context_parts(process_name, process_id, row_metadata[row_index], sign)
            _update_peak_exposure(
                aggregates[flow_id],
                exposure=float(exposure[active_position]),
                context_key=context_key,
                context_names=context_names,
                tol=tol,
            )


def create_priority_file(
    database_path: str,
    methods_path: str | None = None,
    output_dir: str | None = None,
    method_selection: str = "all",
    strict_units: bool = True,
    tolerance: float = 1e-12,
    progress=None,
    *,
    tie_tolerance: float | None = None,
) -> PriorityResult:
    """Audit a database and emit a compact LCIA-critical flow priority file.

    The result is a sidecar-only workflow: it does not rewrite the source
    database and it does not attempt grouped-flow exact failure analysis.

    The workflow reuses contribution-bundle construction for parsing, unit
    conversion, and CF resolution.  It does not run greedy tau-cover; it sums
    each source flow inside active LCIA/CF contexts.

    Regional CF ambiguity is represented explicitly as CF-context variants.
    If context construction becomes too large, the workflow raises
    ``ScenarioExpansionError`` instead of choosing one regional factor.
    """
    # Keep the legacy keyword as a compatibility alias for share ties only.
    tie_tolerance = tolerance if tie_tolerance is None else tie_tolerance
    output_root = ensure_directory(output_dir or "lca_flowkit_priority")
    emit_progress(progress, step="load", message="Loading database input", current=0, total=4)
    bundle = load_bundle(database_path)
    categories = resolve_categories(bundle, methods_path, method_selection)
    warnings = [
        WarningRecord(code="input_parse_warning", message=item.get("message", ""), extra={"source_file": item.get("source_file", "")})
        for item in bundle.extra.get("parse_warnings", [])
    ]
    aggregates: dict[str, _FlowAggregate] = {}

    total = max(len(bundle.processes), 1)
    # Each process contributes local witness contexts that are then aggregated
    # to one row per elementary flow in the compact CSV.
    for process_index, process in enumerate(bundle.processes, start=1):
        emit_progress(
            progress,
            step="priority",
            message=f"Auditing process {process_index}/{total}: {process.name}",
            current=process_index,
            total=total,
        )
        for exchange in process.exchanges:
            flow = bundle.flows.get(exchange.flow_id)
            if flow is None or not flow.is_elementary:
                continue
            aggregate = aggregates.setdefault(
                flow.flow_id,
                _FlowAggregate(
                    flow_id=flow.flow_id,
                    flow_name=flow.name,
                    compartment=flow.compartment,
                    subcompartment=flow.subcompartment,
                    reference_unit=exchange.unit_name,
                ),
            )
            aggregate.occurrence_count += 1

        contribution_bundle, process_warnings = build_process_contribution_bundle(
            process,
            bundle.flows,
            categories,
            bundle.units,
            strict_units=strict_units,
            activity_tolerance=0.0,
        )
        warnings.extend(process_warnings)
        for local_index, flow_id in enumerate(contribution_bundle.flow_ids):
            if contribution_bundle.characterised[local_index]:
                aggregates[flow_id].characterised_occurrence_count += 1
        if not contribution_bundle.exchange_keys:
            continue
        positive = np.maximum(contribution_bundle.matrix, 0.0)
        negative = np.maximum(-contribution_bundle.matrix, 0.0)
        _update_exposures_for_sign(
            positive,
            contribution_bundle.flow_ids,
            contribution_bundle.row_metadata,
            aggregates,
            process_name=process.name,
            process_id=process.process_id,
            sign="+",
            tol=tie_tolerance,
        )
        _update_exposures_for_sign(
            negative,
            contribution_bundle.flow_ids,
            contribution_bundle.row_metadata,
            aggregates,
            process_name=process.name,
            process_id=process.process_id,
            sign="-",
            tol=tie_tolerance,
        )

    rows: list[dict[str, Any]] = []
    for flow_id in sorted(aggregates):
        aggregate = aggregates[flow_id]
        row = {
            "flow_id": aggregate.flow_id,
            "flow_name": aggregate.flow_name,
            "compartment": aggregate.compartment,
            "subcompartment": aggregate.subcompartment,
            "reference_unit": aggregate.reference_unit,
            "occurrence_count": aggregate.occurrence_count,
            "characterised_occurrence_count": aggregate.characterised_occurrence_count,
            "max_local_share": _format_float(aggregate.exposure_max),
            "peak_process_id": aggregate.peak_process_id,
            "peak_process_name": aggregate.peak_process_name,
            "peak_method_id": aggregate.peak_method_id,
            "peak_method_name": aggregate.peak_method_name,
            "peak_category_id": aggregate.peak_category_id,
            "peak_category_name": aggregate.peak_category_name,
            "peak_cf_context_kind": aggregate.peak_cf_context_kind,
            "peak_cf_context_id": aggregate.peak_cf_context_id,
            "peak_side": aggregate.peak_side,
            "peak_tie_count": aggregate.peak_tie_count,
            "outside_peak_context_max": _format_float(aggregate.outside_peak_context_max),
        }
        rows.append(row)

    priority_csv = write_csv(
        output_root / "lcia_flow_priority.csv",
        _PRIORITY_COLUMNS,
        rows,
    )
    metadata = {
        "database_path": database_path,
        "methods_path": methods_path or "",
        "source_format": bundle.source_format,
        "strict_units": strict_units,
        "tie_tolerance": tie_tolerance,
        "active_context_tolerance": 0.0,
        "method_selection": method_selection,
        "ambiguity_policy": {
            "finite_cf": "explicit_cf_contexts",
            "regional_cf": "explicit_cf_contexts",
        },
        "selected_categories": [
            {
                "method_id": category.method_id,
                "method_name": category.method_name,
                "category_id": category.category_id,
                "category_name": category.name,
            }
            for category in categories
        ],
        "warnings": warnings_to_rows(warnings),
        "counts": {
            "n_processes_total": len(bundle.processes),
            "n_elementary_flows": len(rows),
            "n_warnings": len(warnings),
        },
        "assumptions": [
            "B_qf is the sum of sign-split characterised contributions for all occurrences of source flow f in LCIA context q.",
            "max_local_share is max_q B_qf / S_q over active selected LCIA contexts.",
            "The peak witness attains the computed maximum; lexicographic selection applies only to exactly equal shares.",
            "peak_tie_count counts distinct contexts within tie_tolerance of the final maximum; tolerance does not affect the maximum or witness.",
            "A context q is active only when its sign-split total S_q is greater than zero.",
            "Flows with characterised occurrences can still have empty peak context fields when every sign-split contribution is zero.",
            "The compact CSV cannot give exact grouped exposure without the full context-by-flow matrix.",
        ],
    }
    metadata_json = write_json(output_root / "lcia_flow_priority_metadata.json", metadata)
    warnings_csv = write_csv(
        output_root / "warnings.csv",
        ["code", "message", "process_id", "process_name", "flow_id", "flow_name", "category_id", "category_name", "extra"],
        warnings_to_rows(warnings),
    )
    emit_progress(progress, step="done", message="Priority file complete", current=4, total=4)
    return PriorityResult(
        output_dir=str(output_root),
        priority_csv=priority_csv,
        metadata_json=metadata_json,
        warnings_csv=warnings_csv,
        counts=metadata["counts"],
        warnings=warnings,
        diagnostics={"flow_ids": unique_preserve_order(row["flow_id"] for row in rows)},
    )
