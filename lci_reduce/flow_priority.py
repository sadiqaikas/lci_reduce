"""LCIA flow-priority sidecar generation."""

from __future__ import annotations

import hashlib
import gc
import json
import time
from dataclasses import dataclass, field
from heapq import heappop, heappush
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

import numpy as np

from .cf_resolution import CFResolutionManager
from .contribution import build_sparse_contribution_details, exchange_flow_id, exchange_unit_name, flow_compartment
from .errors import DataFormatError
from .archive_reader import index_archive, iter_source_entries, merge_unit_registries, parse_json_object
from .lcia import (
    collect_categories,
    ensure_category_factor_quality,
    impact_category_report,
    resolve_lcia_archives,
    select_lcia_categories,
)
from .manifest import write_manifest_csv
from .models import (
    CFAmbiguityRecord,
    CoverageRowMetadata,
    CreateProgressUpdate,
    FlowInfo,
    FlowPriorityConfig,
    FlowPriorityResult,
    ImpactCategory,
    UnitInfo,
    WarningRecord,
)
from .sparse_cover import (
    add_column_contribution,
    build_sparse_cover_matrix,
)


ProgressCallback = Callable[[CreateProgressUpdate], None]

_BASE_COLUMNS = [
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

_METADATA_RECORD_SAMPLE_LIMIT = 100


@dataclass
class _FlowAggregate:
    flow: FlowInfo
    reference_unit: str = ""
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


class _BoundedRecordSink:
    """Count records while keeping only a small in-memory metadata sample."""

    def __init__(self, *, sample_limit: int = _METADATA_RECORD_SAMPLE_LIMIT) -> None:
        self.count = 0
        self._sample_limit = sample_limit
        self._sample: list[Any] = []

    def append(self, record: Any) -> None:
        self.count += 1
        if len(self._sample) < self._sample_limit:
            self._sample.append(record)

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[Any]:
        return iter(self._sample)

    @property
    def sample(self) -> list[Any]:
        return list(self._sample)


def _emit_progress(
    progress_callback: Optional[ProgressCallback],
    *,
    step: str,
    message: str,
    current: int,
    total: int,
    process_current: int | None = None,
    process_total: int | None = None,
    process_name: str = "",
) -> None:
    if progress_callback is None:
        return
    progress_callback(
        CreateProgressUpdate(
            step=step,
            message=message,
            current=current,
            total=total,
            stage_current=current,
            stage_total=total,
            process_current=process_current,
            process_total=process_total,
            process_name=process_name,
        )
    )


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _hash_folder(path: Path) -> str:
    digest = hashlib.sha256()
    for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
        relative = file_path.relative_to(path).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        with file_path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _hash_path(path: str | None) -> str:
    if not path:
        return ""
    file_path = Path(path)
    if file_path.is_dir():
        return _hash_folder(file_path)
    return _hash_file(file_path)


def _format_float(value: float | None) -> str:
    if value is None:
        return ""
    if not np.isfinite(value):
        return ""
    return format(float(value), ".15g")


def _flow_reference_unit(flow: FlowInfo, unit_registry: Dict[str, UnitInfo], fallback_unit: str) -> str:
    if flow.reference_flow_property_id:
        candidates = sorted(
            {
                unit.name
                for unit in unit_registry.values()
                if unit.is_reference_unit
                and unit.flow_property_id
                and str(unit.flow_property_id) == str(flow.reference_flow_property_id)
                and unit.name
            }
        )
        if candidates:
            return candidates[0]
    return fallback_unit


def _display_label(name: str | None, object_id: str | None) -> str:
    label = str(name or "").strip()
    if label:
        return label
    fallback = str(object_id or "").strip()
    if fallback:
        return fallback
    return "-"


def _peak_context_key(aggregate: _FlowAggregate) -> tuple[str, str, str, str, str]:
    return (
        aggregate.peak_process_id,
        aggregate.peak_method_id,
        aggregate.peak_category_id,
        aggregate.peak_cf_context_id,
        aggregate.peak_side,
    )


def _archive_parse_warnings(archive: object | None) -> list[dict[str, str]]:
    if archive is None:
        return []
    extra = getattr(archive, "extra", {})
    if not isinstance(extra, dict):
        return []
    raw_warnings = extra.get("parse_warnings", [])
    warnings: list[dict[str, str]] = []
    if not isinstance(raw_warnings, list):
        return warnings
    for item in raw_warnings:
        if not isinstance(item, dict):
            continue
        source_file = str(item.get("source_file") or "").strip()
        message = str(item.get("message") or "").strip()
        error_type = str(item.get("error_type") or "").strip()
        if not source_file or not message:
            continue
        warnings.append(
            {
                "source_file": source_file,
                "message": message,
                "error_type": error_type,
            }
        )
    return warnings


def _parse_warning_record(
    *,
    source_name: str,
    source_file: str,
    message: str,
    input_role: str,
) -> WarningRecord:
    return WarningRecord(
        severity="warning",
        object_type="input_archive",
        object_id=source_name,
        object_name=source_name,
        process_id="",
        process_name="",
        flow_id="",
        flow_name="",
        category_id="",
        category_name="",
        message=f"Skipped malformed input file in {input_role}: {source_file}. {message}",
        source_file=source_file,
    )


def _raise_if_no_selected_categories(
    *,
    selected_categories: Sequence[ImpactCategory],
    methods_input: str | None,
    input_parse_warnings: Sequence[dict[str, str]],
) -> None:
    if selected_categories:
        return
    message = "No usable LCIA categories were available for this priority run."
    if methods_input:
        message += " The external methods input did not provide any parseable impact categories."
    if input_parse_warnings:
        first_warning = input_parse_warnings[0]
        message += (
            f" {len(input_parse_warnings)} input file(s) were skipped due to parse errors. "
            f"First skipped file: {first_warning['source_file']}. "
            f"First error: {first_warning['message']}"
        )
    raise DataFormatError(message)


def _selected_methods(categories: Sequence[ImpactCategory]) -> List[dict]:
    rows: List[dict] = []
    seen: set[tuple[str, str, str]] = set()
    for category in categories:
        key = (str(category.method_id or ""), str(category.method_name or ""), str(category.method_path or ""))
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "method_id": category.method_id or "",
                "method_name": category.method_name or "",
                "method_path": category.method_path or "",
                "source_file": category.method_source_file or "",
            }
        )
    return rows


def _process_progress_message(process_index: int, process_total: int, process_name: str) -> str:
    label = process_name or "-"
    return f"Step 5/6: Process {process_index}/{process_total} | {label}"


def _ensure_flow_aggregate(
    aggregates: Dict[str, _FlowAggregate],
    flow: FlowInfo,
    *,
    fallback_unit: str,
    unit_registry: Dict[str, UnitInfo],
) -> _FlowAggregate:
    aggregate = aggregates.get(flow.flow_id)
    if aggregate is None:
        aggregate = _FlowAggregate(
            flow=flow,
            reference_unit=_flow_reference_unit(flow, unit_registry, fallback_unit),
        )
        aggregates[flow.flow_id] = aggregate
    elif not aggregate.reference_unit and fallback_unit:
        aggregate.reference_unit = _flow_reference_unit(flow, unit_registry, fallback_unit)
    return aggregate


def _category_lookup(categories: Sequence[ImpactCategory]) -> Dict[str, ImpactCategory]:
    return {category.category_id: category for category in categories}


def _context_parts(
    *,
    process_id: str,
    process_name: str,
    row_metadata: CoverageRowMetadata,
    categories_by_id: Dict[str, ImpactCategory],
    sign: str,
) -> tuple[tuple[str, str, str, str, str], tuple[str, str, str, str, str, str]]:
    category = categories_by_id.get(row_metadata.category_id)
    method_id = str((category.method_id if category is not None else "") or "")
    method_name = str((category.method_name if category is not None else "") or "")
    category_id = str(row_metadata.category_id or "")
    category_name = str(row_metadata.category_name or category_id)
    cf_context_kind = str(row_metadata.scenario_type or "exact")
    cf_context_id = str(row_metadata.row_id or row_metadata.scenario_id or "exact")
    context_key = (
        process_id or "-",
        method_id or "-",
        category_id or "-",
        cf_context_id or "-",
        sign or "-",
    )
    context_names = (
        _display_label(process_name, process_id),
        _display_label(method_name, method_id),
        _display_label(category_name, category_id),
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
    tol: float,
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


def _update_flow_exposures_for_sign_sparse(
    model: Any,
    flow_ids: Sequence[str],
    aggregates: Dict[str, _FlowAggregate],
    tol: float,
    *,
    process_name: str,
    process_id: str,
    sign: str,
    categories_by_id: Dict[str, ImpactCategory],
) -> None:
    if not np.all(np.isfinite(model.full)):
        raise DataFormatError("Priority context totals are non-finite; cannot calculate flow shares.")
    if model.n_rows == 0 or model.n_cols == 0 or not model.active.any():
        return
    columns_by_flow: Dict[str, List[int]] = {}
    for local_index, flow_id in enumerate(flow_ids):
        if flow_id:
            columns_by_flow.setdefault(flow_id, []).append(local_index)
    active_indices = np.flatnonzero(model.active)
    full_active = model.full[model.active]
    for flow_id, columns in columns_by_flow.items():
        aggregate = aggregates[flow_id]
        flow_vector = np.zeros(model.n_rows, dtype=float)
        for local_index in columns:
            add_column_contribution(model, flow_vector, local_index)
        exposure_active = flow_vector[model.active] / full_active
        nonzero_positions = np.flatnonzero(exposure_active > 0.0)
        for position in nonzero_positions:
            row_index = int(active_indices[position])
            context_key, context_names = _context_parts(
                process_id=process_id,
                process_name=process_name,
                row_metadata=model.row_metadata[row_index],
                categories_by_id=categories_by_id,
                sign=sign,
            )
            _update_peak_exposure(
                aggregate,
                exposure=float(exposure_active[position]),
                context_key=context_key,
                context_names=context_names,
                tol=tol,
            )


def _csv_row(
    aggregate: _FlowAggregate,
) -> dict:
    compartment, subcompartment = flow_compartment(aggregate.flow)
    return {
        "flow_id": aggregate.flow.flow_id,
        "flow_name": aggregate.flow.name,
        "compartment": compartment,
        "subcompartment": subcompartment,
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
        "peak_tie_count": str(aggregate.peak_tie_count),
        "outside_peak_context_max": _format_float(aggregate.outside_peak_context_max),
    }


def _category_path_warning(
    database_name: str,
    metadata_name: str,
    diagnostics: Any,
    *,
    source_format: str = "jsonld",
) -> WarningRecord | None:
    if diagnostics.n_unresolved_elementary_flows <= 0:
        return None
    source_label = "JSON-LD category resolution" if source_format == "jsonld" else "source parsing"
    return WarningRecord(
        severity="warning",
        object_type="database",
        object_id=database_name,
        object_name=database_name,
        process_id="",
        process_name="",
        flow_id="",
        flow_name="",
        category_id="",
        category_name="",
        message=(
            f"{diagnostics.n_unresolved_elementary_flows}/{diagnostics.n_elementary_flows} elementary flows "
            f"({format(diagnostics.pct_elementary_flows_with_category_path, '.2f')}% with category paths) "
            f"still have empty flow category paths after {source_label}. "
            "Their `compartment` and `subcompartment` CSV fields remain blank. "
            f"See `flow_category_path_diagnostics` in {metadata_name}."
        ),
        source_file=metadata_name,
    )


@dataclass
class PriorityAudit:
    rows: list[dict]
    metadata: dict


def audit_flow_priority(
    config: FlowPriorityConfig,
    *,
    progress_callback: Optional[ProgressCallback] = None,
    selected_category_ids: Optional[Sequence[str]] = None,
    inventory_callback: Optional[Callable] = None,
    context_callback: Optional[Callable] = None,
    reject_duplicate_ids: bool = False,
) -> PriorityAudit:
    """Read-only priority assessment, shared with mapping-repair evaluation.

    Callbacks see the original inventory and process-local signed sparse models.
    This function never writes priority files or a database.
    """
    output_dir = Path(config.output_dir)
    csv_path = output_dir / "lcia_flow_priority.csv"
    metadata_path = output_dir / "lcia_flow_priority_metadata.json"
    warnings = _BoundedRecordSink()
    cf_ambiguities = _BoundedRecordSink()
    selected_categories: List[ImpactCategory] = []
    empty_selected_categories: List[ImpactCategory] = []
    flow_aggregates: Dict[str, _FlowAggregate] = {}
    resolution_manager = CFResolutionManager(mode="cli")
    total_steps = 6
    current_step = 0
    _emit_progress(
        progress_callback,
        step="load_database",
        message="Step 1/6: Scanning database archive...",
        current=current_step,
        total=total_steps,
    )
    database_archive = index_archive(config.database, require_processes=True, require_flows=True,
                                     reject_duplicate_ids=reject_duplicate_ids)
    current_step += 1
    _emit_progress(
        progress_callback,
        step="load_database",
        message=(
            f"Step 1/6: Indexed {len(database_archive.processes)} processes and "
            f"{len(database_archive.flows)} flows."
        ),
        current=current_step,
        total=total_steps,
    )
    category_path_warning = _category_path_warning(
        database_archive.source_name,
        metadata_path.name,
        database_archive.category_path_diagnostics,
        source_format=database_archive.source_format,
    )
    if category_path_warning is not None:
        warnings.append(category_path_warning)
    for parse_warning in _archive_parse_warnings(database_archive):
        warnings.append(
            _parse_warning_record(
                source_name=database_archive.source_name,
                source_file=parse_warning["source_file"],
                message=parse_warning["message"],
                input_role="database input",
            )
        )

    _emit_progress(
        progress_callback,
        step="load_methods",
        message="Step 2/6: Scanning optional methods input...",
        current=current_step,
        total=total_steps,
    )
    methods_archive = (
        index_archive(
            config.methods,
            require_processes=False,
            require_flows=False,
            reject_duplicate_ids=reject_duplicate_ids,
        )
        if config.methods
        else None
    )
    method_parse_warnings = _archive_parse_warnings(methods_archive)
    if methods_archive is not None:
        source_name = Path(config.methods).name if config.methods else methods_archive.source_name
        for parse_warning in method_parse_warnings:
            warnings.append(
                _parse_warning_record(
                    source_name=source_name,
                    source_file=parse_warning["source_file"],
                    message=parse_warning["message"],
                    input_role="optional methods input",
                )
            )
    current_step += 1
    _emit_progress(
        progress_callback,
        step="load_methods",
        message=(
            (
                "Step 2/6: Optional methods indexed."
                if not method_parse_warnings
                else f"Step 2/6: Optional methods indexed with {len(method_parse_warnings)} parse warning(s)."
            )
            if methods_archive is not None
            else "Step 2/6: No external methods input provided."
        ),
        current=current_step,
        total=total_steps,
    )
    input_parse_warnings = [*_archive_parse_warnings(database_archive), *method_parse_warnings]

    _emit_progress(
        progress_callback,
        step="collect_categories",
        message="Step 3/6: Collecting LCIA categories and CF candidates...",
        current=current_step,
        total=total_steps,
    )
    archives, lcia_method_source, internal_lcia_methods_ignored = resolve_lcia_archives(
        database_archive,
        methods_archive,
    )
    active_unit_registry = merge_unit_registries(
        getattr(database_archive, "units", {}),
        getattr(methods_archive, "units", {}) if methods_archive is not None else {},
    )
    if inventory_callback is not None:
        inventory_callback(database_archive.flows, active_unit_registry)
    categories = collect_categories(
        archives,
        ambiguity_records=cf_ambiguities,
        diagnostic_file="lcia_flow_priority_metadata.json",
    )
    current_step += 1
    _emit_progress(
        progress_callback,
        step="collect_categories",
        message=f"Step 3/6: Collected {len(categories)} LCIA categories.",
        current=current_step,
        total=total_steps,
    )

    _emit_progress(
        progress_callback,
        step="select_categories",
        message="Step 4/6: Selecting LCIA categories for this audit...",
        current=current_step,
        total=total_steps,
    )
    selected_categories = list(select_lcia_categories(categories, config.method_selection))
    if selected_category_ids is not None:
        wanted = set(selected_category_ids)
        selected_categories = [category for category in selected_categories if category.category_id in wanted]
        if {category.category_id for category in selected_categories} != wanted:
            raise DataFormatError("Priority metadata selects categories absent from the supplied LCIA source.")
    categories_by_id = _category_lookup(selected_categories)
    empty_selected_categories = list(ensure_category_factor_quality(selected_categories, warnings))
    _raise_if_no_selected_categories(
        selected_categories=selected_categories,
        methods_input=config.methods,
        input_parse_warnings=input_parse_warnings,
    )
    current_step += 1
    _emit_progress(
        progress_callback,
        step="select_categories",
        message=f"Step 4/6: Selected {len(selected_categories)} LCIA categories.",
        current=current_step,
        total=total_steps,
    )

    process_total = len(database_archive.processes)
    _emit_progress(
        progress_callback,
        step="audit_processes",
        message=f"Step 5/6: Auditing {process_total} processes...",
        current=current_step,
        total=total_steps,
        process_current=0,
        process_total=process_total,
    )
    last_progress_at = 0.0
    process_index = 0
    process_lookup = {locator.path: locator for locator in database_archive.processes.values()}
    process_iterable = (
        (locator, parse_json_object(raw_bytes, rel_path))
        for rel_path, raw_bytes in iter_source_entries(database_archive.resolved_source_path)
        for locator in [process_lookup.get(rel_path)]
        if locator is not None
    )
    for locator, process_data in process_iterable:
        exchanges = list(process_data.get("exchanges") or [])
        sparse_details = build_sparse_contribution_details(
            exchanges=exchanges,
            flow_lookup=database_archive.flows,
            categories=selected_categories,
            unit_registry=active_unit_registry,
            strict_units=config.strict_units,
            tol=0.0,
            allow_water_mass_volume_override=config.allow_water_mass_volume_override,
            process_data=process_data,
            warning_records=warnings,
            ambiguity_records=cf_ambiguities,
            diagnostic_file="lcia_flow_priority_metadata.json",
            resolution_manager=resolution_manager,
            max_scenario_rows_per_process=config.max_scenario_rows_per_process,
            max_candidate_set_size=config.max_candidate_set_size,
            include_resolved_mask=False,
        )
        candidate_indices = list(sparse_details.candidate_indices)
        positive_model = build_sparse_cover_matrix(
            sparse_details.rowsets,
            len(candidate_indices),
            positive=True,
            tol=0.0,
        )
        negative_model = build_sparse_cover_matrix(
            sparse_details.rowsets,
            len(candidate_indices),
            positive=False,
            tol=0.0,
        )
        flow_ids: List[str] = []
        characterised_mask = np.asarray(sparse_details.characterised_flags, dtype=bool)
        for local_index, exchange_index in enumerate(candidate_indices):
            exchange = exchanges[exchange_index]
            flow_id = exchange_flow_id(exchange)
            flow_ids.append(flow_id or "")
            if not flow_id:
                continue
            flow = database_archive.flows[flow_id]
            aggregate = _ensure_flow_aggregate(
                flow_aggregates,
                flow,
                fallback_unit=exchange_unit_name(exchange) or "",
                unit_registry=active_unit_registry,
            )
            aggregate.occurrence_count += 1
            if characterised_mask[local_index]:
                aggregate.characterised_occurrence_count += 1

        _update_flow_exposures_for_sign_sparse(
            positive_model,
            flow_ids,
            flow_aggregates,
            config.tie_tolerance,
            process_name=str(process_data.get("name") or locator.name),
            process_id=str(process_data.get("@id") or process_data.get("id") or locator.object_id),
            sign="+",
            categories_by_id=categories_by_id,
        )

        if context_callback is not None:
            for sign, model in (("+", positive_model), ("-", negative_model)):
                context_callback(
                    model, flow_ids,
                    str(process_data.get("@id") or process_data.get("id") or locator.object_id),
                    str(process_data.get("name") or locator.name), sign, categories_by_id,
                )
        _update_flow_exposures_for_sign_sparse(
            negative_model,
            flow_ids,
            flow_aggregates,
            config.tie_tolerance,
            process_name=str(process_data.get("name") or locator.name),
            process_id=str(process_data.get("@id") or process_data.get("id") or locator.object_id),
            sign="-",
            categories_by_id=categories_by_id,
        )

        process_index += 1
        process_label = str(process_data.get("name") or locator.name)
        if process_index % 50 == 0:
            gc.collect()
        now = time.monotonic()
        if process_index == 1 or process_index == process_total or now - last_progress_at >= 0.15:
            last_progress_at = now
            _emit_progress(
                progress_callback,
                step="audit_processes",
                message=_process_progress_message(process_index, process_total, process_label),
                current=current_step,
                total=total_steps,
                process_current=process_index,
                process_total=process_total,
                process_name=process_label,
            )
    current_step += 1
    _emit_progress(
        progress_callback,
        step="audit_processes",
        message=f"Step 5/6: Audited {process_total} processes.",
        current=current_step,
        total=total_steps,
        process_current=process_total,
        process_total=process_total,
    )

    _emit_progress(
        progress_callback,
        step="write_outputs",
        message="Step 6/6: Completing priority assessment...",
        current=current_step,
        total=total_steps,
    )
    fieldnames = list(_BASE_COLUMNS)
    rows = [
        _csv_row(flow_aggregates[flow_id])
        for flow_id in sorted(flow_aggregates)
    ]
    metadata = {
        "file_type": "lcia_flow_priority",
        "schema_version": 4,
        "source_format": database_archive.source_format,
        "database_name": database_archive.source_name,
        "database_version": None,
        "database_hash": _hash_path(config.database),
        "lcia_source_hash": _hash_path(config.methods) if config.methods else "",
        "lcia_method_source": lcia_method_source,
        "internal_lcia_methods_ignored": internal_lcia_methods_ignored,
        "selected_methods": _selected_methods(selected_categories),
        "selected_impact_categories": [impact_category_report(category).__dict__ for category in selected_categories],
        "empty_selected_impact_categories": [
            impact_category_report(category).__dict__ for category in empty_selected_categories
        ],
        "unit_policy": "strict" if config.strict_units else "non_strict",
        "allow_water_mass_volume_override": config.allow_water_mass_volume_override,
        "cf_resolution_policy": {
            "mode": "finite_cf_contexts",
            "cf_ambiguity_policy": "explicit_cf_context_variants",
            "context_limits": {
                "max_cf_contexts_per_process": config.max_scenario_rows_per_process,
                "max_candidate_set_size": config.max_candidate_set_size,
            },
        },
        "algorithm": "lcia_context_exposure_flow_priority",
        "algorithm_version": 3,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "csv_filename": csv_path.name,
        "csv_columns": fieldnames,
        "n_processes_total": process_total,
        "n_elementary_occurrences_total": sum(item.occurrence_count for item in flow_aggregates.values()),
        "n_flows_ranked": len(flow_aggregates),
        "flow_category_path_diagnostics": database_archive.category_path_diagnostics.__dict__,
        "n_warning_records": len(warnings),
        "n_cf_ambiguity_records": len(cf_ambiguities),
        "metadata_record_sample_limit": _METADATA_RECORD_SAMPLE_LIMIT,
        "warnings_truncated_in_metadata": len(warnings) > _METADATA_RECORD_SAMPLE_LIMIT,
        "cf_ambiguities_truncated_in_metadata": len(cf_ambiguities) > _METADATA_RECORD_SAMPLE_LIMIT,
        "diagnostics_policy": {
            "priority_default_outputs": [
                "lcia_flow_priority.csv",
                "lcia_flow_priority_metadata.json",
            ],
            "full_warning_records": "not_written_by_priority_default",
            "full_cf_ambiguity_records": "not_written_by_priority_default",
            "full_cf_ambiguity_review": "use_explore-ambiguities_workflow",
        },
        "context_schema": {
            "definition": "An active LCIA context is one process, selected method, selected category, CF-resolution context, and contribution sign.",
            "peak_context_csv_columns": [
                "peak_process_id",
                "peak_process_name",
                "peak_method_id",
                "peak_method_name",
                "peak_category_id",
                "peak_category_name",
                "peak_cf_context_kind",
                "peak_cf_context_id",
                "peak_side",
            ],
            "peak_context_key_fields": [
                "process_id",
                "method_id",
                "category_id",
                "cf_context_id",
                "sign",
            ],
            "cf_context_policy": (
                "`exact` is used when characterisation is unambiguous. Finite or regionalised CF ambiguity "
                "is represented as explicit alternative CF-context variants so no arbitrary CF candidate is selected. "
                "The priority workflow sums contributions by flow within these contexts; it does not run tau-cover greedy selection."
            ),
            "cf_context_kind_values": ["exact", "finite_cf", "regional_cf"],
            "cf_context_id_rule": (
                "`peak_cf_context_id` is an opaque machine identifier for the resolved CF-resolution context "
                "that attained the stored peak exposure. It is provided for exact witness linkage within the run "
                "output and must not be parsed for scientific meaning."
            ),
            "active_context_tolerance": 0.0,
            "active_context_rule": "A context q is active only when its sign-split total S_q is greater than zero.",
            "contribution_activity_rule": "A flow exposure witness is recorded only when B_qf and S_q are both strictly greater than zero.",
            "tolerance_kind": "share_ties_only",
            "tie_tolerance": config.tie_tolerance,
        },
        "metric_definitions": {
            "B_qf": "Sum of characterised non-negative sign-split contributions for all exchange occurrences of source flow f in active LCIA context q.",
            "S_q": "Total characterised non-negative magnitude in the same active LCIA context q.",
            "A_qf": "B_qf / S_q.",
            "max_local_share": "max_q A_qf for the source flow; the witness attains this computed maximum, with lexicographic selection only for exactly equal shares.",
            "peak_tie_count": "Number of distinct contexts within tie_tolerance of the final maximum; this tolerance does not affect the maximum or witness.",
            "outside_peak_context_max": "Largest A_qf outside the stored peak context; tied maxima outside the stored peak are retained.",
        },
        "cf_resolution_summary": resolution_manager.summary.__dict__,
        "notes": [
            "The priority CSV is a transfer-repair sidecar and is not a reduced database.",
            "max_local_share is a local dependence share for the worst active LCIA context, not a database-wide total impact share.",
            "A high max_local_share can come from a small niche context; this is intentional because transfer repair must catch context-local failures.",
            "`peak_cf_context_kind` is the compact human-facing witness classification; `peak_cf_context_id` is an opaque audit key.",
            "Grouped exposure cannot be computed exactly from the compact CSV alone; use the documented lower and upper screening bounds.",
            "If a flow has no active non-zero LCIA context, max_local_share, peak_tie_count, and outside_peak_context_max remain zero and the peak context fields remain empty.",
            "characterised_occurrence_count can still be positive when occurrences had matched CF evidence but all resulting sign-split contributions were zero.",
        ],
        "warnings": [warning.__dict__ for warning in warnings.sample],
        "cf_ambiguity_samples": [record.__dict__ for record in cf_ambiguities.sample],
    }
    return PriorityAudit(rows=rows, metadata=metadata)


def create_flow_priority(
    config: FlowPriorityConfig,
    *,
    progress_callback: Optional[ProgressCallback] = None,
) -> FlowPriorityResult:
    audit = audit_flow_priority(config, progress_callback=progress_callback)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "lcia_flow_priority.csv"
    metadata_path = output_dir / "lcia_flow_priority_metadata.json"
    write_manifest_csv(csv_path, audit.rows, list(_BASE_COLUMNS))
    metadata = audit.metadata
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8")
    _emit_progress(
        progress_callback,
        step="write_outputs",
        message="Step 6/6: Flow-priority files ready.",
        current=6,
        total=6,
        process_current=metadata["n_processes_total"],
        process_total=metadata["n_processes_total"],
    )
    return FlowPriorityResult(
        flow_priority_csv=str(csv_path),
        flow_priority_metadata_json=str(metadata_path),
        metadata=metadata,
    )
