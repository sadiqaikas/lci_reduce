"""Read-only, deterministic mapping-repair experiments.

Reference arithmetic is rational over the binary64 contributions supplied by the
existing LCIA engine. No characterisation is repeated for a repair step. Compact
bounds are calculated independently from the supplied CSV, including a separate
forward-error enclosure for certification. See README for the numerical scope.
"""
from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, localcontext
from fractions import Fraction
from heapq import heappop, heappush
from pathlib import Path
from typing import Callable, Mapping, Sequence
from zipfile import ZipFile

from . import __version__
from .archive_reader import NATIVE_OPENLCA_MARKERS
from .contribution import flow_compartment
from .errors import DataFormatError
from .flow_priority import audit_flow_priority, _context_parts, _flow_reference_unit, _hash_path
from .models import FlowPriorityConfig
from .priority_analyser import load_priority_dataset

Q = Fraction
ZERO = Q(0)
ONE = Q(1)
STRATEGIES = ("alphabetical", "occurrence", "lcia_informed")
STRATEGY_LABELS = {"alphabetical": "Alphabetical", "occurrence": "Occurrence-based", "lcia_informed": "LCIA-informed"}
INTERPRETATION = (
    "Repair simulates restoration of one source flow's original characterised contributions. "
    "Coverage is the minimum retained sign-split magnitude over the evaluated source LCIA/CF contexts. "
    "It does not establish a correct target mapping, equivalent net LCIA scores, or repair labour. "
    "Maximum-share ranking is a heuristic. Full-inventory repair is a controlled stress test of occurring elementary flows."
)


class RepairEvaluationError(DataFormatError):
    pass


class RepairCancelled(RepairEvaluationError):
    pass


@dataclass
class RepairConfig:
    database: str
    priority_csv: str
    metadata_json: str
    output_dir: str
    methods: str | None = None
    mode: str = "selected"
    flow_ids: Sequence[str] = ()
    thresholds: Sequence[str] = ("0.90", "0.95", "0.99")
    plots: bool = True
    flow_ids_file: str | None = None


@dataclass(frozen=True)
class RepairFlow:
    flow_id: str
    name: str
    compartment: str
    subcompartment: str
    unit: str
    occurrences: int
    characterised: int
    u: Fraction
    v: Fraction
    peak: tuple[str, ...]
    ties: int = 0

    @property
    def tie_key(self) -> tuple[str, ...]:
        # Explicit Unicode casefold ordering, independent of the machine locale.
        return (self.name.casefold(), self.compartment.casefold(),
                self.subcompartment.casefold(), self.unit.casefold(), self.flow_id)


def number(value: Fraction | None) -> str:
    """25 significant decimal digits for export, never used for decisions."""
    if value is None:
        return ""
    with localcontext() as ctx:
        ctx.prec = 25
        return str(Decimal(value.numerator) / Decimal(value.denominator))


def parse_thresholds(values: Sequence[str]) -> tuple[Fraction, ...]:
    try:
        result = tuple(sorted({Q(str(value)) for value in values}))
    except (ValueError, ZeroDivisionError) as exc:
        raise RepairEvaluationError("Coverage thresholds must be finite numbers in (0, 1].") from exc
    if not result or any(value <= 0 or value > 1 for value in result):
        raise RepairEvaluationError("Supply at least one coverage threshold in (0, 1].")
    return result


def repair_orders(flows: Sequence[RepairFlow]) -> dict[str, list[RepairFlow]]:
    return {
        "alphabetical": sorted(flows, key=lambda f: f.tie_key),
        "occurrence": sorted(flows, key=lambda f: (-f.occurrences, f.tie_key)),
        "lcia_informed": sorted(flows, key=lambda f: (-f.u, f.tie_key)),
    }


class RangeMaximum:
    """Streaming interval maxima; O(N) storage, O(log N) per update.

    Each context produces a step function in repair rank. Only its constant
    intervals are inserted, so there is no context-by-budget dense traversal.
    """
    def __init__(self, length: int):
        self.length = length
        self.size = 1 << (max(1, length) - 1).bit_length()
        self.tags: list[tuple[Fraction, tuple] | None] = [None] * (2 * self.size)

    @staticmethod
    def best(a, b):
        if a is None:
            return b
        if b is None:
            return a
        return b if b[0] > a[0] or (b[0] == a[0] and b[1] < a[1]) else a

    def update(self, start: int, stop: int, value: Fraction, witness: tuple) -> None:
        left, right = start + self.size, stop + self.size
        item = (value, witness)
        while left < right:
            if left & 1:
                self.tags[left] = self.best(self.tags[left], item)
                left += 1
            if right & 1:
                right -= 1
                self.tags[right] = self.best(self.tags[right], item)
            left //= 2
            right //= 2

    def values(self):
        for index in range(1, self.size):
            for child in (index * 2, index * 2 + 1):
                self.tags[child] = self.best(self.tags[child], self.tags[index])
        return self.tags[self.size:self.size + self.length]


class ReferenceCurves:
    def __init__(self, orders: Mapping[str, Sequence[RepairFlow]]):
        self.ranks = {name: {f.flow_id: rank for rank, f in enumerate(order, 1)}
                      for name, order in orders.items()}
        self.trees = {name: RangeMaximum(len(order) + 1) for name, order in orders.items()}
        self.context_count = 0
        self.positive_flows: set[str] = set()
        self.singleton_flows: set[str] = set()

    def add(self, key: tuple, magnitudes: Mapping[str, Fraction]) -> None:
        if any(value < 0 for value in magnitudes.values()):
            raise RepairEvaluationError("Reference magnitudes must be non-negative.")
        total = sum(magnitudes.values(), ZERO)
        if total == 0:
            return
        self.context_count += 1
        positive = {fid for fid, value in magnitudes.items() if value > 0}
        self.positive_flows.update(positive)
        if len(positive) == 1:
            self.singleton_flows.update(positive)
        for strategy, ranks in self.ranks.items():
            events = sorted((ranks[fid], value) for fid, value in magnitudes.items()
                            if fid in ranks and value > 0)
            remaining = sum((value for _, value in events), ZERO)
            start = 0
            for rank, value in events:
                self.trees[strategy].update(start, rank, remaining / total, key)
                remaining -= value  # Exact rational subtraction, no cancellation error.
                start = rank
            self.trees[strategy].update(start, len(ranks) + 1, remaining / total, key)


def sparse_contexts(model, flow_ids, process_id, process_name, sign, categories):
    """Aggregate occurrences within already constructed sign-split coverage rows."""
    blocks = iter(model.exact_blocks)
    block = next(blocks, None)
    cached_block = None
    exact = {}
    cursor = 0
    for row in range(model.n_rows):
        while block is not None and block.row_stop <= row:
            block = next(blocks, None)
        current = block if block is not None and block.row_start <= row < block.row_stop else None
        if current is not cached_block:
            exact = defaultdict(Fraction)
            if current is not None:
                for column, value in zip(current.columns, current.values):
                    if not math.isfinite(float(value)):
                        raise RepairEvaluationError("Non-finite characterised contribution.")
                    exact[flow_ids[int(column)]] += Q.from_float(float(value))
            cached_block = current
        magnitudes = defaultdict(Fraction, exact)
        while cursor < len(model.scenario_row_indices) and model.scenario_row_indices[cursor] == row:
            value = float(model.scenario_values[cursor])
            if not math.isfinite(value):
                raise RepairEvaluationError("Non-finite characterised contribution.")
            magnitudes[flow_ids[int(model.scenario_col_indices[cursor])]] += Q.from_float(value)
            cursor += 1
        if sum(magnitudes.values(), ZERO) > 0:
            key, _ = _context_parts(process_id=process_id, process_name=process_name,
                                    row_metadata=model.row_metadata[row],
                                    categories_by_id=categories, sign=sign)
            yield key, magnitudes


def share_enclosure(value: Fraction, operation_count: int) -> tuple[Fraction, Fraction]:
    """Bound priority binary64 summation/division and .15g CSV rounding.

    For non-negative sums, gamma_n = n*u/(1-n*u). Both numerator and
    denominator use at most n additions. Include one rounded division, a
    conservative subnormal absolute error, and 15-digit decimal rounding.
    Inputs to characterisation are outside this enclosure: its scope is the
    resolved binary64 contributions, exactly as for the reference calculation.
    """
    epsilon = Q(1, 2**53)
    n = max(1, operation_count)
    if n * epsilon >= Q(1, 16):
        raise RepairEvaluationError("Inventory exceeds the supported numerical error-bound size.")
    gamma = n * epsilon / (1 - n * epsilon)
    decimal_error = Q(5, 10**15)
    low_factor = (1 - gamma) / (1 + gamma) * (1 - epsilon) * (1 - decimal_error)
    high_factor = (1 + gamma) / (1 - gamma) * (1 + epsilon) * (1 + decimal_error)
    absolute = Q(1, 2**1074) * (1 + decimal_error)
    return (max(ZERO, (value - absolute) / high_factor),
            min(ONE, (value + absolute) / low_factor))


class _GroupMax:
    def __init__(self, values):
        self.values = dict(values)
        self.heap = [(-value, key) for key, value in self.values.items()]
        from heapq import heapify
        heapify(self.heap)

    def subtract(self, key, amount):
        self.values[key] -= amount
        heappush(self.heap, (-self.values[key], key))

    def maximum(self):
        while self.heap and -self.heap[0][0] != self.values[self.heap[0][1]]:
            heappop(self.heap)
        return -self.heap[0][0] if self.heap else ZERO


def bound_curve(order: Sequence[RepairFlow], operation_count: int):
    """Raw and conservatively enclosed bounds from CSV only, in O(N log N)."""
    entries = []
    groups = [defaultdict(Fraction) for _ in range(4)]
    sum_v = sum_u = sum_v_hi = sum_u_hi = ZERO
    for flow in order:
        ulo, uhi = share_enclosure(flow.u, operation_count)
        _, vhi = share_enclosure(flow.v, operation_count)
        # The computed maximum also bounds every off-peak value.
        vhi = min(vhi, uhi)
        entries.append((flow, ulo, uhi, vhi))
        for group, value in zip(groups, (flow.u, flow.u - flow.v, ulo, uhi - vhi)):
            group[flow.peak] += value
        sum_v += flow.v
        sum_u += flow.u
        sum_v_hi += vhi
        sum_u_hi += uhi
    maxima = [_GroupMax(group) for group in groups]
    suffix_u = [ZERO] * (len(order) + 1)
    suffix_lo = [ZERO] * (len(order) + 1)
    for index in range(len(order) - 1, -1, -1):
        suffix_u[index] = max(suffix_u[index + 1], entries[index][0].u)
        suffix_lo[index] = max(suffix_lo[index + 1], entries[index][1])
    for step in range(len(order) + 1):
        if step == len(order):
            yield {key: ZERO for key in ("L", "U", "L_base", "U_base", "L_safe", "U_safe", "L_base_safe", "U_base_safe")}
        else:
            yield {
                "L": maxima[0].maximum(),
                "U": min(ONE, sum_v + max(ZERO, maxima[1].maximum())),
                "L_base": suffix_u[step], "U_base": min(ONE, sum_u),
                "L_safe": maxima[2].maximum(),
                "U_safe": min(ONE, sum_v_hi + max(ZERO, maxima[3].maximum())),
                "L_base_safe": suffix_lo[step], "U_base_safe": min(ONE, sum_u_hi),
            }
        if step < len(order):
            flow, ulo, uhi, vhi = entries[step]
            for group, value in zip(maxima, (flow.u, flow.u - flow.v, ulo, uhi - vhi)):
                group.subtract(flow.peak, value)
            sum_v -= flow.v
            sum_u -= flow.u
            sum_v_hi -= vhi
            sum_u_hi -= uhi


def _write_csv(path: Path, rows: Sequence[dict], columns=None) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _priority_flows(dataset) -> list[RepairFlow]:
    result = []
    for row in dataset.rows:
        try:
            u, v = Q(row.raw.get("max_local_share", "")), Q(row.raw["outside_peak_context_max"])
        except (ValueError, ZeroDivisionError) as exc:
            raise RepairEvaluationError(f"Invalid finite share for flow {row.flow_id}.") from exc
        if not (ZERO <= v <= u <= ONE):
            raise RepairEvaluationError(f"Invalid share ordering for flow {row.flow_id}: require 0 <= v <= u <= 1.")
        if not 0 <= row.characterised_occurrence_count <= row.occurrence_count or row.peak_tie_count < 0:
            raise RepairEvaluationError(f"Invalid occurrence/tie counts for flow {row.flow_id}.")
        if u > 0 and (not all(row.peak_context_key) or row.peak_side not in ("+", "-")):
            raise RepairEvaluationError(f"Missing peak witness for flow {row.flow_id}.")
        result.append(RepairFlow(row.flow_id, row.flow_name, row.compartment, row.subcompartment,
                                 row.reference_unit, row.occurrence_count, row.characterised_occurrence_count,
                                 u, v, row.peak_context_key, row.peak_tie_count))
    return result


OUTPUT_NAMES = (
    "mapping_repair_curve.csv", "mapping_repair_order.csv", "mapping_repair_thresholds.csv",
    "mapping_repair_metadata.json", "mapping_repair_coverage.png", "mapping_repair_coverage.pdf",
    "mapping_repair_bounds.png", "mapping_repair_bounds.pdf",
)


def read_flow_ids(path: str) -> list[str]:
    source = Path(path)
    if source.suffix.lower() == ".csv":
        with source.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if "flow_id" not in (reader.fieldnames or []):
                raise RepairEvaluationError("The unresolved-flow CSV must contain a flow_id column.")
            return [row["flow_id"].strip() for row in reader if row.get("flow_id", "").strip()]
    return [line.strip() for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _jsonld_only(path: str, *, folder_allowed: bool = False):
    source = Path(path)
    if source.is_dir() and folder_allowed:
        return
    if source.suffix.lower() != ".zip":
        raise RepairEvaluationError("Mapping-repair evaluation requires openLCA JSON-LD ZIP input.")
    with ZipFile(source) as archive:
        names = archive.namelist()
        if any(Path(name).name.lower() in NATIVE_OPENLCA_MARKERS for name in names):
            raise RepairEvaluationError("Native database backups are not supported here; export a JSON-LD ZIP first.")
        if not any(name.lower().endswith((".json", ".jsonld")) for name in names):
            raise RepairEvaluationError("The input ZIP contains no JSON-LD objects.")


def _compatible_metadata(metadata: dict, config: RepairConfig) -> FlowPriorityConfig:
    if (metadata.get("file_type") != "lcia_flow_priority" or metadata.get("schema_version") != 4
            or metadata.get("algorithm_version") != 3
            or metadata.get("algorithm") != "lcia_context_exposure_flow_priority"):
        raise RepairEvaluationError(
            "This evaluator requires lci_reduce priority schema 4 / algorithm 3 metadata. "
            "Regenerate the sidecar using the Flow priority tab or lci_reduce priority; "
            "other engines and older cut-off policies cannot be assumed compatible."
        )
    context = metadata.get("context_schema", {})
    if context.get("active_context_tolerance") != 0 or context.get("tolerance_kind") != "share_ties_only":
        raise RepairEvaluationError("Priority metadata must preserve every strictly positive contribution.")
    if metadata.get("database_hash") != _hash_path(config.database):
        raise RepairEvaluationError("Source database hash does not match the priority metadata.")
    external = metadata.get("lcia_method_source") == "external"
    if external != bool(config.methods):
        raise RepairEvaluationError("Supply the external LCIA source exactly when the priority metadata requires it.")
    if metadata.get("lcia_source_hash") != (_hash_path(config.methods) if config.methods else ""):
        raise RepairEvaluationError("External LCIA source hash does not match the priority metadata.")
    if metadata.get("unit_policy") not in ("strict", "non_strict"):
        raise RepairEvaluationError("Unknown priority unit policy.")
    categories = metadata.get("selected_impact_categories")
    if not isinstance(categories, list) or not categories or any(not c.get("category_id") for c in categories):
        raise RepairEvaluationError("Priority metadata must identify the selected LCIA categories.")
    policy = metadata.get("cf_resolution_policy", {})
    if policy.get("mode") != "finite_cf_contexts" or policy.get("cf_ambiguity_policy") != "explicit_cf_context_variants":
        raise RepairEvaluationError("Unsupported CF-context policy.")
    limits = policy.get("context_limits", {})
    try:
        rows = int(limits["max_cf_contexts_per_process"])
        candidates = int(limits["max_candidate_set_size"])
        tolerance = float(context["tie_tolerance"])
        if rows <= 0 or candidates <= 0 or not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError()
    except (KeyError, TypeError, ValueError) as exc:
        raise RepairEvaluationError("Invalid or missing CF limits/tie tolerance in priority metadata.") from exc
    return FlowPriorityConfig(config.database, config.methods, config.output_dir, "all",
                             metadata["unit_policy"] == "strict", tolerance,
                             bool(metadata.get("allow_water_mass_volume_override", False)), rows, candidates)


def validate_priority_replay(dataset, audit, report: dict) -> None:
    """Shared compatibility check for contribution-based priority experiments."""
    metadata = dataset.metadata
    replay = {row["flow_id"]: row for row in audit.rows}
    supplied_ids = {row.flow_id for row in dataset.rows}
    if set(replay) != supplied_ids:
        report.setdefault("identity_diagnostics", {}).update(
            missing_priority_ids=sorted(set(replay) - supplied_ids),
            extra_priority_ids=sorted(supplied_ids - set(replay)))
        raise RepairEvaluationError("Priority flow population differs from the audited inventory; regenerate the priority file.")
    mismatches = []
    for record in dataset.rows:
        for key, value in replay[record.flow_id].items():
            if str(record.raw.get(key, "")).strip() != str(value).strip():
                mismatches.append({"flow_id": record.flow_id, "field": key,
                                   "stored": record.raw.get(key), "replayed": str(value)})
    report["priority_replay_mismatches"] = mismatches
    if mismatches:
        raise RepairEvaluationError("Priority values/witnesses differ from the source assessment. Regenerate the priority file.")
    for key in ("selected_methods", "selected_impact_categories", "unit_policy", "cf_resolution_policy",
                "allow_water_mass_volume_override", "n_elementary_occurrences_total", "n_processes_total",
                "n_flows_ranked", "lcia_method_source", "internal_lcia_methods_ignored"):
        if metadata.get(key) != audit.metadata.get(key):
            raise RepairEvaluationError(f"Priority metadata mismatch: {key}.")
    if audit.metadata.get("n_warning_records", 0) and any(
            w.get("object_type") == "input_archive" for w in audit.metadata.get("warnings", [])):
        raise RepairEvaluationError("Malformed input objects were skipped; a complete-population experiment cannot be certified.")


def group_bounds(flows: Sequence[RepairFlow], operation_count: int) -> dict:
    """Static grouped bounds using the established initial bound state only.

    The generator is never advanced through a repair step. This keeps the raw
    formulas and numerical enclosures identical across the two experiments.
    """
    return next(bound_curve(flows, operation_count))


def evaluate_mapping_repair(config: RepairConfig, *, progress: Callable[[str], None] | None = None,
                           cancelled: Callable[[], bool] | None = None) -> dict:
    """Run an experiment, writing only new analysis sidecars in output_dir.

    Settings are restored from priority metadata, not separately selected, so
    the experiment cannot accidentally change the assessment being evaluated.
    Failed/cancelled runs leave an explicit metadata record and never a success
    certificate. Existing outputs are not overwritten.
    """
    started = time.monotonic()
    output = Path(config.output_dir).resolve()
    protected = [Path(p).resolve() for p in (config.database, config.priority_csv, config.metadata_json, config.methods, config.flow_ids_file) if p]
    for path in protected:
        if path.is_dir() and (output == path or path in output.parents):
            raise RepairEvaluationError("Output must be outside the input LCIA folder.")
    if any((output / name).exists() or (output / name).resolve() in protected for name in OUTPUT_NAMES):
        raise RepairEvaluationError("Output files already exist or overlap an input. Choose a new output folder.")
    output.mkdir(parents=True, exist_ok=True)
    report = {"file_type": "mapping_repair_evaluation", "schema_version": 1,
              "software_version": __version__, "evaluator_version": 2,
              "status": "running", "created_at": datetime.now(timezone.utc).isoformat(),
              "interpretation": INTERPRETATION, "mode": config.mode,
              "inputs": {}, "outputs": {}, "validation": {}}

    def check(message=None):
        if cancelled and cancelled():
            raise RepairCancelled("Mapping-repair evaluation cancelled.")
        if message and progress:
            progress(message)

    try:
        check("Validating inputs and priority provenance...")
        thresholds = parse_thresholds(config.thresholds)
        if config.mode not in ("selected", "full_inventory"):
            raise RepairEvaluationError("Mode must be selected or full_inventory.")
        if config.mode == "full_inventory" and (config.flow_ids or config.flow_ids_file):
            raise RepairEvaluationError("Full-inventory mode cannot also specify a selected flow list.")
        _jsonld_only(config.database)
        if config.methods:
            _jsonld_only(config.methods, folder_allowed=True)
        for role, path in (("database", config.database), ("priority_csv", config.priority_csv),
                           ("priority_metadata", config.metadata_json), ("methods", config.methods),
                           ("unresolved_ids", config.flow_ids_file)):
            if path:
                report["inputs"][role] = {"path": str(Path(path).resolve()), "sha256": _hash_path(path)}
        dataset = load_priority_dataset(config.priority_csv, config.metadata_json)
        metadata = dataset.metadata
        audit_config = _compatible_metadata(metadata, config)
        supplied = _priority_flows(dataset)
        by_id = {flow.flow_id: flow for flow in supplied}
        requested_ids = list(config.flow_ids) + (read_flow_ids(config.flow_ids_file) if config.flow_ids_file else [])
        selected_ids = list(dict.fromkeys(str(fid).strip() for fid in requested_ids if str(fid).strip()))
        report["duplicate_selection_count"] = len(requested_ids) - len(selected_ids)
        report["requested_flow_ids"] = selected_ids
        if config.mode == "selected" and not selected_ids:
            raise RepairEvaluationError("Selected-flow mode requires an explicit non-empty list of source flow IDs.")
        state = {}

        def inventory(flows, units):
            unknown_csv = sorted(set(by_id) - {fid for fid, flow in flows.items() if flow.is_elementary})
            unknown_selection = sorted(fid for fid in selected_ids if fid not in flows or not flows[fid].is_elementary)
            report["identity_diagnostics"] = {"unknown_priority_ids": unknown_csv,
                                               "unknown_or_non_elementary_selection_ids": unknown_selection}
            if unknown_csv or unknown_selection:
                raise RepairEvaluationError("Unknown/non-elementary source flow IDs: " + ", ".join(unknown_csv + unknown_selection))
            # Keep unused definitions for separate reporting and explicit ID
            # selection. Occurrence counts are validated by the source replay.
            inventory_flows = dict(by_id)
            for fid, flow in flows.items():
                if flow.is_elementary and fid not in inventory_flows:
                    compartment, subcompartment = flow_compartment(flow)
                    inventory_flows[fid] = RepairFlow(fid, flow.name, compartment, subcompartment,
                                                    _flow_reference_unit(flow, units, ""), 0, 0, ZERO, ZERO, ("",) * 5)
            chosen = ([flow for flow in inventory_flows.values() if flow.occurrences > 0]
                      if config.mode == "full_inventory" else [inventory_flows[fid] for fid in selected_ids])
            state["unused_flow_ids"] = sorted(flow.flow_id for flow in inventory_flows.values() if flow.occurrences == 0)
            state["flows"] = chosen
            state["orders"] = repair_orders(chosen)
            state["reference"] = ReferenceCurves(state["orders"])
            report["initial_flow_ids"] = sorted(flow.flow_id for flow in chosen)
            report["inventory_elementary_flow_count"] = len(inventory_flows)

        def contexts(*args):
            seen = set()
            for index, (key, magnitudes) in enumerate(sparse_contexts(*args)):
                if index % 128 == 0:
                    check()
                if key in seen:
                    raise RepairEvaluationError("Duplicate LCIA context identity: " + repr(key))
                seen.add(key)
                state["reference"].add(key, magnitudes)

        audit = audit_flow_priority(
            audit_config, selected_category_ids=[c["category_id"] for c in metadata["selected_impact_categories"]],
            inventory_callback=inventory, context_callback=contexts,
            reject_duplicate_ids=True,
            progress_callback=lambda update: check(update.message),
        )
        check("Validating the replayed priority values and assessment settings...")
        validate_priority_replay(dataset, audit, report)
        report["assessment"] = audit.metadata
        report["engine_source_sha256"] = {
            name: _hash_path(str(Path(__file__).with_name(name)))
            for name in ("mapping_repair.py", "flow_priority.py", "archive_reader.py", "contribution.py", "sparse_cover.py", "lcia.py", "cf_resolution.py")
        }
        reference = state["reference"]
        report["population"] = {
            "initial_unresolved_count": len(state["flows"]),
            "repair_percentage_denominator": len(state["flows"]),
            "unused_flow_ids": state["unused_flow_ids"],
            "unused_flow_count": len(state["unused_flow_ids"]),
            "unused_flow_definition": "Source elementary-flow definitions with no process exchange occurrences; excluded from full-inventory repairs and percentages.",
            "uncharacterised_flow_ids": sorted(f.flow_id for f in state["flows"] if f.occurrences > 0 and f.characterised == 0),
            "partly_characterised_flow_ids": sorted(f.flow_id for f in state["flows"] if 0 < f.characterised < f.occurrences),
            "initial_elementary_occurrences": sum(f.occurrences for f in state["flows"]),
            "initial_characterised_occurrences": sum(f.characterised for f in state["flows"]),
            "characterisation_availability_definition": "An occurrence is characterised if it has matched CF evidence in at least one selected category, not necessarily every category.",
            "no_positive_context_flow_ids": sorted(f.flow_id for f in state["flows"] if f.flow_id not in reference.positive_flows),
            "singleton_context_flow_ids": sorted(reference.singleton_flows & set(report["initial_flow_ids"])),
            "active_context_count": reference.context_count,
            "definition": "All source elementary flows with occurrence_count > 0 in full_inventory mode, including uncharacterised and zero-share flows; explicit IDs in selected mode.",
            "max_share_tie_groups": [{"max_local_share": number(share), "flow_count": count}
                                     for share, count in sorted(Counter(f.u for f in state["flows"]).items(), reverse=True) if count > 1],
        }
        report["strategies"] = list(STRATEGIES)
        report["tie_breaking"] = "Unicode casefold(name, compartment, subcompartment, reference_unit), then source flow ID; no extra LCIA criteria."
        report["numerical_policy"] = {
            "reference": "Exact rational sums and ratios of the finite binary64 contributions resolved by the existing engine. Original context totals remain fixed.",
            "raw_bounds": "Exact rational arithmetic on stored decimal CSV shares; raw violations are retained.",
            "certification": "Independent forward-error enclosures: gamma_n=n*2^-53/(1-n*2^-53) for each positive sum, one binary64 division, absolute error 2^-1074, and relative .15g error <=5e-15. n is the total audited elementary occurrence count. No tolerance-based threshold passes.",
            "operation_count_bound": audit.metadata["n_elementary_occurrences_total"],
            "output": "25 significant decimal digits; threshold decisions use rational values before formatting.",
            "scope": "Resolved binary64 contribution values and evaluated contexts, not uncertainty in CFs or exact real-valued input products.",
            "contribution_cutoff": 0,
        }
        curve, orders, summaries = _build_results(state, thresholds, audit.metadata["n_elementary_occurrences_total"], report, check)
        check("Checking input hashes before writing results...")
        for item in report["inputs"].values():
            if _hash_path(item["path"]) != item["sha256"]:
                report["validation"]["inputs_preserved"] = False
                raise RepairEvaluationError("An input changed during evaluation: " + item["path"])
        report["validation"]["inputs_preserved"] = True
        _write_csv(output / OUTPUT_NAMES[0], curve)
        _write_csv(output / OUTPUT_NAMES[1], orders, ["strategy", "step", "flow_id", "flow_name", "compartment", "subcompartment", "reference_unit", "occurrence_count", "characterised_occurrence_count", "max_local_share"])
        _write_csv(output / OUTPUT_NAMES[2], summaries)
        report["outputs"] = {"curve_csv": str(output / OUTPUT_NAMES[0]), "order_csv": str(output / OUTPUT_NAMES[1]),
                             "thresholds_csv": str(output / OUTPUT_NAMES[2]), "metadata_json": str(output / OUTPUT_NAMES[3])}
        report["threshold_summary"] = summaries
        if config.plots:
            check("Rendering reference coverage and bound-width figures...")
            report["outputs"].update(_plot_results(output, curve))
        report["status"] = "complete" if reference.context_count else "no_active_contexts"
        check("Mapping-repair evaluation complete.")
    except Exception as exc:
        report["status"] = "cancelled" if isinstance(exc, RepairCancelled) else "failed"
        report["error"] = str(exc)
        raise
    finally:
        report["execution_seconds"] = time.monotonic() - started
        (output / OUTPUT_NAMES[3]).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return report


def _build_results(state, thresholds, operation_count, report, check):
    curve, order_rows, summaries = [], [], []
    raw_violations = []
    max_violation = ZERO
    endpoints = []
    for strategy, order in state["orders"].items():
        reference = state["reference"].trees[strategy].values()
        first = {threshold: {"reference": None, "compact": None, "baseline": None} for threshold in thresholds}
        previous = None
        endpoints.append((reference[0][0] if reference[0] else None, reference[-1][0] if reference[-1] else None))
        for step, bounds in enumerate(bound_curve(order, operation_count)):
            if step % 128 == 0:
                check(f"Computing {strategy}: repair step {step}/{len(order)}")
            item = reference[step]
            exposure = item[0] if item else None
            coverage = ONE - exposure if exposure is not None else None
            raw_valid = exposure is not None and bounds["L"] <= exposure <= bounds["U"] and bounds["L_base"] <= exposure <= bounds["U_base"]
            violation = max(ZERO, bounds["L"] - exposure, exposure - bounds["U"], bounds["L_base"] - exposure, exposure - bounds["U_base"]) if exposure is not None else ZERO
            if violation:
                raw_violations.append({"strategy": strategy, "step": step, "magnitude": number(violation)})
                max_violation = max(max_violation, violation)
            if exposure is not None:
                if not (bounds["L_safe"] <= exposure <= bounds["U_safe"] and bounds["L_base_safe"] <= exposure <= bounds["U_base_safe"]):
                    report["validation"]["conservative_bound_failure"] = {"strategy": strategy, "step": step, "reference": number(exposure), **{key: number(v) for key, v in bounds.items()}}
                    raise RepairEvaluationError("Conservative bound violation; no coverage certificate can be issued.")
                if previous is not None and coverage < previous:
                    raise RepairEvaluationError("Reference coverage decreased during restoration.")
                previous = coverage
                for threshold, achieved in first.items():
                    for name, value in (("reference", coverage), ("compact", ONE - bounds["U_safe"]), ("baseline", ONE - bounds["U_base_safe"])):
                        if achieved[name] is None and value >= threshold:
                            achieved[name] = step
            row = {
                "strategy": strategy, "repaired_count": step,
                "repaired_percent": number(Q(100 * step, len(order))) if order else "0",
                "remaining_count": len(order) - step,
                "reference_grouped_share": number(exposure), "reference_retained_coverage": number(coverage),
                "grouped_lower": number(bounds["L"]), "grouped_upper": number(bounds["U"]),
                "coverage_lower": number(ONE - bounds["U"]), "coverage_upper": number(ONE - bounds["L"]),
                "baseline_grouped_lower": number(bounds["L_base"]), "baseline_grouped_upper": number(bounds["U_base"]),
                "baseline_coverage_lower": number(ONE - bounds["U_base"]), "baseline_coverage_upper": number(ONE - bounds["L_base"]),
                "conservative_coverage_lower": number(ONE - bounds["U_safe"]), "conservative_coverage_upper": number(ONE - bounds["L_safe"]),
                "baseline_conservative_coverage_lower": number(ONE - bounds["U_base_safe"]), "baseline_conservative_coverage_upper": number(ONE - bounds["L_base_safe"]),
                "compact_interval_width": number(bounds["U"] - bounds["L"]), "baseline_interval_width": number(bounds["U_base"] - bounds["L_base"]),
                "raw_bounds_contain_reference": raw_valid if exposure is not None else "",
                "raw_bound_violation": number(violation), "conservative_bounds_valid": True if exposure is not None else "",
                "worst_context": json.dumps(item[1], ensure_ascii=False) if item else "",
            }
            for threshold in thresholds:
                label = number(threshold)
                row["reference_pass_" + label] = coverage >= threshold if coverage is not None else "unavailable"
                for name, low, high in (("compact", ONE - bounds["U_safe"], ONE - bounds["L_safe"]),
                                        ("baseline", ONE - bounds["U_base_safe"], ONE - bounds["L_base_safe"])):
                    row[name + "_decision_" + label] = ("unavailable" if coverage is None else "pass" if low >= threshold else "fail" if high < threshold else "inconclusive")
            curve.append(row)
        for rank, flow in enumerate(order, 1):
            order_rows.append({"strategy": strategy, "step": rank, "flow_id": flow.flow_id, "flow_name": flow.name,
                               "compartment": flow.compartment, "subcompartment": flow.subcompartment, "reference_unit": flow.unit,
                               "occurrence_count": flow.occurrences, "characterised_occurrence_count": flow.characterised, "max_local_share": number(flow.u)})
        for threshold, achieved in first.items():
            row = {"strategy": strategy, "threshold": number(threshold)}
            for name, count in achieved.items():
                row[name + "_repairs"] = count if count is not None else ""
                row[name + "_repair_percent"] = number(Q(100 * count, len(order))) if count is not None and order else "" if count is None else "0"
            row["compact_certification_extra_repairs"] = achieved["compact"] - achieved["reference"] if achieved["reference"] is not None and achieved["compact"] is not None else ""
            row["status"] = "evaluated" if state["reference"].context_count else "no_active_contexts"
            summaries.append(row)
    if len(set(endpoints)) != 1:
        raise RepairEvaluationError("Strategies have different initial/final reference coverage.")
    report["initial_reference_coverage"] = number(ONE - endpoints[0][0]) if endpoints[0][0] is not None else None
    report["final_reference_coverage"] = number(ONE - endpoints[0][1]) if endpoints[0][1] is not None else None
    report["validation"].update(priority_replay_matches=True,
                                reference_monotone=True, endpoints_equal=True,
                                conservative_bounds_valid=bool(state["reference"].context_count),
                                raw_bound_violation_count=len(raw_violations),
                                max_raw_bound_violation=number(max_violation), raw_bound_violations=raw_violations)
    return curve, order_rows, summaries


def _plot_results(output: Path, curve: Sequence[dict]) -> dict:
    # Figure/Agg objects avoid changing the global GUI matplotlib backend.
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    colors = {"alphabetical": "#56758A", "occurrence": "#C07934", "lcia_informed": "#227B63"}
    result = {}
    fig = Figure(figsize=(8, 4.8), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for strategy, style, width in zip(STRATEGIES, ("-", "--", ":"), (2.6, 2.1, 1.8)):
        rows = [row for row in curve if row["strategy"] == strategy]
        x = [float(row["repaired_percent"]) for row in rows]
        y = [float(row["reference_retained_coverage"]) if row["reference_retained_coverage"] else math.nan for row in rows]
        ax.step(x, y, where="post", label=STRATEGY_LABELS[strategy], color=colors[strategy], linewidth=width, linestyle=style)
    ax.set(xlabel="Initial unresolved source flows repaired (%)", ylabel="Reference minimum retained coverage",
           xlim=(0, 100), ylim=(0, 1.02), title="Simulated mapping repair — evaluated source LCIA contexts")
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    if not any(row["reference_retained_coverage"] for row in curve):
        ax.text(.5, .5, "No active LCIA contexts\nReference coverage is unavailable", transform=ax.transAxes, ha="center")
    for extension in ("png", "pdf"):
        path = output / ("mapping_repair_coverage." + extension)
        fig.savefig(path, dpi=240)
        result["coverage_" + extension] = str(path)
    fig = Figure(figsize=(10, 3.8), layout="constrained")
    FigureCanvasAgg(fig)
    widths = [float(row[key]) for row in curve for key in ("compact_interval_width", "baseline_interval_width")]
    limits = (min(0., min(widths) * 1.05), max(.05, max(widths) * 1.05))
    for ax, strategy in zip(fig.subplots(1, 3, sharey=True), STRATEGIES):
        rows = [row for row in curve if row["strategy"] == strategy]
        for key, label, style in (("compact_interval_width", "Peak + outside-peak", "-"),
                                  ("baseline_interval_width", "Maximum shares only", "--")):
            ax.step([float(r["repaired_percent"]) for r in rows], [float(r[key]) for r in rows],
                    where="post", label=label, linestyle=style, linewidth=1.6)
        ax.set(title=STRATEGY_LABELS[strategy], xlabel="Flows repaired (%)", ylabel="Raw coverage interval width", ylim=limits)
        ax.grid(alpha=.2)
        ax.legend(frameon=False, fontsize=8)
    for extension in ("png", "pdf"):
        path = output / ("mapping_repair_bounds." + extension)
        fig.savefig(path, dpi=240)
        result["bounds_" + extension] = str(path)
    return result
