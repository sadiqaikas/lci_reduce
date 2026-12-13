"""Empirical grouped-bound tightness over ten fixed Priority File share bins.

All bins share one read-only assessment. Reference maxima use original context
contributions; compact bounds use CSV evidence independently. No repair sequence
or tau-cover is executed.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction as Q
from pathlib import Path

from . import __version__
from .flow_priority import audit_flow_priority, _hash_path
from .mapping_repair import (
    RepairCancelled, RepairEvaluationError, _compatible_metadata, _jsonld_only,
    _priority_flows, _write_csv, group_bounds, number, sparse_contexts,
    validate_priority_replay,
)
from .priority_analyser import load_priority_dataset

BIN_LABELS = (
    "u = 0", "0 < u < 0.0001", "0.0001 ≤ u < 0.001", "0.001 ≤ u < 0.01",
    "0.01 ≤ u < 0.05", "0.05 ≤ u < 0.1", "0.1 ≤ u < 0.5",
    "0.5 ≤ u < 0.9", "0.9 ≤ u < 1", "u = 1",
)
EDGES = tuple(Q(value) for value in ("0.0001", "0.001", "0.01", "0.05", "0.1", "0.5", "0.9", "1"))
INTERPRETATION = (
    "Compare compact bounds with the reference maximum grouped share for ten predefined groups. "
    "Exact refers to the evaluated LCIA/CF contexts and resolved binary64 contributions. "
    "Group sizes differ; high-share and singleton groups can be tight by construction. "
    "Group maxima can occur in different contexts and are not additive impact shares."
)
OUTPUT_NAMES = (
    "grouped_bound_evaluation.csv", "grouped_bound_membership.csv", "grouped_bound_evaluation_metadata.json",
    "grouped_bound_intervals.png", "grouped_bound_intervals.pdf",
    "grouped_bound_widths.png", "grouped_bound_widths.pdf",
)


@dataclass
class GroupedBoundConfig:
    database: str
    priority_csv: str
    metadata_json: str
    output_dir: str
    methods: str | None = None
    plots: bool = True


def bin_index(share: Q) -> int:
    """Exact comparisons on stored CSV decimals; no tie or boundary tolerance."""
    if not 0 <= share <= 1:
        raise RepairEvaluationError("Priority share must be finite and within [0, 1].")
    if share == 0:
        return 0
    for index, edge in enumerate(EDGES, 1):
        if share < edge:
            return index
    return 9


class GroupedReference:
    """Ten independent maxima, updated together from each original context."""
    def __init__(self, flow_bins):
        self.flow_bins = flow_bins
        self.maxima = [Q(0)] * 10
        self.witnesses = [None] * 10
        self.context_count = 0

    def add(self, key, magnitudes):
        if any(value < 0 for value in magnitudes.values()):
            raise RepairEvaluationError("Context magnitudes must be non-negative.")
        total = sum(magnitudes.values(), Q(0))
        if total == 0:
            return
        self.context_count += 1
        totals = [Q(0)] * 10
        for flow_id, value in magnitudes.items():
            if flow_id not in self.flow_bins:
                raise RepairEvaluationError(f"Occurring characterised flow missing from the Priority File population: {flow_id}")
            totals[self.flow_bins[flow_id]] += value
        # All occurring flows partition the context. Denominators are never
        # recomputed from the individual bin population.
        if sum(totals, Q(0)) != total:
            raise RepairEvaluationError("Bin contributions do not partition the original context.")
        for index, value in enumerate(totals):
            share = value / total
            if share > self.maxima[index] or (share > 0 and share == self.maxima[index]
                                              and (self.witnesses[index] is None or key < self.witnesses[index])):
                self.maxima[index] = share
                self.witnesses[index] = key


def summarise_group(index, flows, reference, active_context_count, witness, operation_count):
    """Keep raw quantities and every ordering gap, including negative gaps."""
    bounds = group_bounds(flows, operation_count)
    lower_base, lower, upper, upper_base = (bounds[k] for k in ("L_base", "L", "U", "U_base"))
    compact_width, baseline_width = upper - lower, upper_base - lower_base
    gaps = None if reference is None else (lower - lower_base, reference - lower, upper - reference, upper_base - upper)
    ordered = all(gap >= 0 for gap in gaps) if gaps is not None else None
    enclosed = (bounds["L_safe"] <= reference <= bounds["U_safe"]
                and bounds["L_base_safe"] <= reference <= bounds["U_base_safe"]
                and lower_base <= lower and upper <= upper_base) if reference is not None else None
    if not active_context_count:
        status = "unavailable"
    elif not enclosed:
        status = "validation_failure"
    elif not flows:
        status = "empty"
    elif not ordered:
        status = "discrepancy_within_numerical_enclosure"
    else:
        status = "raw_ordering_holds"
    row = {
        "bin_id": index, "bin_label": BIN_LABELS[index], "flow_count": len(flows),
        "maximum_only_lower": number(lower_base), "priority_lower": number(lower),
        "exact_grouped_share": number(reference), "priority_upper": number(upper),
        "maximum_only_upper": number(upper_base),
        "raw_ordering_holds": ordered if ordered is not None else "",
        "numerical_enclosure_valid": enclosed if enclosed is not None else "", "status": status,
        "compact_interval_width": number(compact_width), "maximum_only_interval_width": number(baseline_width),
        "width_improvement": number(baseline_width - compact_width),
        "relative_width_improvement": number((baseline_width - compact_width) / baseline_width) if baseline_width > 0 else "",
        "lower_slack": number(reference - lower) if reference is not None else "",
        "upper_slack": number(upper - reference) if reference is not None else "",
        "sum_maximum_shares": number(sum((f.u for f in flows), Q(0))),
        "uncharacterised_flow_count": sum(f.characterised == 0 for f in flows),
        "characterised_flow_count": sum(f.characterised > 0 for f in flows),
        "safe_priority_lower": number(bounds["L_safe"]), "safe_priority_upper": number(bounds["U_safe"]),
        "safe_maximum_only_lower": number(bounds["L_base_safe"]), "safe_maximum_only_upper": number(bounds["U_base_safe"]),
        "max_ordering_violation": number(max([Q(0)] + [-gap for gap in gaps])) if gaps is not None else "",
        "reference_witness": json.dumps(witness, ensure_ascii=False) if witness else "",
    }
    for name, gap in zip(("gap_lower_dominance", "gap_reference_above_lower", "gap_reference_below_upper", "gap_upper_dominance"), gaps or (None,) * 4):
        row[name] = number(gap)
    return row


def evaluate_grouped_bounds(config: GroupedBoundConfig, *, progress=None, cancelled=None):
    started = time.monotonic()
    output = Path(config.output_dir).resolve()
    inputs = {role: str(Path(path).resolve()) for role, path in (
        ("database", config.database), ("priority_csv", config.priority_csv),
        ("priority_metadata", config.metadata_json), ("methods", config.methods)) if path}
    protected = [Path(path) for path in inputs.values()]
    if any(path.is_dir() and (path == output or path in output.parents) for path in protected):
        raise RepairEvaluationError("Output must be outside the input LCIA folder.")
    if any((output / name).exists() or (output / name).resolve() in protected for name in OUTPUT_NAMES):
        raise RepairEvaluationError("Output files already exist or overlap an input. Choose a new output folder.")
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "file_type": "grouped_bound_evaluation", "schema_version": 1, "evaluator_version": 1,
        "software_version": __version__, "status": "running", "inputs": {}, "outputs": {},
        "created_at": datetime.now(timezone.utc).isoformat(), "interpretation": INTERPRETATION,
        "identity_diagnostics": {}, "validation": {},
    }

    def check(message=None):
        if cancelled and cancelled():
            raise RepairCancelled("Grouped bound evaluation cancelled.")
        if message and progress:
            progress(message)

    try:
        check("Validating the Priority File and assessment inputs...")
        _jsonld_only(config.database)
        if config.methods:
            _jsonld_only(config.methods, folder_allowed=True)
        report["inputs"] = {role: {"path": path, "sha256": _hash_path(path)} for role, path in inputs.items()}
        dataset = load_priority_dataset(config.priority_csv, config.metadata_json)
        audit_config = _compatible_metadata(dataset.metadata, config)
        supplied = _priority_flows(dataset)
        eligible = [flow for flow in supplied if flow.occurrences > 0]
        groups = [[] for _ in BIN_LABELS]
        flow_bins = {}
        for flow in eligible:
            index = bin_index(flow.u)
            groups[index].append(flow)
            flow_bins[flow.flow_id] = index
        reference = GroupedReference(flow_bins)

        def inventory(flows, units):
            elementary_ids = {fid for fid, flow in flows.items() if flow.is_elementary}
            unknown = sorted({flow.flow_id for flow in supplied} - elementary_ids)
            report["identity_diagnostics"]["unknown_priority_ids"] = unknown
            if unknown:
                raise RepairEvaluationError("Unknown/non-elementary source flow IDs: " + ", ".join(unknown))
            report["population"] = {
                "definition": "All occurring source elementary flows (occurrence_count > 0), including uncharacterised and zero-share flows.",
                "eligible_flow_count": len(eligible), "inventory_elementary_definition_count": len(elementary_ids),
                # Validated as genuinely unused by the full priority replay.
                "unused_flow_ids": sorted(elementary_ids - set(flow_bins)),
                "unused_flow_count": len(elementary_ids - set(flow_bins)),
            }

        last_update = [0.0]
        def contexts(*args):
            seen = set()
            for index, (key, magnitudes) in enumerate(sparse_contexts(*args)):
                if index % 128 == 0:
                    now = time.monotonic()
                    if now - last_update[0] >= .2:
                        check(f"Evaluating {args[3]}: {reference.context_count} active contexts processed across all bins...")
                        last_update[0] = now
                    else:
                        check()
                if key in seen:
                    raise RepairEvaluationError("Duplicate LCIA context identity: " + repr(key))
                seen.add(key)
                reference.add(key, magnitudes)

        audit = audit_flow_priority(
            audit_config, selected_category_ids=[c["category_id"] for c in dataset.metadata["selected_impact_categories"]],
            inventory_callback=inventory, context_callback=contexts, reject_duplicate_ids=True,
            progress_callback=lambda update: check(update.message),
        )
        check("Checking replayed priority values, contexts and population...")
        validate_priority_replay(dataset, audit, report)
        report["assessment"] = audit.metadata
        report["active_context_count"] = reference.context_count
        report["bins"] = [{"bin_id": i, "label": label} for i, label in enumerate(BIN_LABELS)]
        report["binning_rule"] = "Exact rational comparison of stored CSV decimal u; no tolerance, no clipping, one bin per occurring flow."
        report["quantity_definitions"] = {
            "maximum_only_lower": "max_{f in G} u_f",
            "priority_lower": "max_p sum_{f in G, p_f=p} u_f",
            "exact_grouped_share": "max_q (sum_{f in G} B[q,f] / sum_all_f B[q,f]); original full context denominator",
            "priority_upper": "min(1, sum_{f in G} v_f + max(0, max_p sum_{f in G, p_f=p}(u_f-v_f)))",
            "maximum_only_upper": "min(1, sum_{f in G} u_f)",
            "expected_ordering": "maximum_only_lower <= priority_lower <= exact_grouped_share <= priority_upper <= maximum_only_upper",
            "empty_groups": "Zero bounds; zero reference when active contexts exist, otherwise reference unavailable.",
            "scale": "Dimensionless shares; sign-split magnitudes, not net LCIA scores.",
        }
        report["numerical_policy"] = {
            "reference": "Exact rational aggregation of resolved binary64 contributions, with full original context denominators; maximum over evaluated contexts only.",
            "raw_bounds": "Rational arithmetic on stored decimal CSV u and v, independently of reference contributions.",
            "enclosures": "Shared with mapping repair: gamma_n=n*2^-53/(1-n*2^-53), binary64 division, absolute subnormal allowance 2^-1074 and .15g relative allowance 5e-15; n=max(1,total audited elementary occurrences). Require n*2^-53 < 1/16.",
            "activity_cutoff": 0, "bin_boundary_tolerance": 0, "ordering_comparison_tolerance": 0,
            "output_significant_digits": 25,
            "witness_ties": "Exact rational equality, then lexicographically smallest (process ID, method ID, category ID, CF-context ID, sign); no witness for zero exposure.",
            "scope": "Enclosures address arithmetic over resolved contributions, not CF uncertainty or effects of CF-context compression/deduplication.",
        }
        report["engine_source_sha256"] = {name: _hash_path(str(Path(__file__).with_name(name))) for name in (
            "grouped_bound_evaluation.py", "mapping_repair.py", "flow_priority.py", "archive_reader.py",
            "contribution.py", "sparse_cover.py", "lcia.py", "cf_resolution.py")}
        rows = []
        for index, flows in enumerate(groups):
            check(f"Comparing bounds for bin {index + 1}/10: {BIN_LABELS[index]}")
            rows.append(summarise_group(index, flows, reference.maxima[index] if reference.context_count else None,
                                        reference.context_count, reference.witnesses[index], audit.metadata["n_elementary_occurrences_total"]))
        report["results"] = rows
        report["validation"] = {
            "priority_replay_matches": True, "population_partition_valid": sum(len(group) for group in groups) == len(eligible),
            "raw_ordering_failure_bins": [r["bin_id"] for r in rows if r["raw_ordering_holds"] is False],
            "numerical_enclosure_failure_bins": [r["bin_id"] for r in rows if r["numerical_enclosure_valid"] is False],
        }
        check("Checking input preservation before writing numerical results...")
        for item in report["inputs"].values():
            if _hash_path(item["path"]) != item["sha256"]:
                report["validation"]["inputs_preserved"] = False
                raise RepairEvaluationError("An input changed during evaluation: " + item["path"])
        report["validation"]["inputs_preserved"] = True
        memberships = [
            {"bin_id": flow_bins[f.flow_id], "bin_label": BIN_LABELS[flow_bins[f.flow_id]],
             "flow_id": f.flow_id, "flow_name": f.name, "max_local_share": number(f.u),
             "occurrence_count": f.occurrences, "characterised_occurrence_count": f.characterised}
            for f in sorted(eligible, key=lambda f: (flow_bins[f.flow_id], f.flow_id))]
        _write_csv(output / OUTPUT_NAMES[0], rows)
        _write_csv(output / OUTPUT_NAMES[1], memberships, ["bin_id", "bin_label", "flow_id", "flow_name", "max_local_share", "occurrence_count", "characterised_occurrence_count"])
        report["outputs"] = {"evaluation_csv": str(output / OUTPUT_NAMES[0]), "membership_csv": str(output / OUTPUT_NAMES[1]),
                             "metadata_json": str(output / OUTPUT_NAMES[2])}
        if config.plots:
            check("Rendering grouped intervals and width comparisons...")
            report["outputs"].update(plot_grouped_bounds(output, rows))
        report["status"] = ("validation_failed" if report["validation"]["numerical_enclosure_failure_bins"] else
                            "no_active_contexts" if not reference.context_count else "complete")
        check("Grouped bound evaluation finished: " + report["status"])
    except Exception as exc:
        report["status"] = "cancelled" if isinstance(exc, RepairCancelled) else "failed"
        report["error"] = str(exc)
        raise
    finally:
        report["execution_seconds"] = time.monotonic() - started
        (output / OUTPUT_NAMES[2]).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return report


def plot_grouped_bounds(output, rows):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Patch
    result = {}
    labels = [f"{r['bin_label']}   (n={r['flow_count']})" for r in rows]
    figure = Figure(figsize=(10, 6.5), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    visible = []
    for index, row in enumerate(rows):
        if row["status"] in ("empty", "unavailable"):
            ax.text(.02, index, row["status"], va="center", color="#777777")
            continue
        vals = [float(row[k]) for k in ("maximum_only_lower", "priority_lower", "exact_grouped_share", "priority_upper", "maximum_only_upper")]
        visible.extend(vals)
        ax.plot([vals[0], vals[4]], [index, index], color="#BCC6CD", linewidth=8, solid_capstyle="butt")
        ax.plot([vals[1], vals[3]], [index, index], color="#246B84", linewidth=3, marker="|", markersize=12)
        ax.plot(vals[2], index, marker="D", color="#A73C32", markersize=5)
        if row["raw_ordering_holds"] is False:
            ax.text(1.01, index, "!", transform=ax.get_yaxis_transform(), color="#A73C32", va="center")
    ax.plot([], [], color="#BCC6CD", linewidth=8, label="Maximum-only interval")
    ax.plot([], [], color="#246B84", linewidth=3, label="Priority File interval")
    ax.plot([], [], "D", color="#A73C32", label="Reference maximum grouped share")
    if any(row["raw_ordering_holds"] is False for row in rows):
        ax.plot([], [], linestyle="none", marker="$!$", color="#A73C32", label="Raw ordering discrepancy (see CSV diagnostics)")
    ax.set(yticks=range(10), yticklabels=labels, xlabel="Maximum grouped local LCIA share",
           title="Grouped bound tightness — evaluated LCIA/CF contexts",
           xlim=(min(-.02, min(visible, default=0) - .02), max(1.02, max(visible, default=1) + .02)))
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=1, frameon=False, fontsize=9)
    for extension in ("png", "pdf"):
        path = output / ("grouped_bound_intervals." + extension)
        figure.savefig(path, dpi=240)
        result["intervals_" + extension] = str(path)
    figure = Figure(figsize=(10, 6.5), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    for index, row in enumerate(rows):
        if row["status"] in ("empty", "unavailable"):
            ax.text(.02, index, row["status"], va="center", color="#777777")
            continue
        ax.barh(index - .17, float(row["maximum_only_interval_width"]), height=.3, color="#BCC6CD")
        ax.barh(index + .17, float(row["compact_interval_width"]), height=.3, color="#246B84")
    ax.set(yticks=range(10), yticklabels=labels, xlabel="Raw interval width",
           title="Interval widths by group — unequal group sizes")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    ax.legend(handles=[Patch(facecolor="#BCC6CD", label="Maximum-only width"),
                       Patch(facecolor="#246B84", label="Priority File width")],
              loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False, ncol=2)
    for extension in ("png", "pdf"):
        path = output / ("grouped_bound_widths." + extension)
        figure.savefig(path, dpi=240)
        result["widths_" + extension] = str(path)
    return result
