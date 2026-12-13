"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Optional, Sequence

from .errors import LciReduceError
from .archive_reader import index_archive, inspect_archives
from .ambiguity_explorer import explore_ambiguities
from .flow_priority import create_flow_priority
from .reduction_runner import ProgressCallback, create_lite_database
from .method_family_batch import (
    ALL_METHOD_FAMILIES, SELECTED_METHOD_FAMILIES, MethodFamilyBatchResult,
    create_all_method_families, create_method_family_batch,
)
from .models import AmbiguityExploreConfig, CreateConfig, FlowPriorityConfig
from .priority_analyser import (
    PriorityRecord,
    build_priority_summary,
    load_priority_dataset,
    match_flow_ids,
    match_flow_names,
    parse_repeated_option_items,    
    SelectionMatchResult,
    write_ranked_csv,
    write_summary_json,
)
from .priority_glad import format_priority_glad_report, write_priority_glad_outputs

DEFAULT_PRIORITY_TOLERANCE = 1e-12
DEFAULT_AMBIGUITY_TOLERANCE = 1e-12
DEFAULT_REDUCTION_TOLERANCE = 1e-12


CLI_GUIDE_SECTIONS = [
    {
        "title": "1. Inspect Before You Run",
        "summary": (
            "Use `inspect` first. It tells you whether the database already contains LCIA methods, "
            "how many categories are available, and whether you need an external methods archive."
        ),
        "command": (
            "lci_reduce inspect \\\n"
            "  --database /path/to/original_database.zip \\\n"
            "  --methods /path/to/methods.zip"
        ),
        "notes": [
            "If the database already contains impact methods, you can leave `--methods` empty for later commands.",
            "The command is read-only. It does not create a lite database and does not modify the input archive.",
            "JSON output is printed to stdout so you can redirect it into a file if you want a record of the scan.",
        ],
    },
    {
        "title": "2. Create A Lite Database",
        "summary": (
            "Run deterministic signed tau-cover reduction. This is the command that writes the reduced JSON-LD ZIP "
            "plus a compact run summary and per-process debug log."
        ),
        "command": (
            "lci_reduce create \\\n"
            "  --database /path/to/original_database.zip \\\n"
            "  --methods /path/to/methods.zip \\\n"
            "  --output /path/to/out_dir \\\n"
            "  --tau 0.95 \\\n"
            "  --method-selection all \\\n"
            "  --uncharacterised-policy keep \\\n"
            "  --strict-units true"
        ),
        "notes": [
            "Use `--method-selection all` to include every detected LCIA category, or pass your existing selection string if you already use a narrower set.",
            "Use `--method-selection all-families` to discover all methods automatically and run each method with all its categories separately, with a combined reduction summary.",
            "Use `--method-selection selected-families:<uuid>,<uuid>` to run only the chosen methods separately, with the same combined summary.",
            "Strict units are on by default. If unit compatibility is ambiguous, the run should fail instead of guessing.",
            "Expected outputs are `reduced_database.zip`, `run_summary.json`, and `reduction_debug.ndjson`.",
        ],
    },
    {
        "title": "3. Generate LCIA Flow Priority Sidecars",
        "summary": (
            "This sidecar workflow ranks elementary flows by LCIA-criticality for transfer and mapping-repair work. "
            "It does not rewrite the database and does not create a lite ZIP."
        ),
        "command": (
            "lci_reduce priority \\\n"
            "  --database /path/to/original_database.zip \\\n"
            "  --methods /path/to/methods.zip \\\n"
            "  --output /path/to/out_dir \\\n"
            "  --method-selection all \\\n"
            "  --strict-units true"
        ),
        "notes": [
            "Expected outputs are `lcia_flow_priority.csv` and `lcia_flow_priority_metadata.json`.",
            "The CSV is a compact screening file: `max_local_share` is the largest share of one active LCIA context attributable to the source flow.",
            (
                f"`--tie-tolerance` controls share ties only; contributions are not thresholded; "
                f"the priority default is {DEFAULT_PRIORITY_TOLERANCE:g}."
            ),
            "Grouped flow exposure needs the documented compact bounds unless the full context-by-flow matrix is available.",
        ],
    },
    {
        "title": "4. Explore LCIA Ambiguities",
        "summary": (
            "Scan JSON-LD inputs and selected LCIA methods for ambiguity records without creating a reduced database. "
            "This is the dedicated workflow for critical ambiguity review."
        ),
        "command": (
            "lci_reduce explore-ambiguities \\\n"
            "  --database /path/to/original_database.zip \\\n"
            "  --methods /path/to/methods.zip \\\n"
            "  --output /path/to/out_dir \\\n"
            "  --method-selection all \\\n"
            "  --strict-units true"
        ),
        "notes": [
            "Expected outputs are `cf_ambiguities.csv` and `cf_ambiguities_metadata.json`.",
            "The explorer reuses the same CF resolution logic as reduction, but it does not write a lite database and it keeps scanning after unresolved ambiguity.",
            (
                f"`--tolerance` is an absolute characterised-magnitude cutoff used while constructing explicit CF contexts; "
                f"the ambiguity default is {DEFAULT_AMBIGUITY_TOLERANCE:g}."
            ),
            "Use it when you want to inspect whether ambiguity is real, duplicated, method-mixed, or only an artefact of incomplete metadata.",
        ],
    },
    {
        "title": "5. Analyse An Existing Priority File",
        "summary": (
            "Use the compact priority CSV directly. This analyser does not need the original database ZIP, "
            "does not need a failed mappings CSV, and does not rewrite anything."
        ),
        "command": (
            "lci_reduce analyse-priority \\\n"
            "  --priority-csv /path/to/lcia_flow_priority.csv \\\n"
            "  --metadata-json /path/to/lcia_flow_priority_metadata.json \\\n"
            "  --top-n 20 \\\n"
            "  --select-flow-id flow-1,flow-2 \\\n"
            "  --select-flow-name \"Sulfur dioxide\" \\\n"
            "  --select-flow-name \"Methane, fossil\" \\\n"
            "  --output-ranked-csv /path/to/ranked.csv \\\n"
            "  --output-summary-json /path/to/priority_analysis_summary.json"
        ),
        "notes": [
            "The analyser validates the exposure CSV schema before doing any ranking.",
            (
                "For grouped selected flows it reports a compact-screen bound only: "
                "the lower bound adds flows known to peak in the same stored context, and the upper bound "
                "uses outside-peak maxima plus the largest shared peak uplift."
            ),
            "If a flow name contains commas, prefer repeating `--select-flow-name` instead of packing several names into one comma-separated argument.",
        ],
    },
    {
        "title": "6. Start The Desktop GUI",
        "summary": (
            "Use the GUI when you want guided file picking, embedded method hints, interactive priority screening, "
            "or reduction-curve comparisons."
        ),
        "command": "lci_reduce-gui",
        "notes": [
            "The GUI uses the same backend as the CLI, so CLI and GUI results come from the same reduction logic.",
            "If the console script is not installed, `python -m lci_reduce gui` and `python main.py` remain available.",
        ],
    },
    {
        "title": "7. Alternate Entrypoints",
        "summary": "These forms are useful when you are running directly from a checkout without installing console scripts.",
        "command": (
            "python -m lci_reduce cli inspect --database /path/to/original_database.zip\n"
            "python -m lci_reduce gui\n"
            "python main.py cli analyse-priority --priority-csv /path/to/lcia_flow_priority.csv\n"
            "python main.py"
        ),
        "notes": [
            "`python -m lci_reduce` defaults to the GUI when you omit `cli` or `gui`.",
            "`python main.py cli ...` is equivalent to the installed `lci_reduce ...` command form.",
        ],
    },
]


def _bool_arg(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Expected true or false")


def _positive_int_arg(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return parsed


def _positive_float_arg(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a positive number") from exc
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("Expected a positive number")
    return parsed


def _stderr_progress(update: Any) -> None:
    process = ""
    if update.process_current is not None and update.process_total is not None:
        process = f" [{update.process_current}/{update.process_total}]"
    print(f"{update.message}{process}", file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lci_reduce",
        description=(
            "ZIP-only openLCA JSON-LD reduction and LCIA priority tooling. "
            "Use `inspect` before `create` or `priority`, and use `analyse-priority` "
            "to screen an already generated lcia_flow_priority.csv."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect database and optional methods inputs without writing outputs.",
    )
    inspect_parser.add_argument("--database", required=True)
    inspect_parser.add_argument("--methods")

    create_parser = subparsers.add_parser(
        "create",
        help="Create a lite JSON-LD database ZIP plus compact summary/debug artefacts.",
    )
    create_parser.add_argument("--database", required=True)
    create_parser.add_argument("--methods")
    create_parser.add_argument("--output", required=True)
    create_parser.add_argument("--tau", required=True, type=float)
    create_parser.add_argument(
        "--method-selection", required=True,
        help="all, family:<text>, method:<name or uuid>, category:<name or uuid>, all-families, or selected-families:<uuid>,<uuid> (separate runs).",
    )
    create_parser.add_argument(
        "--uncharacterised-policy",
        default="drop",
        choices=["keep", "drop", "fail"],
    )
    create_parser.add_argument("--strict-units", default=True, type=_bool_arg)
    create_parser.add_argument("--allow-water-mass-volume-override", default=False, type=_bool_arg)
    create_parser.add_argument("--tolerance", default=DEFAULT_REDUCTION_TOLERANCE, type=_positive_float_arg)
    create_parser.add_argument("--max-scenario-rows-per-process", default=300000, type=_positive_int_arg)
    create_parser.add_argument("--max-candidate-set-size", default=500, type=_positive_int_arg)
    create_parser.add_argument("--fail-fast", default=True, type=_bool_arg)

    priority_parser = subparsers.add_parser(
        "priority",
        help="Generate LCIA flow-priority sidecars without rewriting the database.",
    )
    priority_parser.add_argument("--database", required=True)
    priority_parser.add_argument("--methods")
    priority_parser.add_argument("--output", required=True)
    priority_parser.add_argument("--method-selection", required=True)
    priority_parser.add_argument("--strict-units", default=True, type=_bool_arg)
    priority_parser.add_argument("--allow-water-mass-volume-override", default=False, type=_bool_arg)
    priority_parser.add_argument(
        "--tie-tolerance", "--tolerance",
        dest="tolerance",
        default=DEFAULT_PRIORITY_TOLERANCE,
        type=_positive_float_arg,
        help=(
            "Dimensionless share tie tolerance only; no contribution cutoff (--tolerance is a legacy alias) "
            f"(default: {DEFAULT_PRIORITY_TOLERANCE:g})."
        ),
    )
    priority_parser.add_argument("--max-scenario-rows-per-process", default=300000, type=_positive_int_arg)
    priority_parser.add_argument("--max-candidate-set-size", default=500, type=_positive_int_arg)
    priority_parser.add_argument("--verbose", action="store_true", help="Print priority audit progress to stderr.")

    ambiguity_parser = subparsers.add_parser(
        "explore-ambiguities",
        help="Scan LCIA ambiguities from JSON-LD inputs without creating a reduced database.",
    )
    ambiguity_parser.add_argument("--database", required=True)
    ambiguity_parser.add_argument("--methods")
    ambiguity_parser.add_argument("--output", required=True)
    ambiguity_parser.add_argument("--method-selection", required=True)
    ambiguity_parser.add_argument("--strict-units", default=True, type=_bool_arg)
    ambiguity_parser.add_argument("--allow-water-mass-volume-override", default=False, type=_bool_arg)
    ambiguity_parser.add_argument(
        "--tolerance",
        default=DEFAULT_AMBIGUITY_TOLERANCE,
        type=_positive_float_arg,
        help=(
            "Absolute characterised-magnitude cutoff used while building explicit CF contexts "
            f"(default: {DEFAULT_AMBIGUITY_TOLERANCE:g})."
        ),
    )

    analyse_priority_parser = subparsers.add_parser(
        "analyse-priority",
        help="Analyse an existing lcia_flow_priority.csv without loading the original database.",
    )
    analyse_priority_parser.add_argument("--priority-csv", required=True)
    analyse_priority_parser.add_argument("--metadata-json")
    analyse_priority_parser.add_argument("--top-n", type=_positive_int_arg, default=20)
    analyse_priority_parser.add_argument("--select-flow-id", action="append")
    analyse_priority_parser.add_argument("--select-flow-name", action="append")
    analyse_priority_parser.add_argument("--output-summary-json")
    analyse_priority_parser.add_argument("--output-ranked-csv")

    match_priority_glad_parser = subparsers.add_parser(
        "match-priority-glad",
        help="Match an existing lcia_flow_priority.csv directly to bundled GLAD target flow lists.",
    )
    match_priority_glad_parser.add_argument("--priority-csv", required=True)
    match_priority_glad_parser.add_argument("--metadata-json")
    match_priority_glad_parser.add_argument("--output", required=True)

    repair_parser = subparsers.add_parser(
        "evaluate-repair", help="Evaluate simulated mapping repair against original LCIA contexts (read-only).")
    repair_parser.add_argument("--database", required=True)
    repair_parser.add_argument("--priority-csv", required=True)
    repair_parser.add_argument("--metadata-json", required=True)
    repair_parser.add_argument("--methods", help="Original external LCIA ZIP or folder, if required by metadata.")
    repair_parser.add_argument("--output", required=True)
    repair_parser.add_argument("--mode", required=True, choices=("selected", "full_inventory"),
                               help="full_inventory repairs all occurring elementary flows (occurrence_count > 0), including uncharacterised and zero-share flows; unused definitions are reported separately.")
    repair_parser.add_argument("--flow-id", action="append", default=[])
    repair_parser.add_argument("--flow-ids-file", help="One source ID per line, or CSV with a flow_id column.")
    repair_parser.add_argument("--thresholds", default="0.90,0.95,0.99", help="Comma-separated coverage fractions in (0,1].")
    repair_parser.add_argument("--no-plots", action="store_true")
    repair_parser.add_argument("--verbose", action="store_true")
    grouped_parser = subparsers.add_parser("evaluate-grouped-bounds", help="Compare Priority File bounds with reference shares for ten fixed bins.")
    grouped_parser.add_argument("--database", required=True)
    grouped_parser.add_argument("--priority-csv", required=True)
    grouped_parser.add_argument("--metadata-json", required=True)
    grouped_parser.add_argument("--methods", help="Original external LCIA ZIP/folder, only when required by priority metadata.")
    grouped_parser.add_argument("--output", required=True)
    grouped_parser.add_argument("--no-plots", action="store_true")
    grouped_parser.add_argument("--verbose", action="store_true")
    return parser


def inspect_command(database: str, methods: Optional[str]) -> dict:
    database_archive = index_archive(
        database,
        require_processes=True,
        require_flows=True,
        conversion_scope="inspect",
    )
    methods_archive = (
        index_archive(
            methods,
            require_processes=False,
            require_flows=False,
            conversion_scope="inspect",
        )
        if methods
        else None
    )
    result = inspect_archives(database_archive, methods_archive)
    input_parse_warnings = list(database_archive.extra.get("parse_warnings", []))
    if methods_archive is not None:
        input_parse_warnings.extend(methods_archive.extra.get("parse_warnings", []))
    return {
        "detected_processes": result.n_processes,
        "detected_flows": result.n_flows,
        "detected_elementary_flows": result.n_elementary_flows,
        "detected_lcia_methods": result.n_methods,
        "detected_lcia_categories": result.n_categories,
        "database_contains_impact_methods": result.database_contains_impact_methods,
        "database_lcia_methods": result.database_methods,
        "database_lcia_categories": result.database_categories,
        "database_methods_hint": (
            "Database already contains impact methods. You can leave --methods empty and use the database methods."
            if result.database_contains_impact_methods
            else "Database does not contain impact methods. Provide --methods to use external LCIA methods."
        ),
        "possible_method_family_names": result.family_names,
        "cf_mappings_buildable": result.cf_mappings_buildable,
        "categories_with_factors": result.categories_with_factors,
        "method_names": result.method_names,
        "lcia_categories": [row.__dict__ for row in result.lcia_categories],
        "empty_lcia_categories": [row.__dict__ for row in result.empty_lcia_categories],
        "n_input_parse_warnings": len(input_parse_warnings),
        "input_parse_warnings": input_parse_warnings,
    }


def create_command(
    database: str,
    methods: Optional[str],
    output: str,
    tau: float,
    method_selection: str,
    uncharacterised_policy: str,
    strict_units: bool,
    tolerance: float,
    allow_water_mass_volume_override: bool = False,
    max_scenario_rows_per_process: int = 300000,
    max_candidate_set_size: int = 1000,
    fail_fast: bool = True,
    *,
    progress_callback: Optional[ProgressCallback] = None,
):
    config = CreateConfig(
        database=database,
        methods=methods,
        output_dir=output,
        tau=tau,
        method_selection=method_selection,
        uncharacterised_policy=uncharacterised_policy,
        strict_units=strict_units,
        tolerance=tolerance,
        allow_water_mass_volume_override=allow_water_mass_volume_override,
        max_scenario_rows_per_process=max_scenario_rows_per_process,
        max_candidate_set_size=max_candidate_set_size,
        fail_fast=fail_fast,
    )
    if method_selection.strip() == ALL_METHOD_FAMILIES:
        return create_all_method_families(config, progress_callback=progress_callback)
    if method_selection.strip().startswith(SELECTED_METHOD_FAMILIES + ":"):
        return create_method_family_batch(
            config, method_ids=method_selection.strip().split(":", 1)[1].split(","),
            progress_callback=progress_callback,
        )
    return create_lite_database(config, progress_callback=progress_callback)


def priority_command(
    database: str,
    methods: Optional[str],
    output: str,
    method_selection: str,
    strict_units: bool,
    tolerance: float = DEFAULT_PRIORITY_TOLERANCE,
    allow_water_mass_volume_override: bool = False,
    max_scenario_rows_per_process: int = 300000,
    max_candidate_set_size: int = 1000,
    *,
    tie_tolerance: float | None = None,
    progress_callback: Optional[ProgressCallback] = None,
):
    config = FlowPriorityConfig(
        database=database,
        methods=methods,
        output_dir=output,
        method_selection=method_selection,
        strict_units=strict_units,
        tolerance=tolerance if tie_tolerance is None else tie_tolerance,
        allow_water_mass_volume_override=allow_water_mass_volume_override,
        max_scenario_rows_per_process=max_scenario_rows_per_process,
        max_candidate_set_size=max_candidate_set_size,
    )
    return create_flow_priority(config, progress_callback=progress_callback)


def explore_ambiguities_command(
    database: str,
    methods: Optional[str],
    output: str,
    method_selection: str,
    strict_units: bool,
    tolerance: float,
    allow_water_mass_volume_override: bool = False,
    max_processes: int = 100,
    *,
    progress_callback: Optional[ProgressCallback] = None,
):
    config = AmbiguityExploreConfig(
        database=database,
        methods=methods,
        output_dir=output,
        method_selection=method_selection,
        strict_units=strict_units,
        tolerance=tolerance,
        allow_water_mass_volume_override=allow_water_mass_volume_override,
        max_processes=max_processes,
    )
    return explore_ambiguities(config, progress_callback=progress_callback)


def analyse_priority_command(
    priority_csv: str,
    metadata_json: Optional[str] = None,
    top_n: int = 20,
    select_flow_id: Sequence[str] | None = None,
    select_flow_name: Sequence[str] | None = None,
    output_summary_json: Optional[str] = None,
    output_ranked_csv: Optional[str] = None,
) -> dict[str, Any]:
    dataset = load_priority_dataset(priority_csv, metadata_json)
    flow_id_items = parse_repeated_option_items(select_flow_id)
    flow_name_items = parse_repeated_option_items(select_flow_name)

    selection_match = None
    selected_rows = None
    if flow_id_items or flow_name_items:
        id_matches = match_flow_ids(dataset, flow_id_items)
        name_matches = match_flow_names(dataset, flow_name_items)
        selection_match = _combine_selection_results(id_matches, name_matches)
        selected_rows = selection_match.matched_rows

    summary = build_priority_summary(
        dataset,
        top_n=top_n,
        selected_rows=selected_rows,
        selection_match=selection_match,
    )

    if output_ranked_csv:
        write_ranked_csv(output_ranked_csv, dataset.rows)
    if output_summary_json:
        write_summary_json(output_summary_json, summary)
    return summary


def match_priority_glad_command(
    priority_csv: str,
    output: str,
    metadata_json: Optional[str] = None,
):
    return write_priority_glad_outputs(
        priority_csv=priority_csv,
        output_dir=output,
        metadata_json=metadata_json,
    )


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


def format_analyse_priority_report(summary: dict[str, Any]) -> str:
    overview = summary["overview"]
    lines = [
        "Priority File Analyser",
        f"Priority CSV: {summary['priority_csv']}",
        f"Metadata JSON: {summary.get('metadata_json') or '-'}",
        "Schema validation: ok | exposure schema",
        "",
        "Overview",
        f"  total flows: {overview['total_flows']}",
        f"  characterised flows: {overview['characterised_flows']}",
        f"  partly characterised flows: {overview['partly_characterised_flows']}",
        f"  uncharacterised flows: {overview['uncharacterised_flows']}",
        f"  exposed flows: {overview['exposed_flows']}",
        f"  max exposure: {_format_metric(overview['max_exposure'])}",
        f"  tied peak flows: {overview['tied_peak_flows']}",
    ]

    lines.extend(
        [
            "",
            f"Top {summary['top_n']} By Exposure",
        ]
    )
    for row in summary["top_by_exposure"]:
        lines.append(_format_ranked_row(row))

    lines.extend(
        [
            "",
            f"Top {summary['top_n']} By Outside-Peak Exposure",
        ]
    )
    for row in summary["top_by_outside_peak"]:
        lines.append(_format_ranked_row(row))

    selection_match = summary.get("selection_match")
    selected_analysis = summary.get("selected_flow_analysis")
    if selection_match is not None:
        lines.extend(
            [
                "",
                "Selected Flows",
                f"  matched flows: {selection_match['matched_count']}",
                f"  unmatched items: {len(selection_match['unmatched_items'])}",
                f"  ambiguous items: {len(selection_match['ambiguous_items'])}",
            ]
        )
        matched_flows = selection_match.get("matched_flows") or []
        for row in matched_flows:
            lines.append(
                "  "
                + _format_ranked_row({**row, "rank": row.get("rank", "")}, include_rank=False)
            )
        if selection_match["unmatched_items"]:
            lines.append("  unmatched: " + ", ".join(selection_match["unmatched_items"]))
        if selection_match["ambiguous_items"]:
            for item, candidates in selection_match["ambiguous_items"].items():
                lines.append(f"  ambiguous {item}: " + "; ".join(candidates))

    if selected_analysis is not None:
        lines.extend(
            [
                "",
                "Compact-Screen Group Exposure Bound",
                "  rule: lower bound adds shared stored peaks; upper bound adds outside-peak maxima plus largest shared peak uplift",
                f"  lower bound: {_format_metric(selected_analysis['lower_bound_exposure'])}",
                f"  upper bound: {_format_metric(selected_analysis['upper_bound_exposure'])}",
                f"  interval: {selected_analysis['interval']}",
            ]
        )
        for message in selected_analysis["interpretation"]:
            lines.append(f"  interpretation: {message}")
    return "\n".join(lines)


def _format_metric(value: Any) -> str:
    if value is None:
        return "-"
    return format(float(value), ".6g")


def _format_ranked_row(row: dict[str, Any], *, include_rank: bool = True) -> str:
    prefix = f"  {row['rank']:>2}. " if include_rank and row.get("rank") not in ("", None) else "  - "
    return (
        f"{prefix}{row['flow_id']} | {row['flow_name']} | "
        f"exposure={_format_metric(row['max_local_share'])} | "
        f"outside_peak={_format_metric(row['outside_peak_context_max'])} | "
        f"peak_ties={row['peak_tie_count']} | cf_status={row['cf_status']}"
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            result = inspect_command(args.database, args.methods)
            print(json.dumps(result, indent=2, ensure_ascii=True))
        elif args.command == "create":
            result = create_command(
                database=args.database,
                methods=args.methods,
                output=args.output,
                tau=args.tau,
                method_selection=args.method_selection,
                uncharacterised_policy=args.uncharacterised_policy,
                strict_units=args.strict_units,
                tolerance=args.tolerance,
                allow_water_mass_volume_override=args.allow_water_mass_volume_override,
                max_scenario_rows_per_process=args.max_scenario_rows_per_process,
                max_candidate_set_size=args.max_candidate_set_size,
                fail_fast=args.fail_fast,
            )
            if isinstance(result, MethodFamilyBatchResult):
                print(json.dumps({
                    "status": result.summary["status"],
                    "summary_csv": result.summary_csv,
                    "summary_json": result.summary_json,
                    "output_zips": [row["output_zip"] for row in result.summary["methods"] if row["output_zip"]],
                }, indent=2, ensure_ascii=True))
                return 0
            print(
                json.dumps(
                    {
                        "output_zip": result.output_zip,
                        "run_summary_json": result.run_summary_json,
                        "reduction_debug_ndjson": result.reduction_debug_ndjson,
                    },
                    indent=2,
                    ensure_ascii=True,
                )
            )
        elif args.command == "priority":
            result = priority_command(
                database=args.database,
                methods=args.methods,
                output=args.output,
                method_selection=args.method_selection,
                strict_units=args.strict_units,
                tolerance=args.tolerance,
                allow_water_mass_volume_override=args.allow_water_mass_volume_override,
                max_scenario_rows_per_process=args.max_scenario_rows_per_process,
                max_candidate_set_size=args.max_candidate_set_size,
                progress_callback=_stderr_progress if args.verbose else None,
            )
            print(
                json.dumps(
                    {
                        "flow_priority_csv": result.flow_priority_csv,
                        "flow_priority_metadata_json": result.flow_priority_metadata_json,
                    },
                    indent=2,
                    ensure_ascii=True,
                )
            )
        elif args.command == "explore-ambiguities":
            result = explore_ambiguities_command(
                database=args.database,
                methods=args.methods,
                output=args.output,
                method_selection=args.method_selection,
                strict_units=args.strict_units,
                tolerance=args.tolerance,
                allow_water_mass_volume_override=args.allow_water_mass_volume_override,
            )
            print(
                json.dumps(
                    {
                        "cf_ambiguities_csv": result.cf_ambiguities_csv,
                        "cf_ambiguity_metadata_json": result.cf_ambiguity_metadata_json,
                    },
                    indent=2,
                    ensure_ascii=True,
                )
            )
        elif args.command == "analyse-priority":
            summary = analyse_priority_command(
                priority_csv=args.priority_csv,
                metadata_json=args.metadata_json,
                top_n=args.top_n,
                select_flow_id=args.select_flow_id,
                select_flow_name=args.select_flow_name,
                output_summary_json=args.output_summary_json,
                output_ranked_csv=args.output_ranked_csv,
            )
            print(format_analyse_priority_report(summary))
        elif args.command == "evaluate-grouped-bounds":
            from .grouped_bound_evaluation import GroupedBoundConfig, evaluate_grouped_bounds
            result = evaluate_grouped_bounds(
                GroupedBoundConfig(args.database, args.priority_csv, args.metadata_json, args.output,
                                   args.methods, not args.no_plots),
                progress=(lambda message: print(message, file=sys.stderr, flush=True)) if args.verbose else None,
            )
            print(json.dumps({"status": result["status"], "outputs": result["outputs"], "validation": result["validation"]}, indent=2))
            if result["status"] == "validation_failed":
                return 1
        elif args.command == "evaluate-repair":
            from .mapping_repair import RepairConfig, evaluate_mapping_repair
            result = evaluate_mapping_repair(
                RepairConfig(database=args.database, priority_csv=args.priority_csv,
                             metadata_json=args.metadata_json, methods=args.methods, output_dir=args.output,
                             mode=args.mode, flow_ids=args.flow_id, flow_ids_file=args.flow_ids_file,
                             thresholds=args.thresholds.split(","), plots=not args.no_plots),
                progress=(lambda message: print(message, file=sys.stderr, flush=True)) if args.verbose else None,
            )
            print(json.dumps({"status": result["status"], "outputs": result["outputs"],
                              "threshold_summary": result["threshold_summary"]}, indent=2))
        elif args.command == "match-priority-glad":
            summary = match_priority_glad_command(
                priority_csv=args.priority_csv,
                metadata_json=args.metadata_json,
                output=args.output,
            )
            print(format_priority_glad_report(summary))
        return 0
    except LciReduceError as exc:
        parser.exit(1, f"{exc}\n")
    except Exception as exc:  # pragma: no cover - CLI guard
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
