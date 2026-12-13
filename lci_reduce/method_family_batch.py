"""Run the existing reducer once per detected LCIA method, with all its categories."""

from __future__ import annotations

import csv
import json
import math
import re
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .archive_reader import index_archive
from .errors import DataFormatError
from .lcia import collect_categories, resolve_lcia_archives
from .models import CreateConfig, CreateProgressUpdate
from .reduction_runner import ProgressCallback, create_lite_database


ALL_METHOD_FAMILIES = "all-families"
SELECTED_METHOD_FAMILIES = "selected-families"
_SUMMARY_FIELDS = [
    "method_id", "method_name", "n_lcia_categories_used", "tau", "status",
    "n_processes_total", "n_processes_error", "n_elementary_before",
    "n_elementary_after", "n_elementary_removed", "reduction_percent_elementary",
    "min_positive_coverage_global", "min_negative_coverage_global",
    "runtime_seconds_total", "output_zip", "run_summary_json", "error",
]


@dataclass
class MethodFamilyBatchResult:
    summary_csv: str
    summary_json: str
    summary: dict


def _discover_methods(config: CreateConfig, *, require_all_assigned: bool = True) -> tuple[list[dict], str]:
    database = index_archive(config.database, require_processes=True, require_flows=True)
    methods = (
        index_archive(config.methods, require_processes=False, require_flows=False)
        if config.methods else None
    )
    archives, source, _ = resolve_lcia_archives(database, methods)
    categories = collect_categories(archives)
    if not categories:
        raise DataFormatError("No LCIA categories available for all-families reduction.")
    unassigned = sorted(category.category_id for category in categories if not category.method_id)
    if unassigned and require_all_assigned:
        raise DataFormatError(
            "Cannot discover all method families: categories have no unambiguous method UUID: "
            + ", ".join(unassigned)
            + ". Supply methods with explicit category links; no categories were silently omitted."
        )
    groups: dict[str, list] = {}
    for category in categories:
        if category.method_id:
            groups.setdefault(category.method_id, []).append(category)
    detected = []
    for method_id, group in groups.items():
        names = sorted({category.method_name for category in group if category.method_name})
        detected.append({
            "method_id": method_id,
            "method_name": names[0] if names else method_id,
            "category_ids": sorted(category.category_id for category in group),
        })
    return sorted(detected, key=lambda item: (item["method_name"].casefold(), item["method_id"])), source


def create_method_family_batch(
    config: CreateConfig,
    *,
    method_ids: list[str] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> MethodFamilyBatchResult:
    """Independent runs from the original input; never reduce an earlier output again.

    A family is one resolved method UUID, including all its categories. Errors
    abort the batch and leave completed outputs plus an explicit partial summary.
    Per-process fail_fast behaviour is inherited unchanged from the main reducer.
    method_ids restricts the batch to explicit UUIDs; None runs all families.
    """
    if not math.isfinite(config.tau) or not 0 < config.tau <= 1:
        raise ValueError("Tau must be in (0, 1].")
    if method_ids is not None and (not method_ids or any(not item.strip() for item in method_ids)):
        raise DataFormatError("Select at least one method family; method UUIDs must not be empty.")
    output_dir = Path(config.output_dir).resolve()
    # Outputs inside a folder input would become inputs to subsequent family runs.
    for source in (config.database, config.methods):
        if source:
            input_path = Path(source).resolve()
            if input_path.is_dir() and (output_dir == input_path or input_path in output_dir.parents):
                raise DataFormatError("The batch output folder must be outside input folders.")
    batch_dir = output_dir / "method_families"
    summary_csv = output_dir / "method_family_reduction_summary.csv"
    summary_json = output_dir / "method_family_reduction_summary.json"
    for path in (batch_dir, summary_csv, summary_json):
        if path.exists():
            raise DataFormatError(f"Batch output already exists: {path}. Choose a new output folder.")

    started = time.monotonic()
    if progress_callback:
        progress_callback(CreateProgressUpdate(
            step="discover_methods", message="Discovering all method families and their categories...",
            current=0, total=1, tau=config.tau,
        ))
    methods, method_source = _discover_methods(config, require_all_assigned=method_ids is None)
    if method_ids is not None:
        requested = {item.strip() for item in method_ids}
        missing = requested - {method["method_id"] for method in methods}
        if missing:
            raise DataFormatError("Selected method UUIDs were not found in the LCIA source: " + ", ".join(sorted(missing)))
        methods = [method for method in methods if method["method_id"] in requested]
    batch_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, method in enumerate(methods, 1):
        label = re.sub(r"[^A-Za-z0-9_-]+", "_", method["method_name"]).strip("_")[:70] or "method"
        folder = batch_dir / f"{index:03d}_{label}"
        row = dict.fromkeys(_SUMMARY_FIELDS)
        row.update(method, n_lcia_categories_used=len(method["category_ids"]), tau=config.tau,
                   status="not_run", output_folder=str(folder), error="")
        rows.append(row)
    summary = {
        "mode": ALL_METHOD_FAMILIES if method_ids is None else SELECTED_METHOD_FAMILIES,
        "selected_method_ids": [method["method_id"] for method in methods],
        "status": "running",
        "config": asdict(config),
        "lcia_method_source": method_source,
        "family_definition": "One resolved LCIA method UUID with all its categories; no name-based merging.",
        "scope": (
            "Each output independently reduces the original database. Its tau certificate applies only "
            "to that method's selected categories, resolved CF/unit assumptions and per-process "
            "positive/negative coverage rows (including finite CF scenarios). It does not guarantee "
            "other methods or every product-system result. Processes reported with errors are not "
            "certified. The greedy selection is not globally optimal."
        ),
        "methods": rows,
    }

    def write_summary() -> None:
        summary["runtime_seconds_total"] = time.monotonic() - started
        with summary_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_SUMMARY_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")

    write_summary()
    for index, row in enumerate(rows, 1):
        family_started = time.monotonic()

        def report(update: CreateProgressUpdate) -> None:
            if progress_callback:
                progress_callback(replace(
                    update, message=f"Method family {index}/{len(rows)}: {row['method_name']} | {update.message}",
                ))

        row["status"] = "running"
        try:
            result = create_lite_database(
                replace(config, output_dir=row["output_folder"], method_selection=f"method:{row['method_id']}"),
                progress_callback=report,
            )
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                       runtime_seconds_total=time.monotonic() - family_started)
            run_summary = Path(row["output_folder"]) / "run_summary.json"
            if run_summary.exists():
                row["run_summary_json"] = str(run_summary)
            summary["status"] = "failed"
            write_summary()
            raise DataFormatError(
                f"Method family '{row['method_name']}' ({row['method_id']}) failed: {exc}. "
                f"Batch stopped. Completed outputs and partial summary: {summary_csv}"
            ) from exc
        for key in _SUMMARY_FIELDS:
            if key in result.summary:
                row[key] = result.summary[key]
        row.update(
            status="completed_with_process_errors" if result.summary["n_processes_error"] else "completed",
            reduction_percent_elementary=100 * result.summary["reduction_ratio_elementary"],
            output_zip=result.output_zip,
            run_summary_json=result.run_summary_json,
        )
        write_summary()
    summary["status"] = (
        "completed_with_process_errors"
        if any(row["status"] == "completed_with_process_errors" for row in rows) else "completed"
    )
    write_summary()
    return MethodFamilyBatchResult(str(summary_csv), str(summary_json), summary)


def create_all_method_families(
    config: CreateConfig,
    *,
    progress_callback: ProgressCallback | None = None,
) -> MethodFamilyBatchResult:
    return create_method_family_batch(config, progress_callback=progress_callback)
