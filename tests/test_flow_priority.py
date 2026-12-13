from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import pytest

from lci_reduce.cli import priority_command


PRIORITY_COLUMNS = [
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


def _write_archive(path: Path, files: dict[str, dict]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for rel_path, data in files.items():
            archive.writestr(rel_path, json.dumps(data))
    return path


def _flow(flow_id: str, name: str, category_path: str = "air/urban air") -> dict:
    return {
        "@id": flow_id,
        "@type": "Flow",
        "name": name,
        "flowType": "ELEMENTARY_FLOW",
        "categoryPath": category_path,
    }


def _product_flow() -> dict:
    return {
        "@id": "flow-product",
        "@type": "Flow",
        "name": "Product",
        "flowType": "PRODUCT_FLOW",
        "categoryPath": "products",
    }


def _impact_method() -> dict:
    return {
        "@id": "method-1",
        "@type": "ImpactMethod",
        "name": "Priority Method",
    }


def _impact_category(category_id: str, name: str, factors: list[dict]) -> dict:
    return {
        "@id": category_id,
        "@type": "ImpactCategory",
        "name": name,
        "impactMethod": {"@id": "method-1", "name": "Priority Method"},
        "referenceUnitName": "kg",
        "impactFactors": factors,
    }


def _factor(flow_id: str, name: str, value: float) -> dict:
    return {
        "flow": {"@id": flow_id, "name": name},
        "value": value,
        "unitName": "kg",
    }


def _exchange(exchange_id: str, flow_id: str, name: str, amount: float) -> dict:
    return {
        "@id": exchange_id,
        "amount": amount,
        "flow": {"@id": flow_id, "name": name},
        "unit": {"name": "kg"},
    }


def _product_exchange() -> dict:
    return {
        "@id": "product",
        "amount": 1.0,
        "flow": {"@id": "flow-product", "name": "Product"},
        "unit": {"name": "kg"},
        "quantitativeReference": True,
    }


def make_priority_database_zip(base: Path) -> Path:
    return _write_archive(
        base / "priority_db.zip",
        {
            "processes/process-1.json": {
                "@id": "process-1",
                "@type": "Process",
                "name": "Priority Process",
                "exchanges": [
                    _product_exchange(),
                    _exchange("shared-1", "flow-shared", "Shared flow", 3.0),
                    _exchange("shared-2", "flow-shared", "Shared flow", 7.0),
                    _exchange("other-1", "flow-other", "Other flow", 10.0),
                    _exchange("zero-1", "flow-zero", "Zero flow", 4.0),
                    _exchange("unmapped-1", "flow-unmapped", "Unmapped flow", 2.0),
                ],
            },
            "processes/process-2.json": {
                "@id": "process-2",
                "@type": "Process",
                "name": "Negative Process",
                "exchanges": [
                    _product_exchange(),
                    _exchange("shared-neg", "flow-shared", "Shared flow", -4.0),
                ],
            },
            "flows/flow-product.json": _product_flow(),
            "flows/flow-shared.json": _flow("flow-shared", "Shared flow"),
            "flows/flow-other.json": _flow("flow-other", "Other flow"),
            "flows/flow-zero.json": _flow("flow-zero", "Zero flow"),
            "flows/flow-unmapped.json": _flow("flow-unmapped", "Unmapped flow", "water/river"),
            "lcia_methods/method-1.json": _impact_method(),
            "lcia_categories/category-1.json": _impact_category(
                "category-1",
                "Climate",
                [
                    _factor("flow-shared", "Shared flow", 1.0),
                    _factor("flow-other", "Other flow", 1.0),
                    _factor("flow-zero", "Zero flow", 0.0),
                ],
            ),
            "lcia_categories/category-2.json": _impact_category(
                "category-2",
                "Climate duplicate",
                [
                    _factor("flow-shared", "Shared flow", 1.0),
                    _factor("flow-other", "Other flow", 1.0),
                    _factor("flow-zero", "Zero flow", 0.0),
                ],
            ),
        },
    )


def make_summed_occurrences_database_zip(base: Path) -> Path:
    return _write_archive(
        base / "priority_sum_db.zip",
        {
            "processes/process-1.json": {
                "@id": "process-1",
                "@type": "Process",
                "name": "Summed Occurrence Process",
                "exchanges": [
                    _product_exchange(),
                    _exchange("shared-1", "flow-shared", "Shared flow", 3.0),
                    _exchange("shared-2", "flow-shared", "Shared flow", 7.0),
                    _exchange("other-1", "flow-other", "Other flow", 10.0),
                ],
            },
            "flows/flow-product.json": _product_flow(),
            "flows/flow-shared.json": _flow("flow-shared", "Shared flow"),
            "flows/flow-other.json": _flow("flow-other", "Other flow"),
            "lcia_methods/method-1.json": _impact_method(),
            "lcia_categories/category-1.json": _impact_category(
                "category-1",
                "Climate",
                [
                    _factor("flow-shared", "Shared flow", 1.0),
                    _factor("flow-other", "Other flow", 1.0),
                ],
            ),
        },
    )


def _run_priority(db_zip: Path, output_dir: Path):
    return priority_command(
        database=str(db_zip),
        methods=None,
        output=str(output_dir),
        method_selection="all",
        strict_units=True,
        tolerance=1e-12,
    )


def _read_priority_rows(csv_path: str | Path) -> dict[str, dict[str, str]]:
    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == PRIORITY_COLUMNS
        return {row["flow_id"]: row for row in reader}


def test_priority_csv_uses_exposure_schema_and_no_tau_metrics(tmp_path: Path) -> None:
    result = _run_priority(make_priority_database_zip(tmp_path), tmp_path / "priority")

    with Path(result.flow_priority_csv).open("r", encoding="utf-8", newline="") as handle:
        fieldnames = list(csv.DictReader(handle).fieldnames or [])

    assert fieldnames == PRIORITY_COLUMNS


def test_b_qf_sums_all_occurrences_of_source_flow_in_context(tmp_path: Path) -> None:
    result = _run_priority(make_summed_occurrences_database_zip(tmp_path), tmp_path / "priority")
    rows = _read_priority_rows(result.flow_priority_csv)

    shared = rows["flow-shared"]
    other = rows["flow-other"]
    assert shared["occurrence_count"] == "2"
    assert shared["characterised_occurrence_count"] == "2"
    assert float(shared["max_local_share"]) == pytest.approx(0.5)
    assert other["occurrence_count"] == "1"
    assert float(other["max_local_share"]) == pytest.approx(0.5)


def test_negative_peak_witness_uses_sign_split_context(tmp_path: Path) -> None:
    result = _run_priority(make_priority_database_zip(tmp_path), tmp_path / "priority")
    rows = _read_priority_rows(result.flow_priority_csv)

    shared = rows["flow-shared"]
    assert float(shared["max_local_share"]) == pytest.approx(1.0)
    assert shared["peak_process_name"] == "Negative Process"
    assert shared["peak_method_name"] == "Priority Method"
    assert shared["peak_category_name"] == "Climate"
    assert shared["peak_side"] == "-"


def test_peak_tie_count_records_tied_lcia_contexts(tmp_path: Path) -> None:
    result = _run_priority(make_priority_database_zip(tmp_path), tmp_path / "priority")
    rows = _read_priority_rows(result.flow_priority_csv)

    other = rows["flow-other"]
    assert other["peak_tie_count"] == "2"
    assert float(other["outside_peak_context_max"]) == pytest.approx(0.5)


def test_uncharacterised_flows_are_counted_but_not_exposed(tmp_path: Path) -> None:
    result = _run_priority(make_priority_database_zip(tmp_path), tmp_path / "priority")
    rows = _read_priority_rows(result.flow_priority_csv)

    unmapped = rows["flow-unmapped"]
    assert unmapped["occurrence_count"] == "1"
    assert unmapped["characterised_occurrence_count"] == "0"
    assert unmapped["max_local_share"] == "0"
    assert unmapped["peak_process_id"] == ""
    assert unmapped["outside_peak_context_max"] == "0"


def test_zero_characterised_contributions_can_leave_peak_context_empty(tmp_path: Path) -> None:
    result = _run_priority(make_priority_database_zip(tmp_path), tmp_path / "priority")
    rows = _read_priority_rows(result.flow_priority_csv)

    zero = rows["flow-zero"]
    assert zero["characterised_occurrence_count"] == "1"
    assert zero["max_local_share"] == "0"
    assert zero["peak_process_id"] == ""
    assert zero["peak_cf_context_id"] == ""
    assert zero["peak_tie_count"] == "0"
    assert zero["outside_peak_context_max"] == "0"


def test_priority_metadata_defines_context_exposure_math(tmp_path: Path) -> None:
    result = _run_priority(make_priority_database_zip(tmp_path), tmp_path / "priority")
    metadata = json.loads(Path(result.flow_priority_metadata_json).read_text(encoding="utf-8"))

    assert metadata["algorithm"] == "lcia_context_exposure_flow_priority"
    assert metadata["schema_version"] == 4
    assert metadata["cf_resolution_policy"]["mode"] == "finite_cf_contexts"
    assert metadata["metric_definitions"]["B_qf"].startswith(
        "Sum of characterised non-negative sign-split contributions"
    )
    assert "does not run tau-cover greedy selection" in metadata["context_schema"]["cf_context_policy"]
    assert metadata["context_schema"]["cf_context_kind_values"] == ["exact", "finite_cf", "regional_cf"]
    assert metadata["context_schema"]["active_context_rule"].startswith("A context q is active only when")


@pytest.mark.parametrize("backend", ["legacy", "flowkit"])
@pytest.mark.parametrize("scale,other_ratio", [(1e-20, 1.0), (-1e-20, 1.0), (1e20, 1.0), (1.0, 1e-16)])
def test_priority_keeps_small_contributions_and_shares(tmp_path: Path, backend: str, scale: float, other_ratio: float) -> None:
    source = make_summed_occurrences_database_zip(tmp_path)
    with zipfile.ZipFile(source) as archive:
        objects = {name: json.loads(archive.read(name)) for name in archive.namelist()}
    for exchange in objects["processes/process-1.json"]["exchanges"]:
        flow_id = exchange["flow"]["@id"]
        if flow_id in {"flow-shared", "flow-other"}:
            exchange["amount"] *= scale * (other_ratio if flow_id == "flow-other" else 1.0)
    source = _write_archive(tmp_path / "scaled.zip", objects)
    original_bytes = source.read_bytes()
    if backend == "legacy":
        result = priority_command(str(source), None, str(tmp_path / "out"), "all", True, tie_tolerance=0.1)
        csv_path = result.flow_priority_csv
        assert result.metadata["context_schema"]["active_context_tolerance"] == 0.0
        assert result.metadata["context_schema"]["tie_tolerance"] == 0.1
    else:
        from lca_flowkit.priority import create_priority_file
        result = create_priority_file(str(source), output_dir=str(tmp_path / "out"), tie_tolerance=0.1)
        csv_path = result.priority_csv
    rows = _read_priority_rows(csv_path)
    assert float(rows["flow-shared"]["max_local_share"]) == pytest.approx(1 / (1 + other_ratio), abs=0.0)
    assert float(rows["flow-other"]["max_local_share"]) == pytest.approx(other_ratio / (1 + other_ratio), abs=0.0)
    assert rows["flow-other"]["peak_side"] == ("-" if scale < 0 else "+")
    assert rows["flow-other"]["characterised_occurrence_count"] == "1"
    assert source.read_bytes() == original_bytes
