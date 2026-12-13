import csv
import json
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import pytest

from lci_reduce import method_family_batch as batch
from lci_reduce.cli import create_command, main
from lci_reduce.errors import CoverageError, DataFormatError
from lci_reduce.models import CreateConfig
from test_cli_smoke import make_ambiguous_cf_database_zip, make_external_methods_zip, make_fail_fast_database_zip


def _write_zip(path, objects):
    with ZipFile(path, "w") as archive:
        for name, data in objects.items():
            archive.writestr(name, json.dumps(data))
    return path


@pytest.fixture
def source(tmp_path):
    # Same method name deliberately: batch identity must use UUIDs, not text matching.
    objects = {}
    for method_id in ("a", "b"):
        objects[f"lcia_methods/{method_id}.json"] = {
            "@id": method_id, "@type": "ImpactMethod", "name": "Shared / method",
            "impactCategories": [{"@id": f"{method_id}-1"}]
            + ([{"@id": "a-2"}] if method_id == "a" else []),
        }
    for category_id, weights in (("a-1", (9, 1, 0)), ("a-2", (0, 9, 1)), ("b-1", (0, 1, 9))):
        factors = []
        for side, sign in (("p", 1), ("n", -1)):
            factors.extend({"flow": {"@id": f"{side}{i}"}, "value": sign * value, "unitName": "kg"}
                           for i, value in enumerate(weights))
        factors.append({"flow": {"@id": "protected"}, "value": 0, "unitName": "kg"})
        # Only method -> category links; discovery must reuse the existing resolver.
        objects[f"lcia_categories/{category_id}.json"] = {
            "@id": category_id, "@type": "ImpactCategory", "name": category_id,
            "impactFactors": factors,
        }
    exchanges = []
    for flow_id in ("product", "waste", "p0", "p1", "p2", "n0", "n1", "n2", "protected", "unknown"):
        flow_type = {"product": "PRODUCT_FLOW", "waste": "WASTE_FLOW"}.get(flow_id, "ELEMENTARY_FLOW")
        objects[f"flows/{flow_id}.json"] = {
            "@id": flow_id, "@type": "Flow", "name": flow_id, "flowType": flow_type,
        }
        exchange = {"@id": flow_id, "flow": {"@id": flow_id}, "amount": 1,
                    "unit": {"name": "kg"}, "uncertainty": {"distributionType": "NORMAL", "sd": 0.1}}
        if flow_id == "product":
            exchange["quantitativeReference"] = True
        if flow_id == "protected":
            exchange["provider"] = {"@id": "provider"}
        exchanges.append(exchange)
    objects["processes/process.json"] = {
        "@id": "process", "@type": "Process", "name": "Process",
        "parameters": [{"name": "x", "value": 1}],
        "allocationFactors": [{"allocationType": "PHYSICAL_ALLOCATION", "value": 1}],
        "exchanges": exchanges,
    }
    path = _write_zip(tmp_path / "original.zip", objects)
    return path, objects


def _config(source, output, **kwargs):
    config = CreateConfig(str(source), None, str(output), 0.85, "all-families", "keep", True, 1e-12)
    return replace(config, **kwargs)


def _create(config, **kwargs):
    return create_command(
        database=config.database, methods=config.methods, output=config.output_dir,
        tau=config.tau, method_selection=config.method_selection,
        uncharacterised_policy=config.uncharacterised_policy, strict_units=config.strict_units,
        tolerance=config.tolerance, fail_fast=config.fail_fast, **kwargs,
    )


def _contents(path):
    with ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def test_batch_matches_individual_runs_and_preserves_signed_coverage(source, tmp_path):
    path, original = source
    original_bytes = path.read_bytes()
    config = _config(path, tmp_path / "batch")
    updates = []
    result = _create(config, progress_callback=updates.append)
    rows = result.summary["methods"]
    assert result.summary["status"] == "completed"
    assert [row["method_id"] for row in rows] == ["a", "b"]
    assert [row["n_lcia_categories_used"] for row in rows] == [2, 1]
    assert [row["n_elementary_after"] for row in rows] == [6, 4]
    assert len({row["output_zip"] for row in rows}) == 2
    assert any("Method family 2/2" in update.message for update in updates)
    raw_original = _contents(path)
    for row in rows:
        individual = _create(replace(config, output_dir=str(tmp_path / row["method_id"]),
                                     method_selection=f"method:{row['method_id']}"))
        contents = _contents(row["output_zip"])
        assert contents == _contents(individual.output_zip)
        assert set(contents) == set(raw_original)
        for name in contents:
            if name != "processes/process.json":
                assert contents[name] == raw_original[name]
        process = json.loads(contents["processes/process.json"])
        before = original["processes/process.json"]
        assert {k: v for k, v in process.items() if k != "exchanges"} == {
            k: v for k, v in before.items() if k != "exchanges"}
        selected = {exchange["@id"] for exchange in process["exchanges"]}
        assert {"product", "waste", "protected", "unknown"} <= selected
        assert all(exchange in before["exchanges"] for exchange in process["exchanges"])
        # Independently verify every category and both signs, beyond summary fields.
        for category_id in row["category_ids"]:
            factors = original[f"lcia_categories/{category_id}.json"]["impactFactors"]
            for sign in (1, -1):
                full = sum(max(0, sign * factor["value"]) for factor in factors)
                kept = sum(max(0, sign * factor["value"]) for factor in factors if factor["flow"]["@id"] in selected)
                assert kept >= config.tau * full
        assert row["min_positive_coverage_global"] >= config.tau
        assert row["min_negative_coverage_global"] >= config.tau
        assert row["n_elementary_before"] == 8
    assert path.read_bytes() == original_bytes
    with open(result.summary_csv, newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert [float(row["reduction_percent_elementary"]) for row in csv_rows] == [25, 50]
    assert json.loads(Path(result.summary_json).read_text())["methods"] == rows
    together = _create(replace(config, output_dir=str(tmp_path / "together"), method_selection="all"))
    assert together.summary["n_lcia_categories_used"] == 3
    assert together.summary["n_elementary_after"] == 8


@pytest.mark.parametrize("as_folder", [False, True])
def test_batch_external_methods_override_embedded_methods(source, tmp_path, as_folder):
    path, _ = source
    methods = make_external_methods_zip(tmp_path)
    if as_folder:
        folder = tmp_path / "external"
        with ZipFile(methods) as archive:
            archive.extractall(folder)
        methods = folder
    original = path.read_bytes()
    result = _create(_config(path, tmp_path / "out", methods=str(methods)))
    assert result.summary["lcia_method_source"] == "external"
    assert [row["method_id"] for row in result.summary["methods"]] == ["method-ext"]
    assert path.read_bytes() == original


def test_coverage_failure_stops_batch_and_records_failed_and_unrun_methods(source, tmp_path, monkeypatch):
    path, objects = source
    objects["lcia_categories/c-1.json"] = {
        **objects["lcia_categories/b-1.json"], "@id": "c-1", "impactMethod": {"@id": "c", "name": "Z last"},
    }
    _write_zip(path, objects)
    original = path.read_bytes()
    real_create = batch.create_lite_database

    def fail_second(config, **kwargs):
        if config.method_selection == "method:b":
            raise CoverageError("Negative tau coverage verification failed")
        return real_create(config, **kwargs)

    monkeypatch.setattr(batch, "create_lite_database", fail_second)
    output = tmp_path / "failed"
    with pytest.raises(DataFormatError, match="Batch stopped.*method_family_reduction_summary.csv"):
        _create(_config(path, output))
    summary = json.loads((output / "method_family_reduction_summary.json").read_text())
    assert summary["status"] == "failed"
    rows = summary["methods"]
    assert [row["status"] for row in rows] == ["completed", "failed", "not_run"]
    assert Path(rows[0]["output_zip"]).exists()
    for row in rows[1:]:
        assert row["output_zip"] is None
        assert row["n_elementary_removed"] is None
        assert row["min_positive_coverage_global"] is None
    assert "CoverageError" in rows[1]["error"]
    assert path.read_bytes() == original


def test_batch_process_errors_are_not_reported_as_clean_success(tmp_path):
    path = make_fail_fast_database_zip(tmp_path)
    result = _create(_config(path, tmp_path / "out", fail_fast=False))
    assert result.summary["status"] == "completed_with_process_errors"
    assert result.summary["methods"][0]["n_processes_error"] == 1


def test_batch_reuses_finite_cf_scenario_coverage(tmp_path):
    path = make_ambiguous_cf_database_zip(tmp_path)
    config = _config(path, tmp_path / "batch")
    result = _create(config)
    row = result.summary["methods"][0]
    individual = _create(replace(config, output_dir=str(tmp_path / "individual"),
                                 method_selection=f"method:{row['method_id']}"))
    assert individual.summary["n_scenario_rows_added"] > 0
    assert _contents(row["output_zip"]) == _contents(individual.output_zip)
    assert row["min_positive_coverage_global"] >= config.tau
    assert row["min_negative_coverage_global"] >= config.tau


def test_batch_refuses_unassigned_categories_and_existing_outputs(source, tmp_path):
    path, objects = source
    config = _config(path, tmp_path / "out")
    result = _create(config)
    snapshots = {name: Path(name).read_bytes() for name in (result.summary_json, result.summary_csv)}
    with pytest.raises(DataFormatError, match="already exists"):
        _create(config)
    assert all(Path(name).read_bytes() == data for name, data in snapshots.items())
    objects["lcia_methods/a.json"]["impactCategories"] = []
    _write_zip(path, objects)
    with pytest.raises(DataFormatError, match="no unambiguous method UUID.*a-1"):
        _create(replace(config, output_dir=str(tmp_path / "unassigned")))
    assert not (tmp_path / "unassigned").exists()


def test_batch_rejects_output_inside_methods_folder(source, tmp_path):
    methods = tmp_path / "methods"
    methods.mkdir()
    with pytest.raises(DataFormatError, match="outside input folders"):
        _create(_config(source[0], methods / "out", methods=str(methods)))


@pytest.mark.parametrize("tau", [0, -0.1, 1.1, float("nan"), float("inf")])
def test_batch_rejects_invalid_tau_before_writing(source, tmp_path, tau):
    with pytest.raises(ValueError, match="Tau"):
        _create(_config(source[0], tmp_path / "out", tau=tau))
    assert not (tmp_path / "out").exists()


def test_cli_accepts_all_families_without_supplied_method_list(source, tmp_path, capsys):
    assert main(["create", "--database", str(source[0]), "--output", str(tmp_path / "out"),
                 "--tau", "0.85", "--method-selection", "all-families"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "completed"
    assert len(result["output_zips"]) == 2
    assert Path(result["summary_csv"]).exists()


@pytest.mark.parametrize("selection,expected", [("selected-families:b,a,b", ["a", "b"]), ("selected-families:b", ["b"])])
def test_chosen_families_run_independently_and_exclude_other_methods(source, tmp_path, selection, expected):
    path, objects = source
    objects["lcia_categories/c-1.json"] = {
        **objects["lcia_categories/b-1.json"], "@id": "c-1", "impactMethod": {"@id": "c", "name": "Unselected"},
    }
    _write_zip(path, objects)
    original = path.read_bytes()
    config = _config(path, tmp_path / "chosen", method_selection=selection)
    result = _create(config)
    assert result.summary["mode"] == "selected-families"
    assert result.summary["selected_method_ids"] == expected
    assert [row["method_id"] for row in result.summary["methods"]] == expected
    for row in result.summary["methods"]:
        individual = _create(replace(config, output_dir=str(tmp_path / row["method_id"]),
                                     method_selection=f"method:{row['method_id']}"))
        assert _contents(row["output_zip"]) == _contents(individual.output_zip)
        assert row["n_elementary_before"] == 8
        assert row["min_positive_coverage_global"] >= config.tau
        assert row["min_negative_coverage_global"] >= config.tau
    with open(result.summary_csv, newline="", encoding="utf-8") as handle:
        assert [row["method_id"] for row in csv.DictReader(handle)] == expected
    assert len(list((tmp_path / "chosen" / "method_families").iterdir())) == len(expected)
    assert path.read_bytes() == original


@pytest.mark.parametrize("selection", ["selected-families:", "selected-families:a,", "selected-families:a,missing"])
def test_selected_families_reject_empty_or_unknown_ids(source, tmp_path, selection):
    with pytest.raises(DataFormatError):
        _create(_config(source[0], tmp_path / "out", method_selection=selection))
    assert not (tmp_path / "out").exists()


def test_selected_families_allow_unrelated_unassigned_category(source, tmp_path):
    path, objects = source
    objects["lcia_categories/unassigned.json"] = {
        "@id": "unassigned", "@type": "ImpactCategory", "name": "Unassigned", "impactFactors": [],
    }
    _write_zip(path, objects)
    result = _create(_config(path, tmp_path / "out", method_selection="selected-families:a,b"))
    assert result.summary["selected_method_ids"] == ["a", "b"]
