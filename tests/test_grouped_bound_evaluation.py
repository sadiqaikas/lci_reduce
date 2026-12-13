from __future__ import annotations

import csv
import json
from dataclasses import replace
from fractions import Fraction as Q
from pathlib import Path
from zipfile import ZipFile

import pytest

from lci_reduce.cli import main, priority_command
from lci_reduce.grouped_bound_evaluation import (
    BIN_LABELS, EDGES, GroupedBoundConfig, GroupedReference, bin_index,
    evaluate_grouped_bounds, summarise_group,
)
from lci_reduce.mapping_repair import RepairEvaluationError
from test_mapping_repair import setup_run, flow, read_csv
from test_flow_priority import _write_archive, _flow, _factor, _exchange, _impact_method, _impact_category, make_priority_database_zip
from test_cf_scenario_rows import make_priority_scenario_zip


def configuration(tmp_path, source=None, plots=False):
    old = setup_run(tmp_path, source)
    return GroupedBoundConfig(old.database, old.priority_csv, old.metadata_json, old.output_dir, plots=plots)


@pytest.mark.parametrize("share,index", [
    ("0", 0), ("0.00000000000000000001", 1), ("0.0001", 2), ("0.001", 3),
    ("0.01", 4), ("0.05", 5), ("0.1", 6), ("0.5", 7), ("0.9", 8), ("1", 9),
])
def test_exact_bin_boundaries(share, index):
    assert bin_index(Q(share)) == index


def test_every_boundary_is_partitioned_without_tolerance():
    delta = Q(1, 10**30)
    for index, edge in enumerate(EDGES, 1):
        assert bin_index(edge - delta) == index
        assert bin_index(edge) == index + 1
        if edge < 1:
            assert bin_index(edge + delta) == index + 1
    for value in (Q(-1, 10**100), Q(1) + delta):
        with pytest.raises(RepairEvaluationError):
            bin_index(value)


def test_reference_and_five_values_match_hand_calculation():
    reference = GroupedReference({"a": 6, "b": 6, "c": 7})
    reference.add(("q1",), {"a": Q(4), "b": Q(1), "c": Q(5)})
    reference.add(("q2",), {"a": Q(1), "b": Q(4), "c": Q(5)})
    group = [flow("a", .4, .1, "q1"), flow("b", .4, .1, "q2")]
    row = summarise_group(6, group, reference.maxima[6], reference.context_count, reference.witnesses[6], 6)
    assert [Q(row[k]) for k in ("maximum_only_lower", "priority_lower", "exact_grouped_share", "priority_upper", "maximum_only_upper")] == [Q(2, 5), Q(2, 5), Q(1, 2), Q(1, 2), Q(4, 5)]
    assert Q(row["relative_width_improvement"]) == Q(3, 4)
    assert row["raw_ordering_holds"] and row["numerical_enclosure_valid"]
    assert reference.witnesses[6] == ("q1",)


def test_reference_matches_brute_force_and_is_order_invariant():
    assignments = {f"f{i}": i for i in range(10)}
    contexts = {("q" + str(j),): {f"f{i}": Q((i * 7 + j * 3) % 13, 10**(i % 3)) for i in range(10)} for j in range(11)}
    ref = GroupedReference(assignments)
    for key, row in reversed(list(contexts.items())):
        ref.add(key, row)
    for i in range(10):
        expected = max(row[f"f{i}"] / sum(row.values()) for row in contexts.values())
        assert ref.maxima[i] == expected
        assert ref.witnesses[i] == min(key for key, row in contexts.items() if row[f"f{i}"] / sum(row.values()) == expected)


def test_singleton_empty_and_unavailable_groups():
    row = summarise_group(6, [flow("a", .4)], Q(2, 5), 1, ("q",), 2)
    assert all(row[k] == "0.4" for k in ("maximum_only_lower", "priority_lower", "exact_grouped_share", "priority_upper", "maximum_only_upper"))
    assert row["relative_width_improvement"] == ""
    empty = summarise_group(1, [], Q(0), 1, None, 2)
    assert empty["status"] == "empty" and empty["raw_ordering_holds"]
    assert empty["exact_grouped_share"] == "0"
    unavailable = summarise_group(0, [flow("a")], None, 0, None, 1)
    assert unavailable["status"] == "unavailable"
    assert unavailable["exact_grouped_share"] == unavailable["raw_ordering_holds"] == ""


def test_rounded_one_is_computed_and_discrepancy_not_hidden():
    row = summarise_group(9, [flow("a", 1)], Q(10**17 - 1, 10**17), 1, ("q",), 2)
    assert row["status"] == "discrepancy_within_numerical_enclosure"
    assert row["raw_ordering_holds"] is False
    assert row["numerical_enclosure_valid"] is True
    assert Q(row["lower_slack"]) < 0
    assert Q(row["exact_grouped_share"]) < 1
    invalid = summarise_group(9, [flow("a", 1)], Q(1, 2), 1, ("q",), 2)
    assert invalid["status"] == "validation_failure"


def test_tiny_positive_reference_is_not_lost_in_stored_zero_bin():
    ref = GroupedReference({"tiny": 0, "big": 9})
    ref.add(("q",), {"tiny": Q(1, 10**600), "big": Q(1)})
    row = summarise_group(0, [flow("tiny")], ref.maxima[0], 1, ref.witnesses[0], 2)
    assert Q(row["exact_grouped_share"]) > 0
    assert row["status"] == "discrepancy_within_numerical_enclosure"


def test_signed_repeated_occurrences_and_unused_population_preserve_inputs(tmp_path):
    source = make_priority_database_zip(tmp_path)
    with ZipFile(source, "a") as archive:
        archive.writestr("flows/unused.json", json.dumps(_flow("unused", "Unused")))
    config = configuration(tmp_path, source)
    inputs = {p: Path(p).read_bytes() for p in (config.database, config.priority_csv, config.metadata_json)}
    report = evaluate_grouped_bounds(config)
    assert report["status"] == "complete"
    assert len(report["results"]) == 10
    assert report["population"]["eligible_flow_count"] == 4
    assert report["population"]["unused_flow_ids"] == ["unused"]
    assert report["active_context_count"] == 4
    assert [r["flow_count"] for r in report["results"]] == [2, 0, 0, 0, 0, 0, 0, 1, 0, 1]
    assert report["results"][0]["uncharacterised_flow_count"] == 1
    assert report["results"][0]["characterised_flow_count"] == 1
    assert report["results"][7]["exact_grouped_share"] == "0.5"
    assert report["results"][9]["exact_grouped_share"] == "1"
    assert json.loads(report["results"][9]["reference_witness"])[-1] == "-"
    assert sum(r["flow_count"] for r in report["results"]) == 4
    assert len(read_csv(report["outputs"]["membership_csv"])) == 4
    assert all(Path(path).read_bytes() == data for path, data in inputs.items())
    assert not list(Path(config.output_dir).glob("*.zip"))


def test_cf_contexts_shared_one_characterisation_per_process(tmp_path, monkeypatch):
    config = configuration(tmp_path, make_priority_scenario_zip(tmp_path))
    import lci_reduce.flow_priority as engine
    original = engine.build_sparse_contribution_details
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(engine, "build_sparse_contribution_details", counted)
    report = evaluate_grouped_bounds(config)
    assert len(calls) == report["assessment"]["n_processes_total"]
    assert report["active_context_count"] >= 2
    assert report["validation"]["numerical_enclosure_failure_bins"] == []


def test_external_methods_and_selected_category_replayed(tmp_path):
    source = make_priority_database_zip(tmp_path)
    methods = tmp_path / "methods"
    methods.mkdir()
    with ZipFile(source) as archive:
        for name in archive.namelist():
            if name.startswith("lcia_"):
                path = methods / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(archive.read(name))
    priority = priority_command(str(source), str(methods), str(tmp_path / "priority"), "category:category-1", True)
    config = GroupedBoundConfig(str(source), priority.flow_priority_csv, priority.flow_priority_metadata_json,
                                str(tmp_path / "out"), str(methods), False)
    report = evaluate_grouped_bounds(config)
    assert report["assessment"]["lcia_method_source"] == "external"
    assert len(report["assessment"]["selected_impact_categories"]) == 1
    with pytest.raises(RepairEvaluationError, match="external LCIA"):
        evaluate_grouped_bounds(replace(config, methods=None, output_dir=str(tmp_path / "bad")))
    with pytest.raises(RepairEvaluationError, match="outside"):
        evaluate_grouped_bounds(replace(config, output_dir=str(methods / "out")))


def test_no_active_contexts_are_unavailable(tmp_path):
    source = _write_archive(tmp_path / "zero.zip", {
        "flows/a.json": _flow("a", "A"),
        "processes/p.json": {"@id": "p", "@type": "Process", "exchanges": [_exchange("e", "a", "A", 0)]},
        "lcia_methods/method-1.json": _impact_method(),
        "lcia_categories/c.json": _impact_category("c", "C", [_factor("a", "A", 1)]),
    })
    report = evaluate_grouped_bounds(configuration(tmp_path, source))
    assert report["status"] == "no_active_contexts"
    assert report["results"][0]["flow_count"] == 1
    assert all(r["status"] == "unavailable" and r["exact_grouped_share"] == "" for r in report["results"])


def test_all_unused_definitions_leave_ten_unavailable_empty_bins(tmp_path):
    source = _write_archive(tmp_path / "unused.zip", {
        "flows/a.json": _flow("a", "A"),
        "processes/p.json": {"@id": "p", "@type": "Process", "exchanges": []},
        "lcia_methods/method-1.json": _impact_method(),
        "lcia_categories/c.json": _impact_category("c", "C", [_factor("a", "A", 1)]),
    })
    report = evaluate_grouped_bounds(configuration(tmp_path, source))
    assert report["population"]["eligible_flow_count"] == 0
    assert report["population"]["unused_flow_ids"] == ["a"]
    assert len(report["results"]) == 10
    assert all(r["flow_count"] == 0 and r["status"] == "unavailable" for r in report["results"])
    assert read_csv(report["outputs"]["membership_csv"]) == []


def test_terminal_bins_use_original_contributions_despite_csv_rounding(tmp_path):
    source = _write_archive(tmp_path / "rounding.zip", {
        **{"flows/" + f + ".json": _flow(f, f) for f in ("large", "tiny")},
        "processes/p.json": {"@id": "p", "@type": "Process", "exchanges": [
            _exchange("big", "large", "large", 1e300), _exchange("small", "tiny", "tiny", 5e-324)]},
        "lcia_methods/method-1.json": _impact_method(),
        "lcia_categories/c.json": _impact_category("c", "C", [_factor(f, f, 1) for f in ("large", "tiny")]),
    })
    report = evaluate_grouped_bounds(configuration(tmp_path, source))
    zero, one = report["results"][0], report["results"][9]
    assert zero["flow_count"] == one["flow_count"] == 1
    assert Q(zero["exact_grouped_share"]) > 0
    # The deficit from one is smaller than 25-digit export precision, but the
    # exact rational comparison and signed slack must still preserve it.
    assert Q(one["lower_slack"]) < 0
    assert all(row["status"] == "discrepancy_within_numerical_enclosure" for row in (zero, one))


def test_regional_contexts_and_unit_conversion_match_source_assessment(tmp_path):
    exchange = _exchange("a", "a", "a", 10000)
    exchange["unit"]["name"] = "g"
    factors = [_factor("a", "a", 1), _factor("c", "c", 1)]
    for location, value in (("L1", 2), ("L2", -3)):
        factor = _factor("b", "b", value)
        factor["location"] = {"@id": location, "name": location}
        factors.append(factor)
    source = _write_archive(tmp_path / "regional.zip", {
        **{"flows/" + f + ".json": _flow(f, f) for f in "abc"},
        "processes/p.json": {"@id": "p", "@type": "Process", "exchanges": [
            exchange, _exchange("b", "b", "b", 1), _exchange("c", "c", "c", -9)]},
        "lcia_methods/method-1.json": _impact_method(),
        "lcia_categories/c.json": _impact_category("c", "C", factors),
    })
    report = evaluate_grouped_bounds(configuration(tmp_path, source))
    assert report["active_context_count"] == 4
    assert report["results"][6]["flow_count"] == 1
    assert report["results"][6]["exact_grouped_share"] == "0.25"
    assert json.loads(report["results"][6]["reference_witness"])[-1] == "-"
    assert report["results"][9]["flow_count"] == 2
    assert report["validation"]["numerical_enclosure_failure_bins"] == []


@pytest.mark.parametrize("change,match", [("share", "differ"), ("witness", "differ"), ("missing", "missing"), ("unknown", "Unknown")])
def test_altered_priority_evidence_is_not_silently_used(tmp_path, change, match):
    config = configuration(tmp_path)
    path = Path(config.priority_csv)
    rows = read_csv(path)
    if change == "share":
        rows[0]["max_local_share"] = "0.999"
        rows[0]["outside_peak_context_max"] = "0"
    elif change == "witness":
        rows[0]["peak_process_id"] = "wrong-process"
    elif change == "missing":
        rows.pop(0)
    else:
        rows[0]["flow_id"] = "unknown-flow"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(RepairEvaluationError, match=match):
        evaluate_grouped_bounds(config)
    assert not (Path(config.output_dir) / "grouped_bound_evaluation.csv").exists()


def test_invalid_priority_and_changed_inputs_fail_explicitly(tmp_path):
    config = configuration(tmp_path)
    metadata = json.loads(Path(config.metadata_json).read_text())
    metadata["database_hash"] = "wrong"
    Path(config.metadata_json).write_text(json.dumps(metadata))
    with pytest.raises(RepairEvaluationError, match="hash"):
        evaluate_grouped_bounds(config)
    report = json.loads((Path(config.output_dir) / "grouped_bound_evaluation_metadata.json").read_text())
    assert report["status"] == "failed"
    assert not (Path(config.output_dir) / "grouped_bound_evaluation.csv").exists()


def test_cancellation_and_existing_outputs(tmp_path):
    config = configuration(tmp_path)
    with pytest.raises(RepairEvaluationError, match="cancelled"):
        evaluate_grouped_bounds(config, cancelled=lambda: True)
    assert json.loads((Path(config.output_dir) / "grouped_bound_evaluation_metadata.json").read_text())["status"] == "cancelled"
    with pytest.raises(RepairEvaluationError, match="already exist"):
        evaluate_grouped_bounds(config)


def test_validation_failure_preserves_numbers_and_marks_run(tmp_path, monkeypatch):
    import lci_reduce.grouped_bound_evaluation as module
    original = module.group_bounds
    def wrong(*args, **kwargs):
        bounds = original(*args, **kwargs)
        bounds["L_safe"] = Q(2)
        return bounds
    monkeypatch.setattr(module, "group_bounds", wrong)
    report = evaluate_grouped_bounds(configuration(tmp_path))
    assert report["status"] == "validation_failed"
    assert report["validation"]["numerical_enclosure_failure_bins"]
    assert Path(report["outputs"]["evaluation_csv"]).exists()
    assert any(r["status"] == "validation_failure" for r in report["results"])


def test_cli_exports_figures_and_numeric_results(tmp_path, capsys):
    config = configuration(tmp_path)
    assert main(["evaluate-grouped-bounds", "--database", config.database, "--priority-csv", config.priority_csv,
                 "--metadata-json", config.metadata_json, "--output", config.output_dir]) == 0
    result = json.loads(capsys.readouterr().out)
    assert Path(result["outputs"]["intervals_png"]).read_bytes().startswith(b"\x89PNG")
    assert Path(result["outputs"]["widths_pdf"]).read_bytes().startswith(b"%PDF")
    assert len(read_csv(result["outputs"]["evaluation_csv"])) == 10
