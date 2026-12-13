from __future__ import annotations

import csv
import json
from dataclasses import replace
from fractions import Fraction as Q
from itertools import permutations
from pathlib import Path

import pytest

from lci_reduce.cli import priority_command, main
from lci_reduce.mapping_repair import (
    RepairConfig, RepairFlow, RepairEvaluationError, ReferenceCurves,
    bound_curve, evaluate_mapping_repair, repair_orders, share_enclosure, sparse_contexts,
)
from lci_reduce.contribution import build_sparse_contribution_details
from lci_reduce.sparse_cover import build_sparse_cover_matrix
from test_flow_priority import make_priority_database_zip, _write_archive, _flow, _factor, _exchange, _impact_category, _impact_method
from test_cf_scenario_rows import make_priority_scenario_zip, make_candidate, make_category, make_flow, make_exchange


def flow(fid, u=0, v=0, peak="q", name=None, count=1):
    return RepairFlow(fid, name or fid, "air", "urban", "kg", count, count,
                      Q(str(u)), Q(str(v)), (peak, "m", "c", "exact", "+"))


def setup_run(tmp_path, source=None, **kwargs):
    source = source or make_priority_database_zip(tmp_path)
    priority = priority_command(str(source), None, str(tmp_path / "priority"), "all", True)
    config = RepairConfig(str(source), priority.flow_priority_csv, priority.flow_priority_metadata_json,
                          str(tmp_path / "evaluation"), mode="full_inventory", plots=False, **kwargs)
    return config


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_rankings_have_common_identity_ties_and_counterexample():
    flows = [flow("a", .6, name="A"), flow("b", .5, .4, "q2", name="B", count=2), flow("c", .5, name="C")]
    orders = repair_orders(flows)
    assert [f.flow_id for f in orders["lcia_informed"]] == ["a", "b", "c"]
    reference = ReferenceCurves(orders)
    reference.add(("q1",), {"a": Q(3, 5), "b": Q(2, 5)})
    reference.add(("q2",), {"b": Q(1, 2), "c": Q(1, 2)})
    assert 1 - reference.trees["lcia_informed"].values()[1][0] == 0
    assert 1 - reference.trees["occurrence"].values()[1][0] == Q(2, 5)
    # Outside share must not sneak in as a ranking criterion.
    tied = [flow("z", .5, .4, name="Zulu"), flow("a", .5, name="Alpha")]
    assert [f.name for f in repair_orders(tied)["lcia_informed"]] == ["Alpha", "Zulu"]


def test_streaming_reference_matches_bruteforce_for_all_orders_and_bounds():
    contexts = {("q1",): {"a": Q(3), "b": Q(2), "d": Q(1, 10**25)},
                ("q2",): {"b": Q(1), "c": Q(1)}, ("q3",): {"a": Q(2), "c": Q(1)}}
    shares = {key: {fid: value / sum(row.values()) for fid, value in row.items()} for key, row in contexts.items()}
    flows = []
    for fid in "abcd":
        u = max(row.get(fid, 0) for row in shares.values())
        peak = min(key for key, row in shares.items() if row.get(fid, 0) == u)
        v = max((row.get(fid, 0) for key, row in shares.items() if key != peak), default=Q(0))
        flows.append(replace(flow(fid), u=u, v=v, peak=peak))
    for order in permutations(flows):
        ref = ReferenceCurves({"test": order})
        for key, row in contexts.items():
            ref.add(key, row)
        result = ref.trees["test"].values()
        previous = Q(1)
        for k, bounds in enumerate(bound_curve(order, 20)):
            remaining = {f.flow_id for f in order[k:]}
            expected = max(sum((value for fid, value in row.items() if fid in remaining), Q(0)) for row in shares.values())
            assert result[k][0] == expected
            assert expected <= previous
            previous = expected
            assert bounds["L_base"] <= bounds["L"] <= expected <= bounds["U"] <= bounds["U_base"]
            assert bounds["L_safe"] <= expected <= bounds["U_safe"]
        assert all(value == 0 for value in bounds.values())


def test_compact_near_interval_is_not_treated_as_exact():
    order = [flow("a", .5, peak="q1"), flow("b", .4, 5e-13, "q2")]
    first = next(bound_curve(order, 2))
    assert first["U"] > first["L"]
    assert first["U"] - first["L"] == Q(5, 10**13)


def test_numerical_enclosure_handles_float_sums_and_subnormal_division():
    for values in ([1., 1e-16, 1e-16], [1e200, 1e-200], [5e-324, 1.], [1., 2., 3.]):
        exact_total = sum(map(Q.from_float, values), Q(0))
        rounded_total = sum(values)
        for value in values:
            decimal = Q(format(value / rounded_total, ".15g"))
            lo, hi = share_enclosure(decimal, len(values))
            assert lo <= Q.from_float(value) / exact_total <= hi


def test_sparse_contexts_repeat_occurrences_split_signs_and_regional_variants():
    category = make_category({
        "a": [make_candidate(flow_id="a", flow_name="A", cf_value=1)],
        "b": [make_candidate(flow_id="b", flow_name="B", cf_value=2, cf_location_id="L1"),
              make_candidate(flow_id="b", flow_name="B", cf_value=-3, cf_location_id="L2")],
    })
    details = build_sparse_contribution_details(
        [make_exchange("a", "A", 2), make_exchange("a", "A", 3), make_exchange("b", "B", 1)],
        {fid: make_flow(fid, fid) for fid in ("a", "b")}, [category], {}, True, 0.)
    results = []
    for positive, sign in ((True, "+"), (False, "-")):
        model = build_sparse_cover_matrix(details.rowsets, 3, positive=positive, tol=0.)
        results.extend(sparse_contexts(model, ["a", "a", "b"], "p", "Process", sign, {category.category_id: category}))
    assert len(results) == 3
    positives = [row for key, row in results if key[-1] == "+"]
    assert all(row["a"] == 5 for row in positives)
    assert sorted(row.get("b", 0) for row in positives) == [0, 2]
    assert [row["b"] for key, row in results if key[-1] == "-"] == [3]


def test_integration_inputs_preserved_signs_zero_flows_and_certificates(tmp_path):
    config = setup_run(tmp_path)
    paths = [Path(p) for p in (config.database, config.priority_csv, config.metadata_json)]
    original = {path: path.read_bytes() for path in paths}
    report = evaluate_mapping_repair(config)
    assert report["status"] == "complete"
    assert report["validation"]["conservative_bounds_valid"]
    assert report["population"]["active_context_count"] > 1
    assert "flow-unmapped" in report["population"]["uncharacterised_flow_ids"]
    assert "flow-zero" in report["population"]["no_positive_context_flow_ids"]
    curve = read_csv(report["outputs"]["curve_csv"])
    n = report["population"]["initial_unresolved_count"]
    assert len(curve) == 3 * (n + 1)
    for strategy in ("alphabetical", "occurrence", "lcia_informed"):
        rows = [r for r in curve if r["strategy"] == strategy]
        assert rows[0]["reference_retained_coverage"] == "0"
        assert rows[-1]["reference_retained_coverage"] == "1"
        assert rows[-1]["grouped_lower"] == rows[-1]["grouped_upper"] == "0"
        assert all(r["conservative_bounds_valid"] == "True" for r in rows)
    assert all(path.read_bytes() == data for path, data in original.items())
    assert not list(Path(config.output_dir).glob("*.zip"))
    for row in report["threshold_summary"]:
        assert row["compact_repairs"] >= row["reference_repairs"]


def test_selected_group_keeps_outside_contributions_and_deduplicates(tmp_path):
    config = replace(setup_run(tmp_path), mode="selected", flow_ids=["flow-other", "flow-other"])
    report = evaluate_mapping_repair(config)
    rows = read_csv(report["outputs"]["curve_csv"])
    assert report["duplicate_selection_count"] == 1
    assert 0 < Q(rows[0]["reference_retained_coverage"]) < 1
    assert rows[1]["reference_retained_coverage"] == "1"


def test_full_inventory_excludes_unused_definitions_from_orders_and_percentages(tmp_path):
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    baseline = evaluate_mapping_repair(setup_run(baseline_dir))
    source = make_priority_database_zip(tmp_path)
    from zipfile import ZipFile
    with ZipFile(source, "a") as archive:
        # Would rank first alphabetically if it leaked into the repair group.
        archive.writestr("flows/unused.json", json.dumps(_flow("unused", "AAA unused")))
    report = evaluate_mapping_repair(setup_run(tmp_path, source))
    population = report["population"]
    expected = {"flow-shared", "flow-other", "flow-zero", "flow-unmapped"}
    assert population["unused_flow_ids"] == ["unused"]
    assert population["unused_flow_count"] == 1
    assert report["inventory_elementary_flow_count"] == len(expected) + 1
    assert population["initial_unresolved_count"] == population["repair_percentage_denominator"] == len(expected)
    assert set(report["initial_flow_ids"]) == expected
    assert "flow-unmapped" in population["uncharacterised_flow_ids"]
    assert "flow-zero" in population["no_positive_context_flow_ids"]
    assert "unused" not in population["no_positive_context_flow_ids"]
    for key in ("order_csv", "curve_csv", "thresholds_csv"):
        assert Path(report["outputs"][key]).read_bytes() == Path(baseline["outputs"][key]).read_bytes()
    order = read_csv(report["outputs"]["order_csv"])
    curve = read_csv(report["outputs"]["curve_csv"])
    for strategy in report["strategies"]:
        assert {row["flow_id"] for row in order if row["strategy"] == strategy} == expected
        rows = [row for row in curve if row["strategy"] == strategy]
        assert [int(row["repaired_count"]) for row in rows] == list(range(5))
        assert [Q(row["repaired_percent"]) for row in rows] == [0, 25, 50, 75, 100]
        assert [int(row["remaining_count"]) for row in rows] == [4, 3, 2, 1, 0]
    for row in report["threshold_summary"]:
        for name in ("reference", "compact", "baseline"):
            assert Q(row[name + "_repair_percent"]) == Q(100 * row[name + "_repairs"], len(expected))


def test_explicit_selection_of_unused_definition_is_unchanged(tmp_path):
    from zipfile import ZipFile
    source = make_priority_database_zip(tmp_path)
    with ZipFile(source, "a") as archive:
        archive.writestr("flows/unused.json", json.dumps(_flow("unused", "Unused")))
    config = replace(setup_run(tmp_path, source), mode="selected", flow_ids=["unused"])
    report = evaluate_mapping_repair(config)
    assert report["initial_flow_ids"] == ["unused"]
    assert report["population"]["initial_unresolved_count"] == 1
    assert report["population"]["repair_percentage_denominator"] == 1
    assert {row["flow_id"] for row in read_csv(report["outputs"]["order_csv"])} == {"unused"}


def test_full_inventory_with_only_unused_definitions_has_empty_repair_population(tmp_path):
    source = _write_archive(tmp_path / "unused_only.zip", {
        "flows/unused.json": _flow("unused", "Unused"),
        "processes/p.json": {"@id": "p", "@type": "Process", "exchanges": []},
        "lcia_methods/method-1.json": _impact_method(),
        "lcia_categories/c.json": _impact_category("c", "C", [_factor("unused", "Unused", 1)]),
    })
    report = evaluate_mapping_repair(setup_run(tmp_path, source))
    assert report["initial_flow_ids"] == []
    assert report["population"]["initial_unresolved_count"] == 0
    assert report["population"]["repair_percentage_denominator"] == 0
    assert report["population"]["unused_flow_ids"] == ["unused"]
    assert report["population"]["unused_flow_count"] == 1
    assert report["status"] == "no_active_contexts"
    assert read_csv(report["outputs"]["order_csv"]) == []
    curve = read_csv(report["outputs"]["curve_csv"])
    assert len(curve) == 3
    assert all(row["repaired_count"] == row["remaining_count"] == row["repaired_percent"] == "0" for row in curve)
    assert all(row["reference_retained_coverage"] == "" for row in curve)


def test_no_active_contexts_not_reported_as_successful_coverage(tmp_path):
    source = _write_archive(tmp_path / "zero.zip", {
        "flows/a.json": _flow("a", "A"),
        "processes/p.json": {"@id": "p", "@type": "Process", "exchanges": [_exchange("e", "a", "A", 0)]},
        "lcia_methods/method-1.json": _impact_method(),
        "lcia_categories/c.json": _impact_category("c", "C", [_factor("a", "A", 1)]),
    })
    report = evaluate_mapping_repair(setup_run(tmp_path, source))
    assert report["status"] == "no_active_contexts"
    # Zero exchange amount still counts as an occurrence and a repair step.
    assert report["initial_flow_ids"] == ["a"]
    assert report["population"]["repair_percentage_denominator"] == 1
    assert report["population"]["unused_flow_ids"] == []
    assert {row["flow_id"] for row in read_csv(report["outputs"]["order_csv"])} == {"a"}
    assert all(row["reference_repairs"] == "" for row in report["threshold_summary"])
    assert all(row["reference_retained_coverage"] == "" for row in read_csv(report["outputs"]["curve_csv"]))


@pytest.mark.parametrize("change,match", [("csv", "differ"), ("hash", "hash"), ("unknown", "Unknown"), ("backend", "schema"), ("nan", "finite")])
def test_invalid_inputs_fail_explicitly_with_metadata(tmp_path, change, match):
    config = setup_run(tmp_path)
    if change in ("csv", "nan"):
        path = Path(config.priority_csv)
        rows = read_csv(path)
        rows[0]["max_local_share"] = "nan" if change == "nan" else "0.999"
        rows[0]["outside_peak_context_max"] = "0"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    elif change == "unknown":
        config = replace(config, mode="selected", flow_ids=["not-a-flow"])
    else:
        path = Path(config.metadata_json)
        metadata = json.loads(path.read_text())
        metadata["database_hash" if change == "hash" else "schema_version"] = "wrong"
        path.write_text(json.dumps(metadata))
    with pytest.raises(Exception, match=match):
        evaluate_mapping_repair(config)
    report = json.loads((Path(config.output_dir) / "mapping_repair_metadata.json").read_text())
    assert report["status"] == "failed"
    assert not (Path(config.output_dir) / "mapping_repair_curve.csv").exists()


def test_finite_cf_contexts_and_no_recharacterisation_per_strategy(tmp_path, monkeypatch):
    config = setup_run(tmp_path, make_priority_scenario_zip(tmp_path))
    import lci_reduce.flow_priority as module
    original = module.build_sparse_contribution_details
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "build_sparse_contribution_details", counted)
    report = evaluate_mapping_repair(config)
    assert len(calls) == report["assessment"]["n_processes_total"]
    assert report["population"]["active_context_count"] >= 2


def test_outputs_cannot_overwrite_inputs_or_previous_run(tmp_path):
    config = setup_run(tmp_path)
    evaluate_mapping_repair(config)
    with pytest.raises(RepairEvaluationError, match="already exist"):
        evaluate_mapping_repair(config)


def test_cli_and_figures(tmp_path, capsys):
    config = setup_run(tmp_path)
    assert main(["evaluate-repair", "--database", config.database, "--priority-csv", config.priority_csv,
                 "--metadata-json", config.metadata_json, "--output", config.output_dir,
                 "--mode", "full_inventory", "--thresholds", "0.5,0.9"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "complete"
    assert Path(result["outputs"]["coverage_png"]).read_bytes().startswith(b"\x89PNG")
    assert Path(result["outputs"]["bounds_pdf"]).read_bytes().startswith(b"%PDF")


def test_cancellation_records_no_fake_result(tmp_path):
    config = setup_run(tmp_path)
    with pytest.raises(RepairEvaluationError, match="cancelled"):
        evaluate_mapping_repair(config, cancelled=lambda: True)
    assert json.loads((Path(config.output_dir) / "mapping_repair_metadata.json").read_text())["status"] == "cancelled"


def test_external_methods_folder_and_recorded_selection_source(tmp_path):
    from zipfile import ZipFile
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
    ids = tmp_path / "unresolved.csv"
    ids.write_text("flow_id\nflow-other\n")
    config = RepairConfig(str(source), priority.flow_priority_csv, priority.flow_priority_metadata_json,
                          str(tmp_path / "out"), methods=str(methods), plots=False, flow_ids_file=str(ids))
    report = evaluate_mapping_repair(config)
    assert report["initial_flow_ids"] == ["flow-other"]
    assert "unresolved_ids" in report["inputs"]
    assert report["assessment"]["lcia_method_source"] == "external"
    assert len(report["assessment"]["selected_impact_categories"]) == 1
    with pytest.raises(RepairEvaluationError, match="outside"):
        evaluate_mapping_repair(replace(config, output_dir=str(methods / "out")))


def test_missing_priority_row_does_not_become_zero_exposure(tmp_path):
    config = setup_run(tmp_path)
    path = Path(config.priority_csv)
    rows = read_csv(path)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows[1:])
    with pytest.raises(RepairEvaluationError, match="population"):
        evaluate_mapping_repair(config)
    metadata = json.loads((Path(config.output_dir) / "mapping_repair_metadata.json").read_text())
    assert metadata["identity_diagnostics"]["missing_priority_ids"] == [rows[0]["flow_id"]]


def test_reference_keeps_every_positive_magnitude_and_zero_loss_contexts():
    ref = ReferenceCurves({"test": [flow("small"), flow("big")]})
    ref.add(("tiny-context",), {"small": Q(1, 10**300)})
    ref.add(("large-context",), {"big": Q(10**300)})
    values = ref.trees["test"].values()
    assert [value[0] for value in values] == [1, 1, 0]
    assert ref.context_count == 2


def test_existing_compact_analyser_no_longer_calls_near_interval_exact(tmp_path):
    from lci_reduce.priority_analyser import analyse_selected_group, load_priority_dataset
    from test_priority_analyser import _priority_row, _write_priority_csv
    path = _write_priority_csv(tmp_path / "near.csv", [
        _priority_row(flow_id="a", max_local_share="0.5", peak_process_id="q1"),
        _priority_row(flow_id="b", max_local_share="0.4", outside_peak_context_max="5e-13", peak_process_id="q2"),
    ])
    result = analyse_selected_group(load_priority_dataset(path).rows)
    assert result.exact_exposure is None
    assert result.upper_bound > result.lower_bound


def test_real_archive_preserves_unfavourable_lcia_ranking(tmp_path):
    files = {f"flows/{fid}.json": _flow(fid, fid.upper()) for fid in "abc"}
    for pid, amounts in (("q1", {"a": 6, "b": 4}), ("q2", {"b": 5, "c": 5})):
        files[f"processes/{pid}.json"] = {"@id": pid, "@type": "Process", "name": pid,
                                            "exchanges": [_exchange(fid, fid, fid.upper(), amount) for fid, amount in amounts.items()]}
    files["lcia_methods/method-1.json"] = _impact_method()
    files["lcia_categories/c.json"] = _impact_category("c", "Category", [_factor(fid, fid.upper(), 1) for fid in "abc"])
    config = setup_run(tmp_path, _write_archive(tmp_path / "counterexample.zip", files))
    report = evaluate_mapping_repair(config)
    rows = read_csv(report["outputs"]["curve_csv"])
    first = {r["strategy"]: Q(r["reference_retained_coverage"]) for r in rows if r["repaired_count"] == "1"}
    assert first["occurrence"] == Q(2, 5)
    assert first["lcia_informed"] == 0


def test_conservative_bound_violation_aborts_and_records_evidence(tmp_path, monkeypatch):
    import lci_reduce.mapping_repair as module
    original = module.bound_curve
    def wrong(*args, **kwargs):
        for row in original(*args, **kwargs):
            row["L_safe"] = Q(2)
            yield row
    monkeypatch.setattr(module, "bound_curve", wrong)
    config = setup_run(tmp_path)
    with pytest.raises(RepairEvaluationError, match="bound violation"):
        evaluate_mapping_repair(config)
    report = json.loads((Path(config.output_dir) / "mapping_repair_metadata.json").read_text())
    assert report["status"] == "failed"
    assert "conservative_bound_failure" in report["validation"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_contributions_cannot_silently_disappear(value):
    from lci_reduce.contribution import exchange_amount
    from lci_reduce.errors import DataFormatError
    with pytest.raises(DataFormatError, match="finite"):
        exchange_amount({"amount": value})


def test_duplicate_source_flow_identity_is_ambiguous_not_zero(tmp_path):
    from zipfile import ZipFile
    source = make_priority_database_zip(tmp_path)
    with ZipFile(source, "a") as archive:
        archive.writestr("flows/duplicate.json", json.dumps(_flow("flow-other", "Other flow")))
    config = setup_run(tmp_path, source)
    with pytest.raises(Exception, match="Ambiguous duplicate flow ID"):
        evaluate_mapping_repair(config)
    report = json.loads((Path(config.output_dir) / "mapping_repair_metadata.json").read_text())
    assert report["status"] == "failed"
    assert not (Path(config.output_dir) / "mapping_repair_curve.csv").exists()


def test_concurrent_input_change_is_detected_before_output(tmp_path):
    config = setup_run(tmp_path)
    def change_input(message):
        if message.startswith("Checking input hashes"):
            with Path(config.priority_csv).open("a") as handle:
                handle.write("\n")
    with pytest.raises(RepairEvaluationError, match="changed during evaluation"):
        evaluate_mapping_repair(config, progress=change_input)
    report = json.loads((Path(config.output_dir) / "mapping_repair_metadata.json").read_text())
    assert report["validation"]["inputs_preserved"] is False
    assert not (Path(config.output_dir) / "mapping_repair_curve.csv").exists()
