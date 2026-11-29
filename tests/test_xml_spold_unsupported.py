from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from lca_flowkit.errors import DataFormatError as FlowkitDataFormatError
from lca_flowkit.inputs import load_bundle
from lci_reduce.archive_reader import index_archive
from lci_reduce.errors import DataFormatError as ReduceDataFormatError


def _write_zip(path: Path, files: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for rel_path, text in files.items():
            archive.writestr(rel_path, text)
    return path


def test_lci_reduce_rejects_archive_without_jsonld_objects(tmp_path: Path) -> None:
    archive_path = _write_zip(
        tmp_path / "xml_only.zip",
        {"processes/process.xml": "<dataset />"},
    )

    with pytest.raises(ReduceDataFormatError, match="No JSON-LD objects"):
        index_archive(str(archive_path), require_processes=True, require_flows=True)


def test_lca_flowkit_rejects_xml_spold_inputs(tmp_path: Path) -> None:
    archive_path = _write_zip(
        tmp_path / "xml_only.zip",
        {"processes/process.spold": "<dataset />"},
    )

    with pytest.raises(FlowkitDataFormatError, match="XML/SPOLD inputs are not supported"):
        load_bundle(str(archive_path))
