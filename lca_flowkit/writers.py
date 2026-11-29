"""Archive writers for reduced JSON-LD outputs.

These writers are intentionally conservative.  They do not rebuild a database
from scratch; they copy the original archive entries and replace only the
process payloads that the reducer has explicitly filtered.
"""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .models import DatasetBundle


def write_jsonld_reduced_zip(bundle: DatasetBundle, output_zip: str | Path, process_updates: dict[str, dict]) -> str:
    """Write a new JSON-LD ZIP while replacing only the changed process files.

    Every untouched entry is written back byte-for-byte from the original
    archive snapshot stored in ``bundle.entries``.  This makes preservation
    behaviour easy to reason about during audit.
    """
    target = Path(output_zip)
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for entry in bundle.entries:
            if entry.object_type == "process" and entry.path in process_updates:
                archive.writestr(entry.path, json.dumps(process_updates[entry.path], indent=2, sort_keys=True))
            else:
                archive.writestr(entry.path, entry.raw_bytes)
    return str(target)
