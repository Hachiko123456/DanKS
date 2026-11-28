"""The standalone Kaggle entry must handle both ZIP and platform expansion."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest


@pytest.fixture
def entry():
    source=Path(__file__).parents[1]/"kaggle/cpu_evaluation.py"
    spec=importlib.util.spec_from_file_location("cpu_entry_tests",source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


@pytest.fixture
def expanded(entry,tmp_path):
    source=tmp_path/"input"/"dataset";source.mkdir(parents=True)
    data=b'{"schema":"test"}'
    (source/"config.json").write_bytes(data)
    manifest=json.dumps({"schema":"danks_cpu_payload_manifest_v1","files":{"config.json":hashlib.sha256(data).hexdigest()}}).encode()
    (source/"payload_manifest.json").write_bytes(manifest)
    entry.MANIFEST_SHA256=hashlib.sha256(manifest).hexdigest()
    return source


def test_kaggle_expanded_dataset_is_copied_and_reverified(entry,expanded,tmp_path):
    output,mode=entry.load_payload(expanded.parent,tmp_path/"working")
    assert mode=="expanded"
    assert (output/"config.json").read_bytes()==(expanded/"config.json").read_bytes()


@pytest.mark.parametrize("change",["tamper","missing","unknown"])
def test_expanded_manifest_fails_closed(entry,expanded,tmp_path,change):
    if change=="tamper":(expanded/"config.json").write_bytes(b"changed")
    elif change=="missing":(expanded/"config.json").unlink()
    else:(expanded/"extra.py").write_text("secret=1",encoding="utf-8")
    with pytest.raises(ValueError):entry.load_payload(expanded.parent,tmp_path/"working")
    assert not (tmp_path/"working").exists()


def test_original_archive_mode_still_works(entry,expanded,tmp_path):
    archive=tmp_path/"input"/"payload.zip"
    with zipfile.ZipFile(archive,"w") as z:
        for p in expanded.iterdir():z.write(p,p.name)
    entry.PAYLOAD_SHA256=entry.digest(archive)
    output,mode=entry.load_payload(archive.parent,tmp_path/"working")
    assert mode=="archive" and (output/"config.json").is_file()


def test_expanded_mode_never_overwrites_existing_results(entry,expanded,tmp_path):
    output=tmp_path/"working";output.mkdir();marker=output/"keep";marker.write_bytes(b"keep")
    with pytest.raises(ValueError,match="fresh"):entry.load_payload(expanded.parent,output)
    assert marker.read_bytes()==b"keep"
