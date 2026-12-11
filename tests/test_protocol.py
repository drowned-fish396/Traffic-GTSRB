import json
import subprocess

import pytest

from traffic.config import ROOT
from traffic.training.protocol import PROTOCOL, load_protocol, verify_frozen_hashes

BASELINE = "e880b02"  # commit that still has experiments/protocol.json


def test_protocol_yaml_equals_baseline_json_except_epochs_rule():
    try:
        old = json.loads(subprocess.check_output(
            ["git", "show", f"{BASELINE}:experiments/protocol.json"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL))
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("baseline commit not available")
    new = load_protocol(PROTOCOL)
    assert list(new) == list(old)
    assert [k for k in old if old[k] != new[k]] == ["epochs_rule"]
    assert old["epochs_rule"].startswith(new["epochs_rule"])


def test_frozen_hashes_match():
    assert verify_frozen_hashes() == []


def test_missing_field_rejected(tmp_path):
    bad = tmp_path / "p.yaml"
    bad.write_text("frozen: true\n")
    with pytest.raises(ValueError, match="missing fields"):
        load_protocol(bad)
