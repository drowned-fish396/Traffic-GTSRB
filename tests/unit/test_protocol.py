import pytest

from traffic.experiments.protocol import load_protocol, verify_frozen_hashes


def test_frozen_hashes_match():
    assert verify_frozen_hashes() == []


def test_missing_field_rejected(tmp_path):
    bad = tmp_path / "p.yaml"
    bad.write_text("frozen: true\n")
    with pytest.raises(ValueError, match="missing fields"):
        load_protocol(bad)
