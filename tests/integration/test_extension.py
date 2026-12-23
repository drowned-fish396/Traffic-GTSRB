"""Exercise a fourth network in a separate checkout with only synthetic data."""

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import yaml

from traffic import ROOT


def test_two_file_extension(tmp_path):
    src = tmp_path / "src"
    shutil.copytree(ROOT / "src" / "traffic", src / "traffic", ignore=shutil.ignore_patterns("__pycache__"))
    (src / "traffic/models/tiny.py").write_text("""from paddle import nn
from traffic.models import Param, register_model

@register_model('tiny','Tiny',params=[Param('width',int,4)])
def tiny(width=4):
    return nn.Sequential(nn.Conv2D(3,width,3),nn.ReLU(),nn.AdaptiveAvgPool2D(1),nn.Flatten(),nn.Linear(width,43))
""")
    configs = tmp_path / "configs"
    (configs / "models").mkdir(parents=True)
    (configs / "models/tiny.yaml").write_text("""model: tiny
seeds: [3, 7]
defaults: {optimizer: adam, lr: 0.001}
experiments:
  X: {}
  Y: {width: 6}
""")
    proto = yaml.safe_load((ROOT / "configs/protocol.yaml").read_text())
    proto["epochs"] = 1
    (configs / "protocol.yaml").write_text(yaml.safe_dump(proto))
    exp = tmp_path / "experiments"
    exp.mkdir()
    (exp / "split.csv").write_text("Path,split\na,train\nb,train\nc,val\nd,val\n")
    data = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    np.savez(
        tmp_path / "gtsrb32.npz",
        path_trainval=list("abcd"),
        x_trainval=data,
        y_trainval=np.arange(4),
        x_test=data[:2],
        y_test=np.arange(2),
    )
    # Use a fresh interpreter so automatic registration, imports and artifact roots are real.
    code = """from traffic.cli import main
from traffic.experiments.protocol import write_frozen_hashes
from traffic import ROOT
from pathlib import Path
assert ROOT.resolve() == Path.cwd().resolve()
write_frozen_hashes()
main(['train','--model','tiny','--smoke'])
assert not (ROOT/'experiments/tiny').exists()
main(['run','--model','tiny'])
assert not (ROOT/'experiments/test_log.jsonl').exists()
assert (ROOT/'docs/model/tiny/validation/results.md').exists()
main(['evaluate','--model','tiny'])
main(['evaluate','--model','tiny'])
main(['report','--model','tiny'])
main(['compare'])
main(['package'])
main(['export'])
"""
    env = dict(
        os.environ,
        AI_TRAFFIC_CACHE=str(tmp_path),
        PYTHONPATH=str(src),
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=tmp_path, env=env)
    selected = json.loads((exp / "tiny/selection.json").read_text())
    assert len(selected["ranking"]) == 2
    log = [json.loads(line) for line in (exp / "test_log.jsonl").read_text().splitlines()]
    assert len(log) == 2 and {row["exp_id"] for row in log} == set(selected["exp_ids"])
    assert "Conv2D" in (tmp_path / "docs/model/tiny/README.md").read_text()
    assert (tmp_path / "docs/figures/tiny_test_recall.png").exists()
    assert (tmp_path / "models/tiny.onnx").exists()
    assert json.loads((tmp_path / "models/onnx_check.json").read_text())["all_passed"]
