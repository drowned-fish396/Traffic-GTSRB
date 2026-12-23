"""traffic.inference keeps the ONNX deployment environment independent of training libraries."""

import subprocess
import sys

FORBIDDEN = ("torch", "paddle", "pandas", "sklearn", "matplotlib", "yaml")
MODULES = (
    "traffic.cli",
    "traffic.demo.web_demo",
    "traffic.inference.predict",
    "traffic.gtsrb",
    "traffic.inference.preprocess",
    "traffic.inference.runtime",
)


def test_inference_does_not_import_training_libraries():
    code = (
        "import sys\n"
        f"import {', '.join(MODULES)}\n"
        "from traffic.inference.runtime import make_onnx_runner, model_names\n"
        "make_onnx_runner(model_names()[0])\n"
        f"bad = [m for m in {FORBIDDEN!r} if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
