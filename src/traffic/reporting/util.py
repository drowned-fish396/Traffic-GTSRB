"""Small helpers shared by the document generators."""
import json
from pathlib import Path


def J(path):
    return json.loads(Path(path).read_text())
