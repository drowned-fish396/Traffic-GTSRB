"""Generate docs/dataset.md and docs/model/<model>/README.md. All numbers come from data, never typed by hand.

    python -m traffic.reporting.docs
"""
import traffic.reporting.model_docs  # noqa: F401  (registers the per-model generators)
from traffic.config import ROOT
from traffic.reporting import dataset_doc
from traffic.reporting.doc_registry import MODEL_DOCS


def main():
    (ROOT / "docs" / "dataset.md").write_text(dataset_doc.render())
    print("wrote docs/dataset.md")
    for name in MODEL_DOCS.names():
        doc = MODEL_DOCS.get(name)
        if not all((ROOT / "experiments" / name / f).exists() for f in doc.requires):
            continue
        out = ROOT / "docs" / "model" / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "README.md").write_text(doc.render())
        print(f"wrote docs/model/{name}/README.md")


if __name__ == "__main__":
    main()
