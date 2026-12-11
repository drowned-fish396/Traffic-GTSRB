"""Moved to python -m traffic.training.train (forwarder kept until step 7)."""
from traffic.training.metrics import evaluate_split  # noqa: F401
from traffic.training.train import main

if __name__ == "__main__":
    main()
