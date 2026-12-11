"""Moved to python -m traffic.training.run_experiments (forwarder kept until step 7)."""
import sys

from traffic.training.run_experiments import main

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--stage" in argv:  # old option name
        argv[argv.index("--stage")] = "--model"
    main(argv)
