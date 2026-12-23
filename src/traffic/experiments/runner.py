"""Run a validated matrix; preflight conflicts before starting the first run."""

import argparse

from traffic.experiments.config import available_models, load_matrix
from traffic.experiments.protocol import frozen_protocol


def main(argv=None):
    ap = argparse.ArgumentParser(prog="traffic run")
    ap.add_argument("--model", required=True, choices=available_models())
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    runs, defaults = load_matrix(args.model)
    ids = args.only or defaults
    if not set(ids) <= runs.keys() or len(set(ids)) != len(ids):
        ap.error("unknown or duplicate experiment ID")
    proto = frozen_protocol()
    recorded = {eid: run.recorded(proto) for eid, run in runs.items()}
    completed = {eid for eid, result in recorded.items() if result is not None}
    for eid in ids:
        run = runs[eid]
        if eid in completed:
            framework = recorded[eid].get("framework", "pytorch")
            print(f"skip {eid}: result exists, identical configuration ({framework})")
        else:
            print("run:", run)
            if not args.dry_run:
                from traffic.training.train import train

                train(run, proto)
                completed.add(eid)
    if args.dry_run:
        return
    if missing := runs.keys() - completed:
        print("Incomplete matrix; selection deferred:", sorted(missing))
        return
    from traffic.experiments.selection import select
    from traffic.reporting.model_doc import report

    select(args.model)
    report(args.model, validation_only=True)
