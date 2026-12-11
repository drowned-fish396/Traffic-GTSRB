"""Run the experiment matrix of a model; experiments with an existing result JSON are skipped (resumable).

    python -m traffic.training.run_experiments --model simplecnn          # S01..S10
    python -m traffic.training.run_experiments --model simplecnn --only S00
    python -m traffic.training.run_experiments --model resnet18           # every config x every seed
    python -m traffic.training.run_experiments --model resnet18 --only R01_s0
    python -m traffic.training.run_experiments --model vgg11bn --dry-run  # print the commands only
"""
import argparse
import subprocess
import sys

from traffic.config import EXPERIMENTS_DIR
from traffic.training.experiments import available_models, build_cmd, load_matrix


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=available_models())
    ap.add_argument("--only", nargs="+", help="run only these experiment ids")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args = ap.parse_args(argv)

    runs, default_ids = load_matrix(args.model)
    for exp_id in args.only or default_ids:
        if exp_id not in runs:
            sys.exit(f"unknown experiment id {exp_id}")
        if (EXPERIMENTS_DIR / args.model / f"{exp_id}.json").exists():
            print(f"skip {exp_id}: result exists")
            continue
        cmd = build_cmd(args.model, exp_id, runs[exp_id])
        print("run:", " ".join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)  # a diverged run still exits 0 and is recorded as such


if __name__ == "__main__":
    main()
