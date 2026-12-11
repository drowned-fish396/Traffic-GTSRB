"""Run the experiment matrix; experiments with an existing result JSON are skipped (resumable).

    python src/run_experiments.py --stage simplecnn          # S01..S10
    python src/run_experiments.py --stage simplecnn --only S00
    python src/run_experiments.py --stage resnet18           # 7 configs x seeds 0,1,2 = 21 runs
    python src/run_experiments.py --stage resnet18 --only R01_s0
    python src/run_experiments.py --stage vgg11bn            # 6 configs x seeds 0,1,2 = 18 runs
F1 and F2 (seeds 1 and 2 of the best simplecnn configuration S00) are run with --only F1 F2.
resnet18 and vgg11bn experiment ids are <config>_s<seed>, e.g. R01_s0, V00_s0.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent

BASE = dict(optimizer="adam", lr=1e-3, activation="relu", width_mult=1.0, blocks=3, seed=0)

MATRIX = {
    "simplecnn": {
        "S00": {},
        "S01": dict(lr=1e-2),
        "S02": dict(lr=1e-4),
        "S03": dict(optimizer="sgd", lr=0.05),
        "S04": dict(optimizer="adamw"),
        "S05": dict(activation="leakyrelu"),
        "S06": dict(activation="gelu"),
        "S07": dict(width_mult=0.5),
        "S08": dict(width_mult=2.0),
        "S09": dict(blocks=2),
        "S10": dict(blocks=4),
        # S11: every factor's best value is the baseline (Step 7 rule), so it equals S00
        "S11": {},
        # N3: best configuration is S00 (Adam baseline); F1 and F2 repeat it with seeds 1 and 2
        "F1": dict(seed=1),
        "F2": dict(seed=2),
    },
}
DEFAULT_STAGE_IDS = {"simplecnn": [f"S{i:02d}" for i in range(1, 11)]}  # S00 was run by hand at Step 5, S11 is run with --only S11 after N2

# multi-seed stages: every config is run with each of these seeds, experiment id = <config>_s<seed>
SEEDS = (0, 1, 2)
CONFIGS = {
    "resnet18": {
        "R00": dict(stem="orig", optimizer="adam", lr=1e-3),
        "R01": dict(stem="cifar", optimizer="adam", lr=1e-3),
        "R02": dict(stem="cifar", optimizer="adam", lr=3e-4),
        "R03": dict(stem="cifar", optimizer="adamw", lr=1e-3),
        "R04": dict(stem="cifar", optimizer="adamw", lr=3e-4),
        "R05": dict(stem="cifar", optimizer="sgd", lr=0.05),
        "R06": dict(stem="cifar", optimizer="sgd", lr=0.01),
    },
    "vgg11bn": {
        "V00": dict(optimizer="adam", lr=1e-3),
        "V01": dict(optimizer="adam", lr=3e-4),
        "V02": dict(optimizer="adamw", lr=1e-3),
        "V03": dict(optimizer="adamw", lr=3e-4),
        "V04": dict(optimizer="sgd", lr=0.05),
        "V05": dict(optimizer="sgd", lr=0.01),
    },
}
for _stage, _cfgs in CONFIGS.items():
    MATRIX[_stage] = {f"{c}_s{s}": {**kw, "seed": s} for c, kw in _cfgs.items() for s in SEEDS}
    DEFAULT_STAGE_IDS[_stage] = list(MATRIX[_stage])  # all runs, in config order


def build_cmd(stage, exp_id, cfg):
    cmd = [sys.executable, str(SRC / "train.py"), "--model", stage, "--exp-id", exp_id,
           "--optimizer", cfg["optimizer"], "--lr", str(cfg["lr"]), "--seed", str(cfg["seed"])]
    if stage == "simplecnn":
        cmd += ["--activation", cfg["activation"], "--width-mult", str(cfg["width_mult"]), "--blocks", str(cfg["blocks"])]
    elif stage == "resnet18":
        cmd += ["--stem", cfg["stem"]]
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=sorted(MATRIX))
    ap.add_argument("--only", nargs="+", help="run only these experiment ids")
    args = ap.parse_args()

    ids = args.only or DEFAULT_STAGE_IDS[args.stage]
    for exp_id in ids:
        if exp_id not in MATRIX[args.stage]:
            sys.exit(f"unknown experiment id {exp_id}")
        if (ROOT / "experiments" / args.stage / f"{exp_id}.json").exists():
            print(f"skip {exp_id}: result exists")
            continue
        cfg = {**(BASE if args.stage == "simplecnn" else {}), **MATRIX[args.stage][exp_id]}
        cmd = build_cmd(args.stage, exp_id, cfg)
        print("run:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)  # a diverged run still exits 0 and is recorded as such


if __name__ == "__main__":
    main()
