"""Train one experiment and write experiments/<model>/<exp-id>.json.

Model hyperparameters are command-line options generated from the model's declared parameters, e.g.
    traffic train --model simplecnn --exp-id S00 --optimizer adam --lr 1e-3 \
        --activation relu --width-mult 1.0 --blocks 3 --seed 0
    traffic train --model resnet18 --exp-id R01_s0 --stem cifar
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import paddle
import paddle.nn.functional as F

from traffic.config import CKPT_DIR, EXPERIMENTS_DIR
from traffic.data.augment import augment
from traffic.data.dataset import load_split, normalizer
from traffic.evaluation.metrics import compute_metrics, evaluate_split
from traffic.experiments.config import available_models, load_matrix, make_run, read_config
from traffic.experiments.protocol import frozen_protocol
from traffic.models import build_model, count_params, get_spec, model_names
from traffic.training.optimizers import OPTIMIZERS, make_optimizer

CORE_OPTIONS = {"model", "exp_id", "optimizer", "lr", "seed", "device", "smoke"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    paddle.seed(seed)
    if paddle.is_compiled_with_cuda():
        paddle.set_flags({"FLAGS_cudnn_exhaustive_search": False})


def flag(name):
    return "--" + name.replace("_", "-")


def build_parser(model_name, defaults):
    """Core options plus one option per hyperparameter declared by the chosen model."""
    ap = argparse.ArgumentParser(
        prog="traffic train", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", default=model_name, choices=model_names())
    ap.add_argument("--exp-id")
    ap.add_argument("--smoke", action="store_true", help="temporary one-epoch check")
    ap.add_argument("--optimizer", choices=OPTIMIZERS.names(), default=defaults.get("optimizer", "adam"))
    ap.add_argument("--lr", type=float, default=defaults.get("lr", 1e-3))
    ap.add_argument("--seed", type=int, default=defaults.get("seed", 0))
    ap.add_argument("--device", default="gpu" if paddle.device.cuda.device_count() else "cpu")
    for p in get_spec(model_name).params:
        if p.name in CORE_OPTIONS:
            raise ValueError(f"model {model_name}: hyperparameter {p.name!r} clashes with a core option")
        ap.add_argument(
            flag(p.name),
            dest=p.name,
            type=p.type,
            default=defaults.get(p.name, p.default),
            choices=p.choices or None,
            required=p.required and p.name not in defaults,
            help=p.help or None,
        )
    return ap


def parse_args(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--model", default="simplecnn")
    pre.add_argument("--exp-id")
    known, _ = pre.parse_known_args(argv)
    if known.model not in model_names():
        sys.exit(f"unknown model {known.model!r}, available: {model_names()}")
    defaults = {}
    if known.model in available_models():
        runs, _ = load_matrix(known.model)
        if known.exp_id in runs:
            selected = runs[known.exp_id]
            defaults = {
                **selected.model_params,
                "optimizer": selected.optimizer,
                "lr": selected.lr,
                "seed": selected.seed,
            }
        else:
            defaults = read_config(known.model).get("defaults", {})
    return build_parser(known.model, defaults).parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.smoke and not args.exp_id:
        raise ValueError("--exp-id is required for formal training")
    eid = args.exp_id or "smoke"
    params = {p.name: getattr(args, p.name) for p in get_spec(args.model).params}
    run = make_run(args.model, eid, eid, args.seed, dict(optimizer=args.optimizer, lr=args.lr, **params))
    proto = frozen_protocol()
    if args.smoke:
        with TemporaryDirectory(prefix="traffic-smoke-") as tmp:
            train(run, proto, args.device, Path(tmp))
    else:
        train(run, proto, args.device)


def train(run, proto, device=None, smoke_dir=None):
    cfg = run.model_params
    epochs = 1 if smoke_dir else proto["epochs"]
    subset = 256 if smoke_dir else 0
    out_dir = smoke_dir or EXPERIMENTS_DIR / run.model
    ckpt_dir = smoke_dir or CKPT_DIR / run.model
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{run.exp_id}.json"
    if not smoke_dir and run.recorded(proto) is not None:
        raise ValueError(f"{out_json} already exists, refusing to overwrite")
    dev = (device or ("gpu" if paddle.device.cuda.device_count() else "cpu")).replace("cuda", "gpu", 1)
    paddle.set_device(dev)
    set_seed(run.seed)
    data = {}
    for split in ("train", "val"):
        data[f"x_{split}"], data[f"y_{split}"] = load_split(split, dev)
    if subset:
        data["x_train"], data["y_train"] = data["x_train"][:subset], data["y_train"][:subset]
        data["x_val"], data["y_val"] = data["x_val"][:subset], data["y_val"][:subset]
    norm = normalizer(proto, dev)
    amp_dtype = "bfloat16" if dev.startswith("gpu") and paddle.amp.is_bfloat16_supported() else None

    model = build_model(run.model, **cfg)
    n_params = count_params(model)
    bs = proto["batch_size"]
    n = len(data["x_train"])
    steps_per_epoch = math.ceil(n / bs)
    sched = paddle.optimizer.lr.CosineAnnealingDecay(
        learning_rate=run.lr, T_max=epochs * steps_per_epoch, eta_min=0.0
    )
    opt, _ = make_optimizer(run.optimizer, model.parameters(), sched, proto)

    history, best_acc, best_epoch, diverged = [], -1.0, -1, False
    ckpt_path = ckpt_dir / f"{run.exp_id}.pdparams"
    if ckpt_path.exists():
        raise ValueError(f"refusing to overwrite checkpoint {ckpt_path}")
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = paddle.randperm(n)
        loss_sum, correct = paddle.zeros([], dtype="float32"), paddle.zeros([], dtype="int64")
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            xb = norm(augment(data["x_train"][idx].astype("float32") / 255.0, proto["augmentation"]))
            yb = data["y_train"][idx]
            with paddle.amp.auto_cast(enable=amp_dtype is not None, dtype=amp_dtype or "bfloat16"):
                logits = model(xb)
            loss = F.cross_entropy(logits.astype("float32"), yb)
            opt.clear_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.detach() * len(idx)
            correct += (logits.astype("float32").argmax(axis=1) == yb).astype("int64").sum()
        lr_end = opt.get_lr()
        train_loss, train_acc = loss_sum.item() / n, correct.item() / n
        val_loss, val_pred = evaluate_split(model, data["x_val"], data["y_val"], norm, amp_dtype)
        val_acc = (val_pred == data["y_val"]).astype("float32").mean().item()
        if dev.startswith("gpu"):
            paddle.device.cuda.synchronize()
        sec = time.time() - t0
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": lr_end,
                "seconds": sec,
            }
        )
        print(
            f"[{run.exp_id}] ep {epoch:02d}/{epochs} train {train_loss:.4f}/{train_acc:.4f} "
            f"val {val_loss:.4f}/{val_acc:.4f} lr {lr_end:.2e} {sec:.1f}s",
            flush=True,
        )
        if not math.isfinite(train_loss):
            diverged = True
            print(f"[{run.exp_id}] loss is not finite, stopping", flush=True)
            break
        if val_acc > best_acc:  # strict '>' keeps the earliest epoch on ties
            best_acc, best_epoch = val_acc, epoch
            paddle.save(model.state_dict(), str(ckpt_path))
    total_sec = time.time() - t_start

    result = {
        "exp_id": run.exp_id,
        "model": run.model,
        "framework": "paddlepaddle",
        "precision": amp_dtype or "float32",
        "seed": run.seed,
        "config": {**run.settings(proto), "epochs": epochs},
        "params": n_params,
        "diverged": diverged,
        "protocol_frozen": proto["frozen"],
        "subset": subset,
        "best_epoch": best_epoch,
        "history": history,
        "total_train_seconds": total_sec,
        "ckpt": str(Path("ckpt") / run.model / ckpt_path.name) if best_epoch > 0 else None,
    }
    if best_epoch > 0:
        model.set_state_dict(paddle.load(str(ckpt_path)))
        _, pred = evaluate_split(model, data["x_val"], data["y_val"], norm, amp_dtype)
        result["val_metrics"] = compute_metrics(data["y_val"].cpu().numpy(), pred.cpu().numpy())
    if smoke_dir:
        if diverged:
            raise ValueError("smoke run diverged")
        print("smoke passed; no formal artifacts")
        return
    out_json.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"[{run.exp_id}] wrote {out_json}  best epoch {best_epoch}  val acc {best_acc:.4f}  total {total_sec:.0f}s"
    )
