"""Train one experiment and write experiments/<model>/<exp-id>.json.

Model hyperparameters are command-line options generated from the model's declared parameters, e.g.
    python -m traffic.training.train --model simplecnn --exp-id S00 --optimizer adam --lr 1e-3 \
        --activation relu --width-mult 1.0 --blocks 3 --seed 0
    python -m traffic.training.train --model resnet18 --exp-id R01_s0 --stem cifar
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from traffic.config import CKPT_DIR, EXPERIMENTS_DIR
from traffic.data.augment import augment
from traffic.data.dataset import load_split, normalizer
from traffic.models import build_model, count_params, get_spec, model_names
from traffic.training.metrics import compute_metrics, evaluate_split
from traffic.training.optimizers import OPTIMIZERS, make_optimizer
from traffic.training.protocol import load_protocol

CORE_OPTIONS = {"model", "exp_id", "optimizer", "lr", "seed", "epochs", "device", "subset", "out_dir", "ckpt_dir"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def flag(name):
    return "--" + name.replace("_", "-")


def build_parser(model_name):
    """Core options plus one option per hyperparameter declared by the chosen model."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=model_name, choices=model_names())
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--optimizer", choices=OPTIMIZERS.names(), default="adam")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="default: protocol.yaml value")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--subset", type=int, default=0, help="smoke test: use only N training samples")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: experiments/<model>")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="default: <cache>/ckpt/<model>")
    for p in get_spec(model_name).params:
        if p.name in CORE_OPTIONS:
            raise ValueError(f"model {model_name}: hyperparameter {p.name!r} clashes with a core option")
        ap.add_argument(flag(p.name), dest=p.name, type=p.type, default=p.default,
                        choices=p.choices or None, required=p.required, help=p.help or None)
    return ap


def parse_args(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--model", default="simplecnn")
    known, _ = pre.parse_known_args(argv)
    if known.model not in model_names():
        sys.exit(f"unknown model {known.model!r}, available: {model_names()}")
    return build_parser(known.model).parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    spec = get_spec(args.model)
    cfg = {p.name: getattr(args, p.name) for p in spec.params}

    proto = load_protocol()
    epochs = args.epochs or proto["epochs"]
    out_dir = args.out_dir or EXPERIMENTS_DIR / args.model
    ckpt_dir = args.ckpt_dir or CKPT_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{args.exp_id}.json"
    if out_json.exists():
        sys.exit(f"{out_json} already exists, refusing to overwrite")

    dev = torch.device(args.device)
    set_seed(args.seed)
    data = {}
    for split in ("train", "val", "test"):
        data[f"x_{split}"], data[f"y_{split}"] = load_split(split, dev)
    if args.subset:
        data["x_train"], data["y_train"] = data["x_train"][:args.subset], data["y_train"][:args.subset]
        data["x_val"], data["y_val"] = data["x_val"][:args.subset], data["y_val"][:args.subset]
    norm = normalizer(proto, dev)
    amp_dtype = torch.bfloat16

    model = build_model(args.model, **cfg).to(dev)
    n_params = count_params(model)
    opt, wd = make_optimizer(args.optimizer, model.parameters(), args.lr, proto)
    bs = proto["batch_size"]
    n = len(data["x_train"])
    steps_per_epoch = math.ceil(n / bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=0.0)
    gen = torch.Generator(device=dev)
    gen.manual_seed(args.seed)

    history, best_acc, best_epoch, diverged = [], -1.0, -1, False
    ckpt_path = ckpt_dir / f"{args.exp_id}.pt"
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n, device=dev, generator=gen)
        loss_sum, correct = torch.zeros((), device=dev), torch.zeros((), device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = norm(augment(data["x_train"][idx].float() / 255.0, proto["augmentation"]))
            yb = data["y_train"][idx]
            with torch.autocast(dev.type, dtype=amp_dtype, enabled=dev.type == "cuda"):
                logits = model(xb)
            loss = F.cross_entropy(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.detach() * len(idx)
            correct += (logits.argmax(1) == yb).sum()
        lr_end = opt.param_groups[0]["lr"]
        train_loss, train_acc = loss_sum.item() / n, correct.item() / n
        val_loss, val_pred = evaluate_split(model, data["x_val"], data["y_val"], norm, amp_dtype)
        val_acc = (val_pred == data["y_val"]).float().mean().item()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        sec = time.time() - t0
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc, "lr": lr_end, "seconds": sec})
        print(f"[{args.exp_id}] ep {epoch:02d}/{epochs} train {train_loss:.4f}/{train_acc:.4f} "
              f"val {val_loss:.4f}/{val_acc:.4f} lr {lr_end:.2e} {sec:.1f}s", flush=True)
        if not math.isfinite(train_loss):
            diverged = True
            print(f"[{args.exp_id}] loss is not finite, stopping", flush=True)
            break
        if val_acc > best_acc:  # strict '>' keeps the earliest epoch on ties
            best_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), ckpt_path)
    total_sec = time.time() - t_start

    result = {
        "exp_id": args.exp_id, "model": args.model, "seed": args.seed,
        "config": {"optimizer": args.optimizer, "lr": args.lr, "weight_decay": wd,
                   "momentum": proto["weight_decay"]["sgd_momentum"] if args.optimizer == "sgd" else None,
                   "epochs": epochs, "batch_size": bs, **cfg},
        "params": n_params, "diverged": diverged, "protocol_frozen": proto["frozen"],
        "subset": args.subset, "best_epoch": best_epoch, "history": history,
        "total_train_seconds": total_sec, "ckpt": str(ckpt_path) if best_epoch > 0 else None,
    }
    if best_epoch > 0:
        model.load_state_dict(torch.load(ckpt_path, map_location=dev))
        _, pred = evaluate_split(model, data["x_val"], data["y_val"], norm, amp_dtype)
        result["val_metrics"] = compute_metrics(data["y_val"].cpu().numpy(), pred.cpu().numpy())
    out_json.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[{args.exp_id}] wrote {out_json}  best epoch {best_epoch}  val acc {best_acc:.4f}  total {total_sec:.0f}s")


if __name__ == "__main__":
    main()
