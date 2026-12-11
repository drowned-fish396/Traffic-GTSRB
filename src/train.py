"""Train one experiment and write experiments/<model>/<exp-id>.json.

Example:
    python src/train.py --model simplecnn --exp-id S00 --optimizer adam --lr 1e-3 \
        --activation relu --width-mult 1.0 --blocks 3 --seed 0 --epochs 30
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CKPT_DIR, ROOT, augment, compute_metrics, load_data, load_protocol,  # noqa: E402
                    normalizer, set_seed)
from models import build_model, count_params  # noqa: E402


def make_optimizer(name, params, lr, proto):
    wd = proto["weight_decay"]
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd["adam"]), wd["adam"]
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd["adamw"]), wd["adamw"]
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=wd["sgd_momentum"], weight_decay=wd["sgd"]), wd["sgd"]
    raise ValueError(name)


@torch.no_grad()
def evaluate_split(model, x_u8, y, norm, amp_dtype, bs=1024):
    model.eval()
    loss_sum, preds = 0.0, []
    for i in range(0, len(x_u8), bs):
        xb = norm(x_u8[i:i + bs].float() / 255.0)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=xb.is_cuda):
            logits = model(xb)
        loss_sum += F.cross_entropy(logits.float(), y[i:i + bs], reduction="sum").item()
        preds.append(logits.argmax(1))
    pred = torch.cat(preds)
    return loss_sum / len(x_u8), pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="simplecnn")
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--optimizer", choices=["adam", "adamw", "sgd"], default="adam")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--activation", default="relu")
    ap.add_argument("--stem", default=None, choices=["cifar", "orig"], help="resnet18 only")
    ap.add_argument("--width-mult", type=float, default=1.0)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="default: protocol.json value")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--subset", type=int, default=0, help="smoke test: use only N training samples")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: experiments/<model>")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="default: ~/ai-traffic-cache/ckpt/<model>")
    args = ap.parse_args()

    proto = load_protocol()
    epochs = args.epochs or proto["epochs"]
    out_dir = args.out_dir or ROOT / "experiments" / args.model
    ckpt_dir = args.ckpt_dir or CKPT_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{args.exp_id}.json"
    if out_json.exists():
        sys.exit(f"{out_json} already exists, refusing to overwrite")

    dev = torch.device(args.device)
    set_seed(args.seed)
    data = load_data(dev)
    if args.subset:
        data["x_train"], data["y_train"] = data["x_train"][:args.subset], data["y_train"][:args.subset]
        data["x_val"], data["y_val"] = data["x_val"][:args.subset], data["y_val"][:args.subset]
    norm = normalizer(proto, dev)
    amp_dtype = torch.bfloat16

    if args.model == "simplecnn":
        cfg = {"width_mult": args.width_mult, "blocks": args.blocks, "activation": args.activation}
    elif args.model == "resnet18":  # only the stem is configurable
        assert args.stem, "--stem is required for resnet18"
        cfg = {"stem": args.stem}
    else:  # vgg11bn: fixed architecture, nothing to configure
        cfg = {}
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
