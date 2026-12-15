"""Build the 32x32 uint8 cache, the train/val split and a draft protocol.yaml.

Run from the repo root:
    python -m traffic.data.prepare
"""
import argparse
import json
import os
import re
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from tqdm import tqdm

from traffic.config import CACHE_DIR, ROOT
from traffic.gtsrb import CLASSES, NUM_CLASSES
from traffic.inference.preprocess import crop_resize
from traffic.gtsrb import IMAGE_SIZE, IMAGE_CHANNELS
from traffic.experiments.protocol import PROTOCOL, load_protocol

FILE_RE = re.compile(r"^(\d{5})_(\d{5})_(\d{5})\.png$")
SPLIT_SEED = 42
VAL_FRACTION = 0.2


def load_crop(data_root, path, w0, h0, x1, y1, x2, y2):
    """Load one image and crop/resize it with the shared function in preprocess.py."""
    img = Image.open(data_root / path)
    assert img.size == (w0, h0), f"size mismatch: {path}"
    return crop_resize(img, (x1, y1, x2, y2))


def load_split(data_root, csv_name):
    df = pd.read_csv(data_root / csv_name)
    cols = [df[c].to_numpy() for c in ["Path", "Width", "Height", "Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"]]
    imgs = np.empty((len(df), IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS), dtype=np.uint8)
    for i, args in enumerate(tqdm(zip(*cols), total=len(df), desc=csv_name)):
        imgs[i] = load_crop(data_root, *args)
    return df, imgs


def parse_tracks(df):
    classes, tracks = [], []
    for p in df.Path:
        m = FILE_RE.match(Path(p).name)
        assert m, f"unexpected file name: {p}"
        classes.append(int(m.group(1)))
        tracks.append(int(m.group(2)))
    return np.array(classes), np.array(tracks)


def make_split(y, track):
    """Per class, shuffle track ids and take max(1, round(0.2 * n_tracks)) as validation."""
    rng = np.random.default_rng(SPLIT_SEED)
    val_mask = np.zeros(len(y), dtype=bool)
    for c in range(NUM_CLASSES):
        tracks = np.unique(track[y == c])  # sorted
        n_val = max(1, round(VAL_FRACTION * len(tracks)))
        val_tracks = tracks[rng.permutation(len(tracks))[:n_val]]
        val_mask |= (y == c) & np.isin(track, val_tracks)
    return val_mask


def check(y, track, val_mask, y_test, n_test_png):
    n_trainval = len(y)
    assert n_trainval == 39209, n_trainval
    assert len(y_test) == 12630 and n_test_png == 12630, (len(y_test), n_test_png)

    pairs_val = set(zip(y[val_mask], track[val_mask]))
    pairs_train = set(zip(y[~val_mask], track[~val_mask]))
    assert not (pairs_val & pairs_train), "a (class, track) appears in both splits"

    assert set(y[~val_mask]) == set(range(NUM_CLASSES)), "class missing from train"
    assert set(y[val_mask]) == set(range(NUM_CLASSES)), "class missing from val"

    frames = pd.Series(list(zip(y, track))).value_counts()
    short = frames[frames != 30]
    assert len(short) == 1 and short.index[0][0] == 33 and short.iloc[0] == 29, short
    assert (y == 33).sum() == 689, (y == 33).sum()

    ratio = val_mask.mean()
    assert 0.15 <= ratio <= 0.22, ratio
    print(f"OK  trainval={n_trainval}  test={len(y_test)}")
    print(f"OK  no (class, track) overlap; all 43 classes in train and val")
    print(f"OK  all tracks have 30 frames except class 33 (689 images, one track with 29)")
    print(f"OK  val ratio = {ratio:.4f}  (train={int((~val_mask).sum())}, val={int(val_mask.sum())})")


def draw_samples(x, y, val_mask, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(5, 9, figsize=(13, 8.5))
    for ax in axes.ravel():
        ax.axis("off")
    for c in range(NUM_CLASSES):
        idx = rng.choice(np.where((y == c) & ~val_mask)[0])
        ax = axes.ravel()[c]
        ax.imshow(x[idx], interpolation="nearest")
        ax.set_title(f"{c}: " + "\n".join(textwrap.wrap(CLASSES[c][1], 20)), fontsize=6)
    fig.suptitle("GTSRB: one training sample per class (32x32 after ROI crop)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def write_protocol(path, mean, std, n_train, n_val, n_test):
    if path.exists() and yaml.safe_load(path.read_text()).get("frozen"):
        print(f"protocol.yaml is frozen, left untouched: {path}")
        return
    protocol = {
        "frozen": False,
        "input": {
            "size": IMAGE_SIZE,
            "crop": "Roi.X1/Y1/X2/Y2 with inclusive bottom-right corner: box=(X1, Y1, X2+1, Y2+1), clamped to the image",
            "resize": "direct resize to 32x32, no aspect ratio kept, no padding, PIL BILINEAR",
        },
        "normalize": {"mean": mean, "std": std, "computed_on": "train split only, pixels scaled to [0,1]"},
        "split": {
            "method": "group by (class, track); per class shuffle track ids, take max(1, round(0.2*n_tracks)) as val",
            "val_fraction": VAL_FRACTION,
            "seed": SPLIT_SEED,
            "n_train": n_train, "n_val": n_val, "n_test": n_test,
        },
        "augmentation": {
            "train_only": True,
            "translate_px": 3, "rotate_deg": 10,
            "brightness": [0.8, 1.2], "contrast": [0.8, 1.2],
            "flip": False,
            "implementation": "single random affine (translate+rotate) via affine_grid/grid_sample with border padding; brightness and contrast on [0,1] pixels then clamp to [0,1], then normalize",
        },
        "loss": "cross_entropy, no class weights",
        "batch_size": 128,
        "lr_schedule": "cosine annealing to 0, no warmup",
        "precision": "AMP, bf16 preferred (no GradScaler)",
        "weight_decay": {"adam": 0.0, "adamw": 1e-2, "sgd": 5e-4, "sgd_momentum": 0.9},
        "epochs": 30,
        "model_selection": "save weights of the epoch with the highest val accuracy; ties go to the earliest",
        "seeds": {"tuning": 0, "extra": [1, 2]},
        "reproducibility": "all seeds fixed, cudnn.benchmark=False, deterministic algorithms not enforced",
    }
    path.write_text(yaml.safe_dump(protocol, sort_keys=False, allow_unicode=True, width=1000))
    print(f"wrote draft {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=ROOT / "dataset" / "GTSRB")
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    args = ap.parse_args()

    df_tv, x_tv = load_split(args.data_root, "Train.csv")
    df_te, x_te = load_split(args.data_root, "Test.csv")
    y_tv_name, track = parse_tracks(df_tv)
    y_tv = df_tv.ClassId.to_numpy()
    assert (y_tv == y_tv_name).all(), "ClassId disagrees with file name"
    assert all(Path(p).parent.name == str(c) for p, c in zip(df_tv.Path, y_tv))
    y_te = df_te.ClassId.to_numpy()
    n_test_png = len([f for f in os.listdir(args.data_root / "Test") if f.endswith(".png")])

    val_mask = make_split(y_tv, track)
    check(y_tv, track, val_mask, y_te, n_test_png)

    split = pd.DataFrame({
        "Path": df_tv.Path, "ClassId": y_tv, "TrackId": track,
        "split": np.where(val_mask, "val", "train"),
    }).to_csv(index=False)
    split_path = ROOT / "experiments" / "split.csv"
    if PROTOCOL.exists() and load_protocol()["frozen"]:
        if split_path.read_text() != split:
            raise ValueError("refusing to change frozen split")
    else:
        split_path.parent.mkdir(exist_ok=True)
        split_path.write_text(split)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.cache_dir / "gtsrb32.npz",
        x_trainval=x_tv, y_trainval=y_tv.astype(np.int64), track_trainval=track.astype(np.int64),
        path_trainval=df_tv.Path.to_numpy().astype(str),
        x_test=x_te, y_test=y_te.astype(np.int64), path_test=df_te.Path.to_numpy().astype(str),
    )
    print(f"wrote {args.cache_dir / 'gtsrb32.npz'}")

    pix = x_tv[~val_mask].astype(np.float64) / 255.0
    mean = [round(float(v), 8) for v in pix.mean(axis=(0, 1, 2))]
    std = [round(float(v), 8) for v in pix.std(axis=(0, 1, 2))]
    print(f"train mean={mean} std={std}")
    write_protocol(PROTOCOL, mean, std,
                   int((~val_mask).sum()), int(val_mask.sum()), len(y_te))

    draw_samples(x_tv, y_tv, val_mask, ROOT / "docs" / "figures" / "samples.png")
    print("wrote docs/figures/samples.png")


if __name__ == "__main__":
    main()
