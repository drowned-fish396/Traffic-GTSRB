"""Metrics and validation/test inference shared by training and evaluation."""
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def compute_metrics(y_true, y_pred):
    out = {"accuracy": float(accuracy_score(y_true, y_pred))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        out[f"precision_{avg}"], out[f"recall_{avg}"], out[f"f1_{avg}"] = float(p), float(r), float(f)
    return out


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
