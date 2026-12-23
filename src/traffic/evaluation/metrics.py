"""Metrics and validation/test inference shared by training and evaluation."""
import paddle
import paddle.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def compute_metrics(y_true, y_pred):
    out = {"accuracy": float(accuracy_score(y_true, y_pred))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        out[f"precision_{avg}"], out[f"recall_{avg}"], out[f"f1_{avg}"] = float(p), float(r), float(f)
    return out


@paddle.no_grad()
def evaluate_split(model, x_u8, y, norm, amp_dtype, bs=1024):
    model.eval()
    loss_sum, preds = 0.0, []
    for i in range(0, len(x_u8), bs):
        xb = norm(x_u8[i:i + bs].astype("float32") / 255.0)
        with paddle.amp.auto_cast(enable=amp_dtype is not None, dtype=amp_dtype or "bfloat16"):
            logits = model(xb)
        loss_sum += F.cross_entropy(logits.astype("float32"), y[i:i + bs], reduction="sum").item()
        preds.append(logits.astype("float32").argmax(axis=1))
    pred = paddle.concat(preds)
    return loss_sum / len(x_u8), pred
