import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASSES = ["N", "E", "O", "AU", "U3-10", "U>10", "S"]

MODELS = {
    "resnet50": "resnet50.tv2_in1k",
    "efficientnet_b5": "tf_efficientnet_b5.ns_jft_in1k",
    "vit_b16": "vit_base_patch16_224.augreg_in21k_ft_in1k",
}

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "DataCrohnIPI"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CrohnDataset(Dataset):
    def __init__(self, df, img_dir, transform):
        self.files = df["Frame name"].tolist()
        self.labels = df["y"].tolist()
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.img_dir / self.files[i]).convert("RGB")
        return self.transform(img), self.labels[i], self.files[i]


def build_transforms(img_size, mean, std):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf


def run_epoch(model, loader, device, criterion=None, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, probs, labels, names = 0.0, [], [], []
    use_amp = device.type == "cuda"
    model_time = 0.0

    for x, y, f in loader:
        t0 = time.time()
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y) if criterion is not None else None
        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        if loss is not None:
            total_loss += loss.item() * x.size(0)
        probs.append(torch.softmax(logits.float(), 1).detach().cpu())
        labels.append(y.cpu())
        names += list(f)

        if device.type == "cuda":
            torch.cuda.synchronize()
        model_time += time.time() - t0

    probs = torch.cat(probs).numpy()
    labels = torch.cat(labels).numpy()
    return total_loss / len(labels), probs, labels, names, model_time


@torch.no_grad()
def predict_tta(model, loader, device):
    model.eval()
    use_amp = device.type == "cuda"
    probs = []
    for x, _, _ in loader:
        x = x.to(device, non_blocking=True)
        p = 0
        for flip in (False, True):
            xf = torch.flip(x, dims=[3]) if flip else x
            for k in range(4):
                with torch.autocast(device.type, enabled=use_amp):
                    logits = model(torch.rot90(xf, k, dims=[2, 3]))
                p = p + torch.softmax(logits.float(), 1)
        probs.append((p / 8).cpu())
    return torch.cat(probs).numpy()


def compute_metrics(probs, labels):
    preds = probs.argmax(1)
    m = {
        "accuracy": accuracy_score(labels, preds),
        "balanced_accuracy": balanced_accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "weighted_f1": f1_score(labels, preds, average="weighted"),
        "per_class_f1": dict(zip(CLASSES, f1_score(labels, preds, average=None,
                                                   labels=range(len(CLASSES))).tolist())),
        "confusion_matrix": confusion_matrix(labels, preds, labels=range(len(CLASSES))).tolist(),
    }
    try:
        m["macro_auc_ovr"] = roc_auc_score(labels, probs, multi_class="ovr", average="macro",
                                           labels=range(len(CLASSES)))
    except ValueError:
        m["macro_auc_ovr"] = float("nan")

    y_bin = (labels != 0).astype(int)
    p_bin = 1.0 - probs[:, 0]
    pred_bin = (preds != 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_bin, pred_bin, labels=[0, 1]).ravel()
    m["binary"] = {
        "accuracy": accuracy_score(y_bin, pred_bin),
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "auc": roc_auc_score(y_bin, p_bin),
    }
    return m


def train_fold(args, model_key, test_fold, df, device):
    out_dir = Path(args.out) / model_key / f"fold{test_fold}"
    if (out_dir / "metrics.json").exists() and not args.overwrite:
        print(f"[{model_key} fold {test_fold}] υπάρχει ήδη, παραλείπεται")
        return
    if reuse_tuning_run(args, model_key, test_fold, out_dir):
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed + test_fold)

    trainval = df[df["Fold"] != test_fold]
    test_df = df[df["Fold"] == test_fold]
    train_df, val_df = train_test_split(trainval, test_size=0.1, stratify=trainval["y"],
                                        random_state=args.seed)

    model = timm.create_model(MODELS[model_key], pretrained=True, num_classes=len(CLASSES),
                              **({"img_size": args.img_size} if model_key == "vit_b16" else {}))
    model.to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    train_tf, eval_tf = build_transforms(args.img_size, cfg["mean"], cfg["std"])

    img_dir = Path(args.data) / "imgs"
    loader_kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
                     persistent_workers=args.workers > 0)
    train_dl = DataLoader(CrohnDataset(train_df, img_dir, train_tf), batch_size=args.batch_size,
                          shuffle=True, drop_last=True, **loader_kw)
    val_dl = DataLoader(CrohnDataset(val_df, img_dir, eval_tf), batch_size=args.batch_size * 2, **loader_kw)
    test_dl = DataLoader(CrohnDataset(test_df, img_dir, eval_tf), batch_size=args.batch_size * 2, **loader_kw)

    counts = np.bincount(train_df["y"], minlength=len(CLASSES))
    weights = torch.tensor(len(train_df) / (len(CLASSES) * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)

    lr = get_lr(args, model_key)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, epochs=args.epochs,
                                                    steps_per_epoch=1, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best_f1, best_epoch, best_state, history = -1.0, 0, None, []
    first_epoch, prev_time = 1, 0.0
    ckpt_path = out_dir / "last.pt"
    if ckpt_path.exists() and not args.overwrite:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        best_f1, best_epoch, best_state, history = ck["best_f1"], ck["best_epoch"], ck["best_state"], ck["history"]
        first_epoch, prev_time = ck["epoch"] + 1, ck["train_time"]
        set_rng_state(ck["rng"])
        print(f"[{model_key} fold {test_fold}] συνέχεια από το epoch {first_epoch}")

    start = time.time() - prev_time
    stopped = first_epoch > 1 and first_epoch - 1 - best_epoch >= args.patience
    for epoch in range(first_epoch, args.epochs + 1):
        if stopped:
            break
        t_ep = time.time()
        tr_loss, tr_probs, tr_y, _, _ = run_epoch(model, train_dl, device, criterion, optimizer, scaler)
        va_loss, va_probs, va_y, _, _ = run_epoch(model, val_dl, device, criterion)
        scheduler.step()
        va_f1 = f1_score(va_y, va_probs.argmax(1), average="macro")
        ep_sec = time.time() - t_ep
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                        "train_acc": accuracy_score(tr_y, tr_probs.argmax(1)),
                        "val_acc": accuracy_score(va_y, va_probs.argmax(1)), "val_macro_f1": va_f1,
                        "epoch_sec": ep_sec})
        print(f"[{model_key} fold {test_fold}] epoch {epoch:02d}  train_loss {tr_loss:.3f}  "
              f"val_loss {va_loss:.3f}  val_macroF1 {va_f1:.3f}  ({ep_sec:.0f}s, {time.strftime('%H:%M')})")

        if va_f1 > best_f1:
            best_f1, best_epoch = va_f1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= args.patience:
            print(f"early stopping (καλύτερο epoch: {best_epoch})")
            stopped = True
        save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                     "best_f1": best_f1, "best_epoch": best_epoch, "best_state": best_state,
                     "history": history, "epoch": epoch, "train_time": time.time() - start,
                     "rng": get_rng_state()}, ckpt_path)
    train_time = time.time() - start

    model.load_state_dict(best_state)
    _, te_probs, te_y, te_names, te_time = run_epoch(model, test_dl, device)
    infer_ms = te_time / len(te_y) * 1000

    metrics = compute_metrics(te_probs, te_y)
    tta_probs = predict_tta(model, test_dl, device)
    metrics["tta"] = {k: v for k, v in compute_metrics(tta_probs, te_y).items()
                      if k not in ("per_class_f1", "confusion_matrix")}
    metrics.update({
        "model": model_key, "timm_name": MODELS[model_key], "test_fold": test_fold,
        "lr": lr, "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
        "train_time_sec": train_time, "inference_ms_per_image": infer_ms,
        "params_millions": sum(p.numel() for p in model.parameters()) / 1e6,
        "args": vars(args),
    })
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    pred_df = pd.DataFrame(te_probs, columns=[f"p_{c}" for c in CLASSES])
    pred_df.insert(0, "pred", [CLASSES[i] for i in te_probs.argmax(1)])
    pred_df.insert(0, "true", [CLASSES[i] for i in te_y])
    pred_df.insert(0, "frame", te_names)
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    tta_df = pd.DataFrame(tta_probs, columns=[f"p_{c}" for c in CLASSES])
    tta_df.insert(0, "pred", [CLASSES[i] for i in tta_probs.argmax(1)])
    tta_df.insert(0, "true", [CLASSES[i] for i in te_y])
    tta_df.insert(0, "frame", te_names)
    tta_df.to_csv(out_dir / "predictions_tta.csv", index=False)
    if not args.no_save_weights:
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in best_state.items()},
                   out_dir / "best.pt")
    ckpt_path.unlink(missing_ok=True)

    print(f"[{model_key} fold {test_fold}] TEST  acc {metrics['accuracy']:.3f}  "
          f"bal_acc {metrics['balanced_accuracy']:.3f}  macroF1 {metrics['macro_f1']:.3f}  "
          f"binaryAUC {metrics['binary']['auc']:.3f}  |  με TTA: macroF1 {metrics['tta']['macro_f1']:.3f}")
    return metrics


def get_rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save_atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def reuse_tuning_run(args, model_key, test_fold, out_dir):
    import shutil
    lr = get_lr(args, model_key)
    src = Path(__file__).resolve().parent / "results_lr_tuning" / f"lr_{lr:g}" / model_key / f"fold{test_fold}"
    if args.overwrite or not (src / "metrics.json").exists():
        return False
    old = json.loads((src / "metrics.json").read_text())["args"]
    same = ["data", "img_size", "epochs", "patience", "batch_size", "weight_decay",
            "label_smoothing", "seed"]
    if any(old.get(k) != getattr(args, k) for k in same):
        return False
    shutil.copytree(src, out_dir, dirs_exist_ok=True)
    print(f"[{model_key} fold {test_fold}] αντιγράφηκε από το tune_lr.py (lr {lr:g}), δεν ξανατρέχει")
    return True


def get_lr(args, model_key):
    if args.lr is not None:
        return args.lr
    choice = Path(__file__).resolve().parent / "lr_choice.json"
    if choice.exists():
        return json.loads(choice.read_text()).get(model_key, 1e-4)
    return 1e-4


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="all", choices=[*MODELS, "all"])
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--img-size", type=int, default=320)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=None,
                   help="αν δεν δοθεί: από το lr_choice.json (tune_lr.py), αλλιώς 1e-4")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-save-weights", action="store_true",
                   help="να μη σωθούν τα βάρη best.pt (χρειάζονται για το explain.py)")
    p.add_argument("--overwrite", action="store_true")
    return p


def setup_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.version.hip is not None:
        if not sys.prefix.isascii():
            raise SystemExit("Τρέξε το train.py από φάκελο χωρίς ελληνικά, δες το README.")
        torch.backends.cudnn.enabled = False

    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else
                                 "  -- ΠΡΟΣΟΧΗ: χωρίς GPU η εκπαίδευση θα είναι πολύ αργή"))
    return device


def load_df(data_dir):
    df = pd.read_csv(Path(data_dir) / "CrohnIPI_description.csv")
    df["y"] = df["Label"].map({c: i for i, c in enumerate(CLASSES)})
    assert df["y"].notna().all(), "άγνωστη ετικέτα στο CSV"
    return df


def main():
    args = build_parser().parse_args()
    device = setup_device()
    df = load_df(args.data)

    model_keys = list(MODELS) if args.model == "all" else [args.model]
    for mk in model_keys:
        for fold in args.folds:
            train_fold(args, mk, fold, df, device)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
