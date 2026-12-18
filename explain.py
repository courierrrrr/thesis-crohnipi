import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image

from train import CLASSES, DEFAULT_DATA, MODELS, build_transforms, load_df, setup_device

NAMES = {"resnet50": "ResNet-50", "efficientnet_b5": "EfficientNet-B5", "vit_b16": "ViT-B/16"}


def target_layer(model, model_key):
    if model_key == "resnet50":
        return model.layer4
    if model_key == "efficientnet_b5":
        return model.bn2
    return model.blocks[-1].norm1


class GradCAM:
    def __init__(self, model, model_key):
        self.model, self.model_key = model, model_key
        self.acts = self.grads = None
        target_layer(model, model_key).register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))

    def _to_map(self, t):
        if self.model_key != "vit_b16":
            return t
        t = t[:, self.model.num_prefix_tokens:]
        side = int(t.shape[1] ** 0.5)
        return t.reshape(t.shape[0], side, side, t.shape[2]).permute(0, 3, 1, 2)

    def __call__(self, x):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = torch.softmax(logits, 1)[0]
        cls = int(probs.argmax())
        logits[0, cls].backward()
        a, g = self._to_map(self.acts), self._to_map(self.grads)
        cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.detach().cpu().numpy(), cls, probs[cls].item()


def load_model(results, model_key, fold, img_size, device):
    ckpt = Path(results) / model_key / f"fold{fold}" / "best.pt"
    if not ckpt.exists():
        return None
    model = timm.create_model(MODELS[model_key], pretrained=False, num_classes=len(CLASSES),
                              **({"img_size": img_size} if model_key == "vit_b16" else {}))
    model.load_state_dict({k: v.float() for k, v in torch.load(ckpt, map_location="cpu").items()})
    return model.to(device).eval()


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(here / "results"))
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(here / "comparison" / "gradcam"))
    p.add_argument("--per-class", type=int, default=3)
    p.add_argument("--img-size", type=int, default=320)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = setup_device()

    df = load_df(args.data)
    examples = pd.concat([g.sample(min(args.per_class, len(g)), random_state=args.seed)
                          for c in CLASSES for g in [df[df["Label"] == c]]])
    keys = [k for k in MODELS if any((Path(args.results) / k).glob("fold*/best.pt"))]
    if not keys:
        raise SystemExit(f"Δεν βρέθηκαν best.pt στο {args.results}. Τρέξε πρώτα το train.py.")

    cams = {}
    for mk in keys:
        for fold, rows in examples.groupby("Fold"):
            model = load_model(args.results, mk, fold, args.img_size, device)
            if model is None:
                continue
            cfg = timm.data.resolve_data_config({}, model=model)
            _, eval_tf = build_transforms(args.img_size, cfg["mean"], cfg["std"])
            gc = GradCAM(model, mk)
            for name in rows["Frame name"]:
                img = Image.open(Path(args.data) / "imgs" / name).convert("RGB")
                cams[name, mk] = gc(eval_tf(img).unsqueeze(0).to(device))
            del model, gc
            torch.cuda.empty_cache()

    for label, rows in examples.groupby("Label", sort=False):
        names = rows["Frame name"].tolist()
        fig, axes = plt.subplots(len(names), 1 + len(keys), figsize=(3 * (1 + len(keys)), 3 * len(names)),
                                 squeeze=False)
        for r, name in enumerate(names):
            img = np.asarray(Image.open(Path(args.data) / "imgs" / name).convert("RGB")
                             .resize((args.img_size, args.img_size)))
            axes[r, 0].imshow(img)
            axes[r, 0].set_title(f"{name}\nπραγματική: {label}", fontsize=9)
            for c, mk in enumerate(keys, start=1):
                ax = axes[r, c]
                ax.imshow(img)
                if (name, mk) in cams:
                    cam, cls, prob = cams[name, mk]
                    ax.imshow(cam, cmap="jet", alpha=0.45)
                    ok = "✓" if CLASSES[cls] == label else "✗"
                    ax.set_title(f"{NAMES[mk]}\n{ok} πρόβλεψη {CLASSES[cls]} ({prob:.2f})", fontsize=9)
                else:
                    ax.set_title(f"{NAMES[mk]}\n(δεν υπάρχει best.pt)", fontsize=9)
        for ax in axes.flat:
            ax.axis("off")
        fig.tight_layout()
        safe = label.replace(">", "gt").replace("<", "lt")
        fig.savefig(out / f"gradcam_{safe}.png", dpi=150)
        plt.close(fig)
    print(f"Grad-CAM εικόνες: {out}")


if __name__ == "__main__":
    main()
