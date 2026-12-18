import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve

CLASSES = ["N", "E", "O", "AU", "U3-10", "U>10", "S"]
NAMES = {"resnet50": "ResNet-50", "efficientnet_b5": "EfficientNet-B5", "vit_b16": "ViT-B/16"}
FAMILY = {"resnet50": "CNN", "efficientnet_b5": "CNN", "vit_b16": "Transformer"}
METRICS = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "macro_auc_ovr",
           "binary_accuracy", "binary_sensitivity", "binary_specificity", "binary_auc"]


def load(results_dir):
    rows, cms, per_class, histories = [], {}, [], {}
    for f in sorted(Path(results_dir).glob("*/fold*/metrics.json")):
        m = json.loads(f.read_text())
        row = {"model": m["model"], "fold": m["test_fold"]}
        row.update({k: m[k] for k in METRICS if k in m})
        row.update({f"binary_{k}": v for k, v in m["binary"].items()})
        row.update({k: m[k] for k in ["params_millions", "inference_ms_per_image",
                                      "train_time_sec", "best_epoch"]})
        row["lr"] = m.get("lr", m["args"].get("lr"))
        if "tta" in m:
            t = m["tta"]
            row.update({f"tta_{k}": t[k] for k in METRICS if k in t})
            row.update({f"tta_binary_{k}": v for k, v in t["binary"].items()})
        rows.append(row)
        cms[m["model"]] = cms.get(m["model"], 0) + np.array(m["confusion_matrix"])
        per_class.append({"model": m["model"], "fold": m["test_fold"], **m["per_class_f1"]})
        histories.setdefault(m["model"], []).append(pd.read_csv(f.parent / "history.csv"))
    if not rows:
        raise SystemExit(f"Δεν βρέθηκαν αποτελέσματα στο {results_dir}. Τρέξε πρώτα το train.py.")
    return pd.DataFrame(rows), cms, pd.DataFrame(per_class), histories


def mean_std_table(df, cols):
    g = df.groupby("model")[cols]
    mean, std = g.mean(), g.std().fillna(0)
    def fmt(v, c):
        return f"{v:.1e}" if c == "lr" and v else f"{v:.3f}"
    table = pd.DataFrame({c: [f"{fmt(m, c)} ± {fmt(s, c)}" for m, s in zip(mean[c], std[c])]
                          for c in cols},
                         index=mean.index)
    table.insert(0, "family", [FAMILY[m] for m in table.index])
    table.insert(1, "folds", df.groupby("model").size())
    table.index = [NAMES[m] for m in table.index]
    return table


def paired_tests(df, metric):
    rows = []
    for a, b in combinations(sorted(df["model"].unique()), 2):
        x = df[df.model == a].set_index("fold")[metric]
        y = df[df.model == b].set_index("fold")[metric]
        common = x.index.intersection(y.index)
        if len(common) < 2:
            continue
        t, p = stats.ttest_rel(x[common], y[common])
        rows.append({"model_A": NAMES[a], "model_B": NAMES[b], "metric": metric,
                     "mean_diff_A_minus_B": (x[common] - y[common]).mean(),
                     "t": t, "p_value": p, "n_folds": len(common)})
    return pd.DataFrame(rows)


def load_pooled(results_dir, fname):
    out = {}
    for model_dir in sorted(Path(results_dir).iterdir()):
        files = sorted(model_dir.glob(f"fold*/{fname}"))
        if model_dir.name in NAMES and files:
            out[model_dir.name] = pd.concat([pd.read_csv(f) for f in files]).set_index("frame").sort_index()
    return out


def _scores(true, pred, p_lesion):
    return {"macro_f1": f1_score(true, pred, average="macro", labels=CLASSES, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(true, pred),
            "binary_auc": roc_auc_score(true != "N", p_lesion)}


def pooled_stats(preds, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    models = sorted(preds)
    common = sorted(set.intersection(*(set(p.index) for p in preds.values())))
    data = {m: (preds[m].loc[common, "true"].to_numpy(), preds[m].loc[common, "pred"].to_numpy(),
                1 - preds[m].loc[common, "p_N"].to_numpy()) for m in models}
    idx = [rng.integers(0, len(common), len(common)) for _ in range(n_boot)]
    boot = {m: pd.DataFrame([_scores(*(a[i] for a in data[m])) for i in idx]) for m in models}

    rows = []
    for m in models:
        point = _scores(*data[m])
        row = {"model": NAMES[m], "n_images": len(common)}
        for k, v in point.items():
            lo, hi = boot[m][k].quantile([0.025, 0.975])
            row[k] = f"{v:.3f} [{lo:.3f}, {hi:.3f}]"
        rows.append(row)

    pairs = []
    for a, b in combinations(models, 2):
        ca = data[a][0] == data[a][1]
        cb = data[b][0] == data[b][1]
        only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
        p_mc = stats.binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        row = {"model_A": NAMES[a], "model_B": NAMES[b],
               "A_right_B_wrong": only_a, "B_right_A_wrong": only_b, "mcnemar_p": p_mc}
        for k in ["macro_f1", "balanced_accuracy", "binary_auc"]:
            d = boot[a][k] - boot[b][k]
            diff = _scores(*data[a])[k] - _scores(*data[b])[k]
            lo, hi = d.quantile([0.025, 0.975])
            row[f"{k}_diff_A_minus_B"] = f"{diff:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        pairs.append(row)
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def plot_roc(preds, out, title):
    fig, ax = plt.subplots(figsize=(5, 5))
    for m, p in sorted(preds.items()):
        y = p["true"] != "N"
        fpr, tpr, _ = roc_curve(y, 1 - p["p_N"])
        ax.plot(fpr, tpr, label=f"{NAMES[m]} (AUC {roc_auc_score(y, 1 - p['p_N']):.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("sensitivity")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_confusion(cms, out):
    fig, axes = plt.subplots(1, len(cms), figsize=(6 * len(cms), 5))
    for ax, (model, cm) in zip(np.atleast_1d(axes), cms.items()):
        cm_norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, f"{cm_norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center",
                        fontsize=7, color="white" if cm_norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(len(CLASSES)), CLASSES)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{NAMES[model]} (όλα τα folds)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_bars(df, out):
    cols = ["accuracy", "balanced_accuracy", "macro_f1", "binary_auc"]
    models = sorted(df["model"].unique())
    mean = df.groupby("model")[cols].mean().loc[models]
    std = df.groupby("model")[cols].std().loc[models]
    x = np.arange(len(cols))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, m in enumerate(models):
        ax.bar(x + i * w - 0.4 + w / 2, mean.loc[m], w, yerr=std.loc[m], capsize=3,
               label=f"{NAMES[m]} ({FAMILY[m]})")
    ax.set_xticks(x, ["Accuracy", "Balanced acc.", "Macro F1", "AUC (N vs lesion)"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("mean ± std (5 folds)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_curves(histories, out):
    fig, axes = plt.subplots(1, len(histories), figsize=(5 * len(histories), 4), sharey=True)
    for ax, (model, hs) in zip(np.atleast_1d(axes), sorted(histories.items())):
        for i, h in enumerate(hs):
            ax.plot(h["epoch"], h["train_loss"], color="C0", alpha=0.6,
                    label="train loss" if i == 0 else None)
            ax.plot(h["epoch"], h["val_loss"], color="C1", alpha=0.6,
                    label="val loss" if i == 0 else None)
        ax.set_title(NAMES[model])
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("loss")
    np.atleast_1d(axes)[0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    p.add_argument("--results", default=str(here / "results"))
    p.add_argument("--out", default=str(here / "comparison"))
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    df, cms, per_class, histories = load(args.results)
    df.to_csv(out / "all_folds.csv", index=False)

    main_table = mean_std_table(df, METRICS)
    cost_table = mean_std_table(df, ["lr", "params_millions", "inference_ms_per_image",
                                     "train_time_sec", "best_epoch"])
    class_table = mean_std_table(per_class, CLASSES)
    tests = pd.concat([paired_tests(df, m) for m in ["macro_f1", "balanced_accuracy", "binary_auc"]])
    tta_cols = [f"tta_{m}" for m in METRICS if f"tta_{m}" in df]
    has_tta = bool(tta_cols) and df[tta_cols].notna().all().all()
    if has_tta:
        tta_table = mean_std_table(df, tta_cols)
        tta_table.columns = [c.removeprefix("tta_") for c in tta_table.columns]
        tta_table.to_csv(out / "summary_metrics_tta.csv")
        tests_tta = pd.concat([paired_tests(df, m) for m in ["tta_macro_f1", "tta_balanced_accuracy",
                                                             "tta_binary_auc"]])
        tests_tta.to_csv(out / "paired_ttests_tta.csv", index=False)

    main_table.to_csv(out / "summary_metrics.csv")
    cost_table.to_csv(out / "summary_cost.csv")
    class_table.to_csv(out / "per_class_f1.csv")
    tests.to_csv(out / "paired_ttests.csv", index=False)

    with open(out / "summary.md", "w", encoding="utf-8") as f:
        f.write("# Σύγκριση μοντέλων στο CrohnIPI (5-fold CV, mean ± std)\n\n")
        f.write("## Μετρικές απόδοσης\n\n" + main_table.to_markdown() + "\n\n")
        f.write("## F1 ανά κλάση\n\n" + class_table.to_markdown() + "\n\n")
        f.write("## Κόστος\n\n" + cost_table.to_markdown() + "\n\n")
        f.write("## Paired t-test ανά ζεύγος (n = 5 folds)\n\n" +
                tests.round(4).to_markdown(index=False) + "\n")
        if has_tta:
            f.write("\n## Με test-time augmentation (μέσος όρος 8 περιστροφών/flips)\n\n" +
                    tta_table.to_markdown() + "\n\n### Paired t-test με TTA\n\n" +
                    tests_tta.round(4).to_markdown(index=False) + "\n")

    with open(out / "summary.md", "a", encoding="utf-8") as f:
        f.write("\n## Όλες οι εικόνες μαζί (5 folds ενωμένα): 95% CI με bootstrap, McNemar test\n")
        for fname, tag in [("predictions.csv", ""), ("predictions_tta.csv", "_tta")]:
            preds = load_pooled(args.results, fname)
            if not preds or not set.intersection(*(set(p.index) for p in preds.values())):
                continue
            pooled, pairs = pooled_stats(preds)
            pooled.to_csv(out / f"pooled_metrics{tag}.csv", index=False)
            pairs.to_csv(out / f"pooled_pairs{tag}.csv", index=False)
            label = "με TTA" if tag else "χωρίς TTA"
            f.write(f"\n### {label}\n\n" + pooled.to_markdown(index=False) + "\n\n")
            if len(pairs):
                f.write(pairs.round(4).to_markdown(index=False) + "\n")
            plot_roc(preds, out / f"roc_binary{tag}.png", f"Normal vs αλλοίωση ({label})")

    plot_confusion(cms, out / "confusion_matrices.png")
    plot_bars(df, out / "metrics_bar.png")
    plot_curves(histories, out / "learning_curves.png")

    print(main_table[["family", "folds", "accuracy", "balanced_accuracy", "macro_f1", "binary_auc"]]
          .to_string())
    print(f"\nΌλα τα αποτελέσματα: {out}")


if __name__ == "__main__":
    main()
