import json
from pathlib import Path

import torch

from train import MODELS, build_parser, load_df, setup_device, train_fold

LRS = [3e-5, 1e-4, 3e-4]


def main():
    p = build_parser()
    p.add_argument("--lrs", type=float, nargs="+", default=LRS)
    p.add_argument("--tune-fold", type=int, default=1)
    here = Path(__file__).resolve().parent
    p.add_argument("--tune-out", default=str(here / "results_lr_tuning"))
    p.add_argument("--choice-file", default=str(here / "lr_choice.json"))
    args = p.parse_args()
    tune_root = Path(args.tune_out)
    device = setup_device()
    df = load_df(args.data)

    choice_file = Path(args.choice_file)
    choice = json.loads(choice_file.read_text()) if choice_file.exists() else {}
    model_keys = list(MODELS) if args.model == "all" else [args.model]

    for mk in model_keys:
        scores = {}
        for lr in args.lrs:
            args.lr = lr
            args.out = str(tune_root / f"lr_{lr:g}")
            train_fold(args, mk, args.tune_fold, df, device)
            torch.cuda.empty_cache()
            m = json.loads((Path(args.out) / mk / f"fold{args.tune_fold}" / "metrics.json").read_text())
            scores[lr] = m["best_val_macro_f1"]
        best = max(scores, key=scores.get)
        choice[mk] = best
        print(f"[{mk}] validation macro-F1 ανά lr: " +
              ", ".join(f"{lr:g}: {s:.3f}" for lr, s in scores.items()) + f"  ->  επιλογή {best:g}")
        choice_file.write_text(json.dumps(choice, indent=2))

    print(f"\nΑποθηκεύτηκε στο {choice_file}: {choice}")


if __name__ == "__main__":
    main()
