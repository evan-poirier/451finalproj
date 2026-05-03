import argparse
import os
import sys

import torch
import yaml
from torch.utils.data import DataLoader

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(THIS_DIR, "RSAM-Seg-main"))

import datasets
import models
from utils import calc_seg_metrics_sweep


MODEL_SPECS = [
    ("3ch", "RSAM-Seg-main/configs/buildings-mt-3ch.yaml", "3-chan-best.pth"),
    ("4ch", "RSAM-Seg-main/configs/buildings-mt-4ch.yaml", "4-chan-best.pth"),
    ("6ch", "RSAM-Seg-main/configs/buildings-mt.yaml",     "6-chan-best.pth"),
]


def make_test_loader(config, test_root, num_workers=2):
    test_spec = config.get("test_dataset") or config.get("val_dataset")
    ds_spec = dict(test_spec["dataset"])
    ds_args = dict(ds_spec["args"])

    redirected = {}
    for k, v in list(ds_args.items()):
        if k.startswith("root_path_"):
            subdir = os.path.basename(str(v).rstrip("/"))
            new = os.path.join(test_root, subdir)
            ds_args[k] = new
            redirected[k] = (str(v), new, os.path.exists(new))
    ds_spec["args"] = ds_args

    print(f"  dataset: {ds_spec['name']}")
    for k, (orig, new, exists) in redirected.items():
        flag = "ok" if exists else "MISSING"
        print(f"    {k}: {new}  [{flag}]")

    dataset = datasets.make(ds_spec)
    dataset = datasets.make(test_spec["wrapper"], args={"dataset": dataset})
    return DataLoader(dataset, batch_size=test_spec.get("batch_size", 1),
                      shuffle=False, num_workers=num_workers, pin_memory=True)


def evaluate(model, loader, device, use_amp=True):
    model.eval()
    threshold = 0.5
    tp = torch.zeros((), device=device)
    fp = torch.zeros((), device=device)
    fn = torch.zeros((), device=device)
    tn = torch.zeros((), device=device)
    pred_chunks, gt_chunks = [], []

    with torch.no_grad():
        for batch in loader:
            inp = batch["inp"].to(device)
            gt = batch["gt"].to(device)
            if use_amp and device.type == "cuda":
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    logits = model.infer(inp)
            else:
                logits = model.infer(inp)
            pred = torch.sigmoid(logits.float())

            pred_b = (pred >= threshold).float()
            gt_b = (gt >= 0.5).float()
            tp += (pred_b * gt_b).sum()
            fp += (pred_b * (1.0 - gt_b)).sum()
            fn += ((1.0 - pred_b) * gt_b).sum()
            tn += ((1.0 - pred_b) * (1.0 - gt_b)).sum()

            pred_chunks.append(pred.cpu())
            gt_chunks.append(gt.cpu())

    eps = 1e-10
    tpv, fpv, fnv, tnv = tp.item(), fp.item(), fn.item(), tn.item()
    metrics_05 = {
        "iou": tpv / (tpv + fpv + fnv + eps),
        "f1": 2 * tpv / (2 * tpv + fpv + fnv + eps),
        "acc": (tpv + tnv) / (tpv + tnv + fpv + fnv + eps),
        "precision": tpv / (tpv + fpv + eps),
        "recall": tpv / (tpv + fnv + eps),
    }

    preds = torch.cat(pred_chunks, dim=0)
    gts = torch.cat(gt_chunks, dim=0)
    sweep = calc_seg_metrics_sweep(preds, gts)
    return metrics_05, sweep


def load_model(config, checkpoint_path, device):
    model = models.make(config["model"]).to(device)
    model.device = device
    sd = torch.load(checkpoint_path, map_location=device)
    if any(k.startswith("module.") for k in sd):
        sd = {k[len("module."):]: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"  state_dict: missing={len(missing)} unexpected={len(unexpected)}")
        if missing[:3]:
            print(f"    e.g. missing: {missing[:3]}")
        if unexpected[:3]:
            print(f"    e.g. unexpected: {unexpected[:3]}")
    return model


def run(test_root, only=None, cpu=False, fp32=False, num_workers=2):
    """Evaluate models on `test_root`. Returns list of (label, metrics, sweep)."""
    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    use_amp = not fp32 and device.type == "cuda"

    print(f"device: {device}  amp: {use_amp}")
    print(f"test root: {test_root}\n")

    if not os.path.isdir(test_root):
        raise FileNotFoundError(f"test root does not exist: {test_root}")

    specs = MODEL_SPECS
    if only:
        specs = [s for s in specs if s[0] in set(only)]
        if not specs:
            raise ValueError(f"no model matches only={only}")

    results = []
    for label, config_path, ckpt_path in specs:
        full_cfg = os.path.join(THIS_DIR, config_path)
        full_ckpt = os.path.join(THIS_DIR, ckpt_path)
        if not os.path.exists(full_cfg):
            print(f"[skip {label}] config missing: {full_cfg}\n")
            continue
        if not os.path.exists(full_ckpt):
            print(f"[skip {label}] checkpoint missing: {full_ckpt}\n")
            continue

        print(f"=== {label} ===")
        print(f"  config: {config_path}")
        print(f"  checkpoint: {ckpt_path}")

        with open(full_cfg) as f:
            config = yaml.safe_load(f)

        loader = make_test_loader(config, test_root, num_workers=num_workers)
        print(f"  test set: {len(loader.dataset)} chips")

        model = load_model(config, full_ckpt, device)
        metrics, sweep = evaluate(model, loader, device, use_amp=use_amp)
        results.append((label, metrics, sweep))

        print(f"  @0.5:  iou={metrics['iou']:.4f}  f1={metrics['f1']:.4f}  "
              f"acc={metrics['acc']:.4f}  prec={metrics['precision']:.4f}  "
              f"rec={metrics['recall']:.4f}")
        print(f"  best:  t={sweep['best_threshold']:.2f}  f1={sweep['f1']:.4f}  "
              f"iou={sweep['iou']:.4f}  prec={sweep['precision']:.4f}  "
              f"rec={sweep['recall']:.4f}\n")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


def print_summary(results):
    if not results:
        return
    print("=== Summary ===")
    hdr = f"{'model':6s}  {'IoU@0.5':>8s}  {'F1@0.5':>8s}  {'prec@0.5':>9s}  {'rec@0.5':>8s}  {'best_t':>7s}  {'F1@best':>8s}  {'IoU@best':>9s}"
    print(hdr)
    print("-" * len(hdr))
    for label, m, s in results:
        print(f"{label:6s}  {m['iou']:>8.4f}  {m['f1']:>8.4f}  "
              f"{m['precision']:>9.4f}  {m['recall']:>8.4f}  "
              f"{s['best_threshold']:>7.2f}  {s['f1']:>8.4f}  {s['iou']:>9.4f}")


def results_to_dataframe(results):
    """Build a pandas DataFrame from run() results, indexed by model label."""
    import pandas as pd
    rows = [
        {"model": label,
         "IoU@0.5": m["iou"], "F1@0.5": m["f1"],
         "prec@0.5": m["precision"], "rec@0.5": m["recall"],
         "best_t": s["best_threshold"], "F1@best": s["f1"], "IoU@best": s["iou"]}
        for label, m, s in results
    ]
    return pd.DataFrame(rows).set_index("model")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-root", required=True,
                    help="Test chip directory (contains images/ masks/ and "
                         "optionally features/ nir/ subdirs).")
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    ap.add_argument("--fp32", action="store_true", help="disable fp16 autocast")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict to a subset of model labels (e.g. --only 4ch 6ch)")
    args = ap.parse_args()

    try:
        results = run(args.test_root, only=args.only, cpu=args.cpu,
                      fp32=args.fp32, num_workers=args.num_workers)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    print_summary(results)


if __name__ == "__main__":
    main()
