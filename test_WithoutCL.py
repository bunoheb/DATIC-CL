#!/usr/bin/env python
# coding: utf-8
"""
test_WithoutCL.py

Evaluate a saved classifier checkpoint on the 20,000-image test split.
Works for No-CL and DATIC-CL checkpoints (both use the same classifier).

Usage:
  python test_WithoutCL.py --data rvl --net convnet4 --seed 42 --gpu 0 \
      --model-path runs/Base/rvl/convnet4/seed42/<timestamp>/models/final_classifier_seed42.pth \
      --train_csv data/splits/train_original_weight.csv \
      --val_csv data/splits/val.csv --test_csv data/splits/test.csv --save-report

  Without --model-path, the latest run under runs/<method>/rvl/<net>/seed<seed>/ is used
  (--which-model final|best).
"""

import argparse
import os
import json
import glob
from datetime import datetime

import torch
import torch.nn as nn
from curriculum.algorithms import BaseTrainer
from torch.utils.data import DataLoader

# Metrics
try:
    from sklearn.metrics import confusion_matrix, classification_report, f1_score, roc_auc_score
    _HAS_SKLEARN = True
except Exception:
    _HAS_SKLEARN = False

import numpy as np


# -----------------------------
# Helpers
# -----------------------------

def net_to_group(net_name: str) -> str:
    # Keep consistent with train_WithoutCL.py
    return net_name

def find_latest_run_dir(base: str, method: str, data: str, net: str, seed: int) -> str:
    """Find the latest timestamped run directory under runs/<method>/<data>/<net_group>/seed<seed>/*"""
    net_group = net_to_group(net)
    seed_dir = os.path.join(base, method, data, net_group, f"seed{seed}")
    if not os.path.isdir(seed_dir):
        return None
    # timestamped sub-dirs like 20250929-123456
    candidates = [d for d in glob.glob(os.path.join(seed_dir, "*")) if os.path.isdir(d)]
    if not candidates:
        return None
    # sort by mtime
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]

def resolve_model_path(args) -> str:
    """Return a model .pth path, using either --model-path or auto-discovery."""
    if args.model_path:
        return args.model_path

    # Auto-discover
    run_dir = find_latest_run_dir(base=args.run_base, method=args.method, data=args.data, net=args.net, seed=args.seed)
    if run_dir is None:
        raise FileNotFoundError(
            f"Could not auto-find a run directory under {args.run_base}/{args.method}/{args.data}/{args.net}/seed{args.seed}"
        )
    models_dir = os.path.join(run_dir, "models")
    if not os.path.isdir(models_dir):
        raise FileNotFoundError(f"No 'models' directory in discovered run dir: {run_dir}")

    which = args.which_model.lower()
    if which not in ("final", "best"):
        raise ValueError("--which-model must be one of {'final','best'}")

    filename = f"{which}_classifier_seed{args.seed}.pth"
    candidate = os.path.join(models_dir, filename)
    if not os.path.isfile(candidate):
        # try fallback without seed suffix
        fallback = glob.glob(os.path.join(models_dir, f"{which}*.pth"))
        if not fallback:
            raise FileNotFoundError(f"Could not find {filename} (or any {which}*.pth) in {models_dir}")
        candidate = fallback[0]

    return candidate

def get_device(gpu_index: int):
    if gpu_index >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(gpu_index)
        return torch.device(f"cuda:{gpu_index}")
    return torch.device("cpu")

def try_get_test_loader(wrapper) -> DataLoader:
    """
    Try to locate a test DataLoader from the BaseTrainer wrapper.
    This handles multiple possible attribute layouts to be robust.
    """
    # Common patterns to try
    candidates = [
        getattr(wrapper, "test_loader", None),
        getattr(wrapper, "get_test_loader", None),
        getattr(getattr(wrapper, "trainer", None), "test_loader", None),
        getattr(getattr(wrapper, "trainer", None), "get_test_loader", None),
    ]
    # If we have a callable getter, call it
    for cand in candidates:
        if cand is None:
            continue
        if callable(cand):
            try:
                dl = cand()
                if dl is not None:
                    return dl
            except TypeError:
                # Some getters may require args; we'll skip.
                pass
        else:
            # If this looks like a DataLoader
            if isinstance(cand, DataLoader):
                return cand

    # As a fallback, try to build loaders via any known API
    # Some BaseTrainer implementations build loaders in fit(); we do a safe build attempt.
    # We'll look for an attribute 'build_dataloaders' or 'prepare_data'.
    build_fn = getattr(wrapper, "build_dataloaders", None)
    if callable(build_fn):
        try:
            build_fn()
            cand = getattr(wrapper, "test_loader", None) or getattr(getattr(wrapper, "trainer", None), "test_loader", None)
            if isinstance(cand, DataLoader):
                return cand
        except Exception:
            pass

    # If we still cannot locate it, raise an error with tips
    raise AttributeError(
        "Could not locate a test DataLoader from BaseTrainer. "
        "Ensure your BaseTrainer exposes 'test_loader' or a 'get_test_loader()' method."
    )

def safe_unpack_batch(batch):
    """
    Many datasets return (image, label) but some include (image, label, meta).
    This function extracts only (inputs, targets).
    """
    if isinstance(batch, (list, tuple)):
        if len(batch) >= 2:
            return batch[0], batch[1]
        else:
            raise ValueError("Batch size < 2; expected at least (inputs, targets).")
    return batch

@torch.no_grad()
def evaluate_model(model: torch.nn.Module, test_loader: DataLoader, device: torch.device, criterion=None, return_preds=False, return_proba=False):
    model.eval()
    
    total = 0
    correct = 0
    loss_sum = 0.0
    n_batches = 0

    all_preds = []
    all_targets = []
    all_proba = []

    for batch in test_loader:
        inputs, targets = safe_unpack_batch(batch)
        inputs = inputs.to(device, non_blocking=True)
            
        targets = targets.to(device, non_blocking=True)

        logits = model(inputs)
        
        if criterion is not None:
            loss = criterion(logits, targets)
            if isinstance(loss, torch.Tensor) and loss.dim() > 0:  # e.g., [B]
                loss = loss.mean()
            loss_sum += float(loss.detach().cpu())
        else:
            loss = None

        preds = torch.argmax(logits, dim=1)
        if return_proba:
            proba = torch.softmax(logits, dim=1).detach().cpu().numpy()
            all_proba.append(proba)
        correct += (preds == targets).sum().item()
        total += targets.numel()
        n_batches += 1

        if return_preds:
            all_preds.append(preds.detach().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())

    top1 = (correct / total) if total > 0 else 0.0
    avg_loss = (loss_sum / n_batches) if (n_batches > 0 and criterion is not None) else None

    out = {"top1_acc": top1, "avg_loss": avg_loss, "num_samples": total}
    if return_preds:
        if len(all_preds) > 0:
            out["y_pred"] = np.concatenate(all_preds)
            out["y_true"] = np.concatenate(all_targets)
            if return_proba and len(all_proba) > 0:
                out["y_proba"] = np.concatenate(all_proba)
        else:
            out["y_pred"] = np.array([])
            out["y_true"] = np.array([])
            if return_proba:
                out["y_proba"] = np.array([])
    return out

def _json_safe(obj):
    import numpy as np
    import torch

    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return obj


def save_report_json(out_dir: str, report: dict, filename: str = "test_report.json") -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return path


def _save_confusion_and_reports(out_base_dir: str, report: dict, class_names=None, suffix: str = ""):
    """
    Save confusion matrix (CSV, PNG) and classification report (JSON) if scikit-learn is available.
    Also saves per-class Top-k CSVs if `report["per_class_topk"]` is present.
    """
    import os, json
    import numpy as np
    import matplotlib.pyplot as plt

    try:
        from sklearn.metrics import confusion_matrix, classification_report, f1_score
        _has_sklearn = True
    except Exception:
        _has_sklearn = False

    os.makedirs(out_base_dir, exist_ok=True)
    outputs = {}

    pct = report.get("per_class_topk")

    y_true = report.get("y_true", None)
    y_pred = report.get("y_pred", None)

    # Without sklearn or predictions, only per-class Top-k (if present) is saved
    if (y_true is None) or (y_pred is None) or (len(y_true) == 0) or (not _has_sklearn):
        if pct:
            for key, mapping in pct.items():  # e.g., "top1_per_class"
                csv_path = os.path.join(out_base_dir, f"{key}{suffix}.csv")
                with open(csv_path, "w", encoding="utf-8") as f:
                    f.write("class_id,class_name,accuracy\n")
                    for cid, acc in mapping.items():
                        cname = ""
                        if class_names is not None and isinstance(class_names, (list, tuple)):
                            try:
                                cname = str(class_names[int(cid)])
                            except Exception:
                                cname = ""
                        f.write(f"{cid},{cname},{'' if acc is None else acc}\n")
                outputs[f"{key}_csv"] = csv_path
        return outputs

    # 1) Confusion matrix -> CSV/PNG
    cm = confusion_matrix(y_true, y_pred)
    cm_csv = os.path.join(out_base_dir, f"confusion_matrix{suffix}.csv")
    np.savetxt(cm_csv, cm, delimiter=",", fmt="%d")
    outputs["confusion_matrix_csv"] = cm_csv

    fig = plt.figure()
    ax = fig.add_subplot(111)
    im = ax.imshow(cm, aspect="auto")
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    if class_names is not None and isinstance(class_names, (list, tuple)) and len(class_names) == cm.shape[0]:
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels([str(x) for x in class_names], rotation=90)
        ax.set_yticklabels([str(x) for x in class_names])
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    cm_png = os.path.join(out_base_dir, f"confusion_matrix{suffix}.png")
    fig.savefig(cm_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    outputs["confusion_matrix_png"] = cm_png

    # 2) Classification report -> JSON (+ macro/micro F1)
    try:
        target_names = None
        if class_names is not None and isinstance(class_names, (list, tuple)) and len(class_names) > 0:
            target_names = [str(x) for x in class_names]
        cls_report = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)
        macro_f1 = f1_score(y_true, y_pred, average="macro")
        micro_f1 = f1_score(y_true, y_pred, average="micro")
        cls_report["macro_f1"] = float(macro_f1)
        cls_report["micro_f1"] = float(micro_f1)
        cr_json = os.path.join(out_base_dir, f"classification_report{suffix}.json")
        with open(cr_json, "w", encoding="utf-8") as f:
            json.dump(cls_report, f, indent=2)
        outputs["classification_report_json"] = cr_json
    except Exception:
        pass

    # 3) Per-class Top-k CSVs (if available)
    if pct:
        for key, mapping in pct.items():
            csv_path = os.path.join(out_base_dir, f"{key}{suffix}.csv")
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write("class_id,class_name,accuracy\n")
                for cid, acc in mapping.items():
                    cname = ""
                    if class_names is not None and isinstance(class_names, (list, tuple)):
                        try:
                            cname = str(class_names[int(cid)])
                        except Exception:
                            cname = ""
                    f.write(f"{cid},{cname},{'' if acc is None else acc}\n")
            outputs[f"{key}_csv"] = csv_path

    return outputs

def _derive_sibling_checkpoint(path: str):
    """
    If `path` points to 'final_*.pth', find 'best_*.pth' in the same folder (and vice versa).
    Returns the sibling path if found; otherwise returns None.
    """
    import os, glob

    base = os.path.basename(path)
    folder = os.path.dirname(path)

    if "final" in base:
        pattern = "best*.pth"
    elif "best" in base:
        pattern = "final*.pth"
    else:
        return None

    # look for the sibling checkpoint in the same folder
    for cand in sorted(glob.glob(os.path.join(folder, pattern))):
        if os.path.abspath(cand) != os.path.abspath(path):
            return cand
    return None





# -----------------------------
# CLI
# -----------------------------

def parse_cli():
    p = argparse.ArgumentParser(description="Evaluate a saved classifier on the TEST split (no curriculum).")
    p.add_argument("--method", type=str, default="Base", help="Method name used for run dir discovery.")
    p.add_argument("--data", type=str, default="rvl", help="Dataset name (BaseTrainer supports).")
    p.add_argument("--net", type=str, default="convnet4", help="Network (convnet4 = four-layer CNN used in the paper)")
    p.add_argument("--seed", type=int, default=42, help="Random seed (used in file naming).")
    p.add_argument("--gpu", type=int, default=0, help="GPU index (-1 for CPU).")

    # Data paths (match train_WithoutCL.py)
    p.add_argument("--data_csv", type=str, default="data/data_with_combined_difficulty.csv",
                   help="Unsplit source CSV (not needed when --train_csv/--val_csv/--test_csv are given).")
    p.add_argument("--train_frac", type=float, default=0.8,
                   help="Fraction of TRAIN to actually use (for consistency; not used in test).")
    p.add_argument("--sample_seed", type=int, default=42,
                   help="Seed for selecting TRAIN subset (for consistency; not used in test).")
    p.add_argument("--subset_indices_path", type=str, default=None)
    p.add_argument("--train_csv", type=str, default=None)
    p.add_argument("--val_csv",   type=str, default=None)
    p.add_argument("--test_csv",  type=str, default=None)

    # Model selection
    p.add_argument("--model-path", type=str, default=None, help="Path to model .pth. If omitted, auto-discovers latest run.")
    p.add_argument("--which-model", type=str, default="final", choices=["final","best"],
                   help="When auto-discovering, choose which checkpoint to load.")
    p.add_argument("--second-model-path", type=str, default=None,
               help="Optional: evaluate a second checkpoint in the same run.")
    p.add_argument("--compare-siblings", action="store_true",
                   help="If set with --model-path pointing to a 'final' or 'best' file, "
                        "also evaluate its sibling in the same folder.")


    # Misc
    p.add_argument("--run-base", type=str, default="runs", help="Root directory for runs/")
    p.add_argument("--eval-batch-size", type=int, default=64, help="Batch size during evaluation.")
    p.add_argument("--topk", type=int, default=5, help="Overall Top-k (e.g., 5).")
    p.add_argument("--per-class-topk", type=str, default="1,5", help="Per-class Top-k list, e.g., '1,3,5'.")
    p.add_argument("--save-probs", action="store_true", help="Save softmax probabilities (large).")
    p.add_argument("--save-report", action="store_true", help="Save a JSON report next to the model (../logs/test_report.json).")

    return p.parse_args()

# -----------------------------
# Main
# -----------------------------


def _compute_topk_and_auc(report: dict, ks_overall=(5,), ks_per_class=(1,5)):
    results = {}
    y_true = report.get("y_true", None)
    y_pred = report.get("y_pred", None)
    y_proba = report.get("y_proba", None)

    if y_true is None or y_pred is None or len(y_true) == 0:
        return results

    import numpy as np
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_proba is not None and y_proba.size > 0:
        order = np.argsort(-y_proba, axis=1)
        overall = {}
        for k in ks_overall:
            k = int(k)
            topk = order[:, :k]
            hits = (topk == y_true[:, None]).any(axis=1).mean()
            overall[f"top{k}_acc"] = float(hits)
        results["overall_topk"] = overall
        report["overall_topk"] = overall

        unique_classes = np.unique(y_true)
        per_class = {}
        for k in ks_per_class:
            k = int(k)
            k_acc = {}
            for c in unique_classes:
                idx = (y_true == c)
                if idx.sum() == 0:
                    k_acc[str(int(c))] = None
                    continue
                hits = (order[idx, :k] == c).any(axis=1).mean()
                k_acc[str(int(c))] = float(hits)
            per_class[f"top{k}_per_class"] = k_acc
        results["per_class_topk"] = per_class
        report["per_class_topk"] = per_class

    if _HAS_SKLEARN and y_proba is not None and y_proba.size > 0:
        try:
            from sklearn.preprocessing import label_binarize
            n_classes = y_proba.shape[1]
            y_true_bin = label_binarize(y_true, classes=np.arange(n_classes))
            # OVR (One vs Rest) is required for multi-class AUC in sklearn
            auc_macro = roc_auc_score(y_true_bin, y_proba, average="macro", multi_class="ovr")
            auc_weighted = roc_auc_score(y_true_bin, y_proba, average="weighted", multi_class="ovr")
            auc_micro = roc_auc_score(y_true_bin, y_proba, average="micro", multi_class="ovr")
            aucs = {"roc_auc_macro": float(auc_macro), "roc_auc_weighted": float(auc_weighted), "roc_auc_micro": float(auc_micro)}
            results["roc_auc"] = aucs
            report["roc_auc"] = aucs
        except Exception:
            pass

    return results


def main():
    args = parse_cli()
    device = get_device(args.gpu)

    # 1) Build dataset and model through BaseTrainer
    wrapper = BaseTrainer(
        data_name=args.data,
        net_name=args.net,
        device_name=device,
        num_epochs=0,
        random_seed=args.seed,
        batch_size=args.eval_batch_size,
        learning_rate=1e-4,
        use_huggingface=False,
        data_csv=args.data_csv,
        train_frac=args.train_frac,
        sample_seed=args.sample_seed,
        subset_indices_path=args.subset_indices_path,
        train_csv_path=args.train_csv,
        val_csv_path=args.val_csv,
        test_csv_path=args.test_csv
    )

    # 2) Checkpoint to evaluate
    model_path = resolve_model_path(args)

    # 3) Model
    if not hasattr(wrapper, "trainer") or not hasattr(wrapper.trainer, "net"):
        raise AttributeError("BaseTrainer wrapper must expose 'trainer.net'")

    model = wrapper.trainer.net.to(device)
    
    # 4) Test loader built by BaseTrainer from --test_csv
    test_loader = try_get_test_loader(wrapper)

    # 5) Loss
    criterion = getattr(getattr(wrapper, "trainer", None), "criterion", None)
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    # 6) Evaluate (supports one or two checkpoints)
    def _run_eval_and_save(_model_path: str, tag: str):
        # Load weights
        state = torch.load(_model_path, map_location=device)
        
        # Accept either a raw state_dict or a dict wrapping it
        if isinstance(state, dict) and "state_dict" in state:
            state_dict = state["state_dict"]
        else:
            state_dict = state

        # Try strict loading first so that architecture mismatches are reported
        try:
            model.load_state_dict(state_dict, strict=True)
        except Exception as e:
            print(f"[WARN] strict=True load failed: {e}\n→ trying strict=False")
            model.load_state_dict(state_dict, strict=False)
        
        
        model.to(device)

        rep = evaluate_model(
            model, test_loader, device,
            criterion=criterion,
            return_preds=True, return_proba=True
        )
        rep["timestamp"] = datetime.now().strftime("%Y%m%d-%H%M%S")
        rep["model_path"] = _model_path
        
        report_out = None

        # Compute extended metrics
        try:
            ks_overall = (int(args.topk),) if args.topk else (5,)
            ks_per_class = tuple(
                int(x.strip()) for x in str(args.per_class_topk).split(",") if x.strip()
            ) if args.per_class_topk else (1, 5)
            if not ks_per_class:
                ks_per_class = (1, 5)
        except Exception:
            ks_overall, ks_per_class = (5,), (1, 5)
        _ = _compute_topk_and_auc(rep, ks_overall=ks_overall, ks_per_class=ks_per_class)

        # Optionally drop probs to reduce JSON size if not requested
        if not args.save_probs and "y_proba" in rep:
            rep.pop("y_proba", None)

        if args.save_report:
            model_dir = os.path.dirname(_model_path)
            logs_dir = os.path.abspath(os.path.join(model_dir, "..", "logs"))

            # convert numpy / torch types to plain Python types
            rep_safe = _json_safe(rep)
            report_out = save_report_json(logs_dir, rep_safe, filename=f"test_report_{tag}.json")

            _ = _save_confusion_and_reports(
                logs_dir, rep,
                class_names=getattr(getattr(wrapper, "trainer", None), "class_names", None),
                suffix=f"_{tag}"
            )
            
        return rep, report_out

    # Primary checkpoint
    primary_tag = "final" if "final" in os.path.basename(model_path) \
        else ("best" if "best" in os.path.basename(model_path) else "model")
    report, report_out = _run_eval_and_save(model_path, tag=primary_tag)

    # Optional secondary checkpoint(s)
    secondary_paths = []
    if args.second_model_path:
        secondary_paths.append(args.second_model_path)
    elif args.compare_siblings:
        sib = _derive_sibling_checkpoint(model_path)
        if sib is not None and os.path.isfile(sib):
            secondary_paths.append(sib)

    secondary_reports = []
    for sp in secondary_paths:
        tag = "final" if "final" in os.path.basename(sp) \
            else ("best" if "best" in os.path.basename(sp) else "model2")
        sec_rep, _ = _run_eval_and_save(sp, tag=tag)
        secondary_reports.append(sec_rep)

    # Comparison summary (optional)
    if secondary_reports:
        other = secondary_reports[0]
        delta_acc = report["top1_acc"] - other["top1_acc"]
        print("\n=== Comparison ===")
        print(f"Primary : {report['model_path']} -> Top-1={report['top1_acc']:.4f}")
        print(f"Secondary: {other['model_path']} -> Top-1={other['top1_acc']:.4f}")
        print(f"Δ Top-1  : {delta_acc:+.4f}")
        if args.save_report:
            model_dir = os.path.dirname(model_path)
            logs_dir = os.path.abspath(os.path.join(model_dir, "..", "logs"))
            cmp = {
                "primary":   {"model_path": report["model_path"], "top1_acc": report["top1_acc"], "avg_loss": report["avg_loss"]},
                "secondary": {"model_path": other["model_path"],  "top1_acc": other["top1_acc"],  "avg_loss": other["avg_loss"]},
                "delta_top1": delta_acc,
                "timestamp": datetime.now().strftime("%Y%m%d-%H%M%S")
            }
            _ = save_report_json(logs_dir, cmp, filename="comparison_summary.json")

    # 8) Print summary
    print("\n=== Test Summary ===")
    print(f"Device         : {device}")
    print(f"Model path     : {model_path}")
    print(f"Top-1 Accuracy : {report['top1_acc']:.4f}")
    if report.get("overall_topk"):
        for k, v in report["overall_topk"].items():
            print(f"{k.upper():<15}: {v:.4f}")
    if report.get("roc_auc"):
        print(f"ROC-AUC Macro   : {report['roc_auc'].get('roc_auc_macro', float('nan')):.4f}")
        print(f"ROC-AUC Micro   : {report['roc_auc'].get('roc_auc_micro', float('nan')):.4f}")
        print(f"ROC-AUC Weighted: {report['roc_auc'].get('roc_auc_weighted', float('nan')):.4f}")
    if report['avg_loss'] is not None:
        print(f"Avg CE Loss    : {report['avg_loss']:.4f}")
    print(f"Num Samples    : {report['num_samples']}")
    if args.save_report and report_out:
        print(f"Report saved   : {report_out}")


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()