"""Train and evaluate the experiment configurations.

Usage:
    python -m fruitgrade.train --data data/synthetic --out results
    python -m fruitgrade.train --configs c1_small_baseline c7_small_aug_preprocess --epochs 5
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .configs import EXPERIMENTS, ExperimentConfig
from .dataset import FruitDataset
from .generate import GRADES
from .metrics import accuracy, confusion_matrix, per_class_recall
from .models import FruitCNN


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device))
        ps.append(logits.argmax(1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def evaluate(model, dataset: FruitDataset, device, batch_size: int = 128) -> dict:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    y, p = predict(model, loader, device)
    n_cls = len(GRADES)
    cm = confusion_matrix(y, p, n_cls)
    result = {
        "n": int(len(y)),
        "accuracy": accuracy(y, p),
        "confusion_matrix": cm.tolist(),
        "recall_by_grade": dict(zip(GRADES, per_class_recall(cm))),
        "by_lighting": {},
    }
    lighting = dataset.meta["lighting"].to_numpy()
    for name in sorted(set(lighting)):
        sel = lighting == name
        sub_cm = confusion_matrix(y[sel], p[sel], n_cls)
        result["by_lighting"][name] = {
            "n": int(sel.sum()),
            "accuracy": accuracy(y[sel], p[sel]),
            "recall_by_grade": dict(zip(GRADES, per_class_recall(sub_cm))),
        }
    return result


def run_experiment(cfg: ExperimentConfig, data: str, out: Path, device, seed: int,
                   epochs: int | None) -> dict:
    set_seed(seed)
    epochs = epochs or cfg.epochs
    train_ds = FruitDataset(data, "train", augment=cfg.augment, preprocess=cfg.preprocess, seed=seed)
    val_ds = FruitDataset(data, "val", preprocess=cfg.preprocess)
    test_in = FruitDataset(data, "test_in", preprocess=cfg.preprocess)
    test_unseen = FruitDataset(data, "test_unseen", preprocess=cfg.preprocess)

    model = FruitCNN(cfg.widths, cfg.dropout, n_classes=len(GRADES)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)

    best_val, best_state, history = -1.0, None, []
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * len(y)
        yv, pv = predict(model, val_loader, device)
        val_acc = accuracy(yv, pv)
        epoch_loss = running / len(train_ds)
        history.append({"epoch": epoch, "train_loss": epoch_loss, "val_accuracy": val_acc})
        print(f"[{cfg.name}] epoch {epoch:02d}/{epochs} loss={epoch_loss:.4f} val_acc={val_acc:.4f}")
        if val_acc > best_val:
            best_val, best_state = val_acc, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    cfg_dict = asdict(cfg)
    cfg_dict["widths"] = list(cfg.widths)
    result = {
        "config": cfg_dict,
        "seed": seed,
        "best_val_accuracy": best_val,
        "train_seconds": round(time.time() - start, 1),
        "in_condition": evaluate(model, test_in, device),
        "unseen_lighting": evaluate(model, test_unseen, device),
        "history": history,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cfg.name}.json").write_text(json.dumps(result, indent=2))
    torch.save(best_state, out / f"{cfg.name}.pt")
    print(f"[{cfg.name}] in-condition={result['in_condition']['accuracy']:.4f} "
          f"unseen-lighting={result['unseen_lighting']['accuracy']:.4f}")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/synthetic")
    p.add_argument("--out", default="results")
    p.add_argument("--configs", nargs="*", default=None, help="config names (default: all eight)")
    p.add_argument("--epochs", type=int, default=None, help="override epochs for every config")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    selected = [c for c in EXPERIMENTS if not args.configs or c.name in args.configs]
    if not selected:
        raise SystemExit(f"No matching configs. Available: {[c.name for c in EXPERIMENTS]}")
    device = torch.device(args.device)
    for cfg in selected:
        run_experiment(cfg, args.data, Path(args.out), device, args.seed, args.epochs)
    from .summarise import summarise
    summarise(args.out)


if __name__ == "__main__":
    main()
