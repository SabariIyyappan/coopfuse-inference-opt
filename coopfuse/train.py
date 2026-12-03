"""Train the cooperative (or ego-only) BEV vehicle-occupancy model on the V2X-Sim cache.

    python -m coopfuse.train --data cache/v2xsim --out runs/coop      --epochs 20
    python -m coopfuse.train --data cache/v2xsim --out runs/ego_only  --epochs 20 --ego_only
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from coopfuse.data.v2xsim import V2XSimCoop
from coopfuse.models.pipeline import CoopPerception


def bev_loss(logits, label, pos_weight=4.0):
    """BCE (positives up-weighted; vehicles are ~1-3% of cells) + soft dice."""
    target = (label > 0).float()
    bce = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=torch.tensor(pos_weight, device=logits.device))
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2)) + target.sum((1, 2)) + 1)
    return bce + dice.mean()


class IoUMeter:
    """Vehicle IoU over all cells + recall on cells of occluded vehicles (label == 2)."""

    def __init__(self):
        self.tp = self.fp = self.fn = self.occ_hit = self.occ_total = 0

    def update(self, logits, label, thr=0.5):
        pred = torch.sigmoid(logits.float()) > thr
        gt = label > 0
        self.tp += (pred & gt).sum().item()
        self.fp += (pred & ~gt).sum().item()
        self.fn += (~pred & gt).sum().item()
        occ = label == 2
        self.occ_hit += (pred & occ).sum().item()
        self.occ_total += occ.sum().item()

    def result(self):
        return {"iou": self.tp / max(1, self.tp + self.fp + self.fn),
                "occluded_recall": self.occ_hit / max(1, self.occ_total),
                "occluded_cells": self.occ_total}


def to_dev(batch, dev):
    return {k: v.to(dev, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, dev, amp=True):
    model.eval()
    meter = IoUMeter()
    for b in loader:
        b = to_dev(b, dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp and dev.type == "cuda"):
            logits = model(b["points"], b["R"], b["t"], b["agent_valid"], b["fps1"], b["fps2"])
        meter.update(logits, b["label"])
    return meter.result()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ego_only", action="store_true")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--max_steps", type=int, default=None, help="debug: stop early")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = not a.no_amp and dev.type == "cuda"

    train_ds = V2XSimCoop(a.data, "train", seed=a.seed)
    val_ds = V2XSimCoop(a.data, "val")
    mk = lambda ds, sh: torch.utils.data.DataLoader(  # noqa: E731
        ds, batch_size=a.bs, shuffle=sh, num_workers=a.workers, pin_memory=dev.type == "cuda",
        drop_last=sh)
    train_dl, val_dl = mk(train_ds, True), mk(val_ds, False)
    print(f"train={len(train_ds)} val={len(val_ds)} examples, device={dev}, amp={amp}")

    model = CoopPerception(cooperative=not a.ego_only).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.epochs * max(1, len(train_dl))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=amp)

    best, step, log = -1.0, 0, []
    for ep in range(a.epochs):
        model.train()
        t0, run = time.time(), 0.0
        for b in train_dl:
            b = to_dev(b, dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                logits = model(b["points"], b["R"], b["t"], b["agent_valid"], b["fps1"], b["fps2"])
            loss = bev_loss(logits.float(), b["label"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
            step += 1
            if a.max_steps and step >= a.max_steps:
                break
        metrics = evaluate(model, val_dl, dev, amp)
        rec = {"epoch": ep, "loss": run / max(1, len(train_dl)), "sec": round(time.time() - t0, 1),
               **metrics}
        log.append(rec)
        print(json.dumps(rec))
        ckpt = {"model": model.state_dict(), "args": vars(a), "metrics": metrics, "epoch": ep}
        torch.save(ckpt, os.path.join(a.out, "last.pt"))
        if metrics["iou"] > best:
            best = metrics["iou"]
            torch.save(ckpt, os.path.join(a.out, "best.pt"))
        if a.max_steps and step >= a.max_steps:
            break
    json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
