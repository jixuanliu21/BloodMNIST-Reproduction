"""Train the official 28-pixel ResNet-18 with validation-only model selection."""
import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import medmnist
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from evaluate import DATA, RESULTS, ResNet18, make_dataset, predict

SEEDS = (42, 43, 44)


def fixed_split(split):
    # Cache exact outputs of the author's deterministic ToTensor + Normalize transform.
    dataset = make_dataset(split)
    samples = list(dataset)
    return TensorDataset(torch.stack([image for image, _ in samples]),
                         torch.tensor(np.stack([target for _, target in samples])).long())


def atomic_checkpoint(payload, target):
    staged = target.with_suffix(".part")
    torch.save(payload, staged)
    staged.replace(target)


def train(seed, train_set, val_set, device, root):
    run = root / f"seed_{seed}"
    run.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_set, batch_size=128, shuffle=True, generator=generator)
    model = ResNet18(in_channels=3, num_classes=8).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50, 75], gamma=0.1)
    criterion = torch.nn.CrossEntropyLoss()
    train_evaluator = medmnist.Evaluator("bloodmnist", "train", size=28, root=str(DATA))
    val_evaluator = medmnist.Evaluator("bloodmnist", "val", size=28, root=str(DATA))
    best_path, resume_path = run / "best_model.pth", run / "resume.pth"
    log = run / "epochs.csv"
    first_epoch, best_auc = 1, -1.0
    if (run / "selection.json").exists():
        return
    if resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["net"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        generator.set_state(saved["generator"])
        first_epoch, best_auc = saved["epoch"] + 1, saved["best_auc"]
        with log.open() as prior:
            completed = [row for row in csv.DictReader(prior) if int(row["epoch"]) < first_epoch]
        with log.open("w", newline="") as prior:
            writer = csv.DictWriter(prior, fieldnames=list(completed[0]))
            writer.writeheader()
            writer.writerows(completed)
    with log.open("a", newline="", buffering=1) as stream:
        writer = csv.writer(stream)
        if first_epoch == 1:
            writer.writerow(["epoch", "lr", "train_loss", "train_auc", "train_acc",
                             "val_auc", "val_acc", "seconds"])
        for epoch in range(first_epoch, 101):
            started = time.monotonic()
            model.train()
            losses = []
            lr = optimizer.param_groups[0]["lr"]
            for image, target in loader:
                optimizer.zero_grad()
                loss = criterion(model(image.to(device)), target[:, 0].to(device))
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            model.eval()
            train_metrics = train_evaluator.evaluate(predict(model, train_set, device))
            val_metrics = val_evaluator.evaluate(predict(model, val_set, device))
            scheduler.step()
            if val_metrics.AUC > best_auc:
                best_auc = float(val_metrics.AUC)
                atomic_checkpoint(dict(net=model.state_dict(), seed=seed, epoch=epoch,
                                       val_auc=best_auc, val_acc=float(val_metrics.ACC)), best_path)
            row = [epoch, lr, torch.stack(losses).mean().item(), *train_metrics,
                   *val_metrics, time.monotonic() - started]
            writer.writerow(row)
            stream.flush()
            print(f"seed={seed} epoch={epoch:03}/100 loss={row[2]:.5f} "
                  f"val_auc={row[5]:.8f} val_acc={row[6]:.8f} seconds={row[7]:.1f}", flush=True)
            if epoch % 5 == 0:
                atomic_checkpoint(dict(net=model.state_dict(), optimizer=optimizer.state_dict(),
                                       scheduler=scheduler.state_dict(), generator=generator.get_state(),
                                       epoch=epoch, best_auc=best_auc), resume_path)
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    selection = {key: best[key] for key in ("seed", "epoch", "val_auc", "val_acc")}
    selection["epochs"] = 100
    with best_path.open("rb") as stream:
        selection["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    (run / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    args = parser.parse_args()
    with (DATA / "bloodmnist.npz").open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != "7053d0359d879ad8a5505303e11de1dc":
            raise ValueError("Official dataset MD5 mismatch")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is unavailable")
    root = RESULTS / "local_training"
    root.mkdir(parents=True, exist_ok=True)
    config = dict(seeds=list(SEEDS), epochs=100, batch_size=128, optimizer="Adam", learning_rate=0.001,
                  milestones=[50, 75], gamma=0.1, loss="CrossEntropyLoss", precision="float32",
                  selection="strict improvement in validation AUC, earliest on ties", device="mps",
                  fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK"), torch=torch.__version__,
                  upstream_commit="70b6b3a7ad7afddff1df2a3b735235830fbdb142")
    (root / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    train_set, val_set = fixed_split("train"), fixed_split("val")
    for seed in args.seeds:
        train(seed, train_set, val_set, torch.device("mps"), root)


if __name__ == "__main__":
    main()
