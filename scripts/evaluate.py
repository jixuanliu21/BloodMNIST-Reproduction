"""Evaluate the three fixed MedMNIST ResNet-18 (28) releases on BloodMNIST."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import medmnist
import numpy as np
import torch
from sklearn import metrics
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("BLOODMNIST_DATA_ROOT", ROOT / "external-assets/data"))
WEIGHTS = Path(os.environ.get("BLOODMNIST_WEIGHTS", ROOT / "external-assets/checkpoints"))
RESULTS = Path(os.environ.get("BLOODMNIST_OUTPUT", ROOT / "runs/reproduction"))
UPSTREAM = Path(os.environ.get("BLOODMNIST_EXPERIMENTS", ROOT / "external-assets/experiments"))
sys.path.insert(0, str(UPSTREAM / "MedMNIST2D"))
from models import ResNet18

PAPER = {"accuracy": 0.958, "auc": 0.998}
CLASSES = list(range(8))
LABELS = [medmnist.INFO["bloodmnist"]["label"][str(k)] for k in CLASSES]


def write_csv(path, rows):
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_dataset(split):
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
    return medmnist.BloodMNIST(split=split, size=28, transform=transform, root=str(DATA), download=False)


@torch.inference_mode()
def predict(model, dataset, device):
    all_probabilities = []
    for images, _ in DataLoader(dataset, batch_size=128, shuffle=False):
        all_probabilities.append(torch.softmax(model(images.to(device)), dim=1).cpu().numpy())
    scores = np.concatenate(all_probabilities)
    if not np.isfinite(scores).all() or not np.allclose(scores.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Invalid probabilities")
    return scores


def scales(name, value):
    return {name: float(value), f"{name}_percent": float(value * 100)}


def evaluate(run, checkpoint, dataset, device, evaluator, *, smoke_test=True):
    model = ResNet18(in_channels=3, num_classes=8)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["net"], strict=True)
    model.to(device).eval()
    started = time.monotonic()
    if smoke_test:
        validation = make_dataset("val")
        smoke = predict(model, Subset(validation, range(16)), device)
        print(f"run={run}, strict load and validation smoke passed, shape={smoke.shape}, device={device}", flush=True)
    scores = predict(model, dataset, device)
    targets = dataset.labels.ravel()
    assert np.array_equal(targets, evaluator.labels.ravel()) and len(targets) == 3421
    auc, accuracy = evaluator.evaluate(scores)
    decisions = scores.argmax(axis=1)
    precision, recall, f1, support = metrics.precision_recall_fscore_support(
        targets, decisions, labels=CLASSES, zero_division=0
    )
    class_auc = [metrics.roc_auc_score(targets == k, scores[:, k]) for k in CLASSES]
    assert np.isclose(auc, np.mean(class_auc)) and accuracy == (targets == decisions).mean()
    confusion = metrics.confusion_matrix(targets, decisions, labels=CLASSES)
    metrics_run = {
        "accuracy": accuracy, "auc": auc,
        "macro_f1": metrics.f1_score(targets, decisions, average="macro"),
        "weighted_f1": metrics.f1_score(targets, decisions, average="weighted"),
        "balanced_accuracy": metrics.balanced_accuracy_score(targets, decisions),
    }
    rows = [dict(run=run, sample_index=i, label=int(y), label_name=LABELS[y],
                 predicted_label=int(p), predicted_class=LABELS[p],
                 **{f"prob_{label}": float(s[k]) for k, label in enumerate(LABELS)})
            for i, (y, p, s) in enumerate(zip(targets, decisions, scores))]
    per_class = [dict(run=run, class_id=k, class_name=LABELS[k], support=int(support[k]),
                      **scales("precision", precision[k]), **scales("recall", recall[k]),
                      **scales("f1", f1[k]), **scales("auc", class_auc[k])) for k in CLASSES]
    print(json.dumps(dict(run=run, evaluated=len(targets), seconds=time.monotonic() - started,
                          correct=int((targets == decisions).sum()), **metrics_run)), flush=True)
    return metrics_run, rows, per_class, confusion


def main():
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS unavailable")
    metadata = json.loads((RESULTS / "resource_verification.json").read_text())
    with (DATA / "bloodmnist.npz").open("rb") as data:
        assert hashlib.file_digest(data, "md5").hexdigest() == metadata["data_md5"]
    checkpoints = [WEIGHTS / f"resnet18_28_{i}.pth" for i in (1, 2, 3)]
    for path in checkpoints:
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == metadata["checkpoints"][path.name]
    settings = dict(device="mps", torch=torch.__version__, medmnist=medmnist.__version__,
                    batch_size=128, precision="float32", fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK"),
                    upstream_commit="70b6b3a7ad7afddff1df2a3b735235830fbdb142",
                    official_runs=[p.name for p in checkpoints], smoke_split="val", smoke_count=16,
                    test_split_size=3421, normalization="ToTensor then Normalize([0.5],[0.5])")
    (RESULTS / "run_logs/config.json").write_text(json.dumps(settings, indent=2) + "\n")
    dataset = make_dataset("test")
    evaluator = medmnist.Evaluator("bloodmnist", "test", size=28, root=str(DATA))
    comparison_path = RESULTS / "reproduction_comparison.csv"
    if comparison_path.is_file():
        with comparison_path.open() as prior:
            if any(row.get("status") != "NOT_RUN" for row in csv.DictReader(prior)):
                raise FileExistsError("Comparison already contains completed evaluation")
    outputs = [evaluate(i, path, dataset, torch.device("mps"), evaluator)
               for i, path in enumerate(checkpoints, 1)]
    publish(outputs, [1, 2, 3], "official_checkpoint", "Official checkpoint")


def publish(outputs, run_ids, evaluation_type, label):
    write_csv(RESULTS / "per_sample_predictions.csv", sum((entry[1] for entry in outputs), []))
    write_csv(RESULTS / "per_class_metrics.csv", sum((entry[2] for entry in outputs), []))
    comparison = []
    for metric in outputs[0][0]:
        values = [item[0][metric] for item in outputs]
        for run, score in enumerate(values + [np.mean(values)], 1):
            mean = run == len(values) + 1
            paper = PAPER.get(metric)
            sd = np.std(values, ddof=1) if mean else None
            comparison.append(dict(
                evaluation=evaluation_type, run="mean" if mean else run_ids[run - 1], metric=metric,
                paper_raw="" if paper is None else paper, paper_percent="" if paper is None else 100 * paper,
                **scales("local", score), sd_raw="" if sd is None else sd, sd_pp="" if sd is None else 100 * sd,
                difference_pp="" if paper is None else 100 * (score - paper),
                unique_test_images=3421, prediction_count=3421 * (len(values) if mean else 1),
                protocol_match=("CORE_TRAINING_AND_EVALUATION_MATCH_DEVICE_AND_SEEDS_DIFFER"
                                if evaluation_type == "local_training" else "EVALUATION_MATCH_DEVICE_DIFFERS"),
                status="EVALUATED"))

    confusion_rows = [dict(run=run, true_class=LABELS[y], predicted_class=LABELS[p], count=int(array[y, p]))
                      for run, array in zip(run_ids, [item[3] for item in outputs])
                      for y in CLASSES for p in CLASSES]
    write_csv(RESULTS / "confusion_matrix.csv", confusion_rows)
    figure, axes = plt.subplots(1, 3, figsize=(18, 6), layout="constrained")
    for run, (axis, item) in zip(run_ids, zip(axes, outputs)):
        metrics.ConfusionMatrixDisplay(item[3], display_labels=LABELS).plot(
            ax=axis, colorbar=False, xticks_rotation=65, cmap="Blues"
        )
        axis.set_title(f"{label} {run}, n=3,421")
    figure.savefig(RESULTS / "confusion_matrix.png", dpi=160)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for (metric, paper), axis in zip(PAPER.items(), axes):
        values = np.array([entry[0][metric] for entry in outputs]) * 100
        axis.axhline(paper * 100, linestyle="--", color="#b45309", label="Paper")
        axis.scatter(np.arange(1, 4), values, color="#2563eb", label="Local checkpoint")
        axis.errorbar(4, values.mean(), yerr=values.std(ddof=1), fmt="o", color="#134e4a", label="Mean ± SD")
        axis.set(xticks=[1, 2, 3, 4], xticklabels=[*(str(run) for run in run_ids), "Mean"], ylabel="Percent",
                 title="Accuracy" if metric == "accuracy" else "Macro OvR AUC")
        axis.legend(fontsize=8)
    figure.savefig(RESULTS / "paper_vs_local.png", dpi=180)
    plt.close(figure)
    if evaluation_type == "local_training":
        for metric, paper_value in PAPER.items():
            comparison.append(dict(evaluation="official_checkpoint", run="", metric=metric,
                                   paper_raw=paper_value, paper_percent=paper_value * 100,
                                   local="", local_percent="", sd_raw="", sd_pp="", difference_pp="",
                                   unique_test_images=0, prediction_count=0,
                                   protocol_match="UNVERIFIED", status="NOT_RUN"))
    comparison_path = RESULTS / "reproduction_comparison.csv"
    comparison_stage = comparison_path.with_suffix(".csv.part")
    write_csv(comparison_stage, comparison)
    comparison_stage.replace(comparison_path)


if __name__ == "__main__":
    main()
