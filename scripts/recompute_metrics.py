"""Recompute the three accepted runs from CSV without loading or running a model."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import medmnist
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

PROJECT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
DATA_MD5 = "7053d0359d879ad8a5505303e11de1dc"


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=PROJECT / "results/reproduction_comparison.csv")
    parser.add_argument("--data-root", type=Path,
                        required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    dataset_md5 = digest(args.data_root / "bloodmnist.npz", "md5")
    if dataset_md5 != DATA_MD5:
        raise ValueError("BloodMNIST NPZ MD5 mismatch")

    evaluator = medmnist.Evaluator("bloodmnist", "test", size=28, root=str(args.data_root))
    classes = medmnist.INFO["bloodmnist"]["label"]
    columns = [f"prob_{classes[str(index)]}" for index in range(8)]
    expected_labels = evaluator.labels.ravel()
    rows = read_rows(args.predictions)
    if {int(row["run"]) for row in rows} != set(SEEDS):
        raise ValueError("Expected exactly seeds 42, 43 and 44")
    saved = {(row["run"], row["metric"]): row for row in read_rows(args.reference)
             if row["evaluation"] == "local_training"}
    groups, runs = {}, {}
    for seed in SEEDS:
        group = sorted((row for row in rows if int(row["run"]) == seed),
                       key=lambda row: int(row["sample_index"]))
        if [int(row["sample_index"]) for row in group] != list(range(len(expected_labels))):
            raise ValueError(f"Missing or duplicate sample for seed {seed}")
        labels = np.array([int(row["label"]) for row in group])
        scores = np.array([[float(row[key]) for key in columns] for row in group])
        if not np.array_equal(labels, expected_labels):
            raise ValueError(f"Test labels differ for seed {seed}")
        if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
            raise ValueError(f"Invalid probability for seed {seed}")
        if not np.allclose(scores.sum(axis=1), 1.0, rtol=0, atol=1e-6):
            raise ValueError(f"Probabilities do not sum to one for seed {seed}")
        decisions = scores.argmax(axis=1)
        if not np.array_equal(decisions, [int(row["predicted_label"]) for row in group]):
            raise ValueError(f"Saved decisions differ for seed {seed}")
        official = evaluator.evaluate(scores)
        runs[seed] = {
            "accuracy": official.ACC, "auc": official.AUC,
            "macro_f1": f1_score(labels, decisions, average="macro"),
            "weighted_f1": f1_score(labels, decisions, average="weighted"),
            "balanced_accuracy": balanced_accuracy_score(labels, decisions),
        }
        groups[seed] = group

    comparison = []
    for metric in runs[SEEDS[0]]:
        values = [runs[seed][metric] for seed in SEEDS]
        for run, value in zip((*SEEDS, "mean"), (*values, np.mean(values))):
            official_row = saved[str(run), metric]
            if not np.isclose(value, float(official_row["local"]), rtol=0, atol=1e-12):
                raise ValueError(f"Archived metric differs for {run}/{metric}")
            sd = float(np.std(values, ddof=1)) if run == "mean" else None
            if sd is not None and not np.isclose(sd, float(official_row["sd_raw"]), rtol=0, atol=1e-12):
                raise ValueError(f"Archived SD differs for {metric}")
            paper = float(official_row["paper_raw"]) if official_row["paper_raw"] else None
            comparison.append(dict(run=run, metric=metric, value=float(value), percent=float(100 * value),
                                   sample_sd=sd, sample_sd_pp=None if sd is None else 100 * sd,
                                   paper_raw=paper, difference_pp=None if paper is None else 100 * (value - paper),
                                   test_images_per_seed=len(expected_labels)))

    args.output.mkdir(parents=True, exist_ok=False)
    for seed, group in groups.items():
        write_rows(args.output / f"seed_{seed}_predictions.csv", group)
    write_rows(args.output / "metrics_recomputed.csv", comparison)
    metadata = dict(input_predictions_sha256=digest(args.predictions), reference_sha256=digest(args.reference),
                    data_md5=dataset_md5, rows=len(rows), test_images_per_seed=len(expected_labels),
                    seeds=SEEDS, match_atol=1e-12, official_checkpoint_evaluation="NOT_RUN")
    (args.output / "verification.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for row in comparison:
        if row["run"] == "mean":
            print(f"{row['metric']}: {row['percent']:.6f}% ± {row['sample_sd_pp']:.6f} pp")


if __name__ == "__main__":
    main()
