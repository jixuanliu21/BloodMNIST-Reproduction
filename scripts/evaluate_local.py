"""Evaluate one finalized checkpoint per seed and archive outputs before aggregation."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
import pickle

import medmnist
import torch

from evaluate import DATA, RESULTS, evaluate, make_dataset, publish
from train import SEEDS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    selected_seeds = (args.seed,) if args.seed is not None else SEEDS
    root = RESULTS / "local_training"
    with (DATA / "bloodmnist.npz").open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != "7053d0359d879ad8a5505303e11de1dc":
            raise ValueError("Official dataset MD5 mismatch")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS unavailable")
    pending = []
    for seed in selected_seeds:
        run = root / f"seed_{seed}"
        path = run / "best_model.pth"
        selection = json.loads((run / "selection.json").read_text())
        assert selection["seed"] == seed and selection["epochs"] == 100
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == selection["checkpoint_sha256"]
        pending.append((seed, run, path))
    dataset = make_dataset("test")
    evaluator = medmnist.Evaluator("bloodmnist", "test", size=28, root=str(DATA))
    (RESULTS / "run_logs").mkdir(parents=True, exist_ok=True)
    outputs = []
    for seed, run, checkpoint in pending:
        cache = run / "test_results.pkl"
        if cache.is_file():
            with cache.open("rb") as stream:
                outcome = pickle.load(stream)
        else:
            with (RESULTS / "run_logs/local_test_mps.log").open("a", buffering=1) as log:
                with redirect_stdout(log):
                    outcome = evaluate(seed, checkpoint, dataset, torch.device("mps"), evaluator, smoke_test=False)
            staged = cache.with_suffix(".part")
            with staged.open("xb") as stream:
                pickle.dump(outcome, stream)
            staged.replace(cache)
        outputs.append(outcome)
    if args.seed is None:
        publish(outputs, list(SEEDS), "local_training", "Seed")


if __name__ == "__main__":
    main()
