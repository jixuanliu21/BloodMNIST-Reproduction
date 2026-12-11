# Environment and execution

The accepted run used Python 3.11.18, PyTorch 2.8.0, torchvision 0.23.0, MedMNIST 3.0.2, NumPy 1.26.4 and scikit-learn 1.6.1. Use the archived [dependency snapshot](../results/run_logs/environment_freeze.txt) as a reference. Use platform-appropriate PyTorch wheels.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 medmnist==3.0.2 numpy==1.26.4 scikit-learn==1.6.1 matplotlib
```

Acquire the official `bloodmnist.npz` from the [asset sources](../THIRD_PARTY_NOTICES.md) and verify MD5 `7053d0359d879ad8a5505303e11de1dc`. Set BLOODMNIST_DATA_ROOT to the directory holding the NPZ. For Apple MPS training, set BLOODMNIST_EXPERIMENTS to a checkout of [MedMNIST/experiments](https://github.com/MedMNIST/experiments) at `70b6b3a7ad7afddff1df2a3b735235830fbdb142`, with `MedMNIST2D/models.py` inside it. Use a fresh BLOODMNIST_OUTPUT directory. Historical model selection, training and test settings are in the [configuration](../results/local_training/config.json).

```sh
export BLOODMNIST_OUTPUT="$PWD/runs/reproduction"
PYTORCH_ENABLE_MPS_FALLBACK=0 python scripts/train.py
PYTORCH_ENABLE_MPS_FALLBACK=0 python scripts/evaluate_local.py
```

On Mac or Linux, independently recompute the metrics on CPU when the authorized predictions or independently produced predictions are available. Existing predictions are excluded from this release. The script verifies the original NPZ and compares recomputed metrics to the reference CSV.

```sh
python scripts/recompute_metrics.py --data-root "$BLOODMNIST_DATA_ROOT" \
  --predictions "$AUTHORIZED_PREDICTIONS" --reference results/reproduction_comparison.csv \
  --output runs/recomputed
```

For a public-file-only check, recompute the means, sample SDs and differences from the three recorded seed scores using [aggregate verification](../scripts/check_aggregates.py). This check does not run inference or derive scores from individual images.
