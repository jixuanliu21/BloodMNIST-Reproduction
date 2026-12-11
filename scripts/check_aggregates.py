"""Validate the published summary against three accepted test scores."""
import csv
import math
import statistics
from pathlib import Path

source = Path(__file__).resolve().parents[1] / "results/reproduction_comparison.csv"
with source.open(newline="") as stream:
    rows = list(csv.DictReader(stream))

for metric in ("accuracy", "auc"):
    selected = {row["run"]: row for row in rows
                if row["metric"] == metric and row["evaluation"] == "local_training"}
    scores = [float(selected[seed]["local_percent"]) for seed in ("42", "43", "44")]
    summary = selected["mean"]
    mean = statistics.mean(scores)
    sd = statistics.stdev(scores)
    difference = mean - float(summary["paper_percent"])
    for key, calculated in (("local_percent", mean), ("sd_pp", sd),
                            ("difference_pp", difference)):
        if not math.isclose(calculated, float(summary[key]), rel_tol=0, abs_tol=1e-10):
            raise SystemExit(f"{metric} {key} mismatch")
    print(f"{metric}: {mean:.6f}% ± {sd:.6f} pp, difference {difference:+.6f} pp")
