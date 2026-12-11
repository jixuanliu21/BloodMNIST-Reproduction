# BloodMNIST reproduction

Three independent ResNet-18 (28×28 RGB) runs, seeds 42–44, used the official split. Best validation AUC selected the checkpoint before the final test. Each run evaluated 3,421 images. The historical test produced 10,263 predictions.

| Metric | Paper | Local mean ± sample SD | Difference |
|---|---:|---:|---:|
| Accuracy | 95.80% | 95.927117% ± 0.261996 pp | +0.127117 pp |
| AUC | 99.80% | 99.732342% ± 0.016548 pp | −0.067658 pp |

Core training and evaluation protocol matched. Device and seed details differ. Official checkpoint evaluation is **NOT_RUN**. The local training reproduction was evaluated on the full official test split.

The official splits contain nine groups of pixel-identical cross-split images, including one label conflict. The benchmark used the unmodified official splits. The Acevedo audit found 14,472 unique BloodMNIST images with probable near-image matches to the CytoSAE Acevedo evaluation. Original JPEG identity is unconfirmed. These results do not establish independent external generalization relative to CytoSAE.

[Seed metrics](../results/reproduction_comparison.csv) · [Per-class metrics](../results/per_class_metrics.csv) · [Confusion matrix](../results/confusion_matrix.png) · [Overlap audit](../results/acevedo_overlap_audit.json)
