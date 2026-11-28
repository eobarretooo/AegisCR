"""Evaluation layer: hand-read ground truth (datasets/aegiscr_val_v1) and accuracy / tracking metrics."""

from aegiscr.evaluation.datasets import load_split
from aegiscr.evaluation.metrics import classification_report, mot_metrics

__all__ = ["load_split", "classification_report", "mot_metrics"]
