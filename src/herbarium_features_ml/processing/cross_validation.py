import numpy as np
from tqdm import tqdm
from torch.utils.data import Subset
from sklearn.model_selection import KFold, StratifiedKFold
from typing import Dict, List
from collections import defaultdict

from herbarium_features_ml.processing.features_dataset import FeaturesDataset
from herbarium_features_ml.processing.compute_clusters import get_clusters
from herbarium_features_ml.processing.evaluate import evaluate


def compute_metric_macro(folds_metrics: List[Dict[str, float]]):
    fold_scores = []
    for metrics in folds_metrics:
        score = sum(metrics[l] for l in metrics.keys()) / len(metrics)
        fold_scores.append(score)
    return np.mean(fold_scores)


def compute_metric_weighted(
    folds_metrics: List[Dict[str, float]], folds_label_weights: List[Dict[str, float]]
):
    fold_scores = []
    for metrics, weights in zip(folds_metrics, folds_label_weights):
        score = sum(metrics[l] * weights[l] for l in metrics.keys())
        fold_scores.append(score)
    return np.mean(fold_scores)


def compute_metric_per_label(folds_metrics: List[Dict[str, float]]):
    metrics_per_label = defaultdict(list)
    for metrics in folds_metrics:
        for label, m in metrics.items():
            metrics_per_label[label].append(m)

    return {l: np.mean(metrics) for l, metrics in metrics_per_label.items()}


def cross_validation(
    dataset,
    model_weights,
    k_folds,
    clustering_intra,
    clustering_inter,
    n_clusters=5,
    k_majority=3,
):

    kfold = KFold(k_folds, shuffle=True)

    folds_accuracy = []
    folds_precisions = []
    folds_recalls = []
    folds_f1_scores = []
    folds_label_weights = []

    tqdm_split = tqdm(kfold.split(dataset), total=k_folds, desc="Folds")
    for train_idxs, val_idxs in tqdm_split:
        train_subset = Subset(dataset, list(train_idxs))
        val_subset = Subset(dataset, list(val_idxs))

        centroids = get_clusters(train_subset, clustering_intra, n_clusters)

        accuracy, precisions, recalls, f1_scores, label_weights = evaluate(
            val_subset, centroids, model_weights, clustering_inter, k_majority
        )
        tqdm_split.set_postfix(acc=accuracy, f1=compute_metric_macro([f1_scores]))

        folds_accuracy.append(accuracy)
        folds_precisions.append(precisions)
        folds_recalls.append(recalls)
        folds_f1_scores.append(f1_scores)
        folds_label_weights.append(label_weights)

    print("Metrics per Label:")
    label_precisions = compute_metric_per_label(folds_precisions)
    label_recalls = compute_metric_per_label(folds_recalls)
    label_f1_scores = compute_metric_per_label(folds_f1_scores)
    for l in label_precisions.keys():
        print(
            f"{l} : prec= {label_precisions[l]:.3f}, rec= {label_recalls[l]:.3f}, f1= {label_f1_scores[l]:.3f}"
        )

    print("Metrics Macro:")
    print(f"- accuracy = {np.mean(folds_accuracy):.3f}")
    print(f"- precision = {compute_metric_macro(folds_precisions):.3f}")
    print(f"- recall = {compute_metric_macro(folds_recalls):.3f}")
    print(f"- f1-score = {compute_metric_macro(folds_f1_scores):.3f}")
