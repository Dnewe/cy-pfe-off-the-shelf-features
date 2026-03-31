from collections import defaultdict
from typing import Dict, List
from sklearn.cluster import KMeans
import sys
import torch
import numpy as np


def compute_knn_clusters(features: np.ndarray, n_clusters=5) -> List[torch.Tensor]:
    shape = features.shape
    features_flatten = features.reshape(shape[0], -1)

    kmeans = KMeans(n_clusters)
    kmeans.fit(features_flatten)

    clusters_array = kmeans.cluster_centers_.reshape(n_clusters, *shape[1:])
    clusters = [torch.tensor(cluster).unsqueeze(0) for cluster in clusters_array]

    return clusters


def compute_clusters(tensors, mode="mean", **kwargs):
    if mode == "none":
        return tensors
    elif mode == "mean":
        return [torch.stack(tensors).mean(dim=0)]
    elif mode == "knn":
        return compute_knn_clusters(
            torch.cat(tensors, dim=0).cpu().numpy(), kwargs["n_clusters_per_label"]
        )
    else:
        print(f"{mode} not implemented")
        sys.exit(0)


def get_clusters(dataset, mode="mean", n_clusters_per_label=5) -> Dict:
    """
    Compute a list of clusters for each label and model

    Returns:
        dict: {label: {model_name: list(clusters_tensor)}}
    """

    accumulator = defaultdict(lambda: defaultdict(list))

    for tensors, label in dataset:
        for model_name, tensor in tensors.items():
            accumulator[label][model_name].append(tensor)

    clusters = {}
    for label, model_tensors in accumulator.items():
        clusters[label] = {
            model_name: compute_clusters(
                tensors, mode, n_clusters_per_label=n_clusters_per_label
            )
            for model_name, tensors in model_tensors.items()
        }

    return clusters
