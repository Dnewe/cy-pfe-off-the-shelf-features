import numpy as np
import torch
import torch.nn.functional as F
import heapq
from collections import defaultdict, Counter
from typing import Dict, List, Any
from tqdm import tqdm


def cosine_cnn(x1, x2):
    # x: [B, C, S*S]
    sim = F.cosine_similarity(x1, x2, dim=1)  # per channel
    return sim.mean()


def cosine_vit(x1, x2):
    # x: [B, P, E]
    sim = F.cosine_similarity(x1, x2, dim=2)  # per embedding dim
    return sim.mean()


def cosine_similarity(
    tensors: Dict[str, torch.Tensor],
    centroids: Dict[str, Dict[str, List[torch.Tensor]]],
    weights: Dict[str, float],
):
    """
    Compute similarity scores per label

    Returns:
        dict: {label: cosine_sim_score}
    """
    accumulator = defaultdict(
        lambda: defaultdict(list)
    )  # {label: {model_name: [sim_score_centroid1, ...]}}

    for label, label_centroids in centroids.items():
        for model_name, tensor in tensors.items():
            if "resnet" in model_name:
                accumulator[label][model_name].extend(
                    [cosine_cnn(tensor, c) for c in label_centroids[model_name]]
                )
            elif "vit" in model_name:
                accumulator[label][model_name].extend(
                    [cosine_vit(tensor, c) for c in label_centroids[model_name]]
                )

    similarity_scores = []  # dict {label: list(clusters similarity)}
    for label, model_scores in accumulator.items():
        temp = defaultdict(list)
        for model_name, scores in model_scores.items():
            for i, score in enumerate(scores):
                base_model_name = model_name.split("_layer")[0]
                temp[i].append(weights[base_model_name] * score)

        cluster_scores = [np.mean(scores) for scores in temp.values()]

        similarity_scores.extend(
            {"label": label, "score": score} for score in cluster_scores
        )

    return similarity_scores


def get_prediction(sim_scores: List[Dict[str, Any]], mode="max", k_majority=3):
    if mode == "max":
        return max(sim_scores, key=lambda x: x["score"])["label"]
    if mode == "topk":
        topk = heapq.nlargest(k_majority, sim_scores, key=lambda x: x["score"])
        labels = [x["label"] for x in topk]
        most_common_label = Counter(labels).most_common(1)[0][0]
        return most_common_label


def evaluate(dataset, centroids, weights, clustering_inter, k_majority, verbose=True):
    pred_labels = []
    target_labels = []

    for tensors, label in tqdm(dataset):
        similarity_scores = cosine_similarity(tensors, centroids, weights)

        pred_label = get_prediction(similarity_scores, clustering_inter, k_majority)
        pred_labels.append(pred_label)
        target_labels.append(label)

    unique_labels = np.unique(target_labels)
    num_labels = len(unique_labels)
    label_to_idx = {l: i for i, l in enumerate(unique_labels)}
    idx_to_label = {i: l for i, l in enumerate(unique_labels)}
    conf_matrix = np.zeros((num_labels, num_labels))  # (true, pred)
    for pred, true in zip(pred_labels, target_labels):
        conf_matrix[label_to_idx[true], label_to_idx[pred]] += 1

    precisions = {}
    recalls = {}
    f1s = {}

    total = conf_matrix.sum()

    for k in range(num_labels):
        label = idx_to_label[k]
        tp = conf_matrix[k, k]
        fp = conf_matrix[:, k].sum() - tp
        fn = conf_matrix[k, :].sum() - tp

        precisions[label] = tp / (tp + fp + 1e-8)
        recalls[label] = tp / (tp + fn + 1e-8)
        f1s[label] = (
            2
            * precisions[label]
            * recalls[label]
            / (precisions[label] + recalls[label] + 1e-8)
        )

    accuracy = sum(conf_matrix[k, k] for k in range(num_labels)) / total
    label_weights = {
        idx_to_label[k]: np.sum(conf_matrix[k, :]) / total for k in range(num_labels)
    }

    return accuracy, precisions, recalls, f1s, label_weights
