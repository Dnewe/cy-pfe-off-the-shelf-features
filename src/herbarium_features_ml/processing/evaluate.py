import numpy as np
import torch
import torch.nn.functional as F
import heapq
from collections import defaultdict, Counter
from typing import Dict, List, Any


def cosine_cnn(x1, x2):
    # x: [B, C, S*S]
    sim = F.cosine_similarity(x1, x2, dim=1)  # per channel
    return sim.mean()  # aggregate over channels


def cosine_vit(x1, x2):
    # x: [B, P, E]
    sim = F.cosine_similarity(x1, x2, dim=1)  # per embedding dim
    return sim.mean()


def cosine_similarity(
    tensors: Dict[str, torch.Tensor],
    centroids: Dict[str, Dict[str, List[torch.Tensor]]],
    weights: Dict[str, float],
):  # TODO add weights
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


def evaluate(dataset, centroids, weights, clustering_inter, k_majority):
    pred_labels = []
    true_labels = []

    for tensors, label in dataset:
        similarity_scores = cosine_similarity(tensors, centroids, weights)

        pred_label = get_prediction(similarity_scores, clustering_inter, k_majority)
        pred_labels.append(pred_label)
        true_labels.append(label)

    tp = sum((int(p == "1.0" and t == "1.0") for p, t in zip(pred_labels, true_labels)))
    tn = sum((int(p == "0.0" and t == "0.0") for p, t in zip(pred_labels, true_labels)))
    fp = sum((int(p == "1.0" and t == "0.0") for p, t in zip(pred_labels, true_labels)))
    fn = sum((int(p == "0.0" and t == "1.0") for p, t in zip(pred_labels, true_labels)))

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)

    return accuracy, precision, recall, f1
