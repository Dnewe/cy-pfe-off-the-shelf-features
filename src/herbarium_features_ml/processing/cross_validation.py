import numpy as np
from tqdm import tqdm
from torch.utils.data import Subset
from sklearn.model_selection import KFold

from herbarium_features_ml.processing.compute_clusters import get_clusters
from herbarium_features_ml.processing.evaluate import evaluate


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

    accuracies = []
    precisions = []
    recalls = []
    f1s = []

    tqdm_split = tqdm(kfold.split(dataset), total=k_folds, desc="Folds")
    for train_idxs, val_idxs in tqdm_split:

        train_subset = Subset(dataset, list(train_idxs))
        val_subset = Subset(dataset, list(val_idxs))

        centroids = get_clusters(train_subset, clustering_intra, n_clusters)

        accuracy, precision, recall, f1 = evaluate(
            val_subset, centroids, model_weights, clustering_inter, k_majority
        )
        tqdm_split.set_postfix(acc=accuracy, f1=f1)

        accuracies.append(accuracy)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    print(f"accuracy : {np.mean(accuracies):.3f}")
    print(f"precision : {np.mean(precisions):.3f}")
    print(f"recall : {np.mean(recalls):.3f}")
    print(f"f1-score : {np.mean(f1s):.3f}")
