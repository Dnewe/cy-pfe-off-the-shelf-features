import os
from torch.utils.data import Dataset
import torch
import numpy as np
from collections import defaultdict


class FeaturesDataset(Dataset):
    """
    Dataset of features.
    """

    def __init__(self, root_dir, model_names):
        features_dict = defaultdict(dict)

        for model_name in os.listdir(root_dir):
            if model_name not in model_names:
                continue  # skip unwanted models
            model_dir = os.path.join(root_dir, model_name)

            for label_name in os.listdir(model_dir):
                label_dir = os.path.join(model_dir, label_name)

                for f in os.listdir(label_dir):
                    img_id = f.replace(".pt", "")
                    if img_id not in features_dict:
                        features_dict[img_id] = {"label": label_name, "features": {}}
                    features_dict[img_id]["features"][model_name] = os.path.join(
                        label_dir, f
                    )

        self.features = list(features_dict.values())
        # shuffle
        np.random.shuffle(self.features)  # type: ignore

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        label = self.features[index]["label"]
        tensors = {
            k: torch.load(v).unsqueeze(0)
            for k, v in self.features[index]["features"].items()
        }
        return tensors, label
