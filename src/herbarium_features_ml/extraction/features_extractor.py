import os
import sys
from tqdm import tqdm
from typing import List, Dict, Any
import torch

from herbarium_features_ml.extraction.models.resnet import ResNet50
from herbarium_features_ml.extraction.models.vit import ViTB16
from herbarium_features_ml.utils.fs_io import create_dir, del_dir


class FeaturesExtractor:
    def __init__(self, models: Dict[str, Dict[str,Any]]):
        self.models = models

    def load_model(self, model_name:str, kwargs:Dict[str,Any]):
        match model_name:
            case "resnet50": 
                return ResNet50(**kwargs)
            case "vit_b_16":
                return ViTB16(**kwargs)
            case _:
                print(f"{model_name} is not implemented.")
                sys.exit(0)
        
    @classmethod
    def load_baseline(cls):
        models = {"resnet50": {"tap_layer": 3}, "vit_b_16": {"tap_layer": 3}}
        return cls(models)

    @torch.inference_mode()
    def process_dataset(self, dataset, unique_labels, out_dir):
        """Extract features from dataset"""

        for model_name, model_kwargs in self.models.items():
            model = self.load_model(model_name, model_kwargs)

            model_layer_dir = os.path.join(
                out_dir, f"{model_name}_layer{str(model.tap_layer)}"
            )
            create_dir(model_layer_dir)

            label_dirs = {
                label: os.path.join(model_layer_dir, str(label))
                for label in unique_labels
            }
            for label_dir in label_dirs.values():
                del_dir(label_dir)
                create_dir(label_dir)

            for i, (x, _, y) in enumerate(tqdm(dataset)):
                if x is None:
                    continue

                x = x.unsqueeze(0)  # to batch (size 1)
                feat = model(x)
                label = y.item()

                feat_fp = os.path.join(label_dirs[label], f"{i}.pt")
                torch.save(feat, feat_fp)
