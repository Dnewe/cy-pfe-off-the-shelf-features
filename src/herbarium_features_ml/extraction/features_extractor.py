import os
import sys
from tqdm import tqdm
from typing import Dict, Any
import torch

from herbarium_features_ml.extraction.models.resnet import ResNet50
from herbarium_features_ml.extraction.models.vit import ViTB16
from herbarium_features_ml.utils.fs_io import create_dir, del_dir


class FeaturesExtractor:
    def __init__(self, models: Dict[str, Dict[str, Any]]):
        self.models = models

    def load_model(self, model_name: str, kwargs: Dict[str, Any]):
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
    def process_dataset(self, loader, unique_labels, out_dir, use_cache=True):
        """Extract features from dataset"""

        for model_name, model_kwargs in self.models.items():
            model = self.load_model(model_name, model_kwargs)
            model.eval()

            model_layer_dir = os.path.join(
                out_dir, f"{model_name}_layer{str(model.tap_layer)}"
            )
            if use_cache and os.path.isdir(model_layer_dir):
                print(f"Using cached {os.path.basename(model_layer_dir)} features")
                continue

            create_dir(model_layer_dir)

            label_dirs = {
                label: os.path.join(model_layer_dir, str(label))
                for label in unique_labels
            }
            for label_dir in label_dirs.values():
                del_dir(label_dir)
                create_dir(label_dir)

            for batch in tqdm(loader):
                if batch is None:
                    print(f"Batch is None")
                    continue

                x, _, y, img_ids = batch

                feat = model(x)

                for f, label, img_id in zip(feat, y, img_ids):
                    feat_fp = os.path.join(label_dirs[label], f"{img_id}.pt")
                    torch.save(f, feat_fp)  # TODO THIS DOES NOT WORK FOR BATCH SIZE > 1
