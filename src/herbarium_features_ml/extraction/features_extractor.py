import os
from tqdm import tqdm
from typing import List
import torch

from herbarium_features_ml.extraction.models.resnet import CNNBackbone
from herbarium_features_ml.extraction.models.vit import ViTBackbone
from herbarium_features_ml.utils.fs_io import create_dir, del_dir


class FeaturesExtractor():

    def __init__(self, models):
        self.models = models

    @classmethod
    def load_baseline(cls, cnn_layer=2, vit_layer=6):
        models = [
            CNNBackbone(tap_layer=cnn_layer),
            ViTBackbone(tap_layer=vit_layer)
        ]
        return cls(models)
    
    @torch.inference_mode()
    def process_dataset(self, dataset, unique_labels, out_dir):
        """Extract features from dataset"""

        for model in self.models:
            model_layer_dir = os.path.join(out_dir, f"{model.NAME}_layer{str(model.tap_layer)}")
            create_dir(model_layer_dir)

            label_dirs = {label: os.path.join(model_layer_dir, str(label)) for label in unique_labels}
            for label_dir in label_dirs.values():
                del_dir(label_dir)
                create_dir(label_dir)

            for i, (x, _, y) in enumerate(tqdm(dataset)):
                if x is None:
                    continue

                x = x.unsqueeze(0) # to batch (size 1)
                feat = model(x)
                label = y.item()
                
                feat_fp = os.path.join(label_dirs[label], f"{i}.pt")
                torch.save(feat, feat_fp)

