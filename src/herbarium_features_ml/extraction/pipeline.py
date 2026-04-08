import torchvision.transforms as transforms
import torch
import numpy as np
import os
from torch.utils.data import Subset, DataLoader

from herbarium_features_ml.utils.args import get_config
from herbarium_features_ml.utils.fs_io import create_dir
from herbarium_features_ml.extraction.herbarium_dataset import (
    HerbariumDataset,
    collate_fn,
)
from herbarium_features_ml.extraction.features_extractor import FeaturesExtractor
from herbarium_features_ml.constants.paths import INTERMEDIATE_DIR


def pipeline_extraction(config, models):
    """Extraction pipeline"""
    transform = transforms.Compose(
        [transforms.Resize((224, 224)), transforms.ConvertImageDtype(torch.float)]
    )

    dataset = HerbariumDataset(config["data_dir"], transform=transform)
    unique_labels = np.unique(np.array(dataset.labels))

    if config["max_imgs"] > 0:
        dataset = Subset(dataset, range(config["max_imgs"]))

    loader = DataLoader(
        dataset, batch_size=config["batch_size"], collate_fn=collate_fn, num_workers=2
    )

    features_extractor = FeaturesExtractor(models)

    extracted_features_dir = os.path.join(INTERMEDIATE_DIR, "extracted_features")
    create_dir(extracted_features_dir)
    features_extractor.process_dataset(
        loader, unique_labels, extracted_features_dir, config["use_cache"]
    )


if __name__ == "__main__":
    # get args
    config = get_config()

    # run
    pipeline_extraction(config["extraction"], config["models"])
