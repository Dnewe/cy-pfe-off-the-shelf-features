import torchvision.transforms as transforms
import torch
import numpy as np
from torch.utils.data import Subset

from herbarium_features_ml.utils.args import get_config
from herbarium_features_ml.extraction.herbarium_dataset import HerbariumDataset
from herbarium_features_ml.extraction.features_extractor import FeaturesExtractor


def pipeline_extraction(config, models):
    """Extraction pipeline"""
    transform = transforms.Compose(
        [transforms.Resize((224, 224)), transforms.ConvertImageDtype(torch.float)]
    )

    dataset = HerbariumDataset(config["data_dir"], transform=transform)
    unique_labels = np.unique(np.array(dataset.labels))

    if config["max_imgs"] > 0:
        dataset = Subset(dataset, range(config["max_imgs"]))

    features_extractor = FeaturesExtractor(models)

    features_extractor.process_dataset(dataset, unique_labels, "data/02_intermediate")


if __name__ == "__main__":
    # get args
    config = get_config()

    # run
    pipeline_extraction(config["extraction"], config["models"])
