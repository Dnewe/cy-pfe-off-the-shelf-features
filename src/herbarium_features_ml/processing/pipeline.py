import os

from herbarium_features_ml.utils.args import get_config
from herbarium_features_ml.processing.features_dataset import FeaturesDataset
from herbarium_features_ml.processing.cross_validation import cross_validation
from herbarium_features_ml.constants.paths import INTERMEDIATE_DIR




def pipeline_processing(config, models):
    """Processing pipeline"""
    model_names = [
        f"{model_name}_layer{kwargs['tap_layer']}"
        for model_name, kwargs in models.items()
    ]
    dataset = FeaturesDataset(
        os.path.join(INTERMEDIATE_DIR, "extracted_features"), model_names
    )

    cross_validation(dataset, **config)


if __name__ == "__main__":
    # get args
    config = get_config()

    # run
    pipeline_processing(config["processing"], config["models"])
