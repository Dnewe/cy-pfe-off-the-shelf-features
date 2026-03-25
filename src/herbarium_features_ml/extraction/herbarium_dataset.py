import os
import pandas as pd
from torch.utils.data import Dataset
import torchvision


class HerbariumDataset(Dataset):
    def __init__(self, data_dir, transform=None) -> None:
        super().__init__()
        self.transform = transform
        self.dir_original = os.path.join(data_dir, "mission_herbonaute_2000")
        self.dir_segmented = os.path.join(data_dir, "mission_herbonaute_2000_seg_black")
        labels_df = pd.read_csv(os.path.join(data_dir, "Data_v2.csv"), index_col="code")

        img_names = [
            fn.split(".")[0]
            for fn in os.listdir(self.dir_original)
            if fn.split(".")[-1] == "jpg"
        ]
        print(labels_df.head())
        img_codes = set(labels_df.index)

        self.img_ids = list(img_codes.intersection(img_names))
        self.labels = [labels_df.loc[id, "epines"] for id in self.img_ids]

        print(len(self.img_ids))
        print(len(self.labels))
        assert len(self.img_ids) == len(self.labels)

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        fp_original = os.path.join(self.dir_original, f"{self.img_ids[idx]}.jpg")
        fp_segmented = os.path.join(self.dir_segmented, f"{self.img_ids[idx]}.jpg")
        try:
            img_original = torchvision.io.read_image(fp_original)
            img_segmented = torchvision.io.read_image(fp_segmented)
        except Exception as e:
            print(f"could not load image at path {self.img_ids[idx]}")
            print(f"error: {e}")
            return None, None, None
        label = self.labels[idx]

        if self.transform:
            img_original = self.transform(img_original)
            img_segmented = self.transform(img_segmented)

        return img_original, img_segmented, label
