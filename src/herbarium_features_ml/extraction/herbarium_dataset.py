import os
import torch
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
        img_codes = set(labels_df.index)

        self.img_ids = list(img_codes.intersection(img_names))
        self.labels = [labels_df.loc[id, "epines"] for id in self.img_ids]
        assert len(self.img_ids) == len(self.labels)

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        fp_original = os.path.join(self.dir_original, f"{img_id}.jpg")
        fp_segmented = os.path.join(self.dir_segmented, f"{img_id}.jpg")
        try:
            img_original = torchvision.io.read_image(fp_original)
            img_segmented = torchvision.io.read_image(fp_segmented)
        except Exception as e:
            print(f"could not load image {img_id}")
            print(f"error: {e}")
            return None
        label = self.labels[idx]

        if self.transform:
            img_original = self.transform(img_original)
            img_segmented = self.transform(img_segmented)

        return img_original, img_segmented, label, img_id
    

def collate_fn(batch):
    # remove failed samples
    batch = [b for b in batch if b is not None]

    if len(batch) == 0:
        return None

    x, _, y, img_id = zip(*batch)

    x = torch.stack(x)
    y = torch.tensor(y)

    return x, None, y, img_id
