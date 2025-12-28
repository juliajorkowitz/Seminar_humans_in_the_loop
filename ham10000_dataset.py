import os
import pandas as pd
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

class HAM10000Dataset(Dataset):
    def __init__(
        self,
        root,
        csv_file,
        image_field="image_id",
        target_field="target",
        bias_field=None,
        transform=None,
    ):
        self.root = root
        self.data = pd.read_csv(csv_file)
        self.image_field = image_field
        self.target_field = target_field
        self.bias_field = bias_field
        self.transform = transform

        # Safety
        self.data[target_field] = self.data[target_field].astype(int)
        labels = self.data[self.target_field].values
        classes, counts = np.unique(labels, return_counts=True)
        weights = counts.sum() / counts
        self.class_weights_list = weights.tolist()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        row = self.data.iloc[idx]

        img_name = row[self.image_field]
        image_id = img_name  # name für Logging

        img_file = img_name + ".jpg"

        path1 = os.path.join(self.root, "HAM10000_images_part_1", img_file)
        path2 = os.path.join(self.root, "HAM10000_images_part_2", img_file)

        if os.path.exists(path1):
            img_path = path1
        else:
            img_path = path2

        image = Image.open(img_path).convert("RGB")
        label = int(row[self.target_field])

        if self.transform:
            image = self.transform(image)

        # 👇 WICHTIG: g IMMER zurückgeben
        if self.bias_field is not None:
            group = row[self.bias_field]
        else:
            group = 0  # Dummy-Gruppe

        return (image, label, group), image_id




       