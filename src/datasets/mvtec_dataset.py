from torch.utils.data import Dataset
from PIL import Image
import os


class MVTecDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.image_paths = []

        good_dir = os.path.join(root_dir, "train", "good")

        for img in os.listdir(good_dir):
            self.image_paths.append(
                os.path.join(good_dir, img)
            )

    #self.image_paths = 
    # [
    # data/capusle/train/good/000.png ,
    # data/capusle/train/good/001.png
    # ]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img
