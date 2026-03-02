from torch.utils.data import Dataset
from PIL import Image
import os


class MVTecDataset(Dataset):
    def __init__(self, root_dir, transform=None , phase = "train"):
        self.root = root_dir
        self.transform = transform
        self.image_paths = []
        self.phase = phase

        if self.phase == "train":
            good_dir = os.path.join(self.root , "train" , "good")

            for img in os.listdir(good_dir):
                self.image_paths.append(
                    os.path.join(good_dir , img)
            )

        elif self.phase == "test":
            test_dir = os.path.join(self.root , "test")
        
            for defect_type in os.listdir(test_dir):
                defect_dir = os.path.join(test_dir , defect_type)

                for img in os.listdir(defect_dir):
                    self.image_paths.append(
                        os.path.join(defect_dir, img)
                    )
        else: 
            raise ValueError("phase must be 'train' or 'test'")
        
    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img
