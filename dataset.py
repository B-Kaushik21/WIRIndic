import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class IndicCRNNDataset(Dataset):
    def __init__(self, img_txt, label_txt=None):
        self.img_paths = open(img_txt, encoding="utf-8").read().splitlines()
        self.labels = None
        if label_txt:
            self.labels = open(label_txt, encoding="utf-8").read().splitlines()

        self.transform = transforms.Compose([
            transforms.Resize((32, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("L")
        img = self.transform(img)

        if self.labels:
            return img, self.labels[idx]
        else:
            return img, self.img_paths[idx]
