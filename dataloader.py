from pathlib import Path

import clip
from sklearn.model_selection import train_test_split
from torch.utils.data import ConcatDataset, DataLoader as BatchLoader, Subset
from torchvision.datasets import ImageFolder


class DataLoader:
    def __init__(self, dataset_dir, device):
        self.dataset_dir = Path(dataset_dir)
        self.model, self.preprocess = clip.load("ViT-B/16", device=device, download_root="models/clip")

    def get_data(self, test_size=0.2, train_size=None, synthetic_data=False, rs=116, batch_size=32):
        real = ImageFolder(self.dataset_dir / "real", transform=self.preprocess)
        self.class_to_idx = real.class_to_idx
        train_ids, test_ids = train_test_split(range(len(real)), test_size=test_size, train_size=train_size, random_state=rs, stratify=real.targets)
        train = Subset(real, train_ids)
        test = Subset(real, test_ids)

        if synthetic_data:
            synthetic = ImageFolder(self.dataset_dir / "synthetic", transform=self.preprocess)
            unknown = set(synthetic.classes) - set(real.classes)
            if unknown:
                raise ValueError(f"Synthetic classes missing from real data: {sorted(unknown)}")
            label_ids = [real.class_to_idx[name] for name in synthetic.classes]
            synthetic.target_transform = label_ids.__getitem__
            train = ConcatDataset([train, synthetic])

        return BatchLoader(train, batch_size=batch_size, shuffle=True), BatchLoader(test, batch_size=batch_size)
