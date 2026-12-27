"""Fixed splits, normalization, masks and four-worker training input."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler, get_worker_info
from torchvision import transforms as T

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MEAN = (0.7631, 0.5381, 0.5614)
STD = (0.1366, 0.1543, 0.1692)
HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def data_path(path=None):
    if path is not None:
        return Path(path)
    for base in (HERE.parent, HERE, HERE.parent.parent):
        p = base / "assignment5-data" / "dermamnist_28.npz"
        if p.is_file():
            return p
    raise FileNotFoundError("Place assignment5-data next to assignment5 or pass --data /path/to/dermamnist_28.npz")


def read_split(path, split):
    with np.load(data_path(path), allow_pickle=False) as archive:
        x = archive[split + "_images"]
        y = archive[split + "_labels"].ravel().astype(np.int64)
    count = {"train": 7007, "val": 1003, "test": 2005}[split]
    assert x.shape == (count, 28, 28, 3) and y.shape == (count,)
    return x, y


def normalized(images, mean=MEAN, std=STD):
    x = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().float().div_(255)
    return T.functional.normalize(x, mean, std)


def mask_input(x, mode):
    # Zero in normalized space replaces hidden pixels with the training mean.
    if mode == "full":
        return x
    if mode == "border":
        result = x.clone()
        result[..., 4:24, 4:24] = 0
    elif mode == "center":
        result = torch.zeros_like(x)
        result[..., 4:24, 4:24] = x[..., 4:24, 4:24]
    else:
        raise ValueError(mode)
    return result


class Augmented(Dataset):
    def __init__(self, images, labels):
        self.images, self.labels = images, labels
        self.transform = T.Compose([
            T.RandomResizedCrop(28, scale=(0.7, 1.0), antialias=True),
            T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
            T.ColorJitter(0.1, 0.1, 0.1, 0.02), T.ToTensor(), T.Normalize(MEAN, STD)])
        self.previous = None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, key):
        i, seed = key
        if self.previous != seed:
            # torchvision draws all augmentation randomness from torch.
            torch.manual_seed(seed + get_worker_info().id)
            self.previous = seed
        return self.transform(Image.fromarray(self.images[i])), int(self.labels[i])


def next_seed():
    return int(torch.empty((), dtype=torch.int64).random_().item())


class EpochOrder(Sampler):
    """Match the two draws made by a fresh DataLoader and its RandomSampler.

    On Windows respawning 4 workers every epoch is expensive. Pass the epoch
    seed with the indices so persistent workers get the same RNG resets.
    """
    def __init__(self, size):
        self.indices = np.arange(size)

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        base = next_seed()
        generator = torch.Generator().manual_seed(next_seed())
        for j in torch.randperm(len(self), generator=generator).tolist():
            yield int(self.indices[j]), base


def training_loader(path):
    dataset = Augmented(*read_split(path, "train"))
    return DataLoader(dataset, batch_size=128, sampler=EpochOrder(len(dataset)),
                      pin_memory=True, drop_last=True, num_workers=4,
                      persistent_workers=True, generator=torch.Generator().manual_seed(0))
