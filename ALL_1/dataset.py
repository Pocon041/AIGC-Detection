import os
import glob
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

from config import (IMG_SIZE, TRAIN_DIRS, GENIMAGE_TINY_DIR,
                    GENIMAGE_GENERATORS, CALIB_DIRS,
                    CHAMELEON_REAL, CHAMELEON_FAKE,
                    DDA_COCO_DIR, DDA_COCO_REAL, DDA_COCO_GENERATORS,
                    IMAGENET_MEAN, IMAGENET_STD)


def _collect_image_paths(dirs):
    paths = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for ext in ("*.jpg", "*.jpeg", "*.JPEG", "*.png", "*.PNG"):
            paths.extend(glob.glob(os.path.join(d, ext)))
    return paths


def collect_train_paths():
    paths = set()
    for p in _collect_image_paths(TRAIN_DIRS):
        paths.add(os.path.normpath(p))
    for gen in GENIMAGE_GENERATORS:
        nature_dir = os.path.join(GENIMAGE_TINY_DIR, gen, "train", "nature")
        for p in _collect_image_paths([nature_dir]):
            paths.add(os.path.normpath(p))
    return list(paths)


def collect_calib_paths():
    paths = set()
    for gen in GENIMAGE_GENERATORS:
        nature_dir = os.path.join(GENIMAGE_TINY_DIR, gen, "train", "nature")
        for p in _collect_image_paths([nature_dir]):
            paths.add(os.path.normpath(p))
    for p in _collect_image_paths(CALIB_DIRS):
        paths.add(os.path.normpath(p))
    return list(paths)


def collect_val_paths(generator):
    real_dir = os.path.join(GENIMAGE_TINY_DIR, generator, "val", "nature")
    fake_dir = os.path.join(GENIMAGE_TINY_DIR, generator, "val", "ai")
    real_paths = _collect_image_paths([real_dir])
    fake_paths = _collect_image_paths([fake_dir])
    return real_paths, fake_paths


def collect_chameleon_paths():
    real_paths = _collect_image_paths([CHAMELEON_REAL])
    fake_paths = _collect_image_paths([CHAMELEON_FAKE])
    return real_paths, fake_paths


def collect_dda_coco_paths(generator):
    real_paths = _collect_image_paths([DDA_COCO_REAL])
    fake_dir = os.path.join(DDA_COCO_DIR, generator, "val2017")
    if not os.path.isdir(fake_dir):
        fake_dir = os.path.join(DDA_COCO_DIR, generator)
    fake_paths = _collect_image_paths([fake_dir])
    return real_paths, fake_paths


class TrainDataset(Dataset):
    def __init__(self):
        self.paths = collect_train_paths()
        self.transform = T.Compose([
            T.RandomCrop(IMG_SIZE),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        print(f"训练集: {len(self.paths)} 张图像")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert("RGB")
        except Exception:
            return torch.zeros(3, IMG_SIZE, IMG_SIZE)
        w, h = img.size
        if w < IMG_SIZE or h < IMG_SIZE:
            scale = IMG_SIZE / min(w, h)
            img = img.resize((int(w * scale) + 1, int(h * scale) + 1),
                             Image.BICUBIC)
        return self.transform(img)


class EvalDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.transform = T.Compose([
            T.Resize(IMG_SIZE, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(IMG_SIZE),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))
        return self.transform(img)
