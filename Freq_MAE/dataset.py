import os
import glob
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

from config import (IMG_SIZE, TRAIN_DIRS, GENIMAGE_TINY_DIR,
                    GENIMAGE_GENERATORS, CALIB_DIRS)


def _collect_image_paths(dirs):
    paths = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for ext in ("*.jpg", "*.jpeg", "*.JPEG", "*.png", "*.PNG"):
            paths.extend(glob.glob(os.path.join(d, ext)))
    return paths


def collect_train_paths():
    """
    汇总所有训练集真实图路径：
      - Flickr2K_HR
      - DIV2K_train_HR
      - GenImage-Tiny 所有生成器的 train/nature/
    路径去重后返回。
    """
    paths = set()
    for p in _collect_image_paths(TRAIN_DIRS):
        paths.add(os.path.normpath(p))
    for gen in GENIMAGE_GENERATORS:
        nature_dir = os.path.join(GENIMAGE_TINY_DIR, gen, "train", "nature")
        for p in _collect_image_paths([nature_dir]):
            paths.add(os.path.normpath(p))
    return list(paths)


def collect_calib_paths():
    """
    校准集：GenImage 各生成器 train/nature + COCO + DIV2K。
    """
    paths = set()
    # GenImage 各生成器 train/nature
    for gen in GENIMAGE_GENERATORS:
        nature_dir = os.path.join(GENIMAGE_TINY_DIR, gen, "train", "nature")
        for p in _collect_image_paths([nature_dir]):
            paths.add(os.path.normpath(p))
    # COCO + DIV2K
    for p in _collect_image_paths(CALIB_DIRS):
        paths.add(os.path.normpath(p))
    return list(paths)


def collect_val_paths(generator):
    """返回 (real_paths, fake_paths)，来自 GenImage-Tiny val 集"""
    real_dir = os.path.join(GENIMAGE_TINY_DIR, generator, "val", "nature")
    fake_dir = os.path.join(GENIMAGE_TINY_DIR, generator, "val", "ai")
    real_paths = _collect_image_paths([real_dir])
    fake_paths = _collect_image_paths([fake_dir])
    return real_paths, fake_paths


class TrainDataset(Dataset):
    """
    训练集：真实图像，随机裁剪 + 水平翻转。
    对短边小于 IMG_SIZE 的图像先 Resize。
    """
    def __init__(self):
        self.paths = collect_train_paths()
        self.transform = T.Compose([
            T.RandomCrop(IMG_SIZE),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize([0.5] * 3, [0.5] * 3),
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
    """
    评估/校准集：确定性预处理，Resize 短边到 IMG_SIZE 后 CenterCrop。
    """
    def __init__(self, paths):
        self.paths = paths
        self.transform = T.Compose([
            T.Resize(IMG_SIZE, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(IMG_SIZE),
            T.ToTensor(),
            T.Normalize([0.5] * 3, [0.5] * 3),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))
        return self.transform(img)
