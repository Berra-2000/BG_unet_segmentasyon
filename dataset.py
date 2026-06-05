import os
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image


class FullDataset(Dataset):
    """
    Torchvision kullanmayan hızlı SAM2-UNet dataset sınıfı.

    Önceki no_torchvision sürümünden farkı:
      - list(img.getdata()) yerine img.tobytes() kullanır.
      - Bu nedenle görüntü/tensor dönüşümü çok daha hızlıdır.
    """

    def __init__(self, image_root, gt_root, size, mode):
        self.image_root = Path(image_root)
        self.gt_root = Path(gt_root)
        self.input_size = int(size)
        self.mode = mode

        self.images = sorted([
            p for p in self.image_root.iterdir()
            if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ])

        self.gts = sorted([
            p for p in self.gt_root.iterdir()
            if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
        ])

        if len(self.images) == 0:
            raise RuntimeError(f"No images found in {self.image_root}")
        if len(self.gts) == 0:
            raise RuntimeError(f"No masks found in {self.gt_root}")
        if len(self.images) != len(self.gts):
            raise RuntimeError(
                f"Image/mask count mismatch: {len(self.images)} images, {len(self.gts)} masks"
            )

        for img_path, mask_path in zip(self.images, self.gts):
            if img_path.stem != mask_path.stem:
                raise RuntimeError(
                    f"Image/mask name mismatch: {img_path.name} vs {mask_path.name}"
                )

        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __len__(self):
        return len(self.images)

    def rgb_loader(self, path):
        with open(path, "rb") as f:
            img = Image.open(f)
            return img.convert("RGB")

    def binary_loader(self, path):
        with open(path, "rb") as f:
            img = Image.open(f)
            return img.convert("L")

    def image_to_tensor_fast(self, img):
        """
        PIL RGB image -> torch float tensor, shape (3,H,W), range 0..1.
        NumPy ve torchvision kullanmaz.
        """
        w, h = img.size
        byte_storage = torch.ByteStorage.from_buffer(img.tobytes())
        tensor = torch.ByteTensor(byte_storage).view(h, w, 3)
        tensor = tensor.permute(2, 0, 1).contiguous().float() / 255.0
        return tensor

    def mask_to_tensor_fast(self, mask):
        """
        PIL L mask -> torch float tensor, shape (1,H,W), values 0/1.
        """
        w, h = mask.size
        byte_storage = torch.ByteStorage.from_buffer(mask.tobytes())
        tensor = torch.ByteTensor(byte_storage).view(h, w)
        tensor = (tensor > 127).float().unsqueeze(0)
        return tensor

    def normalize(self, image_tensor):
        return (image_tensor - self.mean) / self.std

    def __getitem__(self, idx):
        image = self.rgb_loader(self.images[idx])
        label = self.binary_loader(self.gts[idx])

        image = image.resize((self.input_size, self.input_size), resample=Image.BICUBIC)
        label = label.resize((self.input_size, self.input_size), resample=Image.NEAREST)

        if self.mode == "train":
            if random.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                label = label.transpose(Image.FLIP_LEFT_RIGHT)

            if random.random() < 0.5:
                image = image.transpose(Image.FLIP_TOP_BOTTOM)
                label = label.transpose(Image.FLIP_TOP_BOTTOM)

        image = self.image_to_tensor_fast(image)
        label = self.mask_to_tensor_fast(label)

        image = self.normalize(image)

        return {"image": image, "label": label}


class TestDataset:
    """
    Torchvision kullanmayan hızlı test dataset sınıfı.
    Orijinal test.py ile uyumlu olacak şekilde load_data() döndürür:
      image: (1,3,H,W) normalized tensor
      gt: PIL L mask
      name: image filename
    """

    def __init__(self, image_root, gt_root, size):
        self.image_root = Path(image_root)
        self.gt_root = Path(gt_root)
        self.input_size = int(size)

        self.images = sorted([
            p for p in self.image_root.iterdir()
            if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ])

        self.gts = sorted([
            p for p in self.gt_root.iterdir()
            if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
        ])

        if len(self.images) != len(self.gts):
            raise RuntimeError(
                f"Image/mask count mismatch: {len(self.images)} images, {len(self.gts)} masks"
            )

        for img_path, mask_path in zip(self.images, self.gts):
            if img_path.stem != mask_path.stem:
                raise RuntimeError(
                    f"Image/mask name mismatch: {img_path.name} vs {mask_path.name}"
                )

        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

        self.size = len(self.images)
        self.index = 0

    def rgb_loader(self, path):
        with open(path, "rb") as f:
            img = Image.open(f)
            return img.convert("RGB")

    def binary_loader(self, path):
        with open(path, "rb") as f:
            img = Image.open(f)
            return img.convert("L")

    def image_to_tensor_fast(self, img):
        w, h = img.size
        byte_storage = torch.ByteStorage.from_buffer(img.tobytes())
        tensor = torch.ByteTensor(byte_storage).view(h, w, 3)
        tensor = tensor.permute(2, 0, 1).contiguous().float() / 255.0
        return tensor

    def normalize(self, image_tensor):
        return (image_tensor - self.mean) / self.std

    def load_data(self):
        image_path = self.images[self.index]
        mask_path = self.gts[self.index]

        image = self.rgb_loader(image_path)
        image = image.resize((self.input_size, self.input_size), resample=Image.BICUBIC)
        image = self.image_to_tensor_fast(image)
        image = self.normalize(image).unsqueeze(0)

        gt = self.binary_loader(mask_path)
        name = image_path.name

        self.index += 1
        return image, gt, name
