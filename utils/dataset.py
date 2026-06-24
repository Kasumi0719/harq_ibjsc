"""
数据集加载: Cityscapes / KITTI
图像统一裁剪缩放到 128x256
"""
import os
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import glob


class ImageFolderDataset(Dataset):
    """通用图像文件夹数据集, 支持 Cityscapes 和 KITTI"""

    def __init__(self, image_dir, transform=None):
        self.images = sorted(glob.glob(os.path.join(image_dir, '**/*.png'), recursive=True) +
                             glob.glob(os.path.join(image_dir, '**/*.jpg'), recursive=True))
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img


def get_transforms(image_h=128, image_w=256):
    """中心裁剪 + 缩放到固定尺寸"""
    from torchvision import transforms
    return transforms.Compose([
        transforms.CenterCrop((image_h, image_w)),
        transforms.ToTensor(),
    ])


def get_dataloaders(dataset_name, data_root, batch_size, num_workers):
    if dataset_name == "cityscapes":
        train_dir = os.path.join(data_root, "train")
        test_dir = os.path.join(data_root, "val")
    elif dataset_name == "kitti":
        train_dir = os.path.join(data_root, "train")
        test_dir = os.path.join(data_root, "val")
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    transform = get_transforms()

    train_set = ImageFolderDataset(train_dir, transform=transform)
    test_set = ImageFolderDataset(test_dir, transform=transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return train_loader, test_loader
