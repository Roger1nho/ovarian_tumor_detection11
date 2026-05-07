import os
import cv2
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class OvarianTumorDataset(Dataset):
    def __init__(self, images_dir, masks_dir, img_size=256, augment=False):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.img_size = img_size
        self.images = sorted([
            f for f in os.listdir(images_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ])

        if augment:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
                A.GaussNoise(var_limit=(10, 50), p=0.3),
                A.Normalize(mean=0.0, std=1.0),
                ToTensorV2(),
            ])
        else:
            self.transform = A.Compose([
                A.Normalize(mean=0.0, std=1.0),
                ToTensorV2(),
            ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.images_dir, img_name)
        base = os.path.splitext(img_name)[0]

        # Cauta masca cu extensii posibile
        mask_path = None
        for ext in ['.PNG', '.png', '.jpg', '.JPG']:
            candidate = os.path.join(self.masks_dir, base + ext)
            if os.path.exists(candidate):
                mask_path = candidate
                break

        if mask_path is None:
            raise FileNotFoundError(f"Masca nu a fost gasita pentru: {img_name}")

        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            raise ValueError(f"Nu s-a putut citi: {img_path} sau {mask_path}")

        image = cv2.resize(image, (self.img_size, self.img_size))
        mask = cv2.resize(mask, (self.img_size, self.img_size))

        # Binarizam masca
        mask = (mask > 127).astype(np.float32)

        # Albumentations asteapta HxW sau HxWxC
        augmented = self.transform(image=image, mask=mask)
        image_t = augmented['image'].float()   # shape: (1, H, W) dupa ToTensorV2
        mask_t = augmented['mask'].unsqueeze(0).float()  # (1, H, W)

        return image_t, mask_t