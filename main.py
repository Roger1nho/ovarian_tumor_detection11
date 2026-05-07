import os
import cv2
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from torch.utils.data import Dataset


class OvarianTumorDataset(Dataset):
    def __init__(self, images_dir, masks_dir, img_size=256):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.img_size = img_size

        self.images = sorted(os.listdir(images_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        img_path = os.path.join(self.images_dir, img_name)

        nume_baza = os.path.splitext(img_name)[0]

        mask_name = nume_baza + ".PNG"
        mask_path = os.path.join(self.masks_dir, mask_name)

        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            raise ValueError(f"Nu am putut citi imaginea la {img_path} sau masca la {mask_path}")

        # Redimensionare
        image = cv2.resize(image, (self.img_size, self.img_size))
        mask = cv2.resize(mask, (self.img_size, self.img_size))

        # Normalizare (pixelii să aibă valori între 0 și 1 în loc de 0-255)
        image = image / 255.0

        # Orice pixel care nu este perfect negru (>0), fortam sa fie alb
        mask = np.where(mask > 0, 1.0, 0.0)
        # ------------------------------------

        # Adăugăm o dimensiune de "canal" pentru PyTorch
        image = np.expand_dims(image, axis=0)
        mask = np.expand_dims(mask, axis=0)

        return image, mask


CALE_IMAGINI = r"C:\Users\QUASAR\PycharmProjects\proiectAI_seminar\MMOTU\OTU_2d\images"
CALE_MASTI = r"C:\Users\QUASAR\PycharmProjects\proiectAI_seminar\MMOTU\OTU_2d\annotations"

# Inițializăm dataset-ul
dataset = OvarianTumorDataset(images_dir=CALE_IMAGINI, masks_dir=CALE_MASTI, img_size=256)

# Luăm o imagine de test
imagine_test, masca_test = dataset[8]

# Eliminăm prima dimensiune doar pentru afișarea cu matplotlib
imagine_afisare = imagine_test.squeeze()
masca_afisare = masca_test.squeeze()

# Plotarea
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].imshow(imagine_afisare, cmap='gray')
axes[0].set_title('Ecografie Ovariană (Input)')
axes[0].axis('off')

axes[1].imshow(masca_afisare, cmap='gray')
axes[1].set_title('Masca Tumorii (Ground Truth)')
axes[1].axis('off')

plt.tight_layout()
plt.show()