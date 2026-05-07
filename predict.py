import os
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

from model import UNet

# ──────────────────────────────────────────────
# CONFIGURATIE
# ──────────────────────────────────────────────
MODEL_PATH  = "checkpoints/best_model.pth"
IMG_SIZE    = 256
THRESHOLD   = 0.5   # Prag pentru binarizarea mastii
# ──────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path):
    model = UNet(in_channels=1, out_channels=1).to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model


def preprocess(image_path, img_size=256):
    """Incarca si preproceseaza o imagine pentru inferenta."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Nu s-a putut citi: {image_path}")
    original = img.copy()
    img_resized = cv2.resize(img, (img_size, img_size))
    img_norm = img_resized.astype(np.float32) / 255.0
    tensor = torch.tensor(img_norm).unsqueeze(0).unsqueeze(0).to(DEVICE)  # (1,1,H,W)
    return tensor, original, img_resized


@torch.no_grad()
def predict(model, tensor, threshold=0.5):
    """Ruleaza modelul si returneaza masca binara (numpy, 0/255)."""
    logits = model(tensor)
    prob = torch.sigmoid(logits).squeeze().cpu().numpy()
    mask = (prob > threshold).astype(np.uint8) * 255
    return mask, prob


def overlay_mask(original_gray, mask_resized):
    """Suprapune masca rosie pe imaginea originala (pentru vizualizare)."""
    orig_color = cv2.cvtColor(original_gray, cv2.COLOR_GRAY2BGR)
    # Redimensioneaza masca la dimensiunea originala
    h, w = original_gray.shape
    mask_full = cv2.resize(mask_resized, (w, h), interpolation=cv2.INTER_NEAREST)
    # Zona rosie semitransparenta
    overlay = orig_color.copy()
    overlay[mask_full > 0] = [0, 0, 200]  # rosu
    result = cv2.addWeighted(orig_color, 0.6, overlay, 0.4, 0)
    return result


def analyze_image(image_path, model, save_dir=None):
    """
    Analizeaza o imagine si afiseaza/salveaza rezultatele.
    Returneaza: (are_tumora: bool, confidence: float, mask_path: str|None)
    """
    tensor, original, img_resized = preprocess(image_path, IMG_SIZE)
    mask, prob_map = predict(model, tensor, THRESHOLD)

    # Calculeaza procentul de pixeli tumoare
    tumor_pixels = (mask > 0).sum()
    total_pixels = mask.size
    tumor_ratio = tumor_pixels / total_pixels
    confidence = float(prob_map.max())  # probabilitatea maxima din imagine

    has_tumor = tumor_ratio > 0.001  # minim 0.1% pixeli = tumora prezenta

    # Redimensioneaza masca la originalul imaginii
    h, w = original.shape
    mask_full = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    overlay = overlay_mask(original, mask_full)

    # Afisare
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(original, cmap='gray')
    axes[0].set_title('Ecografie (Input)', fontsize=13)
    axes[0].axis('off')

    axes[1].imshow(mask_full, cmap='gray')
    axes[1].set_title('Masca Tumorii (Predictie)', fontsize=13)
    axes[1].axis('off')

    axes[2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    axes[2].set_title('Suprapunere', fontsize=13)
    axes[2].axis('off')

    status = "TUMORA DETECTATA" if has_tumor else "NEGATIV"
    color = "red" if has_tumor else "green"
    fig.suptitle(f"Rezultat: {status}  |  Confidenta: {confidence:.1%}  |  Acoperire: {tumor_ratio:.2%}",
                 fontsize=14, color=color, fontweight='bold')

    plt.tight_layout()

    mask_save_path = None
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(image_path))[0]
        fig_path = os.path.join(save_dir, f"{base}_rezultat.png")
        mask_path = os.path.join(save_dir, f"{base}_masca.png")
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        cv2.imwrite(mask_path, mask_full)
        print(f"Salvat: {fig_path}")
        print(f"Masca:  {mask_path}")
        mask_save_path = mask_path

    plt.show()

    print(f"\nRezultat: {status}")
    print(f"Confidenta (prob max): {confidence:.1%}")
    print(f"Acoperire tumora: {tumor_ratio:.2%} din imagine")

    return has_tumor, confidence, mask_save_path


# ──────────────────────────────────────────────
# Evaluare batch pe un folder intreg
# ──────────────────────────────────────────────
def evaluate_folder(images_dir, masks_dir, model, num_samples=10):
    """Evalueaza modelul pe un set de imagini si afiseaza metrici."""
    from losses import dice_coefficient, iou_score

    image_files = sorted([
        f for f in os.listdir(images_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])[:num_samples]

    dice_scores, iou_scores = [], []

    for img_name in image_files:
        img_path = os.path.join(images_dir, img_name)
        base = os.path.splitext(img_name)[0]

        mask_path = None
        for ext in ['.PNG', '.png']:
            c = os.path.join(masks_dir, base + ext)
            if os.path.exists(c):
                mask_path = c
                break

        if mask_path is None:
            continue

        tensor, _, _ = preprocess(img_path, IMG_SIZE)
        mask_pred, _ = predict(model, tensor, THRESHOLD)

        mask_true = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask_true = cv2.resize(mask_true, (IMG_SIZE, IMG_SIZE))
        mask_true = (mask_true > 127).astype(np.float32)

        pred_t = torch.tensor((mask_pred > 0).astype(np.float32)).unsqueeze(0)
        true_t = torch.tensor(mask_true).unsqueeze(0)

        dice_scores.append(dice_coefficient(pred_t, true_t))
        iou_scores.append(iou_score(pred_t, true_t))

    if dice_scores:
        print(f"\nEvaluare pe {len(dice_scores)} imagini:")
        print(f"  Dice mediu: {np.mean(dice_scores):.4f}")
        print(f"  IoU mediu:  {np.mean(iou_scores):.4f}")
    else:
        print("Nu s-au putut evalua imagini.")


# ──────────────────────────────────────────────
# DEMO — ruleaza direct
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if not os.path.exists(MODEL_PATH):
        print(f"EROARE: Modelul nu exista la {MODEL_PATH}")
        print("Ruleaza mai intai: python train.py")
        sys.exit(1)

    model = load_model(MODEL_PATH)
    print(f"Model incarcat din {MODEL_PATH}")

    # Mod 1: o singura imagine
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        analyze_image(img_path, model, save_dir="rezultate")

    # Mod 2: demo pe o imagine din dataset
    else:
        CALE_IMAGINI = r"C:\Users\QUASAR\PycharmProjects\proiectAI_seminar\MMOTU\OTU_2d\images"
        CALE_MASTI   = r"C:\Users\QUASAR\PycharmProjects\proiectAI_seminar\MMOTU\OTU_2d\annotations"

        imgs = sorted(os.listdir(CALE_IMAGINI))
        if imgs:
            test_img = os.path.join(CALE_IMAGINI, imgs[50])
            print(f"Imagine test: {test_img}")
            analyze_image(test_img, model, save_dir="rezultate")

            print("\n--- Evaluare rapida pe 20 imagini ---")
            evaluate_folder(CALE_IMAGINI, CALE_MASTI, model, num_samples=20)