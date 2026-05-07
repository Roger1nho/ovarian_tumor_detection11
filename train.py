import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import matplotlib
matplotlib.use('Agg')  # fara GUI, salveaza direct fisiere
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset import OvarianTumorDataset
from model import UNet, count_parameters
from losses import BCEDiceLoss, dice_coefficient, iou_score

# ──────────────────────────────────────────────
# CONFIGURATIE — modifica doar aceste linii
# ──────────────────────────────────────────────
CALE_IMAGINI = r"C:\Users\QUASAR\PycharmProjects\proiectAI_seminar\MMOTU\OTU_2d\images"
CALE_MASTI   = r"C:\Users\QUASAR\PycharmProjects\proiectAI_seminar\MMOTU\OTU_2d\annotations"

IMG_SIZE     = 256
BATCH_SIZE   = 8       # Micsoreaza la 4 daca ai RAM < 8GB
NUM_EPOCHS   = 30      # 30 epoci = ~15-20 min pe GPU, ~2h pe CPU
LR           = 1e-3
VAL_SPLIT    = 0.15    # 15% validare
SAVE_DIR     = "checkpoints"
PLOT_DIR     = "plots"
# ──────────────────────────────────────────────

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Dispozitiv: {DEVICE}")


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, total_dice = 0.0, 0.0
    for images, masks in tqdm(loader, desc="  Train", leave=False):
        images, masks = images.to(DEVICE), masks.to(DEVICE)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        with torch.no_grad():
            preds = torch.sigmoid(logits)
            total_dice += dice_coefficient(preds, masks)
    n = len(loader)
    return total_loss / n, total_dice / n


@torch.no_grad()
def val_epoch(model, loader, criterion):
    model.eval()
    total_loss, total_dice, total_iou = 0.0, 0.0, 0.0
    for images, masks in tqdm(loader, desc="  Val  ", leave=False):
        images, masks = images.to(DEVICE), masks.to(DEVICE)
        logits = model(images)
        loss = criterion(logits, masks)
        preds = torch.sigmoid(logits)
        total_loss += loss.item()
        total_dice += dice_coefficient(preds, masks)
        total_iou  += iou_score(preds, masks)
    n = len(loader)
    return total_loss / n, total_dice / n, total_iou / n


def save_plot(train_vals, val_vals, metric_name, filename):
    plt.figure(figsize=(8, 4))
    plt.plot(train_vals, label=f'Train {metric_name}', marker='o', markersize=3)
    plt.plot(val_vals,   label=f'Val {metric_name}',   marker='o', markersize=3)
    plt.xlabel('Epoca')
    plt.ylabel(metric_name)
    plt.title(f'{metric_name} pe epoci')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, filename), dpi=120)
    plt.close()
    print(f"  Grafic salvat: {PLOT_DIR}/{filename}")


def main():
    # Dataset cu augmentare pentru train
    full_dataset = OvarianTumorDataset(CALE_IMAGINI, CALE_MASTI, IMG_SIZE, augment=False)
    total = len(full_dataset)
    val_size = max(1, int(total * VAL_SPLIT))
    train_size = total - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size],
                                    generator=torch.Generator().manual_seed(42))

    # Recreeaza train cu augmentare activa
    train_ds_aug = OvarianTumorDataset(CALE_IMAGINI, CALE_MASTI, IMG_SIZE, augment=True)
    # Folosim doar indicii din split-ul de train
    from torch.utils.data import Subset
    train_ds_aug = Subset(train_ds_aug, train_ds.indices)

    train_loader = DataLoader(train_ds_aug, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=(DEVICE.type == 'cuda'))
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=(DEVICE.type == 'cuda'))

    print(f"Train: {len(train_ds_aug)} imagini | Val: {len(val_ds)} imagini")

    model = UNet(in_channels=1, out_channels=1).to(DEVICE)
    count_parameters(model)

    criterion = BCEDiceLoss(bce_weight=0.4, dice_weight=0.6)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                      factor=0.5, patience=5)

    best_val_dice = 0.0
    history = {'train_loss': [], 'val_loss': [], 'train_dice': [], 'val_dice': [], 'val_iou': []}

    print(f"\nIncepe antrenamentul pentru {NUM_EPOCHS} epoci...\n")

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"Epoca [{epoch}/{NUM_EPOCHS}]")
        tr_loss, tr_dice = train_epoch(model, train_loader, optimizer, criterion)
        vl_loss, vl_dice, vl_iou = val_epoch(model, val_loader, criterion)
        scheduler.step(vl_loss)

        history['train_loss'].append(tr_loss)
        history['val_loss'].append(vl_loss)
        history['train_dice'].append(tr_dice)
        history['val_dice'].append(vl_dice)
        history['val_iou'].append(vl_iou)

        print(f"  Loss:  train={tr_loss:.4f}  val={vl_loss:.4f}")
        print(f"  Dice:  train={tr_dice:.4f}  val={vl_dice:.4f}  IoU={vl_iou:.4f}")

        # Salveaza cel mai bun model
        if vl_dice > best_val_dice:
            best_val_dice = vl_dice
            path = os.path.join(SAVE_DIR, "best_model.pth")
            torch.save(model.state_dict(), path)
            print(f"  ✓ Model salvat (best Dice: {best_val_dice:.4f})")

        # Checkpoint la fiecare 10 epoci
        if epoch % 10 == 0:
            path = os.path.join(SAVE_DIR, f"epoch_{epoch}.pth")
            torch.save(model.state_dict(), path)

    # Salveaza grafice
    save_plot(history['train_loss'], history['val_loss'], 'Loss', 'loss.png')
    save_plot(history['train_dice'], history['val_dice'], 'Dice', 'dice.png')

    print(f"\nAntrenament finalizat! Best Val Dice: {best_val_dice:.4f}")
    print(f"Modelul cel mai bun: {SAVE_DIR}/best_model.pth")


if __name__ == "__main__":
    main()