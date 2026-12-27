
from pathlib import Path
import csv
import time

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ---------------- CONFIGURATION ----------------

SIZE = 256
BATCH_SIZE = 4
EPOCHS = 50
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

OUTPUT = Path("outputs/unet_training")
OUTPUT.mkdir(parents=True, exist_ok=True)


# ---------------- DATASET ----------------

class MeltPoolDataset(Dataset):

    def __init__(self, csv_file):
        with open(csv_file, newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        image = Image.open(row["image_path"]).convert("L")
        mask = Image.open(row["mask_path"]).convert("L")

        image = image.resize(
            (SIZE, SIZE), Image.Resampling.BILINEAR
        )

        mask = mask.resize(
            (SIZE, SIZE), Image.Resampling.NEAREST
        )

        image = np.asarray(image, dtype=np.float32) / 255.0
        mask = (np.asarray(mask) > 127).astype(np.float32)

        image = torch.from_numpy(image).unsqueeze(0)
        mask = torch.from_numpy(mask).unsqueeze(0)

        return image, mask


# ---------------- U-NET MODEL ----------------

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.pool = nn.MaxPool2d(2)

        self.enc1 = DoubleConv(1, 16)
        self.enc2 = DoubleConv(16, 32)
        self.enc3 = DoubleConv(32, 64)
        self.enc4 = DoubleConv(64, 128)

        self.bottleneck = DoubleConv(128, 256)

        self.up4 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec4 = DoubleConv(256, 128)

        self.up3 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec3 = DoubleConv(128, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.dec2 = DoubleConv(64, 32)

        self.up1 = nn.ConvTranspose2d(32, 16, 2, 2)
        self.dec1 = DoubleConv(32, 16)

        self.output = nn.Conv2d(16, 1, 1)

    def forward(self, x):

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.output(d1)


# ---------------- LOSS ----------------

def dice_loss(logits, targets):

    probabilities = torch.sigmoid(logits)

    smooth = 1.0

    intersection = (probabilities * targets).sum(
        dim=(1, 2, 3)
    )

    total = probabilities.sum(dim=(1, 2, 3)) + targets.sum(
        dim=(1, 2, 3)
    )

    dice = (2 * intersection + smooth) / (total + smooth)

    return 1 - dice.mean()


def calculate_dice(logits, targets):

    predictions = (torch.sigmoid(logits) > 0.5).float()

    intersection = (predictions * targets).sum()
    total = predictions.sum() + targets.sum()

    return ((2 * intersection + 1) / (total + 1)).item()


def calculate_iou(logits, targets):

    predictions = (torch.sigmoid(logits) > 0.5).float()

    intersection = (predictions * targets).sum()
    union = (
        predictions + targets - predictions * targets
    ).sum()

    return ((intersection + 1) / (union + 1)).item()


# ---------------- LOAD DATA ----------------

train_data = MeltPoolDataset("outputs/train_manifest.csv")
val_data = MeltPoolDataset("outputs/validation_manifest.csv")
test_data = MeltPoolDataset("outputs/test_manifest.csv")

if not len(train_data) or not len(val_data) or not len(test_data):
    raise ValueError("Training, validation or test dataset is empty.")

train_loader = DataLoader(
    train_data, batch_size=BATCH_SIZE,
    shuffle=True, num_workers=0
)

val_loader = DataLoader(
    val_data, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0
)

test_loader = DataLoader(
    test_data, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0
)


# ---------------- INITIALIZE MODEL ----------------

model = UNet().to(DEVICE)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(), lr=LEARNING_RATE
)

best_val_dice = -1.0

history = []


# ---------------- TRAINING ----------------

print("\n========== U-NET TRAINING ==========")
print("Device:", DEVICE)
print("Training samples:", len(train_data))
print("Validation samples:", len(val_data))
print("Test samples:", len(test_data))

for epoch in range(EPOCHS):

    start = time.time()

    model.train()
    train_loss = 0

    for images, masks in train_loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = (
            criterion(outputs, masks)
            + dice_loss(outputs, masks)
        )

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # Validation
    model.eval()

    val_loss = 0
    val_dice = 0

    with torch.no_grad():

        for images, masks in val_loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            outputs = model(images)

            loss = (
                criterion(outputs, masks)
                + dice_loss(outputs, masks)
            )

            val_loss += loss.item()
            val_dice += calculate_dice(outputs, masks)

    val_loss /= len(val_loader)
    val_dice /= len(val_loader)

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_dice": val_dice
    })

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Dice: {val_dice:.4f} "
        f"Time: {time.time()-start:.1f}s"
    )

    if val_dice > best_val_dice:

        best_val_dice = val_dice

        torch.save(
            model.state_dict(),
            OUTPUT / "best_unet.pth"
        )

        print("  Best model saved!")


# ---------------- SAVE TRAINING HISTORY ----------------

with open(OUTPUT / "training_history.csv", "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "epoch", "train_loss", "val_loss", "val_dice"
        ]
    )

    writer.writeheader()
    writer.writerows(history)


# ---------------- TEST EVALUATION ----------------

model.load_state_dict(
    torch.load(
        OUTPUT / "best_unet.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

test_dice = 0
test_iou = 0

with torch.no_grad():

    for images, masks in test_loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(images)

        test_dice += calculate_dice(outputs, masks)
        test_iou += calculate_iou(outputs, masks)

test_dice /= len(test_loader)
test_iou /= len(test_loader)

print("\n========== TRAINING COMPLETE ==========")
print("Best validation Dice:", round(best_val_dice, 4))
print("Test Dice:", round(test_dice, 4))
print("Test IoU:", round(test_iou, 4))
print("Model:", OUTPUT / "best_unet.pth")
print("History:", OUTPUT / "training_history.csv")
