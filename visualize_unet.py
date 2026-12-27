
from pathlib import Path
import csv

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn


# ==================================================
# CONFIGURATION
# ==================================================

SIZE = 256
DEVICE = torch.device("cpu")

MODEL_PATH = Path("outputs/unet_training/best_unet.pth")
TEST_CSV = Path("outputs/test_manifest.csv")

OUTPUT_DIR = Path("outputs/unet_visualizations")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# U-NET ARCHITECTURE
# Must match the training architecture
# ==================================================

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

        d4 = self.dec4(
            torch.cat([self.up4(b), e4], dim=1)
        )

        d3 = self.dec3(
            torch.cat([self.up3(d4), e3], dim=1)
        )

        d2 = self.dec2(
            torch.cat([self.up2(d3), e2], dim=1)
        )

        d1 = self.dec1(
            torch.cat([self.up1(d2), e1], dim=1)
        )

        return self.output(d1)


# ==================================================
# LOAD TRAINED MODEL
# ==================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

if not TEST_CSV.exists():
    raise FileNotFoundError(
        f"Test manifest not found: {TEST_CSV}"
    )

model = UNet().to(DEVICE)

state = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state)
model.eval()

print("\nU-Net model loaded successfully!")


# ==================================================
# METRIC CALCULATION
# ==================================================

def calculate_metrics(pred, target):

    intersection = np.logical_and(
        pred, target
    ).sum()

    union = np.logical_or(
        pred, target
    ).sum()

    dice = (
        2 * intersection + 1
    ) / (
        pred.sum() + target.sum() + 1
    )

    iou = (
        intersection + 1
    ) / (
        union + 1
    )

    return float(dice), float(iou)


# ==================================================
# VISUALIZATION PANEL
# ==================================================

def make_panel(image, mask, prediction):

    original_gray = (
        image * 255
    ).astype(np.uint8)

    original = Image.fromarray(
        original_gray
    ).convert("RGB")

    actual = Image.fromarray(
        (mask * 255).astype(np.uint8)
    ).convert("RGB")

    predicted = Image.fromarray(
        (prediction * 255).astype(np.uint8)
    ).convert("RGB")

    # Overlay on original experimental image
    overlay = np.stack(
        [original_gray] * 3,
        axis=-1
    ).astype(np.float32)

    # Correct prediction = Green
    tp = (mask == 1) & (prediction == 1)

    # Extra predicted pixels = Red
    fp = (mask == 0) & (prediction == 1)

    # Missed actual pixels = Blue
    fn = (mask == 1) & (prediction == 0)

    overlay[tp] = (
        0.5 * overlay[tp] +
        0.5 * np.array([0, 255, 0])
    )

    overlay[fp] = (
        0.5 * overlay[fp] +
        0.5 * np.array([255, 0, 0])
    )

    overlay[fn] = (
        0.5 * overlay[fn] +
        0.5 * np.array([0, 100, 255])
    )

    overlay = Image.fromarray(
        overlay.astype(np.uint8)
    )

    panels = [
        original,
        actual,
        predicted,
        overlay
    ]

    labels = [
        "Original Image",
        "Ground Truth",
        "U-Net Prediction",
        "Overlay TP/FP/FN"
    ]

    canvas = Image.new(
        "RGB",
        (SIZE * 4, SIZE + 35),
        (30, 30, 30)
    )

    draw = ImageDraw.Draw(canvas)

    for i, panel in enumerate(panels):

        canvas.paste(
            panel,
            (i * SIZE, 35)
        )

        draw.text(
            (i * SIZE + 8, 10),
            labels[i],
            fill="white"
        )

    return canvas


# ==================================================
# READ TEST DATASET
# ==================================================

with open(
    TEST_CSV,
    newline="",
    encoding="utf-8"
) as f:

    test_rows = list(csv.DictReader(f))

if not test_rows:
    raise ValueError(
        "Test dataset contains no images."
    )

required_columns = {
    "video_id",
    "image_path",
    "mask_path"
}

if not required_columns.issubset(test_rows[0].keys()):
    raise ValueError(
        "Test CSV is missing required columns."
    )


# ==================================================
# INITIALIZE RESULTS
# ==================================================

results = []
contact_images = []

# Overall metric counters
total_intersection = 0
total_predicted = 0
total_actual = 0

print("\n===================================")
print("       U-NET VISUALIZATION")
print("===================================")

print("Test images:", len(test_rows))


# ==================================================
# RUN PREDICTIONS
# ==================================================

with torch.no_grad():

    for index, row in enumerate(test_rows):

        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        # Load original image
        image_pil = Image.open(
            image_path
        ).convert("L")

        image_pil = image_pil.resize(
            (SIZE, SIZE),
            Image.Resampling.BILINEAR
        )

        image = np.asarray(
            image_pil,
            dtype=np.float32
        ) / 255.0

        # Load ground truth mask
        mask_pil = Image.open(
            mask_path
        ).convert("L")

        mask_pil = mask_pil.resize(
            (SIZE, SIZE),
            Image.Resampling.NEAREST
        )

        mask = (
            np.asarray(mask_pil) > 127
        ).astype(np.uint8)

        # Prepare input tensor
        tensor = torch.from_numpy(
            image
        ).unsqueeze(0).unsqueeze(0).to(DEVICE)

        # U-Net prediction
        logits = model(tensor)

        probability = torch.sigmoid(
            logits
        )[0, 0]

        prediction = (
            probability.cpu().numpy() > 0.5
        ).astype(np.uint8)

        # Individual metrics
        dice, iou = calculate_metrics(
            prediction,
            mask
        )

        # Accumulate global metrics
        intersection = np.logical_and(
            prediction, mask
        ).sum()

        total_intersection += int(intersection)
        total_predicted += int(prediction.sum())
        total_actual += int(mask.sum())

        # Generate visualization
        comparison = make_panel(
            image,
            mask,
            prediction
        )

        filename = (
            f"sample_{index + 1:03d}.png"
        )

        comparison.save(
            OUTPUT_DIR / filename
        )

        contact_images.append(comparison)

        results.append({
            "sample": filename,
            "video_id": row["video_id"],
            "dice": round(dice, 4),
            "iou": round(iou, 4)
        })

        print(
            f"{index + 1}/{len(test_rows)} "
            f"DICE: {dice:.4f} "
            f"IOU: {iou:.4f}"
        )


# ==================================================
# SAVE METRICS CSV
# ==================================================

metrics_path = (
    OUTPUT_DIR / "prediction_metrics.csv"
)

with open(
    metrics_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "sample",
            "video_id",
            "dice",
            "iou"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


# ==================================================
# GENERATE CONTACT SHEET
# ==================================================

thumb_width = 512

thumb_height = round(
    (SIZE + 35) * thumb_width / (SIZE * 4)
)

columns = 2

rows_count = (
    len(contact_images) + columns - 1
) // columns

contact_sheet = Image.new(
    "RGB",
    (
        columns * thumb_width,
        rows_count * thumb_height
    ),
    "black"
)

for i, img in enumerate(contact_images):

    img = img.resize(
        (thumb_width, thumb_height),
        Image.Resampling.LANCZOS
    )

    x = (i % columns) * thumb_width
    y = (i // columns) * thumb_height

    contact_sheet.paste(
        img,
        (x, y)
    )

contact_sheet.save(
    OUTPUT_DIR / "test_contact_sheet.jpg",
    quality=95
)


# ==================================================
# FINAL EVALUATION
# ==================================================

avg_dice = np.mean([
    r["dice"] for r in results
])

avg_iou = np.mean([
    r["iou"] for r in results
])

global_dice = (
    2 * total_intersection + 1
) / (
    total_predicted + total_actual + 1
)

global_iou = (
    total_intersection + 1
) / (
    total_predicted + total_actual -
    total_intersection + 1
)


# ==================================================
# FINAL SUMMARY
# ==================================================

print("\n===================================")
print("      VISUALIZATION COMPLETE")
print("===================================")

print("Images processed:", len(results))

print(
    "Average Dice:",
    round(float(avg_dice), 4)
)

print(
    "Average IoU:",
    round(float(avg_iou), 4)
)

print(
    "Global Dice:",
    round(float(global_dice), 4)
)

print(
    "Global IoU:",
    round(float(global_iou), 4)
)

print("\nOUTPUT FILES")
print("-----------------------------------")

print("Output folder:", OUTPUT_DIR)

print("Contact sheet: test_contact_sheet.jpg")

print("Metrics: prediction_metrics.csv")

print("Individual samples: sample_001.png onwards")

print("\n===================================")
