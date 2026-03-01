import os
import torch
import rasterio
import numpy as np
from torchmetrics.classification import BinaryJaccardIndex, BinaryF1Score
import segmentation_models_pytorch as smp

ROOT = "D:\\training\\whu_dataset\\data\\2012\\splited_images\\test"
MODEL_PATH = "checkpoints/best_unet_dice.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=1
).to(device)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

iou_metric  = BinaryJaccardIndex(threshold=0.5).to(device)
dice_metric = BinaryF1Score(threshold=0.5).to(device)

with torch.no_grad():
    for name in os.listdir(os.path.join(ROOT, "image")):
        img_path  = os.path.join(ROOT, "image", name)
        mask_path = os.path.join(ROOT, "label", name)

        with rasterio.open(img_path) as src:
            img = src.read([1, 2, 3]).astype(np.float32) / 255.0

        with rasterio.open(mask_path) as src:
            gt = src.read(1)
            gt = (gt > 0).astype(np.uint8)

        img = torch.from_numpy(img).unsqueeze(0).to(device)
        pred = torch.sigmoid(model(img))

        iou_metric.update(pred, torch.from_numpy(gt).unsqueeze(0).unsqueeze(0).to(device))
        dice_metric.update(pred, torch.from_numpy(gt).unsqueeze(0).unsqueeze(0).to(device))

print("Test IoU :", iou_metric.compute().item())
print("Test Dice:", dice_metric.compute().item())
