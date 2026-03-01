import os
import torch
import rasterio
import numpy as np
import segmentation_models_pytorch as smp


# ======================
# 配置
# ======================
ROOT = "D:\\training\\whu_dataset\\data\\2012\\splited_images\\test"
MODEL_PATH = "checkpoints/best_unet_bce_dice_lovasz_boundary.pth"
SAVE_DIR = "pred_results"
THRESHOLD = 0.5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(SAVE_DIR, exist_ok=True)

# ======================
# 模型
# ======================
model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=1
).to(device)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# ======================
# 推理
# ======================
with torch.no_grad():
    for name in os.listdir(os.path.join(ROOT, "image")):
        img_path = os.path.join(ROOT, "image", name)

        with rasterio.open(img_path) as src:
            img = src.read([1, 2, 3]).astype(np.float32) / 255.0
            meta = src.meta.copy()

        img = torch.from_numpy(img).unsqueeze(0).to(device)
        pred = model(img)
        pred = torch.sigmoid(pred)[0, 0].cpu().numpy()

        mask = (pred > THRESHOLD).astype(np.uint8) * 255

        meta.update({
            "count": 1,
            "dtype": "uint8"
        })

        save_path = os.path.join(SAVE_DIR, name)
        with rasterio.open(save_path, "w", **meta) as dst:
            dst.write(mask, 1)

        print(f"Saved: {save_path}")