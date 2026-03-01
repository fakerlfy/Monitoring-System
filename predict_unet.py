import os
import torch
import rasterio
import numpy as np
import segmentation_models_pytorch as smp

from postprocess import postprocess_mask

# ======================
# 配置
# ======================
ROOT = "D:\\training\\whu_dataset\\data\\2012\\splited_images\\test"
MODEL_PATH = "checkpoints\\best_unet_bce_dice_lovasz_boundary.pth"
SAVE_DIR = "pred_results"

THRESHOLD = 0.6        # 🔥 推理阈值
MIN_AREA = 800         # 🔥 小建筑过滤
KERNEL_SIZE = 5        # 🔥 边界平滑

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(SAVE_DIR, exist_ok=True)

print("Using device:", device)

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
    img_dir = os.path.join(ROOT, "image")

    for name in os.listdir(img_dir):
        img_path = os.path.join(img_dir, name)

        with rasterio.open(img_path) as src:
            img = src.read([1, 2, 3]).astype(np.float32) / 255.0
            meta = src.meta.copy()

        # (3, H, W) -> (1, 3, H, W)
        img_tensor = torch.from_numpy(img).unsqueeze(0).to(device)

        # 模型预测
        logits = model(img_tensor)
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

        # ======================
        # 后处理（关键！）
        # ======================
        clean_mask = postprocess_mask(
            prob,
            threshold=THRESHOLD,
            min_area=MIN_AREA,
            kernel_size=KERNEL_SIZE
        )

        # ======================
        # 保存 GeoTIFF
        # ======================
        meta.update({
            "count": 1,
            "dtype": "uint8"
        })

        save_path = os.path.join(SAVE_DIR, name)

        with rasterio.open(save_path, "w", **meta) as dst:
            dst.write(clean_mask, 1)

        print(f"Saved: {save_path}")

print("Inference finished.")
