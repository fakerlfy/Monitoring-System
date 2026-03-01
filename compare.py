import os
import rasterio
import numpy as np
import matplotlib.pyplot as plt

# ======================
# 配置
# ======================
IMG_DIR  = "D:\\training\\whu_dataset\\data\\2012\\splited_images\\test\\image"
GT_DIR   = "D:\\training\\whu_dataset\\data\\2012\\splited_images\\test\\label"
PRED_DIR = "D:\\training\\whu_scripts\\pred_results"  # 你的预测结果目录

SAVE_DIR = "vis_results"
os.makedirs(SAVE_DIR, exist_ok=True)

# 随便选一张（也可以指定名字）
name = os.listdir(IMG_DIR)[0]
print("Visualizing:", name)

# ======================
# 读取原图
# ======================
with rasterio.open(os.path.join(IMG_DIR, name)) as src:
    img = src.read([1, 2, 3]).transpose(1, 2, 0)
    img = img.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-6)

# ======================
# 读取 GT
# ======================
with rasterio.open(os.path.join(GT_DIR, name)) as src:
    gt = src.read(1)

gt = (gt > 0).astype(np.uint8)

# ======================
# 读取预测结果
# ======================
with rasterio.open(os.path.join(PRED_DIR, name)) as src:
    pred = src.read(1)

pred = (pred > 0).astype(np.uint8)

# ======================
# 可视化
# ======================
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(img)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(gt, cmap="gray")
plt.title("Ground Truth")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(pred, cmap="gray")
plt.title("Prediction")
plt.axis("off")

plt.tight_layout()
save_path = os.path.join(SAVE_DIR, name.replace(".tif", ".png"))
plt.savefig(save_path, dpi=200)
plt.show()

print("Saved visualization to:", save_path)
