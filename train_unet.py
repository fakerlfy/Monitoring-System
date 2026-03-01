import os
import torch
from torch.utils.data import DataLoader, random_split
from torchmetrics.classification import BinaryJaccardIndex, BinaryF1Score
import segmentation_models_pytorch as smp

from boundary_loss import BoundaryLoss
from whu_dataset import WHUSegDataset

# ======================
# 1. 基本配置
# ======================
ROOT = "D:\\training\\whu_dataset\\data\\2012\\splited_images"
EPOCHS = 30
BATCH_SIZE = 4
LR = 1e-4
VAL_RATIO = 0.2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ======================
# 2. 数据集
# ======================
full_dataset = WHUSegDataset(ROOT, split="train")

val_size = int(len(full_dataset) * VAL_RATIO)
train_size = len(full_dataset) - val_size

train_dataset, val_dataset = random_split(
    full_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ======================
# 3. 模型
# ======================
model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=1
).to(device)

# ======================
# 4. Loss：BCE + Dice + Lovasz + Boundary
# ======================
bce_loss = torch.nn.BCEWithLogitsLoss()
dice_loss = smp.losses.DiceLoss(mode="binary")
lovasz_loss = smp.losses.LovaszLoss(mode="binary")
boundary_loss = BoundaryLoss()

def criterion(pred, mask):
    loss_bce = bce_loss(pred, mask)
    loss_dice = dice_loss(pred, mask)
    loss_lovasz = lovasz_loss(pred, mask)
    loss_boundary = boundary_loss(pred, mask)

    return (
        1.0 * loss_bce +
        1.0 * loss_dice +
        0.5 * loss_lovasz +
        0.2 * loss_boundary
    )

# ======================
# 5. 优化器
# ======================
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# ======================
# 6. 评估指标
# ======================
iou_metric  = BinaryJaccardIndex(threshold=0.5).to(device)
dice_metric = BinaryF1Score(threshold=0.5).to(device)

# ======================
# 7. 验证函数
# ======================
def validate(model, loader):
    model.eval()
    iou_metric.reset()
    dice_metric.reset()

    with torch.no_grad():
        for img, mask in loader:
            img = img.to(device)
            mask = mask.unsqueeze(1).float().to(device)

            logits = model(img)
            preds = torch.sigmoid(logits)

            iou_metric.update(preds, mask.int())
            dice_metric.update(preds, mask.int())

    return (
        iou_metric.compute().item(),
        dice_metric.compute().item()
    )

# ======================
# 8. 训练主循环
# ======================
best_dice = 0.0
os.makedirs("checkpoints", exist_ok=True)

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for img, mask in train_loader:
        img = img.to(device)
        mask = mask.unsqueeze(1).float().to(device)

        pred = model(img)
        loss = criterion(pred, mask)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    val_iou, val_dice = validate(model, val_loader)

    print(
        f"Epoch [{epoch+1:02d}/{EPOCHS}] | "
        f"Train Loss: {avg_loss:.4f} | "
        f"Val IoU: {val_iou:.4f} | "
        f"Val Dice: {val_dice:.4f}"
    )

    if val_dice > best_dice:
        best_dice = val_dice
        torch.save(
            model.state_dict(),
            "checkpoints/best_unet_bce_dice_lovasz_boundary.pth"
        )
        print(f"✔ Best model updated (Dice={best_dice:.4f})")

print("Training finished.")
