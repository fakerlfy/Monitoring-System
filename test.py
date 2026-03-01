from whu_dataset import WHUSegDataset

ds = WHUSegDataset(
    "D:\\training\\whu_dataset\\data\\2012\\splited_images",
    split="train"
)

img, lbl = ds[0]

print(img.shape, img.dtype)
print(lbl.shape, lbl.dtype)
print(lbl.unique())
