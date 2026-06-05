from pathlib import Path
import random

img_dir = Path("data/imgs")
mask_dir = Path("data/masks")
split_dir = Path("splits")
split_dir.mkdir(exist_ok=True)

seed = 42
train_ratio = 0.85
val_ratio = 0.10
test_ratio = 0.05

ids = []

for img_path in sorted(img_dir.glob("*.jpg")):
    image_id = img_path.stem
    mask_path = mask_dir / f"{image_id}_segmentation.png"

    if mask_path.exists():
        ids.append(image_id)
    else:
        print(f"Maske bulunamadı, atlandı: {image_id}")

random.seed(seed)
random.shuffle(ids)

n_total = len(ids)
n_train = int(n_total * train_ratio)
n_val = int(n_total * val_ratio)

train_ids = ids[:n_train]
val_ids = ids[n_train:n_train + n_val]
test_ids = ids[n_train + n_val:]

def write_list(path, items):
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(item + "\n")

write_list(split_dir / "train.txt", train_ids)
write_list(split_dir / "val.txt", val_ids)
write_list(split_dir / "test.txt", test_ids)

print(f"Toplam maskeli görüntü: {n_total}")
print(f"Train: {len(train_ids)}")
print(f"Validation: {len(val_ids)}")
print(f"Test: {len(test_ids)}")
print("Split dosyaları oluşturuldu: splits/train.txt, splits/val.txt, splits/test.txt")