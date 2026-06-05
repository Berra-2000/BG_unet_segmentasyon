from pathlib import Path
import shutil

"""
Prepare ISIC data folders for SAM2-UNet from fixed split files.

Input structure:
  data/imgs/ISIC_0000000.jpg
  data/masks/ISIC_0000000_segmentation.png
  splits/train.txt
  splits/val.txt
  splits/test.txt

Output structure:
  data_sam2unet/train/images/ISIC_0000000.jpg
  data_sam2unet/train/masks/ISIC_0000000.png
  data_sam2unet/val/images/ISIC_....jpg
  data_sam2unet/val/masks/ISIC_....png
  data_sam2unet/test/images/ISIC_....jpg
  data_sam2unet/test/masks/ISIC_....png

Important:
  Masks are renamed from ISIC_xxx_segmentation.png to ISIC_xxx.png.
  This makes SAM2-UNet train.py, test.py and eval.py match predictions and masks by name.
"""

SRC_IMG_DIR = Path("data/imgs")
SRC_MASK_DIR = Path("data/masks")
SPLIT_DIR = Path("splits")
OUT_ROOT = Path("data_sam2unet")

MASK_SUFFIX = "_segmentation"

def read_ids(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def prepare_split(split_name: str):
    ids = read_ids(SPLIT_DIR / f"{split_name}.txt")

    out_img_dir = OUT_ROOT / split_name / "images"
    out_mask_dir = OUT_ROOT / split_name / "masks"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_mask_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    missing = []

    for image_id in ids:
        img_path = SRC_IMG_DIR / f"{image_id}.jpg"
        mask_path = SRC_MASK_DIR / f"{image_id}{MASK_SUFFIX}.png"

        if not img_path.exists() or not mask_path.exists():
            missing.append(image_id)
            continue

        shutil.copy2(img_path, out_img_dir / f"{image_id}.jpg")
        shutil.copy2(mask_path, out_mask_dir / f"{image_id}.png")
        copied += 1

    print(f"{split_name}: copied={copied}, missing={len(missing)}")
    if missing:
        print("First missing IDs:", missing[:10])

def main():
    for split_name in ["train", "val", "test"]:
        prepare_split(split_name)

    print("\nDone.")
    print(f"Output root: {OUT_ROOT.resolve()}")

if __name__ == "__main__":
    main()
