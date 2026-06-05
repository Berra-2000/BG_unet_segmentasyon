import argparse
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from unet import UNet


def pil_rgb_to_tensor(img: Image.Image, size=(256, 256)) -> torch.Tensor:
    """Convert PIL RGB image to tensor without NumPy or torchvision."""
    img = img.convert("RGB")
    try:
        resample = Image.Resampling.BICUBIC
    except AttributeError:
        resample = Image.BICUBIC
    img = img.resize(size, resample=resample)

    pixels = list(img.getdata())  # [(R,G,B), ...]
    data = torch.tensor(pixels, dtype=torch.float32) / 255.0  # (H*W, 3)
    data = data.view(size[1], size[0], 3).permute(2, 0, 1).contiguous()  # (3,H,W)
    return data


def predict_one(net, img: Image.Image, device, size=(256, 256)) -> torch.Tensor:
    net.eval()
    x = pil_rgb_to_tensor(img, size=size).unsqueeze(0).to(device=device, dtype=torch.float32)

    with torch.no_grad():
        out = net(x).cpu()
        out = F.interpolate(out, (img.size[1], img.size[0]), mode="bilinear", align_corners=False)
        if net.n_classes > 1:
            mask = out.argmax(dim=1)[0].long()
        else:
            mask = (torch.sigmoid(out)[0, 0] > 0.5).long()
    return mask


def tensor_mask_to_pil(mask: torch.Tensor, foreground_value=255) -> Image.Image:
    """Save binary mask without NumPy/torchvision."""
    mask = mask.cpu().long()
    h, w = mask.shape
    vals = [(foreground_value if v == 1 else 0) for v in mask.reshape(-1).tolist()]
    out = Image.new("L", (w, h))
    out.putdata(vals)
    return out


def gt_mask_to_tensor(mask_img: Image.Image) -> torch.Tensor:
    """Convert GT mask to 0/1 tensor without NumPy."""
    mask_img = mask_img.convert("L")
    w, h = mask_img.size
    vals = [1 if p > 127 else 0 for p in list(mask_img.getdata())]
    return torch.tensor(vals, dtype=torch.uint8).view(h, w)


def make_diff_map(pred: torch.Tensor, gt: torch.Tensor) -> Image.Image:
    """
    Difference map colors:
    black: true negative / correct background
    green: true positive / correct lesion
    red: false positive / predicted lesion but GT background
    blue: false negative / missed lesion
    """
    pred = pred.cpu().to(torch.uint8)
    gt = gt.cpu().to(torch.uint8)
    h, w = pred.shape

    pvals = pred.reshape(-1).tolist()
    gvals = gt.reshape(-1).tolist()

    colors = []
    for p, g in zip(pvals, gvals):
        if p == 1 and g == 1:
            colors.append((0, 180, 0))      # TP
        elif p == 0 and g == 0:
            colors.append((0, 0, 0))        # TN
        elif p == 1 and g == 0:
            colors.append((255, 0, 0))      # FP
        else:
            colors.append((0, 80, 255))     # FN

    out = Image.new("RGB", (w, h))
    out.putdata(colors)
    return out


def add_label(img: Image.Image, label: str, width=256, height=256) -> Image.Image:
    img = img.convert("RGB").resize((width, height))
    canvas = Image.new("RGB", (width, height + 26), (255, 255, 255))
    canvas.paste(img, (0, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), label, fill=(0, 0, 0))
    return canvas


def make_panel(original: Image.Image, gt_pil: Image.Image, pred_pil: Image.Image, diff_pil: Image.Image) -> Image.Image:
    panels = [
        add_label(original, "Original"),
        add_label(gt_pil, "Ground truth"),
        add_label(pred_pil, "Prediction"),
        add_label(diff_pil, "Diff: green TP, red FP, blue FN"),
    ]
    w = sum(p.width for p in panels)
    h = max(p.height for p in panels)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    x = 0
    for p in panels:
        canvas.paste(p, (x, 0))
        x += p.width
    return canvas


def find_images(input_dir: Path, count: int):
    exts = ["*.jpg", "*.jpeg", "*.png"]
    files = []
    for ext in exts:
        files.extend(sorted(input_dir.glob(ext)))
    return sorted(files)[:count]


def main():
    parser = argparse.ArgumentParser(description="Predict 10 ISIC images and generate difference maps.")
    parser.add_argument("--model", default="checkpoints/checkpoint_epoch40.pth")
    parser.add_argument("--input-dir", default="data/imgs")
    parser.add_argument("--mask-dir", default="data/masks")
    parser.add_argument("--output-dir", default="predictions_10")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--classes", type=int, default=2)
    parser.add_argument("--size", type=int, default=256, help="Training resize size. Use 256 if training used 256x256.")
    parser.add_argument("--bilinear", action="store_true", default=False)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    input_dir = Path(args.input_dir)
    mask_dir = Path(args.mask_dir)
    output_dir = Path(args.output_dir)
    pred_dir = output_dir / "pred_masks"
    diff_dir = output_dir / "diff_maps"
    panel_dir = output_dir / "panels"
    pred_dir.mkdir(parents=True, exist_ok=True)
    diff_dir.mkdir(parents=True, exist_ok=True)
    panel_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device {device}")

    net = UNet(n_channels=3, n_classes=args.classes, bilinear=args.bilinear)
    net.to(device=device)

    state_dict = torch.load(args.model, map_location=device)
    if "mask_values" in state_dict:
        del state_dict["mask_values"]
    if "depth" in state_dict:
        del state_dict["depth"]
    net.load_state_dict(state_dict)
    logging.info(f"Model loaded: {args.model}")

    image_files = find_images(input_dir, args.count)
    if not image_files:
        raise RuntimeError(f"No images found under {input_dir}")

    summary_lines = []

    for idx, img_path in enumerate(image_files, start=1):
        stem = img_path.stem
        gt_path = mask_dir / f"{stem}_segmentation.png"
        if not gt_path.exists():
            logging.warning(f"Skipping {img_path.name}: GT mask not found: {gt_path}")
            continue

        logging.info(f"[{idx}/{len(image_files)}] Predicting {img_path.name}")

        original = Image.open(img_path).convert("RGB")
        gt_pil = Image.open(gt_path).convert("L")

        pred = predict_one(net, original, device=device, size=(args.size, args.size))
        gt = gt_mask_to_tensor(gt_pil)

        pred_pil = tensor_mask_to_pil(pred)
        diff_pil = make_diff_map(pred, gt)
        panel_pil = make_panel(original, gt_pil, pred_pil, diff_pil)

        pred_out = pred_dir / f"{stem}_pred.png"
        diff_out = diff_dir / f"{stem}_diff.png"
        panel_out = panel_dir / f"{stem}_panel.png"

        pred_pil.save(pred_out)
        diff_pil.save(diff_out)
        panel_pil.save(panel_out)

        # Optional simple Dice for this image, computed with torch only
        gt_long = gt.long()
        inter = 2.0 * ((pred == 1) & (gt_long == 1)).sum().item()
        denom = (pred == 1).sum().item() + (gt_long == 1).sum().item()
        dice = (inter + 1e-6) / (denom + 1e-6)

        summary_lines.append(f"{stem}: Dice={dice:.4f}, pred={pred_out}, diff={diff_out}, panel={panel_out}")
        logging.info(f"Saved: {panel_out} | Dice={dice:.4f}")

    summary_path = output_dir / "summary.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")
    logging.info(f"Done. Summary saved to {summary_path}")
    logging.info(f"Open these images for visual comparison: {panel_dir}")


if __name__ == "__main__":
    main()
