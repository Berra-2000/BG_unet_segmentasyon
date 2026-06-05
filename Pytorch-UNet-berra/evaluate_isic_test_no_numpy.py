import argparse
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from unet import UNet


def pil_rgb_to_tensor(img: Image.Image, size=(256, 256)) -> torch.Tensor:
    img = img.convert("RGB")
    img = img.resize(size, resample=Image.BICUBIC)
    w, h = img.size
    pixels = list(img.getdata())
    tensor = torch.tensor(pixels, dtype=torch.float32).view(h, w, 3)
    tensor = tensor.permute(2, 0, 1).contiguous() / 255.0
    return tensor


def pil_mask_to_binary_tensor(mask_img: Image.Image, size=None) -> torch.Tensor:
    mask_img = mask_img.convert("L")
    if size is not None:
        mask_img = mask_img.resize(size, resample=Image.NEAREST)
    w, h = mask_img.size
    pixels = list(mask_img.getdata())
    tensor = torch.tensor(pixels, dtype=torch.uint8).view(h, w)
    return (tensor > 127).long()


def predict_binary_mask(net, img_path: Path, device, input_size=(256, 256)) -> torch.Tensor:
    full_img = Image.open(img_path).convert("RGB")
    orig_w, orig_h = full_img.size

    img_tensor = pil_rgb_to_tensor(full_img, size=input_size)
    img_tensor = img_tensor.unsqueeze(0).to(device=device, dtype=torch.float32)

    net.eval()
    with torch.no_grad():
        output = net(img_tensor)
        output = F.interpolate(
            output,
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False
        )

        if net.n_classes > 1:
            pred = output.argmax(dim=1)[0]
        else:
            pred = (torch.sigmoid(output)[0, 0] > 0.5).long()

    return pred.cpu().long()


def compute_binary_metrics(pred: torch.Tensor, gt: torch.Tensor, eps=1e-7):
    pred = pred.bool()
    gt = gt.bool()

    tp = torch.logical_and(pred, gt).sum().item()
    fp = torch.logical_and(pred, torch.logical_not(gt)).sum().item()
    fn = torch.logical_and(torch.logical_not(pred), gt).sum().item()
    tn = torch.logical_and(torch.logical_not(pred), torch.logical_not(gt)).sum().item()

    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    accuracy = (tp + tn + eps) / (tp + fp + fn + tn + eps)

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def read_ids(split_file: Path):
    with open(split_file, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def mean(values):
    return sum(values) / len(values) if values else 0.0


def main():
    parser = argparse.ArgumentParser(description="Evaluate U-Net on ISIC test split without NumPy.")
    parser.add_argument("--model", "-m", required=True, help="Checkpoint path, e.g. checkpoints/checkpoint_epoch56.pth")
    parser.add_argument("--split", default="splits/test.txt", help="Test split file")
    parser.add_argument("--img-dir", default="data/imgs", help="Image directory")
    parser.add_argument("--mask-dir", default="data/masks", help="Mask directory")
    parser.add_argument("--mask-suffix", default="_segmentation", help="Mask suffix")
    parser.add_argument("--classes", "-c", type=int, default=2, help="Number of output classes")
    parser.add_argument("--size", type=int, default=256, help="Model input size used in training")
    parser.add_argument("--bilinear", action="store_true", default=False)
    parser.add_argument("--out", default="test_metrics_unet.txt", help="Output summary file")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    net = UNet(n_channels=3, n_classes=args.classes, bilinear=args.bilinear)
    net.to(device=device)

    logging.info(f"Loading model: {args.model}")
    state_dict = torch.load(args.model, map_location=device)

    if "mask_values" in state_dict:
        del state_dict["mask_values"]
    if "depth" in state_dict:
        del state_dict["depth"]

    net.load_state_dict(state_dict)
    net.eval()
    logging.info("Model loaded.")

    img_dir = Path(args.img_dir)
    mask_dir = Path(args.mask_dir)
    split_file = Path(args.split)

    ids = read_ids(split_file)
    logging.info(f"Test image count: {len(ids)}")

    rows = []
    all_metrics = {
        "dice": [],
        "iou": [],
        "precision": [],
        "recall": [],
        "accuracy": [],
    }

    input_size = (args.size, args.size)

    for image_id in ids:
        img_path = img_dir / f"{image_id}.jpg"
        mask_path = mask_dir / f"{image_id}{args.mask_suffix}.png"

        if not img_path.exists():
            logging.warning(f"Image not found, skipped: {img_path}")
            continue
        if not mask_path.exists():
            logging.warning(f"Mask not found, skipped: {mask_path}")
            continue

        pred = predict_binary_mask(net, img_path, device, input_size=input_size)

        gt_img = Image.open(mask_path)
        gt = pil_mask_to_binary_tensor(gt_img, size=(pred.shape[1], pred.shape[0]))

        metrics = compute_binary_metrics(pred, gt)

        for k in all_metrics:
            all_metrics[k].append(metrics[k])

        line = (
            f"{image_id}: "
            f"Dice={metrics['dice']:.4f}, "
            f"IoU={metrics['iou']:.4f}, "
            f"Precision={metrics['precision']:.4f}, "
            f"Recall={metrics['recall']:.4f}, "
            f"Accuracy={metrics['accuracy']:.4f}"
        )
        print(line)
        rows.append(line)

    summary_lines = []
    summary_lines.append("")
    summary_lines.append("===== TEST SUMMARY =====")
    summary_lines.append(f"Model: {args.model}")
    summary_lines.append(f"Split: {args.split}")
    summary_lines.append(f"Evaluated images: {len(all_metrics['dice'])}")
    summary_lines.append(f"Mean Dice:      {mean(all_metrics['dice']):.6f}")
    summary_lines.append(f"Mean IoU:       {mean(all_metrics['iou']):.6f}")
    summary_lines.append(f"Mean Precision: {mean(all_metrics['precision']):.6f}")
    summary_lines.append(f"Mean Recall:    {mean(all_metrics['recall']):.6f}")
    summary_lines.append(f"Mean Accuracy:  {mean(all_metrics['accuracy']):.6f}")

    for line in summary_lines:
        print(line)

    out_path = Path(args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        for line in rows:
            f.write(line + "\n")
        for line in summary_lines:
            f.write(line + "\n")

    logging.info(f"Saved metrics to: {out_path}")


if __name__ == "__main__":
    main()
