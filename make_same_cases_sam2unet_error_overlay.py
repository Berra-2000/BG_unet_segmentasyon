import argparse
from pathlib import Path
from PIL import Image, ImageDraw
import torch


def read_selected_ids(selected_file: Path):
    """
    U-Net selected_error_overlay_cases.txt dosyasından ID okur.

    Beklenen satır örnekleri:
      BEST: ISIC_0000029, Dice=0.9852, IoU=0.9708, panel=...
      MIDDLE: ISIC_0012345, Dice=0.8032, IoU=0.6709, panel=...
      WORST: ISIC_0011203, Dice=0.0184, IoU=0.0093, panel=...

    Çıktı:
      [("best", "ISIC_0000029"), ...]
    """
    selected = []

    with open(selected_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue

            group, rest = line.split(":", 1)
            group = group.strip().lower()

            image_id = rest.split(",")[0].strip()
            if image_id.startswith("ISIC_"):
                selected.append((group, image_id))

    return selected


def parse_metrics_file(metrics_file: Path):
    """
    SAM2-UNet test_metrics_sam2unet_best.txt dosyasından metrikleri okur.

    Beklenen satır:
      ISIC_0000029: Dice=0.9801, IoU=0.9610, Precision=..., Recall=..., Accuracy=...
    """
    metrics = {}

    with open(metrics_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line.startswith("ISIC_") or ":" not in line:
                continue

            image_id, rest = line.split(":", 1)
            vals = {}

            for part in rest.split(","):
                if "=" not in part:
                    continue
                k, v = part.strip().split("=")
                vals[k.strip().lower()] = float(v)

            metrics[image_id.strip()] = vals

    return metrics


def pil_to_binary_tensor(path: Path, threshold=127):
    img = Image.open(path).convert("L")
    w, h = img.size
    data = torch.ByteTensor(torch.ByteStorage.from_buffer(img.tobytes())).view(h, w)
    return (data > threshold).bool()


def overlay_gt(base_img: Image.Image, gt: torch.Tensor, alpha=110):
    base = base_img.convert("RGBA")
    w, h = base.size

    pixels = []
    for v in gt.reshape(-1).tolist():
        if v:
            pixels.append((0, 255, 0, alpha))
        else:
            pixels.append((0, 0, 0, 0))

    overlay = Image.new("RGBA", (w, h))
    overlay.putdata(pixels)
    return Image.alpha_composite(base, overlay).convert("RGB")


def overlay_prediction_errors(base_img: Image.Image, pred: torch.Tensor, gt: torch.Tensor, alpha=130):
    """
    Yeşil: TP, doğru lezyon tahmini
    Kırmızı: FP, model lezyon dedi ama gerçekte arka plan
    Mavi: FN, gerçek lezyon var ama model kaçırdı
    Şeffaf: TN, doğru arka plan
    """
    base = base_img.convert("RGBA")
    w, h = base.size

    pred = pred.bool()
    gt = gt.bool()

    if pred.shape != gt.shape:
        raise RuntimeError(f"Shape mismatch: pred={pred.shape}, gt={gt.shape}")

    pixels = []
    pred_flat = pred.reshape(-1).tolist()
    gt_flat = gt.reshape(-1).tolist()

    for p, g in zip(pred_flat, gt_flat):
        if p and g:
            pixels.append((0, 210, 0, alpha))       # TP
        elif p and not g:
            pixels.append((230, 0, 0, alpha))       # FP
        elif (not p) and g:
            pixels.append((0, 90, 255, alpha))      # FN
        else:
            pixels.append((0, 0, 0, 0))             # TN

    overlay = Image.new("RGBA", (w, h))
    overlay.putdata(pixels)
    return Image.alpha_composite(base, overlay).convert("RGB")


def draw_title(img: Image.Image, title: str, height=36):
    img = img.convert("RGB")
    w, h = img.size
    out = Image.new("RGB", (w, h + height), (255, 255, 255))
    out.paste(img, (0, height))
    draw = ImageDraw.Draw(out)
    draw.text((8, 10), title, fill=(0, 0, 0))
    return out


def make_three_panel(original, gt_overlay, pred_error_overlay, image_id, group, dice, iou, out_path, panel_size=(320, 320)):
    original = original.convert("RGB").resize(panel_size, resample=Image.BICUBIC)
    gt_overlay = gt_overlay.convert("RGB").resize(panel_size, resample=Image.BICUBIC)
    pred_error_overlay = pred_error_overlay.convert("RGB").resize(panel_size, resample=Image.BICUBIC)

    parts = [
        draw_title(original, "Original Image"),
        draw_title(gt_overlay, "Ground Truth Overlay"),
        draw_title(pred_error_overlay, "SAM2-UNet Prediction + Errors"),
    ]

    w, h = parts[0].size
    header_h = 58
    panel = Image.new("RGB", (w * 3, h + header_h), (255, 255, 255))
    draw = ImageDraw.Draw(panel)

    title = f"{group.upper()} - {image_id}"
    if dice is not None and iou is not None:
        title += f" | SAM2-UNet Dice={dice:.4f}, IoU={iou:.4f}"

    draw.text((8, 10), title, fill=(0, 0, 0))
    draw.text((8, 32), "GT: green | Prediction+Errors: green=TP, red=FP, blue=FN", fill=(0, 0, 0))

    for i, part in enumerate(parts):
        panel.paste(part, (i * w, header_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(out_path)


def main():
    parser = argparse.ArgumentParser(
        description="Create SAM2-UNet 3-panel error overlays using the same selected cases as U-Net."
    )
    parser.add_argument("--selected-file", required=True,
                        help="U-Net selected_error_overlay_cases.txt path")
    parser.add_argument("--metrics-file", required=True,
                        help="SAM2-UNet test_metrics_sam2unet_best.txt path")
    parser.add_argument("--img-dir", default="data_sam2unet/test/images")
    parser.add_argument("--gt-dir", default="data_sam2unet/test/masks")
    parser.add_argument("--pred-dir", default="predictions_sam2unet_test")
    parser.add_argument("--out-dir", default="report_figures_sam2unet_error_overlay")
    parser.add_argument("--panel-size", type=int, default=320)
    parser.add_argument("--threshold", type=int, default=127)
    args = parser.parse_args()

    selected = read_selected_ids(Path(args.selected_file))
    metrics = parse_metrics_file(Path(args.metrics_file))

    if not selected:
        raise RuntimeError(f"No selected IDs found in {args.selected_file}")

    img_dir = Path(args.img_dir)
    gt_dir = Path(args.gt_dir)
    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out_dir)

    (out_dir / "panels").mkdir(parents=True, exist_ok=True)
    (out_dir / "gt_overlays").mkdir(parents=True, exist_ok=True)
    (out_dir / "prediction_error_overlays").mkdir(parents=True, exist_ok=True)

    summary = []

    for group, image_id in selected:
        img_path = img_dir / f"{image_id}.jpg"
        gt_path = gt_dir / f"{image_id}.png"
        pred_path = pred_dir / f"{image_id}.png"

        if not img_path.exists():
            print(f"WARNING: missing image: {img_path}")
            continue
        if not gt_path.exists():
            print(f"WARNING: missing gt: {gt_path}")
            continue
        if not pred_path.exists():
            print(f"WARNING: missing prediction: {pred_path}")
            continue

        original = Image.open(img_path).convert("RGB")

        gt = pil_to_binary_tensor(gt_path, threshold=args.threshold)
        pred = pil_to_binary_tensor(pred_path, threshold=args.threshold)

        if gt.shape != pred.shape:
            print(f"WARNING: size mismatch, skipped {image_id}: gt={gt.shape}, pred={pred.shape}")
            continue

        gt_overlay = overlay_gt(original, gt)
        pred_error_overlay = overlay_prediction_errors(original, pred, gt)

        vals = metrics.get(image_id, {})
        dice = vals.get("dice", None)
        iou = vals.get("iou", None)

        gt_overlay_path = out_dir / "gt_overlays" / f"{group}_{image_id}_gt_overlay.png"
        pred_error_path = out_dir / "prediction_error_overlays" / f"{group}_{image_id}_prediction_errors.png"
        panel_path = out_dir / "panels" / f"{group}_{image_id}_sam2unet_three_panel_errors.png"

        gt_overlay.save(gt_overlay_path)
        pred_error_overlay.save(pred_error_path)

        make_three_panel(
            original=original,
            gt_overlay=gt_overlay,
            pred_error_overlay=pred_error_overlay,
            image_id=image_id,
            group=group,
            dice=dice,
            iou=iou,
            out_path=panel_path,
            panel_size=(args.panel_size, args.panel_size)
        )

        line = f"{group.upper()}: {image_id}, SAM2-UNet Dice={dice}, IoU={iou}, panel={panel_path}"
        print(line)
        summary.append(line)

    with open(out_dir / "selected_sam2unet_same_cases.txt", "w", encoding="utf-8") as f:
        for line in summary:
            f.write(line + "\n")

    print(f"\nSaved SAM2-UNet figures to: {out_dir}")


if __name__ == "__main__":
    main()
