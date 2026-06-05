import argparse
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from unet import UNet


def pil_rgb_to_tensor(img: Image.Image, size=(256, 256)) -> torch.Tensor:
    img = img.convert("RGB")
    img = img.resize(size, resample=Image.BICUBIC)
    w, h = img.size
    pixels = list(img.getdata())
    tensor = torch.tensor(pixels, dtype=torch.float32).view(h, w, 3)
    tensor = tensor.permute(2, 0, 1).contiguous() / 255.0
    return tensor


def pil_mask_to_binary(mask_img: Image.Image, size=None) -> torch.Tensor:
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


def overlay_single_mask(base_img: Image.Image, mask: torch.Tensor, color=(0, 255, 0), alpha=110) -> Image.Image:
    """
    Tek maskeyi mevcut görüntünün üzerine bindirir.
    """
    base = base_img.convert("RGBA")
    w, h = base.size

    mask = mask.cpu().long()
    if mask.shape[0] != h or mask.shape[1] != w:
        raise ValueError(f"Mask size {mask.shape} and image size {(h, w)} do not match.")

    r, g, b = color
    rgba_pixels = []
    for v in mask.reshape(-1).tolist():
        if v == 1:
            rgba_pixels.append((r, g, b, alpha))
        else:
            rgba_pixels.append((0, 0, 0, 0))

    overlay = Image.new("RGBA", (w, h))
    overlay.putdata(rgba_pixels)
    return Image.alpha_composite(base, overlay).convert("RGB")


def overlay_prediction_errors(base_img: Image.Image, pred: torch.Tensor, gt: torch.Tensor, alpha=130) -> Image.Image:
    """
    Tahmin sonucunu hata bilgisiyle birlikte mevcut görüntünün üzerine bindirir.

    Renkler:
    Yeşil: TP, doğru lezyon tahmini
    Kırmızı: FP, model lezyon dedi ama gerçekte arka plan
    Mavi: FN, gerçek lezyon var ama model kaçırdı
    Şeffaf: TN, doğru arka plan
    """
    base = base_img.convert("RGBA")
    w, h = base.size

    pred = pred.cpu().bool()
    gt = gt.cpu().bool()

    if pred.shape[0] != h or pred.shape[1] != w:
        raise ValueError(f"Pred size {pred.shape} and image size {(h, w)} do not match.")
    if gt.shape[0] != h or gt.shape[1] != w:
        raise ValueError(f"GT size {gt.shape} and image size {(h, w)} do not match.")

    rgba_pixels = []
    pred_flat = pred.reshape(-1).tolist()
    gt_flat = gt.reshape(-1).tolist()

    for p, g in zip(pred_flat, gt_flat):
        if p and g:
            rgba_pixels.append((0, 210, 0, alpha))       # TP, green
        elif p and not g:
            rgba_pixels.append((230, 0, 0, alpha))       # FP, red
        elif (not p) and g:
            rgba_pixels.append((0, 90, 255, alpha))      # FN, blue
        else:
            rgba_pixels.append((0, 0, 0, 0))             # TN, transparent

    overlay = Image.new("RGBA", (w, h))
    overlay.putdata(rgba_pixels)
    return Image.alpha_composite(base, overlay).convert("RGB")


def parse_metrics_file(metrics_file: Path):
    items = []
    with open(metrics_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("ISIC_"):
                continue
            try:
                image_id, rest = line.split(":", 1)
                parts = [p.strip() for p in rest.split(",")]
                vals = {}
                for p in parts:
                    k, v = p.split("=")
                    vals[k.strip().lower()] = float(v)
                items.append((image_id.strip(), vals))
            except Exception:
                continue
    return items


def choose_cases(items, n_best=4, n_mid=2, n_worst=4):
    sorted_items = sorted(items, key=lambda x: x[1]["dice"])
    worst = sorted_items[:n_worst]
    best = sorted_items[-n_best:][::-1]

    used = set([x[0] for x in best + worst])
    mid = []
    target = 0.80
    for item in sorted(sorted_items, key=lambda x: abs(x[1]["dice"] - target)):
        if item[0] not in used:
            mid.append(item)
        if len(mid) >= n_mid:
            break

    return [("best", x) for x in best] + [("middle", x) for x in mid] + [("worst", x) for x in worst]


def draw_title(img: Image.Image, title: str, height=36) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    out = Image.new("RGB", (w, h + height), (255, 255, 255))
    out.paste(img, (0, height))
    draw = ImageDraw.Draw(out)
    draw.text((8, 10), title, fill=(0, 0, 0))
    return out


def make_three_panel(original: Image.Image,
                     gt_overlay: Image.Image,
                     pred_error_overlay: Image.Image,
                     image_id: str,
                     dice: float,
                     iou: float,
                     out_path: Path,
                     panel_size=(320, 320)):
    original = original.convert("RGB").resize(panel_size, resample=Image.BICUBIC)
    gt_overlay = gt_overlay.convert("RGB").resize(panel_size, resample=Image.BICUBIC)
    pred_error_overlay = pred_error_overlay.convert("RGB").resize(panel_size, resample=Image.BICUBIC)

    parts = [
        draw_title(original, "Original Image"),
        draw_title(gt_overlay, "Ground Truth Overlay"),
        draw_title(pred_error_overlay, "Prediction + Errors"),
    ]

    w, h = parts[0].size
    header_h = 58
    panel = Image.new("RGB", (w * 3, h + header_h), (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    draw.text((8, 10), f"{image_id} | Dice={dice:.4f}, IoU={iou:.4f}", fill=(0, 0, 0))
    draw.text((8, 32), "GT: green | Prediction+Errors: green=TP, red=FP, blue=FN", fill=(0, 0, 0))

    for i, part in enumerate(parts):
        panel.paste(part, (i * w, header_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(out_path)


def read_ids_from_file(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="Create 3-panel figures: image, GT overlay, prediction with error overlay.")
    parser.add_argument("--model", required=True, help="e.g. checkpoints/checkpoint_epoch56.pth")
    parser.add_argument("--metrics-file", default=None, help="e.g. test_metrics_unet_epoch56.txt")
    parser.add_argument("--ids-file", default=None, help="Optional selected image ids file. One ID per line.")
    parser.add_argument("--img-dir", default="data/imgs")
    parser.add_argument("--mask-dir", default="data/masks")
    parser.add_argument("--mask-suffix", default="_segmentation")
    parser.add_argument("--out-dir", default="report_figures_unet_error_overlay")
    parser.add_argument("--classes", type=int, default=2)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--panel-size", type=int, default=320)
    parser.add_argument("--n-best", type=int, default=4)
    parser.add_argument("--n-mid", type=int, default=2)
    parser.add_argument("--n-worst", type=int, default=4)
    parser.add_argument("--bilinear", action="store_true", default=False)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.metrics_file is None and args.ids_file is None:
        raise ValueError("Either --metrics-file or --ids-file must be given.")

    if args.ids_file is not None:
        selected = []
        for image_id in read_ids_from_file(Path(args.ids_file)):
            selected.append(("selected", (image_id, {"dice": 0.0, "iou": 0.0})))
    else:
        items = parse_metrics_file(Path(args.metrics_file))
        selected = choose_cases(items, args.n_best, args.n_mid, args.n_worst)

    out_dir = Path(args.out_dir)
    (out_dir / "panels").mkdir(parents=True, exist_ok=True)
    (out_dir / "gt_overlays").mkdir(parents=True, exist_ok=True)
    (out_dir / "prediction_error_overlays").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    net = UNet(n_channels=3, n_classes=args.classes, bilinear=args.bilinear)
    net.to(device=device)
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
    input_size = (args.size, args.size)

    summary = []

    for group, (image_id, vals) in selected:
        img_path = img_dir / f"{image_id}.jpg"
        mask_path = mask_dir / f"{image_id}{args.mask_suffix}.png"

        if not img_path.exists() or not mask_path.exists():
            logging.warning(f"Skipped missing files for {image_id}")
            continue

        original = Image.open(img_path).convert("RGB")
        gt_original = Image.open(mask_path).convert("L")

        pred = predict_binary_mask(net, img_path, device, input_size=input_size)
        gt = pil_mask_to_binary(gt_original, size=(original.size[0], original.size[1]))

        gt_overlay = overlay_single_mask(original, gt, color=(0, 255, 0), alpha=110)
        pred_error_overlay = overlay_prediction_errors(original, pred, gt, alpha=130)

        gt_overlay_path = out_dir / "gt_overlays" / f"{group}_{image_id}_gt_overlay.png"
        pred_error_path = out_dir / "prediction_error_overlays" / f"{group}_{image_id}_prediction_errors.png"
        panel_path = out_dir / "panels" / f"{group}_{image_id}_three_panel_errors.png"

        gt_overlay.save(gt_overlay_path)
        pred_error_overlay.save(pred_error_path)

        make_three_panel(
            original=original,
            gt_overlay=gt_overlay,
            pred_error_overlay=pred_error_overlay,
            image_id=f"{group.upper()} - {image_id}",
            dice=vals.get("dice", 0.0),
            iou=vals.get("iou", 0.0),
            out_path=panel_path,
            panel_size=(args.panel_size, args.panel_size)
        )

        line = f"{group.upper()}: {image_id}, Dice={vals.get('dice', 0.0):.4f}, IoU={vals.get('iou', 0.0):.4f}, panel={panel_path}"
        print(line)
        summary.append(line)

    with open(out_dir / "selected_error_overlay_cases.txt", "w", encoding="utf-8") as f:
        for line in summary:
            f.write(line + "\n")

    logging.info(f"Saved figures to: {out_dir}")


if __name__ == "__main__":
    main()
