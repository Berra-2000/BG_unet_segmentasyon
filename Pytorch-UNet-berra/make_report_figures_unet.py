import argparse
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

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


def binary_tensor_to_pil(mask: torch.Tensor, value=255) -> Image.Image:
    mask = mask.cpu().long()
    h, w = mask.shape
    flat = (mask.reshape(-1) * value).to(torch.uint8).tolist()
    img = Image.new("L", (w, h))
    img.putdata(flat)
    return img


def make_diff_map(pred: torch.Tensor, gt: torch.Tensor) -> Image.Image:
    """
    Renk kodları:
    Siyah: doğru arka plan
    Yeşil: doğru lezyon, TP
    Kırmızı: yanlış pozitif, FP
    Mavi: yanlış negatif, FN
    """
    pred = pred.bool().cpu()
    gt = gt.bool().cpu()
    h, w = pred.shape

    pixels = []
    pred_flat = pred.reshape(-1).tolist()
    gt_flat = gt.reshape(-1).tolist()

    for p, g in zip(pred_flat, gt_flat):
        if p and g:
            pixels.append((0, 180, 0))       # TP, green
        elif p and not g:
            pixels.append((220, 0, 0))       # FP, red
        elif (not p) and g:
            pixels.append((0, 80, 220))      # FN, blue
        else:
            pixels.append((0, 0, 0))         # TN, black

    img = Image.new("RGB", (w, h))
    img.putdata(pixels)
    return img


def predict_binary_mask(net, img_path: Path, device, input_size=(256, 256)) -> torch.Tensor:
    full_img = Image.open(img_path).convert("RGB")
    orig_w, orig_h = full_img.size

    img_tensor = pil_rgb_to_tensor(full_img, size=input_size)
    img_tensor = img_tensor.unsqueeze(0).to(device=device, dtype=torch.float32)

    net.eval()
    with torch.no_grad():
        output = net(img_tensor)
        output = F.interpolate(output, size=(orig_h, orig_w), mode="bilinear", align_corners=False)

        if net.n_classes > 1:
            pred = output.argmax(dim=1)[0]
        else:
            pred = (torch.sigmoid(output)[0, 0] > 0.5).long()

    return pred.cpu().long()


def parse_metrics_file(metrics_file: Path):
    """
    Beklenen satır örneği:
    ISIC_0014845: Dice=0.9302, IoU=0.8695, Precision=0.8705, Recall=0.9986, Accuracy=0.9776
    """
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


def choose_cases(items, n_best=4, n_worst=4, n_mid=2):
    sorted_items = sorted(items, key=lambda x: x[1]["dice"])
    worst = sorted_items[:n_worst]
    best = sorted_items[-n_best:][::-1]

    mid = []
    if n_mid > 0 and sorted_items:
        target = 0.80
        candidates = sorted(sorted_items, key=lambda x: abs(x[1]["dice"] - target))
        used = set([x[0] for x in worst + best])
        for c in candidates:
            if c[0] not in used:
                mid.append(c)
            if len(mid) >= n_mid:
                break

    return best, mid, worst


def draw_title(img: Image.Image, title: str, height=34) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    out = Image.new("RGB", (w, h + height), (255, 255, 255))
    out.paste(img, (0, height))
    draw = ImageDraw.Draw(out)
    draw.text((8, 8), title, fill=(0, 0, 0))
    return out


def make_panel(original: Image.Image, gt_img: Image.Image, pred_img: Image.Image, diff_img: Image.Image,
               image_id: str, dice: float, iou: float, out_path: Path, panel_size=(256, 256)):
    original = original.convert("RGB").resize(panel_size, resample=Image.BICUBIC)
    gt_img = gt_img.convert("L").resize(panel_size, resample=Image.NEAREST).convert("RGB")
    pred_img = pred_img.convert("L").resize(panel_size, resample=Image.NEAREST).convert("RGB")
    diff_img = diff_img.convert("RGB").resize(panel_size, resample=Image.NEAREST)

    imgs = [
        draw_title(original, "Original"),
        draw_title(gt_img, "Ground Truth"),
        draw_title(pred_img, "Prediction"),
        draw_title(diff_img, "Diff: TP green, FP red, FN blue")
    ]

    w, h = imgs[0].size
    header_h = 40
    panel = Image.new("RGB", (w * 4, h + header_h), (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    draw.text((8, 10), f"{image_id} | Dice={dice:.4f}, IoU={iou:.4f}", fill=(0, 0, 0))

    for i, im in enumerate(imgs):
        panel.paste(im, (i * w, header_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(out_path)


def main():
    parser = argparse.ArgumentParser(description="Create report figures for U-Net ISIC results.")
    parser.add_argument("--model", required=True, help="e.g. checkpoints/checkpoint_epoch56.pth")
    parser.add_argument("--metrics-file", required=True, help="e.g. test_metrics_unet_epoch56.txt")
    parser.add_argument("--img-dir", default="data/imgs")
    parser.add_argument("--mask-dir", default="data/masks")
    parser.add_argument("--mask-suffix", default="_segmentation")
    parser.add_argument("--out-dir", default="report_figures_unet")
    parser.add_argument("--classes", type=int, default=2)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--n-best", type=int, default=4)
    parser.add_argument("--n-worst", type=int, default=4)
    parser.add_argument("--n-mid", type=int, default=2)
    parser.add_argument("--bilinear", action="store_true", default=False)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    metrics_file = Path(args.metrics_file)
    items = parse_metrics_file(metrics_file)
    if not items:
        raise RuntimeError(f"No metric rows found in {metrics_file}")

    best, mid, worst = choose_cases(items, args.n_best, args.n_worst, args.n_mid)
    selected = [("best", x) for x in best] + [("middle", x) for x in mid] + [("worst", x) for x in worst]

    out_dir = Path(args.out_dir)
    (out_dir / "panels").mkdir(parents=True, exist_ok=True)
    (out_dir / "pred_masks").mkdir(parents=True, exist_ok=True)
    (out_dir / "diff_maps").mkdir(parents=True, exist_ok=True)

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

    img_dir = Path(args.img_dir)
    mask_dir = Path(args.mask_dir)
    input_size = (args.size, args.size)

    summary_lines = []
    for group, (image_id, vals) in selected:
        img_path = img_dir / f"{image_id}.jpg"
        mask_path = mask_dir / f"{image_id}{args.mask_suffix}.png"

        if not img_path.exists() or not mask_path.exists():
            logging.warning(f"Skipped missing files for {image_id}")
            continue

        original = Image.open(img_path).convert("RGB")
        gt_original = Image.open(mask_path).convert("L")

        pred = predict_binary_mask(net, img_path, device, input_size=input_size)
        gt = pil_mask_to_binary(gt_original, size=(pred.shape[1], pred.shape[0]))

        pred_img = binary_tensor_to_pil(pred)
        diff_img = make_diff_map(pred, gt)

        pred_path = out_dir / "pred_masks" / f"{group}_{image_id}_pred.png"
        diff_path = out_dir / "diff_maps" / f"{group}_{image_id}_diff.png"
        panel_path = out_dir / "panels" / f"{group}_{image_id}_panel.png"

        pred_img.save(pred_path)
        diff_img.save(diff_path)
        make_panel(
            original=original,
            gt_img=gt_original,
            pred_img=pred_img,
            diff_img=diff_img,
            image_id=f"{group.upper()} - {image_id}",
            dice=vals["dice"],
            iou=vals["iou"],
            out_path=panel_path
        )

        line = f"{group.upper()}: {image_id}, Dice={vals['dice']:.4f}, IoU={vals['iou']:.4f}, panel={panel_path}"
        print(line)
        summary_lines.append(line)

    with open(out_dir / "selected_cases.txt", "w", encoding="utf-8") as f:
        for line in summary_lines:
            f.write(line + "\n")

    logging.info(f"Saved report figures to: {out_dir}")


if __name__ == "__main__":
    main()
