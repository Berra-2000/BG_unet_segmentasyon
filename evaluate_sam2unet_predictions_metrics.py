import argparse
from pathlib import Path
from PIL import Image
import torch


def pil_to_binary_tensor(path: Path, threshold=127):
    img = Image.open(path).convert("L")
    w, h = img.size
    data = torch.ByteTensor(torch.ByteStorage.from_buffer(img.tobytes())).view(h, w)
    return (data > threshold).bool()


def compute_metrics(pred, gt, eps=1e-7):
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

    return dice, iou, precision, recall, accuracy


def mean(x):
    return sum(x) / len(x) if x else 0.0


def main():
    parser = argparse.ArgumentParser(description="Evaluate SAM2-UNet prediction masks with Dice, IoU, Precision, Recall, Accuracy.")
    parser.add_argument("--pred_path", required=True, help="Folder containing predicted masks")
    parser.add_argument("--gt_path", required=True, help="Folder containing ground-truth masks")
    parser.add_argument("--out", default="test_metrics_sam2unet.txt")
    parser.add_argument("--threshold", type=int, default=127)
    args = parser.parse_args()

    pred_root = Path(args.pred_path)
    gt_root = Path(args.gt_path)

    gt_files = sorted([p for p in gt_root.iterdir() if p.suffix.lower() in [".png", ".jpg", ".jpeg"]])

    dices, ious, precisions, recalls, accuracies = [], [], [], [], []
    rows = []

    for gt_file in gt_files:
        pred_file = pred_root / gt_file.name
        if not pred_file.exists():
            print(f"WARNING: missing prediction for {gt_file.name}")
            continue

        pred = pil_to_binary_tensor(pred_file, threshold=args.threshold)
        gt = pil_to_binary_tensor(gt_file, threshold=args.threshold)

        if pred.shape != gt.shape:
            # Bu normalde olmamalı. SAM2-UNet test.py tahmini gt boyutuna büyütüyor.
            print(f"WARNING: size mismatch, skipped: {gt_file.name}, pred={tuple(pred.shape)}, gt={tuple(gt.shape)}")
            continue

        dice, iou, precision, recall, accuracy = compute_metrics(pred, gt)

        dices.append(dice)
        ious.append(iou)
        precisions.append(precision)
        recalls.append(recall)
        accuracies.append(accuracy)

        line = (
            f"{gt_file.stem}: "
            f"Dice={dice:.4f}, "
            f"IoU={iou:.4f}, "
            f"Precision={precision:.4f}, "
            f"Recall={recall:.4f}, "
            f"Accuracy={accuracy:.4f}"
        )
        print(line)
        rows.append(line)

    summary = [
        "",
        "===== TEST SUMMARY =====",
        f"Pred path: {args.pred_path}",
        f"GT path: {args.gt_path}",
        f"Evaluated images: {len(dices)}",
        f"Mean Dice:      {mean(dices):.6f}",
        f"Mean IoU:       {mean(ious):.6f}",
        f"Mean Precision: {mean(precisions):.6f}",
        f"Mean Recall:    {mean(recalls):.6f}",
        f"Mean Accuracy:  {mean(accuracies):.6f}",
    ]

    for line in summary:
        print(line)

    with open(args.out, "w", encoding="utf-8") as f:
        for line in rows:
            f.write(line + "\n")
        for line in summary:
            f.write(line + "\n")

    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
