import os
import argparse
import random
import warnings
import numpy as np
import torch
import torch.optim as opt
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from dataset import FullDataset
from SAM2UNet import SAM2UNet

warnings.filterwarnings("ignore", category=UserWarning)

parser = argparse.ArgumentParser("SAM2-UNet ISIC Training with Validation")
parser.add_argument("--hiera_path", type=str, required=True, help="Path to sam2_hiera_large.pt")
parser.add_argument("--train_image_path", type=str, required=True)
parser.add_argument("--train_mask_path", type=str, required=True)
parser.add_argument("--val_image_path", type=str, required=True)
parser.add_argument("--val_mask_path", type=str, required=True)
parser.add_argument("--save_path", type=str, required=True)
parser.add_argument("--epoch", type=int, default=60)
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--batch_size", default=4, type=int)
parser.add_argument("--weight_decay", default=5e-4, type=float)
parser.add_argument("--num_workers", default=2, type=int)
parser.add_argument("--size", default=352, type=int)
args = parser.parse_args()


def seed_torch(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction="none")
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    return (wbce + wiou).mean()


@torch.no_grad()
def evaluate_dice(model, dataloader, device):
    model.eval()
    dice_scores = []

    for batch in dataloader:
        x = batch["image"].to(device)
        target = batch["label"].to(device)

        pred0, _, _ = model(x)
        pred0 = F.interpolate(pred0, size=target.shape[-2:], mode="bilinear", align_corners=False)
        pred = (torch.sigmoid(pred0) > 0.5).float()
        gt = (target > 0.5).float()

        inter = (pred * gt).sum(dim=(1, 2, 3))
        denom = pred.sum(dim=(1, 2, 3)) + gt.sum(dim=(1, 2, 3))
        dice = (2 * inter + 1e-7) / (denom + 1e-7)
        dice_scores.extend(dice.detach().cpu().tolist())

    model.train()
    return sum(dice_scores) / max(1, len(dice_scores))


def main(args):
    seed_torch(42)

    train_dataset = FullDataset(args.train_image_path, args.train_mask_path, args.size, mode="train")
    val_dataset = FullDataset(args.val_image_path, args.val_mask_path, args.size, mode="test")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("Train images:", len(train_dataset))
    print("Val images:", len(val_dataset))

    model = SAM2UNet(args.hiera_path)
    model.to(device)

    optimizer = opt.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, args.epoch, eta_min=1.0e-7)

    os.makedirs(args.save_path, exist_ok=True)

    best_dice = -1.0
    best_epoch = -1

    for epoch in range(1, args.epoch + 1):
        model.train()
        total_loss = 0.0

        for i, batch in enumerate(train_loader, start=1):
            x = batch["image"].to(device)
            target = batch["label"].to(device)

            optimizer.zero_grad(set_to_none=True)

            pred0, pred1, pred2 = model(x)

            loss0 = structure_loss(pred0, target)
            loss1 = structure_loss(pred1, target)
            loss2 = structure_loss(pred2, target)
            loss = loss0 + loss1 + loss2

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if i % 50 == 0 or i == 1:
                print(f"epoch:{epoch}-{i}: loss:{loss.item():.6f}")

        scheduler.step()

        avg_loss = total_loss / max(1, len(train_loader))
        val_dice = evaluate_dice(model, val_loader, device)

        print(f"Epoch {epoch}: avg_loss={avg_loss:.6f}, val_dice={val_dice:.6f}")

        if val_dice > best_dice:
            best_dice = val_dice
            best_epoch = epoch
            best_path = os.path.join(args.save_path, "SAM2-UNet-best.pth")
            torch.save(model.state_dict(), best_path)
            print(f"[Saving Best] epoch={best_epoch}, val_dice={best_dice:.6f}, path={best_path}")

        if epoch % 5 == 0 or epoch == args.epoch:
            ckpt_path = os.path.join(args.save_path, f"SAM2-UNet-{epoch}.pth")
            torch.save(model.state_dict(), ckpt_path)
            print("[Saving Snapshot:]", ckpt_path)

    print(f"Training finished. Best epoch={best_epoch}, best val dice={best_dice:.6f}")


if __name__ == "__main__":
    main(args)
