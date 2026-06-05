import argparse
import logging
import os
import warnings

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF

from unet import UNet

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


def resize_bicubic(img, size):
    try:
        return img.resize(size, resample=Image.Resampling.BICUBIC)
    except AttributeError:
        return img.resize(size, resample=Image.BICUBIC)


def preprocess_pil_for_isic(full_img, size=(256, 256)):
    """
    NumPy kullanmadan PIL görüntüyü PyTorch tensörüne çevirir.
    Eğitimde görüntüler 256x256'e sabitlendiyse prediction tarafında da aynı boyut kullanılır.
    """
    img = full_img.convert("RGB")
    img = resize_bicubic(img, size)
    tensor = TF.pil_to_tensor(img).float() / 255.0
    return tensor


def predict_img(net, full_img, device, out_threshold=0.5, size=(256, 256)):
    net.eval()

    img = preprocess_pil_for_isic(full_img, size=size)
    img = img.unsqueeze(0).to(device=device, dtype=torch.float32)

    with torch.no_grad():
        output = net(img).cpu()

        output = F.interpolate(
            output,
            (full_img.size[1], full_img.size[0]),
            mode='bilinear',
            align_corners=False
        )

        if net.n_classes > 1:
            mask = output.argmax(dim=1)
        else:
            mask = torch.sigmoid(output) > out_threshold

    return mask[0].long()


def get_args():
    parser = argparse.ArgumentParser(description='Predict ISIC masks without NumPy conversion')
    parser.add_argument('--model', '-m', default='MODEL.pth', metavar='FILE',
                        help='Specify the file in which the model is stored')
    parser.add_argument('--input', '-i', metavar='INPUT', nargs='+',
                        help='Filenames of input images', required=True)
    parser.add_argument('--output', '-o', metavar='OUTPUT', nargs='+',
                        help='Filenames of output images')
    parser.add_argument('--mask-threshold', '-t', type=float, default=0.5,
                        help='Minimum probability value to consider a mask pixel white')
    parser.add_argument('--bilinear', action='store_true', default=False,
                        help='Use bilinear upsampling')
    parser.add_argument('--classes', '-c', type=int, default=2,
                        help='Number of classes')
    parser.add_argument('--size', type=int, default=256,
                        help='Input size used during training, default: 256')
    return parser.parse_args()


def get_output_filenames(args):
    def _generate_name(fn):
        base = os.path.splitext(os.path.basename(fn))[0]
        return f'{base}_OUT.png'
    return args.output or list(map(_generate_name, args.input))


def mask_to_pil_without_numpy(mask_tensor, mask_values):
    """
    NumPy ve torchvision.to_pil_image kullanmadan maske kaydeder.
    Çünkü mevcut ortamda PyTorch NumPy'ye tensor çeviremiyor.
    """
    mask_tensor = mask_tensor.detach().cpu().long()

    # ISIC checkpoint'inde mask_values çoğunlukla [0, 255].
    # Model çıktısı ise sınıf indeksi olarak 0 veya 1.
    if mask_values in ([0, 255], [0, 1]):
        out = (mask_tensor == 1).to(torch.uint8) * 255
    else:
        out = mask_tensor.to(torch.uint8)

    h, w = out.shape[-2], out.shape[-1]
    flat_pixels = out.reshape(-1).tolist()

    img = Image.new('L', (w, h))
    img.putdata(flat_pixels)
    return img


if __name__ == '__main__':
    args = get_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    in_files = args.input
    out_files = get_output_filenames(args)

    net = UNet(n_channels=3, n_classes=args.classes, bilinear=args.bilinear)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Loading model {args.model}')
    logging.info(f'Using device {device}')

    net.to(device=device)
    state_dict = torch.load(args.model, map_location=device)

    mask_values = state_dict.pop('mask_values', [0, 255])
    if 'depth' in state_dict:
        del state_dict['depth']

    net.load_state_dict(state_dict)
    logging.info('Model loaded!')

    for i, filename in enumerate(in_files):
        logging.info(f'Predicting image {filename} ...')
        img = Image.open(filename)

        mask = predict_img(
            net=net,
            full_img=img,
            out_threshold=args.mask_threshold,
            device=device,
            size=(args.size, args.size)
        )

        out_filename = out_files[i]
        result = mask_to_pil_without_numpy(mask, mask_values)
        result.save(out_filename)
        logging.info(f'Mask saved to {out_filename}')
