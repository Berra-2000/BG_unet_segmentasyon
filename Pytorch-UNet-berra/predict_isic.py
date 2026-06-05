import argparse
import logging
import os
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF

from unet import UNet
from utils.utils import plot_img_and_mask


def preprocess_pil_for_isic(full_img, size=(256, 256)):
    """
    NumPy kullanmadan PIL görüntüyü PyTorch tensörüne çevirir.
    Eğitimde görüntüleri 256x256'e sabitlediğimiz için burada da aynı boyuta indiriyoruz.
    """

    img = full_img.convert("RGB")
    img = img.resize(size, resample=Image.BICUBIC)

    tensor = TF.pil_to_tensor(img).float() / 255.0
    return tensor


def predict_img(
        net,
        full_img,
        device,
        out_threshold=0.5,
        size=(256, 256)
):
    net.eval()

    img = preprocess_pil_for_isic(full_img, size=size)
    img = img.unsqueeze(0)
    img = img.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        output = net(img).cpu()

        # Çıktıyı orijinal görüntü boyutuna büyütüyoruz.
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
    parser = argparse.ArgumentParser(description='Predict masks from input images')
    parser.add_argument('--model', '-m', default='MODEL.pth', metavar='FILE',
                        help='Specify the file in which the model is stored')
    parser.add_argument('--input', '-i', metavar='INPUT', nargs='+',
                        help='Filenames of input images', required=True)
    parser.add_argument('--output', '-o', metavar='OUTPUT', nargs='+',
                        help='Filenames of output images')
    parser.add_argument('--viz', '-v', action='store_true',
                        help='Visualize the images as they are processed')
    parser.add_argument('--no-save', '-n', action='store_true',
                        help='Do not save the output masks')
    parser.add_argument('--mask-threshold', '-t', type=float, default=0.5,
                        help='Minimum probability value to consider a mask pixel white')
    parser.add_argument('--bilinear', action='store_true', default=False,
                        help='Use bilinear upsampling')
    parser.add_argument('--classes', '-c', type=int, default=2,
                        help='Number of classes')

    return parser.parse_args()


def get_output_filenames(args):
    def _generate_name(fn):
        base = os.path.splitext(os.path.basename(fn))[0]
        return f'{base}_OUT.png'

    return args.output or list(map(_generate_name, args.input))


def mask_to_image(mask_tensor, mask_values):
    """
    NumPy kullanmadan maske kaydeder.
    ISIC için model çıktısı 0 ve 1 sınıf indeksidir.
    Checkpoint içindeki mask_values genelde [0, 255] olur.
    Bu yüzden 1 sınıfını 255 olarak kaydediyoruz.
    """

    mask_tensor = mask_tensor.cpu().long()

    if mask_values == [0, 255]:
        out = (mask_tensor == 1).to(torch.uint8) * 255
    elif mask_values == [0, 1]:
        out = (mask_tensor == 1).to(torch.uint8) * 255
    else:
        out = mask_tensor.to(torch.uint8)

    return TF.to_pil_image(out)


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
            size=(256, 256)
        )

        if not args.no_save:
            out_filename = out_files[i]
            result = mask_to_image(mask, mask_values)
            result.save(out_filename)
            logging.info(f'Mask saved to {out_filename}')

        if args.viz:
            logging.info(f'Visualizing results for image {filename}, close to continue...')
            plot_img_and_mask(img, mask.cpu())