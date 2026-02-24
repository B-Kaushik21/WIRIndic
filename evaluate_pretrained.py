import argparse
import torch
from dataset import IndicCRNNDataset
from model_svtr import SVTRCTC
from utils import compute_wra, compute_1_minus_ned
from config import Config


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate pretrained backbone OCR model")
    parser.add_argument(
        "--backbone",
        default="vgg16",
        choices=["vgg16", "vgg19", "resnet18", "resnet34", "mobilenet_v2"],
        help="Backbone architecture",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--img-h",
        type=int,
        default=Config.IMG_H,
        help="Input image height",
    )
    parser.add_argument(
        "--img-w",
        type=int,
        default=Config.IMG_W,
        help="Input image width",
    )
    parser.add_argument(
        "--no-keep-width",
        action="store_false",
        dest="keep_width",
        help="Do not reduce width downsampling for VGG/ResNet",
    )
    parser.set_defaults(keep_width=True)
    return parser.parse_args()


def main():
    args = parse_args()
    device = Config.DEVICE

    chars = Config.load_chars()
    idx2char = {i + 1: c for i, c in enumerate(chars)}

    model = SVTRCTC(
    num_classes=len(chars) + 1,
    in_chans=1,
).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    val_ds = IndicCRNNDataset(
        Config.VAL_IMAGES_TXT,
        Config.VAL_LABELS_TXT,
    )

    preds, gts = [], []

    print("\nSample Telugu Predictions:\n")

    with torch.no_grad():
        for i in range(len(val_ds)):
            img, gt = val_ds[i]
            img = img.unsqueeze(0).to(device)

            out = model(img)                 # (B, T, C)
            out = out.log_softmax(2).argmax(2)   # (B, T)
            out = out.squeeze(0)

            prev = 0
            txt = ""
            for idx in out:
                idx = idx.item()
                if idx != 0 and idx != prev:
                    txt += idx2char[idx]
                prev = idx

            preds.append(txt)
            gts.append(gt)

            if i < 10:
                print(f"GT  : {gt}")
                print(f"PRED: {txt}")
                print("-" * 30)

    wra = compute_wra(preds, gts)
    ned = compute_1_minus_ned(preds, gts)

    print("\nEvaluation Results (Telugu)")
    print(f"WRA     : {wra:.4f}")
    print(f"1-NED   : {ned:.4f}")


if __name__ == "__main__":
    main()
