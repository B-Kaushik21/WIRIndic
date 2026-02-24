import argparse
import torch
from dataset import IndicCRNNDataset
from model_pretrained import PretrainedCTC
from config import Config


def parse_args():
    parser = argparse.ArgumentParser(description="Inference with pretrained backbone OCR model")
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
    parser.add_argument(
        "--output",
        default="test_predictions_pretrained.txt",
        help="Output predictions file",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = Config.DEVICE

    chars = Config.load_chars()
    idx2char = {i + 1: c for i, c in enumerate(chars)}

    model = PretrainedCTC(
        num_classes=len(chars) + 1,
        backbone_name=args.backbone,
        pretrained=False,
        freeze_backbone=False,
        img_h=args.img_h,
        img_w=args.img_w,
        in_chans=1,
        keep_width=args.keep_width,
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    test_ds = IndicCRNNDataset(Config.TEST_IMAGES_TXT)
    with open(args.output, "w", encoding="utf-8") as f:
        for img, path in test_ds:
            img = img.unsqueeze(0).to(device)
            out = model(img)
            out = out.softmax(2).argmax(2).squeeze(0)

            prev = 0
            txt = ""
            for i in out:
                if i != prev and i != 0:
                    txt += idx2char[i.item()]
                prev = i

            f.write(f"{path} {txt}\n")


if __name__ == "__main__":
    main()
