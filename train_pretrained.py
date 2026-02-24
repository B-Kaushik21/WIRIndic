import argparse
import torch
from torch.utils.data import DataLoader
from dataset import IndicCRNNDataset
from model_svtr import SVTRCTC
from config import Config


def parse_args():
    parser = argparse.ArgumentParser(description="Train pretrained backbone OCR model")
    parser.add_argument(
        "--backbone",
        default="vgg16",
        choices=["vgg16", "vgg19", "resnet18", "resnet34", "mobilenet_v2"],
        help="Backbone architecture",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_false",
        dest="pretrained",
        help="Do not use pretrained ImageNet weights",
    )
    parser.set_defaults(pretrained=True)
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Freeze backbone parameters",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=Config.EPOCHS,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=Config.BATCH_SIZE,
        help="Batch size",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=Config.LEARNING_RATE,
        help="Learning rate",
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
        "--save-path",
        default=None,
        help="Path to save the trained model",
    )
    return parser.parse_args()


def encode(labels, char2idx):
    lengths = []
    targets = []

    for l in labels:
        l = l.strip()
        t = [char2idx[c] for c in l]
        targets.extend(t)
        lengths.append(len(t))

    return torch.tensor(targets), torch.tensor(lengths)


def main():
    args = parse_args()
    device = Config.DEVICE

    chars = Config.load_chars()
    char2idx = {c: i + 1 for i, c in enumerate(chars)}

    model = SVTRCTC(
    num_classes=len(chars) + 1,
    in_chans=1,
    ).to(device)

    criterion = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    train_ds = IndicCRNNDataset(
        Config.TRAIN_IMAGES_TXT,
        Config.TRAIN_LABELS_TXT,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
    )

    epochs = args.epochs
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            targets, lengths = encode(labels, char2idx)

            preds = model(imgs)
            preds = preds.permute(1, 0, 2)
            input_lengths = torch.full(
                size=(preds.size(1),),
                fill_value=preds.size(0),
                dtype=torch.long,
            )

            loss = criterion(
                preds.log_softmax(2),
                targets,
                input_lengths,
                lengths,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1}, Loss: {total_loss:.4f}")

    save_path = args.save_path or f"pretrained_{args.backbone}.pth"
    torch.save(model.state_dict(), save_path)


if __name__ == "__main__":
    main()
