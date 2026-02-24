import torch
from dataset import IndicCRNNDataset
from model import CRNN
from utils import compute_wra, compute_1_minus_ned

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load charlist
chars = open("data/telugu_charlist.txt", encoding="utf-8").read().splitlines()
idx2char = {i+1: c for i, c in enumerate(chars)}

# Load model
model = CRNN(len(chars) + 1).to(device)
model.load_state_dict(torch.load("crnn.pth", map_location=device))
model.eval()

# Load validation set
val_ds = IndicCRNNDataset(
    "val/val_images.txt",
    "val/val_labels.txt"
)

preds, gts = [], []

print("\n🔍 Sample Telugu Predictions:\n")

with torch.no_grad():
    for i in range(len(val_ds)):
        img, gt = val_ds[i]
        img = img.unsqueeze(0).to(device)

        out = model(img)                 # (B, T, C)
        out = out.softmax(2).argmax(2)   # (B, T)
        out = out.squeeze(0)

        # CTC decoding
        prev = 0
        txt = ""
        for idx in out:
            idx = idx.item()
            if idx != 0 and idx != prev:
                txt += idx2char[idx]
            prev = idx

        preds.append(txt)
        gts.append(gt)

        # 🔥 Print first 10 samples
        if i < 10:
            print(f"GT  : {gt}")
            print(f"PRED: {txt}")
            print("-" * 30)

# Metrics
wra = compute_wra(preds, gts)
ned = compute_1_minus_ned(preds, gts)

print("\n📊 Evaluation Results (Telugu)")
print(f"WRA     : {wra:.4f}")
print(f"1−NED   : {ned:.4f}")
