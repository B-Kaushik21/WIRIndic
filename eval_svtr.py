import torch
from dataset import IndicCRNNDataset
from model_svtr import SVTR
from utils import compute_wra, compute_1_minus_ned

from config import Config

device = Config.DEVICE

# Load charlist
chars = Config.load_chars()
idx2char = {i+1: c for i, c in enumerate(chars)}

# Load model
model = SVTR(
    len(chars) + 1,
    embed_dim=Config.EMBED_DIM,
    depth=Config.DEPTH,
    heads=Config.HEADS
).to(device)
model.load_state_dict(torch.load("svtr_final.pth", map_location=device))
model.eval()

# Load validation set
val_ds = IndicCRNNDataset(
    Config.VAL_IMAGES_TXT,
    Config.VAL_LABELS_TXT
)

preds, gts = [], []

print("\n🔍 Sample Telugu Predictions:\n")

with torch.no_grad():
    for i in range(len(val_ds)):
        img, gt = val_ds[i]
        img = img.unsqueeze(0).to(device)

        out = model(img)                 # (B, T, C)
        out = out.log_softmax(2).argmax(2)   # (B, T)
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
