import torch
from dataset import IndicCRNNDataset
from model import CRNN
from utils import compute_wra, compute_1_minus_ned

device = "cuda" if torch.cuda.is_available() else "cpu"

chars = open("data/telugu_charlist.txt", encoding="utf-8").read().splitlines()
idx2char = {i+1: c for i, c in enumerate(chars)}

model = CRNN(len(chars)+1).to(device)
model.load_state_dict(torch.load("crnn.pth"))
model.eval()

val_ds = IndicCRNNDataset("val/val_images.txt", "val/val_labels.txt")

preds, gts = [], []

with torch.no_grad():
    for img, gt in val_ds:
        img = img.unsqueeze(0).to(device)
        out = model(img)
        out = out.softmax(2).argmax(2).squeeze(0)

        prev = 0
        txt = ""
        for i in out:
            if i != prev and i != 0:
                txt += idx2char[i.item()]
            prev = i

        preds.append(txt)
        gts.append(gt)
        

print("WRA:", compute_wra(preds, gts))
print("1-NED:", compute_1_minus_ned(preds, gts))
