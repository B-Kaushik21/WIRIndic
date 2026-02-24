import torch
from dataset import IndicCRNNDataset
from model_svtr_ms import SVTR_L

device = "cuda" if torch.cuda.is_available() else "cpu"

chars = open("data/telugu_charlist.txt", encoding="utf-8").read().splitlines()
PAD, SOS, EOS = 0, 1, 2
idx2char = {i+3: c for i, c in enumerate(chars)}

model = SVTR_L(len(chars)+3).to(device)
model.load_state_dict(torch.load("svtr_l.pth", map_location=device))
model.eval()

val_ds = IndicCRNNDataset("val/val_images.txt", "val/val_labels.txt")

with torch.no_grad():
    for i in range(10):
        img, gt = val_ds[i]
        img = img.unsqueeze(0).to(device)

        seq = torch.tensor([[SOS]], device=device)
        out_text = ""

        for _ in range(30):
            logits = model(img, seq)
            next_token = logits[:, -1].argmax(-1).item()
            if next_token == EOS:
                break
            out_text += idx2char.get(next_token, "")
            seq = torch.cat([seq, torch.tensor([[next_token]], device=device)], 1)

        print("GT  :", gt)
        print("PR  :", out_text)
        print("-"*30)
