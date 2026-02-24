import torch
from dataset import IndicCRNNDataset
from model import CRNN

device = "cuda" if torch.cuda.is_available() else "cpu"

chars = open("data/telugu_charlist.txt", encoding="utf-8").read().splitlines()
idx2char = {i+1: c for i, c in enumerate(chars)}

model = CRNN(len(chars)+1).to(device)
model.load_state_dict(torch.load("crnn.pth"))
model.eval()

test_ds = IndicCRNNDataset("test/test_images.txt")

with open("test_predictions.txt", "w", encoding="utf-8") as f:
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
