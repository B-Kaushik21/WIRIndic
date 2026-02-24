import torch
from torch.utils.data import DataLoader
from dataset import IndicCRNNDataset
from model_svtr_ms import SVTR_L

device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------------------
# Vocabulary
# -----------------------------------------
chars = open("data/telugu_charlist.txt", encoding="utf-8").read().splitlines()
PAD, SOS, EOS = 0, 1, 2

char2idx = {c: i+3 for i, c in enumerate(chars)}
idx2char = {i+3: c for i, c in enumerate(chars)}

vocab_size = len(chars) + 3

# -----------------------------------------
# Model
# -----------------------------------------
model = SVTR_L(vocab_size).to(device)

criterion = torch.nn.CrossEntropyLoss(ignore_index=PAD)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

# -----------------------------------------
# Dataset
# -----------------------------------------
train_ds = IndicCRNNDataset(
    "train/train_images.txt",
    "train/train_labels.txt"
)

loader = DataLoader(
    train_ds,
    batch_size=16,
    shuffle=True,
    num_workers=0
)

# -----------------------------------------
# Encode labels
# -----------------------------------------
def encode(labels):
    inputs, targets = [], []
    max_len = max(len(l) for l in labels) + 2

    for l in labels:
        seq = [SOS] + [char2idx[c] for c in l] + [EOS]
        pad = [PAD] * (max_len - len(seq))
        inputs.append(seq[:-1] + pad)
        targets.append(seq[1:] + pad)

    return torch.tensor(inputs), torch.tensor(targets)

# -----------------------------------------
# Training loop
# -----------------------------------------
epochs = 30
for epoch in range(epochs):
    model.train()
    total_loss = 0

    for imgs, labels in loader:
        imgs = imgs.to(device)
        inp, tgt = encode(labels)
        inp, tgt = inp.to(device), tgt.to(device)

        out = model(imgs, inp)
        loss = criterion(out.view(-1, vocab_size), tgt.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{epochs}] Loss: {total_loss/len(loader):.4f}")

torch.save(model.state_dict(), "svtr_l.pth")
