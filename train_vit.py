import torch
from torch.utils.data import DataLoader
from dataset import IndicCRNNDataset
from model_vit import ViT_CTC

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load charlist
chars = open("data/telugu_charlist.txt", encoding="utf-8").read().splitlines()
char2idx = {c: i+1 for i, c in enumerate(chars)}
idx2char = {i+1: c for i, c in enumerate(chars)}

model = ViT_CTC(num_classes=len(chars)+1).to(device)
criterion = torch.nn.CTCLoss(blank=0, zero_infinity=True)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5,        # 🔥 lower LR
    weight_decay=1e-4
)

train_ds = IndicCRNNDataset("train/train_images.txt", "train/train_labels.txt")
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

def encode(labels):
    lengths = []
    targets = []

    for l in labels:
        l = l.strip()
        t = [char2idx[c] for c in l]
        targets.extend(t)
        lengths.append(len(t))

    return torch.tensor(targets), torch.tensor(lengths)

for epoch in range(30):
    model.train()
    total_loss = 0

    for imgs, labels in train_loader:
        imgs = imgs.to(device)
        targets, lengths = encode(labels)

        preds = model(imgs)
        preds = preds.permute(1,0,2)
        input_lengths = torch.full(
            size=(preds.size(1),),
            fill_value=preds.size(0),
            dtype=torch.long
        )

        loss = criterion(
            preds.log_softmax(2),
            targets,
            input_lengths,
            lengths
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "vit.pth")
#print("Charlist path check:", open("data/telugu_charlist.txt", encoding="utf-8").read().splitlines()[:30])
