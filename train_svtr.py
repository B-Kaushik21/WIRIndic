import torch
from torch.utils.data import DataLoader
from dataset import IndicCRNNDataset
from model_svtr import SVTR

from config import Config

# --------------------------------------------------
# Device
# --------------------------------------------------
device = Config.DEVICE
print("Using device:", device)

# --------------------------------------------------
# Load charlist
# --------------------------------------------------
chars = Config.load_chars()

char2idx = {c: i + 1 for i, c in enumerate(chars)}  # 0 = CTC blank
idx2char = {i + 1: c for i, c in enumerate(chars)}

num_classes = len(chars) + 1  # + blank

print("Number of characters:", len(chars))

# --------------------------------------------------
# Model
# --------------------------------------------------
model = SVTR(
    num_classes=num_classes,
    embed_dim=Config.EMBED_DIM,
    depth=Config.DEPTH,
    heads=Config.HEADS
).to(device)

# --------------------------------------------------
# Loss & Optimizer
# --------------------------------------------------
criterion = torch.nn.CTCLoss(
    blank=0,
    zero_infinity=True
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=Config.LEARNING_RATE,
    weight_decay=Config.WEIGHT_DECAY
)

# --------------------------------------------------
# Dataset & DataLoader
# --------------------------------------------------
train_ds = IndicCRNNDataset(
    Config.TRAIN_IMAGES_TXT,
    Config.TRAIN_LABELS_TXT
)

train_loader = DataLoader(
    train_ds,
    batch_size=Config.BATCH_SIZE,
    shuffle=True,
    num_workers=Config.NUM_WORKERS,
    pin_memory=(device == "cuda")
)


# --------------------------------------------------
# Label encoder
# --------------------------------------------------
def encode_labels(labels):
    targets = []
    lengths = []

    for text in labels:
        text = text.strip()
        encoded = [char2idx[c] for c in text]
        targets.extend(encoded)
        lengths.append(len(encoded))

    targets = torch.tensor(targets, dtype=torch.long)
    lengths = torch.tensor(lengths, dtype=torch.long)

    return targets, lengths

# --------------------------------------------------
# Training loop
# --------------------------------------------------
epochs = 40
def main():
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for i, (imgs, labels) in enumerate(train_loader):
            imgs = imgs.to(device)

            targets, target_lengths = encode_labels(labels)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            # Forward
            logits = model(imgs)               # (B, T, C)
            logits = logits.permute(1, 0, 2)   # (T, B, C)

            input_lengths = torch.full(
                size=(logits.size(1),),
                fill_value=logits.size(0),
                dtype=torch.long,
                device=device
            )

            # CTC loss
            loss = criterion(
                logits.log_softmax(2),
                targets,
                input_lengths,
                target_lengths
            )

            # Backprop
            optimizer.zero_grad()
            loss.backward()

            # 🔥 IMPORTANT: stabilize CTC training
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            total_loss += loss.item()

            if (i + 1) % 100 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{epochs}]  Loss: {avg_loss:.4f}")

        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.save(
                model.state_dict(),
                f"svtr_epoch_{epoch+1}.pth"
            )
if __name__ == "__main__":
    main()

# --------------------------------------------------
# Save final model
# --------------------------------------------------
torch.save(model.state_dict(), "svtr_final.pth")
print("Training complete. Model saved as svtr_final.pth")
