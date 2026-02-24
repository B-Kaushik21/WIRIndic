import torch
from dataset import IndicCRNNDataset
from model_svtr import SVTR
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

# Load weights (assuming svtr_final.pth exists after training)
try:
    model.load_state_dict(torch.load("svtr_final.pth", map_location=device))
    print("Loaded svtr_final.pth")
except FileNotFoundError:
    print("svtr_final.pth not found. Please train the model first.")
    exit()

model.eval()

# Load test set (images without labels)
# Note: Ensure test/test_images.txt exists or update paths in config
test_img_txt = "test/test_images.txt"
try:
    test_ds = IndicCRNNDataset(test_img_txt)
except FileNotFoundError:
    print(f"{test_img_txt} not found.")
    exit()

print(f"\n🚀 Running Inference on {len(test_ds)} images...\n")

with open("test_predictions.txt", "w", encoding="utf-8") as f:
    with torch.no_grad():
        for i in range(len(test_ds)):
            img, path = test_ds[i]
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

            f.write(f"{path} {txt}\n")
            
            if (i+1) % 100 == 0:
                print(f"Processed {i+1}/{len(test_ds)} images")

print("\n✅ Inference complete. Results saved to test_predictions.txt")
