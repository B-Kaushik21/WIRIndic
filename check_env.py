from config import Config
import torch
from dataset import IndicCRNNDataset
from torch.utils.data import DataLoader

def check_env():
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    
    print("\nChecking Dataset Loading...")
    try:
        train_ds = IndicCRNNDataset(Config.TRAIN_IMAGES_TXT, Config.TRAIN_LABELS_TXT)
        print(f"Total training images: {len(train_ds)}")
        
        train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
        imgs, labels = next(iter(train_loader))
        print(f"Batch images shape: {imgs.shape}")
        print(f"Sample labels: {labels}")
        print("Dataset loading test PASSED.")
    except Exception as e:
        print(f"Dataset loading test FAILED: {e}")

if __name__ == "__main__":
    check_env()
