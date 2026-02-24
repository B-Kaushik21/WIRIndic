# Central configuration for SVTR training
import torch

class Config:
    # Language specific
    LANGUAGE = "telugu"
    CHARLIST_PATH = f"data/{LANGUAGE}_charlist.txt"
    
    # Dataset
    TRAIN_IMAGES_TXT = "train/train_images.txt"
    TRAIN_LABELS_TXT = "train/train_labels.txt"
    VAL_IMAGES_TXT = "val/val_images.txt"
    VAL_LABELS_TXT = "val/val_labels.txt"
    TEST_IMAGES_TXT = "test/test_images.txt"
    
    # Training Hyperparameters
    BATCH_SIZE = 32
    LEARNING_RATE = 2e-5
    WEIGHT_DECAY = 1e-4
    EPOCHS = 40
    NUM_WORKERS = 0  # Set to 0 for Windows compatibility
    
    # Model Architecture
    IMG_H = 32
    IMG_W = 128
    EMBED_DIM = 256
    DEPTH = 6
    HEADS = 8
    
    # Device
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    @classmethod
    def load_chars(cls):
        with open(cls.CHARLIST_PATH, encoding="utf-8") as f:
            return f.read().splitlines()
