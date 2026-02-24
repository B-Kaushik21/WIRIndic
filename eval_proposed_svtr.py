import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import IndicCRNNDataset
from model_proposed_svtr import ProposedSVTR, ProposedSVTRLite
from utils import compute_wra, compute_1_minus_ned
from config import Config

# ==============================================================================
# EVALUATION SCRIPT FOR PROPOSED SVTR ARCHITECTURE
# ==============================================================================

device = Config.DEVICE
print("\n" + "="*80)
print("📊 EVALUATING PROPOSED SVTR ARCHITECTURE")
print("="*80 + "\n")

# Load charlist
chars = Config.load_chars()
idx2char = {i + 1: c for i, c in enumerate(chars)}
idx2char[0] = ''  # blank

num_classes = len(chars) + 1

print(f"📚 Configuration:")
print(f"  Num characters: {len(chars)}")
print(f"  Num classes (with blank): {num_classes}")

# ==============================================================================
# LOAD MODEL
# ==============================================================================
USE_LITE_MODEL = False

if USE_LITE_MODEL:
    print(f"\n🔧 Loading ProposedSVTRLite")
    model = ProposedSVTRLite(
        num_classes=num_classes,
        embed_dim=192,
        num_heads=6,
        depth=4,
        decoder_type='ctc'
    ).to(device)
    checkpoint = "proposed_svtr_best.pth"
else:
    print(f"\n🔧 Loading ProposedSVTR (Full)")
    model = ProposedSVTR(
        num_classes=num_classes,
        stem_dim=64,
        embed_dim=256,
        num_heads=8,
        depth=6,
        decoder_type='ctc'
    ).to(device)
    checkpoint = "proposed_svtr_best.pth"

# Load checkpoint
try:
    state_dict = torch.load(checkpoint, map_location=device)
    
    # Handle loading best checkpoint (which includes metadata)
    if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
        model.load_state_dict(state_dict['model_state_dict'])
        print(f"  ✅ Loaded checkpoint: {checkpoint}")
        if 'val_loss' in state_dict:
            print(f"  Best validation loss: {state_dict['val_loss']:.4f}")
    else:
        model.load_state_dict(state_dict)
        print(f"  ✅ Loaded checkpoint: {checkpoint}")
except FileNotFoundError:
    print(f"  ⚠️  Checkpoint not found: {checkpoint}")
    print(f"  Trying alternative: proposed_svtr_final.pth")
    try:
        model.load_state_dict(torch.load("proposed_svtr_final.pth", map_location=device))
        print(f"  ✅ Loaded checkpoint: proposed_svtr_final.pth")
    except FileNotFoundError:
        print(f"  ⚠️  No checkpoint found. Using randomly initialized model.")

model.eval()

# ==============================================================================
# LOAD DATASETS
# ==============================================================================
def evaluate_dataset(split_name, img_txt, label_txt=None, max_samples=None):
    """Evaluate model on a dataset"""
    print(f"\n{'='*80}")
    print(f"📈 EVALUATION ON {split_name.upper()}")
    print(f"{'='*80}\n")
    
    ds = IndicCRNNDataset(img_txt, label_txt)
    if max_samples:
        ds.img_paths = ds.img_paths[:max_samples]
        if ds.labels:
            ds.labels = ds.labels[:max_samples]
    
    loader = DataLoader(
        ds,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=(device == "cuda")
    )
    
    preds = []
    gts = []
    confidences = []
    
    print(f"📊 Processing {len(ds)} samples...\n")
    
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(loader):
            imgs, labels = batch_data
            imgs = imgs.to(device)
            
            # Forward pass
            logits = model(imgs)  # (B, T, num_classes)
            
            # CTC decoding - greedy approach
            log_probs = F.log_softmax(logits, dim=2)  # (B, T, num_classes)
            pred_indices = log_probs.argmax(dim=2)    # (B, T)
            
            # Get confidence scores
            max_probs = F.softmax(logits, dim=2).max(dim=2)[0]  # (B, T)
            
            # Decode predictions
            for i in range(pred_indices.shape[0]):
                # CTC collapse - remove consecutive duplicates and blanks
                pred_seq = pred_indices[i].cpu().numpy()
                conf_seq = max_probs[i].cpu().numpy()
                
                pred_text = ""
                prev_idx = -1
                seq_confidences = []
                
                for idx, conf in zip(pred_seq, conf_seq):
                    if idx != 0 and idx != prev_idx:  # Not blank and not duplicate
                        pred_text += idx2char.get(int(idx), '?')
                        seq_confidences.append(float(conf))
                    prev_idx = int(idx)
                
                preds.append(pred_text)
                
                # Get ground truth
                if label_txt:
                    gts.append(labels[i].strip())
                else:
                    gts.append("")
                
                # Average confidence
                avg_conf = sum(seq_confidences) / len(seq_confidences) if seq_confidences else 0.0
                confidences.append(avg_conf)
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed {min((batch_idx + 1) * Config.BATCH_SIZE, len(ds))}/{len(ds)} samples")
    
    # ==============================================================================
    # PRINT SAMPLE PREDICTIONS
    # ==============================================================================
    print(f"\n🔍 Sample Predictions (first 20):\n")
    print(f"{'Ground Truth':<30} | {'Prediction':<30} | {'Confidence':<10}")
    print("-" * 72)
    
    for i in range(min(20, len(preds))):
        gt = gts[i][:29] if gts[i] else ""
        pred = preds[i][:29]
        conf = confidences[i]
        
        match = "✅" if gt == pred else "❌"
        print(f"{gt:<30} | {pred:<30} | {conf:.4f} {match}")
    
    # ==============================================================================
    # COMPUTE METRICS
    # ==============================================================================
    if label_txt:
        print(f"\n{'='*80}")
        print(f"📊 METRICS")
        print(f"{'='*80}\n")
        
        # Filter invalid predictions
        valid_pairs = [(p, g) for p, g in zip(preds, gts) if g != ""]
        
        if valid_pairs:
            valid_preds, valid_gts = zip(*valid_pairs)
            
            # Metrics
            wra = compute_wra(valid_preds, valid_gts)
            ned = compute_1_minus_ned(valid_preds, valid_gts)
            
            # Character-level accuracy
            total_chars = 0
            correct_chars = 0
            for pred, gt in zip(valid_preds, valid_gts):
                total_chars += len(gt)
                correct_chars += sum(1 for p, g in zip(pred, gt) if p == g)
            
            char_acc = correct_chars / total_chars if total_chars > 0 else 0
            
            # Word accuracy (exact match)
            word_acc = sum(1 for p, g in zip(valid_preds, valid_gts) if p == g) / len(valid_preds)
            
            print(f"  Word Recognition Accuracy (WRA): {wra:.4f}")
            print(f"  1 - Normalized Edit Distance:     {ned:.4f}")
            print(f"  Character Accuracy:                {char_acc:.4f}")
            print(f"  Word Accuracy (Exact Match):       {word_acc:.4f}")
            print(f"  Average Confidence:                {sum(confidences) / len(confidences):.4f}")
            
            # Detailed statistics
            print(f"\n📈 Detailed Statistics:")
            print(f"  Total samples:      {len(ds)}")
            print(f"  Valid predictions:  {len(valid_pairs)}")
            print(f"  Total characters:   {total_chars}")
            print(f"  Correct characters: {correct_chars}")
    
    return preds, gts, confidences


# ==============================================================================
# EVALUATE ON DIFFERENT SPLITS
# ==============================================================================
def main():
    """Main evaluation function"""
    
    # Evaluate on validation set
    val_preds, val_gts, val_conf = evaluate_dataset(
        "Validation",
        Config.VAL_IMAGES_TXT,
        Config.VAL_LABELS_TXT,
        max_samples=None
    )
    
    # Evaluate on test set (if labels available)
    test_preds, test_gts, test_conf = evaluate_dataset(
        "Test",
        Config.TEST_IMAGES_TXT,
        label_txt=None,
        max_samples=None
    )
    
    print(f"\n{'='*80}")
    print(f"✅ EVALUATION COMPLETE")
    print(f"{'='*80}\n")


# ==============================================================================
# INFERENCE FUNCTION (for single image)
# ==============================================================================
def infer_single_image(image_path):
    """Run inference on a single image"""
    from PIL import Image
    from torchvision import transforms
    
    print(f"\n🔍 Running inference on: {image_path}")
    
    # Load and preprocess image
    transform = transforms.Compose([
        transforms.Resize((Config.IMG_H, Config.IMG_W)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    img = Image.open(image_path).convert("L")
    img = transform(img).unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        logits = model(img)  # (1, T, num_classes)
        log_probs = F.log_softmax(logits, dim=2)
        pred_indices = log_probs.argmax(dim=2)
        max_probs = F.softmax(logits, dim=2)
    
    # Decode
    pred_seq = pred_indices[0].cpu().numpy()
    conf_seq = max_probs[0].cpu().numpy().max(axis=1)
    
    pred_text = ""
    prev_idx = -1
    
    for idx, conf in zip(pred_seq, conf_seq):
        if idx != 0 and idx != prev_idx:
            pred_text += idx2char.get(int(idx), '?')
        prev_idx = int(idx)
    
    avg_conf = conf_seq.mean()
    
    print(f"\n📝 Prediction: {pred_text}")
    print(f"📊 Confidence: {avg_conf:.4f}")
    
    return pred_text, avg_conf


if __name__ == "__main__":
    main()
    
    # Example: Infer on a single image
    # Uncomment to use
    # pred, conf = infer_single_image("path/to/image.jpg")
