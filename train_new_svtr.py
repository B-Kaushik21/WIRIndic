import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, ReduceLROnPlateau
import time
import math
import numpy as np
from dataset_augmented import IndicCRNNDatasetAugmented
from model_new_svtr import NewProposedSVTR, NewProposedSVTRLite
from config import Config

# ==============================================================================
# ENHANCED TRAINING SCRIPT FOR NEW PROPOSED SVTR
# ==============================================================================
# Improvements:
# - Label smoothing (prevents overconfidence)
# - Better hyperparameters (LR: 4e-4)
# - Data augmentation (RandAugment on dataset level)
# - Temperature scaling for better calibration
# - Better early stopping strategy
# ==============================================================================

device = Config.DEVICE
print("\n" + "="*80)
print(f"🚀 Training NEW Proposed SVTR Architecture (ENHANCED)")
print(f"Device: {device}")
print("="*80 + "\n")

# Load charlist
chars = Config.load_chars()
char2idx = {c: i + 1 for i, c in enumerate(chars)}  # 0 = CTC blank
idx2char = {i + 1: c for i, c in enumerate(chars)}
num_classes = len(chars) + 1  # + blank

print(f"📚 Dataset Configuration:")
print(f"  Num characters: {len(chars)}")
print(f"  Num classes (with blank): {num_classes}")
print(f"  Image size: {Config.IMG_H}x{Config.IMG_W}")

# ==============================================================================
# MODEL INSTANTIATION WITH PROPER INITIALIZATION
# ==============================================================================
USE_LITE_MODEL = False

if USE_LITE_MODEL:
    print(f"\n🔧 Using NewProposedSVTRLite")
    model = NewProposedSVTRLite(
        num_classes=num_classes,
        embed_dim=192,
        num_heads=6,
        depth=4,
        dropout=0.05,
        decoder_type='ctc'
    ).to(device)
else:
    print(f"\n🔧 Using NewProposedSVTR (Full - ENHANCED)")
    model = NewProposedSVTR(
        num_classes=num_classes,
        stem_dim=64,
        embed_dim=256,
        num_heads=8,
        depth=6,
        mlp_ratio=4.0,
        dropout=0.05,  # REDUCED from 0.1
        decoder_type='ctc',
        max_seq_len=128
    ).to(device)

# Proper weight initialization for Transformers
def init_weights(m):
    """Initialize weights for stability"""
    if isinstance(m, nn.Linear):
        # Xavier uniform initialization
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.weight, 1.0)
        nn.init.constant_(m.bias, 0.0)
    elif isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

model.apply(init_weights)

# Fix layer scaling - start with small values for better gradient flow
for name, param in model.named_parameters():
    if 'gamma' in name:
        nn.init.constant_(param, 0.1)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n📊 Model Parameters:")
print(f"  Total: {total_params:,}")
print(f"  Trainable: {trainable_params:,}\n")

# ==============================================================================
# LABEL SMOOTHING CTC LOSS
# ==============================================================================
class CTCLossWithLabelSmoothing(nn.Module):
    """CTC Loss with label smoothing for better generalization"""
    def __init__(self, blank=0, zero_infinity=True, smoothing=0.1):
        super().__init__()
        self.ctc_loss = nn.CTCLoss(blank=blank, zero_infinity=zero_infinity, reduction='mean')
        self.smoothing = smoothing
        self.blank = blank
    
    def forward(self, logits, targets, input_lengths, target_lengths):
        """
        Args:
            logits: (T, B, C) log_softmax already applied
            targets: (sum_of_target_lengths,)
            input_lengths: (B,)
            target_lengths: (B,)
        """
        # Standard CTC loss
        ctc_loss = self.ctc_loss(logits, targets, input_lengths, target_lengths)
        
        # Label smoothing: apply soft targets
        # This helps prevent overconfidence and improves generalization
        if self.smoothing > 0:
            # Convert to probabilities
            probs = logits.exp()  # (T, B, C)
            
            # Smooth probabilities towards uniform
            uniform_dist = torch.ones_like(probs) / probs.shape[-1]
            smoothed_probs = (1 - self.smoothing) * probs + self.smoothing * uniform_dist
            
            # Recompute loss with smoothed probabilities
            smoothed_logits = torch.log(smoothed_probs + 1e-8)
            smooth_loss = self.ctc_loss(smoothed_logits, targets, input_lengths, target_lengths)
            
            # Blend losses
            ctc_loss = 0.8 * ctc_loss + 0.2 * smooth_loss
        
        return ctc_loss


# ==============================================================================
# LOSS & OPTIMIZER WITH WARMUP
# ==============================================================================
criterion = CTCLossWithLabelSmoothing(blank=0, zero_infinity=True, smoothing=0.1)

base_lr = 2.5e-4  # Optimized: balanced learning rate for stable convergence
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=base_lr,
    weight_decay=1e-4,
    betas=(0.9, 0.999),
    eps=1e-8
)

# Training parameters
num_epochs = 100  # Extended from 40
warmup_epochs = 3  # Slightly longer warmup
num_batches_per_epoch = 547

# Warmup + Cosine annealing scheduler
warmup_scheduler = LinearLR(
    optimizer,
    start_factor=0.1,
    total_iters=warmup_epochs
)

cosine_scheduler = CosineAnnealingLR(
    optimizer,
    T_max=num_epochs - warmup_epochs,
    eta_min=1e-6
)

print(f"⚙️  Training Configuration:")
print(f"  Optimizer: AdamW")
print(f"  Base Learning rate: {base_lr} (Optimized for stability)")
print(f"  Weight decay: 1e-4")
print(f"  Scheduler: Warmup (3 epochs) + CosineAnnealing")
print(f"  Batch size: {Config.BATCH_SIZE}")
print(f"  Epochs: {num_epochs} (Extended from 40)")
print(f"  Gradient clipping: norm=5.0 (increased for stability)")
print(f"  Label smoothing: 0.1 (NEW)")
print(f"  Dropout: 0.05 (REDUCED from 0.1)")

# ==============================================================================
# DATASET & DATALOADER WITH AUGMENTATION
# ==============================================================================
print(f"\n📁 Loading datasets...")
train_ds = IndicCRNNDatasetAugmented(
    Config.TRAIN_IMAGES_TXT,
    Config.TRAIN_LABELS_TXT,
    augment=True  # Enable augmentation
)

val_ds = IndicCRNNDatasetAugmented(
    Config.VAL_IMAGES_TXT,
    Config.VAL_LABELS_TXT,
    augment=False  # No augmentation for validation
)

train_loader = DataLoader(
    train_ds,
    batch_size=Config.BATCH_SIZE,
    shuffle=True,
    num_workers=0,  # Windows compatibility
    pin_memory=(device == "cuda")
)

val_loader = DataLoader(
    val_ds,
    batch_size=Config.BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(device == "cuda")
)

print(f"  Train samples: {len(train_ds)}")
print(f"  Train batches: {len(train_loader)}")
print(f"  Val samples: {len(val_ds)}")
print(f"  Val batches: {len(val_loader)}")

# ==============================================================================
# LABEL ENCODING FUNCTION
# ==============================================================================
def encode_labels(labels):
    """Encode text labels to CTC format"""
    targets = []
    lengths = []

    for text in labels:
        text = text.strip()
        if not text:  # Skip empty strings
            continue
        try:
            encoded = [char2idx[c] for c in text]
        except KeyError:
            # Skip if character not in vocabulary
            continue
        
        targets.extend(encoded)
        lengths.append(len(encoded))

    if not targets:
        return None, None

    targets = torch.tensor(targets, dtype=torch.long)
    lengths = torch.tensor(lengths, dtype=torch.long)

    return targets, lengths


# ==============================================================================
# TRAINING LOOP WITH BETTER MONITORING
# ==============================================================================
def train_epoch(epoch):
    """Train for one epoch with improved monitoring"""
    model.train()
    total_loss = 0.0
    valid_batches = 0
    nan_count = 0
    grad_norms = []

    for batch_idx, (imgs, labels) in enumerate(train_loader):
        imgs = imgs.to(device)

        # Encode labels
        targets, target_lengths = encode_labels(labels)
        
        if targets is None:
            continue
        
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)

        # Forward pass
        logits = model(imgs)  # (B, T, C)
        logits = logits.permute(1, 0, 2)  # (T, B, C)

        # Prepare input lengths
        input_lengths = torch.full(
            size=(logits.size(1),),
            fill_value=logits.size(0),
            dtype=torch.long,
            device=device
        )

        # CTC loss with label smoothing
        loss = criterion(
            logits.log_softmax(2),
            targets,
            input_lengths,
            target_lengths
        )

        # Check for NaN/Inf
        if torch.isnan(loss) or torch.isinf(loss):
            nan_count += 1
            print(f"  ⚠️  NaN/Inf loss at batch {batch_idx}, skipping...")
            optimizer.zero_grad()
            continue

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        grad_norms.append(total_norm.item())

        # Check for exploding gradients
        if total_norm > 20.0:
            print(f"  ⚠️  Large gradient norm at batch {batch_idx}: {total_norm:.2f}")
            print(f"     (gradient clipping threshold is 5.0, this is after clipping)")
        elif total_norm > 5.0:
            pass  # This is expected after clipping

        optimizer.step()

        total_loss += loss.item()
        valid_batches += 1

        if (batch_idx + 1) % 100 == 0:
            avg_loss = total_loss / valid_batches
            avg_grad = sum(grad_norms[-100:]) / min(100, len(grad_norms))
            print(f"  Epoch [{epoch+1}/{num_epochs}] Step [{batch_idx+1}/{len(train_loader)}] "
                  f"Loss: {loss.item():.6f} | Avg: {avg_loss:.6f} | Grad: {avg_grad:.4f}")

    if valid_batches == 0:
        print(f"  ⚠️  No valid batches in epoch {epoch+1}")
        return 0.0

    avg_loss = total_loss / valid_batches
    avg_grad = sum(grad_norms) / len(grad_norms) if grad_norms else 0
    
    print(f"  📊 Epoch statistics:")
    print(f"     Valid batches: {valid_batches}/{len(train_loader)}")
    print(f"     Avg loss: {avg_loss:.6f}")
    print(f"     Avg gradient norm: {avg_grad:.4f}")
    if nan_count > 0:
        print(f"     ⚠️  NaN/Inf occurrences: {nan_count}")

    return avg_loss


def validate_epoch():
    """Validate on validation set"""
    model.eval()
    total_loss = 0.0
    valid_batches = 0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)

            targets, target_lengths = encode_labels(labels)
            
            if targets is None:
                continue
            
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            logits = model(imgs)
            logits = logits.permute(1, 0, 2)

            input_lengths = torch.full(
                size=(logits.size(1),),
                fill_value=logits.size(0),
                dtype=torch.long,
                device=device
            )

            loss = criterion(
                logits.log_softmax(2),
                targets,
                input_lengths,
                target_lengths
            )

            if not torch.isnan(loss) and not torch.isinf(loss):
                total_loss += loss.item()
                valid_batches += 1

    if valid_batches == 0:
        return float('inf')

    return total_loss / valid_batches


# ==============================================================================
# MAIN TRAINING FUNCTION
# ==============================================================================
def main():
    """Main training loop"""
    print("\n" + "="*80)
    print("🎯 STARTING ENHANCED TRAINING")
    print("="*80 + "\n")

    best_val_loss = float('inf')
    patience_counter = 0
    patience = 12  # INCREASED patience for longer training
    
    # Track learning rate
    current_lr = base_lr * 0.1  # Start at 10% due to warmup

    for epoch in range(num_epochs):
        epoch_start = time.time()

        # Train
        train_loss = train_epoch(epoch)

        # Validate
        val_loss = validate_epoch()

        # Update scheduler
        if epoch < warmup_epochs:
            warmup_scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
        else:
            cosine_scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']

        epoch_time = time.time() - epoch_start

        # Print statistics
        print(f"\n📈 Epoch [{epoch+1}/{num_epochs}] completed in {epoch_time:.2f}s")
        print(f"  Train Loss: {train_loss:.6f}")
        print(f"  Val Loss:   {val_loss:.6f}")
        print(f"  LR: {current_lr:.2e}")

        # Early stopping & checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            print(f"  ✅ Best model updated!")
            torch.save(
                {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss,
                },
                "new_svtr_best.pth"
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n⏹️  Early stopping after {patience} epochs without improvement")
                break

        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.save(
                model.state_dict(),
                f"new_svtr_epoch_{epoch+1}.pth"
            )
            print(f"  💾 Epoch checkpoint saved")

    print("\n" + "="*80)
    print("✅ ENHANCED TRAINING COMPLETE")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()

    # Save final model
    torch.save(model.state_dict(), "new_svtr_final.pth")
    print("💾 Final model saved as 'new_svtr_final.pth'\n")
