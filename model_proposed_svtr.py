import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ============================================================================
# PROPOSED SVTR ARCHITECTURE
# ============================================================================
# Input: Image (B, 1, 32, 128)
#   ↓
# CNN Stem (Light ResNet blocks)
#   ↓
# Patch Embedding + Positional Encoding
#   ↓
# SVTR Transformer Encoder (6-12 blocks)
#   ↓
# Decoder Head (CTC or Attention)
#   ↓
# Output: Telugu Character Sequence
# ============================================================================


# ============================================================================
# CNN STEM - Light ResNet-style blocks
# ============================================================================
class ConvBlock(nn.Module):
    """Basic residual convolution block for the CNN stem"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, downsample=False):
        super().__init__()
        padding = (kernel_size - 1) // 2
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, 
                               stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, 
                               stride=1, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Shortcut connection
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


class CNNStem(nn.Module):
    """Light CNN stem with residual blocks"""
    def __init__(self, in_channels=1, stem_dim=64):
        super().__init__()
        
        # Initial convolution: (B, 1, 32, 128) -> (B, 32, 32, 128)
        self.conv_stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_dim // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stem_dim // 2),
            nn.ReLU(inplace=True),
        )
        
        # Residual blocks: (B, 32, 32, 128) -> (B, 64, 16, 64)
        self.block1 = ConvBlock(stem_dim // 2, stem_dim, kernel_size=3, stride=1)
        
        # Downsample height: (B, 64, 16, 64)
        self.pool_h = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        
        # Residual block
        self.block2 = ConvBlock(stem_dim, stem_dim, kernel_size=3, stride=1)
        
        # Downsample width: (B, 64, 16, 32)
        self.pool_w = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))
        
        # Final block: (B, 64, 16, 32)
        self.block3 = ConvBlock(stem_dim, stem_dim, kernel_size=3, stride=1)
    
    def forward(self, x):
        # x: (B, 1, 32, 128)
        x = self.conv_stem(x)      # (B, 32, 32, 128)
        x = self.block1(x)          # (B, 64, 32, 128)
        x = self.pool_h(x)          # (B, 64, 16, 128)
        x = self.block2(x)          # (B, 64, 16, 128)
        x = self.pool_w(x)          # (B, 64, 16, 64)
        x = self.block3(x)          # (B, 64, 16, 64)
        
        return x  # (B, stem_dim, 16, 64)


# ============================================================================
# PATCH EMBEDDING + POSITIONAL ENCODING
# ============================================================================
class PatchEmbedding(nn.Module):
    """Convert spatial features to patch embeddings"""
    def __init__(self, in_channels, embed_dim, patch_height=2, patch_width=4):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_height = patch_height
        self.patch_width = patch_width
        
        # Project patches to embedding dimension
        # Input: (B, in_channels, H, W)
        # After reshape: (B*num_patches, in_channels*patch_h*patch_w)
        patch_size = in_channels * patch_height * patch_width
        
        self.projection = nn.Linear(patch_size, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x):
        # x: (B, in_channels, H, W) = (B, 64, 16, 64)
        B, C, H, W = x.shape
        
        # Reshape to patches
        # (B, C, H, W) -> (B, C, num_patch_h, patch_h, num_patch_w, patch_w)
        x = x.reshape(
            B,
            C,
            H // self.patch_height,
            self.patch_height,
            W // self.patch_width,
            self.patch_width
        )
        
        # Permute to (B, num_patch_h, num_patch_w, patch_h, patch_w, C)
        x = x.permute(0, 2, 4, 3, 5, 1).contiguous()
        
        # Reshape to (B, num_patches, patch_size)
        num_patches = (H // self.patch_height) * (W // self.patch_width)
        x = x.reshape(B, num_patches, -1)
        
        # Project to embedding dimension
        x = self.projection(x)      # (B, num_patches, embed_dim)
        x = self.norm(x)
        
        return x


class PositionalEncoding(nn.Module):
    """Learnable positional embeddings - improved initialization"""
    def __init__(self, max_seq_len, embed_dim):
        super().__init__()
        # Initialize with small values scaled by embed_dim
        self.pos_embed = nn.Parameter(
            torch.randn(1, max_seq_len, embed_dim) * (1.0 / math.sqrt(embed_dim))
        )
    
    def forward(self, x):
        # x: (B, T, embed_dim)
        seq_len = x.shape[1]
        return x + self.pos_embed[:, :seq_len, :]


# ============================================================================
# TRANSFORMER BLOCKS
# ============================================================================
class TransformerBlock(nn.Module):
    """Enhanced Transformer block with layer scaling"""
    def __init__(self, embed_dim, num_heads=8, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.drop1 = nn.Dropout(dropout)
        
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )
        
        # Layer scaling - start at 1.0 for better gradient flow
        self.gamma1 = nn.Parameter(torch.ones(1))
        self.gamma2 = nn.Parameter(torch.ones(1))
    
    def forward(self, x, attn_mask=None):
        # x: (B, T, embed_dim)
        
        # Self-attention with residual
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, attn_mask=attn_mask)
        x = x + self.gamma1 * self.drop1(attn_out)
        
        # MLP with residual
        x_norm = self.norm2(x)
        mlp_out = self.mlp(x_norm)
        x = x + self.gamma2 * mlp_out
        
        return x


class TransformerEncoder(nn.Module):
    """Stacked Transformer encoder blocks"""
    def __init__(self, embed_dim, num_heads=8, depth=6, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x):
        # x: (B, T, embed_dim)
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        return x


# ============================================================================
# DECODER HEADS
# ============================================================================
class CTCHead(nn.Module):
    """CTC Decoder Head"""
    def __init__(self, embed_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(embed_dim, num_classes)
    
    def forward(self, x, tgt=None, tgt_mask=None):
        # x: (B, T, embed_dim)
        # tgt and tgt_mask are ignored (for API compatibility with AttentionHead)
        return self.fc(x)  # (B, T, num_classes)


class AttentionHead(nn.Module):
    """Attention-based Decoder Head"""
    def __init__(self, embed_dim, num_classes, max_seq_len=128):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.max_seq_len = max_seq_len
        
        # Character embedding
        self.char_embed = nn.Embedding(num_classes, embed_dim)
        
        # Attention decoder
        self.attn_layer = nn.MultiheadAttention(embed_dim, 8, batch_first=True)
        
        # Output projection
        self.fc = nn.Linear(embed_dim, num_classes)
    
    def forward(self, encoder_output, tgt=None, tgt_mask=None):
        # encoder_output: (B, T, embed_dim)
        # tgt: (B, T) - target character indices (during training)
        
        if tgt is not None:
            # Teacher forcing mode (training)
            tgt_embed = self.char_embed(tgt)  # (B, T, embed_dim)
        else:
            # Auto-regressive mode (inference)
            batch_size = encoder_output.shape[0]
            tgt_embed = self.char_embed(torch.full((batch_size, 1), 1, device=encoder_output.device))
        
        # Apply attention
        attn_out, _ = self.attn_layer(tgt_embed, encoder_output, encoder_output, attn_mask=tgt_mask)
        
        # Project to logits
        logits = self.fc(attn_out)  # (B, T, num_classes)
        
        return logits


# ============================================================================
# FULL PROPOSED SVTR MODEL
# ============================================================================
class ProposedSVTR(nn.Module):
    """
    Proposed SVTR Architecture:
    Input (32x128) -> CNN Stem -> Patch Embedding + Pos Encoding -> 
    Transformer Encoder -> Decoder Head -> Character Sequence
    """
    
    def __init__(
        self,
        num_classes,
        stem_dim=64,
        embed_dim=256,
        num_heads=8,
        depth=6,
        mlp_ratio=4.0,
        dropout=0.1,
        decoder_type='ctc',
        max_seq_len=128
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.decoder_type = decoder_type
        
        # 1. CNN Stem
        self.cnn_stem = CNNStem(in_channels=1, stem_dim=stem_dim)
        
        # 2. Patch Embedding
        # Output from CNN stem: (B, 64, 16, 64)
        # After patch embedding: (B, 64, 256)
        self.patch_embed = PatchEmbedding(
            in_channels=stem_dim,
            embed_dim=embed_dim,
            patch_height=2,
            patch_width=4
        )
        
        # 3. Positional Encoding
        self.pos_encoding = PositionalEncoding(max_seq_len, embed_dim)
        self.embed_dropout = nn.Dropout(dropout)
        
        # 4. Transformer Encoder
        self.transformer_encoder = TransformerEncoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            depth=depth,
            mlp_ratio=mlp_ratio,
            dropout=dropout
        )
        
        # 5. Decoder Head
        if decoder_type == 'ctc':
            self.decoder = CTCHead(embed_dim, num_classes)
        elif decoder_type == 'attention':
            self.decoder = AttentionHead(embed_dim, num_classes, max_seq_len)
        else:
            raise ValueError(f"Unknown decoder type: {decoder_type}")
    
    def forward(self, x, tgt=None, tgt_mask=None):
        """
        Args:
            x: Input image (B, 1, 32, 128)
            tgt: Target tokens for attention decoder (B, T) [optional, only for attention]
            tgt_mask: Attention mask for decoder [optional]
        
        Returns:
            logits: (B, T, num_classes)
        """
        # 1. CNN Stem
        x = self.cnn_stem(x)  # (B, 64, 16, 64)
        
        # 2. Patch Embedding
        x = self.patch_embed(x)  # (B, num_patches, 256)
        
        # 3. Positional Encoding
        x = self.pos_encoding(x)
        x = self.embed_dropout(x)
        
        # 4. Transformer Encoder
        x = self.transformer_encoder(x)  # (B, T, 256)
        
        # 5. Decoder Head
        logits = self.decoder(x, tgt=tgt, tgt_mask=tgt_mask)  # (B, T, num_classes)
        
        return logits


# ============================================================================
# ALTERNATIVE: Simpler Variant with Configurable Depth
# ============================================================================
class ProposedSVTRLite(nn.Module):
    """Lightweight version with reduced parameters"""
    
    def __init__(
        self,
        num_classes,
        embed_dim=192,
        num_heads=6,
        depth=4,
        decoder_type='ctc'
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.decoder_type = decoder_type
        
        # Lightweight CNN Stem
        self.cnn_stem = CNNStem(in_channels=1, stem_dim=48)
        
        # Patch Embedding
        self.patch_embed = PatchEmbedding(
            in_channels=48,
            embed_dim=embed_dim,
            patch_height=2,
            patch_width=4
        )
        
        # Positional Encoding
        self.pos_encoding = PositionalEncoding(128, embed_dim)
        self.embed_dropout = nn.Dropout(0.1)
        
        # Transformer Encoder
        self.transformer_encoder = TransformerEncoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            depth=depth,
            mlp_ratio=3.0,
            dropout=0.1
        )
        
        # Decoder Head
        if decoder_type == 'ctc':
            self.decoder = CTCHead(embed_dim, num_classes)
        else:
            self.decoder = AttentionHead(embed_dim, num_classes)
    
    def forward(self, x):
        x = self.cnn_stem(x)
        x = self.patch_embed(x)
        x = self.pos_encoding(x)
        x = self.embed_dropout(x)
        x = self.transformer_encoder(x)
        logits = self.decoder(x)
        return logits


if __name__ == "__main__":
    # Test the model
    print("\n" + "="*80)
    print("PROPOSED SVTR MODEL TEST")
    print("="*80 + "\n")
    
    # Model configuration
    num_classes = 96  # Telugu characters + blank
    
    # Create model
    model = ProposedSVTR(
        num_classes=num_classes,
        stem_dim=64,
        embed_dim=256,
        num_heads=8,
        depth=6,
        decoder_type='ctc'
    )
    
    # Test input
    batch_size = 4
    x = torch.randn(batch_size, 1, 32, 128)
    
    # Forward pass
    with torch.no_grad():
        logits = model(x)
    
    print(f"✓ Input shape: {x.shape}")
    print(f"✓ Output shape: {logits.shape}")
    print(f"✓ Expected output shape: ({batch_size}, T, {num_classes})")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n📊 Model Parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    
    print("\n✅ Model test passed!")
    print("="*80 + "\n")
