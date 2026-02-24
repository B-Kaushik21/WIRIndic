import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# Patch Embedding
# -----------------------------
class PatchEmbed(nn.Module):
    def __init__(self, in_chans=1, embed_dim=64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.proj(x)


# -----------------------------
# Transformer Block
# -----------------------------
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=4, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        # x: (B, T, C)
        x2 = self.norm1(x)
        attn_out, _ = self.attn(x2, x2, x2)
        x = x + attn_out

        x2 = self.norm2(x)
        x = x + self.mlp(x2)
        return x


# -----------------------------
# SVTR Backbone
# -----------------------------
class SVTRBackbone(nn.Module):
    def __init__(self, in_chans=1, embed_dim=128, depth=6):
        super().__init__()

        self.patch_embed = PatchEmbed(in_chans, embed_dim)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads=4)
            for _ in range(depth)
        ])

    def forward(self, x):
        # (B, C, H, W)
        x = self.patch_embed(x)

        # Collapse height dimension
        x = F.adaptive_avg_pool2d(x, (1, x.size(3)))
        x = x.squeeze(2)           # (B, C, W)
        x = x.permute(0, 2, 1)     # (B, W, C)

        for blk in self.blocks:
            x = blk(x)

        return x   # (B, T, C)


# -----------------------------
# SVTR + CTC Head
# -----------------------------
class SVTRCTC(nn.Module):
    def __init__(self, num_classes, in_chans=1):
        super().__init__()
        self.backbone = SVTRBackbone(in_chans=in_chans)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.backbone(x)   # (B, T, C)
        x = self.fc(x)         # (B, T, num_classes)
        return x