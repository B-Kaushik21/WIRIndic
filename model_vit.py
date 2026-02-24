import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------
# Patch Embedding
# -------------------------
class PatchEmbed(nn.Module):
    def __init__(self, img_size=(32,128), patch_size=(4,8), in_chans=1, embed_dim=256):
        super().__init__()
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        x = self.proj(x)        # (B, C, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, N, C)
        return x


# -------------------------
# ViT-CTC Model
# -------------------------
class ViT_CTC(nn.Module):
    def __init__(self, num_classes, embed_dim=256, depth=6, heads=8):
        super().__init__()

        self.patch_embed = PatchEmbed()
        self.pos_embed = nn.Parameter(torch.randn(1, 1000, embed_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, depth)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)          # (B, N, C)
        x = x + self.pos_embed[:, :x.size(1)]
        x = self.encoder(x)
        x = self.fc(x)
        return x
