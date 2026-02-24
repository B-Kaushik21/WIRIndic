import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------------------
# SVTR Encoder (reuse your working encoder)
# -----------------------------------------
class SVTREncoder(nn.Module):
    def __init__(self, embed_dim=256, depth=6, heads=8):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, embed_dim, 3, 1, 1),
            nn.ReLU()
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, depth)

    def forward(self, x):
        x = self.conv(x)                       # (B,C,H,W)
        x = F.adaptive_avg_pool2d(x, (1, x.size(3)))
        x = x.squeeze(2).permute(0, 2, 1)      # (B,W,C)
        return self.encoder(x)                 # memory
        

# -----------------------------------------
# SVTR-L (Encoder + Attention Decoder)
# -----------------------------------------
class SVTR_L(nn.Module):
    def __init__(self, vocab_size, embed_dim=256):
        super().__init__()

        self.encoder = SVTREncoder(embed_dim)

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, 200, embed_dim) * 0.02)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=embed_dim * 4,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=4)

        self.fc = nn.Linear(embed_dim, vocab_size)

    def forward(self, images, tgt):
        """
        images: (B,1,32,W)
        tgt: (B,T) teacher-forced tokens
        """
        memory = self.encoder(images)
        tgt_embed = self.embedding(tgt) + self.pos_embed[:, :tgt.size(1)]
        out = self.decoder(tgt_embed, memory)
        return self.fc(out)
