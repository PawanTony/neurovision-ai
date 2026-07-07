import torch
import torch.nn as nn

class CrossModalAttention(nn.Module):

    def __init__(self, embed_dim=128):
        super().__init__()

        self.attn = nn.MultiheadAttention(embed_dim, num_heads=8)

    def forward(self, x):
        # x shape: (seq_len, batch, embed_dim)
        out, _ = self.attn(x, x, x)
        return out