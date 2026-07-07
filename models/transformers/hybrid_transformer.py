import torch
import torch.nn as nn
from .cross_modal_attention import CrossModalAttention

class HybridTransformer(nn.Module):

    def __init__(self, embed_dim=128):
        super().__init__()

        self.attn = CrossModalAttention(embed_dim)
        self.fc = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        x = self.attn(x)
        x = self.fc(x)
        return x