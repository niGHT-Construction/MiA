"""Optional PyTorch experiment; randomly initialized, not a trained model."""
import torch
from torch import nn
from .config import ModelConfig, MODALITIES

class MiACore(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(config.vocab_size, config.width)
        self.modalities = nn.Embedding(len(MODALITIES), config.width)
        self.positions = nn.Embedding(config.context_length, config.width)
        layer = nn.TransformerEncoderLayer(
            d_model=config.width, nhead=config.heads,
            dim_feedforward=4*config.width, dropout=0.0,
            batch_first=True, norm_first=True,
        )
        self.core = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(config.width)
        self.output = nn.Linear(config.width, config.vocab_size, bias=False)

    def forward(self, token_ids, modality_ids):
        if token_ids.ndim != 2 or modality_ids.shape != token_ids.shape:
            raise ValueError("expected equal [batch, sequence] shapes")
        length = token_ids.shape[1]
        if not 0 < length <= self.config.context_length:
            raise ValueError("sequence length outside context")
        if token_ids.dtype != torch.long or modality_ids.dtype != torch.long:
            raise ValueError("token and modality IDs must be torch.long")
        positions = torch.arange(length, device=token_ids.device)
        hidden = self.tokens(token_ids) + self.modalities(modality_ids) + self.positions(positions)
        mask = torch.ones(length, length, dtype=torch.bool, device=token_ids.device).triu(1)
        return self.output(self.norm(self.core(hidden, mask=mask)))
