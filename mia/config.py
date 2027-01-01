from dataclasses import dataclass

MODALITIES = ("text", "image", "video", "audio")

@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 256
    context_length: int = 128
    width: int = 64
    heads: int = 4
    layers: int = 2

    def __post_init__(self):
        for name in ("vocab_size", "context_length", "width", "heads", "layers"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
