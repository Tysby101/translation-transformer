"""
Hyperparameters and configuration
"""
from dataclasses import dataclass, fields
from pathlib import Path

@dataclass
class Config:
    """Training configuration"""

    # Paths
    data_dir: Path = Path("data")
    tokenizer_dir: Path = Path("tokenizer")
    checkpoint_dir: Path = Path("checkpoints")

    # Data
    max_len: int = 128 # max tokens per sequence (including bos/eos)
    val_size: int = 2000 # number of pairs reserved for validation

    # Model architecture
    d_model: int = 256
    d_ff: int = 512
    num_layers: int = 4
    heads: int = 8
    dropout: float = 0.1
    
    # Tokenizer 
    vocab_size: int = 8000
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3
    
    # Training
    batch_size: int = 64
    epochs: int = 40
    learning_rate: int = 0.0001
    warmup_steps: int = 4000
    label_smoothing: int = 0.1
    clip_grad: int = 1.0
    seed: int = 42
    early_stopping: bool = True
    early_stopping_patience: int = 3
    
    # Logging
    log_interval: int = 100  # Log every N batches
    save_interval: int = 1   # Save checkpoint every N epochs

    def to_dict_with_path_str(self):
        result = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Path):
                result[field.name] = str(value)
            else:
                result[field.name] = value
        return result