import torch.nn as nn
from src.layers.decoder_layer import DecoderLayer
from src.layers.positional import PositionalEncoding
import math

class TransformerDecoder(nn.Module):
  def __init__(self, vocab_size=8000, num_layers=6, heads=8, d_model=256, d_ff=512, dropout=0.1) -> None:
    super(TransformerDecoder, self).__init__()
    self.d_model = d_model

    self.embedding = nn.Embedding(vocab_size, d_model)

    self.positional_encoding = PositionalEncoding(d_model=d_model)

    self.layers = nn.ModuleList([DecoderLayer(heads=heads, d_model=d_model, d_ff=d_ff, dropout=dropout) for _ in range(num_layers)])

  def forward(self, tgt, encoder_output, src_mask=None, tgt_mask=None):
    """
    Args:
      x: [batch_size, seq_len]
    """

    # Step 1: project via embedding and scale
    emb = self.embedding(tgt)*math.sqrt(self.d_model) # [batch_size, seq_len, d_model]

    # Positional Encoding
    x = self.positional_encoding(emb)

    # Encoding layer
    for layer in self.layers:
      x, attention_weights = layer(x, encoder_output, src_mask, tgt_mask)

    # return the last attention in addition for visualization layers
    return x, attention_weights