import torch.nn as nn
from src.layers.feedforward import FeedForward
from src.layers.multihead import MultiHeadAttention

class DecoderLayer(nn.Module):
  def __init__(self, heads=8, d_model=256, d_ff=512, dropout=0.1) -> None:
    super(DecoderLayer, self).__init__()

    self.self_attention = MultiHeadAttention(heads=heads, d_model=d_model)
    self.cross_attention = MultiHeadAttention(heads=heads, d_model=d_model)

    self.norm1 = nn.LayerNorm(d_model)
    self.norm2 = nn.LayerNorm(d_model)
    self.norm3 = nn.LayerNorm(d_model)

    self.dropout1 = nn.Dropout(dropout)
    self.dropout2 = nn.Dropout(dropout)
    self.dropout3 = nn.Dropout(dropout)

    self.feedforward = FeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)


  def forward(self, tgt, encoder_output, src_mask=None, tgt_mask=None):

    # Step 1: self attention
    self_attn_out, self_attn_weights = self.self_attention(tgt, tgt, tgt, tgt_mask)
    x = self.norm1(tgt + self.dropout1(self_attn_out))

    residual = x
    # Step 2: cross attention
    cross_attn_out, cross_attn_weights = self.cross_attention(x, encoder_output, encoder_output, src_mask)
    x = self.norm2(residual + self.dropout2(cross_attn_out))

    residual = x
    # Step 3: FeedForward
    x = self.feedforward(x)
    x = self.norm3(residual + self.dropout3(x))

    return x, cross_attn_weights
