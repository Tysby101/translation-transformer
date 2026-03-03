
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.layers.transformer_decoder import TransformerDecoder
from src.layers.transformer_encoder import TransformerEncoder


def generate_causal_mask(seq_len):
  """Generate causal mask for teacher forcing"""

  mask = torch.tril(torch.ones((seq_len, seq_len))).bool()

  return mask

class Transformer(nn.Module):
  def __init__(self, vocab_size=8000, num_layers=6, heads=8, d_model=256, d_ff=512, dropout=0.1) -> None:
    super(Transformer, self).__init__()

    self.encoder = TransformerEncoder(vocab_size=vocab_size, num_layers=num_layers, heads=heads, d_model=d_model, d_ff=d_ff, dropout=dropout)
    self.decoder = TransformerDecoder(vocab_size=vocab_size, num_layers=num_layers, heads=heads, d_model=d_model, d_ff=d_ff, dropout=dropout)

    self.linear = nn.Linear(d_model, vocab_size, bias=False)

    # ── Output projection scale ────────────────────────────────────────
    # Initialize embedding with correct scale BEFORE tying
    nn.init.normal_(self.encoder.embedding.weight, mean=0, std=d_model**-0.5)

    # ── Weight tying ───────────────────────────────────────────────────
    # Encoder embedding, decoder embedding, and output projection
    # all share the same matrix — standard practice (Press & Wolf 2017)
    self.linear.weight            = self.encoder.embedding.weight
    self.decoder.embedding.weight = self.encoder.embedding.weight


  def forward(self, src_input, tgt_input, src_mask):

    # Encoder forward
    encoder_output, encoder_attention = self.encoder(src_input, src_mask)

    # generate tgt_mask == causal mask
    causal_mask = generate_causal_mask(tgt_input.size(1)).to(tgt_input.device)
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # Add batch and head dims

    # Decoder forward
    decoder_output, decoder_attention = self.decoder(tgt_input, encoder_output, src_mask=src_mask, tgt_mask=causal_mask)

    # Final layer
    out = self.linear(decoder_output)

    return out

  def generate(self, src, src_mask=None, max_len=50,
                 start_token=1, end_token=2, p=0.9, k=50, temperature=1.0, method='greedy'):
        """Generate sequences using greedy decoding"""

        if method == "greedy":
            return self.greedy_decode(
            src=src,
            src_mask=src_mask,
            max_len=max_len,
            start_token=start_token,
            end_token=end_token
        )
        elif "top_k":
           return self.top_k_decode(
            src=src,
            src_mask=src_mask,
            max_len=max_len,
            start_token=start_token,
            end_token=end_token,
            k=k, 
            temperature=temperature
        )
        elif "top_p":
           return self.top_p_decode(
            src=src,
            src_mask=src_mask,
            max_len=max_len,
            start_token=start_token,
            end_token=end_token,
            p=p, 
            temperature=temperature
        )
        else :
            raise NotImplementedError(f"Only 'greedy' is implemented")

  
  def greedy_decode(self, src, src_mask, max_len, start_token, end_token):
    """
    Greedy decoding for sequence generation

    Args:
        src: Source sequence [batch_size, src_len]
        src_mask: Source mask [batch_size, 1, 1, src_len]
        max_len: Maximum length to generate
        start_token: <BOS> token id (e.g., 1)
        end_token: <EOS> token id (e.g., 2)

    Returns:
        generated: Generated sequence [batch_size, generated_len]
    """

    self.eval()  # Good practice to add this
    batch_size = src.size(0)
    device = src.device

    # Step 1: Encode source
    with torch.no_grad():
        encoder_output, _ = self.encoder(src, src_mask)

    # Step 2: Initialize decoder input with start token
    decoder_input = torch.full(
        (batch_size, 1),
        start_token,
        dtype=torch.long,
        device=device
    )

    # Step 3: Autoregressive generation loop
    for _ in range(max_len):
        # Create causal mask
        tgt_len = decoder_input.size(1)
        causal_mask = generate_causal_mask(tgt_len).to(device)
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)

        # Decode
        with torch.no_grad():
            decoder_output, _ = self.decoder(  # ✓ Unpacked tuple
                decoder_input,
                encoder_output,
                src_mask=src_mask,
                tgt_mask=causal_mask
            )

            # Project to vocabulary
            logits = self.linear(decoder_output)  # [batch, seq_len, vocab_size]

            # Greedy selection: pick token with highest probability at last position
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # [batch, 1]

        # Append to sequence
        decoder_input = torch.cat([decoder_input, next_token], dim=1)  # ✓ dim=1

        # Early stopping
        if (next_token == end_token).all():  # ✓ Added :
            break

    return decoder_input
  
  def top_k_decode(self, src, src_mask, max_len, start_token, end_token, k=50, temperature=1.0):
    """
    Top-k sampling: only sample from top k most likely tokens
    
    Args:
        k: Number of top tokens to consider (default: 50)
        temperature: Applied before top-k filtering
    """
    
    self.eval()
    batch_size = src.size(0)
    device = src.device
    
    with torch.no_grad():
        encoder_output, _ = self.encoder(src, src_mask)
    
    decoder_input = torch.full((batch_size, 1), start_token, dtype=torch.long, device=device)
    
    for _ in range(max_len):
        tgt_len = decoder_input.size(1)
        causal_mask = generate_causal_mask(tgt_len).to(device)
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
        
        with torch.no_grad():
            decoder_output, _ = self.decoder(
                decoder_input, encoder_output, src_mask=src_mask, tgt_mask=causal_mask
            )
            logits = self.linear(decoder_output[:, -1, :])
            
            # Apply temperature
            logits = logits / temperature
            
            # Top-k filtering
            top_k_logits, top_k_indices = torch.topk(logits, k, dim=-1)  # [batch, k]
            
            # Set all other logits to -inf (will become 0 after softmax)
            logits_filtered = torch.full_like(logits, float('-inf'))
            logits_filtered.scatter_(dim=-1, index=top_k_indices, src=top_k_logits)
            
            # Softmax and sample
            probs = F.softmax(logits_filtered, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        
        decoder_input = torch.cat([decoder_input, next_token], dim=1)
        
        if (next_token == end_token).all():
            break
    
    return decoder_input
  
  def top_p_decode(self, src, src_mask, max_len, start_token, end_token, p=0.9, temperature=1.0):
    """
    Top-p (nucleus) sampling: sample from smallest set with cumulative prob ≥ p
    
    Args:
        p: Cumulative probability threshold (default: 0.9)
           - p=1.0: No filtering (sample from all)
           - p=0.9: Keep top 90% probability mass
           - p=0.5: More restrictive
        temperature: Applied before top-p filtering
    """
    
    self.eval()
    batch_size = src.size(0)
    device = src.device
    
    with torch.no_grad():
        encoder_output, _ = self.encoder(src, src_mask)
    
    decoder_input = torch.full((batch_size, 1), start_token, dtype=torch.long, device=device)
    
    for _ in range(max_len):
        tgt_len = decoder_input.size(1)
        causal_mask = generate_causal_mask(tgt_len).to(device)
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
        
        with torch.no_grad():
            decoder_output, _ = self.decoder(
                decoder_input, encoder_output, src_mask=src_mask, tgt_mask=causal_mask
            )
            logits = self.linear(decoder_output[:, -1, :])
            
            # Apply temperature
            logits = logits / temperature
            
            # Sort logits in descending order
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            
            # Compute cumulative probabilities
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            
            # Remove tokens with cumulative probability above threshold
            # Keep at least one token (the first one)
            sorted_indices_to_remove = cumulative_probs > p
            sorted_indices_to_remove[..., 0] = False  # Keep best token always
            
            # Shift right to keep the first token above threshold
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            
            # Set filtered logits to -inf
            logits_filtered = sorted_logits.clone()
            logits_filtered[sorted_indices_to_remove] = float('-inf')
            
            # Map back to original order
            logits_original_order = torch.zeros_like(logits)
            logits_original_order.scatter_(dim=-1, index=sorted_indices, src=logits_filtered)
            
            # Sample
            probs = F.softmax(logits_original_order, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        
        decoder_input = torch.cat([decoder_input, next_token], dim=1)
        
        if (next_token == end_token).all():
            break
    
    return decoder_input


