"""
Complete Transformer Language Model with Gated Attention
Supports both dense and MoE architectures
"""

import torch
import torch.nn as nn
from typing import Optional, List, Tuple
import math


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE)."""
    
    def __init__(self, dim: int, max_position_embeddings: int = 4096, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        
        self._set_cos_sin_cache(max_position_embeddings)
    
    def _set_cos_sin_cache(self, seq_len: int):
        self.max_seq_len_cached = seq_len
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
    
    def forward(self, x: torch.Tensor, seq_len: int):
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len)
        
        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype),
            self.sin_cached[:seq_len].to(dtype=x.dtype),
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    """Apply rotary position embedding."""
    cos = cos[position_ids].unsqueeze(1)
    sin = sin[position_ids].unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class MoEGate(nn.Module):
    """
    Mixture of Experts Gating (Top-K routing with load balancing).
    Based on DeepSeekMoE fine-grained experts.
    """
    
    def __init__(
        self,
        d_model: int,
        num_experts: int,
        num_experts_per_tok: int,
        aux_loss_coef: float = 0.01,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.aux_loss_coef = aux_loss_coef
        
        self.gate = nn.Linear(d_model, num_experts, bias=False)
    
    def forward(self, hidden_states: torch.Tensor):
        batch_size, seq_len, d_model = hidden_states.shape
        hidden_states = hidden_states.view(-1, d_model)
        
        # Compute gating scores
        logits = self.gate(hidden_states)
        scores = F.softmax(logits, dim=-1)
        
        # Select top-k experts
        topk_weights, topk_ids = torch.topk(scores, self.num_experts_per_tok, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        
        # Load balancing loss (auxiliary loss)
        if self.training:
            # Compute expert usage for load balancing
            gates_s = scores.sum(dim=0)
            gates_z = (scores > 0).float().sum(dim=0)
            
            # Load balancing loss
            load_balancing_loss = self.num_experts * (
                gates_s * gates_z
            ).sum() / (hidden_states.shape[0] ** 2)
        else:
            load_balancing_loss = 0.0
        
        return topk_weights, topk_ids, load_balancing_loss


class MoEFeedForward(nn.Module):
    """Mixture of Experts Feed-Forward Network."""
    
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int,
        num_experts_per_tok: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        
        self.gate = MoEGate(d_model, num_experts, num_experts_per_tok)
        
        # Create experts
        self.experts = nn.ModuleList([
            FeedForward(d_model, d_ff, dropout)
            for _ in range(num_experts)
        ])
    
    def forward(self, hidden_states: torch.Tensor):
        batch_size, seq_len, d_model = hidden_states.shape
        hidden_states_flat = hidden_states.view(-1, d_model)
        
        # Get routing weights and expert indices
        topk_weights, topk_ids, load_balancing_loss = self.gate(hidden_states)
        
        # Initialize output
        output = torch.zeros_like(hidden_states_flat)
        
        # Process each expert
        for i, expert in enumerate(self.experts):
            # Find tokens routed to this expert
            expert_mask = (topk_ids == i).any(dim=-1)
            if not expert_mask.any():
                continue
            
            # Get indices and weights for this expert
            token_ids = torch.where(expert_mask)[0]
            expert_input = hidden_states_flat[token_ids]
            
            # Compute expert output
            expert_output = expert(expert_input)
            
            # Weight by routing scores
            for k in range(self.num_experts_per_tok):
                mask_k = (topk_ids[:, k] == i)
                if mask_k.any():
                    indices_k = torch.where(mask_k)[0]
                    weights_k = topk_weights[indices_k, k].unsqueeze(-1)
                    output[indices_k] += weights_k * expert_output[
                        (indices_k.unsqueeze(1) == token_ids).any(dim=1)
                    ]
        
        output = output.view(batch_size, seq_len, d_model)
        return output, load_balancing_loss


class GatedTransformer(nn.Module):
    """
    Complete Transformer with Gated Attention.
    Supports both dense and MoE configurations.
    """
    
    def __init__(
        self,
        vocab_size: int = 32000,
        d_model: int = 2048,
        n_layers: int = 28,
        n_heads: int = 32,
        n_kv_heads: Optional[int] = 4,
        d_ff: Optional[int] = None,
        max_seq_len: int = 4096,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
        rope_base: float = 10000.0,
        tie_word_embeddings: bool = False,
        # Gating configuration
        gate_position: str = "G1",
        gate_type: str = "elementwise",
        gate_activation: str = "sigmoid",
        gate_shared: bool = False,
        sandwich_norm: bool = False,
        # MoE configuration
        use_moe: bool = False,
        num_experts: int = 128,
        num_experts_per_tok: int = 8,
        moe_aux_loss_coef: float = 0.01,
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.tie_word_embeddings = tie_word_embeddings
        self.use_moe = use_moe
        
        d_ff = d_ff or 4 * d_model
        
        # Token embeddings
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            self._make_layer(
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                d_ff=d_ff,
                dropout=dropout,
                norm_eps=norm_eps,
                gate_position=gate_position,
                gate_type=gate_type,
                gate_activation=gate_activation,
                gate_shared=gate_shared,
                sandwich_norm=sandwich_norm,
                use_moe=use_moe,
                num_experts=num_experts,
                num_experts_per_tok=num_experts_per_tok,
            )
            for _ in range(n_layers)
        ])
        
        # Final layer norm
        self.norm = RMSNorm(d_model, eps=norm_eps)
        
        # LM head
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Tie weights if specified
        if tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        
        # RoPE
        self.rotary_emb = RotaryEmbedding(
            d_model // n_heads,
            max_position_embeddings=max_seq_len,
            base=rope_base,
        )
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # MoE auxiliary loss coefficient
        self.moe_aux_loss_coef = moe_aux_loss_coef
    
    def _make_layer(self, **kwargs):
        """Create a transformer layer (with or without MoE)."""
        use_moe = kwargs.pop('use_moe', False)
        num_experts = kwargs.pop('num_experts', 128)
        num_experts_per_tok = kwargs.pop('num_experts_per_tok', 8)
        
        if use_moe:
            return MoETransformerBlock(**kwargs, num_experts=num_experts,
                                       num_experts_per_tok=num_experts_per_tok)
        else:
            return TransformerBlock(**kwargs)
    
    def _init_weights(self, module):
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor]]] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ):
        batch_size, seq_length = input_ids.shape
        
        # Prepare position IDs
        if position_ids is None:
            if past_key_values is not None:
                past_length = past_key_values[0][0].shape[1]
                position_ids = torch.arange(
                    past_length, seq_length + past_length,
                    dtype=torch.long, device=input_ids.device
                )
            else:
                position_ids = torch.arange(
                    0, seq_length, dtype=torch.long, device=input_ids.device
                )
            position_ids = position_ids.unsqueeze(0)
        
        # Token embeddings
        hidden_states = self.embed_tokens(input_ids)
        
        # Prepare attention mask
        if attention_mask is None:
            attention_mask = torch.ones(
                (batch_size, seq_length), dtype=torch.bool, device=input_ids.device
            )
        
        # Causal mask
        causal_mask = torch.triu(
            torch.ones((seq_length, seq_length), dtype=torch.bool,
                      device=input_ids.device),
            diagonal=1
        )
        attention_mask = attention_mask[:, None, None, :] & ~causal_mask
        attention_mask = torch.where(
            attention_mask, 0.0, float('-inf')
        ).to(hidden_states.dtype)
        
        # Prepare cache
        if past_key_values is None:
            past_key_values = [None] * len(self.layers)
        next_cache = [] if use_cache else None
        
        # MoE auxiliary loss
        aux_loss = 0.0
        
        # Forward through layers
        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None
        
        for idx, layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            
            layer_outputs = layer(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values[idx],
                output_attentions=output_attentions,
                use_cache=use_cache,
            )
            
            hidden_states = layer_outputs[0]
            
            # Accumulate MoE auxiliary loss
            if self.use_moe and len(layer_outputs) > 1:
                if isinstance(layer_outputs[-1], torch.Tensor) and layer_outputs[-1].dim() == 0:
                    aux_loss += layer_outputs[-1]
            
            if use_cache:
                next_cache.append(layer_outputs[-1])
            
            if output_attentions:
                all_attentions += (layer_outputs[1],)
        
        # Final norm
        hidden_states = self.norm(hidden_states)
        
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        
        # LM head
        logits = self.lm_head(hidden_states)
        
        # Compute loss if labels provided
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1)
            )
            
            # Add MoE auxiliary loss
            if self.use_moe:
                loss = loss + self.moe_aux_loss_coef * aux_loss
        
        return {
            'loss': loss,
            'logits': logits,
            'past_key_values': next_cache,
            'hidden_states': all_hidden_states,
            'attentions': all_attentions,
            'aux_loss': aux_loss if self.use_moe else None,
        }


class MoETransformerBlock(nn.Module):
    """Transformer block with MoE FFN."""
    
    def __init__(self, d_model, n_heads, n_kv_heads, d_ff, dropout, norm_eps,
                 gate_position, gate_type, gate_activation, gate_shared,
                 sandwich_norm, num_experts, num_experts_per_tok):
        super().__init__()
        
        from gated_attention_model import GatedAttention, RMSNorm
        
        self.attention = GatedAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            dropout=dropout,
            gate_position=gate_position,
            gate_type=gate_type,
            gate_activation=gate_activation,
            gate_shared=gate_shared,
        )
        
        self.feed_forward = MoEFeedForward(
            d_model=d_model,
            d_ff=d_ff,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            dropout=dropout,
        )
        
        self.attention_norm = RMSNorm(d_model, eps=norm_eps)
        self.ffn_norm = RMSNorm(d_model, eps=norm_eps)
        
        self.sandwich_norm = sandwich_norm
        if sandwich_norm:
            self.post_attention_norm = RMSNorm(d_model, eps=norm_eps)
            self.post_ffn_norm = RMSNorm(d_model, eps=norm_eps)
    
    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, output_attentions=False, use_cache=False):
        # Attention
        residual = hidden_states
        hidden_states = self.attention_norm(hidden_states)
        
        attn_outputs = self.attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )
        
        hidden_states = attn_outputs[0]
        
        if self.sandwich_norm:
            hidden_states = self.post_attention_norm(hidden_states)
        
        hidden_states = residual + hidden_states
        
        # FFN (MoE)
        residual = hidden_states
        hidden_states = self.ffn_norm(hidden_states)
        hidden_states, aux_loss = self.feed_forward(hidden_states)
        
        if self.sandwich_norm:
            hidden_states = self.post_ffn_norm(hidden_states)
        
        hidden_states = residual + hidden_states
        
        outputs = (hidden_states,)
        if output_attentions:
            outputs += (attn_outputs[1],)
        if use_cache:
            outputs += (attn_outputs[-1],)
        outputs += (aux_loss,)
        
        return outputs


# Import dependencies
from gated_attention_model import TransformerBlock, FeedForward, RMSNorm
import torch.nn.functional as F