import torch
import torch.nn as nn
from typing import Optional, Tuple
from transformers.modeling_outputs import BaseModelOutput
from .wavlm_triton_attention import WavLMAttentionTriton

def memory_efficient_encoder_forward(
    encoder_module,
    hidden_states,
    attention_mask=None,
    output_attentions=False,
    output_hidden_states=False,
    return_dict=True,
    layer_weights=None,
):
    """
    Custom forward pass for WavLMEncoder that supports on-the-fly weighted sum accumulation.
    """
    
    # Force output_hidden_states to False if we are optimizing memory with layer_weights
    if layer_weights is not None:
        output_hidden_states = False
        
    all_hidden_states = () if output_hidden_states else None
    all_self_attentions = () if output_attentions else None

    if attention_mask is not None:
        # make sure padded tokens are not attended to
        expand_attention_mask = attention_mask.unsqueeze(-1).repeat(1, 1, hidden_states.shape[2])
        hidden_states[~expand_attention_mask] = 0

    position_embeddings = encoder_module.pos_conv_embed(hidden_states)
    hidden_states = hidden_states + position_embeddings
    
    # Detect StableLayerNorm vs Standard
    is_stable = "StableLayerNorm" in encoder_module.__class__.__name__
    
    if not is_stable:
        hidden_states = encoder_module.layer_norm(hidden_states)
        
    hidden_states = encoder_module.dropout(hidden_states)

    # Weighted Sum Init
    weighted_sum = None
    if layer_weights is not None:
        # layer_weights[0] corresponds to the input of the first layer
        weighted_sum = hidden_states * layer_weights[0].to(hidden_states.dtype).view(1, 1, 1)

    position_bias = None
    
    for i, layer in enumerate(encoder_module.layers):
        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)
        
        # Check if layer accepts 'index' argument
        import inspect
        sig = inspect.signature(layer.forward)
        kwargs = {}
        if 'index' in sig.parameters:
            kwargs['index'] = i
            
        layer_outputs = layer(
            hidden_states,
            attention_mask=attention_mask,
            position_bias=position_bias,
            output_attentions=output_attentions,
            **kwargs
        )
        
        hidden_states, position_bias = layer_outputs[:2]
        
        if layer_weights is not None:
            current_hidden = hidden_states
            # For StableLayerNorm, the last layer output in 'all_hidden_states' is normalized
            # So we must normalize it before adding to sum if it's the last layer
            if is_stable and i == len(encoder_module.layers) - 1:
                current_hidden = encoder_module.layer_norm(current_hidden)
            
            weighted_sum = weighted_sum + current_hidden * layer_weights[i+1].to(current_hidden.dtype).view(1, 1, 1)

        if output_attentions:
            all_self_attentions = all_self_attentions + (layer_outputs[2],)

    if is_stable:
        hidden_states = encoder_module.layer_norm(hidden_states)

    if output_hidden_states:
        all_hidden_states = all_hidden_states + (hidden_states,)

    if layer_weights is not None:
        return BaseModelOutput(
            last_hidden_state=weighted_sum,
            hidden_states=None,
            attentions=all_self_attentions,
        )

    if not return_dict:
        return tuple(v for v in [hidden_states, all_hidden_states, all_self_attentions] if v is not None)
        
    return BaseModelOutput(
        last_hidden_state=hidden_states,
        hidden_states=all_hidden_states,
        attentions=all_self_attentions,
    )

def replace_wavlm_attention(model):
    """
    Replaces WavLMAttention modules with WavLMAttentionTriton in a HuggingFace WavLMModel.
    """
    count = 0
    replacements = []
    
    for name, module in model.named_modules():
        # Check if it's WavLMAttention but NOT our Triton version
        if "WavLMAttention" in module.__class__.__name__ and "Triton" not in module.__class__.__name__:
            # Basic duck typing to ensure it's the attention module
            if hasattr(module, "q_proj") and hasattr(module, "k_proj") and hasattr(module, "v_proj"):
                replacements.append((name, module))

    for name, module in replacements:
        # print(f"Replacing {name} with WavLMAttentionTriton")
        
        # Create new module
        # Note: WavLMAttention in transformers usually takes config, but we can init with kwargs 
        # because the original __init__ signature is (embed_dim, num_heads, ...) in some versions
        # OR it takes config.
        # Based on my inspection: (self, embed_dim: int, num_heads: int, ...)
        
        new_module = WavLMAttentionTriton(
            embed_dim=module.embed_dim,
            num_heads=module.num_heads,
            dropout=module.dropout,
            num_buckets=module.num_buckets,
            max_distance=module.max_distance,
            has_relative_position_bias=hasattr(module, "rel_attn_embed") and module.rel_attn_embed is not None
        )
        
        # Load state dict
        new_module.load_state_dict(module.state_dict())
        new_module.to(module.q_proj.weight.device)
        new_module.to(module.q_proj.weight.dtype)
        
        # Replace in parent
        parent_name, child_name = name.rsplit(".", 1)
        parent = model
        if parent_name:
            for part in parent_name.split("."):
                parent = getattr(parent, part)
        
        setattr(parent, child_name, new_module)
        count += 1
            
    print(f"Replaced {count} attention layers with WavLMAttentionTriton.")

def apply_memory_optimization(model):
    """
    Applies both Attention replacement and O(1) memory encoder forward.
    """
    # 1. Replace Attention
    replace_wavlm_attention(model)
    
    # 2. Patch Encoder Forward
    # Find encoder module
    encoder = None
    if hasattr(model, "encoder"):
        encoder = model.encoder
    elif hasattr(model, "wavlm") and hasattr(model.wavlm, "encoder"):
        encoder = model.wavlm.encoder
        
    if encoder:
        import types
        encoder.forward = types.MethodType(memory_efficient_encoder_forward, encoder)
        print("Patched encoder with memory_efficient_forward.")
    else:
        print("Warning: Could not find encoder module to patch.")
