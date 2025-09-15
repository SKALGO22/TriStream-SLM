from transformers.models.deepseek_v2.configuration_deepseek_v2 import DeepseekV2Config

def get_model_config(vocab_size: int, pad_token_id: int) -> DeepseekV2Config:
    """
    Creates a configuration for a dense DeepSeek V2 model with ~116M parameters.
    """
    return DeepseekV2Config(
        vocab_size=vocab_size,
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=12,
        num_attention_heads=12,
        num_key_value_heads=12,
        max_position_embeddings=2048,
        first_k_dense_replace=13,
        num_experts_per_tok=None,
        n_routed_experts=None,
        moe_layer_freq=None,
        pad_token_id=pad_token_id,
        bos_token_id=1,
        eos_token_id=2,
        hidden_act="silu",
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        initializer_range=0.02,
        tie_word_embeddings=False,
    )

