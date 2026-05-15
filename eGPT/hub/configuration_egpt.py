from transformers import PreTrainedConfig


class eGPTConfig(PreTrainedConfig):
    model_type = "egpt"

    def __init__(
        self,
        vocab_size: int = 256,
        dim: int = 768,
        n_layers: int = 12,
        n_heads: int = 12,
        n_kv_heads: int = 12,
        head_dim: int = None,
        ffn_multiplier: float = 4.0,
        multiple_of: int = 256,
        max_seq_len: int = 2048,
        norm_eps: float = 1e-5,
        rope_theta: float = 10000.0,
        weight_tying: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.ffn_multiplier = ffn_multiplier
        self.multiple_of = multiple_of
        self.max_seq_len = max_seq_len
        self.norm_eps = norm_eps
        self.rope_theta = rope_theta
        self.weight_tying = weight_tying
