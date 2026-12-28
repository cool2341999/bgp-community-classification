from typing import Optional


class Config:
    """
    Unified configuration for BGP community classification (Hybrid model).
    All ablation switches are explicitly defined here.
    """
    # ------------------------------------------------------------------
    # Experiment ID
    # ------------------------------------------------------------------
    experiment_name: str = "baseline"
    seed: int = 42

    # ------------------------------------------------------------------
    # Data paths
    # ------------------------------------------------------------------
    # Root directory holding all input files. Relative paths are resolved
    # against the current working directory, so run the entry scripts from
    # `code/model/`. The trailing separator is required because the file
    # names are appended verbatim by the properties below.
    #
    # Expected layout:
    #   <data_path>/caida_as_rel.txt   AS relationships, "AS1|AS2|rel"
    #   <data_path>/asns.jsonl         CAIDA AS rank / cone / degree features
    #   <data_path>/train.csv          communities with on/off path sets
    #   <data_path>/test.csv           external test set (same schema)
    #   <data_path>/label.csv          "community,category_1"
    data_path: str = "./data/"

    rel_filename: str = "caida_as_rel.txt"
    comm_filename: str = "train.csv"
    test_comm_filename: str = "test.csv"
    label_filename: str = "label.csv"
    as_rank_filename: str = "asns.jsonl"

    # ------------------------------------------------------------------
    # Device
    # ------------------------------------------------------------------
    use_cuda: bool = True
    gpu_id: int = 0            # GPU index; ignored when CUDA is unavailable
    fp16: bool = False         # mixed precision, CUDA only

    # ------------------------------------------------------------------
    # Data settings
    # ------------------------------------------------------------------
    max_path_len: int = 32
    max_paths_per_comm: int = 32
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # ------------------------------------------------------------------
    # Model hyper‑parameters
    # ------------------------------------------------------------------
    hidden_dim: int = 128
    num_classes: int = 2
    label_col: str = "category_1"
    as_feat_dim: int = 5
    rel_vocab_size: int = 6  # categories 1-5 for real relations, 0 reserved for padding

    # ------------------------------------------------------------------
    # Transformer structure
    # ------------------------------------------------------------------
    transformer_layers: int = 2
    num_heads: int = 4

    # ------------------------------------------------------------------
    # Feature ablations
    # ------------------------------------------------------------------
    ablate_as_struct: bool = False
    ablate_relation: bool = False
    ablate_path_quality: bool = False
    ablate_as_rank: bool = False      # zero only the AS-rank dimension (index 0)

    # ------------------------------------------------------------------
    # Relation bias switches (use_per_head and use_global are mutually exclusive)
    # ------------------------------------------------------------------
    use_rel_bias: bool = True
    use_per_head_rel_bias: bool = True
    use_global_rel_bias: bool = False

    # ------------------------------------------------------------------
    # Pooling switches
    # ------------------------------------------------------------------
    use_seq_attn: bool = True          # False -> mean pooling over tokens
    use_path_attn: bool = True         # False -> mean pooling over paths

    # ------------------------------------------------------------------
    # Difference learning (global branch)
    # ------------------------------------------------------------------
    use_global_diff: bool = True       # enable global z_on - z_off feature

    # ------------------------------------------------------------------
    # Path quality enhancement
    # ------------------------------------------------------------------
    use_enhanced_quality: bool = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    epochs: int = 1000
    lr: float = 1e-4
    weight_decay: float = 5e-5
    patience: int = 100
    grad_clip_norm: float = 1.0
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------
    use_focal_loss: bool = True
    focal_gamma: float = 2.0

    # ------------------------------------------------------------------
    # Regularization / Dropout
    # ------------------------------------------------------------------
    dropout_rate: float = 0.3
    path_dropout_rate: float = 0.2

    # ------------------------------------------------------------------
    # Path sampling strategy (mutually exclusive — validated in validate())
    # ------------------------------------------------------------------
    use_random_sampling: bool = False
    use_topk_sampling: bool = False

    # ------------------------------------------------------------------
    # Pairwise branch configuration
    # ------------------------------------------------------------------
    use_pairwise_branch: bool = True   # enable origin‑aware pairwise contrast
    pairwise_top_k: int = 8
    max_origins_per_community: int = 16
    # Gating (fuses global and pairwise branch outputs)
    use_gating: bool = True            # learnable gate between global and pairwise
    gate_hidden_dim: int = 16          # 0 -> fixed fusion
    gate_fixed_alpha: Optional[float] = None  # manual weight when use_gating=False; defaults to 0.5 internally

    # ------------------------------------------------------------------
    # Output paths
    # ------------------------------------------------------------------
    ablation_save_path: str = "ablation_results/"
    plot_save_path: str = "ablation_plots/"

    # ------------------------------------------------------------------
    # Helper properties
    # ------------------------------------------------------------------
    @property
    def rel_path(self) -> str:
        return self.data_path + self.rel_filename

    @property
    def comm_path(self) -> str:
        return self.data_path + self.comm_filename

    @property
    def label_path(self) -> str:
        return self.data_path + self.label_filename

    @property
    def as_rank_path(self) -> str:
        return self.data_path + self.as_rank_filename

    @property
    def test_comm_path(self) -> str:
        return self.data_path + self.test_comm_filename

    # ------------------------------------------------------------------
    # Serialization (for saving/loading config alongside checkpoints)
    # ------------------------------------------------------------------
    _SERIALIZE_FIELDS = [
        "hidden_dim", "num_classes", "label_col", "as_feat_dim", "rel_vocab_size",
        "transformer_layers", "num_heads",
        "ablate_as_struct", "ablate_relation", "ablate_path_quality", "ablate_as_rank",
        "use_rel_bias", "use_per_head_rel_bias", "use_global_rel_bias",
        "use_seq_attn", "use_path_attn", "use_global_diff", "use_enhanced_quality",
        "use_pairwise_branch", "pairwise_top_k", "max_origins_per_community",
        "use_gating", "gate_hidden_dim", "gate_fixed_alpha",
        "max_path_len", "max_paths_per_comm",
        "data_path", "rel_filename", "as_rank_filename",
        "use_focal_loss", "focal_gamma",
        "dropout_rate", "path_dropout_rate", "attention_temperature",
    ]

    def to_dict(self) -> dict:
        """Export model-relevant config fields to a JSON-serializable dict."""
        d = {}
        for k in self._SERIALIZE_FIELDS:
            val = getattr(self, k, None)
            if val is not None:
                d[k] = val
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        """Create a Config instance from a dict (e.g., loaded from JSON)."""
        cfg = cls()
        for k, v in d.items():
            if hasattr(cfg, k) and not isinstance(getattr(cls, k, None), property):
                try:
                    setattr(cfg, k, v)
                except AttributeError:
                    pass
        cfg.validate()
        return cfg

    def validate(self):
        if self.use_random_sampling + self.use_topk_sampling > 1:
            raise ValueError("Only one sampling strategy can be active.")
        # ablating relations implicitly disables all relation bias
        if self.ablate_relation:
            self.use_rel_bias = False
            self.use_per_head_rel_bias = False
            self.use_global_rel_bias = False
        # ablate_as_rank zeroes only the AS-rank dimension (index 0); it is a strict
        # subset of ablate_as_struct (which zeroes all AS features), so the two flags
        # may coexist without conflict.
        # per_head and global relation bias are mutually exclusive
        if self.use_per_head_rel_bias and self.use_global_rel_bias:
            raise ValueError(
                "use_per_head_rel_bias and use_global_rel_bias are mutually exclusive."
            )
        # global bias requires relation bias to be enabled
        if self.use_global_rel_bias and not self.use_rel_bias:
            self.use_rel_bias = True
        if not self.use_rel_bias:
            self.use_per_head_rel_bias = False
            self.use_global_rel_bias = False
        if self.gate_hidden_dim <= 0:
            self.use_gating = False
        # when gating is off and no manual alpha, default to balanced 0.5
        if not self.use_gating and self.gate_fixed_alpha is None:
            self.gate_fixed_alpha = 0.5

    def __repr__(self) -> str:
        lines = [f"Config(experiment={self.experiment_name})"]
        important = [
            "hidden_dim", "transformer_layers", "num_heads",
            "ablate_as_struct", "ablate_relation", "ablate_path_quality",
            "use_rel_bias", "use_per_head_rel_bias", "use_global_rel_bias",
            "use_seq_attn", "use_path_attn", "use_global_diff",
            "use_enhanced_quality", "use_focal_loss", "dropout_rate", "path_dropout_rate",
            "use_pairwise_branch", "pairwise_top_k", "use_gating", "gate_fixed_alpha"
        ]
        for f in important:
            lines.append(f"  {f} = {getattr(self, f)}")
        return "\n".join(lines)
