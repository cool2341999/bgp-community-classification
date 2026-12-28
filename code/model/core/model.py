"""
model.py — Hybrid model with global and pairwise branches, gating, null embeddings.
All ablation switches are strictly isolated.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ========================= Shared Modules =========================
class SeqAttention(nn.Module):
    """Sequence-level attention pooling over token positions.

    Computes a weighted sum of token embeddings using learned attention scores.
    The token_mask is used to ignore padding positions. When all positions are
    masked, returns a zero vector.
    """
    def __init__(self, hidden_dim: int, temperature: float = 1.0):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)
        self.temperature = temperature

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if mask.sum() == 0:
            return torch.zeros(x.shape[0], x.shape[-1], device=x.device, dtype=x.dtype)
        w = self.attn(x).squeeze(-1)
        w = w.masked_fill(mask == 0, -1e9)
        w = F.softmax(w / self.temperature, dim=-1)
        return (x * w.unsqueeze(-1)).sum(dim=1)


class RelationBiasedMultiheadAttention(nn.Module):
    """Multi-head self-attention with hop-level relation bias injected into scores.

    Two mutually exclusive modes:
    - per_head (use_per_head=True): Each relation type adds a per-head scalar bias
      at the diagonal positions (i, i+1) corresponding to AS-hop adjacency.
    - global (use_global=True): Full relation-pair interaction bias matrix
      (vocab_size^2 entries), added to all attention positions.
    When use_global=True, it takes precedence over per_head (checked at forward-time).
    """
    def __init__(self, hidden_dim: int, num_heads: int, rel_vocab_size: int,
                 use_per_head: bool = True, use_global: bool = False,
                 dropout: float = 0.0):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.use_global = use_global

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

        if use_per_head:
            self.rel_bias = nn.Embedding(rel_vocab_size, num_heads)
        else:
            self.rel_bias = nn.Embedding(rel_vocab_size, 1)

        if use_global:
            self.global_bias = nn.Embedding(rel_vocab_size * rel_vocab_size, num_heads)

    def forward(self, query, key, value, rel_seq, key_padding_mask=None):
        BN, L, H = query.shape

        def reshape(x):
            return x.view(BN, L, self.num_heads, self.head_dim).transpose(1, 2)

        q = reshape(self.q_proj(query))
        k = reshape(self.k_proj(key))
        v = reshape(self.v_proj(value))

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if self.use_global:
            r_i = rel_seq.unsqueeze(-1)
            r_j = rel_seq.unsqueeze(1)
            idx_mat = r_i * self.rel_bias.num_embeddings + r_j
            bias = self.global_bias(idx_mat)
            bias = bias.permute(0, 3, 1, 2)
            scores = scores + bias
        else:
            if L > 1:
                idx = torch.arange(L-1, device=query.device)
                left_rel = rel_seq[:, idx]
                bias_val = self.rel_bias(left_rel)
                if bias_val.dim() == 3 and bias_val.shape[-1] == self.num_heads:
                    bias_val = bias_val.permute(0, 2, 1)
                else:
                    bias_val = bias_val.squeeze(-1).unsqueeze(1)
                bias_mat = torch.zeros(BN, self.num_heads, L, L, device=query.device)
                bias_mat[:, :, idx, idx+1] = bias_val
                bias_mat[:, :, idx+1, idx] = bias_val
                scores = scores + bias_mat

        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(BN, L, H)
        out = self.out_proj(out)
        return out


class PathEncoder(nn.Module):
    """Transformer encoder for a single AS-path sequence.

    Encodes an AS-path as (AS-feature + optional relation-embedding) tokens
    through transformer layers, then pools into a single path embedding via
    attention or mean pooling. When ablate_as_struct is set, AS features are
    zeroed AFTER the token_mask validation so masking is not affected.
    """
    def __init__(self, as_feat_dim: int, rel_vocab_size: int, hidden_dim: int,
                 num_heads: int = 2, num_layers: int = 1,
                 use_rel_bias: bool = True, use_per_head_bias: bool = True,
                 use_global_bias: bool = False, use_seq_attn: bool = True,
                 ablate_relation: bool = False,
                 ablate_as_struct: bool = False,
                 ablate_as_rank: bool = False,
                 attention_temperature: float = 1.0,
                 dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_seq_attn = use_seq_attn
        self.ablate_relation = ablate_relation
        self.ablate_as_struct = ablate_as_struct
        self.ablate_as_rank = ablate_as_rank

        if not ablate_relation:
            self.rel_embed = nn.Embedding(rel_vocab_size, hidden_dim)
            in_extra_dim = hidden_dim
        else:
            self.rel_embed = None
            in_extra_dim = 0

        self.input_proj = nn.Linear(as_feat_dim + in_extra_dim, hidden_dim)

        if use_rel_bias and not ablate_relation:
            self.self_attn = RelationBiasedMultiheadAttention(
                hidden_dim, num_heads, rel_vocab_size,
                use_per_head=use_per_head_bias, use_global=use_global_bias,
                dropout=dropout
            )
        else:
            self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

        if use_seq_attn:
            self.seq_attn = SeqAttention(hidden_dim, temperature=attention_temperature)

    def forward(self, as_feat: torch.Tensor, rel_seq: torch.Tensor, token_mask: torch.Tensor):
        token_mask = token_mask & (as_feat.abs().sum(dim=-1) != 0).long()
        if self.ablate_as_struct:
            as_feat = torch.zeros_like(as_feat)
        if self.ablate_as_rank:
            as_feat = as_feat.clone()
            as_feat[..., 0] = 0.0
        BN, L, D = as_feat.shape

        if not self.ablate_relation:
            rel_emb = self.rel_embed(rel_seq)
            combined = torch.cat([as_feat, rel_emb], dim=-1)
        else:
            combined = as_feat
        x = self.input_proj(combined)

        for _ in range(self.num_layers):
            if isinstance(self.self_attn, RelationBiasedMultiheadAttention):
                attn_out = self.self_attn(x, x, x, rel_seq, key_padding_mask=(token_mask == 0))
            else:
                attn_out, _ = self.self_attn(x, x, x, key_padding_mask=(token_mask == 0))
            x = self.norm1(x + attn_out)
            x = self.norm2(x + self.ffn(x))

        if self.use_seq_attn:
            out = self.seq_attn(x, token_mask)
        else:
            denom = token_mask.sum(dim=1, keepdim=True).clamp(min=1).float()
            out = (x * token_mask.unsqueeze(-1).float()).sum(dim=1) / denom
        return out


class PathAttention(nn.Module):
    """Path-level attention pooling over multiple path embeddings.

    Computes attention weights using both the path embedding and its quality
    features (path length, unique ASN count, provider/peer hop counts).
    Falls back to mean pooling when use_attn=False.
    """
    def __init__(self, hidden_dim: int, quality_dim: int, use_attn: bool = True,
                 temperature: float = 1.0):
        super().__init__()
        self.use_attn = use_attn
        self.temperature = temperature
        if use_attn:
            self.attn = nn.Linear(hidden_dim + quality_dim, 1)

    def forward(self, z_path: torch.Tensor, quality: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.use_attn:
            combined = torch.cat([z_path, quality], dim=-1)
            score = self.attn(combined).squeeze(-1)
            score = score.masked_fill(mask == 0, -1e9)
            weight = F.softmax(score / self.temperature, dim=-1)
        else:
            weight = mask.float() / (mask.sum(dim=1, keepdim=True).clamp(min=1))
        return weight


# ========================= Pairwise Module =========================
def intersect1d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Same as np.intersect1d for 1D tensors."""
    mask = (a.unsqueeze(1) == b).any(dim=1)
    return a[mask]


class PairwiseModule(nn.Module):
    def __init__(self, hidden_dim: int, top_k: int = 8, max_origins: int = 16):
        super().__init__()
        self.top_k = top_k
        self.max_origins = max_origins
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, z_on, w_on, on_mask, origin_on,
                      z_off, w_off, off_mask, origin_off):
        B, N, H = z_on.shape
        device = z_on.device

        # Processed per sample: the number of valid paths and the set of
        # shared origins differ across samples in a batch.
        outputs = []
        has_common_list = []
        density_list = []

        for b in range(B):
            valid_on = (on_mask[b] == 1)
            valid_off = (off_mask[b] == 1)

            if not valid_on.any() or not valid_off.any():
                outputs.append(torch.zeros(H, device=device))
                has_common_list.append(torch.tensor(0.0, device=device))
                density_list.append(torch.tensor(0.0, device=device))
                continue

            zo = z_on[b][valid_on]
            wo = w_on[b][valid_on]
            oo = origin_on[b][valid_on]

            zf = z_off[b][valid_off]
            wf = w_off[b][valid_off]
            of = origin_off[b][valid_off]

            common = intersect1d(oo, of)

            if len(common) == 0:
                outputs.append(torch.zeros(H, device=device))
                has_common_list.append(torch.tensor(0.0, device=device))
                density_list.append(torch.tensor(0.0, device=device))
                continue

            if len(common) > self.max_origins:
                freq = torch.zeros(len(common), device=device)
                for i, o in enumerate(common):
                    freq[i] = (oo == o).sum() + (of == o).sum()
                _, top_idx = torch.topk(freq, self.max_origins)
                common = common[top_idx]

            pair_feats = []
            weights = []

            for o in common:
                idx_on = (oo == o).nonzero(as_tuple=True)[0]
                idx_off = (of == o).nonzero(as_tuple=True)[0]

                if len(idx_on) > self.top_k:
                    idx_on = idx_on[torch.topk(wo[idx_on], self.top_k).indices]
                if len(idx_off) > self.top_k:
                    idx_off = idx_off[torch.topk(wf[idx_off], self.top_k).indices]

                zo_o = zo[idx_on]
                zf_o = zf[idx_off]
                wo_o = wo[idx_on]
                wf_o = wf[idx_off]

                n_on = len(zo_o)
                n_off = len(zf_o)

                z1 = zo_o.unsqueeze(1)          # (n_on, 1, H)
                z2 = zf_o.unsqueeze(0)          # (1, n_off, H)
                z1_exp = z1.expand(-1, n_off, -1)
                z2_exp = z2.expand(n_on, -1, -1)

                diff = z1_exp - z2_exp
                prod = z1_exp * z2_exp
                feat = torch.cat([z1_exp, z2_exp, diff, prod], dim=-1)
                feat = self.mlp(feat)

                w = (wo_o.unsqueeze(1) * wf_o.unsqueeze(0)).reshape(-1)

                pair_feats.append(feat.reshape(-1, H))
                weights.append(w)

            pair_feats = torch.cat(pair_feats, dim=0)
            weights = torch.cat(weights, dim=0)

            w_sum = weights.sum()
            if w_sum > 0:
                w_norm = weights / w_sum
                out = (pair_feats * w_norm.unsqueeze(-1)).sum(dim=0)
                out = F.normalize(out, dim=-1)
                density_val = w_sum
            else:
                out = torch.zeros(H, device=device)
                density_val = torch.tensor(0.0, device=device)

            outputs.append(out)
            has_common_list.append(torch.tensor(1.0, device=device))
            density_list.append(density_val)

        return (torch.stack(outputs),
                torch.stack(has_common_list).unsqueeze(-1),
                torch.stack(density_list).unsqueeze(-1))


# ========================= Unified Hybrid Model =========================
class HybridCommunityModel(nn.Module):
    def __init__(self,
                 as_feat_dim: int,
                 rel_vocab_size: int,
                 hidden_dim: int,
                 num_classes: int,
                 transformer_layers: int = 1,
                 num_heads: int = 2,
                 use_rel_bias: bool = True,
                 use_per_head_bias: bool = True,
                 use_global_bias: bool = False,
                 use_seq_attn: bool = True,
                 use_path_attn: bool = True,
                 use_global_diff: bool = True,
                 use_pairwise_branch: bool = True,
                 pairwise_top_k: int = 8,
                 max_origins_per_sample: int = 16,
                 use_gating: bool = True,
                 gate_hidden_dim: int = 16,
                 gate_fixed_alpha: Optional[float] = None,
                 ablate_as_struct: bool = False,
                 ablate_relation: bool = False,
                 ablate_path_quality: bool = False,
                 ablate_as_rank: bool = False,
                 attention_temperature: float = 1.0,
                 quality_dim: int = 4,
                 dropout: float = 0.3,
                 path_dropout: float = 0.2):
        super().__init__()
        self.path_dropout = path_dropout
        self.use_global_diff = use_global_diff
        self.use_pairwise_branch = use_pairwise_branch
        self.use_gating = use_gating
        self.gate_fixed_alpha = gate_fixed_alpha
        self.ablate_path_quality = ablate_path_quality
        self.hidden_dim = hidden_dim

        # Null embeddings for missing path sets
        self.null_on_emb = nn.Parameter(torch.zeros(hidden_dim))
        self.null_off_emb = nn.Parameter(torch.zeros(hidden_dim))
        nn.init.normal_(self.null_on_emb, 0, 0.02)
        nn.init.normal_(self.null_off_emb, 0, 0.02)

        self.path_encoder = PathEncoder(
            as_feat_dim, rel_vocab_size, hidden_dim,
            num_heads=num_heads, num_layers=transformer_layers,
            use_rel_bias=use_rel_bias, use_per_head_bias=use_per_head_bias,
            use_global_bias=use_global_bias, use_seq_attn=use_seq_attn,
            ablate_relation=ablate_relation,
            ablate_as_struct=ablate_as_struct,
            ablate_as_rank=ablate_as_rank,
            attention_temperature=attention_temperature,
            dropout=dropout
        )
        self.path_attn = PathAttention(hidden_dim, quality_dim, use_attn=use_path_attn,
                                       temperature=attention_temperature)

        if use_pairwise_branch:
            self.pairwise = PairwiseModule(hidden_dim, top_k=pairwise_top_k,
                                           max_origins=max_origins_per_sample)
            if use_gating and gate_hidden_dim > 0:
                self.gate = nn.Sequential(
                    nn.Linear(5, gate_hidden_dim),  # has_common, density, cos, norm_global, norm_pair
                    nn.ReLU(),
                    nn.Linear(gate_hidden_dim, 1),
                    nn.Sigmoid()
                )
            else:
                self.gate = None
        else:
            self.pairwise = None
            self.gate = None

        # ---- Classifier input dimension depends on active branches ----
        # The feature vector composition is deterministic:
        #   Both:  [z_on, z_off, final_diff, has_on, has_off, has_common, density]
        #   Global only: [z_on, z_off, global_diff, has_on, has_off]
        #   Pairwise only: [final_diff, has_on, has_off, has_common, density]
        if use_global_diff and use_pairwise_branch:
            # Full model: z_on, z_off, final_diff, has_on, has_off, has_common, density
            classifier_in_dim = hidden_dim * 3 + 4
        elif use_global_diff:
            # Global only: z_on, z_off, global_diff, has_on, has_off
            classifier_in_dim = hidden_dim * 3 + 2
        elif use_pairwise_branch:
            # Pairwise only: final_diff (pair_diff), has_on, has_off, has_common, density
            classifier_in_dim = hidden_dim + 4
        else:
            # Both disabled (should not be used)
            classifier_in_dim = hidden_dim * 3 + 2

        self.classifier = nn.Sequential(
            nn.Linear(classifier_in_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def _apply_path_dropout(self, as_feat, rel_seq, quality, mask, token_mask, training):
        if not training or self.path_dropout <= 0:
            return as_feat, rel_seq, quality, mask, token_mask
        B, N, L, D = as_feat.shape
        keep = (torch.rand(B, N, 1, device=as_feat.device) > self.path_dropout).float()
        mask = mask * keep.squeeze(-1).long()
        as_feat = as_feat * keep.unsqueeze(-1)
        token_mask = token_mask * keep.long()
        return as_feat, rel_seq, quality, mask, token_mask

    def encode_paths(self, as_feat, rel_seq, token_mask):
        B, N, L, D = as_feat.shape
        BN = B * N
        as_feat_flat = as_feat.view(BN, L, D)
        rel_seq_flat = rel_seq.view(BN, L)
        token_mask_flat = token_mask.view(BN, L)
        path_emb = self.path_encoder(as_feat_flat, rel_seq_flat, token_mask_flat)
        return path_emb.view(B, N, -1)

    def forward(self,
                on_as_feat, on_rel_seq, on_quality, on_mask, on_token_mask, on_origin,
                off_as_feat, off_rel_seq, off_quality, off_mask, off_token_mask, off_origin,
                training=True):
        if self.ablate_path_quality:
            on_quality = torch.zeros_like(on_quality)
            off_quality = torch.zeros_like(off_quality)

        on_as_feat, on_rel_seq, on_quality, on_mask, on_token_mask = self._apply_path_dropout(
            on_as_feat, on_rel_seq, on_quality, on_mask, on_token_mask, training
        )
        off_as_feat, off_rel_seq, off_quality, off_mask, off_token_mask = self._apply_path_dropout(
            off_as_feat, off_rel_seq, off_quality, off_mask, off_token_mask, training
        )

        z_on = self.encode_paths(on_as_feat, on_rel_seq, on_token_mask)
        z_off = self.encode_paths(off_as_feat, off_rel_seq, off_token_mask)

        z_on = F.normalize(z_on, dim=-1)
        z_off = F.normalize(z_off, dim=-1)

        w_on = self.path_attn(z_on, on_quality, on_mask)
        w_off = self.path_attn(z_off, off_quality, off_mask)

        z_on_global_raw = (z_on * w_on.unsqueeze(-1)).sum(dim=1)
        z_off_global_raw = (z_off * w_off.unsqueeze(-1)).sum(dim=1)

        has_on = (on_mask.sum(dim=1) > 0).float().unsqueeze(-1)
        has_off = (off_mask.sum(dim=1) > 0).float().unsqueeze(-1)

        z_on_global = has_on * z_on_global_raw + (1 - has_on) * self.null_on_emb.unsqueeze(0)
        z_off_global = has_off * z_off_global_raw + (1 - has_off) * self.null_off_emb.unsqueeze(0)

        # ---- Global diff ----
        global_diff = torch.zeros_like(z_on_global)
        if self.use_global_diff:
            global_diff = (z_on_global - z_off_global) * (has_on * has_off)

        # ---- Pairwise diff ----
        pair_diff = torch.zeros_like(z_on_global)
        has_common = torch.zeros_like(has_on)
        density = torch.zeros_like(has_on)
        if self.use_pairwise_branch and self.pairwise is not None:
            pair_diff, has_common, density = self.pairwise(
                z_on, w_on, on_mask, on_origin,
                z_off, w_off, off_mask, off_origin
            )

        # ---- Fuse global_diff and pair_diff via gating ----
        # Three modes:
        #   1. Learnable gate (use_gating=True): MLP predicts alpha from
        #      [has_common, density, cos_sim, |global_diff|, |pair_diff|]
        #   2. Fixed alpha (gate_fixed_alpha set): static weighted average
        #   3. Default: 50/50 balanced split when common origins exist
        if self.use_global_diff and self.use_pairwise_branch:
            # Full model: gated fusion
            if self.gate is not None and self.use_gating:
                cos_sim = F.cosine_similarity(global_diff, pair_diff, dim=-1, eps=1e-8).unsqueeze(-1)
                norm_global = global_diff.norm(dim=-1, keepdim=True)
                norm_pair = pair_diff.norm(dim=-1, keepdim=True)
                gate_input = torch.cat([has_common, density, cos_sim, norm_global, norm_pair], dim=-1)
                g = self.gate(gate_input)
                g = g * has_common  # force 0 if no common origin
                final_diff = g * pair_diff + (1 - g) * global_diff
            elif self.gate_fixed_alpha is not None:
                alpha = self.gate_fixed_alpha
                g = has_common * alpha
                final_diff = g * pair_diff + (1 - g) * global_diff
            else:
                g = has_common * 0.5
                final_diff = g * pair_diff + (1 - g) * global_diff
        elif self.use_global_diff:
            final_diff = global_diff
        elif self.use_pairwise_branch:
            final_diff = pair_diff
        else:
            final_diff = torch.zeros_like(z_on_global)

        # ---- Build feature vector with strict isolation ----
        if self.use_global_diff and self.use_pairwise_branch:
            feat = torch.cat([z_on_global, z_off_global, final_diff,
                              has_on, has_off, has_common, density], dim=-1)
        elif self.use_global_diff:
            feat = torch.cat([z_on_global, z_off_global, global_diff,
                              has_on, has_off], dim=-1)
        elif self.use_pairwise_branch:
            # Pairwise only: exclude global aggregation vectors
            feat = torch.cat([final_diff, has_on, has_off, has_common, density], dim=-1)
        else:
            feat = torch.cat([z_on_global, z_off_global, torch.zeros_like(z_on_global),
                              has_on, has_off], dim=-1)

        logits = self.classifier(feat)
        return logits, feat


# ========================= Loss Function =========================
class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        p_t = torch.exp(-ce_loss)
        loss = ((1 - p_t) ** self.gamma) * ce_loss
        return loss.mean()


def build_loss_fn(cfg):
    if cfg.use_focal_loss:
        return FocalLoss(cfg.focal_gamma)
    else:
        return nn.CrossEntropyLoss()