"""
data_utils.py — Data loading and feature construction.
Supports enhanced path quality, token‑level masks, and path origin.
"""

import re
import json
import random
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score
from torch.utils.data import Dataset


def load_as_relationships(file_path: str) -> dict:
    """Load CAIDA AS relationship file.

    Relation values: -1=c2p (customer-to-provider), 0=peer, 1=p2c (provider-to-customer).
    Clamped to [-2, 2] range. Both (a,b) and (b,a) entries are stored with
    symmetric relation values (r and -r).
    """
    rel_dict = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("|")
            if len(parts) < 3:
                continue
            a, b, r = int(parts[0]), int(parts[1]), int(parts[2])
            r = max(min(r, 2), -2)
            rel_dict[(a, b)] = r
            rel_dict[(b, a)] = -r
    return rel_dict


def load_as_rank_features(file_path: str) -> dict:
    feat_dict = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            asn = int(d["asn"])
            # log1p compresses heavy-tailed distributions typical of Internet topology
            rank = np.log1p(d.get("rank", 0))
            cone = np.log1p(d.get("cone", {}).get("numberAsns", 0))
            deg = d.get("asnDegree", {})
            provider = np.log1p(deg.get("provider", 0))
            customer = np.log1p(deg.get("customer", 0))
            peer = np.log1p(deg.get("peer", 0))
            feat = np.array([rank, cone, provider, customer, peer], dtype=np.float32)
            feat_dict[asn] = feat
    return feat_dict


def parse_path_string(path_str: str, max_len: int) -> list[list[int]]:
    paths = []
    if pd.isna(path_str):
        return paths
    for path_str_item in path_str.split("|"):
        cleaned = re.sub(r"\{[^}]*\}", "", path_str_item).strip()
        if not cleaned:
            continue
        try:
            nodes = list(map(int, cleaned.split()))
        except ValueError:
            continue
        nodes = nodes[::-1][:max_len]
        if len(nodes) >= 2:
            paths.append(nodes)
    return paths


def load_community_paths(file_path: str, max_len: int) -> list[dict]:
    df = pd.read_csv(file_path)
    data = []
    for _, row in df.iterrows():
        comm_str = str(row["community"])
        try:
            community_as = int(comm_str.split(":")[0])
        except (ValueError, IndexError):
            community_as = 0
        data.append({
            "community": comm_str,
            "on_paths": parse_path_string(row.get("on_path_set", ""), max_len),
            "off_paths": parse_path_string(row.get("off_path_set", ""), max_len),
            "community_as": community_as,
        })
    return data


def load_labels(file_path: str, label_col: str) -> tuple[dict, dict]:
    df = pd.read_csv(file_path)
    le = LabelEncoder()
    df["label"] = le.fit_transform(df[label_col])
    label_dict = {}
    for _, row in df.iterrows():
        comm = str(row["community"])
        label_dict[comm] = int(row["label"])
    label_map = {int(i): str(v) for i, v in enumerate(le.classes_)}
    return label_dict, label_map


class FeatureBuilder:
    def __init__(self, rel_dict: dict, as_rank_dict: dict, max_len: int,
                 as_feat_dim: int = 5, use_enhanced_quality: bool = True):
        self.rel = rel_dict
        self.rank = as_rank_dict
        self.max_len = max_len
        self.as_feat_dim = as_feat_dim
        self.use_enhanced_quality = use_enhanced_quality

    def encode(self, path: list[int]):
        """Encode a single AS-path into tensors.

        Returns (as_feat, rel_seq, quality, token_mask, origin) where:
        - as_feat: (L, D) AS-level features from CAIDA rank data
        - rel_seq: (L,) relation type indices {1..5}, 0=padding
        - quality: (Q_dim,) path statistics (length, unique ASNs, optionally provider/peer counts)
        - token_mask: (L,) 1 for valid positions, 0 for padding
        - origin: integer ASN of the first AS in the path
        """
        L = self.max_len
        path_len = len(path)
        origin = path[0] if path else 0

        feat_seq = []
        for asn in path:
            feat = self.rank.get(asn, np.zeros(self.as_feat_dim, dtype=np.float32))
            feat_seq.append(feat)
        while len(feat_seq) < L:
            feat_seq.append(np.zeros(self.as_feat_dim, dtype=np.float32))
        feat_seq = feat_seq[:L]
        as_feat = torch.tensor(np.stack(feat_seq), dtype=torch.float32)

        rel_seq = []
        for i in range(path_len - 1):
            r = self.rel.get((path[i], path[i+1]), 0)
            r_mapped = r + 3  # map {-2,-1,0,1,2} to {1..5}, 0 reserved for padding
            rel_seq.append(r_mapped)
        while len(rel_seq) < L:
            rel_seq.append(0)
        rel_seq = rel_seq[:L]
        rel_tensor = torch.tensor(rel_seq, dtype=torch.long)

        unique = len(set(path))
        quality_list = [np.log1p(path_len), np.log1p(unique)]
        if self.use_enhanced_quality:
            provider_cnt = 0
            peer_cnt = 0
            for i in range(path_len - 1):
                r = self.rel.get((path[i], path[i+1]), 0)
                if r == -1:
                    provider_cnt += 1
                elif r == 0:
                    peer_cnt += 1
            quality_list.extend([np.log1p(provider_cnt), np.log1p(peer_cnt)])
        quality = torch.tensor(quality_list, dtype=torch.float32)

        token_mask = torch.zeros(L, dtype=torch.long)
        token_mask[:path_len] = 1

        return as_feat, rel_tensor, quality, token_mask, origin


def split_dataset(data: list, train_ratio: float, val_ratio: float, test_ratio: float,
                  random_state: int = 42):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    train, temp = train_test_split(data, test_size=1 - train_ratio, random_state=random_state)
    val, test = train_test_split(temp, test_size=test_ratio / (val_ratio + test_ratio), random_state=random_state)
    return train, val, test


# ========================= Shared training utilities =========================

def set_seed(seed: int):
    """Set random seed for reproducibility across random, numpy, torch, and CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sample_paths(paths: list, cfg) -> list:
    """Sample a subset of paths when count exceeds cfg.max_paths_per_comm.

    Sampling strategies (mutually exclusive, validated in Config):
    - random_sampling: uniform random selection
    - topk_sampling: longest paths first
    - default (high-diversity): paths with most unique ASNs first
    """
    if len(paths) <= cfg.max_paths_per_comm:
        return paths
    if cfg.use_random_sampling:
        idx = np.random.choice(len(paths), cfg.max_paths_per_comm, replace=False)
        return [paths[i] for i in idx]
    elif cfg.use_topk_sampling:
        return sorted(paths, key=len, reverse=True)[:cfg.max_paths_per_comm]
    else:
        scored = sorted(paths, key=lambda p: len(set(p)), reverse=True)
        return scored[:cfg.max_paths_per_comm]


class CommunityDataset(Dataset):
    """PyTorch Dataset for BGP community samples.

    Each sample contains two independent sets of AS-paths (on_paths and off_paths).
    Both sets are encoded and padded independently, then stacked as tensors.
    A community with no labeled paths still yields a dummy zero-vector entry.
    """
    def __init__(self, data: list, labels: dict, fb: FeatureBuilder, cfg):
        self.data = [d for d in data if d["community"] in labels]
        self.labels = labels
        self.fb = fb
        self.cfg = cfg

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        d = self.data[idx]
        comm = d["community"]

        on_paths = sample_paths(d["on_paths"], self.cfg)
        off_paths = sample_paths(d["off_paths"], self.cfg)

        def encode_paths(path_list):
            encoded = [self.fb.encode(p) for p in path_list]
            if not encoded:
                dummy_as_feat = torch.zeros(self.cfg.max_path_len, self.cfg.as_feat_dim)
                dummy_rel_seq = torch.zeros(self.cfg.max_path_len, dtype=torch.long)
                dummy_quality = torch.zeros(4 if self.cfg.use_enhanced_quality else 2, dtype=torch.float32)
                dummy_mask = torch.zeros(self.cfg.max_path_len, dtype=torch.long)
                dummy_origin = 0
                encoded = [(dummy_as_feat, dummy_rel_seq, dummy_quality, dummy_mask, dummy_origin)]
            return encoded

        on_enc = encode_paths(on_paths)
        off_enc = encode_paths(off_paths)

        def stack_field(enc_list, field_idx):
            if field_idx == 4:  # origin is a scalar per path
                return torch.tensor([item[4] for item in enc_list], dtype=torch.long)
            return torch.stack([item[field_idx] for item in enc_list])

        return {
            "on_as_feat": stack_field(on_enc, 0),
            "on_rel_seq": stack_field(on_enc, 1),
            "on_quality": stack_field(on_enc, 2),
            "on_token_mask": stack_field(on_enc, 3),
            "on_origin": stack_field(on_enc, 4),
            "off_as_feat": stack_field(off_enc, 0),
            "off_rel_seq": stack_field(off_enc, 1),
            "off_quality": stack_field(off_enc, 2),
            "off_token_mask": stack_field(off_enc, 3),
            "off_origin": stack_field(off_enc, 4),
            "label": torch.tensor(self.labels[comm], dtype=torch.long),
        }


def collate_fn(batch):
    """Custom collate: pads on/off path sets to the maximum count in the batch.

    Each field is padded to (B, max_n, ...) where max_n is the largest
    number of paths for on/off sets separately.
    """
    max_on = max(x["on_as_feat"].shape[0] for x in batch)
    max_off = max(x["off_as_feat"].shape[0] for x in batch)
    L = batch[0]["on_as_feat"].shape[1]
    D = batch[0]["on_as_feat"].shape[2]
    quality_dim = batch[0]["on_quality"].shape[1]
    B_len = len(batch)

    def pad_field(field_name, max_n, dtype=torch.float32):
        if field_name.endswith("_as_feat"):
            shape = (B_len, max_n, L, D)
        elif field_name.endswith("_rel_seq") or field_name.endswith("_token_mask"):
            shape = (B_len, max_n, L)
        elif field_name.endswith("_quality"):
            shape = (B_len, max_n, quality_dim)
        elif field_name.endswith("_origin"):
            shape = (B_len, max_n)
            dtype = torch.long
        else:
            raise ValueError(f"Unknown field {field_name}")
        tensor = torch.zeros(shape, dtype=dtype)
        for i, item in enumerate(batch):
            n = item[field_name].shape[0]
            tensor[i, :n] = item[field_name]
        return tensor

    collated = {
        "on_as_feat": pad_field("on_as_feat", max_on, torch.float32),
        "on_rel_seq": pad_field("on_rel_seq", max_on, torch.long),
        "on_quality": pad_field("on_quality", max_on, torch.float32),
        "on_token_mask": pad_field("on_token_mask", max_on, torch.long),
        "on_origin": pad_field("on_origin", max_on, torch.long),
        "off_as_feat": pad_field("off_as_feat", max_off, torch.float32),
        "off_rel_seq": pad_field("off_rel_seq", max_off, torch.long),
        "off_quality": pad_field("off_quality", max_off, torch.float32),
        "off_token_mask": pad_field("off_token_mask", max_off, torch.long),
        "off_origin": pad_field("off_origin", max_off, torch.long),
        "label": torch.stack([x["label"] for x in batch]),
    }
    # Build path-level masks from token-level masks
    collated["on_mask"] = (collated["on_token_mask"].sum(dim=-1) > 0).long()
    collated["off_mask"] = (collated["off_token_mask"].sum(dim=-1) > 0).long()
    return collated


def forward_batch(model, batch, device, training: bool):
    """Forward a batch through the model, moving all tensors to the correct device."""
    return model(
        batch["on_as_feat"].to(device),
        batch["on_rel_seq"].to(device),
        batch["on_quality"].to(device),
        batch["on_mask"].to(device),
        batch["on_token_mask"].to(device),
        batch["on_origin"].to(device),
        batch["off_as_feat"].to(device),
        batch["off_rel_seq"].to(device),
        batch["off_quality"].to(device),
        batch["off_mask"].to(device),
        batch["off_token_mask"].to(device),
        batch["off_origin"].to(device),
        training=training,
    )


def evaluate(model, loader, device) -> float:
    """Evaluate model on a data loader, returning macro F1 score."""
    model.eval()
    yt, yp = [], []
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            logits, _ = forward_batch(model, batch, device, training=False)
            yt.extend(batch["label"].tolist())
            yp.extend(logits.argmax(dim=1).cpu().tolist())
    return f1_score(yt, yp, average="macro", zero_division=1)


def collect_predictions(model, loader, device):
    """Collect true labels and predicted labels from a data loader.

    Returns (y_true, y_pred) lists for downstream metric computation.
    """
    model.eval()
    yt, yp = [], []
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            logits, _ = forward_batch(model, batch, device, training=False)
            yt.extend(batch["label"].tolist())
            yp.extend(logits.argmax(dim=1).cpu().tolist())
    return yt, yp