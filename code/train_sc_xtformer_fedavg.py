# -*- coding: utf-8 -*-
"""

Flower-style FedAvg training script for the Deep xT prediction model.

This script is intentionally standalone. Put it under:

    project_root/code/train_sc-xtformer_fedavg.py



Main idea:
  - Each client is one league by default: comp in {EN, FR, DE, IT, ES}.
  - In every communication round, selected clients receive the global weights.
  - Each selected client trains locally for local_epochs.
  - The server aggregates the returned state_dicts by weighted average, where
    the default weight is the number of local training windows (Flower's
    "num-examples" idea).

This is not a Flower runtime/server implementation. It is a local simulation
that follows Flower FedAvg's core strategy design: configure clients, train
locally, aggregate model arrays weighted by number of examples, and evaluate.

Example 5-client run:

    ./uv run python code/train_sc-xtformer_fedavg.py \
      --clients EN FR DE IT ES \
      --rounds 50 \
      --local-epochs 1 \
      --scaler-mode load \
      --scaler-path configs/sc-xtformer_continuous_scaler.json \
      --output-dir result/SC-xTFormer/fedavg

Main outputs:

    result/SC-xTFormer/fedavg/
      fedavg_config.json
      client_window_summary.csv
      sampled_clients.csv
      client_train_log.csv
      round_metrics.csv
      final_client_test.csv
      global_model_final.pt
      global_model_round_XXX.pt  (optional)
      all_pred.csv               (optional)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.class_weight import compute_class_weight

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


ACTION_TO_ID = {"p": 0, "d": 1, "s": 2, "_": 3}
ID_TO_ACTION = {v: k for k, v in ACTION_TO_ID.items()}
N_ACTIONS = 4
ACT_PAD_ID = 4

N_ZONES = 192
ZONE_PAD_ID = 192

MOVE_IDS = {ACTION_TO_ID["p"], ACTION_TO_ID["d"]}

DEFAULT_CONT_COLS = [
    "deltaT",
    "zone_s",
    "zone_deltay",
    "zone_deltax",
    "zone_sg",
    "zone_thetag",
]

DEFAULT_CLIENTS = ["EN", "FR", "DE", "IT", "ES"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def project_root_from_script() -> Path:
    p = Path(__file__).resolve()
    if p.parent.name in {"code", "code_fedavg"}:
        return p.parent.parent
    return Path.cwd().resolve()


def project_path(root: Path, p: str | Path) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    return root / path


def require_columns(df: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def parse_cont_cols(text: str) -> List[str]:
    cols = [c.strip() for c in text.split(",") if c.strip()]
    if not cols:
        raise ValueError("--cont-cols must contain at least one column")
    return cols


def json_dump(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def scaler_to_dict(scaler: MinMaxScaler, cols: List[str]) -> Dict:
    return {
        "feature_range": list(scaler.feature_range),
        "columns": cols,
        "data_min_": scaler.data_min_.tolist(),
        "data_max_": scaler.data_max_.tolist(),
        "data_range_": scaler.data_range_.tolist(),
        "min_": scaler.min_.tolist(),
        "scale_": scaler.scale_.tolist(),
    }


def clean_continuous_columns_for_one(df: pd.DataFrame, cont_cols: List[str], name: str) -> pd.DataFrame:
    require_columns(df, cont_cols, name)
    out = df.copy()
    for c in cont_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        out[c] = out[c].fillna(0.0)
    return out


def transform_with_scaler_params(
    df: pd.DataFrame,
    scaler_params: Dict,
    cont_cols: List[str],
    clip_scaled: bool = True,
) -> pd.DataFrame:
    out = df.copy()

    if scaler_params["columns"] != cont_cols:
        raise ValueError(
            "Scaler columns do not match cont_cols. "
            f"scaler={scaler_params['columns']}, cont_cols={cont_cols}"
        )

    scale = np.asarray(scaler_params["scale_"], dtype=np.float32)
    min_ = np.asarray(scaler_params["min_"], dtype=np.float32)

    x = out[cont_cols].to_numpy(dtype=np.float32)
    x_scaled = x * scale + min_

    if clip_scaled:
        x_scaled = np.clip(x_scaled, 0.0, 1.0)

    out[cont_cols] = x_scaled
    return out


def fit_or_load_scaler_and_transform_splits(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    cont_cols: List[str],
    scaler_mode: str,
    scaler_path: Path,
    clip_scaled: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    train = clean_continuous_columns_for_one(train, cont_cols, "train")
    valid = clean_continuous_columns_for_one(valid, cont_cols, "valid")
    test = clean_continuous_columns_for_one(test, cont_cols, "test")

    scaler_path.parent.mkdir(parents=True, exist_ok=True)

    if scaler_mode == "fit":
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(train[cont_cols])
        scaler_params = scaler_to_dict(scaler, cont_cols)
        json_dump(scaler_params, scaler_path)
        print(f"Saved continuous-feature scaler to: {scaler_path}")
    elif scaler_mode == "load":
        if not scaler_path.exists():
            raise FileNotFoundError(
                f"Scaler file not found: {scaler_path}. "
                "Run once with --scaler-mode fit, or create the scaler first."
            )
        with open(scaler_path, "r", encoding="utf-8") as f:
            scaler_params = json.load(f)
        print(f"Loaded continuous-feature scaler from: {scaler_path}")
    else:
        raise ValueError(f"Unsupported scaler_mode: {scaler_mode}")

    train = transform_with_scaler_params(train, scaler_params, cont_cols, clip_scaled=clip_scaled)
    valid = transform_with_scaler_params(valid, scaler_params, cont_cols, clip_scaled=clip_scaled)
    test = transform_with_scaler_params(test, scaler_params, cont_cols, clip_scaled=clip_scaled)

    return train, valid, test, scaler_params


def load_split_csv(path: Path, split: str, client_col: str, debug_rows: int = 0) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Split CSV not found: {path}")

    df = pd.read_csv(path)
    if debug_rows and debug_rows > 0:
        df = df.iloc[:debug_rows].copy()

    require_columns(df, ["MID", "PID", "act", "zone", client_col], split)

    df = df.reset_index(drop=True).copy()
    df["split"] = split
    df["row_in_split"] = np.arange(len(df), dtype=np.int64)

    # Action.
    df["act_raw"] = df["act"].astype(str)
    bad_act = ~df["act_raw"].isin(ACTION_TO_ID.keys())
    if bad_act.any():
        bad_values = sorted(df.loc[bad_act, "act_raw"].dropna().unique().tolist())
        raise ValueError(f"{split} has unsupported act values: {bad_values}")
    df["act_id"] = df["act_raw"].map(ACTION_TO_ID).astype(np.int64)

    # Zone: CSV is 1..192, internally use 0..191.
    df["zone"] = pd.to_numeric(df["zone"], errors="coerce")
    if df["zone"].isna().any():
        raise ValueError(f"{split} has NaN/non-numeric zone values")

    bad_zone = ~df["zone"].between(1, N_ZONES)
    if bad_zone.any():
        bad_values = df.loc[bad_zone, "zone"].head(10).tolist()
        raise ValueError(f"{split} has zone values outside 1..{N_ZONES}: {bad_values}")

    df["zone_id"] = df["zone"].astype(np.int64) - 1
    return df


def build_padded_windows_within_possession(
    df: pd.DataFrame,
    split: str,
    window_size: int,
    cont_cols: List[str],
) -> Dict[str, object]:
    """
    Build one sample for every current->target pair inside the same MID/PID.

    For each possession with events idx[0], ..., idx[n-1]:
      target k uses history idx[max(0, k-window_size):k]
      for k = 1, ..., n-1

    If history length < window_size, left pad.
    """
    x_act_chunks: List[np.ndarray] = []
    x_zone_chunks: List[np.ndarray] = []
    x_cont_chunks: List[np.ndarray] = []
    attention_chunks: List[np.ndarray] = []

    y_action: List[int] = []
    y_zone: List[int] = []
    move_mask: List[float] = []

    context_rows: List[Dict] = []
    group_lengths: List[int] = []

    for (mid, pid), g in df.groupby(["MID", "PID"], sort=False):
        idx = g.index.to_numpy(dtype=np.int64)
        n = len(idx)
        group_lengths.append(n)
        if n < 2:
            continue

        acts = df.loc[idx, "act_id"].to_numpy(dtype=np.int64)
        zones = df.loc[idx, "zone_id"].to_numpy(dtype=np.int64)
        cont = df.loc[idx, cont_cols].to_numpy(dtype=np.float32)
        raw_acts = df.loc[idx, "act_raw"].to_numpy()

        for k in range(1, n):
            hist_start = max(0, k - window_size)
            hist_len = k - hist_start
            pad_len = window_size - hist_len

            act_seq = acts[hist_start:k]
            zone_seq = zones[hist_start:k]
            cont_seq = cont[hist_start:k]

            x_act = np.full(window_size, ACT_PAD_ID, dtype=np.int64)
            x_zone = np.full(window_size, ZONE_PAD_ID, dtype=np.int64)
            x_cont = np.zeros((window_size, len(cont_cols)), dtype=np.float32)
            attn = np.zeros(window_size, dtype=np.float32)

            x_act[pad_len:] = act_seq
            x_zone[pad_len:] = zone_seq
            x_cont[pad_len:, :] = cont_seq
            attn[pad_len:] = 1.0

            ya = int(acts[k])
            yz = int(zones[k])

            x_act_chunks.append(x_act)
            x_zone_chunks.append(x_zone)
            x_cont_chunks.append(x_cont)
            attention_chunks.append(attn)

            y_action.append(ya)
            y_zone.append(yz)
            move_mask.append(1.0 if ya in MOVE_IDS else 0.0)

            context_rows.append(
                {
                    "split": split,
                    "MID": mid,
                    "PID": pid,
                    "history_len": int(hist_len),
                    "pad_len": int(pad_len),
                    "start_idx": int(df.loc[idx[hist_start], "row_in_split"]),
                    "current_idx": int(df.loc[idx[k - 1], "row_in_split"]),
                    "target_idx": int(df.loc[idx[k], "row_in_split"]),
                    "current_zone": int(zones[k - 1]),  # 0-indexed
                    "target_zone": yz,                 # 0-indexed
                    "target_act": str(raw_acts[k]),
                }
            )

    if not x_act_chunks:
        raise ValueError(f"No windows created for {split}. Check MID/PID groups")

    group_lengths_arr = np.asarray(group_lengths, dtype=np.int64)

    return {
        "X_act": np.stack(x_act_chunks).astype(np.int64),
        "X_zone": np.stack(x_zone_chunks).astype(np.int64),
        "X_cont": np.stack(x_cont_chunks).astype(np.float32),
        "attention_mask": np.stack(attention_chunks).astype(np.float32),
        "y_action": np.asarray(y_action, dtype=np.int64),
        "y_zone": np.asarray(y_zone, dtype=np.int64),
        "move_mask": np.asarray(move_mask, dtype=np.float32),
        "context": pd.DataFrame(context_rows),
        "group_length_summary": {
            "n_groups": int(len(group_lengths_arr)),
            "mean_len": float(group_lengths_arr.mean()) if len(group_lengths_arr) else 0.0,
            "median_len": float(np.median(group_lengths_arr)) if len(group_lengths_arr) else 0.0,
            "max_len": int(group_lengths_arr.max()) if len(group_lengths_arr) else 0,
        },
    }


class EventWindowDataset(Dataset):
    def __init__(self, arrays: Dict[str, object]):
        self.X_act = torch.as_tensor(arrays["X_act"], dtype=torch.long)
        self.X_zone = torch.as_tensor(arrays["X_zone"], dtype=torch.long)
        self.X_cont = torch.as_tensor(arrays["X_cont"], dtype=torch.float32)
        self.attention_mask = torch.as_tensor(arrays["attention_mask"], dtype=torch.float32)
        self.y_action = torch.as_tensor(arrays["y_action"], dtype=torch.long)
        self.y_zone = torch.as_tensor(arrays["y_zone"], dtype=torch.long)
        self.move_mask = torch.as_tensor(arrays["move_mask"], dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.y_action.shape[0])

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return {
            "X_act": self.X_act[i],
            "X_zone": self.X_zone[i],
            "X_cont": self.X_cont[i],
            "attention_mask": self.attention_mask[i],
            "y_action": self.y_action[i],
            "y_zone": self.y_zone[i],
            "move_mask": self.move_mask[i],
        }


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class TimeAwareZoneActionTransformer(nn.Module):
    """
    Time-aware zone -> action sequential Transformer.

    Input:
      past act, past zone, past continuous features including deltaT

    Prediction structure:
      h = Transformer(history)
      zone_logits = zone_head(h)
      zone_prob = softmax(zone_logits)
      zone_context = zone_prob @ learned_zone_condition_embedding
      action_logits = action_head([h, zone_context])
    """

    def __init__(
        self,
        n_cont: int,
        window_size: int,
        action_emb_dim: int = 8,
        zone_emb_dim: int = 32,
        cont_dim: int = 16,
        d_model: int = 0,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.10,
        zone_condition_dim: int = 32,
    ):
        super().__init__()

        base_dim = action_emb_dim + zone_emb_dim + cont_dim
        if d_model == 0:
            d_model = base_dim
        if d_model % nhead != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")

        self.act_emb = nn.Embedding(N_ACTIONS + 1, action_emb_dim, padding_idx=ACT_PAD_ID)
        self.zone_emb = nn.Embedding(N_ZONES + 1, zone_emb_dim, padding_idx=ZONE_PAD_ID)
        self.cont_proj = nn.Sequential(
            nn.Linear(n_cont, cont_dim),
            nn.ReLU(),
            nn.LayerNorm(cont_dim),
        )

        self.input_proj = nn.Linear(base_dim, d_model) if base_dim != d_model else nn.Identity()
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=window_size, dropout=dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(d_model)

        self.zone_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        self.zone_head = nn.Linear(d_model, N_ZONES)

        self.zone_condition_emb = nn.Embedding(N_ZONES, zone_condition_dim)

        self.action_mlp = nn.Sequential(
            nn.Linear(d_model + zone_condition_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        self.action_head = nn.Linear(d_model, N_ACTIONS)

    def forward(
        self,
        X_act: torch.Tensor,
        X_zone: torch.Tensor,
        X_cont: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        act_e = self.act_emb(X_act)
        zone_e = self.zone_emb(X_zone)
        cont_e = self.cont_proj(X_cont)

        x = torch.cat([act_e, zone_e, cont_e], dim=-1)
        x = self.input_proj(x)
        x = self.pos_encoder(x)

        src_key_padding_mask = attention_mask <= 0.5
        h_seq = self.encoder(x, src_key_padding_mask=src_key_padding_mask)

        # Left padding means the last token is always the latest valid history event.
        h = self.final_norm(h_seq[:, -1, :])

        zone_h = self.zone_mlp(h)
        zone_logits = self.zone_head(zone_h)
        zone_prob = F.softmax(zone_logits, dim=-1)

        zone_context = zone_prob @ self.zone_condition_emb.weight

        action_h = self.action_mlp(torch.cat([h, zone_context], dim=-1))
        action_logits = self.action_head(action_h)

        return {
            "zone_logits": zone_logits,
            "action_logits": action_logits,
        }


def build_action_weights(
    y_train: np.ndarray,
    use_weights: bool,
    dribble_weight: float,
    pass_weight: float,
    end_weight: float,
    shot_weight: float,
) -> Optional[torch.Tensor]:
    if not use_weights:
        return None

    classes_present = np.unique(y_train)
    weights_present = compute_class_weight(
        class_weight="balanced",
        classes=classes_present,
        y=y_train,
    )

    weights = np.ones(N_ACTIONS, dtype=np.float32)
    for c, w in zip(classes_present, weights_present):
        weights[int(c)] = float(w)

    weights[ACTION_TO_ID["p"]] *= pass_weight
    weights[ACTION_TO_ID["d"]] *= dribble_weight
    weights[ACTION_TO_ID["s"]] *= shot_weight
    weights[ACTION_TO_ID["_"]] *= end_weight
    return torch.as_tensor(weights, dtype=torch.float32)


def build_zone_weights(
    y_zone_train: np.ndarray,
    move_mask_train: np.ndarray,
    use_weights: bool,
    zone_loss_on: str,
) -> Optional[torch.Tensor]:
    if not use_weights:
        return None

    if zone_loss_on == "move":
        y = y_zone_train[move_mask_train > 0.5]
    else:
        y = y_zone_train

    if len(y) == 0:
        return None

    classes_present = np.unique(y)
    weights_present = compute_class_weight(
        class_weight="balanced",
        classes=classes_present,
        y=y,
    )

    weights = np.ones(N_ZONES, dtype=np.float32)
    for c, w in zip(classes_present, weights_present):
        weights[int(c)] = float(w)
    return torch.as_tensor(weights, dtype=torch.float32)


def build_common_loss_weights(
    client_data: Dict[str, Dict[str, Dict[str, object]]],
    use_action_class_weight: bool,
    use_zone_class_weight: bool,
    dribble_weight: float,
    pass_weight: float,
    end_weight: float,
    shot_weight: float,
    zone_loss_on: str,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Build class weights from the union of all client train windows.

    Important for FedAvg: if class weights are used, they should be common
    across clients. The default and recommended setting is to disable them.
    """
    y_action_all = []
    y_zone_all = []
    move_mask_all = []
    for cdata in client_data.values():
        tr = cdata["train"]
        y_action_all.append(tr["y_action"])
        y_zone_all.append(tr["y_zone"])
        move_mask_all.append(tr["move_mask"])

    y_action = np.concatenate(y_action_all, axis=0)
    y_zone = np.concatenate(y_zone_all, axis=0)
    move_mask = np.concatenate(move_mask_all, axis=0)

    action_weight = build_action_weights(
        y_train=y_action,
        use_weights=use_action_class_weight,
        dribble_weight=dribble_weight,
        pass_weight=pass_weight,
        end_weight=end_weight,
        shot_weight=shot_weight,
    )
    zone_weight = build_zone_weights(
        y_zone_train=y_zone,
        move_mask_train=move_mask,
        use_weights=use_zone_class_weight,
        zone_loss_on=zone_loss_on,
    )
    return action_weight, zone_weight


def compute_loss(
    out: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    action_weight_tensor: Optional[torch.Tensor],
    zone_weight_tensor: Optional[torch.Tensor],
    zone_loss_on: str,
    w_action: float,
    w_zone: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    y_action = batch["y_action"]
    y_zone = batch["y_zone"]
    move_mask = batch["move_mask"] > 0.5

    action_loss = F.cross_entropy(
        out["action_logits"],
        y_action,
        weight=action_weight_tensor,
        reduction="mean",
    )

    zone_loss_each = F.cross_entropy(
        out["zone_logits"],
        y_zone,
        weight=zone_weight_tensor,
        reduction="none",
    )

    if zone_loss_on == "move":
        if move_mask.any():
            zone_loss = zone_loss_each[move_mask].mean()
        else:
            zone_loss = zone_loss_each.mean() * 0.0
    elif zone_loss_on == "all":
        zone_loss = zone_loss_each.mean()
    else:
        raise ValueError(f"Unsupported zone_loss_on: {zone_loss_on}")

    total_loss = w_action * action_loss + w_zone * zone_loss
    return total_loss, zone_loss, action_loss


def batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def metrics_from_probs(
    action_prob: np.ndarray,
    zone_prob: np.ndarray,
    y_action: np.ndarray,
    y_zone: np.ndarray,
    move_mask: np.ndarray,
) -> Dict[str, float]:
    eps = 1e-12
    action_pred = action_prob.argmax(axis=1)

    out: Dict[str, float] = {}
    out["action_acc"] = float((action_pred == y_action).mean())
    out["action_nll"] = float(
        -np.log(np.clip(action_prob[np.arange(len(y_action)), y_action], eps, 1.0)).mean()
    )

    move = move_mask > 0.5
    out["n_samples"] = int(len(y_action))
    out["n_move_samples"] = int(move.sum())

    if move.sum() > 0:
        zp = zone_prob[move]
        yz = y_zone[move]
        top1 = zp.argmax(axis=1)
        top5 = np.argsort(-zp, axis=1)[:, :5]
        top10 = np.argsort(-zp, axis=1)[:, :10]

        out["zone_top1_acc_move"] = float((top1 == yz).mean())
        out["zone_top5_acc_move"] = float(np.mean([yz[i] in top5[i] for i in range(len(yz))]))
        out["zone_top10_acc_move"] = float(np.mean([yz[i] in top10[i] for i in range(len(yz))]))
        out["zone_nll_move"] = float(-np.log(np.clip(zp[np.arange(len(yz)), yz], eps, 1.0)).mean())
    else:
        out["zone_top1_acc_move"] = np.nan
        out["zone_top5_acc_move"] = np.nan
        out["zone_top10_acc_move"] = np.nan
        out["zone_nll_move"] = np.nan

    return out


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimiser: Optional[torch.optim.Optimizer],
    action_weight_tensor: Optional[torch.Tensor],
    zone_weight_tensor: Optional[torch.Tensor],
    zone_loss_on: str,
    w_action: float,
    w_zone: float,
) -> Dict[str, float]:
    is_train = optimiser is not None
    model.train(is_train)

    total_loss_sum = 0.0
    zone_loss_sum = 0.0
    action_loss_sum = 0.0
    n_batches = 0

    action_probs: List[np.ndarray] = []
    zone_probs: List[np.ndarray] = []
    y_action_chunks: List[np.ndarray] = []
    y_zone_chunks: List[np.ndarray] = []
    move_mask_chunks: List[np.ndarray] = []

    for batch in loader:
        batch = batch_to_device(batch, device)

        if is_train:
            optimiser.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            out = model(batch["X_act"], batch["X_zone"], batch["X_cont"], batch["attention_mask"])
            loss, zone_loss, action_loss = compute_loss(
                out=out,
                batch=batch,
                action_weight_tensor=action_weight_tensor,
                zone_weight_tensor=zone_weight_tensor,
                zone_loss_on=zone_loss_on,
                w_action=w_action,
                w_zone=w_zone,
            )
            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimiser.step()

        total_loss_sum += float(loss.detach().cpu().item())
        zone_loss_sum += float(zone_loss.detach().cpu().item())
        action_loss_sum += float(action_loss.detach().cpu().item())
        n_batches += 1

        action_probs.append(F.softmax(out["action_logits"].detach(), dim=1).cpu().numpy())
        zone_probs.append(F.softmax(out["zone_logits"].detach(), dim=1).cpu().numpy())
        y_action_chunks.append(batch["y_action"].detach().cpu().numpy())
        y_zone_chunks.append(batch["y_zone"].detach().cpu().numpy())
        move_mask_chunks.append(batch["move_mask"].detach().cpu().numpy())

    action_prob = np.concatenate(action_probs, axis=0)
    zone_prob = np.concatenate(zone_probs, axis=0)
    y_action = np.concatenate(y_action_chunks, axis=0)
    y_zone = np.concatenate(y_zone_chunks, axis=0)
    move_mask = np.concatenate(move_mask_chunks, axis=0)

    metrics = metrics_from_probs(action_prob, zone_prob, y_action, y_zone, move_mask)
    metrics.update(
        {
            "loss": total_loss_sum / max(n_batches, 1),
            "zone_loss": zone_loss_sum / max(n_batches, 1),
            "action_loss": action_loss_sum / max(n_batches, 1),
        }
    )
    return metrics


@torch.no_grad()
def predict_arrays(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    model.eval()

    action_probs: List[np.ndarray] = []
    zone_probs: List[np.ndarray] = []
    y_action: List[np.ndarray] = []
    y_zone: List[np.ndarray] = []
    move_mask: List[np.ndarray] = []

    for batch in loader:
        batch = batch_to_device(batch, device)
        out = model(batch["X_act"], batch["X_zone"], batch["X_cont"], batch["attention_mask"])

        action_probs.append(F.softmax(out["action_logits"], dim=1).cpu().numpy())
        zone_probs.append(F.softmax(out["zone_logits"], dim=1).cpu().numpy())

        y_action.append(batch["y_action"].cpu().numpy())
        y_zone.append(batch["y_zone"].cpu().numpy())
        move_mask.append(batch["move_mask"].cpu().numpy())

    pred = {
        "action_prob": np.concatenate(action_probs, axis=0),
        "zone_prob": np.concatenate(zone_probs, axis=0),
    }
    y = {
        "y_action": np.concatenate(y_action, axis=0),
        "y_zone": np.concatenate(y_zone, axis=0),
        "move_mask": np.concatenate(move_mask, axis=0),
    }
    return pred, y


@dataclass
class ModelArgs:
    n_cont: int
    window_size: int
    action_emb_dim: int
    zone_emb_dim: int
    cont_dim: int
    d_model: int
    nhead: int
    num_layers: int
    dim_feedforward: int
    dropout: float
    zone_condition_dim: int


def create_model(model_args: ModelArgs, device: torch.device) -> TimeAwareZoneActionTransformer:
    return TimeAwareZoneActionTransformer(**asdict(model_args)).to(device)


def cpu_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def select_fit_clients(
    clients: Sequence[str],
    server_round: int,
    fraction_fit: float,
    min_fit_clients: int,
    seed: int,
) -> List[str]:
    n_available = len(clients)
    if n_available == 0:
        raise ValueError("No clients available.")
    if min_fit_clients > n_available:
        raise ValueError(
            f"min_fit_clients={min_fit_clients} is larger than available clients={n_available}."
        )

    n_by_fraction = int(math.ceil(fraction_fit * n_available))
    n_sample = max(min_fit_clients, n_by_fraction)
    n_sample = min(n_sample, n_available)

    if n_sample == n_available:
        return list(clients)

    rng = random.Random(seed + server_round)
    selected = rng.sample(list(clients), n_sample)
    # Keep the user-provided client order for deterministic output readability.
    selected_set = set(selected)
    return [c for c in clients if c in selected_set]


def fedavg_state_dicts(
    client_states: Sequence[Dict[str, torch.Tensor]],
    client_weights: Sequence[int | float],
) -> Dict[str, torch.Tensor]:
    """
    Weighted average of model state_dicts.

    This mirrors Flower FedAvg's central aggregation idea: client model arrays
    are averaged using a weighting key, here the local number of train windows.
    """
    if len(client_states) == 0:
        raise ValueError("No client states to aggregate.")
    if len(client_states) != len(client_weights):
        raise ValueError("client_states and client_weights must have the same length.")

    total_weight = float(sum(client_weights))
    if total_weight <= 0:
        raise ValueError("Total FedAvg weight must be positive.")

    keys = list(client_states[0].keys())
    avg_state: Dict[str, torch.Tensor] = {}

    for key in keys:
        tensors = [state[key] for state in client_states]
        first = tensors[0]

        if not torch.is_floating_point(first):
            # There should not be integer trainable parameters, but preserve buffers if any.
            avg_state[key] = first.clone()
            continue

        acc = torch.zeros_like(first, dtype=torch.float32)
        for tensor, weight in zip(tensors, client_weights):
            acc += tensor.to(dtype=torch.float32) * (float(weight) / total_weight)
        avg_state[key] = acc.to(dtype=first.dtype)

    return avg_state


def weighted_average_metric_rows(rows: List[Dict], split: str, round_id: int) -> List[Dict]:
    if not rows:
        return []

    metric_keys = [
        "loss",
        "zone_loss",
        "action_loss",
        "action_acc",
        "action_nll",
        "zone_top1_acc_move",
        "zone_top5_acc_move",
        "zone_top10_acc_move",
        "zone_nll_move",
    ]
    out_rows = []

    # Weighted by n_samples, Flower-style metric aggregation.
    total_n = sum(float(r.get("n_samples", 0)) for r in rows)
    weighted = {
        "round": round_id,
        "split": split,
        "client": "ALL_WEIGHTED",
        "n_samples": int(total_n),
        "n_move_samples": int(sum(float(r.get("n_move_samples", 0)) for r in rows)),
        "aggregation": "weighted_by_n_samples",
    }
    for k in metric_keys:
        vals = [(float(r[k]), float(r.get("n_samples", 0))) for r in rows if k in r and pd.notna(r[k])]
        if vals and total_n > 0:
            weighted[k] = sum(v * w for v, w in vals) / total_n
        else:
            weighted[k] = np.nan
    out_rows.append(weighted)

    # Macro average across clients.
    macro = {
        "round": round_id,
        "split": split,
        "client": "ALL_MACRO",
        "n_samples": int(total_n),
        "n_move_samples": int(sum(float(r.get("n_move_samples", 0)) for r in rows)),
        "aggregation": "macro_client_average",
    }
    for k in metric_keys:
        vals = [float(r[k]) for r in rows if k in r and pd.notna(r[k])]
        macro[k] = float(np.mean(vals)) if vals else np.nan
    out_rows.append(macro)

    return out_rows


def make_loader(
    arrays: Dict[str, object],
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    return DataLoader(
        EventWindowDataset(arrays),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=pin_memory,
    )


def local_train_one_client(
    client: str,
    global_state: Dict[str, torch.Tensor],
    client_train_arrays: Dict[str, object],
    model_args: ModelArgs,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    local_epochs: int,
    lr: float,
    weight_decay: float,
    action_weight_tensor: Optional[torch.Tensor],
    zone_weight_tensor: Optional[torch.Tensor],
    zone_loss_on: str,
    w_action: float,
    w_zone: float,
    pin_memory: bool,
) -> Tuple[Dict[str, torch.Tensor], int, List[Dict]]:
    model = create_model(model_args, device)
    model.load_state_dict(global_state)

    action_weight_device = action_weight_tensor.to(device) if action_weight_tensor is not None else None
    zone_weight_device = zone_weight_tensor.to(device) if zone_weight_tensor is not None else None

    loader = make_loader(
        client_train_arrays,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_logs = []
    for local_epoch in range(1, local_epochs + 1):
        metrics = run_epoch(
            model=model,
            loader=loader,
            device=device,
            optimiser=optimiser,
            action_weight_tensor=action_weight_device,
            zone_weight_tensor=zone_weight_device,
            zone_loss_on=zone_loss_on,
            w_action=w_action,
            w_zone=w_zone,
        )
        train_logs.append({"client": client, "local_epoch": local_epoch, **metrics})

    n_examples = int(len(client_train_arrays["y_action"]))
    return cpu_state_dict(model), n_examples, train_logs


@torch.no_grad()
def evaluate_model_on_clients(
    model: nn.Module,
    client_data: Dict[str, Dict[str, Dict[str, object]]],
    clients: Sequence[str],
    split: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    action_weight_tensor: Optional[torch.Tensor],
    zone_weight_tensor: Optional[torch.Tensor],
    zone_loss_on: str,
    w_action: float,
    w_zone: float,
    pin_memory: bool,
    round_id: int,
) -> List[Dict]:
    action_weight_device = action_weight_tensor.to(device) if action_weight_tensor is not None else None
    zone_weight_device = zone_weight_tensor.to(device) if zone_weight_tensor is not None else None

    rows: List[Dict] = []
    for client in clients:
        arrays = client_data[client].get(split)
        if arrays is None:
            continue
        loader = make_loader(
            arrays,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        metrics = run_epoch(
            model=model,
            loader=loader,
            device=device,
            optimiser=None,
            action_weight_tensor=action_weight_device,
            zone_weight_tensor=zone_weight_device,
            zone_loss_on=zone_loss_on,
            w_action=w_action,
            w_zone=w_zone,
        )
        rows.append(
            {
                "round": round_id,
                "split": split,
                "client": client,
                "aggregation": "client",
                **metrics,
            }
        )

    rows.extend(weighted_average_metric_rows(rows, split=split, round_id=round_id))
    return rows


def save_all_predictions(
    out_path: Path,
    client_data: Dict[str, Dict[str, Dict[str, object]]],
    clients: Sequence[str],
    splits: Sequence[str],
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> None:
    frames: List[pd.DataFrame] = []

    for client in clients:
        for split in splits:
            arrays = client_data[client].get(split)
            if arrays is None:
                continue

            loader = make_loader(
                arrays,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
            pred, _ = predict_arrays(model, loader, device)

            ctx = arrays["context"].reset_index(drop=True).copy()
            ctx["client"] = client
            ctx["current_zone"] = ctx["current_zone"].astype(int) + 1
            ctx["target_zone"] = ctx["target_zone"].astype(int) + 1

            action_prob = pred["action_prob"]
            zone_prob = pred["zone_prob"]

            ctx["act_prob_p"] = action_prob[:, ACTION_TO_ID["p"]]
            ctx["act_prob_d"] = action_prob[:, ACTION_TO_ID["d"]]
            ctx["act_prob_s"] = action_prob[:, ACTION_TO_ID["s"]]
            ctx["act_prob__"] = action_prob[:, ACTION_TO_ID["_"]]

            zone_cols = [f"zone_prob_{i}" for i in range(N_ZONES)]
            zdf = pd.DataFrame(zone_prob, columns=zone_cols)
            frames.append(pd.concat([ctx, zdf], axis=1))

    if frames:
        all_pred = pd.concat(frames, ignore_index=True)
        all_pred.to_csv(out_path, index=False)
    else:
        pd.DataFrame().to_csv(out_path, index=False)


def available_clients_from_data(train: pd.DataFrame, client_col: str) -> List[str]:
    values = sorted(train[client_col].dropna().astype(str).unique().tolist())
    return values


def build_client_data(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    clients: Sequence[str],
    client_col: str,
    window_size: int,
    cont_cols: List[str],
    out_dir: Path,
) -> Dict[str, Dict[str, Dict[str, object]]]:
    client_data: Dict[str, Dict[str, Dict[str, object]]] = {}
    summary_rows = []

    split_dfs = {"train": train, "valid": valid, "test": test}

    for client in clients:
        client_data[client] = {}
        for split, df_split in split_dfs.items():
            sub = df_split[df_split[client_col].astype(str) == str(client)].copy()
            if len(sub) == 0:
                print(f"WARNING: client={client}, split={split} has zero rows; skipping.")
                summary_rows.append(
                    {
                        "client": client,
                        "split": split,
                        "n_rows": 0,
                        "n_windows": 0,
                        "n_move_targets": 0,
                        "mean_history_len": np.nan,
                        "share_padded_windows": np.nan,
                    }
                )
                continue

            arrays = build_padded_windows_within_possession(sub, split, window_size, cont_cols)
            client_data[client][split] = arrays

            context = arrays["context"]
            summary_rows.append(
                {
                    "client": client,
                    "split": split,
                    "n_rows": int(len(sub)),
                    "n_windows": int(len(arrays["y_action"])),
                    "n_move_targets": int((arrays["move_mask"] > 0.5).sum()),
                    "mean_history_len": float(context["history_len"].mean()),
                    "median_history_len": float(context["history_len"].median()),
                    "share_padded_windows": float((context["pad_len"] > 0).mean()),
                    **{f"group_{k}": v for k, v in arrays["group_length_summary"].items()},
                }
            )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "client_window_summary.csv", index=False)

    missing_train = [c for c in clients if "train" not in client_data[c]]
    if missing_train:
        raise ValueError(f"These clients have no train windows: {missing_train}")

    return client_data


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Flower-style FedAvg for SC-xTFormer model.")

    ap.add_argument("--processed-dir", type=str, default="processed_data")
    ap.add_argument("--output-dir", type=str, default="result/SC-xTFormer/fedavg")
    ap.add_argument("--client-col", type=str, default="comp")
    ap.add_argument("--clients", nargs="*", default=None, help="Client IDs. Default: all client_col values in train.csv.")

    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--fraction-fit", type=float, default=1.0)
    ap.add_argument("--min-fit-clients", type=int, default=2)

    ap.add_argument("--window-size", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--pin-memory", action="store_true")

    ap.add_argument("--cont-cols", type=str, default=",".join(DEFAULT_CONT_COLS))
    ap.add_argument("--scaler-mode", choices=["fit", "load"], default="load")
    ap.add_argument("--scaler-path", type=str, default="configs/sc-xtformer_continuous_scaler.json")
    ap.add_argument("--no-clip-scaled-cont", dest="clip_scaled_cont", action="store_false")
    ap.set_defaults(clip_scaled_cont=True)

    ap.add_argument("--action-emb-dim", type=int, default=8)
    ap.add_argument("--zone-emb-dim", type=int, default=32)
    ap.add_argument("--cont-dim", type=int, default=16)
    ap.add_argument("--d-model", type=int, default=0)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--dim-feedforward", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--zone-condition-dim", type=int, default=32)

    ap.add_argument("--zone-loss-on", choices=["move", "all"], default="move")
    ap.add_argument("--w-action", type=float, default=1.0)
    ap.add_argument("--w-zone", type=float, default=1.0)

    # Default is OFF. If enabled, weights are computed once from the union of all client train windows.
    ap.add_argument("--use-action-class-weight", action="store_true")
    ap.add_argument("--use-zone-class-weight", action="store_true")
    ap.add_argument("--pass-weight", type=float, default=1.0)
    ap.add_argument("--dribble-weight", type=float, default=1.18)
    ap.add_argument("--shot-weight", type=float, default=1.0)
    ap.add_argument("--end-weight", type=float, default=1.0)

    ap.add_argument("--eval-valid-every", type=int, default=1, help="Evaluate valid every N rounds. 0 disables.")
    ap.add_argument("--eval-test-every", type=int, default=0, help="Evaluate test every N rounds. 0 means final only.")
    ap.add_argument("--evaluate-initial", action="store_true", help="Evaluate round 0 initial global model.")

    ap.add_argument("--save-checkpoint-every", type=int, default=0, help="Save global model every N rounds. 0 disables round checkpoints.")
    ap.add_argument("--save-final-predictions", action="store_true", help="Save all_pred.csv from final global model.")
    ap.add_argument("--prediction-splits", nargs="*", default=["train", "valid", "test"])

    ap.add_argument("--debug-train-rows", type=int, default=0)
    ap.add_argument("--debug-valid-rows", type=int, default=0)
    ap.add_argument("--debug-test-rows", type=int, default=0)

    return ap.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    root = project_root_from_script()
    processed_dir = project_path(root, args.processed_dir)
    out_dir = project_path(root, args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cont_cols = parse_cont_cols(args.cont_cols)
    scaler_path = project_path(root, args.scaler_path)

    print("Project root:", root)
    print("Output dir:", out_dir)
    print("Loading splits")
    train = load_split_csv(processed_dir / "train.csv", "train", args.client_col, args.debug_train_rows)
    valid = load_split_csv(processed_dir / "valid.csv", "valid", args.client_col, args.debug_valid_rows)
    test = load_split_csv(processed_dir / "test.csv", "test", args.client_col, args.debug_test_rows)

    if args.clients is None or len(args.clients) == 0:
        clients = available_clients_from_data(train, args.client_col)
    else:
        clients = [str(c) for c in args.clients]

    if not clients:
        raise ValueError("No clients selected.")

    if args.min_fit_clients > len(clients):
        raise ValueError(
            f"--min-fit-clients={args.min_fit_clients} is larger than selected clients={len(clients)}."
        )

    print("Selected clients:", clients)

    print("Preparing common continuous feature scaler")
    train, valid, test, scaler_params = fit_or_load_scaler_and_transform_splits(
        train=train,
        valid=valid,
        test=test,
        cont_cols=cont_cols,
        scaler_mode=args.scaler_mode,
        scaler_path=scaler_path,
        clip_scaled=args.clip_scaled_cont,
    )

    print("Building client window arrays")
    client_data = build_client_data(
        train=train,
        valid=valid,
        test=test,
        clients=clients,
        client_col=args.client_col,
        window_size=args.window_size,
        cont_cols=cont_cols,
        out_dir=out_dir,
    )

    model_args = ModelArgs(
        n_cont=len(cont_cols),
        window_size=args.window_size,
        action_emb_dim=args.action_emb_dim,
        zone_emb_dim=args.zone_emb_dim,
        cont_dim=args.cont_dim,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        zone_condition_dim=args.zone_condition_dim,
    )

    device = torch.device(args.device)
    print("Device:", device)
    print("Creating initial global model")
    global_model = create_model(model_args, device)
    global_state = cpu_state_dict(global_model)

    action_weight_tensor, zone_weight_tensor = build_common_loss_weights(
        client_data=client_data,
        use_action_class_weight=args.use_action_class_weight,
        use_zone_class_weight=args.use_zone_class_weight,
        dribble_weight=args.dribble_weight,
        pass_weight=args.pass_weight,
        end_weight=args.end_weight,
        shot_weight=args.shot_weight,
        zone_loss_on=args.zone_loss_on,
    )

    if action_weight_tensor is not None:
        print("Using common action class weights:", action_weight_tensor.tolist())
    else:
        print("Action class weights: disabled")

    if zone_weight_tensor is not None:
        print("Using common zone class weights")
    else:
        print("Zone class weights: disabled")

    config = {
        "script": "code/train_sc-xtformer_fedavg.py",
        "fedavg_reference": "Flower-style FedAvg local simulation",
        "clients": clients,
        "client_col": args.client_col,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "fraction_fit": args.fraction_fit,
        "min_fit_clients": args.min_fit_clients,
        "weighting_key": "num_train_windows",
        "processed_dir": str(processed_dir),
        "output_dir": str(out_dir),
        "scaler_mode": args.scaler_mode,
        "scaler_path": str(scaler_path),
        "scaler": scaler_params,
        "cont_cols": cont_cols,
        "action_to_id": ACTION_TO_ID,
        "act_pad_id": ACT_PAD_ID,
        "zone_pad_id": ZONE_PAD_ID,
        "model_args": asdict(model_args),
        "optimizer": {"name": "AdamW", "lr": args.lr, "weight_decay": args.weight_decay},
        "loss": {"zone_loss_on": args.zone_loss_on, "w_action": args.w_action, "w_zone": args.w_zone},
        "seed": args.seed,
        "device": str(device),
        "use_action_class_weight": bool(args.use_action_class_weight),
        "use_zone_class_weight": bool(args.use_zone_class_weight),
    }
    json_dump(config, out_dir / "fedavg_config.json")

    sampled_rows: List[Dict] = []
    train_log_rows: List[Dict] = []
    metric_rows: List[Dict] = []

    # Optional round 0 evaluation.
    if args.evaluate_initial:
        global_model.load_state_dict(global_state)
        for split in ["valid", "test"]:
            rows = evaluate_model_on_clients(
                model=global_model,
                client_data=client_data,
                clients=clients,
                split=split,
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                action_weight_tensor=action_weight_tensor,
                zone_weight_tensor=zone_weight_tensor,
                zone_loss_on=args.zone_loss_on,
                w_action=args.w_action,
                w_zone=args.w_zone,
                pin_memory=args.pin_memory,
                round_id=0,
            )
            metric_rows.extend(rows)
        pd.DataFrame(metric_rows).to_csv(out_dir / "round_metrics.csv", index=False)

    print("Starting FedAvg")
    start_time = time.time()

    for server_round in range(1, args.rounds + 1):
        round_start = time.time()
        selected_clients = select_fit_clients(
            clients=clients,
            server_round=server_round,
            fraction_fit=args.fraction_fit,
            min_fit_clients=args.min_fit_clients,
            seed=args.seed,
        )

        print(f"\nRound {server_round:03d}/{args.rounds:03d} selected clients: {selected_clients}")
        for client in selected_clients:
            sampled_rows.append({"round": server_round, "client": client})

        client_states = []
        client_weights = []

        for client in selected_clients:
            print(f"  Local train client={client}")
            state, n_examples, logs = local_train_one_client(
                client=client,
                global_state=global_state,
                client_train_arrays=client_data[client]["train"],
                model_args=model_args,
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                local_epochs=args.local_epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                action_weight_tensor=action_weight_tensor,
                zone_weight_tensor=zone_weight_tensor,
                zone_loss_on=args.zone_loss_on,
                w_action=args.w_action,
                w_zone=args.w_zone,
                pin_memory=args.pin_memory,
            )
            client_states.append(state)
            client_weights.append(n_examples)
            for log_row in logs:
                train_log_rows.append({"round": server_round, "n_train_windows": n_examples, **log_row})

        print("  Aggregating client models with FedAvg")
        global_state = fedavg_state_dicts(client_states, client_weights)
        global_model.load_state_dict(global_state)

        if args.save_checkpoint_every and server_round % args.save_checkpoint_every == 0:
            torch.save(
                {
                    "server_round": server_round,
                    "model_state_dict": global_state,
                    "config": config,
                },
                out_dir / f"global_model_round_{server_round:03d}.pt",
            )

        if args.eval_valid_every and server_round % args.eval_valid_every == 0:
            print("  Evaluating global model on valid")
            rows = evaluate_model_on_clients(
                model=global_model,
                client_data=client_data,
                clients=clients,
                split="valid",
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                action_weight_tensor=action_weight_tensor,
                zone_weight_tensor=zone_weight_tensor,
                zone_loss_on=args.zone_loss_on,
                w_action=args.w_action,
                w_zone=args.w_zone,
                pin_memory=args.pin_memory,
                round_id=server_round,
            )
            metric_rows.extend(rows)

        if args.eval_test_every and server_round % args.eval_test_every == 0:
            print("  Evaluating global model on test")
            rows = evaluate_model_on_clients(
                model=global_model,
                client_data=client_data,
                clients=clients,
                split="test",
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                action_weight_tensor=action_weight_tensor,
                zone_weight_tensor=zone_weight_tensor,
                zone_loss_on=args.zone_loss_on,
                w_action=args.w_action,
                w_zone=args.w_zone,
                pin_memory=args.pin_memory,
                round_id=server_round,
            )
            metric_rows.extend(rows)

        pd.DataFrame(sampled_rows).to_csv(out_dir / "sampled_clients.csv", index=False)
        pd.DataFrame(train_log_rows).to_csv(out_dir / "client_train_log.csv", index=False)
        pd.DataFrame(metric_rows).to_csv(out_dir / "round_metrics.csv", index=False)

        elapsed = time.time() - round_start
        print(f"Round {server_round:03d} finished in {elapsed:.1f} sec")

    train_time_sec = time.time() - start_time

    print("\nFinal test evaluation")
    final_rows = evaluate_model_on_clients(
        model=global_model,
        client_data=client_data,
        clients=clients,
        split="test",
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        action_weight_tensor=action_weight_tensor,
        zone_weight_tensor=zone_weight_tensor,
        zone_loss_on=args.zone_loss_on,
        w_action=args.w_action,
        w_zone=args.w_zone,
        pin_memory=args.pin_memory,
        round_id=args.rounds,
    )
    final_test = pd.DataFrame(final_rows)
    final_test.to_csv(out_dir / "final_client_test.csv", index=False)

    # Ensure final test rows are also present in round_metrics, even when eval_test_every=0.
    metric_rows.extend(final_rows)
    pd.DataFrame(metric_rows).to_csv(out_dir / "round_metrics.csv", index=False)

    trainable_params = sum(p.numel() for p in global_model.parameters() if p.requires_grad)
    torch.save(
        {
            "server_round": args.rounds,
            "model_state_dict": global_state,
            "config": config,
            "train_time_sec": train_time_sec,
            "trainable_params": int(trainable_params),
        },
        out_dir / "global_model_final.pt",
    )

    summary = {
        "output_dir": str(out_dir),
        "clients": clients,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "fraction_fit": args.fraction_fit,
        "min_fit_clients": args.min_fit_clients,
        "train_time_sec": train_time_sec,
        "trainable_params": int(trainable_params),
        "final_test": final_test.to_dict(orient="records"),
    }
    json_dump(summary, out_dir / "summary.json")

    if args.save_final_predictions:
        print("Saving final all_pred.csv")
        save_all_predictions(
            out_path=out_dir / "all_pred.csv",
            client_data=client_data,
            clients=clients,
            splits=args.prediction_splits,
            model=global_model,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
        )

    print("\nDone")
    print("Saved outputs to:", out_dir)
    print("Final client test:")
    print(final_test.to_string(index=False))


if __name__ == "__main__":
    main()