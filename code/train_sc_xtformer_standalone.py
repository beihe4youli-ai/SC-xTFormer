# -*- coding: utf-8 -*-
"""
Time-aware zone -> action sequential Transformer with left padding.

Default action order:
  p -> 0
  _ -> 1
  d -> 2
  s -> 3
  PAD -> 4

Default zone order:
  zones 1..192 in CSV become 0..191 internally
  PAD -> 192

Example 5-client pooled run:

    ./uv run code/train_sc_xtformer_standalone.py \
      --clients EN FR DE IT ES \
      --epochs 50 \
      --scaler-mode load \
      --scaler-path configs/sc-xtformer_continuous_scaler.json \
      --output-dir result/SC-xTFormer/standalone

Main outputs:
  result/SC-xTFormer/standalone/
    model.pt
    metrics_by_epoch.csv
    final_metrics.csv
    head_loss_curve.png
    valid_action_calibration.png
    valid_zone_calibration_move.png
    test_action_calibration.png
    test_zone_calibration_move.png
    all_pred.csv
    train_time_num_params.csv
    window_summary.csv
    summary.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.class_weight import compute_class_weight

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt


ACTION_TO_ID = {"p": 0, "_": 1, "d": 2, "s": 3}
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def project_root_from_script() -> Path:
    p = Path(__file__).resolve()
    if p.parent.name == "code":
        return p.parent.parent
    return Path.cwd().resolve()


def require_columns(df: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def parse_cont_cols(text: str) -> List[str]:
    cols = [c.strip() for c in text.split(",") if c.strip()]
    if not cols:
        raise ValueError("--cont-cols must contain at least one column")
    return cols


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


# ---------------------------------------------------------------------
# Data loading, scaling, and padded window construction
# ---------------------------------------------------------------------

def load_split_csv(path: Path, split: str, debug_rows: int = 0) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Split CSV not found: {path}")

    df = pd.read_csv(path)
    if debug_rows and debug_rows > 0:
        df = df.iloc[:debug_rows].copy()

    require_columns(df, ["MID", "PID", "act", "zone"], split)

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


def fit_transform_continuous(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    cont_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, MinMaxScaler]:
    for split_name, df in [("train", train), ("valid", valid), ("test", test)]:
        require_columns(df, cont_cols, split_name)
        for c in cont_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
            df[c] = df[c].fillna(0.0)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train[cont_cols])

    train = train.copy()
    valid = valid.copy()
    test = test.copy()

    train[cont_cols] = scaler.transform(train[cont_cols])
    valid[cont_cols] = scaler.transform(valid[cont_cols])
    test[cont_cols] = scaler.transform(test[cont_cols])

    return train, valid, test, scaler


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

    If history length < window_size, left pad:
      X_act  PAD ... PAD, act history
      X_zone PAD ... PAD, zone history
      X_cont zero rows ... continuous history
      attention_mask 0 ... 0, 1 ... 1

    This keeps short possessions instead of dropping them.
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

    Padding:
      action PAD id = 4
      zone PAD id = 192
      attention_mask: 1 valid, 0 PAD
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

        # True means the key should be ignored by attention.
        src_key_padding_mask = attention_mask <= 0.5
        h_seq = self.encoder(x, src_key_padding_mask=src_key_padding_mask)

        # Left padding means the last token is always the latest valid history event.
        h = self.final_norm(h_seq[:, -1, :])

        zone_h = self.zone_mlp(h)
        zone_logits = self.zone_head(zone_h)
        zone_prob = F.softmax(zone_logits, dim=-1)

        # Differentiable predicted-zone conditioning.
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
    weights[ACTION_TO_ID["_"]] *= end_weight
    weights[ACTION_TO_ID["d"]] *= dribble_weight
    weights[ACTION_TO_ID["s"]] *= shot_weight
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


def calibration_table(prob: np.ndarray, observed: np.ndarray, n_bins: int) -> pd.DataFrame:
    prob = np.asarray(prob, dtype=float)
    observed = np.asarray(observed, dtype=float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.digitize(prob, bins[1:-1], right=False)

    rows = []
    for b in range(n_bins):
        m = ids == b
        rows.append(
            {
                "bin": b + 1,
                "bin_low": bins[b],
                "bin_high": bins[b + 1],
                "n": int(m.sum()),
                "mean_pred": float(prob[m].mean()) if m.any() else np.nan,
                "observed_rate": float(observed[m].mean()) if m.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def save_calibration_plot(tab: pd.DataFrame, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    use = tab.dropna(subset=["mean_pred", "observed_rate"])

    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    ax.plot(use["mean_pred"], use["observed_rate"], marker="o", label="Model")

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed rate")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_head_loss_curve(metrics_by_epoch: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for loss_name in ["action_loss", "zone_loss"]:
        for split in ["train", "valid"]:
            part = metrics_by_epoch[metrics_by_epoch["split"] == split]
            if len(part) == 0 or loss_name not in part.columns:
                continue
            ax.plot(part["epoch"], part[loss_name], marker="o", label=f"{split} {loss_name}")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("SC-xTFormer head losses")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_split_calibrations(
    split: str,
    pred: Dict[str, np.ndarray],
    y: Dict[str, np.ndarray],
    out_dir: Path,
    n_bins: int,
) -> None:
    action_prob = pred["action_prob"]
    zone_prob = pred["zone_prob"]
    y_action = y["y_action"]
    y_zone = y["y_zone"]
    move_mask = y["move_mask"] > 0.5

    action_conf = action_prob.max(axis=1)
    action_correct = (action_prob.argmax(axis=1) == y_action).astype(float)
    action_tab = calibration_table(action_conf, action_correct, n_bins=n_bins)
    action_tab.to_csv(out_dir / f"{split}_action_calibration.csv", index=False)
    save_calibration_plot(
        action_tab,
        out_dir / f"{split}_action_calibration.png",
        f"SC-xTFormer action confidence calibration: {split}",
    )

    if move_mask.sum() > 0:
        zone_conf = zone_prob[move_mask].max(axis=1)
        zone_correct = (zone_prob[move_mask].argmax(axis=1) == y_zone[move_mask]).astype(float)
        zone_tab = calibration_table(zone_conf, zone_correct, n_bins=n_bins)
    else:
        zone_tab = pd.DataFrame(columns=["bin", "bin_low", "bin_high", "n", "mean_pred", "observed_rate"])

    zone_tab.to_csv(out_dir / f"{split}_zone_calibration_move.csv", index=False)
    save_calibration_plot(
        zone_tab,
        out_dir / f"{split}_zone_calibration_move.png",
        f"SC-xTFormer zone confidence calibration on move targets: {split}",
    )


def save_all_predictions(
    out_path: Path,
    split_arrays: Dict[str, Dict[str, object]],
    contexts: Dict[str, pd.DataFrame],
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> None:
    frames: List[pd.DataFrame] = []

    for split, arrays in split_arrays.items():
        ds = EventWindowDataset(arrays)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        pred, _ = predict_arrays(model, loader, device)

        ctx = contexts[split].reset_index(drop=True).copy()
        ctx["current_zone"] = ctx["current_zone"].astype(int) + 1
        ctx["target_zone"] = ctx["target_zone"].astype(int) + 1

        action_prob = pred["action_prob"]
        zone_prob = pred["zone_prob"]

        ctx["act_prob_p"] = action_prob[:, ACTION_TO_ID["p"]]
        ctx["act_prob__"] = action_prob[:, ACTION_TO_ID["_"]]
        ctx["act_prob_d"] = action_prob[:, ACTION_TO_ID["d"]]
        ctx["act_prob_s"] = action_prob[:, ACTION_TO_ID["s"]]

        zone_cols = [f"zone_prob_{i}" for i in range(N_ZONES)]
        zdf = pd.DataFrame(zone_prob, columns=zone_cols)
        frames.append(pd.concat([ctx, zdf], axis=1))

    all_pred = pd.concat(frames, ignore_index=True)
    all_pred.to_csv(out_path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--processed-dir", type=str, default="processed_data")
    ap.add_argument("--output-dir", type=str, default="result/SC-xTFormer/standalone")

    ap.add_argument("--window-size", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--cont-cols", type=str, default=",".join(DEFAULT_CONT_COLS))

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

    ap.add_argument("--use-action-class-weight", action="store_true")
    ap.add_argument("--use-zone-class-weight", action="store_true")
    ap.add_argument("--pass-weight", type=float, default=1.0)
    ap.add_argument("--end-weight", type=float, default=1.0)
    ap.add_argument("--dribble-weight", type=float, default=1.18)
    ap.add_argument("--shot-weight", type=float, default=1.0)

    ap.add_argument("--n-bins", type=int, default=10)
    ap.add_argument("--save-predictions", action="store_true", default=True)
    ap.add_argument("--no-save-predictions", dest="save_predictions", action="store_false")

    ap.add_argument("--debug-train-rows", type=int, default=0)
    ap.add_argument("--debug-valid-rows", type=int, default=0)
    ap.add_argument("--debug-test-rows", type=int, default=0)

    args = ap.parse_args()

    set_seed(args.seed)
    root = project_root_from_script()
    processed_dir = root / args.processed_dir
    out_dir = root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cont_cols = parse_cont_cols(args.cont_cols)

    print("Loading splits")
    train = load_split_csv(processed_dir / "train.csv", "train", debug_rows=args.debug_train_rows)
    valid = load_split_csv(processed_dir / "valid.csv", "valid", debug_rows=args.debug_valid_rows)
    test = load_split_csv(processed_dir / "test.csv", "test", debug_rows=args.debug_test_rows)

    print("Fitting continuous scaler on train only")
    train, valid, test, scaler = fit_transform_continuous(train, valid, test, cont_cols)

    print("Building padded MID/PID-safe windows")
    train_arrays = build_padded_windows_within_possession(train, "train", args.window_size, cont_cols)
    valid_arrays = build_padded_windows_within_possession(valid, "valid", args.window_size, cont_cols)
    test_arrays = build_padded_windows_within_possession(test, "test", args.window_size, cont_cols)

    contexts = {
        "train": train_arrays["context"],
        "valid": valid_arrays["context"],
        "test": test_arrays["context"],
    }
    split_arrays = {
        "train": train_arrays,
        "valid": valid_arrays,
        "test": test_arrays,
    }

    print("Window counts:", {k: int(len(v["y_action"])) for k, v in split_arrays.items()})

    train_loader = DataLoader(
        EventWindowDataset(train_arrays),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
    )
    valid_loader = DataLoader(
        EventWindowDataset(valid_arrays),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )
    test_loader = DataLoader(
        EventWindowDataset(test_arrays),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    device = torch.device(args.device)
    model = TimeAwareZoneActionTransformer(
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
    ).to(device)

    action_weight_tensor = build_action_weights(
        y_train=train_arrays["y_action"],
        use_weights=args.use_action_class_weight,
        dribble_weight=args.dribble_weight,
        pass_weight=args.pass_weight,
        end_weight=args.end_weight,
        shot_weight=args.shot_weight,
    )
    zone_weight_tensor = build_zone_weights(
        y_zone_train=train_arrays["y_zone"],
        move_mask_train=train_arrays["move_mask"],
        use_weights=args.use_zone_class_weight,
        zone_loss_on=args.zone_loss_on,
    )

    if action_weight_tensor is not None:
        print("Using action class weights:", action_weight_tensor.tolist())
        action_weight_tensor = action_weight_tensor.to(device)
    else:
        print("Action class weights: disabled")

    if zone_weight_tensor is not None:
        print("Using zone class weights")
        zone_weight_tensor = zone_weight_tensor.to(device)
    else:
        print("Zone class weights: disabled")

    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser,
        mode="min",
        factor=0.5,
        patience=3,
    )

    metrics_rows: List[Dict] = []
    best_valid_loss = np.inf
    best_epoch = -1
    bad_epochs = 0
    start_time = time.time()

    print("Starting training")
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            optimiser=optimiser,
            action_weight_tensor=action_weight_tensor,
            zone_weight_tensor=zone_weight_tensor,
            zone_loss_on=args.zone_loss_on,
            w_action=args.w_action,
            w_zone=args.w_zone,
        )
        valid_metrics = run_epoch(
            model=model,
            loader=valid_loader,
            device=device,
            optimiser=None,
            action_weight_tensor=action_weight_tensor,
            zone_weight_tensor=zone_weight_tensor,
            zone_loss_on=args.zone_loss_on,
            w_action=args.w_action,
            w_zone=args.w_zone,
        )

        metrics_rows.extend([
            {"epoch": epoch, "split": "train", **train_metrics},
            {"epoch": epoch, "split": "valid", **valid_metrics},
        ])
        pd.DataFrame(metrics_rows).to_csv(out_dir / "metrics_by_epoch.csv", index=False)

        scheduler.step(valid_metrics["loss"])

        print(
            f"Epoch {epoch:03d} | "
            f"train loss {train_metrics['loss']:.4f} "
            f"(zone {train_metrics['zone_loss']:.4f}, action {train_metrics['action_loss']:.4f}) | "
            f"valid loss {valid_metrics['loss']:.4f} "
            f"(zone {valid_metrics['zone_loss']:.4f}, action {valid_metrics['action_loss']:.4f}) | "
            f"valid action_acc {valid_metrics['action_acc']:.4f} | "
            f"valid zone_top10_move {valid_metrics['zone_top10_acc_move']:.4f}"
        )

        if valid_metrics["loss"] < best_valid_loss - 1e-8:
            best_valid_loss = valid_metrics["loss"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "cont_cols": cont_cols,
                    "scaler": scaler_to_dict(scaler, cont_cols),
                    "action_to_id": ACTION_TO_ID,
                    "act_pad_id": ACT_PAD_ID,
                    "zone_pad_id": ZONE_PAD_ID,
                    "best_epoch": best_epoch,
                    "best_valid_loss": best_valid_loss,
                },
                out_dir / "model.pt",
            )
        else:
            bad_epochs += 1

        if bad_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}")
            break

    train_time = time.time() - start_time

    ckpt = torch.load(out_dir / "model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    print("Evaluating best checkpoint")
    final_rows: List[Dict] = []
    for split, loader in [("train", train_loader), ("valid", valid_loader), ("test", test_loader)]:
        metrics = run_epoch(
            model=model,
            loader=loader,
            device=device,
            optimiser=None,
            action_weight_tensor=action_weight_tensor,
            zone_weight_tensor=zone_weight_tensor,
            zone_loss_on=args.zone_loss_on,
            w_action=args.w_action,
            w_zone=args.w_zone,
        )
        final_rows.append({"split": split, **metrics})

    final_metrics = pd.DataFrame(final_rows)
    final_metrics.to_csv(out_dir / "final_metrics.csv", index=False)

    metrics_by_epoch = pd.read_csv(out_dir / "metrics_by_epoch.csv")
    save_head_loss_curve(metrics_by_epoch, out_dir / "head_loss_curve.png")

    for split, arrays in [("valid", valid_arrays), ("test", test_arrays)]:
        loader = DataLoader(
            EventWindowDataset(arrays),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
        )
        pred, y = predict_arrays(model, loader, device)
        save_split_calibrations(split, pred, y, out_dir, n_bins=args.n_bins)

    if args.save_predictions:
        print("Saving all_pred.csv")
        save_all_predictions(
            out_path=out_dir / "all_pred.csv",
            split_arrays=split_arrays,
            contexts=contexts,
            model=model,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pd.DataFrame([
        {
            "train_time_sec": float(train_time),
            "trainable_params": int(trainable_params),
            "best_epoch": int(best_epoch),
            "best_valid_loss": float(best_valid_loss),
        }
    ]).to_csv(out_dir / "train_time_num_params.csv", index=False)

    window_summary_rows: List[Dict] = []
    for split, df_split, arrays in [
        ("train", train, train_arrays),
        ("valid", valid, valid_arrays),
        ("test", test, test_arrays),
    ]:
        context = arrays["context"]
        window_summary_rows.append(
            {
                "split": split,
                "n_rows_csv": int(len(df_split)),
                "n_windows": int(len(arrays["y_action"])),
                "n_move_targets": int((arrays["move_mask"] > 0.5).sum()),
                "mean_history_len": float(context["history_len"].mean()),
                "median_history_len": float(context["history_len"].median()),
                "share_padded_windows": float((context["pad_len"] > 0).mean()),
                **{f"group_{k}": v for k, v in arrays["group_length_summary"].items()},
            }
        )
    pd.DataFrame(window_summary_rows).to_csv(out_dir / "window_summary.csv", index=False)

    summary = {
        "model": "time_aware_zone_to_action_sequential_transformer_padded",
        "description": (
            "Past deltaT is used as an input feature; next deltaT is not predicted. "
            "Zone is predicted first, and action is conditioned on the predicted zone distribution. "
            "Windows are built within MID/PID with left padding and attention masks."
        ),
        "output_dir": str(out_dir),
        "processed_dir": str(processed_dir),
        "window_size": int(args.window_size),
        "cont_cols": cont_cols,
        "act_pad_id": int(ACT_PAD_ID),
        "zone_pad_id": int(ZONE_PAD_ID),
        "n_train_windows": int(len(train_arrays["y_action"])),
        "n_valid_windows": int(len(valid_arrays["y_action"])),
        "n_test_windows": int(len(test_arrays["y_action"])),
        "best_epoch": int(best_epoch),
        "best_valid_loss": float(best_valid_loss),
        "device": str(device),
        "train_time_sec": float(train_time),
        "trainable_params": int(trainable_params),
        "zone_loss_on": args.zone_loss_on,
        "use_action_class_weight": bool(args.use_action_class_weight),
        "use_zone_class_weight": bool(args.use_zone_class_weight),
        "final_metrics": final_metrics.to_dict(orient="records"),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Done")
    print("Saved outputs to:", out_dir)
    print(final_metrics)


if __name__ == "__main__":
    main()