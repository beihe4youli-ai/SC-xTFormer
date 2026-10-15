# -*- coding: utf-8 -*-
"""
Create original-style Deep xT surfaces from time-aware zone-to-action Transformer predictions.

Inputs, by default:
  result/SC-xTFormer/fedavg/all_pred.csv
  result/xg/xg_by_zone_model.csv

Default behavior follows original xT: pass and dribble/carry are combined as one move action using shared-T.

Definitions used here:
  - xT surface uses action probabilities, transition probabilities, and external xG.
  - Main xT_added is computed only for move actions p and d:
        xT_added = xT_target_zone - xT_current_zone
  - Shot action is not included in main xT_added.
        shot_xT = xG at shot/target zone
        shot_value_expected = shot_xT - xT_current_zone
  - Terminal '_' is excluded from main xT_added.

Expected all_pred.csv columns:
  split, current_zone, target_zone, target_act
  act_prob_p, act_prob_d, act_prob_s, act_prob__
  zone_prob_0 ... zone_prob_191

Notes:
  current_zone and target_zone are expected to be 1-indexed.
  If they look 0-indexed, the script will convert them to 1-indexed with a warning.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


N_ZONES = 192
ACTION_PROB_COLS = {
    "p": "act_prob_p",
    "d": "act_prob_d",
    "s": "act_prob_s",
    "_": "act_prob__",
}
MOVE_ACTIONS = ["p", "d"]
ZONE_COLS = [f"zone_prob_{i}" for i in range(N_ZONES)]


def project_root_from_script() -> Path:
    p = Path(__file__).resolve()
    if p.parent.name == "code":
        return p.parent.parent
    return Path.cwd().resolve()


def as_path(root: Path, p: str) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    return root / path


def normalize_rows(matrix: np.ndarray, fallback: str = "identity") -> Tuple[np.ndarray, np.ndarray]:
    """Normalize matrix rows. Return normalized matrix and boolean mask for zero rows."""
    out = np.asarray(matrix, dtype=float).copy()
    row_sum = out.sum(axis=1, keepdims=True)
    zero_rows = (row_sum[:, 0] <= 0) | ~np.isfinite(row_sum[:, 0])

    out = np.divide(out, row_sum, out=np.zeros_like(out), where=row_sum > 0)

    if zero_rows.any():
        if fallback == "identity":
            for i in np.where(zero_rows)[0]:
                out[i, :] = 0.0
                out[i, i] = 1.0
        elif fallback == "uniform":
            out[zero_rows, :] = 1.0 / out.shape[1]
        elif fallback == "global":
            nonzero = ~zero_rows
            if nonzero.any():
                global_row = out[nonzero, :].mean(axis=0)
                s = global_row.sum()
                if s > 0:
                    global_row = global_row / s
                else:
                    global_row = np.ones(out.shape[1]) / out.shape[1]
            else:
                global_row = np.ones(out.shape[1]) / out.shape[1]
            out[zero_rows, :] = global_row
        else:
            raise ValueError(f"Unsupported row fallback: {fallback}")

    return out, zero_rows


def require_columns(df: pd.DataFrame, cols: List[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing[:20]}")


def load_predictions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Prediction file not found: {path}")

    pred = pd.read_csv(path)
    required = ["split", "current_zone", "target_zone", "target_act"]
    required += list(ACTION_PROB_COLS.values())
    required += ZONE_COLS
    require_columns(pred, required, "all_pred.csv")

    pred = pred.copy()
    pred["split"] = pred["split"].astype(str)
    pred["target_act"] = pred["target_act"].astype(str)

    for c in ["current_zone", "target_zone"]:
        pred[c] = pd.to_numeric(pred[c], errors="coerce")
        if pred[c].isna().any():
            raise ValueError(f"{c} contains NaN/non-numeric values.")
        pred[c] = pred[c].astype(int)

    # If zones look 0-indexed, convert them to 1-indexed.
    zone_min = min(int(pred["current_zone"].min()), int(pred["target_zone"].min()))
    zone_max = max(int(pred["current_zone"].max()), int(pred["target_zone"].max()))
    if zone_min == 0 and zone_max <= N_ZONES - 1:
        print("WARNING: prediction zones look 0-indexed. Converting current_zone/target_zone to 1-indexed.")
        pred["current_zone"] = pred["current_zone"] + 1
        pred["target_zone"] = pred["target_zone"] + 1

    for c in ["current_zone", "target_zone"]:
        bad = ~pred[c].between(1, N_ZONES)
        if bad.any():
            vals = pred.loc[bad, c].head(10).tolist()
            raise ValueError(f"{c} has values outside 1..{N_ZONES}: {vals}")

    prob_cols = list(ACTION_PROB_COLS.values()) + ZONE_COLS
    for c in prob_cols:
        pred[c] = pd.to_numeric(pred[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        pred[c] = pred[c].clip(lower=0.0)

    # Normalize action probabilities row-wise for numerical safety.
    action_sum = pred[list(ACTION_PROB_COLS.values())].sum(axis=1)
    ok = action_sum > 0
    pred.loc[ok, list(ACTION_PROB_COLS.values())] = pred.loc[ok, list(ACTION_PROB_COLS.values())].div(action_sum[ok], axis=0)
    pred.loc[~ok, list(ACTION_PROB_COLS.values())] = 1.0 / 4.0

    # Normalize zone probabilities row-wise for numerical safety.
    zone_sum = pred[ZONE_COLS].sum(axis=1)
    ok = zone_sum > 0
    pred.loc[ok, ZONE_COLS] = pred.loc[ok, ZONE_COLS].div(zone_sum[ok], axis=0)
    pred.loc[~ok, ZONE_COLS] = 1.0 / N_ZONES

    return pred


def load_xg_by_zone(path: Path, xg_col: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"xG-by-zone file not found: {path}")

    xg = pd.read_csv(path)
    if "zone" not in xg.columns:
        raise ValueError(f"{path} must contain a 'zone' column.")

    if xg_col not in xg.columns:
        # Try common variants.
        for alt in ["xG", "xg", "mean_xG", "xg_mean"]:
            if alt in xg.columns:
                print(f"WARNING: xG column '{xg_col}' not found. Using '{alt}' instead.")
                xg_col = alt
                break
        else:
            raise ValueError(f"{path} must contain xG column '{xg_col}'.")

    xg = xg.copy()
    xg["zone"] = pd.to_numeric(xg["zone"], errors="coerce").astype("Int64")
    xg[xg_col] = pd.to_numeric(xg[xg_col], errors="coerce")

    xg = xg.dropna(subset=["zone", xg_col])
    if len(xg) == 0:
        raise ValueError("xG file has no usable rows.")

    # If zones look 0-indexed, convert to 1-indexed.
    if int(xg["zone"].min()) == 0 and int(xg["zone"].max()) <= N_ZONES - 1:
        print("WARNING: xG zones look 0-indexed. Converting to 1-indexed.")
        xg["zone"] = xg["zone"].astype(int) + 1

    bad = ~xg["zone"].astype(int).between(1, N_ZONES)
    if bad.any():
        vals = xg.loc[bad, "zone"].head(10).tolist()
        raise ValueError(f"xG zone values outside 1..{N_ZONES}: {vals}")

    global_mean = float(xg[xg_col].mean())
    zone_xg = (
        xg.assign(zone=xg["zone"].astype(int))
        .groupby("zone", as_index=True)[xg_col]
        .mean()
        .reindex(np.arange(1, N_ZONES + 1))
        .fillna(global_mean)
        .clip(lower=0.0, upper=1.0)
    )

    return pd.DataFrame({"zone": np.arange(1, N_ZONES + 1), "xG": zone_xg.to_numpy(dtype=float)})


def build_action_prob_by_zone(train_pred: pd.DataFrame, fallback: str = "global") -> pd.DataFrame:
    """Build original-style xT action probabilities by zone.

    Original xT treats actions as either shoot or move, where move combines
    pass and dribble/carry. The model may output an explicit terminal/end
    probability, but for the original xT equation we condition on the
    shot-or-move decision:

        p_move(i) + p_shot(i) = 1

    The raw model probabilities, including end probability, are kept as
    diagnostic columns with the suffix `_model`.
    """
    grouped = train_pred.groupby("current_zone")
    out = pd.DataFrame({"zone": np.arange(1, N_ZONES + 1)})

    # Mean model-predicted probabilities by current zone.
    for act, col in ACTION_PROB_COLS.items():
        name = f"p_{act if act != '_' else 'end'}_model"
        s = grouped[col].mean().reindex(np.arange(1, N_ZONES + 1))
        out[name] = s.to_numpy(dtype=float)

    model_prob_cols = ["p_p_model", "p_d_model", "p_s_model", "p_end_model"]

    # Fill zones absent from the training predictions.
    if fallback == "global":
        global_probs = train_pred[list(ACTION_PROB_COLS.values())].mean()
        fill_map = {
            "p_p_model": float(global_probs[ACTION_PROB_COLS["p"]]),
            "p_d_model": float(global_probs[ACTION_PROB_COLS["d"]]),
            "p_s_model": float(global_probs[ACTION_PROB_COLS["s"]]),
            "p_end_model": float(global_probs[ACTION_PROB_COLS["_"]]),
        }
        for c in model_prob_cols:
            out[c] = out[c].fillna(fill_map[c])
    elif fallback == "uniform":
        out[model_prob_cols] = out[model_prob_cols].fillna(0.25)
    elif fallback == "zero":
        out[model_prob_cols] = out[model_prob_cols].fillna(0.0)
    else:
        raise ValueError(f"Unsupported action fallback: {fallback}")

    # Normalize raw model probabilities for numerical safety.
    row_sum = out[model_prob_cols].sum(axis=1)
    ok = row_sum > 0
    out.loc[ok, model_prob_cols] = out.loc[ok, model_prob_cols].div(row_sum[ok], axis=0)
    out.loc[~ok, model_prob_cols] = 0.25

    # Original xT: combine pass+dribble into move and ignore explicit end by
    # conditioning on the event being either a shot or a move.
    denom = out["p_p_model"] + out["p_d_model"] + out["p_s_model"]
    ok = denom > 0
    out["p_p"] = 0.0
    out["p_d"] = 0.0
    out["p_s"] = 0.0
    out.loc[ok, "p_p"] = out.loc[ok, "p_p_model"] / denom[ok]
    out.loc[ok, "p_d"] = out.loc[ok, "p_d_model"] / denom[ok]
    out.loc[ok, "p_s"] = out.loc[ok, "p_s_model"] / denom[ok]

    # Extremely unlikely fallback if a zone has only terminal probability.
    if (~ok).any():
        nonzero = ok
        if nonzero.any():
            gp = out.loc[nonzero, ["p_p", "p_d", "p_s"]].mean()
            gs = float(gp.sum())
            if gs > 0:
                gp = gp / gs
            else:
                gp = pd.Series({"p_p": 0.475, "p_d": 0.475, "p_s": 0.05})
        else:
            gp = pd.Series({"p_p": 0.475, "p_d": 0.475, "p_s": 0.05})
        out.loc[~ok, ["p_p", "p_d", "p_s"]] = gp[["p_p", "p_d", "p_s"]].to_numpy()

    out["p_end"] = 0.0  # original xT has no explicit terminal/end action.
    out["p_move"] = out["p_p"] + out["p_d"]
    out["p_shot"] = out["p_s"]

    # Numerical safety: enforce p_move + p_shot = 1.
    total = out["p_move"] + out["p_shot"]
    ok = total > 0
    out.loc[ok, ["p_p", "p_d", "p_s", "p_move", "p_shot"]] = out.loc[ok, ["p_p", "p_d", "p_s", "p_move", "p_shot"]].div(total[ok], axis=0)
    out.loc[~ok, ["p_p", "p_d", "p_s", "p_move", "p_shot"]] = [0.475, 0.475, 0.05, 0.95, 0.05]

    return out

def transition_from_predictions(
    train_pred: pd.DataFrame,
    action_filter: str,
    row_fallback: str,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    if action_filter == "move":
        source = train_pred[train_pred["target_act"].isin(MOVE_ACTIONS)].copy()
    elif action_filter == "pass":
        source = train_pred[train_pred["target_act"].eq("p")].copy()
    elif action_filter == "dribble":
        source = train_pred[train_pred["target_act"].eq("d")].copy()
    elif action_filter == "all":
        source = train_pred.copy()
    else:
        raise ValueError(f"Unsupported action_filter: {action_filter}")

    mat = np.zeros((N_ZONES, N_ZONES), dtype=float)
    counts = np.zeros(N_ZONES, dtype=int)

    for z in range(1, N_ZONES + 1):
        rows = source[source["current_zone"].eq(z)]
        counts[z - 1] = len(rows)
        if len(rows) > 0:
            mat[z - 1, :] = rows[ZONE_COLS].mean(axis=0).to_numpy(dtype=float)

    mat, zero_rows = normalize_rows(mat, fallback=row_fallback)
    row_info = pd.DataFrame({
        "zone": np.arange(1, N_ZONES + 1),
        f"n_rows_{action_filter}": counts,
        "used_fallback": zero_rows.astype(int),
    })
    return mat, zero_rows, row_info


def solve_xt_shared(
    action_prob_by_zone: pd.DataFrame,
    xg_by_zone: pd.DataFrame,
    transition_matrix: np.ndarray,
    gamma: float,
    max_iter: int,
    tol: float,
) -> Tuple[np.ndarray, int, float]:
    p_shot = action_prob_by_zone["p_shot"].to_numpy(dtype=float)
    p_move = action_prob_by_zone["p_move"].to_numpy(dtype=float)
    xg = xg_by_zone["xG"].to_numpy(dtype=float)
    shot_reward = p_shot * xg

    xt = np.zeros(N_ZONES, dtype=float)
    diff = np.inf
    for it in range(1, max_iter + 1):
        xt_new = shot_reward + gamma * p_move * transition_matrix.dot(xt)
        diff = float(np.max(np.abs(xt_new - xt)))
        xt = xt_new
        if diff < tol:
            return xt, it, diff
    return xt, max_iter, diff


def solve_xt_split(
    action_prob_by_zone: pd.DataFrame,
    xg_by_zone: pd.DataFrame,
    transition_pass: np.ndarray,
    transition_dribble: np.ndarray,
    gamma: float,
    max_iter: int,
    tol: float,
) -> Tuple[np.ndarray, int, float]:
    p_shot = action_prob_by_zone["p_shot"].to_numpy(dtype=float)
    p_pass = action_prob_by_zone["p_p"].to_numpy(dtype=float)
    p_dribble = action_prob_by_zone["p_d"].to_numpy(dtype=float)
    xg = xg_by_zone["xG"].to_numpy(dtype=float)
    shot_reward = p_shot * xg

    xt = np.zeros(N_ZONES, dtype=float)
    diff = np.inf
    for it in range(1, max_iter + 1):
        xt_new = (
            shot_reward
            + gamma * p_pass * transition_pass.dot(xt)
            + gamma * p_dribble * transition_dribble.dot(xt)
        )
        diff = float(np.max(np.abs(xt_new - xt)))
        xt = xt_new
        if diff < tol:
            return xt, it, diff
    return xt, max_iter, diff


def create_zone_xt_table(
    xt: np.ndarray,
    xg_by_zone: pd.DataFrame,
    action_prob_by_zone: pd.DataFrame,
) -> pd.DataFrame:
    out = pd.DataFrame({"zone": np.arange(1, N_ZONES + 1), "xT": xt})
    out = out.merge(xg_by_zone, on="zone", how="left")
    out = out.merge(action_prob_by_zone, on="zone", how="left")
    out["shot_reward"] = out["p_shot"] * out["xG"]
    return out


def add_event_xt(pred: pd.DataFrame, zone_xt: pd.DataFrame) -> pd.DataFrame:
    xt_map = zone_xt.set_index("zone")["xT"]
    xg_map = zone_xt.set_index("zone")["xG"]

    event = pred[["split", "start_idx", "current_idx", "target_idx", "current_zone", "target_zone", "target_act"]].copy()

    # If optional context columns exist, keep them.
    optional_cols = ["history_len", "pad_len"]
    for c in optional_cols:
        if c in pred.columns:
            event[c] = pred[c].to_numpy()

    event["xT_current"] = event["current_zone"].map(xt_map)
    event["xT_target"] = event["target_zone"].map(xt_map)
    event["xG_current_zone"] = event["current_zone"].map(xg_map)
    event["xG_target_zone"] = event["target_zone"].map(xg_map)

    event["xT_added"] = np.nan
    event["xT_added_type"] = "not_rated"

    move_mask = event["target_act"].isin(MOVE_ACTIONS)
    shot_mask = event["target_act"].eq("s")
    end_mask = event["target_act"].eq("_")

    event.loc[move_mask, "xT_added"] = event.loc[move_mask, "xT_target"] - event.loc[move_mask, "xT_current"]
    event.loc[move_mask, "xT_added_type"] = "move_action"

    event.loc[shot_mask, "xT_added_type"] = "shot_xG_not_main_xt_added"
    event.loc[end_mask, "xT_added_type"] = "terminal_not_rated"

    # Shot value specification: shot xT is xG at the shot/target zone.
    event["shot_xT"] = np.nan
    event["shot_value_expected"] = np.nan
    event.loc[shot_mask, "shot_xT"] = event.loc[shot_mask, "xG_target_zone"]
    event.loc[shot_mask, "shot_value_expected"] = event.loc[shot_mask, "shot_xT"] - event.loc[shot_mask, "xT_current"]

    return event


def summarize_xt_added(event_xt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in sorted(event_xt["split"].unique()):
        part = event_xt[event_xt["split"].eq(split)]
        move = part[part["xT_added_type"].eq("move_action")]
        shots = part[part["target_act"].eq("s")]
        rows.append({
            "split": split,
            "n_events": int(len(part)),
            "n_move_actions": int(len(move)),
            "mean_xT_added_move": float(move["xT_added"].mean()) if len(move) else np.nan,
            "median_xT_added_move": float(move["xT_added"].median()) if len(move) else np.nan,
            "sum_xT_added_move": float(move["xT_added"].sum()) if len(move) else 0.0,
            "n_shots": int(len(shots)),
            "mean_shot_xT": float(shots["shot_xT"].mean()) if len(shots) else np.nan,
            "mean_shot_value_expected": float(shots["shot_value_expected"].mean()) if len(shots) else np.nan,
        })
    return pd.DataFrame(rows)



def summarize_xt_added_by_action(event_xt: pd.DataFrame) -> pd.DataFrame:
    """Summarize original xT action value for successful move actions only."""
    rows = []
    for split in sorted(event_xt["split"].unique()):
        for act in MOVE_ACTIONS:
            part = event_xt[(event_xt["split"].eq(split)) & (event_xt["target_act"].eq(act))]
            rows.append({
                "split": split,
                "target_act": act,
                "n_actions": int(len(part)),
                "mean_xT_added": float(part["xT_added"].mean()) if len(part) else np.nan,
                "median_xT_added": float(part["xT_added"].median()) if len(part) else np.nan,
                "sum_xT_added": float(part["xT_added"].sum()) if len(part) else 0.0,
            })
    return pd.DataFrame(rows)


def save_xt_heatmap(zone_xt: pd.DataFrame, out_path: Path) -> None:
    # Zone numbering: zone = y_bin * 16 + x_bin + 1.
    heat = zone_xt.sort_values("zone")["xT"].to_numpy().reshape(12, 16)
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(heat, origin="lower", aspect="auto")
    ax.set_title("Deep xT by zone")
    ax.set_xlabel("x bin")
    ax.set_ylabel("y bin")
    fig.colorbar(im, ax=ax, label="xT")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_audit_checks(
    pred: pd.DataFrame,
    train_pred: pd.DataFrame,
    action_prob_by_zone: pd.DataFrame,
    transition_mats: Dict[str, np.ndarray],
    event_xt: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    def add(name: str, status: str, value, detail: str = ""):
        rows.append({"check": name, "status": status, "value": value, "detail": detail})

    add("prediction_rows_total", "PASS" if len(pred) > 0 else "FAIL", int(len(pred)))
    add("prediction_rows_train", "PASS" if len(train_pred) > 0 else "FAIL", int(len(train_pred)))

    splits = sorted(pred["split"].unique().tolist())
    add("splits_present", "PASS" if "train" in splits else "FAIL", ",".join(splits))

    action_row_sum = action_prob_by_zone[["p_p", "p_d", "p_s", "p_end"]].sum(axis=1)
    max_action_err = float(np.max(np.abs(action_row_sum - 1.0)))
    add("action_prob_by_zone_rows_sum_to_1", "PASS" if max_action_err < 1e-8 else "WARN", max_action_err)

    for name, mat in transition_mats.items():
        row_sum = mat.sum(axis=1)
        max_err = float(np.max(np.abs(row_sum - 1.0)))
        add(f"{name}_rows_sum_to_1", "PASS" if max_err < 1e-8 else "WARN", max_err)

    move_xT_notna = event_xt.loc[event_xt["target_act"].isin(MOVE_ACTIONS), "xT_added"].notna().mean()
    add("move_actions_have_xT_added", "PASS" if move_xT_notna == 1.0 else "FAIL", float(move_xT_notna))

    nonmove = ~event_xt["target_act"].isin(MOVE_ACTIONS)
    nonmove_xT_na = event_xt.loc[nonmove, "xT_added"].isna().mean() if nonmove.any() else 1.0
    add("nonmove_actions_excluded_from_main_xT_added", "PASS" if nonmove_xT_na == 1.0 else "FAIL", float(nonmove_xT_na))

    shots = event_xt["target_act"].eq("s")
    if shots.any():
        shot_xT_notna = event_xt.loc[shots, "shot_xT"].notna().mean()
        add("shots_have_shot_xT", "PASS" if shot_xT_notna == 1.0 else "FAIL", float(shot_xT_notna))
    else:
        add("shots_have_shot_xT", "WARN", 0, "No shots in prediction rows.")

    return pd.DataFrame(rows)


def run_one_mode(
    mode: str,
    pred: pd.DataFrame,
    train_pred: pd.DataFrame,
    xg_by_zone: pd.DataFrame,
    out_dir: Path,
    gamma: float,
    max_iter: int,
    tol: float,
    row_fallback: str,
    action_fallback: str,
    transition_filter: str,
) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    action_prob_by_zone = build_action_prob_by_zone(train_pred, fallback=action_fallback)
    action_prob_by_zone.to_csv(out_dir / "action_prob_by_zone.csv", index=False)
    xg_by_zone.to_csv(out_dir / "xg_by_zone.csv", index=False)

    transition_mats = {}
    row_info_frames = []

    if mode == "shared":
        filter_name = transition_filter
        if filter_name == "pass_dribble_split":
            filter_name = "move"
        T, zero_rows, row_info = transition_from_predictions(train_pred, filter_name, row_fallback)
        transition_mats["transition_matrix_shared"] = T
        pd.DataFrame(T).to_csv(out_dir / "transition_matrix_shared.csv", index=False)
        row_info_frames.append(row_info.assign(matrix="shared"))
        xt, n_iter, final_diff = solve_xt_shared(action_prob_by_zone, xg_by_zone, T, gamma, max_iter, tol)

    elif mode == "split":
        T_pass, _, info_pass = transition_from_predictions(train_pred, "pass", row_fallback)
        T_dribble, _, info_dribble = transition_from_predictions(train_pred, "dribble", row_fallback)
        transition_mats["transition_matrix_pass"] = T_pass
        transition_mats["transition_matrix_dribble"] = T_dribble
        pd.DataFrame(T_pass).to_csv(out_dir / "transition_matrix_pass.csv", index=False)
        pd.DataFrame(T_dribble).to_csv(out_dir / "transition_matrix_dribble.csv", index=False)
        row_info_frames.append(info_pass.assign(matrix="pass"))
        row_info_frames.append(info_dribble.assign(matrix="dribble"))
        xt, n_iter, final_diff = solve_xt_split(action_prob_by_zone, xg_by_zone, T_pass, T_dribble, gamma, max_iter, tol)

    else:
        raise ValueError(f"Unsupported mode: {mode}")

    pd.concat(row_info_frames, ignore_index=True).to_csv(out_dir / "transition_row_info.csv", index=False)

    zone_xt = create_zone_xt_table(xt, xg_by_zone, action_prob_by_zone)
    zone_xt.to_csv(out_dir / "zone_xt.csv", index=False)
    save_xt_heatmap(zone_xt, out_dir / "zone_xt_heatmap.png")

    event_xt = add_event_xt(pred, zone_xt)
    event_xt.to_csv(out_dir / "event_xt_added.csv", index=False)

    xt_added_summary = summarize_xt_added(event_xt)
    xt_added_summary.to_csv(out_dir / "xt_added_move_action_summary.csv", index=False)

    xt_added_by_action = summarize_xt_added_by_action(event_xt)
    xt_added_by_action.to_csv(out_dir / "xt_added_by_action_summary.csv", index=False)

    audit = make_audit_checks(pred, train_pred, action_prob_by_zone, transition_mats, event_xt)
    audit.to_csv(out_dir / "audit_checks.csv", index=False)

    summary = {
        "mode": mode,
        "gamma": gamma,
        "max_iter": max_iter,
        "tol": tol,
        "iterations": int(n_iter),
        "final_diff": float(final_diff),
        "converged": bool(final_diff < tol),
        "n_pred_rows_total": int(len(pred)),
        "n_pred_rows_train": int(len(train_pred)),
        "mean_xT": float(np.mean(xt)),
        "max_xT": float(np.max(xt)),
        "min_xT": float(np.min(xt)),
        "mean_xG": float(xg_by_zone["xG"].mean()),
        "mean_p_shot": float(action_prob_by_zone["p_shot"].mean()),
        "mean_p_move": float(action_prob_by_zone["p_move"].mean()),
        "row_fallback": row_fallback,
        "action_fallback": action_fallback,
        "transition_filter": transition_filter,
        "audit_status_counts": audit["status"].value_counts().to_dict(),
    }

    pd.DataFrame([summary]).to_csv(out_dir / "summary.csv", index=False)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-path", type=str, default="result/SC-xTFormer/fedavg/all_pred.csv")
    ap.add_argument("--xg-zone-path", type=str, default="result/xg/xg_by_zone_model.csv")
    ap.add_argument("--xg-col", type=str, default="xG")
    ap.add_argument("--output-dir", type=str, default="result/SC-xTFormer/fedavg/xt")
    ap.add_argument("--transition-mode", choices=["shared", "split", "both"], default="shared")
    ap.add_argument("--transition-filter", choices=["move", "all", "pass_dribble_split"], default="move",
                    help="For shared mode, use move or all. For split mode this is ignored and pass/dribble are used separately.")
    ap.add_argument("--train-split-name", type=str, default="train")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--row-fallback", choices=["identity", "uniform", "global"], default="identity")
    ap.add_argument("--action-fallback", choices=["global", "uniform", "zero"], default="global")
    args = ap.parse_args()

    root = project_root_from_script()
    pred_path = as_path(root, args.pred_path)
    xg_path = as_path(root, args.xg_zone_path)
    output_dir = as_path(root, args.output_dir)

    print("Loading predictions:", pred_path)
    pred = load_predictions(pred_path)
    train_pred = pred[pred["split"].eq(args.train_split_name)].copy()
    if len(train_pred) == 0:
        raise ValueError(f"No rows found for train split name '{args.train_split_name}'.")

    print("Loading xG by zone:", xg_path)
    xg_by_zone = load_xg_by_zone(xg_path, args.xg_col)

    modes = ["shared", "split"] if args.transition_mode == "both" else [args.transition_mode]
    summaries = []

    for mode in modes:
        mode_out = output_dir / ("sharedT" if mode == "shared" else "splitT")
        print(f"Creating Deep xT: {mode} -> {mode_out}")
        summary = run_one_mode(
            mode=mode,
            pred=pred,
            train_pred=train_pred,
            xg_by_zone=xg_by_zone,
            out_dir=mode_out,
            gamma=args.gamma,
            max_iter=args.max_iter,
            tol=args.tol,
            row_fallback=args.row_fallback,
            action_fallback=args.action_fallback,
            transition_filter=args.transition_filter,
        )
        summaries.append(summary)

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(output_dir / "summary_all_modes.csv", index=False)
    with open(output_dir / "summary_all_modes.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)

    print("\nDone. Summary:")
    print(pd.DataFrame(summaries))


if __name__ == "__main__":
    main()