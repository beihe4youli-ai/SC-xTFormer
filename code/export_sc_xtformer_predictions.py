# -*- coding: utf-8 -*-
"""

Post-hoc prediction exporter for the FedAvg/Pooled/Local models.

Purpose
-------
Create all_pred.csv from an already trained checkpoint without retraining.
The output format is compatible with create_original_sc-xt.py.

Examples
--------
FedAvg final global model, train+test only for xT:

    ./uv run python -u code/export_sc_xtformer_predictions.py \
      --mode fedavg \
      --output-dir result/SC-xTFormer/fedavg \
      --splits train test \
      --output-path result/SC-xTFormer/fedavg/all_pred.csv

Pooled best-validation model:

    ./uv run python -u code/export_sc_xtformer_predictions.py \
      --mode pooled \
      --output-dir result/SC-xTFormer/pooled/ \
      --prediction-model best \
      --splits train test \
      --output-path result/SC-xTFormer/pooled/all_pred.csv

Notes
-----
- current_zone and target_zone are written as 1-indexed zone IDs.
- zone probability columns are zone_prob_0 ... zone_prob_191, matching the xT script.
- The exporter streams batches to disk, so it does not hold the full all_pred.csv in memory.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Sibling import, robust when running from project root.
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from train_sc_xtformer_fedavg import (  # noqa: E402
    ACTION_TO_ID,
    ID_TO_ACTION,
    N_ZONES,
    DEFAULT_CONT_COLS,
    ModelArgs,
    batch_to_device,
    build_padded_windows_within_possession,
    clean_continuous_columns_for_one,
    create_model,
    json_dump,
    load_split_csv,
    make_loader,
    parse_cont_cols,
    project_path,
    project_root_from_script,
    set_seed,
    transform_with_scaler_params,
)

VALID_SPLITS = ("train", "valid", "test")
ZONE_PROB_COLS = [f"zone_prob_{i}" for i in range(N_ZONES)]


def read_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_path(root: Path, maybe_path: str | Path) -> Path:
    p = Path(maybe_path)
    if p.is_absolute():
        return p
    return root / p


def infer_mode(out_dir: Path) -> str:
    if (out_dir / "fedavg_config.json").exists() or (out_dir / "global_model_final.pt").exists():
        return "fedavg"
    if (out_dir / "pooled_config.json").exists() or (out_dir / "pooled_model_best.pt").exists() or (out_dir / "pooled_model_final.pt").exists():
        return "pooled"
    raise FileNotFoundError(
        "Could not infer mode from output_dir. Use --mode fedavg or --mode pooled explicitly. "
        f"Checked: {out_dir}"
    )


def default_config_path(out_dir: Path, mode: str) -> Path:
    if mode == "fedavg":
        return out_dir / "fedavg_config.json"
    if mode == "pooled":
        return out_dir / "pooled_config.json"
    raise ValueError(f"Unsupported mode: {mode}")


def default_checkpoint_path(out_dir: Path, mode: str, prediction_model: str) -> Path:
    if mode == "fedavg":
        return out_dir / "global_model_final.pt"
    if mode == "pooled":
        if prediction_model == "best":
            return out_dir / "pooled_model_best.pt"
        return out_dir / "pooled_model_final.pt"
    raise ValueError(f"Unsupported mode: {mode}")


def load_checkpoint(path: Path) -> Tuple[Dict[str, torch.Tensor], Optional[Dict], Dict]:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location="cpu")

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        ckpt_config = ckpt.get("config")
        meta = {k: v for k, v in ckpt.items() if k not in {"model_state_dict", "config"}}
        return state, ckpt_config, meta

    # Allow a raw state_dict for robustness.
    if isinstance(ckpt, dict) and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return ckpt, None, {"raw_state_dict": True}

    raise ValueError(f"Unsupported checkpoint format: {path}")


def load_config(config_path: Path, ckpt_config: Optional[Dict]) -> Dict:
    if config_path.exists():
        return read_json(config_path)
    if ckpt_config is not None:
        return ckpt_config
    raise FileNotFoundError(f"Config file not found and checkpoint has no config: {config_path}")


def get_config_value(config: Dict, key: str, default):
    value = config.get(key, default)
    return default if value is None else value


def load_scaler_params(root: Path, config: Dict, scaler_path_override: Optional[str]) -> Dict:
    if scaler_path_override:
        scaler_path = resolve_path(root, scaler_path_override)
    else:
        scaler_path = resolve_path(root, get_config_value(config, "scaler_path", "configs/sc-xtformer_continuous_scaler.json"))

    if scaler_path.exists():
        print(f"Loaded scaler from file: {scaler_path}")
        return read_json(scaler_path)

    if "scaler" in config and isinstance(config["scaler"], dict):
        print("Scaler file was not found; using scaler parameters embedded in config.")
        return config["scaler"]

    raise FileNotFoundError(
        f"Scaler file not found: {scaler_path}. "
        "Pass --scaler-path or use a config/checkpoint that contains embedded scaler parameters."
    )


def validate_splits(splits: Iterable[str]) -> List[str]:
    out = []
    for split in splits:
        s = str(split).strip()
        if s not in VALID_SPLITS:
            raise ValueError(f"Unsupported split '{s}'. Choose from {VALID_SPLITS}.")
        if s not in out:
            out.append(s)
    if not out:
        raise ValueError("At least one split must be specified.")
    return out


def prepare_split_dfs(
    processed_dir: Path,
    splits: Sequence[str],
    client_col: str,
    cont_cols: List[str],
    scaler_params: Dict,
    clip_scaled_cont: bool,
    debug_rows_by_split: Dict[str, int],
) -> Dict[str, pd.DataFrame]:
    split_dfs: Dict[str, pd.DataFrame] = {}
    for split in splits:
        path = processed_dir / f"{split}.csv"
        print(f"Loading {split}: {path}")
        df = load_split_csv(path, split, client_col, debug_rows_by_split.get(split, 0))
        df = clean_continuous_columns_for_one(df, cont_cols, split)
        df = transform_with_scaler_params(df, scaler_params, cont_cols, clip_scaled=clip_scaled_cont)
        split_dfs[split] = df
    return split_dfs


def build_client_data_for_splits(
    split_dfs: Dict[str, pd.DataFrame],
    clients: Sequence[str],
    client_col: str,
    window_size: int,
    cont_cols: List[str],
    summary_path: Path,
) -> Dict[str, Dict[str, Dict[str, object]]]:
    client_data: Dict[str, Dict[str, Dict[str, object]]] = {str(c): {} for c in clients}
    summary_rows: List[Dict] = []

    for client in clients:
        client_str = str(client)
        for split, df_split in split_dfs.items():
            sub = df_split[df_split[client_col].astype(str) == client_str].copy()
            if len(sub) == 0:
                print(f"WARNING: client={client_str}, split={split} has zero rows; skipping.")
                summary_rows.append(
                    {
                        "client": client_str,
                        "split": split,
                        "n_rows": 0,
                        "n_windows": 0,
                        "n_move_targets": 0,
                        "mean_history_len": np.nan,
                        "median_history_len": np.nan,
                        "share_padded_windows": np.nan,
                        "group_n_groups": 0,
                        "group_mean_len": np.nan,
                        "group_median_len": np.nan,
                        "group_max_len": 0,
                    }
                )
                continue

            arrays = build_padded_windows_within_possession(
                df=sub,
                split=split,
                window_size=window_size,
                cont_cols=cont_cols,
            )
            client_data[client_str][split] = arrays
            context = arrays["context"]
            group_summary = arrays["group_length_summary"]
            summary_rows.append(
                {
                    "client": client_str,
                    "split": split,
                    "n_rows": int(len(sub)),
                    "n_windows": int(len(arrays["y_action"])),
                    "n_move_targets": int((arrays["move_mask"] > 0.5).sum()),
                    "mean_history_len": float(context["history_len"].mean()),
                    "median_history_len": float(context["history_len"].median()),
                    "share_padded_windows": float((context["pad_len"] > 0).mean()),
                    **{f"group_{k}": v for k, v in group_summary.items()},
                }
            )

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Saved export window summary: {summary_path}")

    n_total_windows = sum(
        int(len(client_data[c][s]["y_action"]))
        for c in client_data
        for s in client_data[c]
    )
    if n_total_windows == 0:
        raise ValueError("No prediction windows were created. Check selected clients and splits.")

    return client_data


def model_args_from_config(config: Dict) -> ModelArgs:
    if "model_args" not in config:
        raise ValueError("Config is missing model_args; cannot reconstruct model.")
    return ModelArgs(**config["model_args"])


def maybe_remove_output(path: Path, overwrite: bool) -> None:
    if path.exists():
        if overwrite:
            path.unlink()
        else:
            raise FileExistsError(f"Output already exists: {path}. Use --overwrite to replace it.")


def make_context_batch(
    context: pd.DataFrame,
    start: int,
    end: int,
    client: str,
    action_prob: np.ndarray,
    zone_prob: np.ndarray,
    y_action: np.ndarray,
    y_zone: np.ndarray,
) -> pd.DataFrame:
    ctx = context.iloc[start:end].reset_index(drop=True).copy()
    ctx["client"] = client

    # The training arrays use 0-indexed zones internally. Write 1-indexed zones for xT scripts.
    ctx["current_zone"] = ctx["current_zone"].astype(int) + 1
    ctx["target_zone"] = ctx["target_zone"].astype(int) + 1

    action_pred_id = action_prob.argmax(axis=1).astype(int)
    zone_pred = zone_prob.argmax(axis=1).astype(int) + 1

    ctx["target_act_id"] = y_action.astype(int)
    ctx["target_zone_id0"] = y_zone.astype(int)
    ctx["action_pred_id"] = action_pred_id
    ctx["action_pred"] = [ID_TO_ACTION[int(i)] for i in action_pred_id]
    ctx["zone_pred"] = zone_pred
    ctx["act_prob_true"] = action_prob[np.arange(len(y_action)), y_action]
    ctx["zone_prob_true"] = zone_prob[np.arange(len(y_zone)), y_zone]

    ctx["act_prob_p"] = action_prob[:, ACTION_TO_ID["p"]]
    ctx["act_prob_d"] = action_prob[:, ACTION_TO_ID["d"]]
    ctx["act_prob_s"] = action_prob[:, ACTION_TO_ID["s"]]
    ctx["act_prob__"] = action_prob[:, ACTION_TO_ID["_"]]

    zdf = pd.DataFrame(zone_prob, columns=ZONE_PROB_COLS)
    return pd.concat([ctx, zdf], axis=1)


@torch.no_grad()
def export_predictions_streaming(
    out_path: Path,
    client_data: Dict[str, Dict[str, Dict[str, object]]],
    clients: Sequence[str],
    splits: Sequence[str],
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    float_format: str,
) -> Dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header_written = False
    total_rows = 0
    rows_by_client_split: List[Dict] = []
    start_time = time.time()

    model.eval()

    for client in clients:
        client_str = str(client)
        for split in splits:
            arrays = client_data.get(client_str, {}).get(split)
            if arrays is None:
                continue

            n_rows = int(len(arrays["y_action"]))
            if n_rows == 0:
                continue

            print(f"Predicting client={client_str}, split={split}, windows={n_rows}")
            loader = make_loader(
                arrays,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
            context = arrays["context"].reset_index(drop=True)
            offset = 0

            for batch_idx, batch in enumerate(loader, start=1):
                batch_size_actual = int(batch["y_action"].shape[0])
                batch_cpu = batch
                batch = batch_to_device(batch, device)
                out = model(batch["X_act"], batch["X_zone"], batch["X_cont"], batch["attention_mask"])

                action_prob = F.softmax(out["action_logits"], dim=1).detach().cpu().numpy().astype(np.float32)
                zone_prob = F.softmax(out["zone_logits"], dim=1).detach().cpu().numpy().astype(np.float32)
                y_action = batch_cpu["y_action"].detach().cpu().numpy().astype(int)
                y_zone = batch_cpu["y_zone"].detach().cpu().numpy().astype(int)

                frame = make_context_batch(
                    context=context,
                    start=offset,
                    end=offset + batch_size_actual,
                    client=client_str,
                    action_prob=action_prob,
                    zone_prob=zone_prob,
                    y_action=y_action,
                    y_zone=y_zone,
                )
                frame.to_csv(
                    out_path,
                    mode="a",
                    header=not header_written,
                    index=False,
                    float_format=float_format,
                )
                header_written = True
                offset += batch_size_actual
                total_rows += batch_size_actual

                if batch_idx % 200 == 0:
                    print(f"  wrote {offset}/{n_rows} rows for {client_str}-{split}")

            rows_by_client_split.append({"client": client_str, "split": split, "n_rows": n_rows})

    elapsed = time.time() - start_time
    return {
        "output_path": str(out_path),
        "total_rows": int(total_rows),
        "rows_by_client_split": rows_by_client_split,
        "elapsed_sec": float(elapsed),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Export all_pred.csv from trained FedAvg/Pooled/Local checkpoint.")

    ap.add_argument("--mode", choices=["auto", "fedavg", "pooled"], default="auto")
    ap.add_argument("--output-dir", type=str, required=True, help="Training output directory containing config and checkpoint.")
    ap.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint path. If omitted, inferred from mode.")
    ap.add_argument("--config-path", type=str, default=None, help="Optional config path. If omitted, inferred from output_dir/mode.")
    ap.add_argument("--prediction-model", choices=["best", "final"], default="best", help="For pooled/local only.")
    ap.add_argument("--output-path", type=str, default=None, help="Default: <output-dir>/all_pred.csv")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite output_path if it already exists.")

    ap.add_argument("--processed-dir", type=str, default=None, help="Override processed_data directory from config.")
    ap.add_argument("--client-col", type=str, default=None, help="Override client column from config.")
    ap.add_argument("--clients", nargs="*", default=None, help="Override clients from config.")
    ap.add_argument("--splits", nargs="*", default=["train", "valid", "test"], help="Splits to export.")

    ap.add_argument("--cont-cols", type=str, default=None, help="Override continuous columns. Default: config cont_cols.")
    ap.add_argument("--scaler-path", type=str, default=None, help="Override scaler path from config.")
    ap.add_argument("--no-clip-scaled-cont", dest="clip_scaled_cont", action="store_false")
    ap.set_defaults(clip_scaled_cont=True)

    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--pin-memory", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--float-format", type=str, default="%.8g")

    ap.add_argument("--debug-train-rows", type=int, default=0)
    ap.add_argument("--debug-valid-rows", type=int, default=0)
    ap.add_argument("--debug-test-rows", type=int, default=0)

    return ap.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    root = project_root_from_script()
    out_dir = project_path(root, args.output_dir)
    if not out_dir.exists():
        raise FileNotFoundError(f"Output directory not found: {out_dir}")

    mode = infer_mode(out_dir) if args.mode == "auto" else args.mode
    config_path = project_path(root, args.config_path) if args.config_path else default_config_path(out_dir, mode)
    checkpoint_path = project_path(root, args.checkpoint) if args.checkpoint else default_checkpoint_path(out_dir, mode, args.prediction_model)
    output_path = project_path(root, args.output_path) if args.output_path else out_dir / "all_pred.csv"
    splits = validate_splits(args.splits)

    print("Project root:", root)
    print("Mode:", mode)
    print("Training output dir:", out_dir)
    print("Config path:", config_path)
    print("Checkpoint path:", checkpoint_path)
    print("Prediction splits:", splits)
    print("Output all_pred:", output_path)

    maybe_remove_output(output_path, overwrite=args.overwrite)

    state_dict, ckpt_config, ckpt_meta = load_checkpoint(checkpoint_path)
    config = load_config(config_path, ckpt_config)

    clients = [str(c) for c in (args.clients if args.clients is not None and len(args.clients) > 0 else config.get("clients", []))]
    if not clients:
        raise ValueError("No clients specified and config has no clients.")

    client_col = args.client_col or get_config_value(config, "client_col", "comp")
    processed_dir = resolve_path(root, args.processed_dir or get_config_value(config, "processed_dir", "processed_data"))
    cont_cols = parse_cont_cols(args.cont_cols) if args.cont_cols else list(get_config_value(config, "cont_cols", DEFAULT_CONT_COLS))
    window_size = int(get_config_value(config.get("model_args", {}), "window_size", 40))

    scaler_params = load_scaler_params(root, config, args.scaler_path)

    debug_rows = {
        "train": int(args.debug_train_rows),
        "valid": int(args.debug_valid_rows),
        "test": int(args.debug_test_rows),
    }

    print("Clients:", clients)
    print("Client column:", client_col)
    print("Processed dir:", processed_dir)
    print("Continuous columns:", cont_cols)
    print("Window size:", window_size)

    split_dfs = prepare_split_dfs(
        processed_dir=processed_dir,
        splits=splits,
        client_col=client_col,
        cont_cols=cont_cols,
        scaler_params=scaler_params,
        clip_scaled_cont=args.clip_scaled_cont,
        debug_rows_by_split=debug_rows,
    )

    export_dir = out_dir / "_export_all_pred"
    export_dir.mkdir(parents=True, exist_ok=True)
    client_data = build_client_data_for_splits(
        split_dfs=split_dfs,
        clients=clients,
        client_col=client_col,
        window_size=window_size,
        cont_cols=cont_cols,
        summary_path=export_dir / "client_window_summary_export.csv",
    )

    model_args = model_args_from_config(config)
    device = torch.device(args.device)
    print("Device:", device)
    model = create_model(model_args, device)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)

    result = export_predictions_streaming(
        out_path=output_path,
        client_data=client_data,
        clients=clients,
        splits=splits,
        model=model,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        float_format=args.float_format,
    )

    export_summary = {
        "mode": mode,
        "prediction_model": args.prediction_model if mode == "pooled" else "final",
        "checkpoint_path": str(checkpoint_path),
        "config_path": str(config_path),
        "output_dir": str(out_dir),
        "output_path": str(output_path),
        "clients": clients,
        "splits": splits,
        "batch_size": int(args.batch_size),
        "float_format": args.float_format,
        "checkpoint_meta": ckpt_meta,
        **result,
    }
    json_dump(export_summary, export_dir / "all_pred_export_summary.json")

    print("\nDone")
    print("Saved:", output_path)
    print("Rows written:", result["total_rows"])
    print("Export summary:", export_dir / "all_pred_export_summary.json")


if __name__ == "__main__":
    main()