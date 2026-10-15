# -*- coding: utf-8 -*-
"""
Centralized/Pooled baseline for the same model used in train_sc_xtformer_fedavg.py.

Main idea:
  - Use the same preprocessing, window creation, scaler, model architecture,
    loss, and metrics as the FedAvg script.
  - Pool the selected client training windows into one central training set.
  - Evaluate the single pooled model on each client separately and also report
    weighted/macro averages.

Put this file under:

    project_root/code/train_sc_xtformer_pooled.py

Example 5-client pooled run:

    ./uv run code/train_sc_xtformer_pooled.py \
      --clients EN FR DE IT ES \
      --epochs 50 \
      --scaler-mode load \
      --scaler-path configs/sc-xtformer_continuous_scaler.json \
      --output-dir result/SC-xTFormer/pooled

Outputs:

    result/SC-xTFormer/pooled/
      pooled_config.json
      client_window_summary.csv
      train_log.csv
      epoch_metrics.csv
      best_client_test.csv
      final_client_test.csv
      pooled_model_best.pt
      pooled_model_final.pt
      summary.json
      all_pred.csv  (optional)
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch


THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from train_sc_xtformer_fedavg import (  # noqa: E402
    ACTION_TO_ID,
    ACT_PAD_ID,
    ZONE_PAD_ID,
    DEFAULT_CONT_COLS,
    ModelArgs,
    available_clients_from_data,
    build_client_data,
    build_common_loss_weights,
    cpu_state_dict,
    create_model,
    evaluate_model_on_clients,
    fit_or_load_scaler_and_transform_splits,
    json_dump,
    load_split_csv,
    make_loader,
    parse_cont_cols,
    project_path,
    project_root_from_script,
    run_epoch,
    save_all_predictions,
    set_seed,
)


def concat_arrays(client_data: Dict[str, Dict[str, Dict[str, object]]], clients: Sequence[str], split: str) -> Dict[str, object]:
    """Concatenate window arrays across clients for one split.

    The resulting arrays are used for pooled/centralized training or pooled
    validation. The context DataFrame is retained for optional diagnostics.
    """
    keys_np = ["X_act", "X_zone", "X_cont", "attention_mask", "y_action", "y_zone", "move_mask"]
    arrays: Dict[str, object] = {}

    missing = [c for c in clients if split not in client_data.get(c, {})]
    if missing:
        raise ValueError(f"These clients have no {split} windows: {missing}")

    for key in keys_np:
        arrays[key] = np.concatenate([client_data[c][split][key] for c in clients], axis=0)

    context_parts = []
    for c in clients:
        ctx = client_data[c][split].get("context")
        if isinstance(ctx, pd.DataFrame):
            tmp = ctx.copy()
            tmp["client"] = c
            context_parts.append(tmp)
    arrays["context"] = pd.concat(context_parts, ignore_index=True) if context_parts else pd.DataFrame()

    return arrays


def pooled_train_epoch(
    model: torch.nn.Module,
    pooled_train_arrays: Dict[str, object],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    optimiser: torch.optim.Optimizer,
    action_weight_tensor: torch.Tensor | None,
    zone_weight_tensor: torch.Tensor | None,
    zone_loss_on: str,
    w_action: float,
    w_zone: float,
) -> Dict[str, float]:
    loader = make_loader(
        pooled_train_arrays,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return run_epoch(
        model=model,
        loader=loader,
        device=device,
        optimiser=optimiser,
        action_weight_tensor=action_weight_tensor.to(device) if action_weight_tensor is not None else None,
        zone_weight_tensor=zone_weight_tensor.to(device) if zone_weight_tensor is not None else None,
        zone_loss_on=zone_loss_on,
        w_action=w_action,
        w_zone=w_zone,
    )


def evaluate_pooled_split(
    model: torch.nn.Module,
    arrays: Dict[str, object],
    split: str,
    epoch: int,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    action_weight_tensor: torch.Tensor | None,
    zone_weight_tensor: torch.Tensor | None,
    zone_loss_on: str,
    w_action: float,
    w_zone: float,
) -> Dict[str, object]:
    loader = make_loader(arrays, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    metrics = run_epoch(
        model=model,
        loader=loader,
        device=device,
        optimiser=None,
        action_weight_tensor=action_weight_tensor.to(device) if action_weight_tensor is not None else None,
        zone_weight_tensor=zone_weight_tensor.to(device) if zone_weight_tensor is not None else None,
        zone_loss_on=zone_loss_on,
        w_action=w_action,
        w_zone=w_zone,
    )
    return {
        "epoch": epoch,
        "split": split,
        "client": "POOLED",
        "aggregation": "pooled_all_selected_clients",
        "n_samples": int(len(arrays["y_action"])),
        "n_move_samples": int(np.asarray(arrays["move_mask"]).sum()),
        **metrics,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Pooled centralized baseline for the SC-xTFormer model.")

    ap.add_argument("--processed-dir", type=str, default="processed_data")
    ap.add_argument("--output-dir", type=str, default="result/SC-xTFormer/pooled")
    ap.add_argument("--client-col", type=str, default="comp")
    ap.add_argument("--clients", nargs="*", default=None, help="Client IDs. Default: all client_col values in train.csv.")

    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--pin-memory", action="store_true")

    ap.add_argument("--window-size", type=int, default=40)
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

    ap.add_argument("--use-action-class-weight", action="store_true")
    ap.add_argument("--use-zone-class-weight", action="store_true")
    ap.add_argument("--pass-weight", type=float, default=1.0)
    ap.add_argument("--dribble-weight", type=float, default=1.18)
    ap.add_argument("--shot-weight", type=float, default=1.0)
    ap.add_argument("--end-weight", type=float, default=1.0)

    ap.add_argument("--eval-valid-every", type=int, default=1, help="Evaluate valid every N epochs. 0 disables.")
    ap.add_argument("--eval-test-every", type=int, default=0, help="Evaluate test every N epochs. 0 means final only.")
    ap.add_argument("--evaluate-initial", action="store_true", help="Evaluate epoch 0 initial model on valid/test.")
    ap.add_argument("--save-checkpoint-every", type=int, default=0, help="Save model every N epochs. 0 disables.")

    ap.add_argument("--early-stop-patience", type=int, default=0, help="0 disables early stopping. Uses pooled valid loss.")
    ap.add_argument("--best-metric", choices=["loss", "action_nll", "zone_nll_move"], default="loss")

    ap.add_argument("--save-final-predictions", action="store_true", help="Save all_pred.csv from the best model by default.")
    ap.add_argument("--prediction-splits", nargs="*", default=["train", "valid", "test"])
    ap.add_argument("--prediction-model", choices=["best", "final"], default="best")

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

    print("Concatenating pooled arrays")
    pooled_train_arrays = concat_arrays(client_data, clients, "train")
    pooled_valid_arrays = concat_arrays(client_data, clients, "valid")
    pooled_test_arrays = concat_arrays(client_data, clients, "test")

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
    model = create_model(model_args, device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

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
        "script": "code/train_sc_xtformer_pooled.py",
        "baseline_type": "pooled_centralized",
        "clients": clients,
        "client_col": args.client_col,
        "epochs": args.epochs,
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
        "pooled_train_windows": int(len(pooled_train_arrays["y_action"])),
        "pooled_valid_windows": int(len(pooled_valid_arrays["y_action"])),
        "pooled_test_windows": int(len(pooled_test_arrays["y_action"])),
        "early_stop_patience": int(args.early_stop_patience),
        "best_metric": args.best_metric,
    }
    json_dump(config, out_dir / "pooled_config.json")

    train_log_rows: List[Dict] = []
    metric_rows: List[Dict] = []

    best_metric_value = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(cpu_state_dict(model))
    epochs_without_improvement = 0

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if args.evaluate_initial:
        print("Evaluating initial model")
        initial_valid = evaluate_pooled_split(
            model, pooled_valid_arrays, "valid", 0, device, args.batch_size, args.num_workers,
            args.pin_memory, action_weight_tensor, zone_weight_tensor, args.zone_loss_on, args.w_action, args.w_zone,
        )
        metric_rows.append(initial_valid)
        metric_rows.extend(evaluate_model_on_clients(
            model=model,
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
            round_id=0,
        ))
        pd.DataFrame(metric_rows).to_csv(out_dir / "epoch_metrics.csv", index=False)

    print("Starting pooled training")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        print(f"\nEpoch {epoch:03d}/{args.epochs:03d}")

        train_metrics = pooled_train_epoch(
            model=model,
            pooled_train_arrays=pooled_train_arrays,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
            optimiser=optimiser,
            action_weight_tensor=action_weight_tensor,
            zone_weight_tensor=zone_weight_tensor,
            zone_loss_on=args.zone_loss_on,
            w_action=args.w_action,
            w_zone=args.w_zone,
        )
        train_row = {
            "epoch": epoch,
            "split": "train",
            "client": "POOLED",
            "aggregation": "pooled_all_selected_clients",
            "n_samples": int(len(pooled_train_arrays["y_action"])),
            "n_move_samples": int(np.asarray(pooled_train_arrays["move_mask"]).sum()),
            **train_metrics,
        }
        train_log_rows.append(train_row)
        print("  train loss:", train_row["loss"], "action_acc:", train_row["action_acc"], "zone_top10:", train_row["zone_top10_acc_move"])

        if args.eval_valid_every and epoch % args.eval_valid_every == 0:
            print("  Evaluating pooled model on valid")
            pooled_valid_row = evaluate_pooled_split(
                model, pooled_valid_arrays, "valid", epoch, device, args.batch_size, args.num_workers,
                args.pin_memory, action_weight_tensor, zone_weight_tensor, args.zone_loss_on, args.w_action, args.w_zone,
            )
            metric_rows.append(pooled_valid_row)

            client_valid_rows = evaluate_model_on_clients(
                model=model,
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
                round_id=epoch,
            )
            # Rename round -> epoch for centralized baseline readability.
            for row in client_valid_rows:
                row["epoch"] = row.pop("round")
            metric_rows.extend(client_valid_rows)

            current_metric = float(pooled_valid_row[args.best_metric])
            if current_metric < best_metric_value:
                best_metric_value = current_metric
                best_epoch = epoch
                best_state = copy.deepcopy(cpu_state_dict(model))
                epochs_without_improvement = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": best_state,
                        "config": config,
                        "best_metric": args.best_metric,
                        "best_metric_value": best_metric_value,
                        "trainable_params": int(trainable_params),
                    },
                    out_dir / "pooled_model_best.pt",
                )
                print(f"  New best {args.best_metric}: {best_metric_value:.6f} at epoch {best_epoch}")
            else:
                epochs_without_improvement += 1

        if args.eval_test_every and epoch % args.eval_test_every == 0:
            print("  Evaluating pooled model on test")
            pooled_test_row = evaluate_pooled_split(
                model, pooled_test_arrays, "test", epoch, device, args.batch_size, args.num_workers,
                args.pin_memory, action_weight_tensor, zone_weight_tensor, args.zone_loss_on, args.w_action, args.w_zone,
            )
            metric_rows.append(pooled_test_row)
            client_test_rows = evaluate_model_on_clients(
                model=model,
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
                round_id=epoch,
            )
            for row in client_test_rows:
                row["epoch"] = row.pop("round")
            metric_rows.extend(client_test_rows)

        if args.save_checkpoint_every and epoch % args.save_checkpoint_every == 0:
            torch.save(
                {"epoch": epoch, "model_state_dict": cpu_state_dict(model), "config": config},
                out_dir / f"pooled_model_epoch_{epoch:03d}.pt",
            )

        pd.DataFrame(train_log_rows).to_csv(out_dir / "train_log.csv", index=False)
        pd.DataFrame(metric_rows).to_csv(out_dir / "epoch_metrics.csv", index=False)

        elapsed = time.time() - epoch_start
        print(f"Epoch {epoch:03d} finished in {elapsed:.1f} sec")

        if args.early_stop_patience > 0 and epochs_without_improvement >= args.early_stop_patience:
            print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
            break

    train_time_sec = time.time() - start_time

    final_state = cpu_state_dict(model)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": final_state,
            "config": config,
            "train_time_sec": train_time_sec,
            "trainable_params": int(trainable_params),
        },
        out_dir / "pooled_model_final.pt",
    )

    # If valid evaluation was disabled, no best checkpoint has been written yet.
    if best_epoch == 0:
        best_epoch = epoch
        best_metric_value = float("nan")
        best_state = copy.deepcopy(final_state)
        torch.save(
            {
                "epoch": best_epoch,
                "model_state_dict": best_state,
                "config": config,
                "best_metric": args.best_metric,
                "best_metric_value": best_metric_value,
                "trainable_params": int(trainable_params),
            },
            out_dir / "pooled_model_best.pt",
        )

    print("\nFinal test evaluation using final model")
    final_client_rows = evaluate_model_on_clients(
        model=model,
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
        round_id=epoch,
    )
    for row in final_client_rows:
        row["epoch"] = row.pop("round")
    final_client_test = pd.DataFrame(final_client_rows)
    final_client_test.to_csv(out_dir / "final_client_test.csv", index=False)

    print("\nFinal test evaluation using best-valid model")
    best_model = create_model(model_args, device)
    best_model.load_state_dict(best_state)
    best_client_rows = evaluate_model_on_clients(
        model=best_model,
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
        round_id=best_epoch,
    )
    for row in best_client_rows:
        row["epoch"] = row.pop("round")
    best_client_test = pd.DataFrame(best_client_rows)
    best_client_test.to_csv(out_dir / "best_client_test.csv", index=False)

    # Add final test rows to epoch_metrics for convenience.
    metric_rows.extend(final_client_rows)
    pd.DataFrame(metric_rows).to_csv(out_dir / "epoch_metrics.csv", index=False)

    summary = {
        "output_dir": str(out_dir),
        "clients": clients,
        "epochs_requested": args.epochs,
        "epochs_completed": int(epoch),
        "best_epoch": int(best_epoch),
        "best_metric": args.best_metric,
        "best_metric_value": best_metric_value,
        "train_time_sec": train_time_sec,
        "trainable_params": int(trainable_params),
        "final_test": final_client_test.to_dict(orient="records"),
        "best_test": best_client_test.to_dict(orient="records"),
    }
    json_dump(summary, out_dir / "summary.json")

    if args.save_final_predictions:
        model_for_pred = best_model if args.prediction_model == "best" else model
        print(f"Saving all_pred.csv from {args.prediction_model} model")
        save_all_predictions(
            out_path=out_dir / "all_pred.csv",
            client_data=client_data,
            clients=clients,
            splits=args.prediction_splits,
            model=model_for_pred,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
        )

    print("\nDone")
    print("Saved outputs to:", out_dir)
    print("Best epoch:", best_epoch, "best", args.best_metric, "=", best_metric_value)
    print("Best client test:")
    print(best_client_test.to_string(index=False))
    print("Final client test:")
    print(final_client_test.to_string(index=False))


if __name__ == "__main__":
    main()