# -*- coding: utf-8 -*-
"""
Minimal edited xG training script.

  1. Save train/valid/test shot-level xG predictions.
  2. Save xG metrics: Brier score, ROC-AUC, log loss, accuracy.
  3. Save calibration CSV/PNG.
  4. Save zone-level xG table for xT calculation.
  5. Keep pos_weight available as an option, but default it to False for probability calibration.
  6. Use fixed Wyscout-oriented goal coordinates: opponent goal at x=100, y=50.
  7. Save both xG and xG_model columns in the zone-level xG table for downstream compatibility.
"""

#%%
import os
import json
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import brier_score_loss, roc_auc_score, log_loss
import matplotlib.pyplot as plt

#%%
train = pd.read_csv("./processed_data/train.csv")
valid = pd.read_csv("./processed_data/valid.csv")
test = pd.read_csv("./processed_data/test.csv")

#%% hyperparameter
epochs = 50
batch_size, num_workers = 256, 0
lr = 0.0005

# xG は確率校正が重要なので、初期値は False にしています。
# goal/非goalの分類を強めたい場合だけ True にしてください。
USE_POS_WEIGHT = False

# zone別xGを作るときの平滑化係数
XG_ZONE_SMOOTHING_ALPHA = 20.0

# Project coordinate convention:
# Wyscout coordinates are attack-team oriented, with the opponent goal at x=100, y=50.
# The pitch is normalized to 100 x 100 in this project, so the 7.32m goal width
# is scaled from a 68m real pitch width to the normalized y-axis.
GOAL_X = 100.0
GOAL_Y = 50.0
GOAL_WIDTH = 7.32 / 68.0 * 100.0

#%% xG feature engineering
def add_shot_features(df, base_df=None):
    df = df.copy()

    # Use fixed goal coordinates for reproducibility.
    # Do not infer goal position from max/min coordinates, because a few out-of-range
    # coordinates can otherwise shift the goal location.
    goal_x = GOAL_X
    goal_y = GOAL_Y
    goal_width = GOAL_WIDTH

    dx = goal_x - df["x"]
    dy = goal_y - df["y"]
    df["shot_distance"] = np.sqrt(dx ** 2 + dy ** 2)

    left_post_y = goal_y - goal_width / 2
    right_post_y = goal_y + goal_width / 2
    angle_left = np.arctan2(left_post_y - df["y"], goal_x - df["x"])
    angle_right = np.arctan2(right_post_y - df["y"], goal_x - df["x"])
    df["shot_angle"] = np.abs(angle_right - angle_left)
    df["shot_angle"] = np.minimum(df["shot_angle"], 2 * np.pi - df["shot_angle"])

    df["shot_dx"] = dx
    df["shot_dy"] = dy
    df["shot_abs_dy"] = np.abs(dy)

    return df

train = add_shot_features(train)
valid = add_shot_features(valid, base_df=train)
test = add_shot_features(test, base_df=train)

#%% use only shots
shot_label = "s"

train_shot = train.loc[(train["act"] == shot_label) & train["goal"].notna()].copy()
valid_shot = valid.loc[(valid["act"] == shot_label) & valid["goal"].notna()].copy()
test_shot = test.loc[(test["act"] == shot_label) & test["goal"].notna()].copy()

#%% features
feature_cols = [
    "x",
    "y",
    "zone",
    "shot_distance",
    "shot_angle",
    "shot_dx",
    "shot_dy",
    "shot_abs_dy",
]

optional_cols = ["s", "thetag", "zone_s", "zone_thetag"]
feature_cols += [c for c in optional_cols if c in train_shot.columns]

target_col = "goal"

#%% scaling
scaler = MinMaxScaler(feature_range=(0, 1))

train_x = scaler.fit_transform(train_shot[feature_cols])
valid_x = scaler.transform(valid_shot[feature_cols]) if len(valid_shot) > 0 else np.empty((0, len(feature_cols)))
test_x = scaler.transform(test_shot[feature_cols]) if len(test_shot) > 0 else np.empty((0, len(feature_cols)))

train_y = train_shot[target_col].astype(float).to_numpy().reshape(-1, 1)
valid_y = valid_shot[target_col].astype(float).to_numpy().reshape(-1, 1)
test_y = test_shot[target_col].astype(float).to_numpy().reshape(-1, 1)

#%% dataset
def make_dataset(x, y):
    x_tensor = torch.tensor(x, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)
    return TensorDataset(x_tensor, y_tensor)

train_dataset = make_dataset(train_x, train_y)
valid_dataset = make_dataset(valid_x, valid_y)
test_dataset = make_dataset(test_x, test_y)

train_loader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size, num_workers=num_workers, drop_last=False)
# Evaluation/prediction loader must keep the original row order.
# Do not use train_loader here because it has shuffle=True.
train_eval_loader = DataLoader(train_dataset, shuffle=False, batch_size=batch_size, num_workers=num_workers, drop_last=False)
valid_loader = DataLoader(valid_dataset, shuffle=False, batch_size=batch_size, num_workers=num_workers, drop_last=False)
test_loader = DataLoader(test_dataset, shuffle=False, batch_size=batch_size, num_workers=num_workers, drop_last=False)

#%% model
class XGModel(nn.Module):
    def __init__(self, input_dim):
        super(XGModel, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)

#%% loss
def make_pos_weight(y):
    positives = float((y == 1).sum())
    negatives = float((y == 0).sum())
    if positives == 0:
        return torch.tensor([1.0])
    return torch.tensor([negatives / positives])

pos_weight = make_pos_weight(train_y)
pos_weight_tensor = None


def cost_function(y, y_head):
    if USE_POS_WEIGHT and pos_weight_tensor is not None:
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    else:
        criterion = nn.BCEWithLogitsLoss()
    return criterion(y_head, y)

#%% epoch
def model_epoch(dataloader, model, optimiser, epochtype):
    if len(dataloader) == 0:
        print("no data in this dataloader")
        return 0.0, 0.0

    if epochtype == "train":
        model.train()
    else:
        model.eval()

    loss_rollingmean = 0.0
    correct = 0
    total = 0

    for batch, (X, Y) in enumerate(dataloader):
        X, Y = X.to(device), Y.to(device)

        pred = model(X)
        Loss = cost_function(Y, pred)
        loss_rollingmean = loss_rollingmean + (Loss - loss_rollingmean) / (1 + batch)

        pred_label = (torch.sigmoid(pred) >= 0.5).float()
        correct += (pred_label == Y).sum().item()
        total += Y.numel()

        if epochtype == "train":
            optimiser.zero_grad()
            Loss.backward()
            optimiser.step()

        if batch % 100 == 0:
            print(f"loss: {Loss.item():>7f} | batch: {batch}/{len(dataloader)} | lr: {optimiser.param_groups[0]['lr']}")

    loss_rollingmean = loss_rollingmean.detach().cpu().numpy().item()
    accuracy = correct / total if total > 0 else 0.0

    print("epoch ended")
    print(f"Epoch loss: mean: {loss_rollingmean:>7f}")
    print(f"Epoch accuracy: {accuracy:>7f}")

    return loss_rollingmean, accuracy

#%% train
def model_train(epochs):
    global model

    torch.cuda.empty_cache()
    import gc
    gc.collect()

    model = XGModel(input_dim=len(feature_cols)).to(device)
    optimiser = optim.Adam(model.parameters(), lr=lr, eps=1e-16)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, factor=.1, patience=3, verbose=True)

    trainloss_hist = pd.DataFrame(columns=["epoch", "trn_L", "trn_accuracy"])
    time_start = datetime.now()

    for t in range(epochs):
        torch.cuda.empty_cache()
        gc.collect()

        print(f"Epoch {t}\n-------------------------------")
        trainloss = model_epoch(train_loader, model, optimiser, "train")

        epochloss = pd.DataFrame(np.concatenate((np.array([t]), np.asarray(trainloss)))).T
        epochloss.columns = trainloss_hist.columns
        trainloss_hist = pd.concat([trainloss_hist, epochloss], ignore_index=True)

        scheduler.step(trainloss[0])

        if optimiser.param_groups[0]["lr"] < 1E-7:
            break

    train_time = (datetime.now() - time_start).total_seconds()
    trainable_params_num = sum(p.numel() for p in model.parameters() if p.requires_grad)

    with torch.no_grad():
        valid_loss = model_epoch(valid_loader, model, optimiser, "valid")

    with torch.no_grad():
        test_loss = model_epoch(test_loader, model, optimiser, "test")

    return trainloss_hist, train_time, trainable_params_num, model.state_dict(), valid_loss, test_loss

#%% predict
def predict(dataloader_x):
    if len(dataloader_x) == 0:
        return torch.empty((0, 1))

    all_pred = []
    with torch.no_grad():
        model.eval()
        for batch, (X, Y) in enumerate(dataloader_x):
            X = X.to(device)
            pred = torch.sigmoid(model(X))
            all_pred.append(pred.detach().cpu())

    return torch.cat(all_pred, dim=0)

#%% diagnostics
def safe_auc(y_true, y_prob):
    y_true = np.asarray(y_true).astype(float)
    y_prob = np.asarray(y_prob).astype(float)
    if len(np.unique(y_true)) < 2:
        return np.nan
    return roc_auc_score(y_true, y_prob)


def compute_metrics(split_name, y_true, y_prob):
    y_true = np.asarray(y_true).reshape(-1).astype(float)
    y_prob = np.asarray(y_prob).reshape(-1).astype(float)
    y_prob_clip = np.clip(y_prob, 1e-6, 1 - 1e-6)

    if len(y_true) == 0:
        return {
            "split": split_name,
            "n_shots": 0,
            "goal_rate": np.nan,
            "mean_xG": np.nan,
            "brier": np.nan,
            "auc": np.nan,
            "log_loss": np.nan,
            "accuracy_at_0_5": np.nan,
        }

    return {
        "split": split_name,
        "n_shots": len(y_true),
        "goal_rate": float(y_true.mean()),
        "mean_xG": float(y_prob.mean()),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "auc": float(safe_auc(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob_clip, labels=[0, 1])),
        "accuracy_at_0_5": float(((y_prob >= 0.5).astype(float) == y_true).mean()),
    }


def save_predictions(split_name, shot_df, loader):
    pred = predict(loader).numpy().reshape(-1)
    out = shot_df.reset_index(drop=False).copy()
    out = out.rename(columns={"index": "row_id_in_split"})
    out["xG_model"] = pred
    out.to_csv(f"./result/xg/{split_name}_xg_pred.csv", index=False)
    return out


def make_calibration_table(pred_df, n_bins=10):
    if len(pred_df) == 0:
        return pd.DataFrame(columns=["bin", "n", "mean_pred", "observed_rate"])

    df = pred_df.copy()
    df["xG_bin"] = pd.qcut(df["xG_model"], q=n_bins, labels=False, duplicates="drop")
    cal = (
        df.groupby("xG_bin")
        .agg(
            n=("xG_model", "size"),
            mean_pred=("xG_model", "mean"),
            observed_rate=("goal", "mean"),
        )
        .reset_index()
        .rename(columns={"xG_bin": "bin"})
    )
    return cal


def save_calibration_plot(calibration_df, out_path, title):
    if len(calibration_df) == 0:
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    ax.plot(
        calibration_df["mean_pred"].to_numpy(),
        calibration_df["observed_rate"].to_numpy(),
        marker="o",
        label="Model",
    )
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed goal rate")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_xg_by_zone(train_pred):
    all_zones = pd.DataFrame({"zone": np.arange(1, 193)})
    global_xg = float(train_pred["xG_model"].mean()) if len(train_pred) > 0 else 0.0

    zone_stats = (
        train_pred.groupby("zone")
        .agg(
            n_shots=("xG_model", "size"),
            xG_raw=("xG_model", "mean"),
            goal_rate=("goal", "mean"),
        )
        .reset_index()
    )

    out = all_zones.merge(zone_stats, on="zone", how="left")
    out["n_shots"] = out["n_shots"].fillna(0).astype(int)
    out["xG_raw"] = out["xG_raw"].fillna(global_xg)
    out["goal_rate"] = out["goal_rate"].fillna(global_xg)
    out["xG_smoothed"] = (
        out["n_shots"] * out["xG_raw"] + XG_ZONE_SMOOTHING_ALPHA * global_xg
    ) / (out["n_shots"] + XG_ZONE_SMOOTHING_ALPHA)

    # Downstream xT scripts can read either column directly.
    # Some scripts expect xG, while older commands may pass --external-xg-col xG_model.
    out["xG"] = out["xG_smoothed"]
    out["xG_model"] = out["xG_smoothed"]
    out["global_xG"] = global_xg
    out["smoothing_alpha"] = XG_ZONE_SMOOTHING_ALPHA
    return out

#%%
if __name__ == '__main__':
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    pos_weight_tensor = pos_weight.to(device)

    print("device:", device)
    print("USE_POS_WEIGHT:", USE_POS_WEIGHT)
    print("pos_weight:", float(pos_weight.item()))
    print("train shots:", len(train_dataset))
    print("valid shots:", len(valid_dataset))
    print("test shots:", len(test_dataset))
    print("features:", feature_cols)

    os.makedirs("result/xg", exist_ok=True)

    train_loss, train_time, trainable_params_num, model_parameter, valid_loss, test_loss = model_train(epochs)

    train_loss.to_csv("./result/xg/train_loss.csv", index=False)
    pd.DataFrame(valid_loss).T.to_csv("./result/xg/valid_loss.csv", index=False)
    pd.DataFrame(test_loss).T.to_csv("./result/xg/test_loss.csv", index=False)
    pd.DataFrame([train_time, trainable_params_num]).T.to_csv("./result/xg/train_time_num_params.csv", index=False)

    torch.save(model_parameter, "./result/xg/xg_model.pt")

    scaler_info = {
        "feature_cols": feature_cols,
        "scaler_min": scaler.min_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "data_min": scaler.data_min_.tolist(),
        "data_max": scaler.data_max_.tolist(),
        "use_pos_weight": USE_POS_WEIGHT,
        "pos_weight": float(pos_weight.item()),
        "goal_x": GOAL_X,
        "goal_y": GOAL_Y,
        "goal_width": GOAL_WIDTH,
    }

    with open("./result/xg/xg_scaler.json", "w", encoding="utf-8") as f:
        json.dump(scaler_info, f, ensure_ascii=False, indent=2)

    # Save shot-level predictions for all splits.
    # Use train_eval_loader for train predictions to preserve row order.
    train_pred = save_predictions("train", train_shot, train_eval_loader)
    valid_pred = save_predictions("valid", valid_shot, valid_loader)
    test_pred = save_predictions("test", test_shot, test_loader)

    # Save metrics.
    metrics = pd.DataFrame([
        compute_metrics("train", train_pred["goal"], train_pred["xG_model"]),
        compute_metrics("valid", valid_pred["goal"], valid_pred["xG_model"]),
        compute_metrics("test", test_pred["goal"], test_pred["xG_model"]),
    ])
    metrics.to_csv("./result/xg/xg_metrics.csv", index=False)
    print("\nxG metrics")
    print(metrics)

    # Save calibration outputs.
    for split_name, pred_df in [("train", train_pred), ("valid", valid_pred), ("test", test_pred)]:
        cal = make_calibration_table(pred_df, n_bins=10)
        cal.to_csv(f"./result/xg/{split_name}_xg_calibration.csv", index=False)
        save_calibration_plot(
            cal,
            f"./result/xg/{split_name}_xg_calibration.png",
            f"xG calibration: {split_name}",
        )

    # Save zone-level xG table for xT calculation. Use train only.
    xg_by_zone = make_xg_by_zone(train_pred)
    xg_by_zone.to_csv("./result/xg/xg_by_zone_model.csv", index=False)

    print("\nSaved outputs to: xg")