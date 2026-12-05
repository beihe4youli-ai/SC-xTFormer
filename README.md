
# SC-xTFormer

**SC-xTFormer** is a Transformer-based framework for football event forecasting and Expected Threat (xT) analysis. It predicts the next action and its target zone from historical event sequences, and uses the predictions to construct an xT model.

The repository also provides a comparison between **Federated Averaging (FedAvg)** across league-specific clients and a **centralized (pooled) training** approach.

## Overview

The framework consists of the following stages:

1. **Dataset Creation**: Convert Wyscout event data into a unified dataset.
2. **Data Splitting**: Generate chronological training, validation, and test sets.
3. **Model Training**: Train SC-xTFormer using FedAvg or centralized pooled training.
4. **Prediction Export**: Generate action and target-zone probability predictions.
5. **xG Estimation**: Train an expected goals (xG) model from shot events.
6. **xT Calculation**: Estimate zone-level and event-level Expected Threat values.
7. **Visualization**: Generate team-level xT heatmaps.

## Model Architecture

SC-xTFormer is a time-aware sequential Transformer designed to predict football events.

### Input Features

The model uses historical event sequences within the same match and possession.

- **Action**: Previous event type (pass, dribble, shot, or end).
- **Zone**: Previous event's spatial zone.
- **Continuous features**:
  - `deltaT`: Time interval between consecutive events.
  - `zone_s`: Distance between consecutive zone centroids.
  - `zone_deltay`: Change in the x-direction of zone centroids.
  - `zone_deltax`: Change in the y-direction of zone centroids.
  - `zone_sg`: Distance to the opponent's goal.
  - `zone_thetag`: Angle relative to the opponent's goal.

The pitch is divided into a **16 × 12 grid (192 zones)**.

### Prediction Tasks

The model performs two related prediction tasks:

1. **Target-zone prediction**: Predict the probability distribution over the 192 possible target zones.
2. **Action prediction**: Predict the next action among four classes:
   - `p`: Pass
   - `d`: Dribble
   - `s`: Shot
   - `_`: End

The action prediction is conditioned on the predicted target-zone distribution through a learned zone-conditioning embedding.

### Transformer Configuration

The default model configuration includes:

| Parameter | Default |
|---|---:|
| Action embedding dimension | 8 |
| Zone embedding dimension | 32 |
| Continuous feature dimension | 16 |
| Number of attention heads | 4 |
| Transformer encoder layers | 2 |
| Feed-forward dimension | 256 |
| Dropout | 0.10 |
| Window size | 40 |

These parameters can be modified through command-line arguments.

## Training Approaches

Two training approaches are implemented.

### 1. Federated Averaging (FedAvg)

`code/train_sc_xtformer_fedavg.py`

Each league is treated as a separate client. The model is trained locally on each client's data, and model parameters are aggregated using a FedAvg-style procedure.

This enables experiments with league-specific data distributions while evaluating a shared global model.

### 2. Centralized (Pooled) Training

`code/train_sc_xtformer_pooled.py`

All selected clients' training data are combined and used to train a single model.

This approach provides a centralized baseline for comparison with FedAvg.

> Note: The FedAvg implementation simulates client-based training and parameter aggregation within the training script. It does not require a separate federated server or networked client deployment.

## Repository Structure

```text
SC-xTFormer/
├── code/
│   ├── dataset_create.py
│   ├── train_valid_test_split.py
│   ├── train_sc_xtformer_fedavg.py
│   ├── train_sc_xtformer_pooled.py
│   ├── train_sc_xtformer_standalone.py
│   ├── export_sc_xtformer_predictions.py
│   ├── train_xg_model.py
│   ├── create_original_sc-xt.py
│   └── create_team_xt_heatmap.py
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
└── run.sh
```

Generated directories such as `dataset/`, `processed_data/`, `configs/`, and `result/` are not included in the repository and must be prepared or generated locally.

## Requirements

- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/)
- PyTorch
- NumPy
- pandas
- scikit-learn
- Matplotlib
- mplsoccer
- socceraction

The full dependency list is specified in `pyproject.toml` and `uv.lock`.

## Installation

Clone the repository:

```bash
git clone https://github.com/beihe4youli-ai/SC-xTFormer.git
cd SC-xTFormer
```

Install the dependencies using uv:

```bash
uv sync
```

## Dataset Preparation

This project expects Wyscout event data and match metadata for five leagues:

| League | Client ID | Event data | Match metadata |
|---|---|---|---|
| England | EN | `events_England.json` | `matches_England.json` |
| France | FR | `events_France.json` | `matches_France.json` |
| Germany | DE | `events_Germany.json` | `matches_Germany.json` |
| Italy | IT | `events_Italy.json` | `matches_Italy.json` |
| Spain | ES | `events_Spain.json` | `matches_Spain.json` |

Place the files in the following directory:

```text
dataset/
├── events_England.json
├── events_France.json
├── events_Germany.json
├── events_Italy.json
├── events_Spain.json
├── matches_England.json
├── matches_France.json
├── matches_Germany.json
├── matches_Italy.json
└── matches_Spain.json
```

The dataset files are not distributed with this repository. Users must obtain the data separately and ensure that they have permission to use it.

### 1. Create the unified dataset

Run:

```bash
uv run python code/dataset_create.py \
    --event-file EN=dataset/events_England.json \
    --event-file FR=dataset/events_France.json \
    --event-file DE=dataset/events_Germany.json \
    --event-file IT=dataset/events_Italy.json \
    --event-file ES=dataset/events_Spain.json \
    --output processed_data/dataset.csv
```

This script processes the event data, maps Wyscout actions into the project's action categories, and generates spatial features.

### 2. Create chronological data splits

Run:

```bash
uv run python code/train_valid_test_split.py
```

The script uses match dates to split matches chronologically within each league:

| Split | Ratio |
|---|---:|
| Training | 80% |
| Validation | 10% |
| Test | 10% |

It also checks for match overlap between splits.

The generated files include:

```text
processed_data/
├── dataset.csv
├── featureset.csv
├── train.csv
├── valid.csv
├── test.csv
└── split_manifest.csv
```

Additional split audit reports are saved under `result/data_audit/`.

## Model Training

### 1. FedAvg Training

Run the following command to train SC-xTFormer using FedAvg:

```bash
uv run python code/train_sc_xtformer_fedavg.py \
    --clients EN FR DE IT ES \
    --rounds 50 \
    --local-epochs 1 \
    --scaler-mode fit \
    --scaler-path configs/sc-xtformer_continuous_scaler.json \
    --output-dir result/SC-xTFormer/fedavg
```

The main training parameters are:

- `--clients`: Client IDs corresponding to the leagues.
- `--rounds`: Number of global aggregation rounds.
- `--local-epochs`: Number of local training epochs per round.
- `--scaler-mode`: Whether to fit or load the continuous-feature scaler.
- `--output-dir`: Directory for saving model checkpoints and results.

### 2. Centralized (Pooled) Training

Run the following command:

```bash
uv run python code/train_sc_xtformer_pooled.py \
    --clients EN FR DE IT ES \
    --epochs 50 \
    --scaler-mode load \
    --scaler-path configs/sc-xtformer_continuous_scaler.json \
    --output-dir result/SC-xTFormer/pooled
```

The pooled model uses the same feature scaling configuration as the FedAvg model, allowing a more consistent comparison.

### 3. Standalone Training

A standalone training implementation is also available:

```bash
uv run python code/train_sc_xtformer_standalone.py \
    --processed-dir processed_data \
    --output-dir result/SC-xTFormer/standalone \
    --epochs 50
```

See the script's command-line arguments for additional configuration options.

## Prediction Export

After training, predictions can be exported using:

```bash
uv run python code/export_sc_xtformer_predictions.py \
    --mode fedavg \
    --output-dir result/SC-xTFormer/fedavg \
    --splits train test \
    --output-path result/SC-xTFormer/fedavg/all_pred.csv
```

For the pooled model:

```bash
uv run python code/export_sc_xtformer_predictions.py \
    --mode pooled \
    --output-dir result/SC-xTFormer/pooled \
    --prediction-model best \
    --splits train test \
    --output-path result/SC-xTFormer/pooled/all_pred.csv
```

The exported predictions contain:

- Predicted action probabilities.
- Predicted target-zone probabilities for all 192 zones.
- Current and target zones.
- Actual target action.
- Dataset split information.

## Expected Goals (xG) Estimation

The xG model is implemented in:

`code/train_xg_model.py`

It uses a neural network to estimate the probability that a shot results in a goal.

The model uses shot-related features, including:

- Shot position (`x`, `y`).
- Shot distance.
- Shot angle.
- Relative coordinates to the opponent's goal.
- Zone-related features when available.

Train the model with:

```bash
uv run python code/train_xg_model.py
```

The script reads `processed_data/train.csv`, `valid.csv`, and `test.csv`.

Outputs are saved under:

```text
result/xg/
├── xg_model.pt
├── xg_metrics.csv
├── xg_by_zone_model.csv
├── xg_scaler.json
├── train_xg_pred.csv
├── valid_xg_pred.csv
├── test_xg_pred.csv
└── ...
```

The zone-level xG estimates are used in the subsequent xT calculation.

## Expected Threat (xT) Calculation

The script `code/create_original_sc-xt.py` calculates zone-level and event-level xT using:

- Predicted action probabilities.
- Predicted zone-transition probabilities.
- External zone-level xG estimates.

By default, the model follows the original xT formulation, combining passes and dribbles into a single move action.

Run:

```bash
uv run python code/create_original_sc-xt.py \
    --pred-path result/SC-xTFormer/pooled/all_pred.csv \
    --xg-zone-path result/xg/xg_by_zone_model.csv \
    --xg-col xG \
    --output-dir result/SC-xTFormer/pooled/xt \
    --transition-mode shared \
    --transition-filter move \
    --train-split-name train \
    --gamma 1.0 \
    --max-iter 1000 \
    --tol 1e-10 \
    --row-fallback identity \
    --action-fallback global
```

Two transition modes are available:

- `shared`: Uses a shared transition matrix for passes and dribbles.
- `split`: Uses separate transition matrices for passes and dribbles.

For move actions, event-level xT added is calculated as:

\[
xT_{\mathrm{added}} = xT_{\mathrm{target}} - xT_{\mathrm{current}}
\]

Shot values are separately evaluated using the xG estimate at the shot zone.

## Visualization

Team-level xT heatmaps can be generated using:

`code/create_team_xt_heatmap.py`

Example:

```bash
uv run python code/create_team_xt_heatmap.py \
    --event-xt-path result/SC-xTFormer/pooled/xt/sharedT/event_xt_added.csv \
    --processed-dir processed_data \
    --output-dir result/SC-xTFormer/pooled/xt/team_xt_heatmaps \
    --split test \
    --agg sum \
    --only-move-actions \
    --positive-only \
    --common-scale
```

The script generates team-level heatmaps and summary CSV files.

## Notes

- The dataset files are not included in this repository.
- The match metadata JSON files are required for chronological splitting.
- The training scripts automatically select CUDA when available; CPU execution is also supported.
- The default model parameters can be adjusted through command-line arguments.
- The `run.sh` file contains example commands for a Slurm-based environment. Check its paths and commands against the current repository before using it as a complete pipeline.

## License

No license has been specified for this repository yet. Please contact the repository owner for permissions regarding reuse and redistribution.
