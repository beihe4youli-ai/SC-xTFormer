#!/bin/bash
#SBATCH --job-name=datacreate
#SBATCH --output=log/logs_%j.out
#SBATCH --error=log/logs_%j.err
#SBATCH --partition=ubuntu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

mkdir -p log

## 1. dataset creation
# ./uv run python -u code/dataset_create.py \
#       --event-file EN=dataset/events_England.json \
#       --event-file FR=dataset/events_France.json \
#       --event-file DE=dataset/events_Germany.json \
#       --event-file IT=dataset/events_Italy.json \
#       --event-file ES=dataset/events_Spain.json \
#       --output processed_data/dataset.csv

## 2. split data (dataset.csv)
# ./uv run code/train_valid_test_split.py

## 3. training SC-xTFormer (fedavg)
# ./uv run python code/train_sc_xtformer_fedavg.py \
#       --clients EN FR DE IT ES \
#       --rounds 50 \
#       --local-epochs 1 \
#       --scaler-mode fit \
#       --scaler-path configs/sc-xtformer_continuous_scaler.json \
#       --output-dir result/SC-xTFormer/fedavg

## 4. training SC-xTFormer (pooled)
# ./uv run code/train_sc_xtformer_pooled.py \
#       --clients EN FR DE IT ES \
#       --epochs 50 \
#       --scaler-mode load \
#       --scaler-path configs/sc-xtformer_continuous_scaler.json \
#       --output-dir result/SC-xTFormer/pooled

## 5. training xG model
# ./uv run code/train_xg_model.py

## 6. make predictions
### fedavg
# ./uv run python -u code/export_sc_xtformer_predictions.py \
#       --mode fedavg \
#       --output-dir result/SC-xTFormer/fedavg \
#       --splits train test \
#       --output-path result/SC-xTFormer/fedavg/all_pred.csv

### pooled
# ./uv run python -u code/export_sc_xtformer_predictions.py \
#       --mode pooled \
#       --output-dir result/SC-xTFormer/pooled/ \
#       --prediction-model best \
#       --splits train test \
#       --output-path result/SC-xTFormer/pooled/all_pred.csv

## 7. calculate xT
# ./uv run python -u code/create_original_sc-xt.py \
#     --pred-path result/SC-xTFormer/pooled/all_pred.csv \
#     --xg-zone-path result/xg/xg_by_zone_model.csv \
#     --xg-col xG \
#     --output-dir result/SC-xTFormer/pooled/xt \
#     --transition-mode shared \
#     --transition-filter move \
#     --train-split-name train \
#     --gamma 1.0 \
#     --max-iter 1000 \
#     --tol 1e-10 \
#     --row-fallback identity \
#     --action-fallback global

## 8. create team-xT heatmap
# ./uv run python -u code/create_team_xt_heatmap.py \
#     --event-xt-path result/SC-xTFormer/pooled/xt/sharedT/event_xt_added.csv \
#     --processed-dir processed_data \
#     --output-dir result/SC-xTFormer/pooled/xt/team_xt_heatmaps \
#     --split test \
#     --agg sum \
#     --only-move-actions \
#     --positive-only \
#     --common-scale

./uv run python -u code/compute_team_correlation.py \
    --method-a-path result/SC-xTFormer/fedavg/xt/sharedT/event_xt_added.csv \
    --method-b-path result/SC-xTFormer/pooled/xt/sharedT/event_xt_added.csv \
    --method-a-name FedAvg \
    --method-b-name Centralized \
    --processed-dir processed_data \
    --split test \
    --corr-zone-filter nonzero_union \
    --output-dir result/SC-xTFormer/fedavg/xt/positive_team_correlations

