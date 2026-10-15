# -*- coding: utf-8 -*-
"""
train_valid_test_split_5league_chrono_fixed.py

Create chronological train/valid/test splits for the 5-league Wyscout dataset.

Main behavior:
  - Read processed_data/dataset.csv
  - Add zone-based continuous features used by SC-xTFormer
  - Join match_date from dataset/matches_*.json using comp + raw_matchId
  - Split matches chronologically within each league: first 80% train, next 10% valid, last 10% test
  - Save processed_data/featureset.csv, train.csv, valid.csv, test.csv
  - Save processed_data/split_manifest.csv with comp, raw_matchId, MID, split, match_date, client

Run from project root:
  ./uv run code/train_valid_test_split.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


TRAIN_RATIO = 0.8
VALID_RATIO = 0.1
TEST_RATIO = 0.1

N_ZONES = 192
NUM_X_GRID = 16
NUM_Y_GRID = 12

MATCH_FILES = {
    "EN": "dataset/matches_England.json",
    "FR": "dataset/matches_France.json",
    "DE": "dataset/matches_Germany.json",
    "IT": "dataset/matches_Italy.json",
    "ES": "dataset/matches_Spain.json",
}


# ---------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------


def get_project_root() -> Path:
    """
    This script is intended to be placed in project_root/code/.
    The project root is therefore the parent of the code directory.
    """
    return Path(__file__).resolve().parents[1]


PROJECT_ROOT = get_project_root()


def project_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


# ---------------------------------------------------------------------
# Arguments / validation
# ---------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create chronological 5-league train/valid/test splits."
    )
    parser.add_argument("--dataset", default="processed_data/dataset.csv")
    parser.add_argument("--processed-dir", default="processed_data")
    parser.add_argument("--audit-dir", default="result/data_audit")
    parser.add_argument("--train-ratio", type=float, default=TRAIN_RATIO)
    parser.add_argument("--valid-ratio", type=float, default=VALID_RATIO)
    parser.add_argument("--test-ratio", type=float, default=TEST_RATIO)
    parser.add_argument(
        "--keep-split-column-in-featureset",
        action="store_true",
        help="Keep split column in featureset.csv. By default it is kept for traceability.",
    )
    args = parser.parse_args()

    args.dataset = project_path(args.dataset)
    args.processed_dir = project_path(args.processed_dir)
    args.audit_dir = project_path(args.audit_dir)

    total = args.train_ratio + args.valid_ratio + args.test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError(
            f"Split ratios must sum to 1.0, but got "
            f"train+valid+test={total:.6f}"
        )

    return args


def require_columns(df: pd.DataFrame, cols: Iterable[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


# ---------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------


def add_zone_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Add SC-xTFormer zone features.

    Note:
      The original project convention is preserved:
        - zone_deltay stores the x-direction zone-centroid difference
        - zone_deltax stores the y-direction zone-centroid difference
    """
    data = data.copy()

    zone_cols = [f"zone_degree_{i + 1}" for i in range(N_ZONES)]
    require_columns(data, zone_cols, "dataset")

    data["zone"] = (
        data[zone_cols]
        .idxmax(axis=1)
        .str.replace("zone_degree_", "", regex=False)
        .astype(int)
    )

    grid_width = 100.0 / NUM_X_GRID
    grid_height = 100.0 / NUM_Y_GRID

    centroid_x = []
    centroid_y = []
    for g_y in range(NUM_Y_GRID):
        for g_x in range(NUM_X_GRID):
            centroid_x.append((g_x + 0.5) * grid_width)
            centroid_y.append((g_y + 0.5) * grid_height)

    centroid_x = np.asarray(centroid_x, dtype=float)
    centroid_y = np.asarray(centroid_y, dtype=float)

    zone_idx = data["zone"].to_numpy(dtype=int) - 1
    if zone_idx.min() < 0 or zone_idx.max() >= N_ZONES:
        raise ValueError(
            f"zone index outside 1..{N_ZONES}: "
            f"min={zone_idx.min() + 1}, max={zone_idx.max() + 1}"
        )

    curr_cx = centroid_x[zone_idx]
    curr_cy = centroid_y[zone_idx]

    prev_cx = np.insert(curr_cx[:-1], 0, curr_cx[0])
    prev_cy = np.insert(curr_cy[:-1], 0, curr_cy[0])

    # Preserve the original naming convention.
    data["zone_deltay"] = curr_cx - prev_cx
    data["zone_deltax"] = curr_cy - prev_cy

    data["zone_s"] = (
        (data["zone_deltax"].to_numpy() * 1.05) ** 2
        + (data["zone_deltay"].to_numpy() * 0.68) ** 2
    ) ** 0.5

    data["zone_sg"] = (
        ((curr_cx - 100.0) * 1.05) ** 2
        + ((curr_cy - 50.0) * 0.68) ** 2
    ) ** 0.5

    data["zone_thetag"] = np.abs(
        np.arctan2((curr_cy - 50.0) * 0.68, (curr_cx - 100.0) * 1.05)
    )

    # Reset movement features at match/possession boundaries.
    boundary_mask = (
        (data["MID"] != data["MID"].shift(1))
        | (data["PID"] != data["PID"].shift(1))
        | (data.index == 0)
    )

    cols_to_reset = [
        "s",
        "zone_s",
        "deltax",
        "deltay",
        "zone_deltax",
        "zone_deltay",
    ]
    existing_reset_cols = [c for c in cols_to_reset if c in data.columns]
    data.loc[boundary_mask, existing_reset_cols] = 0.0

    return data


# ---------------------------------------------------------------------
# Chronological split
# ---------------------------------------------------------------------


def load_match_dates() -> pd.DataFrame:
    frames = []

    for comp, rel_path in MATCH_FILES.items():
        path = project_path(rel_path)
        if not path.exists():
            raise FileNotFoundError(f"Match file not found: {path}")

        m = pd.read_json(path)
        require_columns(m, ["wyId", "dateutc"], str(path))

        tmp = m[["wyId", "dateutc"]].copy()
        tmp["comp"] = comp
        tmp = tmp.rename(columns={"wyId": "raw_matchId"})
        tmp["raw_matchId"] = tmp["raw_matchId"].astype(str)
        tmp["match_date"] = pd.to_datetime(tmp["dateutc"], errors="coerce", utc=True)

        frames.append(tmp[["comp", "raw_matchId", "match_date"]])

    match_dates = pd.concat(frames, ignore_index=True)

    if match_dates["match_date"].isna().any():
        bad = match_dates[match_dates["match_date"].isna()].head(20)
        raise ValueError(f"Some match_date values could not be parsed:\n{bad}")

    duplicated = match_dates.duplicated(["comp", "raw_matchId"], keep=False)
    if duplicated.any():
        bad = match_dates.loc[duplicated].sort_values(["comp", "raw_matchId"]).head(20)
        raise ValueError(f"Duplicated comp/raw_matchId in match date table:\n{bad}")

    return match_dates


def make_chronological_split(
    data: pd.DataFrame,
    train_ratio: float,
    valid_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    require_columns(data, ["comp", "MID", "raw_matchId"], "featureset")

    data = data.copy()
    data["raw_matchId"] = data["raw_matchId"].astype(str)

    match_dates = load_match_dates()

    match_table = (
        data[["comp", "MID", "raw_matchId"]]
        .drop_duplicates()
        .merge(match_dates, on=["comp", "raw_matchId"], how="left", validate="many_to_one")
    )

    if match_table["match_date"].isna().any():
        bad = match_table[match_table["match_date"].isna()].head(20)
        raise ValueError(
            "Some matches could not be matched to match_date. "
            "Check comp/raw_matchId.\n"
            f"{bad}"
        )

    # Validate one comp/raw_matchId corresponds to one MID in the current dataset.
    duplicated_match_keys = match_table.duplicated(["comp", "raw_matchId"], keep=False)
    if duplicated_match_keys.any():
        bad = match_table.loc[duplicated_match_keys].sort_values(["comp", "raw_matchId"]).head(20)
        raise ValueError(f"One comp/raw_matchId maps to multiple MIDs:\n{bad}")

    split_rows = []

    for comp, g in match_table.groupby("comp", sort=True):
        # IMPORTANT: split by match_date, not by MID.
        g = g.sort_values(["match_date", "raw_matchId", "MID"]).reset_index(drop=True)
        n = len(g)

        n_train = int(round(n * train_ratio))
        n_valid = int(round(n * valid_ratio))

        # Let test absorb rounding differences.
        n_train = min(n_train, n)
        n_valid = min(n_valid, n - n_train)

        g["split"] = "test"
        if n_train > 0:
            g.loc[: n_train - 1, "split"] = "train"
        if n_valid > 0:
            g.loc[n_train : n_train + n_valid - 1, "split"] = "valid"

        split_rows.append(g)

    split_table = pd.concat(split_rows, ignore_index=True)
    split_table["client"] = split_table["comp"]

    out = data.merge(
        split_table[["comp", "MID", "split", "match_date", "client"]],
        on=["comp", "MID"],
        how="left",
        validate="many_to_one",
    )

    if out["split"].isna().any():
        bad = out.loc[out["split"].isna(), ["comp", "MID", "raw_matchId"]].drop_duplicates().head(20)
        raise ValueError(f"Some rows did not receive a split label:\n{bad}")

    split_manifest = split_table[["comp", "raw_matchId", "MID", "split", "match_date", "client"]].copy()
    split_manifest = split_manifest.sort_values(["comp", "match_date", "MID"]).reset_index(drop=True)

    return out, split_manifest


# ---------------------------------------------------------------------
# Checks and reports
# ---------------------------------------------------------------------


def match_key_set(df: pd.DataFrame) -> set[tuple[str, int]]:
    return set(zip(df["comp"].astype(str), df["MID"].astype(int)))


def assert_no_match_overlap(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame) -> None:
    train_keys = match_key_set(train)
    valid_keys = match_key_set(valid)
    test_keys = match_key_set(test)

    assert train_keys.isdisjoint(valid_keys), "train/valid match overlap detected"
    assert train_keys.isdisjoint(test_keys), "train/test match overlap detected"
    assert valid_keys.isdisjoint(test_keys), "valid/test match overlap detected"


def create_overlap_report(split_manifest: pd.DataFrame) -> pd.DataFrame:
    split_names = ["train", "valid", "test"]
    records = []

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a = split_names[i]
            b = split_names[j]

            keys_a = set(
                zip(
                    split_manifest.loc[split_manifest["split"] == a, "comp"],
                    split_manifest.loc[split_manifest["split"] == a, "MID"],
                )
            )
            keys_b = set(
                zip(
                    split_manifest.loc[split_manifest["split"] == b, "comp"],
                    split_manifest.loc[split_manifest["split"] == b, "MID"],
                )
            )
            overlap = sorted(list(keys_a & keys_b))

            records.append(
                {
                    "split_a": a,
                    "split_b": b,
                    "n_overlap_matches": len(overlap),
                    "overlap_comp_mid_sample": ";".join(
                        f"{comp}:{mid}" for comp, mid in overlap[:20]
                    ),
                }
            )

    return pd.DataFrame(records)


def create_summary(split_manifest: pd.DataFrame) -> pd.DataFrame:
    return (
        split_manifest.groupby(["comp", "split", "client"], dropna=False)
        .agg(
            n_matches=("MID", "nunique"),
            min_mid=("MID", "min"),
            max_mid=("MID", "max"),
            min_match_date=("match_date", "min"),
            max_match_date=("match_date", "max"),
        )
        .reset_index()
        .sort_values(["comp", "split", "client"])
    )


def create_chronology_report(split_manifest: pd.DataFrame) -> pd.DataFrame:
    records = []
    for comp, g in split_manifest.groupby("comp", sort=True):
        ranges = (
            g.groupby("split")["match_date"]
            .agg(["min", "max"])
            .rename(columns={"min": "min_date", "max": "max_date"})
        )

        train_max = ranges.loc["train", "max_date"] if "train" in ranges.index else pd.NaT
        valid_min = ranges.loc["valid", "min_date"] if "valid" in ranges.index else pd.NaT
        valid_max = ranges.loc["valid", "max_date"] if "valid" in ranges.index else pd.NaT
        test_min = ranges.loc["test", "min_date"] if "test" in ranges.index else pd.NaT

        chronological_ok = bool(train_max <= valid_min and valid_max <= test_min)

        records.append(
            {
                "comp": comp,
                "train_max": train_max,
                "valid_min": valid_min,
                "valid_max": valid_max,
                "test_min": test_min,
                "chronological_ok": chronological_ok,
            }
        )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------


def main() -> None:
    args = parse_args()

    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset not found: {args.dataset}")

    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.audit_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.dataset)

    require_columns(data, ["comp", "MID", "PID", "raw_matchId"], "dataset")

    # Basic league sanity check before splitting.
    expected_comps = set(MATCH_FILES.keys())
    observed_comps = set(data["comp"].dropna().astype(str).unique())
    missing_comps = sorted(expected_comps - observed_comps)
    if missing_comps:
        raise ValueError(f"dataset.csv is missing competitions: {missing_comps}")

    data = add_zone_features(data)
    data, split_manifest = make_chronological_split(
        data,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
    )

    # Save featureset with split/match_date/client for traceability.
    data.to_csv(args.processed_dir / "featureset.csv", index=False)

    train = data.loc[data["split"] == "train"].drop(columns=["split"])
    valid = data.loc[data["split"] == "valid"].drop(columns=["split"])
    test = data.loc[data["split"] == "test"].drop(columns=["split"])

    assert_no_match_overlap(train, valid, test)

    train.to_csv(args.processed_dir / "train.csv", index=False)
    valid.to_csv(args.processed_dir / "valid.csv", index=False)
    test.to_csv(args.processed_dir / "test.csv", index=False)
    split_manifest.to_csv(args.processed_dir / "split_manifest.csv", index=False)

    summary = create_summary(split_manifest)
    overlap_report = create_overlap_report(split_manifest)
    chronology_report = create_chronology_report(split_manifest)

    summary.to_csv(args.audit_dir / "split_manifest_summary.csv", index=False)
    overlap_report.to_csv(args.audit_dir / "split_manifest_overlap_check.csv", index=False)
    chronology_report.to_csv(args.audit_dir / "split_manifest_chronology_check.csv", index=False)

    print("Saved:")
    print(args.processed_dir / "featureset.csv")
    print(args.processed_dir / "train.csv")
    print(args.processed_dir / "valid.csv")
    print(args.processed_dir / "test.csv")
    print(args.processed_dir / "split_manifest.csv")

    print("\nMatch counts by comp/split/client:")
    print(summary.to_string(index=False))

    print("\nChronology check:")
    print(chronology_report.to_string(index=False))

    print("\nOverlap check:")
    print(overlap_report.to_string(index=False))

    print("\nRow counts:")
    print({"train": len(train), "valid": len(valid), "test": len(test)})

    print("\nRows by split/comp:")
    print(data.groupby(["split", "comp"]).size().to_string())

    print("\nZone check:")
    print(data["zone"].min(), data["zone"].max(), data["zone"].nunique())

    if not chronology_report["chronological_ok"].all():
        raise RuntimeError(
            "Chronological split check failed. See "
            f"{args.audit_dir / 'split_manifest_chronology_check.csv'}"
        )


if __name__ == "__main__":
    main()