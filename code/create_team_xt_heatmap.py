# -*- coding: utf-8 -*-
"""

input:
    result/SC-xTFormer/fedavg/xt/sharedT/event_xt_added.csv
    processed_data/train.csv
    processed_data/valid.csv
    processed_data/test.csv

output:
    result/SC-xTFormer/fedavg/xt/team_xt_heatmaps/
        team_{TID}.png
        team_zone_xt_table.csv
        heatmap_summary.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


NUM_X_GRID = 16
NUM_Y_GRID = 12
NUM_ZONES = NUM_X_GRID * NUM_Y_GRID


# Utility
def project_root_from_script() -> Path:
    p = Path(__file__).resolve()
    if p.parent.name == "code":
        return p.parent.parent
    return Path.cwd().resolve()


def parse_args() -> argparse.Namespace:
    root = project_root_from_script()

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--event-xt-path",
        type=str,
        default="result/SC-xTFormer/fedavg/xt/sharedT/event_xt_added.csv",
        help="Path to event-level xT-added CSV."
    )
    ap.add_argument(
        "--processed-dir",
        type=str,
        default="processed_data",
        help="Directory containing train.csv / valid.csv / test.csv"
    )
    ap.add_argument(
        "--output-dir",
        type=str,
        default="result/SC-xTFormer/fedavg/xt/team_xt_heatmaps",
        help="Directory to save team heatmaps."
    )
    ap.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "valid", "test", "all"],
        help="Which split to use when attaching metadata / plotting."
    )
    ap.add_argument(
        "--agg",
        type=str,
        default="sum",
        choices=["sum", "mean"],
        help="Aggregation over events within each team-zone."
    )
    ap.add_argument(
        "--value-col",
        type=str,
        default=None,
        help="Column name for xT-added values. If omitted, auto-detect."
    )
    ap.add_argument(
        "--team-col",
        type=str,
        default="TID",
        help="Team ID column name."
    )
    ap.add_argument(
        "--comp-col",
        type=str,
        default="comp",
        help="Competition column name."
    )
    ap.add_argument(
        "--only-move-actions",
        action="store_true",
        help="Use only pass/dribble rows if action column exists."
    )
    ap.add_argument(
        "--positive-only",
        action="store_true",
        help="Clip xT-added at 0 and visualize only positive contributions."
    )
    ap.add_argument(
        "--common-scale",
        action="store_true",
        help="Use a common color scale across all teams."
    )
    ap.add_argument(
        "--cmap",
        type=str,
        default="Reds",
        help="Matplotlib colormap."
    )
    ap.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Saved figure dpi."
    )
    ap.add_argument(
        "--vmax-percentile",
        type=float,
        default=99.0,
        help="If common-scale is used, vmax is determined by this percentile."
    )
    return ap.parse_args()


# Load helpers
def load_event_xt(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"event xT CSV not found: {path}")
    df = pd.read_csv(path)
    if len(df) == 0:
        raise ValueError(f"event xT CSV is empty: {path}")
    return df


def load_split_rows(processed_dir: Path, split: str) -> pd.DataFrame:
    split_frames = []

    split_names = ["train", "valid", "test"] if split == "all" else [split]

    global_offset = 0
    for split_name in ["train", "valid", "test"]:
        csv_path = processed_dir / f"{split_name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing split file: {csv_path}")

        df = pd.read_csv(csv_path)
        df = df.reset_index(drop=True).copy()
        df["split"] = split_name
        df["local_row_idx"] = np.arange(len(df), dtype=int)
        df["global_row_idx"] = global_offset + np.arange(len(df), dtype=int)

        global_offset += len(df)

        if split == "all" or split_name in split_names:
            split_frames.append(df)

    if not split_frames:
        raise ValueError("No split data loaded.")

    out = pd.concat(split_frames, ignore_index=True)
    return out


def detect_value_col(df: pd.DataFrame, explicit_col: Optional[str] = None) -> str:
    if explicit_col is not None:
        if explicit_col not in df.columns:
            raise ValueError(f"Specified value column not found: {explicit_col}")
        return explicit_col

    candidates = [
        "xT_added",
        "delta_xT",
        "delta_xt",
        "xt_added",
        "positive_xT_added",
        "delta_xT_positive",
    ]
    for c in candidates:
        if c in df.columns:
            return c

    raise ValueError(
        "Could not detect xT value column. "
        f"Available columns: {list(df.columns)}"
    )


def detect_zone_col(df: pd.DataFrame) -> str:
    candidates = [
        "current_zone",
        "zone",
        "start_zone",
        "source_zone",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(
        "Could not detect zone column. "
        f"Available columns: {list(df.columns)}"
    )


def detect_action_col(df: pd.DataFrame) -> Optional[str]:
    candidates = [
        "target_act",
        "act",
        "action",
        "next_action",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def attach_team_info_if_needed(
    event_df: pd.DataFrame,
    split_rows: pd.DataFrame,
    team_col: str,
    comp_col: str,
) -> pd.DataFrame:

    out = event_df.copy()

    if (
        team_col in out.columns
        and comp_col in out.columns
        and out[team_col].notna().all()
        and out[comp_col].notna().all()
    ):
        return out

    if "split" not in out.columns or "current_idx" not in out.columns:
        raise ValueError(
            "event_xt_added.csv requires split and current_idx."
        )

    # 古いTID・comp列が存在する場合は削除してから再結合
    out = out.drop(
        columns=[team_col, comp_col],
        errors="ignore",
    )

    out["split"] = out["split"].astype(str)
    out["_idx"] = pd.to_numeric(
        out["current_idx"], errors="raise"
    ).astype("int64")

    # split内の行番号と、全split連結時の行番号の両方を試す
    for index_col in ["local_row_idx", "global_row_idx"]:

        meta = split_rows[
            ["split", index_col, team_col, comp_col, "zone"]
        ].copy()

        meta["split"] = meta["split"].astype(str)
        meta = meta.rename(
            columns={
                index_col: "_idx",
                "zone": "_matched_zone",
            }
        )

        merged = out.merge(
            meta,
            on=["split", "_idx"],
            how="left",
            validate="many_to_one",
        )

        complete = (
            merged[team_col].notna()
            & merged[comp_col].notna()
        )

        zone_match = (
            pd.to_numeric(merged["_matched_zone"])
            == pd.to_numeric(merged["current_zone"])
        )

        print(
            f"{index_col}: "
            f"metadata matched={int(complete.sum())}/{len(merged)}, "
            f"zone matched={int(zone_match.sum())}/{len(merged)}"
        )

        if complete.all() and zone_match.all():
            print(f"Successfully attached team info using {index_col}")

            return merged.drop(
                columns=["_idx", "_matched_zone"]
            )

    raise ValueError(
        "Could not attach team metadata consistently. "
        "Check current_idx numbering and the processed split files."
    )


# Aggregation
def prepare_event_table(
    event_df: pd.DataFrame,
    value_col: str,
    zone_col: str,
    action_col: Optional[str],
    only_move_actions: bool,
    positive_only: bool,
    team_col: str,
    comp_col: str,
) -> pd.DataFrame:
    df = event_df.copy()

    # keep needed columns
    keep_cols = [team_col, comp_col, zone_col, value_col]
    if action_col is not None:
        keep_cols.append(action_col)

    missing = [c for c in keep_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df[keep_cols].copy()

    # zone normalization (1..192)
    df[zone_col] = pd.to_numeric(df[zone_col], errors="coerce")
    df = df[df[zone_col].notna()].copy()
    df[zone_col] = df[zone_col].astype(int)

    # if zones are 0-indexed, convert to 1-indexed
    if df[zone_col].min() == 0 and df[zone_col].max() <= NUM_ZONES - 1:
        df[zone_col] = df[zone_col] + 1

    df = df[df[zone_col].between(1, NUM_ZONES)].copy()

    # numeric xT
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df[df[value_col].notna()].copy()

    # filter move actions if requested
    if only_move_actions and action_col is not None:
        df[action_col] = df[action_col].astype(str)
        df = df[df[action_col].isin(["p", "d", "pass", "dribble"])].copy()

    # positive only
    if positive_only:
        df[value_col] = df[value_col].clip(lower=0.0)

    return df


def aggregate_team_zone(
    df: pd.DataFrame,
    team_col: str,
    comp_col: str,
    zone_col: str,
    value_col: str,
    agg: str,
) -> pd.DataFrame:
    if agg == "sum":
        g = df.groupby([comp_col, team_col, zone_col], as_index=False)[value_col].sum()
    elif agg == "mean":
        g = df.groupby([comp_col, team_col, zone_col], as_index=False)[value_col].mean()
    else:
        raise ValueError(f"Unsupported agg: {agg}")

    return g


def build_team_zone_matrix(
    team_zone_df: pd.DataFrame,
    team_col: str,
    comp_col: str,
    zone_col: str,
    value_col: str,
) -> pd.DataFrame:
    teams = team_zone_df[[comp_col, team_col]].drop_duplicates().copy()
    all_zones = pd.DataFrame({zone_col: np.arange(1, NUM_ZONES + 1)})

    tables = []
    for _, row in teams.iterrows():
        comp = row[comp_col]
        tid = row[team_col]

        sub = team_zone_df[
            (team_zone_df[comp_col] == comp) &
            (team_zone_df[team_col] == tid)
        ][[zone_col, value_col]].copy()

        sub = all_zones.merge(sub, on=zone_col, how="left")
        sub[value_col] = sub[value_col].fillna(0.0)
        sub[comp_col] = comp
        sub[team_col] = tid
        tables.append(sub[[comp_col, team_col, zone_col, value_col]])

    return pd.concat(tables, ignore_index=True)


# =========================================================
# Plot
# =========================================================
def zone_vector_to_matrix(zone_values_1indexed: np.ndarray) -> np.ndarray:
    """
    zone 1..192
    assumed order: zone = y_bin * 16 + x_bin + 1
    reshape to (12,16)
    """
    return zone_values_1indexed.reshape(NUM_Y_GRID, NUM_X_GRID)


def plot_single_team_heatmap(
    team_df: pd.DataFrame,
    comp: str,
    tid: int,
    zone_col: str,
    value_col: str,
    out_path: Path,
    dpi: int = 200,
    cmap: str = "Reds",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> Tuple[float, float, float]:
    sub = team_df.sort_values(zone_col).copy()
    vec = sub[value_col].to_numpy(dtype=float)
    mat = zone_vector_to_matrix(vec)

    fig, ax = plt.subplots(figsize=(8.0, 5.2))

    im = ax.imshow(
        mat,
        origin="lower",
        extent=[0, 100, 0, 100],
        aspect="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )

    for x in np.linspace(0, 100, NUM_X_GRID + 1):
        ax.axvline(x, linewidth=0.35, alpha=0.25, color="black")
    for y in np.linspace(0, 100, NUM_Y_GRID + 1):
        ax.axhline(y, linewidth=0.35, alpha=0.25, color="black")

    ax.set_title(f"Team xT heatmap | comp={comp}, TID={tid}")
    ax.set_xlabel("Pitch x")
    ax.set_ylabel("Pitch y")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(value_col)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return float(np.min(vec)), float(np.mean(vec)), float(np.max(vec))


# Main
def main() -> None:
    args = parse_args()

    root = project_root_from_script()
    event_xt_path = (root / args.event_xt_path).resolve()
    processed_dir = (root / args.processed_dir).resolve()
    output_dir = (root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading event xT: {event_xt_path}")
    event_df = load_event_xt(event_xt_path)
    if args.split != "all":
        event_df = event_df.loc[
        event_df["split"].astype(str) == args.split
    ].copy()

    print(f"Filtered event rows ({args.split}): {len(event_df)}")

    value_col = detect_value_col(event_df, args.value_col)
    zone_col = detect_zone_col(event_df)
    action_col = detect_action_col(event_df)

    print(f"Detected value_col: {value_col}")
    print(f"Detected zone_col: {zone_col}")
    print(f"Detected action_col: {action_col}")

    print("Loading processed split rows...")
    split_rows = load_split_rows(processed_dir, args.split)

    print("Attaching team information if needed...")
    event_df = attach_team_info_if_needed(
        event_df=event_df,
        split_rows=split_rows,
        team_col=args.team_col,
        comp_col=args.comp_col,
    )

    print("Preparing event table...")
    prepared = prepare_event_table(
        event_df=event_df,
        value_col=value_col,
        zone_col=zone_col,
        action_col=action_col,
        only_move_actions=args.only_move_actions,
        positive_only=args.positive_only,
        team_col=args.team_col,
        comp_col=args.comp_col,
    )

    print("Aggregating team-zone values...")
    team_zone = aggregate_team_zone(
        df=prepared,
        team_col=args.team_col,
        comp_col=args.comp_col,
        zone_col=zone_col,
        value_col=value_col,
        agg=args.agg,
    )

    full_team_zone = build_team_zone_matrix(
        team_zone_df=team_zone,
        team_col=args.team_col,
        comp_col=args.comp_col,
        zone_col=zone_col,
        value_col=value_col,
    )

    # save aggregated table
    team_zone_table_path = output_dir / "team_zone_xt_table.csv"
    full_team_zone.to_csv(team_zone_table_path, index=False)

    # determine common scale if requested
    vmin = None
    vmax = None
    if args.common_scale:
        vals = full_team_zone[value_col].to_numpy(dtype=float)
        if args.positive_only:
            vmin = 0.0
        else:
            vmin = float(np.min(vals))
        vmax = float(np.percentile(vals, args.vmax_percentile))
        if vmax <= vmin:
            vmax = float(np.max(vals))

        print(f"Common scale enabled: vmin={vmin:.6f}, vmax={vmax:.6f}")

    # plot all teams
    summary_rows = []
    teams = full_team_zone[[args.comp_col, args.team_col]].drop_duplicates()

    print(f"Number of teams: {len(teams)}")

    for _, row in teams.iterrows():
        comp = row[args.comp_col]
        tid = row[args.team_col]

        team_df = full_team_zone[
            (full_team_zone[args.comp_col] == comp) &
            (full_team_zone[args.team_col] == tid)
        ].copy()

        out_path = output_dir / f"{comp}_team_{tid}.png"

        min_val, mean_val, max_val = plot_single_team_heatmap(
            team_df=team_df,
            comp=str(comp),
            tid=int(tid),
            zone_col=zone_col,
            value_col=value_col,
            out_path=out_path,
            dpi=args.dpi,
            cmap=args.cmap,
            vmin=vmin,
            vmax=vmax,
        )

        summary_rows.append({
            "comp": comp,
            "TID": tid,
            "output_path": str(out_path),
            "min_value": min_val,
            "mean_value": mean_val,
            "max_value": max_val,
            "n_zones": len(team_df),
        })

        print(f"Saved: {out_path}")

    summary_df = pd.DataFrame(summary_rows).sort_values(["comp", "TID"]).reset_index(drop=True)
    summary_path = output_dir / "heatmap_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\nDone.")
    print(f"Saved aggregated table: {team_zone_table_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved heatmaps to: {output_dir}")


if __name__ == "__main__":
    main()