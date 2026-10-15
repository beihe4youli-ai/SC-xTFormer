# -*- coding: utf-8 -*-

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

print(os.getcwd())

def parse_league_file(value):
    if "=" not in value:
        raise ValueError(
            "Each --event-file must be CODE=PATH, "
            "for example ES=dataset/events_Spain.json"
        )

    code, path = value.split("=", 1)
    code = code.strip()
    path = path.strip()

    if not code:
        raise ValueError(f"Empty league/client code in --event-file: {value}")

    if not Path(path).exists():
        raise FileNotFoundError(f"Event file not found: {path}")

    return code, path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create SC-xTFormer processed dataset from Wyscout event JSON files."
    )

    parser.add_argument(
        "--event-file",
        action="append",
        required=True,
        help=(
            "Input Wyscout event file as CODE=PATH. "
            "Can be specified multiple times. "
            "Example: --event-file ES=dataset/events_Spain.json"
        ),
    )

    parser.add_argument(
        "--output",
        default="./processed_data/dataset.csv",
        help="Output CSV path.",
    )

    return parser.parse_args()


args = parse_args()
league_files = [parse_league_file(v) for v in args.event_file]
output_path = args.output

frames = []

for league_code, json_path in league_files:
    print(league_code, json_path)
    dfraw = pd.read_json(json_path)

    dfred = dfraw[
        [
            "teamId",
            "matchId",
            "eventSec",
            "matchPeriod",
            "positions",
            "eventName",
            "subEventName",
            "tags",
        ]
    ].copy()

    dfred.insert(0, "league", league_code)
    frames.append(dfred)

df = pd.concat(frames, ignore_index=True)

# ---------------------------------------------------------------------
# 5-league safety fixes
# ---------------------------------------------------------------------
# Keep the original Wyscout matchId for traceability, but make the working
# matchId globally unique across leagues. This prevents matches from different
# leagues with the same raw matchId from being merged accidentally.
df["raw_matchId"] = df["matchId"]
df["match_uid"] = df["league"].astype(str) + "_" + df["raw_matchId"].astype(str)
df["matchId"] = pd.factorize(df["match_uid"])[0] + 1

# The original one-league code uses the name `comp`; keep it as the league code
# so the downstream code can run unchanged while preserving league information.
df["comp"] = df["league"]

dforig = df.copy()  # all operations performed on df, but keeping an original just in case we need to refer to it later

# %% Basic trimming

# identify goals and own-goals from the tags metadata
#####
df["goal"] = ""

idx = df["tags"].astype(str).str.contains("{'id': 101}", regex=False)
df.loc[idx, "goal"] = "goal"

idx = df["tags"].astype(str).str.contains("{'id': 102}", regex=False)
df.loc[idx, "goal"] = "own-goal"

# identify offensive dribbles from the tags metadata
#####
df["off_dribble"] = False

idx0 = df["subEventName"] == "Ground attacking duel"
idx1 = df["tags"].astype(str).str.contains("{'id': 501}", regex=False)
idx2 = df["tags"].astype(str).str.contains("{'id': 502}", regex=False)
idx3 = df["tags"].astype(str).str.contains("{'id': 503}", regex=False)
idx4 = df["tags"].astype(str).str.contains("{'id': 504}", regex=False)
idx5 = np.logical_or.reduce((idx1, idx2, idx3, idx4))
idx6 = np.logical_and(idx0, idx5)
df.loc[idx6, "off_dribble"] = True


# identify successful touches
#####
df["good_tch"] = False

idx0 = df["subEventName"] == "Touch"
idx1 = df["tags"].astype(str).str.contains("[]", regex=False)
idx2 = np.logical_and(idx0, idx1)
df.loc[idx2, "good_tch"] = True


df = df.drop("tags", axis=1)

# process co-ordinate data
#####
df["positions"] = df["positions"].astype(str).str.replace(r"\[\{'y': ", "")
df["positions"] = df["positions"].astype(str).str.replace(r" 'x': ", "")
df["positions"] = df["positions"].astype(str).str.replace(r"\}, \{'y': ", ",")
df["positions"] = df["positions"].astype(str).str.replace(r"\}\]", "")
dfpos = df["positions"].str.split(",", expand=True)
dfpos.columns = ["y0", "x0", "y1", "x1"]
dfpos = dfpos.loc[:, ["x0", "y0", "x1", "y1"]]

df = pd.concat([df, dfpos], axis=1)
df = df.drop("positions", axis=1)

# %% Start second half time at 60 minutes

# np.unique(df['matchPeriod'])
# np.max(df.loc[df['matchPeriod']=="1H","eventSec"])   # 3302s = 55m
# np.max(df.loc[df['matchPeriod']=="2H","eventSec"])   # 3537s = 59m
# np.max(df.loc[df['matchPeriod']=="E1","eventSec"])   # 1117s = 18m
# np.max(df.loc[df['matchPeriod']=="E2","eventSec"])   # 1163s = 18m
# np.max(df.loc[df['matchPeriod']=="P","eventSec"])    # 680s  = 12m

df.loc[df["matchPeriod"] == "2H", "eventSec"] = (
    df.loc[df["matchPeriod"] == "2H", "eventSec"] + 60 * 60
)  # start second half time at 60 minutes
df.loc[df["matchPeriod"] == "E1", "eventSec"] = (
    df.loc[df["matchPeriod"] == "E1", "eventSec"] + 120 * 60
)  # start ET1 at 120 minutes
df.loc[df["matchPeriod"] == "E2", "eventSec"] = (
    df.loc[df["matchPeriod"] == "E2", "eventSec"] + 150 * 60
)  # start ET2 at 150 minutes
df.loc[df["matchPeriod"] == "P", "eventSec"] = (
    df.loc[df["matchPeriod"] == "P", "eventSec"] + 180 * 60
)  # start Pens at 180 minutes
df = df.drop("matchPeriod", axis=1)

# %% Make goal and own-goal events

rows_to_add = []

idx = np.where(df["goal"] == "goal")[0]
for goal_idx in idx:
    temprow = pd.DataFrame.copy(df.iloc[goal_idx, :])
    temprow["subEventName"] = "goal"
    rows_to_add.append(pd.DataFrame(temprow).T)

idx = np.where(df["goal"] == "own-goal")[0]
for own_goal_idx in idx:
    temprow = pd.DataFrame.copy(df.iloc[own_goal_idx, :])
    temprow["subEventName"] = "own-goal"
    rows_to_add.append(pd.DataFrame(temprow).T)

if rows_to_add:
    df = pd.concat([df] + rows_to_add, ignore_index=True)

# %% Sort df (so things are back in event order after the goal concatenation above)


df = df.sort_values(by=["comp", "matchId", "eventSec"])

# %% Filter out unwanted actions and map WyScout actions according to my project
#     'initial encoding' scheme. This is a simplification of the WyScout actions,
#     however later, the actions are simplified further.


df["actcomb"] = df["eventName"] + "_" + df["subEventName"]

# np.unique(df["act"])

simple_actions = [
    "Foul_Foul",
    "Foul_Hand foul",
    "Foul_Late card foul",
    "Foul_Out of game foul",
    "Foul_Protest",
    "Foul_Simulation",
    "Foul_Time lost foul",
    "Foul_Violent Foul",
    "Offside_",
    "Free Kick_Corner",
    "Free Kick_Free Kick",
    "Free Kick_Free kick cross",
    "Free Kick_Free kick shot",
    "Free Kick_Goal kick",
    "Free Kick_Penalty",
    "Free Kick_Throw in",
    "Pass_Cross",
    "Pass_Hand pass",
    "Pass_Head pass",
    "Pass_High pass",
    "Pass_Launch",
    "Pass_Simple pass",
    "Pass_Smart pass",
    "Shot_Shot",
    "Shot_goal",
    "Free Kick_goal",
    "Others on the ball_own-goal",
    "Pass_own-goal",
    "Duel_Ground attacking duel",
    "Others on the ball_Acceleration",
    "Others on the ball_Clearance",
    "Others on the ball_Touch",
]
idx = np.isin(df["actcomb"], simple_actions)
df = df.loc[idx, :]

df["act"] = ""
##### x
idx = np.isin(
    df["actcomb"],
    [
        "Foul_Foul",
        "Foul_Hand foul",
        "Foul_Late card foul",
        "Foul_Out of game foul",
        "Foul_Protest",
        "Foul_Simulation",
        "Foul_Time lost foul",
        "Foul_Violent Foul",
        "Offside_",
    ],
)
df.loc[idx, "act"] = "x"

##### 0
idx = df["actcomb"] == "Free Kick_Goal kick"
df.loc[idx, "act"] = "0"

##### 1
idx = df["actcomb"] == "Free Kick_Throw in"
df.loc[idx, "act"] = "1"

##### 2
idx = df["actcomb"] == "Free Kick_Corner"
df.loc[idx, "act"] = "2"

##### 3
idx = df["actcomb"] == "Free Kick_Free Kick"
df.loc[idx, "act"] = "3"

##### 4
idx = df["actcomb"] == "Free Kick_Free kick cross"
df.loc[idx, "act"] = "4"

##### 5
idx = df["actcomb"] == "Free Kick_Free kick shot"
df.loc[idx, "act"] = "5"

##### 6
idx = df["actcomb"] == "Free Kick_Penalty"
df.loc[idx, "act"] = "6"

##### c
idx = df["actcomb"] == "Pass_Cross"
df.loc[idx, "act"] = "c"

##### p
idx = np.isin(
    df["actcomb"],
    [
        "Pass_Hand pass",
        "Pass_Head pass",
        "Pass_High pass",
        "Pass_Launch",
        "Pass_Simple pass",
        "Pass_Smart pass",
    ],
)
df.loc[idx, "act"] = "p"

##### s
idx = df["actcomb"] == "Shot_Shot"
df.loc[idx, "act"] = "s"

##### g
idx = np.isin(df["actcomb"], ["Shot_goal", "Free Kick_goal"])
df.loc[idx, "act"] = "g"

##### h
idx = np.isin(df["actcomb"], ["Others on the ball_own-goal", "Pass_own-goal"])
df.loc[idx, "act"] = "h"

##### d
idx = df["off_dribble"] == True
df.loc[idx, "act"] = "d"

##### t
idx = np.isin(df["actcomb"], ["Others on the ball_Acceleration"])
df.loc[idx, "act"] = "t"

idx = df["good_tch"] == True
df.loc[idx, "act"] = "t"

##### o
idx = np.isin(df["actcomb"], ["Others on the ball_Clearance"])
df.loc[idx, "act"] = "o"


# %% Determine possession (and filter out actions not by the team in possession)


df["pos"] = 0
df = df.reset_index(drop=True)

for i in range(df.shape[0]):
    # Reset possession at match boundaries. This is essential after concatenating
    # multiple leagues; otherwise the last possession of one match can leak into
    # the first possession of the next match when the teamId/pos happens to match.
    if i == 0 or df.loc[i, "matchId"] != df.loc[i - 1, "matchId"]:
        df.loc[i, "pos"] = df.loc[i, "teamId"]
    else:
        prevpos = df.loc[i - 1, "pos"]
        curact = df.loc[i, "act"]
        curteam = df.loc[i, "teamId"]
        if prevpos == curteam:
            df.loc[i, "pos"] = curteam
        else:
            if np.isin(
                curact,
                ["0", "1", "2", "3", "4", "5", "6", "c", "p", "s", "g", "t", "d", "o"],
            ):
                df.loc[i, "pos"] = curteam
            else:
                df.loc[i, "pos"] = prevpos
# most possession ends up just being the same as the team who is performing the action (in our truncated list of actions)
# but there are occassions where possession is retained despite an action from the other team - in particular when the other team fouls

# filter out actions not by the team in possession
df = df.loc[df["teamId"] == df["pos"], :]
df = df.reset_index(drop=True)
# remove events that aren't part of the scheme
idx = df["act"] != ""
df = df.loc[idx, :]
df = df.reset_index(drop=True)

# %% Tidying up to improve performance


df = df.drop(["eventName", "subEventName"], axis=1)
df["eventSec"] = df["eventSec"].astype(int)
df = df.loc[
    :,
    [
        "comp",
        "raw_matchId",
        "matchId",
        "teamId",
        "eventSec",
        "pos",
        "act",
        "x0",
        "y0",
        "x1",
        "y1",
    ],
]

# %% Determine score difference

df3 = df.copy()  # backup

##########
# make a matchlog - which team played which during each match
df["matchteam"] = df["matchId"].astype(str) + "_" + df["teamId"].astype(str)
matchteams = np.unique(df["matchteam"])
matchteams = np.array(matchteams, dtype=str)

matchlog = pd.DataFrame(matchteams, columns=["matchteam"])
matchlog.insert(1, "team_vs", 0)

matchlog["team_vs"] = matchlog["team_vs"].astype(object)
for i in range(len(matchlog)):
    # i = 0
    temp0 = matchlog.loc[i, "matchteam"]
    temp0match = str.split(temp0, "_")[0]
    temp1matchteams = matchteams[
        np.flatnonzero(np.char.find(matchteams, temp0match + "_") != -1)
    ]
    matchlog.loc[i, "team_vs"] = str(temp1matchteams[temp1matchteams != temp0][0])
    if i % 100 == 0:
        print(i)

matchlog["team_vs2"] = matchlog["team_vs"].str.split("_").str[1]

##########
# assign team played against
df = pd.merge(
    df,
    matchlog.loc[:, ["matchteam", "team_vs2"]],
    left_on="matchteam",
    right_on="matchteam",
    how="left",
)
df = df.rename({"team_vs2": "team_vs"}, axis=1)

df.team_vs = pd.to_numeric(df.team_vs)

##########
# assign score advantage
df["scrad"] = 0
matches = np.unique(df["matchId"])
for j in range(len(matches)):
    # j=0
    m = matches[j]
    print(m, j)

    matchidx = df["matchId"] == m
    matchidxn = np.where(matchidx)[0]
    match_start_idxn = min(matchidxn)
    match_end_idxn = max(matchidxn)

    # assign scrad for goals
    goals_idxn = np.where(np.logical_and(df["act"] == "g", df["matchId"] == m))[0]
    num_goals = len(goals_idxn)
    for i in range(num_goals):
        goal_idxn = goals_idxn[i]
        goal_scored_by = df.loc[goal_idxn]["teamId"]
        df.loc[
            np.logical_and(
                np.isin(np.arange(len(df)), np.arange(goal_idxn, match_end_idxn + 1)),
                df["teamId"] == goal_scored_by,
            ),
            "scrad",
        ] += 1
        df.loc[
            np.logical_and(
                np.isin(np.arange(len(df)), np.arange(goal_idxn, match_end_idxn + 1)),
                df["team_vs"] == goal_scored_by,
            ),
            "scrad",
        ] -= 1

    # assign scrad for own-goals
    goals_idxn = np.where(np.logical_and(df["act"] == "h", df["matchId"] == m))[
        0
    ]  # same code as above, just now act type "h" (own-goal), as opposed to "g" (goal)
    num_goals = len(goals_idxn)
    for i in range(num_goals):
        print(i)
        goal_idxn = goals_idxn[i]
        goal_scored_by = df.loc[goal_idxn][
            "team_vs"
        ]  # team_vs get the goal, when it is an own-goal
        df.loc[
            np.logical_and(
                np.isin(np.arange(len(df)), np.arange(goal_idxn, match_end_idxn + 1)),
                df["teamId"] == goal_scored_by,
            ),
            "scrad",
        ] += 1
        df.loc[
            np.logical_and(
                np.isin(np.arange(len(df)), np.arange(goal_idxn, match_end_idxn + 1)),
                df["team_vs"] == goal_scored_by,
            ),
            "scrad",
        ] -= 1

    if j % 100 == 0:
        print(j)
# %% Distance and bearing

# 文字列のままだとエラーになるゴミ（{ や } や クォーテーション）をきれいに削除する
for col in ['x0', 'y0', 'x1', 'y1']:
    if col in df.columns:
        # 文字列型にキャストした上で、不要な記号を根こそぎ消去して数字だけにする
        df[col] = df[col].astype(str).str.replace(r'[^0-9.-]', '', regex=True)
        
        # もし空文字（""）になってしまった場所があれば、一旦 NaN（欠損値）に変える
        df[col] = df[col].replace('', np.nan)

print("--- 座標データのクリーニングが完了しました ---")

df.x0 = pd.to_numeric(df.x0)
df.y0 = pd.to_numeric(df.y0)
df.x1 = pd.to_numeric(df.x1)
df.y1 = pd.to_numeric(df.y1)

x00 = (
    df[1:]["x0"].to_numpy() * 1.05
)  # to scale for the actual dimensions of a soccer pitch...
x01 = df[:-1]["x0"].to_numpy() * 1.05
y00 = df[1:]["y0"].to_numpy() * 0.68
y01 = df[:-1]["y0"].to_numpy() * 0.68

s = ((x00 - x01) ** 2 + (y00 - y01) ** 2) ** 0.5
s = np.append(s, 0)
df["dist"] = s

theta = np.arctan2(y00 - y01, x00 - x01) / np.pi * 180
theta = np.append(theta, 0)
df["theta"] = theta


matches = np.unique(df["matchId"])
j = 1
for j in range(len(matches)):
    m = matches[j]
    matchidx = df["matchId"] == m
    matchidxn = np.where(matchidx)[0]
    # match_start_idxn = min(matchidxn)
    match_end_idxn = max(matchidxn)
    df.loc[match_end_idxn, "dist"] = 0
    df.loc[match_end_idxn, "theta"] = 0

    if j % 100 == 0:
        print(j)

################################################################################################
# Time difference
################################################################################################
t00 = df[:-1]["eventSec"].to_numpy()
t01 = df[1:]["eventSec"].to_numpy()


t = t01 - t00
t = np.append(0, t)
t[t > 60] = 60
t[t < 0] = 0

df["deltaT"] = t

# %% Add phase tags

p00 = df[1:]["pos"].to_numpy()
p01 = df[:-1]["pos"].to_numpy()

# New possession if possession team changes OR the match changes.
# The match-boundary term prevents MID/PID windows from ever crossing matches.
m00 = df[1:]["matchId"].to_numpy()
m01 = df[:-1]["matchId"].to_numpy()

new_possession_idxn = np.where((p00 != p01) | (m00 != m01))[0] + 1

df["posID"] = 0

posID = np.zeros(df.shape[0])
i = 0
for p in new_possession_idxn:
    posID[p:] += 1
    i += 1
    if i % 1000 == 0:
        print(i)

df["posID"] = posID
df["posID"] = df["posID"].astype(int)


##########################################################################################
#  PRE-PROCESS THE DATA
##########################################################################################
# trim, re-arrange
df = df.drop(["teamId", "x1", "y1", "matchteam", "team_vs"], axis=1)
df = df.loc[
    :,
    [
        "comp",
        "raw_matchId",
        "matchId",
        "pos",
        "posID",
        "act",
        "eventSec",
        "deltaT",
        "x0",
        "y0",
        "dist",
        "theta",
        "scrad",
    ],
]
df.columns = [
    "comp",
    "raw_matchId",
    "MID",
    "TID",
    "PID",
    "act",
    "T",
    "deltaT",
    "x0",
    "y0",
    "s",
    "theta",
    "scrad",
]


# add a row in after possession change
temp0 = df["PID"].to_numpy()
chgpos_idxn = np.where(temp0[1:] != temp0[:-1])[0] + 1

idxn_small = np.array([])
idxn = np.array([])
for i in range(len(chgpos_idxn)):
    if i == 0:
        slice_start = 0
    else:
        slice_start = slice_end + 1  # noqa: F821
    slice_end = chgpos_idxn[i] - 1
    idxn_small = np.append(
        idxn_small, np.append(np.arange(slice_start, slice_end + 1), slice_end)
    )

    if np.logical_or(i % 5000 == 0, i == len(chgpos_idxn) - 1):
        print(i)
        print("appending idxn_small to idxn, and clearing idxn_small")
        idxn = np.append(idxn, idxn_small)
        idxn_small = np.array([])

df = df.iloc[idxn]
df = df.reset_index(drop=True)

# change action to '_' as last action of possession, but keep everything else the same
temp02 = df["PID"].to_numpy()
chgpos_idxn2 = np.where(temp02[1:] != temp02[:-1])[0]
df.loc[chgpos_idxn2, "act"] = "_"
df.loc[chgpos_idxn2, "deltaT"] = 0
df.loc[chgpos_idxn2, "s"] = 0
df.loc[chgpos_idxn2, "theta"] = 0.5


# %% FEATURE ENGINEERING: TIDY + SCALE

# Column tidy-up: re-arrange column order, and use slightly shorter names
##########
# df = df.loc[:,["comp","TID","MID","PID","act","T","deltaT","x0","y0","s","theta","scrad"]]
df = df.loc[
    :,
    [
        "comp",
        "raw_matchId",
        "TID",
        "MID",
        "PID",
        "act",
        "T",
        "deltaT",
        "y0",
        "x0",
        "s",
        "theta",
        "scrad",
    ],
]  # replace with the above - new nbook01
df.columns = [
    "comp",
    "raw_matchId",
    "TID",
    "MID",
    "PID",
    "act",
    "T",
    "deltaT",
    "x",
    "y",
    "s",
    "theta",
    "scrad",
]


# simplify actions further: apply simplified actions schema
##########
df = df.loc[df["act"] != "x", :]
df = df.reset_index(drop=True)
df.loc[df["act"] == "0", "act"] = "p"
df.loc[df["act"] == "1", "act"] = "p"
df.loc[df["act"] == "2", "act"] = "p"
df.loc[df["act"] == "3", "act"] = "p"
df.loc[df["act"] == "4", "act"] = "p"
df.loc[df["act"] == "5", "act"] = "s"
df.loc[df["act"] == "6", "act"] = "s"
df.loc[df["act"] == "t", "act"] = "d"
df.loc[df["act"] == "o", "act"] = "p"
df.loc[df["act"] == "c", "act"] = "p"

# add deltax, deltay
##########
before = df["x"][:-1].to_numpy()
now = df["x"][1:].to_numpy()
delta = now - before
delta = np.append(np.array(0.0), delta)
df["deltax"] = delta

before = df["y"][:-1].to_numpy()
now = df["y"][1:].to_numpy()
delta = now - before
delta = np.append(np.array(0.0), delta)
df["deltay"] = delta

# recompute deltat: version above was scaled, but leaving scaling same as T aids comprehension when trying performing diagnostics
##########
before = df["T"][:-1].to_numpy()
now = df["T"][1:].to_numpy()
delta = now - before
delta = np.append(np.array(0.0), delta)
df["deltaT"] = delta
# df.loc[df["deltaT"] < 0,"deltaT"] = 0.
# df.loc[df["deltaT"] > 0.01,"deltaT"] = 0.01

# Reset temporal and movement deltas at match/possession boundaries.
# These deltas are based on the previous row, so the first row of a match or
# possession should not inherit movement/time from the previous sequence.
seq_boundary = (df["MID"] != df["MID"].shift(1)) | (df["PID"] != df["PID"].shift(1))
df.loc[seq_boundary, ["deltax", "deltay", "deltaT"]] = 0

# drop theta
##########
df = df.drop(
    "theta", axis=1
)  # we don't need theta any more - deltax0 and deltay0 have this feature covered, and are better than theta

# recompute s: version above was scaled, but leaving raw aids comprehension when trying performing diagnostics
##########
df["s"] = ((df["deltax"] * 1.05) ** 2 + (df["deltay"] * 0.68) ** 2) ** 0.5
##########
# opponent's goal is at x=1.0, y=0.5
# add sg, thetag: distance and angle to goal
df["sg"] = (((df["x"] - 100) * 1.05) ** 2 + ((df["y"] - 50) * 0.68) ** 2) ** 0.5
df["thetag"] = np.abs(np.arctan2((df["y"] - 50) * 0.68, (df["x"] - 100) * 1.05))

# %% swap back x and y to wyscout format and recalculate some of the features
df.columns = [
    "comp",
    "raw_matchId",
    "TID",
    "MID",
    "PID",
    "act",
    "T",
    "deltaT",
    "y",
    "x",
    "s",
    "scrad",
    "deltay",
    "deltax",
    "sg",
    "thetag",
]
df["s"] = ((df["deltax"] * 1.05) ** 2 + (df["deltay"] * 0.68) ** 2) ** 0.5
df["sg"] = (((df["x"] - 100) * 1.05) ** 2 + ((df["y"] - 50) * 0.68) ** 2) ** 0.5
df["thetag"] = np.abs(np.arctan2((df["y"] - 50) * 0.68, (df["x"] - 100) * 1.05))

# %% remove game that consist of owngoal
game_w_h = df.loc[df["act"] == "h", "MID"]
df2 = df[:]
for i in game_w_h:
    df2 = df2.drop(df2[df2.MID == i].index)

# %%get the row before goal and create features goal
df2["goal"] = 0
temp = df2[df2.act == "g"].index
temp = temp - 1
df2.loc[temp, "goal"] = 1

# %% remove row with action g
df2 = df2.drop(df2[df2.act == "g"].index)


# GOAL_TERMINAL_PATCH_START
# Treat goal=1 events as terminal attacking events.
# Minimal change:
#   - If a goal=1 event is followed by another event in the same MID/PID
#     and the next event is not already "_", insert an artificial "_" row
#     immediately after the goal event.
#   - The following same-MID/PID segment is assigned a new PID so that the
#     goal-ending possession does not continue into p/d/s events.
df2 = df2.reset_index(drop=True)

same_pos_next_after_goal = (
    (df2["MID"] == df2["MID"].shift(-1))
    & (df2["PID"] == df2["PID"].shift(-1))
)

needs_goal_terminal_end = (
    (df2["goal"] == 1)
    & same_pos_next_after_goal
    & (df2["act"].shift(-1) != "_")
)

goal_terminal_idx = np.where(needs_goal_terminal_end)[0]

if len(goal_terminal_idx) > 0:
    df2["_goal_terminal_order"] = np.arange(len(df2)) * 2
    artificial_goal_end_rows = []

    max_pid_for_goal_terminal = int(df2["PID"].max())

    for goal_idx in goal_terminal_idx:
        current_mid = df2.loc[goal_idx, "MID"]
        current_pid = df2.loc[goal_idx, "PID"]

        # Split only the part after this goal that still has the same MID/PID.
        # This prevents goal=1 -> p/d/s from being treated as one possession.
        max_pid_for_goal_terminal += 1
        post_goal_same_pid_mask = (
            (df2.index > goal_idx)
            & (df2["MID"] == current_mid)
            & (df2["PID"] == current_pid)
        )
        df2.loc[post_goal_same_pid_mask, "PID"] = max_pid_for_goal_terminal

        # Insert an artificial terminal row after the goal-scoring event.
        goal_end_row = df2.loc[goal_idx].copy()
        goal_end_row["act"] = "_"
        goal_end_row["goal"] = 0
        goal_end_row["deltaT"] = 0
        goal_end_row["deltax"] = 0
        goal_end_row["deltay"] = 0
        goal_end_row["s"] = 0
        goal_end_row["_goal_terminal_order"] = df2.loc[goal_idx, "_goal_terminal_order"] + 1

        artificial_goal_end_rows.append(goal_end_row)

    df2 = pd.concat([df2, pd.DataFrame(artificial_goal_end_rows)], ignore_index=True)
    df2 = (
        df2
        .sort_values("_goal_terminal_order")
        .drop(columns=["_goal_terminal_order"])
        .reset_index(drop=True)
    )

    print(f"Inserted {len(goal_terminal_idx)} artificial goal-terminal '_' rows.")
else:
    print("No goal-terminal patch rows were needed.")
# GOAL_TERMINAL_PATCH_END
# %% fix deltaT error (<0) due to new match and limit the maximum time to 60
df2.loc[df2["deltaT"] < 0, "deltaT"] = 0
df2.loc[df2["deltaT"] > 60, "deltaT"] = 60

# %% create c mean clustering for the coordinate, m=2 how fuzzy
df3 = df2[:]
num_x_grid = 16
num_y_grid= 12
total_zones = num_x_grid * num_y_grid

grid_width = 100.0 / num_x_grid
grid_height = 100.0 / num_y_grid

centroid_x = []
centroid_y = []

for g_y in range(num_y_grid):
    for g_x in range(num_x_grid):
        c_x = (g_x + 0.5) * grid_width
        c_y = (g_y + 0.5) * grid_height
        centroid_x.append(c_x)
        centroid_y.append(c_y)

new_columns = {}

for i in range(total_zones):
    dist = ((df3["x"] - centroid_x[i]) ** 2 + (df3["y"] - centroid_y[i]) ** 2) ** 0.5
    dist = np.where(dist == 0, 1e-6, dist)
    new_columns[f"zone_dist_{i + 1}"] = dist

df_dist_temp = pd.DataFrame(new_columns, index=df3.index)
denominator_sum = np.zeros(len(df3))

for j in range(total_zones):
    denominator_sum += (1.0 / df_dist_temp[f"zone_dist_{j + 1}"]) ** 2

for i in range(total_zones):
    degree = (1.0 / df_dist_temp[f"zone_dist_{i + 1}"] ** 2) / denominator_sum
    new_columns[f"zone_degree_{i + 1}"] = degree

df_features = pd.DataFrame(new_columns, index=df3.index)
df3 = pd.concat([df3, df_features], axis=1)

zone_degree_cols = [f"zone_degree_{i + 1}" for i in range(total_zones)]

df3["zone"] = (
    df3[zone_degree_cols]
    .idxmax(axis=1)
    .str.replace("zone_degree_", "", regex=False)
    .astype(int)
)

# %% Output the dataset
# Keep these columns for downstream chronological train/valid/test splitting.
required_output_cols = ["comp", "raw_matchId", "MID", "PID", "act", "zone"]
missing_output_cols = [c for c in required_output_cols if c not in df3.columns]
if missing_output_cols:
    raise ValueError(f"Output dataset is missing required columns: {missing_output_cols}")

output_dir = os.path.dirname(output_path)
if output_dir:
    os.makedirs(output_dir, exist_ok=True)

df3.to_csv(output_path, index=False)

print("=== dataset.csv saved ===")
print("output:", output_path)
print("rows:", len(df3))
print("league counts:")
print(df3["comp"].value_counts().sort_index())
print("n_matches by league:")
print(df3.groupby("comp")["MID"].nunique().sort_index())
print("raw_matchId column exists:", "raw_matchId" in df3.columns)
print("raw_matchId nunique by league:")
print(df3.groupby("comp")["raw_matchId"].nunique().sort_index())
print("zone min:", df3["zone"].min())
print("zone max:", df3["zone"].max())
print("n unique zones:", df3["zone"].nunique())
print(df3["zone"].value_counts().sort_index())