"""
VR branch, stage 1: window every FAST session into the six-dimensional kinematic state.

Reads all BuildA / BuildB tracking sessions (109 participants), resamples each 6-DoF
stream onto a uniform 90 Hz grid, low-pass filters it, and aggregates 1-second windows
into the state vector used by the model-based controller:

    s_t = [head_speed, hand_accel, jerk, symmetry, smoothness, overall_speed]

Smoothness is log dimensionless jerk (LDLJ), the standard smoothness index for reaching
movements; larger (less negative) values mean smoother motion.
"""
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from common import DATA, RESULTS

FS = 90.0          # resampling rate, Hz
CUTOFF = 10.0      # Butterworth low-pass cutoff, Hz
WIN = 1.0          # window length, s
EPS = 1e-9

TRACK = os.path.join(DATA, "fast", "Tracking")
OUT = os.path.join(DATA, "fast", "windows.pkl")


def _speed(pos, dt):
    v = np.gradient(pos, dt, axis=0)
    return np.linalg.norm(v, axis=1), v


def _resample(t, X):
    grid = np.arange(t[0], t[-1], 1.0 / FS)
    out = np.column_stack([np.interp(grid, t, X[:, j]) for j in range(X.shape[1])])
    return grid, out


def _filter(X):
    b, a = butter(4, CUTOFF / (FS / 2.0), btype="low")
    n = X.shape[0]
    if n <= 3 * max(len(a), len(b)):
        return X
    return filtfilt(b, a, X, axis=0)


def ldlj(speed, jerk, dt):
    """Log dimensionless jerk over a window; -inf guarded."""
    T = len(speed) * dt
    peak = np.max(np.abs(speed))
    if T <= 0 or peak <= EPS:
        return np.nan
    integral = np.sum(jerk ** 2) * dt
    val = -(T ** 3) / (peak ** 2) * integral
    return -np.log(abs(val) + EPS)


def session_windows(path):
    name = os.path.basename(path)
    m = re.match(r"(FAB\d+)([MF])_(Build[AB])_", name)
    if not m:
        return None
    pid, sex, build = m.group(1), m.group(2), m.group(3)

    try:
        d = pd.read_csv(path, low_memory=False)
    except Exception:
        return None
    if len(d) < 500:
        return None

    t = pd.to_datetime(d["Timestamp"], errors="coerce")
    ok = t.notna()
    d, t = d[ok], t[ok]
    tsec = (t - t.iloc[0]).dt.total_seconds().values
    keep = np.concatenate([[True], np.diff(tsec) > 0])
    d, tsec = d[keep], tsec[keep]
    if len(tsec) < 500:
        return None

    cols = {}
    for part in ("Head", "LeftHand", "RightHand"):
        cols[part] = [f"{part}_position_{ax}" for ax in "xyz"]
    allc = sum(cols.values(), [])
    if any(c not in d.columns for c in allc):
        return None
    X = d[allc].astype(float).values
    X = np.nan_to_num(X, nan=np.nanmedian(X))

    grid, Xr = _resample(tsec, X)
    Xr = _filter(Xr)
    dt = 1.0 / FS

    head = Xr[:, 0:3]
    left = Xr[:, 3:6]
    right = Xr[:, 6:9]

    sp_h, _ = _speed(head, dt)
    sp_l, v_l = _speed(left, dt)
    sp_r, v_r = _speed(right, dt)
    ac_l = np.linalg.norm(np.gradient(v_l, dt, axis=0), axis=1)
    ac_r = np.linalg.norm(np.gradient(v_r, dt, axis=0), axis=1)
    jk_l = np.linalg.norm(np.gradient(np.gradient(v_l, dt, axis=0), dt, axis=0), axis=1)
    jk_r = np.linalg.norm(np.gradient(np.gradient(v_r, dt, axis=0), dt, axis=0), axis=1)

    # trigger / grip activity as a task-engagement proxy
    act_cols = [c for c in d.columns if c.endswith("TriggerClick_value")
                or c.endswith("GripClick_value")]
    if act_cols:
        act_raw = d[act_cols].astype(float).fillna(0).sum(axis=1).values
        act = np.interp(grid, tsec, act_raw)
    else:
        act = np.zeros_like(grid)

    step = int(FS * WIN)
    n_win = len(grid) // step
    rows = []
    for i in range(n_win):
        s = slice(i * step, (i + 1) * step)
        sp_hand = 0.5 * (sp_l[s] + sp_r[s])
        ml, mr = sp_l[s].mean(), sp_r[s].mean()
        rows.append({
            "participant": pid, "sex": sex, "build": build,
            "session": f"{pid}_{build}", "w": i,
            "head_speed": float(sp_h[s].mean()),
            "hand_accel": float(0.5 * (ac_l[s].mean() + ac_r[s].mean())),
            "jerk": float(0.5 * (jk_l[s].mean() + jk_r[s].mean())),
            "symmetry": float(1.0 - abs(ml - mr) / (ml + mr + EPS)),
            "smoothness": float(np.nanmean([ldlj(sp_l[s], jk_l[s], dt),
                                            ldlj(sp_r[s], jk_r[s], dt)])),
            "overall_speed": float(np.mean([sp_h[s].mean(), ml, mr])),
            "activity": float(act[s].mean()),
        })
    return pd.DataFrame(rows)


def main():
    files = sorted(glob.glob(os.path.join(TRACK, "*.csv")))
    print(f"sessions found: {len(files)}")
    frames = []
    for i, f in enumerate(files):
        w = session_windows(f)
        if w is not None and len(w) >= 20:
            frames.append(w)
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(files)} processed, {len(frames)} kept", flush=True)

    df = pd.concat(frames, ignore_index=True)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    # per-session z-scoring, matching the state definition used by the controller
    feats = ["head_speed", "hand_accel", "jerk", "symmetry", "smoothness", "overall_speed"]
    for c in feats:
        g = df.groupby("session")[c]
        df["z_" + c] = (df[c] - g.transform("mean")) / (g.transform("std") + EPS)
    df["reward"] = 0.6 * df["z_overall_speed"] + 0.4 * df["z_smoothness"]

    df.to_pickle(OUT)
    print(f"[wrote] {OUT}")
    print(f"windows={len(df)}  sessions={df.session.nunique()}  "
          f"participants={df.participant.nunique()}")
    print(df[feats].describe().T[["mean", "std", "min", "max"]])

    summ = (df.groupby("participant")
              .agg(sessions=("session", "nunique"), windows=("w", "size"),
                   mean_reward=("reward", "mean"))
              .reset_index())
    summ.to_csv(os.path.join(RESULTS, "vr_participant_summary.csv"), index=False)
    print(f"[wrote] participant summary, n={len(summ)}")


if __name__ == "__main__":
    main()
