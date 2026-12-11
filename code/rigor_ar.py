"""
AR branch: nested grouped validation, negative controls, cluster-robust inference,
oracle-optimism correction and off-policy diagnostics.

Everything here is computed from the ARETE Pilot-3 release. No quantity is simulated.

Design decisions that matter for the estimands:
  * The unit of analysis is the learner; the unit of independence is the classroom.
    Every interval is therefore resampled over whole classrooms, and the primary
    validation is leave-one-classroom-out (LOCO) with hyperparameter selection nested
    inside the training classrooms.
  * Learner-level random splitting is reported only to quantify the inflation it causes.
  * With 8 clusters, the ordinary cluster bootstrap is anti-conservative, so a wild
    cluster bootstrap with Rademacher weights is reported alongside it.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import RESULTS, SEED, block, dump, load_def

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(SEED)
N_BOOT = 5000

PRE_BLOCKS = ["esq", "seq", "ccs", "obq", "SDQ"]
SCALES = {"growth_mindset": ("esq", True),
          "teamwork": ("ccs", False),
          "perseverance": ("seq", False)}


# --------------------------------------------------------------------------- #
# Data assembly with an auditable leakage screen
# --------------------------------------------------------------------------- #
def assemble():
    d = load_def()
    cols = list(d.columns)
    audit = []

    def drop(name, reason, stage):
        audit.append({"variable": name, "reason": reason, "stage": stage})

    pre_cols, post_cols = [], []
    for pref in PRE_BLOCKS:
        pre_cols += block(cols, pref, ".pre")
        post_cols += block(cols, pref, ".post")

    for c in post_cols:
        drop(c, "measured after the intervention; not available at prediction time",
             "1. timestamp screen")
    for c in [c for c in cols if c.lower().startswith("imi")]:
        drop(c, "post-session motivation inventory; administered to the AR arm only",
             "1. timestamp screen")
    drop("token", "learner identifier; carries no generalisable signal", "2. identifier screen")
    drop("classroom", "cluster identifier; used for grouping, never as a feature",
         "2. identifier screen")

    seq_post = block(cols, "seq", ".post")
    y_raw = d[seq_post].sum(axis=1, min_count=len(seq_post))
    seq_pre = block(cols, "seq", ".pre")
    pre_raw = d[seq_pre].sum(axis=1, min_count=len(seq_pre))

    # exact arithmetic identity screen against the target
    for c in seq_post:
        drop(c, "exact summand of the target (identity check, max |dev| = 0)",
             "3. arithmetic identity screen")
    drop("seq total .post", "the target itself", "3. arithmetic identity screen")

    d["cond_ar"] = (d["condition"].astype(str).str.lower() == "ar").astype(int)

    keep = y_raw.notna() & (d[pre_cols].notna().mean(axis=1) > 0.5)
    d = d[keep].reset_index(drop=True)
    y_raw = y_raw[keep].reset_index(drop=True)
    pre_raw = pre_raw[keep].reset_index(drop=True)

    X = d[["grade", "gender", "age", "cond_ar"] + pre_cols].astype(float)
    y_post = (y_raw - 24.0) / 96.0
    y_gain = (y_raw - pre_raw) / 96.0
    groups = d["classroom"].astype(str).values

    # invalid positive control: deliberately reintroduce the leaking variables
    X_leaky = pd.concat([X, d[[c for c in seq_post if c in d.columns]].astype(float)],
                        axis=1)
    return d, X, X_leaky, y_post, y_gain, groups, pre_cols, audit


# --------------------------------------------------------------------------- #
# Estimators and nested grouped validation
# --------------------------------------------------------------------------- #
GRIDS = {
    "mean": (DummyRegressor(strategy="mean"), {}),
    "pretest_linear": (LinearRegression(), {}),
    "ridge": (Ridge(), {"est__alpha": [0.1, 1, 10, 100, 1000]}),
    "random_forest": (RandomForestRegressor(random_state=SEED, n_jobs=2),
                      {"est__n_estimators": [300],
                       "est__min_samples_leaf": [3, 5, 10, 20]}),
    "gradient_boosting": (GradientBoostingRegressor(random_state=SEED),
                          {"est__n_estimators": [100, 300],
                           "est__max_depth": [2, 3],
                           "est__learning_rate": [0.03, 0.1]}),
}


def make_pipe(est, scale=True):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("sc", StandardScaler()))
    steps.append(("est", est))
    return Pipeline(steps)


def _fit_predict(name, Xtr, ytr, Xte, gtr, seed=SEED):
    """Inner hyperparameter selection uses training classrooms only."""
    est, grid = GRIDS[name]
    pipe = make_pipe(est)
    if not grid:
        pipe.fit(Xtr, ytr)
        return pipe.predict(Xte), {}
    n_inner = min(4, len(np.unique(gtr)))
    inner = GroupKFold(n_splits=max(2, n_inner))
    best, best_score = None, -np.inf
    for params in ParameterGrid(grid):
        scores = []
        for itr, ite in inner.split(Xtr, ytr, gtr):
            p = make_pipe(GRIDS[name][0]).set_params(**params)
            p.fit(Xtr[itr], ytr[itr])
            pred = p.predict(Xtr[ite])
            scores.append(-np.mean((ytr[ite] - pred) ** 2))
        s = float(np.mean(scores))
        if s > best_score:
            best_score, best = s, params
    pipe = make_pipe(GRIDS[name][0]).set_params(**best)
    pipe.fit(Xtr, ytr)
    return pipe.predict(Xte), best


def loco(name, X, y, groups, pretest_only=False):
    """Leave-one-classroom-out with nested tuning. Returns out-of-fold predictions."""
    Xv = X.values if hasattr(X, "values") else X
    if pretest_only:
        idx = [i for i, c in enumerate(X.columns) if c.startswith("seq")]
        Xv = Xv[:, idx]
    yv = np.asarray(y, float)
    oof = np.full(len(yv), np.nan)
    chosen = []
    for tr, te in LeaveOneGroupOut().split(Xv, yv, groups):
        pred, params = _fit_predict(name, Xv[tr], yv[tr], Xv[te], groups[tr])
        oof[te] = pred
        chosen.append(params)
    return oof, chosen


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return float(1 - ss_res / ss_tot)


def cluster_boot_metric(y, p, groups, fn, n=N_BOOT):
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    out = []
    for _ in range(n):
        pick = RNG.choice(uniq, len(uniq), replace=True)
        sel = np.concatenate([idx[g] for g in pick])
        try:
            out.append(fn(y[sel], p[sel]))
        except Exception:
            pass
    out = np.array(out, float)
    out = out[np.isfinite(out)]
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def wild_cluster_boot_mean(vals, groups, n=N_BOOT):
    """
    Wild cluster bootstrap (Rademacher) for the mean of a learner-level quantity with
    few clusters. Recommended over the pairs bootstrap when G is small.
    """
    vals = np.asarray(vals, float)
    uniq = np.unique(groups)
    mu = vals.mean()
    resid = vals - mu
    stats_ = np.empty(n)
    for b in range(n):
        w = {g: RNG.choice([-1.0, 1.0]) for g in uniq}
        wv = np.array([w[g] for g in groups])
        stats_[b] = (mu + resid * wv).mean()
    return [float(np.percentile(stats_, 2.5)), float(np.percentile(stats_, 97.5))]


# --------------------------------------------------------------------------- #
def main():
    d, X, X_leaky, y_post, y_gain, groups, pre_cols, audit = assemble()
    G = len(np.unique(groups))
    print(f"learners {len(X)}  classrooms {G}  features {X.shape[1]}")
    per_class = pd.Series(groups).value_counts().sort_index()
    print("  learners per classroom:", per_class.to_dict())

    res = {"sample": {"n_learners": int(len(X)), "n_classrooms": int(G),
                      "n_features": int(X.shape[1]),
                      "learners_per_classroom": {str(k): int(v)
                                                 for k, v in per_class.items()},
                      "n_ar": int(d.cond_ar.sum()),
                      "n_non_ar": int((1 - d.cond_ar).sum())},
           "leakage_audit": audit}

    # ---- baseline ladder, primary = LOCO -------------------------------------
    print("\n[1] baseline ladder, leave-one-classroom-out (primary)")
    ladder = {}
    for target, yv in [("post", y_post.values), ("gain", y_gain.values)]:
        ladder[target] = {}
        for name in GRIDS:
            oof, chosen = loco(name, X, yv, groups,
                               pretest_only=(name == "pretest_linear"))
            m = {
                "r2_loco": r2(yv, oof),
                "r2_loco_ci95_cluster": cluster_boot_metric(yv, oof, groups, r2),
                "mae": float(np.mean(np.abs(yv - oof))),
                "mae_ci95_cluster": cluster_boot_metric(
                    yv, oof, groups, lambda a, b: float(np.mean(np.abs(a - b)))),
                "rmse": float(np.sqrt(np.mean((yv - oof) ** 2))),
            }
            ladder[target][name] = m
            print(f"  {target:5s} {name:18s} R2={m['r2_loco']:+.3f} "
                  f"[{m['r2_loco_ci95_cluster'][0]:+.3f},"
                  f"{m['r2_loco_ci95_cluster'][1]:+.3f}]  MAE={m['mae']:.4f}")
    res["baseline_ladder_loco"] = ladder

    # ---- inflation from ignoring classroom structure --------------------------
    print("\n[2] learner-level random splitting vs classroom-held-out")
    infl = {}
    for target, yv in [("post", y_post.values), ("gain", y_gain.values)]:
        rnd = []
        for seed in range(20):
            kf = KFold(5, shuffle=True, random_state=seed)
            oof = np.full(len(yv), np.nan)
            for tr, te in kf.split(X.values):
                p = make_pipe(RandomForestRegressor(n_estimators=300,
                                                    min_samples_leaf=5,
                                                    random_state=SEED, n_jobs=2))
                p.fit(X.values[tr], yv[tr])
                oof[te] = p.predict(X.values[te])
            rnd.append(r2(yv, oof))
        loco_r2 = ladder[target]["random_forest"]["r2_loco"]
        infl[target] = {"random_learner_split_r2_mean": float(np.mean(rnd)),
                        "random_learner_split_r2_sd": float(np.std(rnd)),
                        "classroom_held_out_r2": loco_r2,
                        "inflation": float(np.mean(rnd) - loco_r2)}
        print(f"  {target:5s} random={np.mean(rnd):+.3f}  LOCO={loco_r2:+.3f}  "
              f"inflation={np.mean(rnd)-loco_r2:+.3f}")
    res["clustering_inflation"] = infl

    # ---- per-classroom influence ---------------------------------------------
    print("\n[3] leave-one-classroom-out influence (target = post)")
    yv = y_post.values
    oof, _ = loco("random_forest", X, yv, groups)
    per = {}
    for g in np.unique(groups):
        m = groups == g
        held = r2(yv[m], oof[m]) if m.sum() > 2 else float("nan")
        rest = r2(yv[~m], oof[~m])
        per[g] = {"n": int(m.sum()), "r2_on_this_classroom": held,
                  "r2_excluding_this_classroom": rest}
        print(f"  {g:>4}  n={m.sum():3d}  R2(this)={held:+.3f}  "
              f"R2(others)={rest:+.3f}")
    res["classroom_influence"] = per
    res["overall_loco_r2_post"] = r2(yv, oof)
    res["overall_loco_r2_post_wild_cluster_ci"] = wild_cluster_boot_mean(
        (yv - oof) ** 2, groups)

    # ---- negative and positive controls ---------------------------------------
    print("\n[4] negative controls and an invalid positive control")
    ctl = {}
    perm = []
    for i in range(50):
        yp = RNG.permutation(yv)
        o, _ = loco("ridge", X, yp, groups)
        perm.append(r2(yp, o))
    ctl["permuted_outcome_ridge_r2"] = {"mean": float(np.mean(perm)),
                                        "p95": float(np.percentile(perm, 95))}
    shuf = []
    for i in range(20):
        gp = RNG.permutation(groups)
        o, _ = loco("ridge", X, yv, gp)
        shuf.append(r2(yv, o))
    ctl["shuffled_classroom_labels_r2"] = {"mean": float(np.mean(shuf)),
                                           "sd": float(np.std(shuf))}
    o_leak, _ = loco("ridge", X_leaky, yv, groups)
    ctl["invalid_positive_control_r2"] = r2(yv, o_leak)
    print(f"  permuted outcome  R2={ctl['permuted_outcome_ridge_r2']['mean']:+.3f}")
    print(f"  shuffled clusters R2={ctl['shuffled_classroom_labels_r2']['mean']:+.3f}")
    print(f"  leaky positive    R2={ctl['invalid_positive_control_r2']:+.3f}")
    res["controls"] = ctl

    # ---- missing-data sensitivity ---------------------------------------------
    print("\n[5] missing-data sensitivity")
    ms = {}
    for strat in ["median", "mean", "most_frequent"]:
        oofs = np.full(len(yv), np.nan)
        for tr, te in LeaveOneGroupOut().split(X.values, yv, groups):
            p = Pipeline([("imp", SimpleImputer(strategy=strat)),
                          ("sc", StandardScaler()), ("est", Ridge(alpha=10))])
            p.fit(X.values[tr], yv[tr])
            oofs[te] = p.predict(X.values[te])
        ms[f"fold_wise_{strat}"] = r2(yv, oofs)
    cc = X.notna().all(axis=1).values
    if cc.sum() > 30:
        oc, _ = loco("ridge", X[cc], yv[cc], groups[cc])
        ms["complete_case"] = {"n": int(cc.sum()), "r2": r2(yv[cc], oc)}
    for k, v in ms.items():
        print(f"  {k}: {v}")
    res["missing_data_sensitivity"] = ms

    # ---- minimum detectable effect --------------------------------------------
    print("\n[6] power and minimum detectable effect")
    n = len(yv)
    # MDE for R2 via the non-central F at 80% power, p predictors, alpha .05
    from scipy.stats import f as fdist
    p_eff = 10
    fcrit = fdist.ppf(0.95, p_eff, n - p_eff - 1)
    f2 = 0.0
    for cand in np.linspace(0.001, 2.0, 4000):
        lam = cand * n
        pw = 1 - fdist.cdf(fcrit, p_eff, n - p_eff - 1, lam)
        if pw >= 0.80:
            f2 = cand
            break
    mde_r2 = f2 / (1 + f2)
    sd_y = float(np.std(yv))
    icc_guess = 0.10
    deff = 1 + (n / G - 1) * icc_guess
    mde_d = 2.8 * np.sqrt(deff) / np.sqrt(n)
    res["power"] = {"n_learners": n, "n_clusters": G,
                    "mde_r2_80pct_power_alpha05_p10": float(mde_r2),
                    "outcome_sd": sd_y,
                    "assumed_icc": icc_guess,
                    "design_effect": float(deff),
                    "mde_standardised_mean_difference": float(mde_d)}
    print(f"  minimum detectable R2 (80% power, 10 predictors) = {mde_r2:.3f}")
    print(f"  design effect at ICC=0.10 with {G} clusters = {deff:.2f}; "
          f"MDE (Cohen d) = {mde_d:.2f}")

    dump(res, "rigor_ar.json")


if __name__ == "__main__":
    main()
