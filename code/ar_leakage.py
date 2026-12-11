"""
AR branch, experiment 1: target-leakage audit and leakage-free re-estimation.

Answers Reviewer 4 comment 1 and Reviewer 6 comment 1.

The audit proceeds in two parts.

Part A establishes, by exact arithmetic on the released ARETE Pilot-3 file, that the
composite socio-emotional score used as the reward target in v1 is a deterministic sum of
variables that were also present in the feature matrix. Any regressor therefore recovers
the target by construction, which is what produced R^2 = 0.987-0.988.

Part B re-estimates the reward model on a feature set that shares no variable, and no
constituent item, with the target, and reports honest cross-validated performance with
bootstrap intervals and a permutation test.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import (GroupKFold, KFold, RepeatedKFold,
                                     cross_val_score, permutation_test_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import SEED, block, boot_ci, dump, load_def, load_dutch

RNG = np.random.default_rng(SEED)


# --------------------------------------------------------------------------- #
# Part A: arithmetic identities behind the inflated R^2
# --------------------------------------------------------------------------- #
def identity_audit(d):
    """Exact-sum relations between the v1 target and members of the v1 feature set."""
    se_items = [f"SE{i}" for i in range(1, 25)]
    se_items_h = [f"SE{i}_H" for i in range(1, 25)]
    es_items = [f"ES{i}_R" for i in range(1, 26)]
    es_items_h = [f"ES{i}_R_H" for i in range(1, 26)]

    def maxdev(lhs, rhs):
        v = (lhs - rhs).abs()
        return float(np.nanmax(v.values))

    out = {
        "SE_ALL == SE_SSE + SE_ESE + SE_ASE":
            maxdev(d.SE_SSE + d.SE_ESE + d.SE_ASE, d.SE_ALL),
        "SE_ALL_H == SE_SSE_H + SE_ESE_H + SE_ASE_H":
            maxdev(d.SE_SSE_H + d.SE_ESE_H + d.SE_ASE_H, d.SE_ALL_H),
        "SE_ALL == sum(SE1..SE24)":
            maxdev(d[se_items].sum(axis=1), d.SE_ALL),
        "SE_ALL_H == sum(SE1_H..SE24_H)":
            maxdev(d[se_items_h].sum(axis=1), d.SE_ALL_H),
        "ES_ALL == sum(ES1_R..ES25_R)":
            maxdev(d[es_items].sum(axis=1), d.ES_ALL),
        "ES_ALL_H == sum(ES1_R_H..ES25_R_H)":
            maxdev(d[es_items_h].sum(axis=1), d.ES_ALL_H),
    }
    return out


def rf():
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                     random_state=SEED, n_jobs=2)),
    ])


def ridge():
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 25))),
    ])


def cv_r2(X, y, model, groups=None, n_splits=5, n_repeats=10):
    """Repeated k-fold (or grouped k-fold) cross-validated R^2."""
    if groups is not None:
        cv = GroupKFold(n_splits=n_splits)
        s = cross_val_score(model, X, y, cv=cv, groups=groups, scoring="r2", n_jobs=1)
    else:
        cv = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
        s = cross_val_score(model, X, y, cv=cv, scoring="r2", n_jobs=1)
    lo, hi = boot_ci(s)
    return {"mean": float(np.mean(s)), "sd": float(np.std(s)),
            "ci95": [lo, hi], "n_folds": int(len(s))}


def configs_dutch():
    """Reproduce the v1 configuration and progressively remove the leaking variables."""
    d = load_dutch()
    y_raw = d["SE_ALL_H"]
    keep = y_raw.notna()
    d, y_raw = d[keep].reset_index(drop=True), y_raw[keep].reset_index(drop=True)
    y = (y_raw - 24.0) / (120.0 - 24.0)          # 24 items scored 1-5

    num = d.select_dtypes(include=[np.number])
    se_sub_h = ["SE_SSE_H", "SE_ESE_H", "SE_ASE_H"]
    se_items_h = [f"SE{i}_H" for i in range(1, 25)]
    post_all = [c for c in num.columns if c.endswith("_H")]

    def drop(cols):
        return num.drop(columns=[c for c in cols if c in num.columns], errors="ignore")

    cfgs = {
        "A_v1_all_numeric_features": {
            "desc": "v1 configuration: every numeric column except the target itself. "
                    "Retains the three SE post subscales and the 24 SE post items, which "
                    "sum exactly to the target.",
            "X": drop(["SE_ALL_H"]),
        },
        "B_subscales_only": {
            "desc": "Only the three post subscales SE_SSE_H, SE_ESE_H, SE_ASE_H.",
            "X": num[se_sub_h],
        },
        "C_items_only": {
            "desc": "Only the 24 post SE items, subscales removed.",
            "X": num[se_items_h],
        },
        "D_composites_removed_items_kept": {
            "desc": "Post subscales removed but post items retained (a partial fix "
                    "that does not remove the leak).",
            "X": drop(["SE_ALL_H"] + se_sub_h),
        },
        "E_leakage_free_pre_only": {
            "desc": "Leakage-free: every post-test variable removed. Features are "
                    "pre-test scales and demographics only; no feature is a constituent "
                    "of the target.",
            "X": drop(post_all),
        },
    }
    out = {}
    for k, c in cfgs.items():
        X = c["X"].astype(float)
        out[k] = {"desc": c["desc"], "n_features": int(X.shape[1]),
                  "n": int(len(y)),
                  "rf": cv_r2(X.values, y.values, rf()),
                  "ridge": cv_r2(X.values, y.values, ridge())}
        print(f"  {k:38s} p={X.shape[1]:4d}  RF R2={out[k]['rf']['mean']:+.4f}"
              f" +/- {out[k]['rf']['sd']:.4f}")
    return out


# --------------------------------------------------------------------------- #
# Part B: leakage-free reward model on the pooled definitive sample
# --------------------------------------------------------------------------- #
PRE_BLOCKS = [("esq", 25), ("seq", 24), ("ccs", 16), ("obq", 3), ("SDQ", 25)]


def build_def_matrices():
    d = load_def()
    cols = list(d.columns)

    pre_cols = []
    for pre, _ in PRE_BLOCKS:
        pre_cols += block(cols, pre, ".pre")
    post_seq = block(cols, "seq", ".post")

    demo = ["grade", "gender", "age"]
    d["cond_ar"] = (d["condition"].astype(str).str.lower() == "ar").astype(int)

    y_raw = d[post_seq].sum(axis=1, min_count=len(post_seq))
    pre_raw = d[block(cols, "seq", ".pre")].sum(axis=1, min_count=24)

    keep = y_raw.notna() & (d[pre_cols].notna().mean(axis=1) > 0.5)
    d = d[keep].reset_index(drop=True)
    y_raw, pre_raw = y_raw[keep].reset_index(drop=True), pre_raw[keep].reset_index(drop=True)

    y_post = (y_raw - 24.0) / (120.0 - 24.0)
    y_gain = (y_raw - pre_raw) / (120.0 - 24.0)

    X = d[demo + ["cond_ar"] + pre_cols].astype(float)
    groups = d["classroom"].astype(str).values
    return d, X, y_post, y_gain, groups, pre_cols, demo


def part_b():
    d, X, y_post, y_gain, groups, pre_cols, demo = build_def_matrices()
    print(f"  leakage-free sample: n={len(X)} learners, p={X.shape[1]} features, "
          f"{len(set(groups))} classrooms")

    res = {"n": int(len(X)), "n_features": int(X.shape[1]),
           "n_classrooms": int(len(set(groups))),
           "feature_blocks": {"demographics": demo + ["cond_ar"],
                              "pre_test_items": len(pre_cols)},
           "target": "seq post-test total, min-max normalised to [0,1]",
           "overlap_with_features": "none: every feature is measured before the "
                                    "intervention; the target is measured after it and "
                                    "shares no item with any feature"}

    for name, y in [("post", y_post), ("gain", y_gain)]:
        blk = {}
        for mname, m in [("rf", rf()), ("ridge", ridge())]:
            blk[mname] = {
                "random_kfold": cv_r2(X.values, y.values, m),
                "grouped_by_classroom": cv_r2(X.values, y.values, m, groups=groups),
            }
        # permutation test on the primary model / primary split
        score, perms, pval = permutation_test_score(
            rf(), X.values, y.values, scoring="r2",
            cv=KFold(5, shuffle=True, random_state=SEED),
            n_permutations=100, random_state=SEED, n_jobs=1)
        blk["permutation_test"] = {"observed_r2": float(score),
                                   "null_mean_r2": float(np.mean(perms)),
                                   "p_value": float(pval), "n_permutations": 100}
        # trivial reference: predict the pre-test score directly
        pre_seq = X[[c for c in X.columns if c.startswith("seq")]].sum(axis=1)
        yv = y.values
        pv = pre_seq.values
        ss_res = float(np.nansum((yv - (pv - 24.0) / 96.0) ** 2)) if name == "post" else None
        blk["baseline_pretest_carryforward_r2"] = (
            float(1 - ss_res / np.nansum((yv - np.nanmean(yv)) ** 2))
            if ss_res is not None else None)
        res[name] = blk
        print(f"  target={name:5s} RF random-kfold R2={blk['rf']['random_kfold']['mean']:+.4f}"
              f"  grouped R2={blk['rf']['grouped_by_classroom']['mean']:+.4f}"
              f"  perm p={pval:.4f}")
    return res


def main():
    print("[Part A] arithmetic identities in the released ARETE file")
    ident = identity_audit(load_dutch())
    for k, v in ident.items():
        print(f"  max |deviation| for  {k:46s} = {v:g}")

    print("\n[Part A] cross-validated R^2 by feature-set configuration (Dutch file, "
          "target SE_ALL_H)")
    cfg = configs_dutch()

    print("\n[Part B] leakage-free reward model (pooled definitive file)")
    b = part_b()

    dump({"identities_max_abs_deviation": ident,
          "leakage_configurations": cfg,
          "leakage_free_model": b}, "ar_leakage.json")


if __name__ == "__main__":
    main()
