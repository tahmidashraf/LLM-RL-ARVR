"""
AR policy analyses: off-policy diagnostics for the recorded binary condition, and an
optimism correction for the oracle gap in the proxy three-arm benchmark.

The oracle correction matters. The oracle policy value is the mean of the per-learner
maximum across arms, and E[max] exceeds E[mean] whenever the arms differ at all, including
by pure measurement noise. An oracle-above-random gap is therefore not evidence of
treatment-effect heterogeneity. Note also that permuting arm labels within a learner
leaves the per-learner maximum unchanged, so within-learner permutation cannot test this;
the correct null keeps the observed covariance between arms and sets the true arm means
equal.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ar_bandit import SCALES, build
from common import RESULTS, SEED, dump

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(SEED)
N_BOOT = 5000
N_NULL = 5000


def cluster_ci(v, g, n=N_BOOT):
    v = np.asarray(v, float)
    uniq = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in uniq}
    out = np.empty(n)
    for b in range(n):
        pick = RNG.choice(uniq, len(uniq), replace=True)
        sel = np.concatenate([idx[k] for k in pick])
        out[b] = v[sel].mean()
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def rf():
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("rf", RandomForestRegressor(n_estimators=300,
                                                  min_samples_leaf=5,
                                                  random_state=SEED, n_jobs=2))])


# --------------------------------------------------------------------------- #
def ope_diagnostics(X, groups, a, y):
    """Overlap, positivity, weight behaviour, truncation sensitivity, pessimistic LCB."""
    n = len(X)
    Xv = X.values
    prop = np.zeros(n)
    pm = Pipeline([("imp", SimpleImputer(strategy="median")),
                   ("sc", StandardScaler()),
                   ("lr", LogisticRegression(max_iter=5000, C=0.1))])
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xv, a):
        pm.fit(Xv[tr], a[tr])
        prop[te] = pm.predict_proba(Xv[te])[:, 1]

    diag = {
        "propensity_min": float(prop.min()), "propensity_max": float(prop.max()),
        "propensity_p01": float(np.percentile(prop, 1)),
        "propensity_p99": float(np.percentile(prop, 99)),
        "n_below_0.05": int((prop < 0.05).sum()),
        "n_above_0.95": int((prop > 0.95).sum()),
        "overlap_region_share": float(((prop > 0.1) & (prop < 0.9)).mean()),
        "auc_of_propensity_model": float(
            stats.rankdata(prop)[a == 1].mean() / len(prop) if a.sum() else np.nan),
    }

    # cross-fitted outcome models
    q = np.zeros((n, 2))
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(Xv):
        for arm in (0, 1):
            sel = tr[a[tr] == arm]
            m = rf()
            if len(sel) < 5:
                q[te, arm] = y[tr].mean()
                continue
            m.fit(Xv[sel], y[sel])
            q[te, arm] = m.predict(Xv[te])

    pi_learned = (q[:, 1] >= q[:, 0]).astype(int)
    policies = {"learned_greedy": pi_learned,
                "always_ar": np.ones(n, int),
                "always_non_ar": np.zeros(n, int),
                "uniform_random": RNG.integers(0, 2, n),
                "frequency_matched": (RNG.random(n) < a.mean()).astype(int)}

    out = {"diagnostics": diag, "behaviour_policy_value": float(y.mean()),
           "policies": {}}
    for name, pi in policies.items():
        row = {}
        for clip in [0.01, 0.05, 0.10, 0.20]:
            pr = np.clip(prop, clip, 1 - clip)
            e = np.where(a == 1, pr, 1 - pr)
            w = (pi == a).astype(float) / e
            dm = q[np.arange(n), pi]
            dr = dm + w * (y - q[np.arange(n), a])
            ess = float(w.sum() ** 2 / max((w ** 2).sum(), 1e-9))
            row[f"clip_{clip}"] = {
                "DM": float(dm.mean()), "IPS": float((w * y).mean()),
                "SNIPS": float((w * y).sum() / max(w.sum(), 1e-9)),
                "DR": float(dr.mean()), "ESS": ess,
                "DR_ci95_classroom": cluster_ci(dr, groups),
            }
        base = row["clip_0.05"]
        # pessimistic (lower confidence bound) policy value
        row["pessimistic_lcb_DR"] = base["DR_ci95_classroom"][0]
        out["policies"][name] = row
    return out


# --------------------------------------------------------------------------- #
def oracle_optimism(R, groups):
    """
    Null distribution for the oracle-minus-random gap under exchangeable arms.

    The null keeps the empirical covariance across arms but sets every arm's expected
    value equal, so any gap it produces is the selection effect of taking a maximum over
    noisy measurements rather than genuine heterogeneity.
    """
    n, K = R.shape
    obs_oracle = float(R.max(axis=1).mean())
    obs_random = float(R.mean())
    obs_gap = obs_oracle - obs_random

    cov = np.cov(R, rowvar=False)
    mu = R.mean()
    L = np.linalg.cholesky(cov + 1e-10 * np.eye(K))

    null = np.empty(N_NULL)
    for b in range(N_NULL):
        Z = RNG.standard_normal((n, K)) @ L.T + mu
        null[b] = Z.max(axis=1).mean() - Z.mean()

    p = float((null >= obs_gap).mean())
    return {
        "observed_oracle": obs_oracle, "observed_random": obs_random,
        "observed_gap": obs_gap,
        "null_gap_mean": float(null.mean()),
        "null_gap_ci95": [float(np.percentile(null, 2.5)),
                          float(np.percentile(null, 97.5))],
        "share_of_gap_explained_by_selection_on_noise":
            float(null.mean() / obs_gap) if obs_gap > 0 else np.nan,
        "p_value_gap_exceeds_noise_null": p,
        "n_null_draws": N_NULL,
        "note": "Within-learner label permutation cannot test this: the per-learner "
                "maximum is invariant to it. The null above instead equalises arm means "
                "while preserving the observed between-arm covariance.",
    }


def main():
    d, X, groups, a_rec, R, tot, pre_cols = build()
    y_seq = ((tot["perseverance"]["post"] - 24.0) / 96.0).values
    print(f"n={len(X)}  classrooms={len(set(groups))}  "
          f"AR={int(a_rec.sum())}  non-AR={int((1-a_rec).sum())}")

    print("\n[1] off-policy diagnostics and truncation sensitivity")
    ope = ope_diagnostics(X, groups, a_rec, y_seq)
    dg = ope["diagnostics"]
    print(f"  propensity range {dg['propensity_min']:.3f}-{dg['propensity_max']:.3f}; "
          f"share in [0.1,0.9] = {dg['overlap_region_share']:.2f}; "
          f"{dg['n_below_0.05']} below 0.05, {dg['n_above_0.95']} above 0.95")
    for name, row in ope["policies"].items():
        b = row["clip_0.05"]
        print(f"  {name:20s} DR={b['DR']:.3f} "
              f"[{b['DR_ci95_classroom'][0]:.3f},{b['DR_ci95_classroom'][1]:.3f}]  "
              f"ESS={b['ESS']:5.1f}  LCB={row['pessimistic_lcb_DR']:.3f}  "
              f"IPS(clip .01->.20)="
              f"{row['clip_0.01']['IPS']:.2f}->{row['clip_0.2']['IPS']:.2f}")

    print("\n[2] oracle optimism in the proxy three-arm benchmark")
    orc = oracle_optimism(R, groups)
    print(f"  observed gap  = {orc['observed_gap']:.4f}")
    print(f"  noise-only null gap = {orc['null_gap_mean']:.4f} "
          f"[{orc['null_gap_ci95'][0]:.4f},{orc['null_gap_ci95'][1]:.4f}]")
    print(f"  share of the gap explained by selection on noise = "
          f"{orc['share_of_gap_explained_by_selection_on_noise']:.2f}")
    print(f"  p(gap exceeds noise null) = {orc['p_value_gap_exceeds_noise_null']:.3f}")

    print("\n[3] multiple-testing control over the primary hypotheses")
    # primary family: does any policy beat its baseline, and is any reward model useful?
    ar = json.load(open(os.path.join(RESULTS, "ar_bandit.json"), encoding="utf-8"))
    lk = json.load(open(os.path.join(RESULTS, "ar_leakage.json"), encoding="utf-8"))
    fam = {
        "H1_leakage_free_reward_model_beats_mean":
            lk["leakage_free_model"]["post"]["permutation_test"]["p_value"],
        "H2_learned_routing_beats_random_rf":
            ar["full_feedback_learner_sweep"]["rf"]["learned_minus_random"]["wilcoxon_p"],
        "H3_learned_routing_beats_random_ridge":
            ar["full_feedback_learner_sweep"]["ridge"]["learned_minus_random"]["wilcoxon_p"],
        "H4_learned_routing_beats_random_gbr":
            ar["full_feedback_learner_sweep"]["gbr"]["learned_minus_random"]["wilcoxon_p"],
        "H5_oracle_gap_exceeds_noise_selection":
            orc["p_value_gap_exceeds_noise_null"],
        "H6_gain_model_beats_chance":
            lk["leakage_free_model"]["gain"]["permutation_test"]["p_value"],
    }
    keys = list(fam)
    praw = np.array([fam[k] for k in keys], float)
    order = np.argsort(praw)
    m = len(praw)
    holm = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * praw[i]
        run = max(run, val)
        holm[i] = min(1.0, run)
    bh = np.empty(m)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        val = praw[i] * m / (rank + 1)
        prev = min(prev, val)
        bh[i] = min(1.0, prev)
    mt = {k: {"p_raw": float(praw[j]), "p_holm": float(holm[j]),
              "p_bh": float(bh[j]),
              "significant_holm_0.05": bool(holm[j] < 0.05)}
          for j, k in enumerate(keys)}
    for k, v in mt.items():
        flag = "*" if v["significant_holm_0.05"] else " "
        print(f"  {flag} {k:44s} raw={v['p_raw']:.4f}  Holm={v['p_holm']:.4f}  "
              f"BH={v['p_bh']:.4f}")

    dump({"off_policy": ope, "oracle_optimism": orc,
          "multiple_testing": {"family": mt, "method": "Holm and Benjamini-Hochberg "
                                                       "over six prespecified tests"}},
         "rigor_policy.json")


if __name__ == "__main__":
    main()
