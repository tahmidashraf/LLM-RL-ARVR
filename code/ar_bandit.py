"""
AR branch, experiment 2: contextual-bandit evaluation on recorded actions.

Answers Reviewer 6 comment 1 ("were the three intervention actions and their outcomes
actually recorded?") and Reviewer 6 comment 4 (separating reward prediction from policy
performance).

Two bandit constructions are reported, and the manuscript keeps them clearly apart.

  Arm 1 -- RECORDED two-action bandit.
      The only intervention actually administered and logged in ARETE Pilot-3 is the
      PBIS-AR condition: condition in {non_ar, ar}. Actions and outcomes are therefore
      genuinely observed, but only one arm per learner is observed, so the value of a
      counterfactual policy has to be estimated off-policy. We report DM, IPS, SNIPS and
      cross-fitted doubly-robust estimates with learner-level and classroom-clustered
      bootstrap intervals.

  Arm 2 -- FULL-FEEDBACK three-action benchmark.
      The three pedagogical targets used in the paper are mapped onto three SEL
      competencies that ARETE measures for every learner at both pre- and post-test:
          growth_mindset  -> Executive Skills Questionnaire   (esq)
          teamwork        -> Classroom Climate Scale          (ccs)
          perseverance    -> Self-Efficacy Questionnaire      (seq)
      The reward of every arm is therefore observed for every learner, the exact policy
      value is computable without any off-policy estimator, and no outcome is simulated.
      What the benchmark measures is the bandit's ability to route a learner, from
      pre-intervention information only, to the competency on which that learner will
      gain the most.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import SEED, block, dump, load_def

RNG = np.random.default_rng(SEED)
N_BOOT = 10000
CLIP = 0.05                       # propensity clipping

SCALES = {                        # arm name -> (questionnaire prefix, n items, reversed)
    "growth_mindset": ("esq", 25, True),    # executive-skill difficulties: lower is better
    "teamwork":       ("ccs", 16, False),
    "perseverance":   ("seq", 24, False),
}


def rf():
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("rf", RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                                  random_state=SEED, n_jobs=-1))])


# --------------------------------------------------------------------------- #
def build():
    d = load_def()
    cols = list(d.columns)
    d["cond_ar"] = (d["condition"].astype(str).str.lower() == "ar").astype(int)

    pre_cols = []
    for pre, _ in [("esq", 0), ("seq", 0), ("ccs", 0), ("obq", 0), ("SDQ", 0)]:
        pre_cols += block(cols, pre, ".pre")

    # per-scale pre / post totals, and standardised gain
    tot = {}
    for arm, (pref, n_items, rev) in SCALES.items():
        pre = block(cols, pref, ".pre")
        post = block(cols, pref, ".post")
        p = d[pre].sum(axis=1, min_count=max(1, int(0.7 * len(pre))))
        q = d[post].sum(axis=1, min_count=max(1, int(0.7 * len(post))))
        sign = -1.0 if rev else 1.0
        tot[arm] = {"pre": sign * p, "post": sign * q, "gain": sign * (q - p)}

    keep = pd.concat([tot[a]["gain"].notna() for a in SCALES], axis=1).all(axis=1)
    keep &= d[pre_cols].notna().mean(axis=1) > 0.5
    d = d[keep].reset_index(drop=True)
    for a in SCALES:
        for k in tot[a]:
            tot[a][k] = tot[a][k][keep].reset_index(drop=True)

    X = d[["grade", "gender", "age"] + pre_cols].astype(float)
    groups = d["classroom"].astype(str).values
    a_rec = d["cond_ar"].values.astype(int)

    # arm rewards, standardised across the cohort so the three arms are commensurate
    R = np.column_stack([tot[a]["gain"].values for a in SCALES])
    R = (R - R.mean(axis=0)) / (R.std(axis=0) + 1e-9)
    R = (R - R.min()) / (R.max() - R.min())        # -> [0,1]

    return d, X, groups, a_rec, R, tot, pre_cols


def cluster_boot(values, groups, n=N_BOOT):
    """Bootstrap the mean, resampling whole classrooms."""
    values = np.asarray(values, float)
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    out = np.empty(n)
    for b in range(n):
        pick = RNG.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx_by_g[g] for g in pick])
        out[b] = values[sel].mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def simple_boot(values, n=N_BOOT):
    v = np.asarray(values, float)
    idx = RNG.integers(0, len(v), size=(n, len(v)))
    m = v[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# --------------------------------------------------------------------------- #
# Arm 1: recorded two-action bandit with off-policy evaluation
# --------------------------------------------------------------------------- #
def recorded_bandit(X, groups, a_rec, reward):
    """DM / IPS / SNIPS / cross-fitted DR for the recorded PBIS-AR condition."""
    n = len(X)
    Xv = X.values
    y = np.asarray(reward, float)

    # behaviour-policy propensities, cross-fitted
    prop = np.zeros(n)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    pmodel = Pipeline([("imp", SimpleImputer(strategy="median")),
                       ("sc", StandardScaler()),
                       ("lr", LogisticRegression(max_iter=5000, C=0.1))])
    for tr, te in skf.split(Xv, a_rec):
        pmodel.fit(Xv[tr], a_rec[tr])
        prop[te] = pmodel.predict_proba(Xv[te])[:, 1]
    prop = np.clip(prop, CLIP, 1 - CLIP)
    e = np.where(a_rec == 1, prop, 1 - prop)       # propensity of the taken action

    # cross-fitted outcome models qhat(x, a)
    q = np.zeros((n, 2))
    kf = KFold(5, shuffle=True, random_state=SEED)
    for tr, te in kf.split(Xv):
        for a in (0, 1):
            m = rf()
            sel = tr[a_rec[tr] == a]
            if len(sel) < 5:
                q[te, a] = y[tr].mean()
                continue
            m.fit(Xv[sel], y[sel])
            q[te, a] = m.predict(Xv[te])

    pi_learned = (q[:, 1] >= q[:, 0]).astype(int)
    policies = {
        "learned_greedy": pi_learned,
        "always_ar": np.ones(n, int),
        "always_non_ar": np.zeros(n, int),
        "uniform_random": RNG.integers(0, 2, n),
        "frequency_matched": (RNG.random(n) < a_rec.mean()).astype(int),
    }

    out = {"n": int(n), "n_ar": int(a_rec.sum()), "n_non_ar": int((1 - a_rec).sum()),
           "behaviour_policy_value": float(y.mean()),
           "behaviour_policy_value_ci95": list(cluster_boot(y, groups)),
           "propensity_range": [float(prop.min()), float(prop.max())],
           "policies": {}}

    for name, pi in policies.items():
        match = (pi == a_rec).astype(float)
        w = match / e
        dm = q[np.arange(n), pi]
        ips_terms = w * y
        snips = ips_terms.sum() / max(w.sum(), 1e-9)
        dr_terms = dm + w * (y - q[np.arange(n), a_rec])
        out["policies"][name] = {
            "DM": float(dm.mean()), "DM_ci95": list(cluster_boot(dm, groups)),
            "IPS": float(ips_terms.mean()), "IPS_ci95": list(cluster_boot(ips_terms, groups)),
            "SNIPS": float(snips),
            "DR": float(dr_terms.mean()), "DR_ci95": list(cluster_boot(dr_terms, groups)),
            "ess": float(w.sum() ** 2 / max((w ** 2).sum(), 1e-9)),
            "overlap_with_logged": float(match.mean()),
        }
    return out


# --------------------------------------------------------------------------- #
# Arm 2: full-feedback three-action benchmark
# --------------------------------------------------------------------------- #
def _learner(kind):
    if kind == "rf":
        return rf()
    if kind == "ridge":
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler()),
                         ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 25)))])
    if kind == "gbr":
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("gbr", GradientBoostingRegressor(random_state=SEED))])
    raise ValueError(kind)


def full_feedback_bandit(X, groups, R, drop_own_scale=False, kind="rf"):
    """Exact policy value: every arm's reward is observed for every learner."""
    n, K = R.shape
    arms = list(SCALES)
    Xv = X.values
    qhat = np.zeros((n, K))

    kf = KFold(5, shuffle=True, random_state=SEED)
    for tr, te in kf.split(Xv):
        for k in range(K):
            cols = np.arange(Xv.shape[1])
            if drop_own_scale:
                pref = SCALES[arms[k]][0].lower()
                cols = np.array([j for j, c in enumerate(X.columns)
                                 if not c.lower().startswith(pref)])
            m = _learner(kind)
            m.fit(Xv[np.ix_(tr, cols)], R[tr, k])
            qhat[te, k] = m.predict(Xv[np.ix_(te, cols)])

    pi = qhat.argmax(axis=1)
    rows = np.arange(n)
    values = {
        "learned_greedy": R[rows, pi],
        "oracle_best_arm": R.max(axis=1),
        "uniform_random": R[rows, RNG.integers(0, K, n)],
        "worst_arm": R.min(axis=1),
    }
    for k, a in enumerate(arms):
        values[f"always_{a}"] = R[:, k]
    best_fixed = max(arms, key=lambda a: R[:, arms.index(a)].mean())

    out = {"n": int(n), "arms": arms, "drop_own_scale": bool(drop_own_scale),
           "best_fixed_arm": best_fixed, "policies": {}}
    for name, v in values.items():
        lo, hi = cluster_boot(v, groups)
        out["policies"][name] = {"value": float(v.mean()),
                                 "ci95_clustered": [lo, hi],
                                 "ci95_learner": list(simple_boot(v))}
    ora = values["oracle_best_arm"]
    unif = values["uniform_random"]
    lv = values["learned_greedy"]
    out["regret_vs_oracle"] = float((ora - lv).mean())
    out["normalised_improvement_over_random"] = float(
        (lv.mean() - unif.mean()) / max(ora.mean() - unif.mean(), 1e-9))
    diff = lv - R[:, arms.index(best_fixed)]
    out["gain_over_best_fixed_arm"] = {"mean": float(diff.mean()),
                                       "ci95_clustered": list(cluster_boot(diff, groups))}
    out["action_distribution"] = {a: int((pi == i).sum()) for i, a in enumerate(arms)}
    out["learner"] = kind

    # paired test of the learned policy against uniform random routing
    d = lv - unif
    lo, hi = cluster_boot(d, groups)
    out["learned_minus_random"] = {
        "mean": float(d.mean()), "ci95_clustered": [lo, hi],
        "wilcoxon_p": float(stats.wilcoxon(lv, unif).pvalue),
        "pct_learners_better": float((d > 0).mean() * 100)}
    out["available_headroom_oracle_minus_random"] = float(ora.mean() - unif.mean())
    return out


def main():
    d, X, groups, a_rec, R, tot, pre_cols = build()
    print(f"analysis sample: n={len(X)} learners, {len(set(groups))} classrooms, "
          f"{int(a_rec.sum())} AR / {int((1-a_rec).sum())} non-AR")

    reward_seq = ((tot["perseverance"]["post"] - 24.0) / 96.0).values
    print("\n[Arm 1] recorded two-action bandit, off-policy evaluation")
    a1 = recorded_bandit(X, groups, a_rec, reward_seq)
    for k, v in a1["policies"].items():
        print(f"  {k:20s} DM={v['DM']:.4f}  IPS={v['IPS']:.4f}  "
              f"SNIPS={v['SNIPS']:.4f}  DR={v['DR']:.4f}  ESS={v['ess']:.1f}")

    print("\n[Arm 2] full-feedback three-action benchmark")
    a2 = full_feedback_bandit(X, groups, R, drop_own_scale=False, kind="rf")
    for k, v in a2["policies"].items():
        print(f"  {k:22s} value={v['value']:.4f}  CI{v['ci95_clustered'][0]:.4f}"
              f"..{v['ci95_clustered'][1]:.4f}")
    print(f"  regret vs oracle = {a2['regret_vs_oracle']:.4f}; "
          f"normalised gain over random = {a2['normalised_improvement_over_random']:.3f}")

    print("\n[Arm 2, learner sweep] is the null robust to the choice of reward model?")
    sweep = {}
    for kind in ["rf", "ridge", "gbr"]:
        s = full_feedback_bandit(X, groups, R, drop_own_scale=False, kind=kind)
        sweep[kind] = s
        lm = s["learned_minus_random"]
        print(f"  {kind:6s} learned={s['policies']['learned_greedy']['value']:.4f}  "
              f"random={s['policies']['uniform_random']['value']:.4f}  "
              f"diff={lm['mean']:+.4f} [{lm['ci95_clustered'][0]:+.4f},"
              f"{lm['ci95_clustered'][1]:+.4f}]  p={lm['wilcoxon_p']:.3f}")

    print("\n[Arm 2b] same, with each arm's own pre-test scale removed from its features")
    a2b = full_feedback_bandit(X, groups, R, drop_own_scale=True, kind="rf")
    print(f"  learned={a2b['policies']['learned_greedy']['value']:.4f}  "
          f"random={a2b['policies']['uniform_random']['value']:.4f}  "
          f"oracle={a2b['policies']['oracle_best_arm']['value']:.4f}")

    dump({"recorded_two_action": a1,
          "full_feedback_three_action": a2,
          "full_feedback_learner_sweep": sweep,
          "full_feedback_three_action_scale_held_out": a2b},
         "ar_bandit.json")


if __name__ == "__main__":
    main()
