"""
VR branch, stage 2: dynamics learning, disclosed action model, controller comparison
across every FAST participant.

Answers Reviewer 6 comment 2 and Reviewer 4 comment 4(a).

What is estimated from real data
--------------------------------
  * the transition function f_theta(s_t) -> s_{t+1}, fitted on 40k+ real 1-second
    transitions and validated participant-out;
  * the empirical coupling between a change in movement speed and the smoothness of the
    following window, which is what fixes the sign and the scale of the action effects;
  * the prevalence, across all 217 sessions, of the decline-then-recovery reward pattern
    that v1 illustrated with a single session.

What is NOT in the data, and is therefore simulated with disclosed parameters
----------------------------------------------------------------------------
  FAST contains no adaptive guidance: none of hint_next_step, slow_down_cue,
  stabilize_hands_15s or micro_break_20s was ever administered, so their effects cannot
  be identified from the logs. The action model g_phi below is an explicit, fully
  disclosed counterfactual specification whose magnitudes are anchored on the measured
  speed-smoothness coupling and whose sensitivity is reported over a +/-50% range. Every
  controller comparison is therefore an evaluation inside this simulator, not an
  observed educational effect.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

import os

from common import DATA, SEED, boot_ci, dump

RNG = np.random.default_rng(SEED)

FEATS = ["z_head_speed", "z_hand_accel", "z_jerk", "z_symmetry",
         "z_smoothness", "z_overall_speed"]
I_SPEED = FEATS.index("z_overall_speed")
I_SMOOTH = FEATS.index("z_smoothness")
I_JERK = FEATS.index("z_jerk")
I_HEAD = FEATS.index("z_head_speed")

ACTIONS = ["none", "hint_next_step", "slow_down_cue",
           "stabilize_hands_15s", "micro_break_20s"]

H = 8              # MPC planning horizon, windows (= seconds)
GAMMA = 0.99
LAMBDA = 0.10      # uncertainty penalty weight
N_SHOOT = 96       # candidate action sequences per planning step
RHO = 0.6          # geometric decay of an action's after-effect


# --------------------------------------------------------------------------- #
def load_windows():
    df = pd.read_pickle(os.path.join(DATA, "fast", "windows.pkl"))
    df = df.sort_values(["session", "w"]).reset_index(drop=True)
    return df


def transitions(df):
    """(s_t, s_{t+1}) pairs that stay inside one session."""
    Xs, Ys, sess, part = [], [], [], []
    for sid, g in df.groupby("session", sort=False):
        v = g[FEATS].values
        if len(v) < 3:
            continue
        Xs.append(v[:-1]); Ys.append(v[1:])
        sess += [sid] * (len(v) - 1)
        part += [g["participant"].iloc[0]] * (len(v) - 1)
    return (np.vstack(Xs), np.vstack(Ys), np.array(sess), np.array(part))


def fit_dynamics(X, Y, groups):
    """Participant-out validation of the transition model, then refit on everything."""
    res = {}
    gkf = GroupKFold(n_splits=5)
    for name, make in [("ridge", lambda: Ridge(alpha=1.0)),
                       ("random_forest", lambda: RandomForestRegressor(
                           n_estimators=200, min_samples_leaf=20,
                           random_state=SEED, n_jobs=-1))]:
        per_dim = np.zeros((5, Y.shape[1]))
        for i, (tr, te) in enumerate(gkf.split(X, Y, groups)):
            m = make(); m.fit(X[tr], Y[tr])
            P = m.predict(X[te])
            for j in range(Y.shape[1]):
                ss_res = ((Y[te, j] - P[:, j]) ** 2).sum()
                ss_tot = ((Y[te, j] - Y[te, j].mean()) ** 2).sum()
                per_dim[i, j] = 1 - ss_res / ss_tot
        res[name] = {"per_dimension_r2": {FEATS[j]: float(per_dim[:, j].mean())
                                          for j in range(Y.shape[1])},
                     "mean_r2": float(per_dim.mean()),
                     "sd_across_folds": float(per_dim.mean(axis=1).std())}
    # reference: persistence, s_{t+1} = s_t
    per_dim = np.zeros(Y.shape[1])
    for j in range(Y.shape[1]):
        ss_res = ((Y[:, j] - X[:, j]) ** 2).sum()
        ss_tot = ((Y[:, j] - Y[:, j].mean()) ** 2).sum()
        per_dim[j] = 1 - ss_res / ss_tot
    res["persistence_baseline"] = {
        "per_dimension_r2": {FEATS[j]: float(per_dim[j]) for j in range(Y.shape[1])},
        "mean_r2": float(per_dim.mean())}

    model = Ridge(alpha=1.0).fit(X, Y)
    resid = Y - model.predict(X)
    return res, model, resid.std(axis=0)


def reward_autocorrelation(df, max_lag=30):
    """Mean within-session reward ACF, pooled over all sessions."""
    acf = np.full((df.session.nunique(), max_lag + 1), np.nan)
    for i, (_, g) in enumerate(df.groupby("session", sort=False)):
        r = g["reward"].values
        r = r - r.mean()
        denom = (r ** 2).sum()
        if denom <= 0 or len(r) < max_lag + 5:
            continue
        for k in range(max_lag + 1):
            acf[i, k] = (r[:len(r) - k] * r[k:]).sum() / denom
    m = np.nanmean(acf, axis=0)
    return {"lags": list(range(max_lag + 1)),
            "mean_acf": [float(v) for v in m],
            "acf_lag1": float(m[1]), "acf_lag5": float(m[5]),
            "acf_lag30": float(m[max_lag]),
            "n_sessions_used": int(np.isfinite(acf[:, 1]).sum())}


def speed_smoothness_coupling(X, Y):
    """
    Empirical anchor for the action model: how much does the smoothness of the next
    window change when the current window's speed changes by one standard deviation,
    holding the rest of the state fixed?
    """
    d_speed = X[:, I_SPEED]
    design = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(design, Y[:, I_SMOOTH], rcond=None)
    coef_speed = float(beta[1 + I_SPEED])
    r, p = stats.pearsonr(d_speed, Y[:, I_SMOOTH])
    return {"partial_coefficient_speed_on_next_smoothness": coef_speed,
            "marginal_pearson_r": float(r), "p_value": float(p),
            "n_transitions": int(len(X))}


def pause_effect(df):
    """
    Observational analogue of a rest cue: what happens to speed and smoothness in the
    three windows after a spontaneous low-speed episode, compared with matched windows?
    """
    treat_sm, ctrl_sm, treat_sp, ctrl_sp = [], [], [], []
    for _, g in df.groupby("session", sort=False):
        z = g[FEATS].values
        n = len(z)
        low = z[:, I_SPEED] < -1.0
        for t in range(2, n - 3):
            after = z[t + 1:t + 4]
            if low[t] and low[t - 1]:
                treat_sm.append(after[:, I_SMOOTH].mean())
                treat_sp.append(after[:, I_SPEED].mean())
            elif not low[t] and not low[t - 1] and abs(z[t, I_SPEED]) < 0.5:
                ctrl_sm.append(after[:, I_SMOOTH].mean())
                ctrl_sp.append(after[:, I_SPEED].mean())
    t_sm, p_sm = stats.ttest_ind(treat_sm, ctrl_sm, equal_var=False)
    return {"n_pause_episodes": len(treat_sm), "n_control_windows": len(ctrl_sm),
            "smoothness_after_pause": float(np.mean(treat_sm)),
            "smoothness_after_control": float(np.mean(ctrl_sm)),
            "delta_smoothness": float(np.mean(treat_sm) - np.mean(ctrl_sm)),
            "welch_t": float(t_sm), "p_value": float(p_sm),
            "speed_after_pause": float(np.mean(treat_sp)),
            "speed_after_control": float(np.mean(ctrl_sp))}


# --------------------------------------------------------------------------- #
# Disclosed action model
# --------------------------------------------------------------------------- #
def action_matrix(coupling, scale=1.0, anchor="design", pause=None):
    """
    g_phi(a): additive effect, in per-session z units, applied to the state predicted by
    f_theta. Speed effects are primary; the smoothness effect of each speed change is set
    by the measured coupling coefficient, so only the speed magnitudes and the two direct
    stabilisation terms are free parameters.

    anchor='design' uses the intended (literature-motivated) stabilisation benefit.
    anchor='data'   replaces the direct smoothness benefit of the two rest-type cues with
                    the effect actually measured after spontaneous pauses in FAST, which
                    turns out to have the opposite sign. Reporting both is what keeps the
                    simulated comparison honest.
    """
    b = coupling["partial_coefficient_speed_on_next_smoothness"]
    G = np.zeros((len(ACTIONS), len(FEATS)))
    spec = {
        "none":                (0.00, 0.00, 0.00),
        "hint_next_step":      (+0.15, 0.00, 0.00),
        "slow_down_cue":       (-0.40, 0.00, 0.00),
        "stabilize_hands_15s": (-0.15, +0.35, -0.30),
        "micro_break_20s":     (-0.70, +0.50, -0.40),
    }
    if anchor == "data" and pause is not None:
        d = float(pause["delta_smoothness"])
        spec["stabilize_hands_15s"] = (-0.15, 0.5 * d, -0.30)
        spec["micro_break_20s"] = (-0.70, d, -0.40)
    for i, a in enumerate(ACTIONS):
        d_sp, d_sm_direct, d_jk = (v * scale for v in spec[a])
        G[i, I_SPEED] = d_sp
        G[i, I_HEAD] = 0.7 * d_sp
        G[i, I_SMOOTH] = d_sm_direct + b * d_sp
        G[i, I_JERK] = d_jk
    return G, spec


def reward_of(state):
    return 0.6 * state[..., I_SPEED] + 0.4 * state[..., I_SMOOTH]


# --------------------------------------------------------------------------- #
# Controllers
# --------------------------------------------------------------------------- #
def rollout(model, G, sigma, s0, n_steps, controller, rng):
    """Simulate one session under a controller; returns rewards and chosen actions."""
    A, W = model.coef_, model.intercept_
    s = s0.copy()
    carry = np.zeros(len(FEATS))
    rewards, acts = np.empty(n_steps), np.empty(n_steps, int)
    comps = np.empty((n_steps, 2))

    for t in range(n_steps):
        a = controller(s, t, rng)
        acts[t] = a
        carry = RHO * carry + G[a]
        s = A @ s + W + carry + rng.normal(0, sigma) * 0.5
        s = np.clip(s, -4, 4)
        rewards[t] = reward_of(s)
        comps[t] = (s[I_SPEED], s[I_SMOOTH])
    return rewards, acts, comps


def make_mpc(model, G, sigma):
    A, W = model.coef_, model.intercept_
    disc = GAMMA ** np.arange(H)

    def ctrl(s, t, rng):
        cand = rng.integers(0, len(ACTIONS), size=(N_SHOOT, H))
        S = np.tile(s, (N_SHOOT, 1))
        carry = np.zeros((N_SHOOT, len(FEATS)))
        ret = np.zeros(N_SHOOT)
        unc = np.zeros(N_SHOOT)
        for k in range(H):
            carry = RHO * carry + G[cand[:, k]]
            S = S @ A.T + W + carry
            ret += disc[k] * reward_of(S)
            unc += disc[k] * np.abs(S).max(axis=1)
        return int(cand[np.argmax(ret - LAMBDA * unc), 0])
    return ctrl


def ctrl_none(s, t, rng):
    return 0


def ctrl_random(s, t, rng):
    return int(rng.integers(0, len(ACTIONS)))


def ctrl_rule(s, t, rng):
    """Threshold heuristic on the same signals the MPC sees."""
    if s[I_HEAD] > 2.5:
        return ACTIONS.index("micro_break_20s")
    if s[I_SPEED] > 1.0:
        return ACTIONS.index("slow_down_cue")
    if s[I_SMOOTH] < -1.0:
        return ACTIONS.index("stabilize_hands_15s")
    return ACTIONS.index("hint_next_step")


def make_greedy(model, G):
    A, W = model.coef_, model.intercept_

    def ctrl(s, t, rng):
        nxt = np.stack([A @ s + W + G[a] for a in range(len(ACTIONS))])
        return int(np.argmax(reward_of(nxt)))
    return ctrl


# --------------------------------------------------------------------------- #
def compare_controllers(df, model, G, sigma, seed_offset=0):
    per_session = {c: {} for c in ["mpc", "greedy_1step", "rule_based",
                                   "no_intervention", "random"]}
    act_counts = {c: np.zeros(len(ACTIONS)) for c in per_session}
    comp_sum = {c: np.zeros(2) for c in per_session}
    comp_n = {c: 0 for c in per_session}

    controllers = {
        "mpc": make_mpc(model, G, sigma),
        "greedy_1step": make_greedy(model, G),
        "rule_based": ctrl_rule,
        "no_intervention": ctrl_none,
        "random": ctrl_random,
    }

    for si, (sid, g) in enumerate(df.groupby("session", sort=False)):
        s0 = g[FEATS].values[0]
        n_steps = min(len(g), 240)
        for cname, cfn in controllers.items():
            rng = np.random.default_rng(SEED + seed_offset + si)
            r, a, comp = rollout(model, G, sigma, s0, n_steps, cfn, rng)
            per_session[cname][sid] = float(r.mean())
            np.add.at(act_counts[cname], a, 1)
            comp_sum[cname] += comp.sum(axis=0)
            comp_n[cname] += len(comp)

    part_of = df.groupby("session")["participant"].first().to_dict()
    per_part = {}
    for c, d_ in per_session.items():
        s = pd.Series(d_)
        per_part[c] = s.groupby(s.index.map(part_of)).mean()

    decomp = {c: {"mean_z_speed": float(comp_sum[c][0] / comp_n[c]),
                  "mean_z_smoothness": float(comp_sum[c][1] / comp_n[c]),
                  "speed_share_of_reward": float(
                      0.6 * comp_sum[c][0] /
                      (0.6 * comp_sum[c][0] + 0.4 * comp_sum[c][1] + 1e-12))}
              for c in per_session}
    return per_session, per_part, act_counts, decomp


def paired_stats(per_part, ref="no_intervention"):
    out = {}
    base = per_part[ref]
    for c, v in per_part.items():
        a, b = v.align(base, join="inner")
        d = (a - b).values
        w = stats.wilcoxon(a.values, b.values) if c != ref else None
        lo, hi = boot_ci(d)
        out[c] = {"mean_reward": float(a.mean()),
                  "sd_reward_across_participants": float(a.std(ddof=1)),
                  "mean_diff_vs_no_intervention": float(d.mean()),
                  "sd_diff": float(d.std(ddof=1)),
                  "diff_ci95": [lo, hi],
                  "wilcoxon_p": (float(w.pvalue) if w is not None else None),
                  "n_participants": int(len(d)),
                  "pct_participants_improved": float((d > 0).mean() * 100)}
    return out


def stabilisation_prevalence(df):
    """
    How often does the v1 'decline then recovery' cumulative-reward shape actually occur?
    A session counts as stabilising when its cumulative reward reaches its minimum in the
    middle 60% of the session and then recovers by at least 10% of the drop.
    """
    flags, recov = [], []
    for _, g in df.groupby("session", sort=False):
        c = g["reward"].cumsum().values
        n = len(c)
        if n < 30:
            continue
        i = int(np.argmin(c))
        drop = c[0] - c[i]
        rec = c[-1] - c[i]
        ok = (0.2 * n <= i <= 0.8 * n) and drop > 0 and rec > 0.10 * drop
        flags.append(bool(ok))
        recov.append(float(rec / drop) if drop > 0 else np.nan)
    flags = np.array(flags)
    lo, hi = boot_ci(flags.astype(float))
    return {"n_sessions": int(len(flags)),
            "pct_sessions_with_pattern": float(flags.mean() * 100),
            "ci95_pct": [lo * 100, hi * 100],
            "median_recovery_fraction": float(np.nanmedian(recov))}


def safety_prevalence(df):
    """Real-data rate of the physiological risk indicator used by the safety layer."""
    trig = (df["z_head_speed"] > 2.5)
    per_sess = trig.groupby(df["session"]).mean()
    return {"pct_windows_flagged": float(trig.mean() * 100),
            "pct_sessions_with_at_least_one_flag":
                float((trig.groupby(df["session"]).sum() > 0).mean() * 100),
            "mean_flags_per_session": float(trig.groupby(df["session"]).sum().mean()),
            "per_session_rate_ci95": list(boot_ci(per_sess.values * 100))}


def main():
    df = load_windows()
    print(f"windows={len(df)}  sessions={df.session.nunique()}  "
          f"participants={df.participant.nunique()}")

    X, Y, sess, part = transitions(df)
    print(f"transitions={len(X)}")

    dyn, model, sigma = fit_dynamics(X, Y, part)
    print(f"  dynamics ridge mean R2={dyn['ridge']['mean_r2']:.3f}  "
          f"RF mean R2={dyn['random_forest']['mean_r2']:.3f}  "
          f"persistence mean R2={dyn['persistence_baseline']['mean_r2']:.3f}")

    acf = reward_autocorrelation(df)
    print(f"  reward ACF lag1={acf['acf_lag1']:.3f}  lag5={acf['acf_lag5']:.3f}  "
          f"lag30={acf['acf_lag30']:.3f} (pooled over {acf['n_sessions_used']} sessions)")

    coup = speed_smoothness_coupling(X, Y)
    print(f"  speed->next-smoothness partial coefficient = "
          f"{coup['partial_coefficient_speed_on_next_smoothness']:+.3f}")

    pause = pause_effect(df)
    print(f"  natural pause: delta smoothness = {pause['delta_smoothness']:+.3f} "
          f"(p={pause['p_value']:.2g}, {pause['n_pause_episodes']} episodes)")

    stab = stabilisation_prevalence(df)
    print(f"  decline-then-recovery pattern in {stab['pct_sessions_with_pattern']:.1f}% "
          f"of {stab['n_sessions']} sessions")

    safe = safety_prevalence(df)
    print(f"  risk indicator fires in {safe['pct_windows_flagged']:.2f}% of windows")

    G, spec = action_matrix(coup, scale=1.0)
    print("\n  controller comparison across all participants (design-anchored effects)")
    _, per_part, act_counts, decomp = compare_controllers(df, model, G, sigma)
    prim = paired_stats(per_part)
    for c, v in prim.items():
        print(f"    {c:16s} reward={v['mean_reward']:+.4f}  "
              f"diff={v['mean_diff_vs_no_intervention']:+.4f} "
              f"[{v['diff_ci95'][0]:+.4f},{v['diff_ci95'][1]:+.4f}]  "
              f"improved={v['pct_participants_improved']:.0f}%  "
              f"z_speed={decomp[c]['mean_z_speed']:+.3f} "
              f"z_smooth={decomp[c]['mean_z_smoothness']:+.3f}")

    print("\n  same comparison with the rest-cue benefit anchored on the measured "
          "pause effect")
    G_d, spec_d = action_matrix(coup, scale=1.0, anchor="data", pause=pause)
    _, per_part_d, _, decomp_d = compare_controllers(df, model, G_d, sigma,
                                                     seed_offset=7)
    anchored = paired_stats(per_part_d)
    for c, v in anchored.items():
        print(f"    {c:16s} reward={v['mean_reward']:+.4f}  "
              f"diff={v['mean_diff_vs_no_intervention']:+.4f}")

    print("\n  sensitivity to the disclosed effect magnitudes")
    sens = {}
    for sc in [0.5, 0.75, 1.0, 1.25, 1.5]:
        Gs, _ = action_matrix(coup, scale=sc)
        _, pp, _, _ = compare_controllers(df, model, Gs, sigma, seed_offset=int(sc * 100))
        st = paired_stats(pp)
        sens[f"scale_{sc}"] = {c: {"mean_reward": v["mean_reward"],
                                   "diff_vs_no_intervention":
                                       v["mean_diff_vs_no_intervention"]}
                               for c, v in st.items()}
        order = sorted(st, key=lambda c: -st[c]["mean_reward"])
        print(f"    scale={sc:<5} ranking: {' > '.join(order)}")

    dump({"dynamics": dyn,
          "reward_autocorrelation": acf,
          "speed_smoothness_coupling": coup,
          "natural_pause_analogue": pause,
          "stabilisation_prevalence": stab,
          "safety_indicator_prevalence": safe,
          "action_model_specification":
              {"decay_rho": RHO, "horizon_H": H, "gamma": GAMMA,
               "uncertainty_weight_lambda": LAMBDA, "shooting_candidates": N_SHOOT,
               "effects_z_units_speed_smoothdirect_jerk": spec,
               "effects_data_anchored_variant": spec_d,
               "smoothness_effect_of_speed_is_data_derived": True},
          "reward_decomposition": decomp,
          "controller_comparison_data_anchored": anchored,
          "controller_comparison_primary": prim,
          "controller_action_counts":
              {c: {ACTIONS[i]: int(v[i]) for i in range(len(ACTIONS))}
               for c, v in act_counts.items()},
          "sensitivity": sens},
         "vr_control.json")

    pd.DataFrame(per_part).to_csv(
        os.path.join(os.path.dirname(DATA), "results", "vr_per_participant.csv"))


if __name__ == "__main__":
    main()
