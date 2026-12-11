"""
VR branch: transition-model ladder, external validity, and partial-identification
sensitivity analysis for the simulated controller comparison.

Nothing in the controller comparison is an observed intervention effect. FAST contains no
administered cues, so this script maps the region of the assumed-effect space in which the
controller beats doing nothing, and the region in which it does not. That is a
partial-identification exercise, not evidence of effectiveness.
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

import vr_control as vc
from common import DATA, RESULTS, SEED, dump
from vr_control import (ACTIONS, FEATS, GAMMA, H, I_HEAD, I_JERK, I_SMOOTH,
                        I_SPEED, LAMBDA, N_SHOOT, RHO, ctrl_none, ctrl_random,
                        ctrl_rule, load_windows, make_greedy, make_mpc,
                        reward_of, rollout, speed_smoothness_coupling,
                        transitions)

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(SEED)
N_BOOT = 4000


def cluster_ci(values, groups, n=N_BOOT):
    values = np.asarray(values, float)
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    out = np.empty(n)
    for b in range(n):
        pick = RNG.choice(uniq, len(uniq), replace=True)
        sel = np.concatenate([idx[g] for g in pick])
        out[b] = values[sel].mean()
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


# --------------------------------------------------------------------------- #
def transition_ladder(X, Y, part):
    """Persistence, linear and nonlinear one-step models, held out by participant."""
    res = {}
    gkf = GroupKFold(n_splits=5)

    per_dim = np.zeros(Y.shape[1])
    for j in range(Y.shape[1]):
        ss_res = ((Y[:, j] - X[:, j]) ** 2).sum()
        ss_tot = ((Y[:, j] - Y[:, j].mean()) ** 2).sum()
        per_dim[j] = 1 - ss_res / ss_tot
    res["persistence"] = {"mean_r2": float(per_dim.mean()),
                          "per_dimension": {FEATS[j]: float(per_dim[j])
                                            for j in range(Y.shape[1])}}

    for name, make in [("linear_ridge", lambda: Ridge(alpha=1.0)),
                       ("nonlinear_rf", lambda: RandomForestRegressor(
                           n_estimators=200, min_samples_leaf=20,
                           random_state=SEED, n_jobs=2))]:
        fold_r2 = []
        for tr, te in gkf.split(X, Y, part):
            m = make(); m.fit(X[tr], Y[tr])
            P = m.predict(X[te])
            dims = []
            for j in range(Y.shape[1]):
                ss_res = ((Y[te, j] - P[:, j]) ** 2).sum()
                ss_tot = ((Y[te, j] - Y[te, j].mean()) ** 2).sum()
                dims.append(1 - ss_res / ss_tot)
            fold_r2.append(np.mean(dims))
        res[name] = {"mean_r2": float(np.mean(fold_r2)),
                     "sd_across_folds": float(np.std(fold_r2)),
                     "fold_r2": [float(x) for x in fold_r2]}
    return res


def external_validity(df):
    """Train the transition model on one build, test on the other. Genuinely held out."""
    out = {}
    for tr_build, te_build in [("BuildA", "BuildB"), ("BuildB", "BuildA")]:
        Xtr, Ytr, _, _ = transitions(df[df.build == tr_build])
        Xte, Yte, _, _ = transitions(df[df.build == te_build])
        m = Ridge(alpha=1.0).fit(Xtr, Ytr)
        P = m.predict(Xte)
        dims = {}
        for j in range(Yte.shape[1]):
            ss_res = ((Yte[:, j] - P[:, j]) ** 2).sum()
            ss_tot = ((Yte[:, j] - Yte[:, j].mean()) ** 2).sum()
            dims[FEATS[j]] = float(1 - ss_res / ss_tot)
        out[f"train_{tr_build}_test_{te_build}"] = {
            "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
            "mean_r2": float(np.mean(list(dims.values()))),
            "per_dimension": dims}
    return out


# --------------------------------------------------------------------------- #
def build_G(coupling, spec):
    b = coupling["partial_coefficient_speed_on_next_smoothness"]
    G = np.zeros((len(ACTIONS), len(FEATS)))
    for i, a in enumerate(ACTIONS):
        d_sp, d_sm, d_jk = spec[a]
        G[i, I_SPEED] = d_sp
        G[i, I_HEAD] = 0.7 * d_sp
        G[i, I_SMOOTH] = d_sm + b * d_sp
        G[i, I_JERK] = d_jk
    return G


BASE_SPEC = {
    "none": (0.00, 0.00, 0.00),
    "hint_next_step": (+0.15, 0.00, 0.00),
    "slow_down_cue": (-0.40, 0.00, 0.00),
    "stabilize_hands_15s": (-0.15, +0.35, -0.30),
    "micro_break_20s": (-0.70, +0.50, -0.40),
}


def make_conservative_mpc(model, G, sigma, lam):
    A, W = model.coef_, model.intercept_
    hz = vc.H
    disc = GAMMA ** np.arange(hz)

    def ctrl(s, t, rng):
        cand = rng.integers(0, len(ACTIONS), size=(N_SHOOT, hz))
        S = np.tile(s, (N_SHOOT, 1))
        carry = np.zeros((N_SHOOT, len(FEATS)))
        ret = np.zeros(N_SHOOT); unc = np.zeros(N_SHOOT)
        for k in range(hz):
            carry = vc.RHO * carry + G[cand[:, k]]
            S = S @ A.T + W + carry
            ret += disc[k] * reward_of(S)
            unc += disc[k] * np.abs(S).max(axis=1)
        return int(cand[np.argmax(ret - lam * unc), 0])
    return ctrl


def run_pair(df_sub, model, G, sigma, build_controllers, horizon=None, rho=None):
    """
    Mean window reward per session. `build_controllers` is a callable so that the
    controllers are constructed *after* the horizon and decay globals are set: both are
    captured by closure inside make_mpc and read from vr_control's namespace inside
    rollout, so they must be patched on the module object, not on a local name.
    """
    old_h, old_rho = vc.H, vc.RHO
    if horizon is not None:
        vc.H = horizon
    if rho is not None:
        vc.RHO = rho
    try:
        controllers = build_controllers()
        per = {c: {} for c in controllers}
        for si, (sid, g) in enumerate(df_sub.groupby("session", sort=False)):
            s0 = g[FEATS].values[0]
            n_steps = min(len(g), 240)
            for cname, cfn in controllers.items():
                rng = np.random.default_rng(SEED + si)
                r, _, _ = vc.rollout(model, G, sigma, s0, n_steps, cfn, rng)
                per[cname][sid] = float(r.mean())
    finally:
        vc.H, vc.RHO = old_h, old_rho
    return per


def main():
    df = load_windows()
    X, Y, sess, part = transitions(df)
    print(f"windows {len(df)}  sessions {df.session.nunique()}  "
          f"participants {df.participant.nunique()}  transitions {len(X)}")

    res = {"sample": {"n_windows": int(len(df)),
                      "n_sessions": int(df.session.nunique()),
                      "n_participants": int(df.participant.nunique()),
                      "n_transitions": int(len(X)),
                      "windows_per_participant": {
                          "mean": float(df.groupby("participant").size().mean()),
                          "min": int(df.groupby("participant").size().min()),
                          "max": int(df.groupby("participant").size().max())}}}

    print("\n[1] transition-model ladder, held out by participant")
    res["transition_ladder"] = transition_ladder(X, Y, part)
    for k, v in res["transition_ladder"].items():
        print(f"  {k:14s} mean R2 = {v['mean_r2']:+.3f}")

    print("\n[2] external validity across builds")
    res["external_validity"] = external_validity(df)
    for k, v in res["external_validity"].items():
        print(f"  {k}: mean R2 = {v['mean_r2']:+.3f} "
              f"(train {v['n_train']}, test {v['n_test']})")

    coup = speed_smoothness_coupling(X, Y)
    model = Ridge(alpha=1.0).fit(X, Y)
    sigma = (Y - model.predict(X)).std(axis=0)
    res["speed_smoothness_coupling"] = coup

    # one session per participant keeps the surface tractable and the unit clean
    first = df.groupby("participant")["session"].first().values
    sub = df[df.session.isin(first)].copy()
    part_of = sub.groupby("session")["participant"].first().to_dict()
    print(f"\n[3] sensitivity grid on {sub.session.nunique()} sessions "
          f"(one per participant)")

    # --- one-at-a-time sensitivity -------------------------------------------
    print("\n  one-at-a-time parameter sweep")
    oat = {}
    ctrls_full = {"mpc": None, "no_intervention": ctrl_none}
    for act in ["stabilize_hands_15s", "micro_break_20s", "slow_down_cue",
                "hint_next_step"]:
        oat[act] = {}
        for delta in [-0.6, -0.3, 0.0, 0.3, 0.6]:
            spec = {k: list(v) for k, v in BASE_SPEC.items()}
            spec[act][1] = delta
            spec = {k: tuple(v) for k, v in spec.items()}
            G = build_G(coup, spec)
            per = run_pair(sub, model, G, sigma,
                           lambda G=G: {"mpc": vc.make_mpc(model, G, sigma),
                                        "no_intervention": ctrl_none})
            s = pd.Series(per["mpc"]); b = pd.Series(per["no_intervention"])
            diff = (s - b).groupby(s.index.map(part_of)).mean()
            oat[act][f"smoothness_effect_{delta:+.2f}"] = float(diff.mean())
        print(f"    {act:22s} " +
              "  ".join(f"{k.split('_')[-1]}:{v:+.3f}" for k, v in oat[act].items()))
    res["one_at_a_time_sensitivity"] = oat

    # --- tipping-point surface -----------------------------------------------
    print("\n  tipping-point surface (rest-cue smoothness effect x global scale)")
    rest_vals = np.round(np.linspace(-0.6, 0.6, 7), 3)
    scale_vals = np.round(np.linspace(0.5, 1.5, 5), 3)
    surface = np.zeros((len(rest_vals), len(scale_vals)))
    for i, rv in enumerate(rest_vals):
        for j, sc in enumerate(scale_vals):
            spec = {k: list(v) for k, v in BASE_SPEC.items()}
            spec["stabilize_hands_15s"][1] = rv * 0.7
            spec["micro_break_20s"][1] = rv
            spec = {k: tuple(x * (sc if idx != 1 else 1.0) for idx, x in enumerate(v))
                    for k, v in spec.items()}
            G = build_G(coup, spec)
            per = run_pair(sub, model, G, sigma,
                           lambda G=G: {"mpc": vc.make_mpc(model, G, sigma),
                                        "no_intervention": ctrl_none})
            s = pd.Series(per["mpc"]); b = pd.Series(per["no_intervention"])
            diff = (s - b).groupby(s.index.map(part_of)).mean()
            surface[i, j] = float(diff.mean())
        print(f"    rest-cue smoothness {rv:+.2f}: " +
              " ".join(f"{surface[i,j]:+.3f}" for j in range(len(scale_vals))))
    res["tipping_surface"] = {
        "rest_cue_smoothness_values": [float(x) for x in rest_vals],
        "global_scale_values": [float(x) for x in scale_vals],
        "mpc_minus_no_intervention": surface.tolist(),
        "measured_post_pause_effect": None}
    np.save(os.path.join(RESULTS, "vr_tipping_surface.npy"), surface)

    # --- sign reversal + horizon + decay + reward weights ---------------------
    print("\n  structural variations")
    variations = {}
    def run_cfg(spec, horizon=None, rho=None, lam=None):
        G = build_G(coup, spec)

        def builder():
            mpc = (make_conservative_mpc(model, G, sigma, lam) if lam is not None
                   else vc.make_mpc(model, G, sigma))
            return {"mpc": mpc, "no_intervention": ctrl_none}
        per = run_pair(sub, model, G, sigma, builder, horizon=horizon, rho=rho)
        s = pd.Series(per["mpc"]); b = pd.Series(per["no_intervention"])
        d = (s - b).groupby(s.index.map(part_of)).mean()
        return float(d.mean()), cluster_ci(d.values, d.index.values)

    base_spec = {k: tuple(v) for k, v in BASE_SPEC.items()}
    sign_spec = {k: (v[0], -v[1], v[2]) for k, v in BASE_SPEC.items()}
    for label, kw in [("design_anchored", dict(spec=base_spec)),
                      ("all_smoothness_signs_reversed", dict(spec=sign_spec)),
                      ("horizon_H4", dict(spec=base_spec, horizon=4)),
                      ("horizon_H16", dict(spec=base_spec, horizon=16)),
                      ("decay_rho_0.3", dict(spec=base_spec, rho=0.3)),
                      ("decay_rho_0.9", dict(spec=base_spec, rho=0.9)),
                      ("conservative_lambda_0.5", dict(spec=base_spec, lam=0.5)),
                      ("conservative_lambda_1.0", dict(spec=base_spec, lam=1.0))]:
        m, ci = run_cfg(**kw)
        variations[label] = {"mpc_minus_none": m, "ci95_participant_cluster": ci}
        print(f"    {label:30s} {m:+.4f}  [{ci[0]:+.4f},{ci[1]:+.4f}]")
    res["structural_variations"] = variations

    dump(res, "rigor_vr.json")


if __name__ == "__main__":
    main()
