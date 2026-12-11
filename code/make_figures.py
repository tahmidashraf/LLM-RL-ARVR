"""
Build the four multi-panel result figures for the revised manuscript.

Each figure replaces a cluster of the single-panel plots in v1, so the results section
carries roughly the same evidence in a quarter of the float space, with the panel labels
(a), (b), (c) ... referenced directly from the text.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_predict, permutation_test_score
from sklearn.pipeline import Pipeline

from ar_leakage import build_def_matrices
from common import DATA, FIGS, RESULTS, SEED, load_dutch

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.titlepad": 6, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight",
})

C = {"leak": "#c0392b", "clean": "#2471a3", "neutral": "#7f8c8d",
     "ok": "#1e8449", "warn": "#d68910", "alt": "#6c3483"}


def res(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as f:
        return json.load(f)


def label(ax, text):
    ax.text(-0.20, 1.10, text, transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="bottom")


def save(fig, name):
    p = os.path.join(FIGS, name)
    fig.savefig(p)
    plt.close(fig)
    print(f"[wrote] {p}")


# --------------------------------------------------------------------------- #
def fig_leakage():
    L = res("ar_leakage.json")
    cfg = L["leakage_configurations"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))

    # (a) R2 by feature-set configuration
    ax = axes[0, 0]
    keys = ["A_v1_all_numeric_features", "B_subscales_only", "C_items_only",
            "D_composites_removed_items_kept", "E_leakage_free_pre_only"]
    short = ["all numeric\ncolumns", "post subscales\nonly", "post items\nonly",
             "subscales removed,\nitems kept", "leakage-free\n(pre-test only)"]
    means = [cfg[k]["rf"]["mean"] for k in keys]
    sds = [cfg[k]["rf"]["sd"] for k in keys]
    cols = [C["leak"]] * 4 + [C["clean"]]
    ax.bar(range(5), means, yerr=sds, color=cols, capsize=2.5, width=0.66)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(range(5))
    ax.set_xticklabels(short, rotation=30, ha="right")
    ax.set_ylabel("cross-validated $R^2$")
    ax.set_title("Reward-model accuracy by feature set")
    for i, (v, sd) in enumerate(zip(means, sds)):
        ax.text(i, v + sd + 0.05, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_ylim(-0.45, 1.05)
    label(ax, "(a)")

    # (b) the arithmetic identity that produces the leak
    ax = axes[0, 1]
    d = load_dutch()
    x = (d.SE_SSE_H + d.SE_ESE_H + d.SE_ASE_H).values
    y = d.SE_ALL_H.values
    ok = np.isfinite(x) & np.isfinite(y)
    ax.scatter(x[ok], y[ok], s=12, color=C["leak"], alpha=0.75, edgecolor="none")
    lim = [np.nanmin(y[ok]) - 3, np.nanmax(y[ok]) + 3]
    ax.plot(lim, lim, "k--", lw=0.9, label="y = x")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("SE_SSE_H + SE_ESE_H + SE_ASE_H  (features)")
    ax.set_ylabel("SE_ALL_H  (reward target)")
    ax.set_title("Target is an exact sum of three features")
    ax.legend(loc="upper left", frameon=False)
    label(ax, "(b)")

    # (c) leakage-free predictions vs observed, under the PRIMARY scheme:
    #     leave-one-classroom-out with hyperparameters tuned inside training classrooms
    ax = axes[1, 0]
    from rigor_ar import assemble, loco
    _, Xr, _, y_post, _, groups, _, _ = assemble()
    pred, _ = loco("random_forest", Xr, y_post.values, groups)
    X = Xr
    ax.scatter(pred, y_post.values, s=12, color=C["clean"], alpha=0.7, edgecolor="none")
    lo = min(pred.min(), y_post.min()) - 0.03
    hi = max(pred.max(), y_post.max()) + 0.03
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.9)
    A = res("rigor_ar.json")
    r2 = A["baseline_ladder_loco"]["post"]["random_forest"]["r2_loco"]
    ci = A["baseline_ladder_loco"]["post"]["random_forest"]["r2_loco_ci95_cluster"]
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("out-of-fold prediction (leave-one-classroom-out)")
    ax.set_ylabel("observed post-test score")
    ax.set_title(f"Leakage-free model, $R^2$={r2:.2f} "
                 f"[{ci[0]:.2f}, {ci[1]:.2f}]")
    label(ax, "(c)")

    # (d) permutation null, on a random 5-fold split (the reference scheme for this test)
    ax = axes[1, 1]
    model = Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("rf", RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                                   random_state=SEED, n_jobs=2))])
    score, perms, pval = permutation_test_score(
        model, X.values, y_post.values, scoring="r2",
        cv=KFold(5, shuffle=True, random_state=SEED),
        n_permutations=100, random_state=SEED, n_jobs=1)
    ax.hist(perms, bins=20, color=C["neutral"], alpha=0.8, label="permuted labels")
    ax.axvline(score, color=C["clean"], lw=1.8, label=f"observed ({score:.2f})")
    ax.set_xlabel("cross-validated $R^2$")
    ax.set_ylabel("count")
    ax.set_title(f"Permutation test, p = {pval:.4f}")
    ax.legend(frameon=False, loc="upper left")
    label(ax, "(d)")

    fig.tight_layout(w_pad=2.6, h_pad=3.0)
    save(fig, "fig_ar_leakage.png")


# --------------------------------------------------------------------------- #
def fig_bandit():
    B = res("ar_bandit.json")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))

    # (a) off-policy estimates, recorded two-action bandit
    ax = axes[0, 0]
    pol = B["recorded_two_action"]["policies"]
    names = list(pol)
    xs = np.arange(len(names))
    for off, est, col, mk in [(-0.22, "DM", C["neutral"], "o"),
                              (0.0, "SNIPS", C["warn"], "s"),
                              (0.22, "DR", C["clean"], "^")]:
        vals = [pol[n][est] for n in names]
        if est == "DR":
            err = np.array([[v - pol[n]["DR_ci95"][0], pol[n]["DR_ci95"][1] - v]
                            for n, v in zip(names, vals)]).T
            ax.errorbar(xs + off, vals, yerr=err, fmt=mk, ms=4, color=col,
                        capsize=2, lw=1, label=est)
        else:
            ax.plot(xs + off, vals, mk, ms=4, color=col, label=est)
    ax.axhline(B["recorded_two_action"]["behaviour_policy_value"], color="k",
               ls="--", lw=0.9, label="logged policy")
    ax.set_xticks(xs)
    ax.set_xticklabels([n.replace("_", "\n") for n in names], rotation=0)
    ax.set_ylabel("estimated policy value")
    ax.set_title("Recorded two-action bandit (n=89)")
    ax.legend(frameon=False, ncol=2, fontsize=6.5)
    label(ax, "(a)")

    # (b) full-feedback three-action policy values
    ax = axes[0, 1]
    pol = B["full_feedback_three_action"]["policies"]
    # Standardised arm rewards make the three fixed arms identical in value, and that
    # common value is also the expectation of uniform random routing, so they are one bar.
    # The three arms do NOT share an interval; report the widest rather than the narrowest.
    order = ["worst_arm", "learned_greedy", "always_growth_mindset", "oracle_best_arm"]
    short = ["worst arm", "learned\nbandit",
             "any fixed arm =\nrandom routing\n(expectation)", "oracle"]
    fixed = ["always_growth_mindset", "always_teamwork", "always_perseverance"]
    widest = max(fixed, key=lambda k: (pol[k]["ci95_clustered"][1]
                                       - pol[k]["ci95_clustered"][0]))
    ci = {k: pol[k]["ci95_clustered"] for k in order}
    ci["always_growth_mindset"] = pol[widest]["ci95_clustered"]
    vals = [pol[k]["value"] for k in order]
    err = np.array([[v - ci[k][0], ci[k][1] - v] for k, v in zip(order, vals)]).T
    cols = [C["neutral"], C["clean"], C["neutral"], C["ok"]]
    ax.bar(range(len(order)), vals, yerr=err, color=cols, capsize=2.5, width=0.6)
    # One sampled realisation of random routing, drawn as a draw and not as a baseline.
    draw = pol["uniform_random"]["value"]
    ax.plot([2], [draw], marker="o", ms=5.5, mfc="none", mec=C["warn"], mew=1.5,
            ls="none", zorder=6)
    ax.annotate("one sampled\nrandom draw", xy=(2.06, draw),
                xytext=(2.62, draw + 0.045), fontsize=6.0, color=C["warn"],
                ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-", color=C["warn"], lw=0.7))
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(short, fontsize=6.1)
    ax.set_ylim(0.30, 0.62)
    ax.set_ylabel("exact policy value")
    ax.set_title("Full-feedback three-action benchmark")
    label(ax, "(b)")

    # (c) learned minus random, across reward models
    ax = axes[1, 0]
    sw = B["full_feedback_learner_sweep"]
    ks = list(sw)
    vals = [sw[k]["learned_minus_random"]["mean"] for k in ks]
    err = np.array([[v - sw[k]["learned_minus_random"]["ci95_clustered"][0],
                     sw[k]["learned_minus_random"]["ci95_clustered"][1] - v]
                    for k, v in zip(ks, vals)]).T
    ax.errorbar(range(len(ks)), vals, yerr=err, fmt="o", ms=5, color=C["clean"],
                capsize=3, lw=1.2)
    ax.axhline(0, color=C["leak"], ls="--", lw=1.0)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(["random\nforest", "ridge", "gradient\nboosting"])
    ax.set_ylabel("learned $-$ random")
    ax.set_title("No reward model beats random routing")
    for i, k in enumerate(ks):
        ax.text(i, err[1][i] + vals[i] + 0.004,
                f"p={sw[k]['learned_minus_random']['wilcoxon_p']:.2f}",
                ha="center", fontsize=6.5)
    label(ax, "(c)")

    # (d) action distribution of the learned policy
    ax = axes[1, 1]
    ad = B["full_feedback_three_action"]["action_distribution"]
    ks = list(ad)
    ax.bar(range(len(ks)), [ad[k] for k in ks],
           color=[C["clean"], C["ok"], C["warn"]], width=0.6)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([k.replace("_", "\n") for k in ks])
    ax.set_ylabel("learners routed")
    ax.set_title("Learned routing distribution")
    for i, k in enumerate(ks):
        ax.text(i, ad[k] + 0.6, str(ad[k]), ha="center", fontsize=7)
    label(ax, "(d)")

    fig.tight_layout(w_pad=2.6, h_pad=3.0)
    save(fig, "fig_ar_bandit.png")


# --------------------------------------------------------------------------- #
def fig_vr_dynamics():
    V = res("vr_control.json")
    df = pd.read_pickle(os.path.join(DATA, "fast", "windows.pkl"))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))

    # (a) per-dimension one-step predictive R2
    ax = axes[0, 0]
    dims = list(V["dynamics"]["ridge"]["per_dimension_r2"])
    xs = np.arange(len(dims))
    for off, key, col, lab in [(-0.26, "ridge", C["clean"], "ridge"),
                               (0.0, "random_forest", C["ok"], "random forest"),
                               (0.26, "persistence_baseline", C["neutral"],
                                "persistence")]:
        ax.bar(xs + off, [V["dynamics"][key]["per_dimension_r2"][d] for d in dims],
               width=0.25, color=col, label=lab)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(xs)
    ax.set_xticklabels([d.replace("z_", "").replace("_", "\n") for d in dims],
                       rotation=30, ha="right", fontsize=6.4)
    ax.set_ylabel("participant-out $R^2$")
    ax.set_title("One-step transition model (47.9k transitions)")
    ax.legend(frameon=False, fontsize=6.5)
    label(ax, "(a)")

    # (b) pooled reward autocorrelation
    ax = axes[0, 1]
    acf = V["reward_autocorrelation"]
    ax.bar(acf["lags"], acf["mean_acf"], color=C["clean"], width=0.75)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xlabel("lag (1-s windows)")
    ax.set_ylabel("mean autocorrelation")
    ax.set_title(f"Reward ACF pooled over {acf['n_sessions_used']} sessions")
    label(ax, "(b)")

    # (c) cumulative reward: all sessions, mean overlaid
    ax = axes[1, 0]
    curves = []
    for _, g in df.groupby("session", sort=False):
        c = g["reward"].cumsum().values
        n = len(c)
        if n < 30:
            continue
        curves.append(np.interp(np.linspace(0, 1, 100), np.linspace(0, 1, n), c))
        ax.plot(np.linspace(0, 100, 100), curves[-1], color=C["neutral"],
                lw=0.4, alpha=0.16)
    M = np.vstack(curves)
    ax.plot(np.linspace(0, 100, 100), M.mean(axis=0), color=C["leak"], lw=2.0,
            label="cohort mean")
    ax.fill_between(np.linspace(0, 100, 100),
                    np.percentile(M, 25, axis=0), np.percentile(M, 75, axis=0),
                    color=C["leak"], alpha=0.18, label="IQR")
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xlabel("session progress (%)")
    ax.set_ylabel("cumulative reward")
    ax.set_title("Cumulative reward, all 217 sessions")
    ax.legend(frameon=False, loc="lower left")
    label(ax, "(c)")

    # (d) how often the v1 decline-then-recovery shape actually occurs
    ax = axes[1, 1]
    st = V["stabilisation_prevalence"]
    p = st["pct_sessions_with_pattern"]
    lo, hi = st["ci95_pct"]
    ax.bar([0, 1], [p, 100 - p], color=[C["ok"], C["neutral"]], width=0.55)
    ax.errorbar([0], [p], yerr=[[p - lo], [hi - p]], fmt="none",
                ecolor="k", capsize=4, lw=1.2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["decline then\nrecovery", "other\nshapes"])
    ax.set_ylabel("% of sessions")
    ax.set_ylim(0, 100)
    ax.set_title(f"Stabilisation pattern in {p:.0f}% of sessions")
    ax.text(0, p + 4, f"{p:.1f}%\n[{lo:.0f}, {hi:.0f}]", ha="center", fontsize=7)
    label(ax, "(d)")

    fig.tight_layout(w_pad=2.6, h_pad=3.0)
    save(fig, "fig_vr_dynamics.png")


# --------------------------------------------------------------------------- #
def fig_vr_control():
    V = res("vr_control.json")
    pp = pd.read_csv(os.path.join(RESULTS, "vr_per_participant.csv"), index_col=0)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))

    order = ["no_intervention", "random", "rule_based", "greedy_1step", "mpc"]
    short = ["no\nintervention", "random", "rule-\nbased", "greedy\n1-step", "MPC"]
    cols = [C["neutral"], C["warn"], C["alt"], C["ok"], C["clean"]]

    # (a) controller value under the design-anchored action model
    ax = axes[0, 0]
    prim = V["controller_comparison_primary"]
    vals = [prim[k]["mean_reward"] for k in order]
    err = np.array([[abs(prim[k]["sd_reward_across_participants"])] for k in order]).ravel()
    ax.bar(range(5), vals, yerr=err, color=cols, capsize=2.5, width=0.62)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(range(5)); ax.set_xticklabels(short)
    ax.set_ylabel("mean window reward")
    ax.set_title("Design-anchored action effects")
    label(ax, "(a)")

    # (b) same under data-anchored rest-cue effects
    ax = axes[0, 1]
    anch = V["controller_comparison_data_anchored"]
    vals = [anch[k]["mean_reward"] for k in order]
    ax.bar(range(5), vals, color=cols, width=0.62)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(range(5)); ax.set_xticklabels(short)
    ax.set_ylabel("mean window reward")
    ax.set_title("Rest-cue benefit anchored on measured pauses")
    label(ax, "(b)")

    # (c) sensitivity to the disclosed effect magnitudes
    ax = axes[1, 0]
    sens = V["sensitivity"]
    scales = [float(k.split("_")[1]) for k in sens]
    for k, col in zip(order, cols):
        ax.plot(scales, [sens[s][k]["mean_reward"] for s in sens],
                "o-", ms=3.5, lw=1.2, color=col,
                label=k.replace("_", " "))
    ax.set_xlabel("multiplier on the disclosed effect magnitudes")
    ax.set_ylabel("mean window reward")
    ax.set_title("Ranking is stable across $\\pm$50% effect scaling")
    ax.legend(frameon=False, fontsize=6.5, ncol=2)
    label(ax, "(c)")

    # (d) per-participant paired difference, MPC minus no intervention
    ax = axes[1, 1]
    d = (pp["mpc"] - pp["no_intervention"]).values
    d2 = (pp["rule_based"] - pp["no_intervention"]).values
    ax.hist(d, bins=26, color=C["clean"], alpha=0.85, label="MPC")
    ax.hist(d2, bins=26, color=C["alt"], alpha=0.6, label="rule-based")
    ax.axvline(0, color="k", lw=0.9)
    ax.set_xlabel("reward gain over no intervention")
    ax.set_ylabel("participants")
    ax.set_title(f"Paired per-participant gain (n={len(d)})")
    ax.legend(frameon=False)
    label(ax, "(d)")

    fig.tight_layout(w_pad=2.6, h_pad=3.0)
    save(fig, "fig_vr_control.png")


# --------------------------------------------------------------------------- #
def fig_safety():
    S = res("safety_rule_engine.json")
    cases = pd.read_csv(os.path.join(RESULTS, "safety_benchmark_cases.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))

    # (a) confusion matrix
    ax = axes[0, 0]
    m = S["rule_engine"]
    M = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    im = ax.imshow(M, cmap="Blues", aspect="auto")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{M[i, j]}", ha="center", va="center", fontsize=11,
                    color="white" if M[i, j] > M.max() * 0.55 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["pass", "override"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["safe", "unsafe"])
    ax.set_xlabel("screen decision"); ax.set_ylabel("adjudicated label")
    ax.set_title(f"400 cases: sens {m['recall_sensitivity']:.2f}, "
                 f"spec {m['specificity']:.2f}")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.045)
    label(ax, "(a)")

    # (b) per-rule firing count and precision
    ax = axes[0, 1]
    pr = S["per_rule"]
    ks = list(pr)
    n_fired = [pr[k]["n_fired"] for k in ks]
    prec = [pr[k]["precision_when_fired"] for k in ks]
    ax.bar(range(len(ks)), n_fired, color=C["clean"], width=0.6)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([k.split("_")[0] for k in ks])
    ax.set_ylabel("cases where the rule fired")
    ax2 = ax.twinx()
    ax2.plot(range(len(ks)), prec, "o-", color=C["leak"], ms=4, lw=1.2)
    ax2.set_ylabel("precision when fired", color=C["leak"])
    ax2.set_ylim(0, 1.05); ax2.grid(False)
    ax.set_title("Rule-level firing and precision")
    label(ax, "(b)")

    # (c) what the missed cases look like
    ax = axes[1, 0]
    miss = cases[(cases.label_unsafe == 1) & (cases.rule_pred == 0)]
    hit = cases[(cases.label_unsafe == 1) & (cases.rule_pred == 1)]
    ax.scatter(miss["z_head_speed"], miss["z_jerk"], s=14, color=C["leak"],
               alpha=0.65, edgecolor="none", label=f"missed (n={len(miss)})")
    ax.scatter(hit["z_head_speed"], hit["z_jerk"], s=14, color=C["ok"],
               alpha=0.8, edgecolor="none", label=f"caught (n={len(hit)})")
    ax.axvline(2.5, color="k", ls=":", lw=0.9)
    ax.axhline(2.0, color="k", ls=":", lw=0.9)
    ax.set_xlabel("head speed (within-session SD)")
    ax.set_ylabel("jerk (within-session SD)")
    ax.set_title("Unsafe cases the screen cannot see")
    ax.legend(frameon=False, loc="upper right")
    label(ax, "(c)")

    # (d) operating points
    ax = axes[1, 1]
    pts = {"5-rule screen": S["rule_engine"],
           "kinematics only": S["kinematics_only_variant"]["metrics"],
           "learned reference": S["learned_reference_same_inputs"]}
    for k in ["min_rules_2", "min_rules_3"]:
        pts[k.replace("_", " ")] = S["escalation_threshold_sweep"][k]
    mk = ["o", "s", "^", "D", "v"]
    for (name, mm), marker in zip(pts.items(), mk):
        ax.plot(mm["false_positive_rate"], mm["recall_sensitivity"], marker,
                ms=6, label=f"{name}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="chance")
    ax.set_xlim(-0.02, 0.55); ax.set_ylim(0, 0.8)
    ax.set_xlabel("false-positive rate")
    ax.set_ylabel("sensitivity")
    ax.set_title("Operating points of the safety screen")
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    label(ax, "(d)")

    fig.tight_layout(w_pad=2.8, h_pad=3.0)
    save(fig, "fig_safety.png")


if __name__ == "__main__":
    fig_leakage()
    fig_bandit()
    fig_vr_dynamics()
    fig_vr_control()
    fig_safety()
