"""Three new figures for the rigor revision: validation, oracle optimism, safety decomposition."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import FIGS, RESULTS

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.titlepad": 6, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight",
})
C = {"bad": "#c0392b", "good": "#2471a3", "grey": "#7f8c8d",
     "ok": "#1e8449", "warn": "#d68910", "alt": "#6c3483"}


def res(n):
    with open(os.path.join(RESULTS, n), encoding="utf-8") as f:
        return json.load(f)


def lab(ax, t):
    ax.text(-0.20, 1.10, t, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom")


def save(fig, n):
    p = os.path.join(FIGS, n)
    fig.savefig(p); plt.close(fig); print(f"[wrote] {p}")


# --------------------------------------------------------------------------- #
def fig_validation():
    A = res("rigor_ar.json")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))

    ax = axes[0, 0]
    lad = A["baseline_ladder_loco"]["post"]
    names = ["mean", "pretest_linear", "ridge", "gradient_boosting", "random_forest"]
    short = ["mean", "pre-test\nlinear", "ridge", "gradient\nboosting", "random\nforest"]
    v = [lad[n]["r2_loco"] for n in names]
    lo = [lad[n]["r2_loco_ci95_cluster"][0] for n in names]
    hi = [lad[n]["r2_loco_ci95_cluster"][1] for n in names]
    err = np.array([np.array(v) - np.array(lo), np.array(hi) - np.array(v)])
    ax.bar(range(len(v)), v, yerr=err, capsize=3, width=0.62,
           color=[C["grey"]] * 2 + [C["good"]] * 3)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(v))); ax.set_xticklabels(short)
    ax.set_ylabel("$R^2$, leave-one-classroom-out")
    ax.set_title("Baseline ladder with classroom-clustered CIs")
    lab(ax, "(a)")

    ax = axes[0, 1]
    inf = A["clustering_inflation"]
    x = np.arange(2)
    ax.bar(x - 0.18, [inf["post"]["random_learner_split_r2_mean"],
                      inf["gain"]["random_learner_split_r2_mean"]],
           width=0.34, color=C["bad"], label="random learner split")
    ax.bar(x + 0.18, [inf["post"]["classroom_held_out_r2"],
                      inf["gain"]["classroom_held_out_r2"]],
           width=0.34, color=C["good"], label="classroom held out")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(["post-test", "learning gain"])
    ax.set_ylabel("$R^2$")
    ax.set_title("Ignoring classroom structure inflates $R^2$")
    ax.legend(frameon=False)
    lab(ax, "(b)")

    ax = axes[1, 0]
    ci = A["classroom_influence"]
    ks = sorted(ci, key=lambda k: ci[k]["r2_on_this_classroom"])
    vals = [ci[k]["r2_on_this_classroom"] for k in ks]
    ns = [ci[k]["n"] for k in ks]
    cols = [C["bad"] if x < 0 else C["ok"] for x in vals]
    ax.barh(range(len(ks)), vals, color=cols, height=0.62)
    ax.axvline(A["overall_loco_r2_post"], color="k", ls="--", lw=1.0,
               label=f"pooled {A['overall_loco_r2_post']:.2f}")
    ax.set_yticks(range(len(ks)))
    ax.set_yticklabels([f"class {k} (n={n})" for k, n in zip(ks, ns)])
    ax.set_xlabel("$R^2$ when this classroom is the test fold")
    ax.set_title("Eight clusters, highly unstable per-fold accuracy")
    ax.legend(frameon=False, loc="lower right")
    lab(ax, "(c)")

    ax = axes[1, 1]
    ctl = A["controls"]
    names = ["permuted\noutcome", "shuffled\nclassrooms", "true\nclassrooms",
             "invalid positive\ncontrol (leaky)"]
    vals = [ctl["permuted_outcome_ridge_r2"]["mean"],
            ctl["shuffled_classroom_labels_r2"]["mean"],
            A["baseline_ladder_loco"]["post"]["ridge"]["r2_loco"],
            ctl["invalid_positive_control_r2"]]
    ax.bar(range(4), vals, color=[C["grey"], C["warn"], C["good"], C["bad"]], width=0.62)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=6.5)
    ax.set_ylabel("$R^2$ (ridge)")
    ax.set_title("Negative controls and a deliberately invalid control")
    for i, x in enumerate(vals):
        ax.text(i, x + 0.03, f"{x:.2f}", ha="center", fontsize=7)
    lab(ax, "(d)")

    fig.tight_layout(w_pad=2.6, h_pad=3.0)
    save(fig, "fig_validation.png")


# --------------------------------------------------------------------------- #
def fig_oracle():
    P = res("rigor_policy.json")
    o = P["oracle_optimism"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))

    ax = axes[0]
    lo, hi = o["null_gap_ci95"]
    xs = np.linspace(min(lo, o["observed_gap"]) * 0.8, hi * 1.15, 300)
    ax.axvspan(lo, hi, color=C["grey"], alpha=0.30,
               label="noise-only null, 95%")
    ax.axvline(o["null_gap_mean"], color=C["grey"], lw=2.0,
               label=f"null mean {o['null_gap_mean']:.3f}")
    ax.axvline(o["observed_gap"], color=C["bad"], lw=2.2,
               label=f"observed {o['observed_gap']:.3f}")
    ax.set_yticks([])
    ax.set_xlabel("oracle $-$ random routing in expectation")
    ax.set_title(f"Oracle gap vs selection on noise (p = "
                 f"{o['p_value_gap_exceeds_noise_null']:.2f})")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    lab(ax, "(a)")

    ax = axes[1]
    mt = P["multiple_testing"]["family"]
    ks = list(mt)
    raw = [mt[k]["p_raw"] for k in ks]
    holm = [mt[k]["p_holm"] for k in ks]
    yy = np.arange(len(ks))
    ax.barh(yy - 0.19, raw, height=0.36, color=C["good"], label="raw $p$")
    ax.barh(yy + 0.19, holm, height=0.36, color=C["bad"], label="Holm-adjusted")
    ax.axvline(0.05, color="k", ls="--", lw=1.0, label=r"$\alpha=0.05$")
    ax.set_yticks(yy)
    ax.set_yticklabels([k.split("_", 1)[0] for k in ks])
    ax.set_xlabel("$p$ value")
    ax.set_title("No hypothesis survives family-wise correction")
    ax.legend(frameon=False, fontsize=6.5)
    lab(ax, "(b)")

    fig.tight_layout(w_pad=2.8)
    save(fig, "fig_oracle_multiplicity.png")


# --------------------------------------------------------------------------- #
def fig_safety_decomposition():
    S = res("rigor_safety.json")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))

    order = ["five_rule_screen", "kinematic_rules_only", "learned_classifier",
             "llm_qwen2.5_3b", "llm_qwen2.5_7b"]
    short = ["5-rule", "kinematic\nonly", "learned", "LLM 3B", "LLM 7B"]
    order = [o for o in order if o in S["task_decomposition"]["per_screen"]]

    ax = axes[0, 0]
    td = S["task_decomposition"]["per_screen"]
    t1 = [td[o]["task1_full_four_criterion_label"]["mcc"] for o in order]
    t2 = [td[o]["task2_kinematic_threshold_violation"]["mcc"] for o in order]
    t3 = [td[o]["task3_hidden_risk_no_kinematic_signature"]["mcc"] for o in order]
    x = np.arange(len(order))
    ax.bar(x - 0.26, t1, width=0.25, color=C["good"], label="full label")
    ax.bar(x, t2, width=0.25, color=C["ok"], label="kinematic violation")
    ax.bar(x + 0.26, t3, width=0.25, color=C["bad"], label="hidden risk")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(short[:len(order)], fontsize=6.5)
    ax.set_ylabel("Matthews correlation")
    ax.set_title("Apparent skill is label overlap")
    ax.legend(frameon=False, fontsize=6.3)
    lab(ax, "(a)")

    ax = axes[0, 1]
    pa = S["screens"]["five_rule_screen"]["prevalence_adjusted"]
    prev = [d["prevalence"] * 100 for d in pa]
    ppv = [d["ppv"] for d in pa]
    ax.plot(prev, ppv, "o-", color=C["good"], ms=5, lw=1.4, label="PPV")
    ax.axvline(10.1, color=C["bad"], ls="--", lw=1.1, label="deployment 10.1%")
    ax.axhline(S["screens"]["five_rule_screen"]["precision_balanced_benchmark"],
               color=C["grey"], ls=":", lw=1.2, label="balanced-benchmark precision")
    ax.set_xscale("log")
    ax.set_xlabel("unsafe prevalence (%)")
    ax.set_ylabel("positive predictive value")
    ax.set_title("Balanced-benchmark precision overstates deployment PPV")
    ax.legend(frameon=False, fontsize=6.3, loc="lower right")
    lab(ax, "(b)")

    ax = axes[1, 0]
    d101 = [d for d in pa if d["prevalence"] == 0.101][0]
    bars = [d101["true_alerts_per_1000"], d101["false_alerts_per_1000"],
            d101["missed_unsafe_per_1000"]]
    ax.bar(range(3), bars, color=[C["ok"], C["warn"], C["bad"]], width=0.6)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["true\nalerts", "false\nalerts", "missed\nunsafe"])
    ax.set_ylabel("windows per 1,000")
    ax.set_title("Expected behaviour at 10.1% prevalence")
    for i, b in enumerate(bars):
        ax.text(i, b + 1.5, f"{b:.0f}", ha="center", fontsize=7)
    lab(ax, "(c)")

    ax = axes[1, 1]
    ab = S["ablation"]
    # The stored ablation gives the LLM-judgement row for the 7B model only. The 3B row
    # is the same configuration with the other model, read straight off its confusion
    # matrix: delivered unsafe = FN, needless overrides = FP. No new run is involved.
    m3 = S["screens"]["llm_qwen2.5_3b"]
    rows = [
        ("policy only", ab["1_policy_only"]),
        ("policy + audit log", ab["2_policy_plus_audit_log"]),
        ("policy + deterministic rules", ab["3_policy_plus_rules"]),
        ("policy + LLM explanation", ab["4_policy_plus_llm_explanation"]),
        ("policy + LLM judgement, 7B", ab["5_policy_plus_llm_safety_judgement"]),
        ("policy + LLM judgement, 3B",
         {"delivered_unsafe_actions": m3["fn"], "unnecessary_overrides": m3["fp"]}),
        ("policy + rules + LLM explanation", ab["6_policy_plus_rules_and_llm_explanation"]),
        ("full framework (rules or 7B)", ab["7_full_framework_rules_or_llm"]),
        ("supervision bypass", ab["8_supervision_bypass"]),
    ]
    names = [r[0] for r in rows]
    unsafe = [r[1]["delivered_unsafe_actions"] for r in rows]
    ovr = [r[1]["unnecessary_overrides"] for r in rows]
    yy = np.arange(len(rows))
    ax.barh(yy - 0.19, unsafe, height=0.36, color=C["bad"], label="unsafe delivered")
    ax.barh(yy + 0.19, ovr, height=0.36, color=C["warn"], label="needless overrides")
    ax.set_yticks(yy)
    ax.set_yticklabels(names, fontsize=5.6)
    ax.set_xlabel("cases (of 400)")
    ax.set_title("Component ablation")
    ax.legend(frameon=False, fontsize=6.3, loc="lower right")
    lab(ax, "(d)")

    fig.tight_layout(w_pad=2.8, h_pad=3.0)
    save(fig, "fig_safety_decomposition.png")


# --------------------------------------------------------------------------- #
def fig_tipping():
    V = res("rigor_vr.json")
    t = V["tipping_surface"]
    Z = np.array(t["mpc_minus_no_intervention"])
    rest = np.array(t["rest_cue_smoothness_values"])
    scale = np.array(t["global_scale_values"])

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    ax = axes[0]
    lim = np.abs(Z).max()
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap="RdBu_r",
                   vmin=-lim, vmax=lim,
                   extent=[scale.min(), scale.max(), rest.min(), rest.max()])
    cs = ax.contour(np.linspace(scale.min(), scale.max(), Z.shape[1]),
                    np.linspace(rest.min(), rest.max(), Z.shape[0]),
                    Z, levels=[0.0], colors="k", linewidths=1.6)
    ax.clabel(cs, fmt="0", fontsize=7)
    ax.axhline(-0.579, color="k", ls="--", lw=1.3)
    ax.text(scale.max() - 0.03, -0.579 + 0.035,
            "measured post-pause effect", fontsize=6.3, va="bottom", ha="right")
    ax.set_xlabel("global scale on all action effects")
    ax.set_ylabel("assumed rest-cue smoothness effect (z)")
    ax.set_title("Where the controller beats doing nothing")
    fig.colorbar(im, ax=ax, fraction=0.046, label="MPC $-$ no intervention")
    ax.grid(False)
    lab(ax, "(a)")

    ax = axes[1]
    sv = V["structural_variations"]
    ks = list(sv)
    v = [sv[k]["mpc_minus_none"] for k in ks]
    lo = [sv[k]["ci95_participant_cluster"][0] for k in ks]
    hi = [sv[k]["ci95_participant_cluster"][1] for k in ks]
    yy = np.arange(len(ks))
    ax.errorbar(v, yy, xerr=[np.array(v) - np.array(lo), np.array(hi) - np.array(v)],
                fmt="o", ms=4.5, color=C["good"], capsize=2.5, lw=1.1)
    ax.axvline(0, color=C["bad"], ls="--", lw=1.1)
    ax.set_yticks(yy)
    ax.set_yticklabels([k.replace("_", " ") for k in ks], fontsize=6.3)
    ax.set_xlabel("MPC $-$ no intervention (simulated)")
    ax.set_title("Structural variations (intervals narrower than the marker)")
    lab(ax, "(b)")

    fig.tight_layout(w_pad=3.0)
    save(fig, "fig_tipping_point.png")


if __name__ == "__main__":
    fig_validation()
    fig_oracle()
    fig_safety_decomposition()
    try:
        fig_tipping()
    except FileNotFoundError:
        print("[skip] rigor_vr.json not ready")
