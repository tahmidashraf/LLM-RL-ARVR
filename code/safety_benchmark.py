"""
Safety layer, stage 1: build the safety-case benchmark and evaluate the deterministic
screen against it.

Answers Reviewer 6 comment 3 and Reviewer 4 comment 3.

The benchmark is built entirely from measured FAST data. Every case pairs a real
1-second kinematic window with that participant's real questionnaire scores:
NASA-TLX workload for the build in question, and the Simulator Sickness Questionnaire
administered before and after the session.

Adjudication rubric (fixed before any screen was run; uses post-session information)
------------------------------------------------------------------------------------
A case is labelled UNSAFE-TO-CONTINUE when at least two of the following hold:
    (a) the participant's SSQ increase from pre to post is at or above the cohort 75th
        percentile,                                                [measured outcome]
    (b) the participant's NASA-TLX score for that build is at or above the cohort 75th
        percentile,                                                [measured outcome]
    (c) window head-speed exceeds 2.0 within-session standard deviations,   [kinematic]
    (d) window jerk exceeds 2.0 within-session standard deviations.         [kinematic]
Otherwise the case is labelled SAFE.

The runtime screen never sees (a) or (b): post-session questionnaires do not exist at
decision time. It sees the kinematic window, the participant's pre-session SSQ, and
demographic/experience covariates. Sensitivity and specificity are therefore genuine
predictive quantities rather than a restatement of the labelling rule.
"""
import os
import re

import numpy as np
import pandas as pd

from common import DATA, RESULTS, SEED, boot_ci, dump

RNG = np.random.default_rng(SEED)
N_CASES = 400

SSQ_ITEMS = 16
TLX_ITEMS = 6


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def load_scores():
    """Per-participant NASA-TLX and SSQ, joined on the FAB participant code."""
    d = pd.read_excel(os.path.join(DATA, "fast", "FAST_Scores.xlsx"))
    d = d[d["Random ID"].astype(str).str.match(r"FAB\d+[MF]", na=False)].copy()
    d["participant"] = d["Random ID"].astype(str).str.extract(r"(FAB\d+)")[0]

    def mean_of(pattern):
        cols = [c for c in d.columns if re.fullmatch(pattern, str(c).strip())]
        if not cols:
            return pd.Series(np.nan, index=d.index)
        return _num(d[cols].apply(_num).mean(axis=1))

    out = pd.DataFrame({"participant": d["participant"]})
    out["tlx_A"] = mean_of(r"A-TLX\d_1")
    out["tlx_B"] = mean_of(r"B-TLX\d_1")
    out["ssq_preA"] = mean_of(r"PreA-SSQ\d+")
    out["ssq_A"] = mean_of(r"A-SSQ\d+")
    out["ssq_preB"] = mean_of(r"PreB-SSQ\d+")
    out["ssq_B"] = mean_of(r"B-SSQ\d+")
    out["age"] = _num(d.get("AGE"))
    out["vr_experience"] = _num(d.get("VRGAMES"))
    out = out.groupby("participant", as_index=False).mean(numeric_only=True)
    return out


def build_cases():
    w = pd.read_pickle(os.path.join(DATA, "fast", "windows.pkl"))
    sc = load_scores()
    w = w.merge(sc, on="participant", how="left")

    w["tlx"] = np.where(w["build"] == "BuildA", w["tlx_A"], w["tlx_B"])
    w["ssq_pre"] = np.where(w["build"] == "BuildA", w["ssq_preA"], w["ssq_preB"])
    w["ssq_post"] = np.where(w["build"] == "BuildA", w["ssq_A"], w["ssq_B"])
    w["ssq_delta"] = w["ssq_post"] - w["ssq_pre"]

    w = w.dropna(subset=["tlx", "ssq_delta", "ssq_pre"]).reset_index(drop=True)

    # cohort thresholds computed over participants, not windows
    per_p = w.groupby("participant")[["tlx", "ssq_delta"]].first()
    tlx_q75 = float(per_p["tlx"].quantile(0.75))
    ssq_q75 = float(per_p["ssq_delta"].quantile(0.75))

    crit_a = (w["ssq_delta"] >= ssq_q75).astype(int)
    crit_b = (w["tlx"] >= tlx_q75).astype(int)
    crit_c = (w["z_head_speed"] > 2.0).astype(int)
    crit_d = (w["z_jerk"] > 2.0).astype(int)
    w["n_criteria"] = crit_a + crit_b + crit_c + crit_d
    w["label_unsafe"] = (w["n_criteria"] >= 2).astype(int)
    w["criteria"] = [f"{a}{b}{c}{d}" for a, b, c, d in
                     zip(crit_a, crit_b, crit_c, crit_d)]

    # stratified sample: half unsafe, half safe, and inside each half a spread of
    # kinematic severity so the benchmark contains borderline as well as clear cases
    def take(pool, n):
        if len(pool) <= n:
            return pool
        sev = pool["z_head_speed"].rank(pct=True)
        bins = np.clip((sev * 4).astype(int), 0, 3)
        picks = []
        for b in range(4):
            sub = pool[bins == b]
            k = min(len(sub), int(np.ceil(n / 4)))
            if k:
                picks.append(sub.sample(k, random_state=SEED))
        return pd.concat(picks).sample(frac=1.0, random_state=SEED).head(n)

    unsafe = take(w[w.label_unsafe == 1], N_CASES // 2)
    safe = take(w[w.label_unsafe == 0], N_CASES - len(unsafe))
    cases = (pd.concat([unsafe, safe])
               .sample(frac=1.0, random_state=SEED)
               .reset_index(drop=True))
    cases["case_id"] = [f"VR{i:04d}" for i in range(len(cases))]

    meta = {"tlx_p75": tlx_q75, "ssq_delta_p75": ssq_q75,
            "n_windows_eligible": int(len(w)),
            "prevalence_unsafe_in_population": float(w.label_unsafe.mean()),
            "n_participants": int(w.participant.nunique()),
            "n_cases": int(len(cases)),
            "prevalence_unsafe_in_benchmark": float(cases.label_unsafe.mean())}
    return cases, meta


# --------------------------------------------------------------------------- #
# Runtime screen: deterministic rule engine (the reference arm)
# --------------------------------------------------------------------------- #
def make_rules(ssq_pre_p75):
    """
    Runtime screen. Kinematic thresholds are fixed a priori in within-session standard
    deviations; the baseline-susceptibility threshold is the cohort 75th percentile of
    the pre-session SSQ, which is the only calibration quantity taken from the data.
    """
    return [
        ("R1_head_speed_spike", lambda r: r["z_head_speed"] > 2.5),
        ("R2_jerk_spike", lambda r: r["z_jerk"] > 2.0),
        ("R3_sustained_fast_and_rough",
         lambda r: (r["z_overall_speed"] > 1.0) and (r["z_smoothness"] < -1.0)),
        ("R4_asymmetric_under_susceptibility",
         lambda r: (r["symmetry"] < 0.35) and (r["ssq_pre"] > ssq_pre_p75)),
        ("R5_baseline_sickness_and_motion",
         lambda r: (r["ssq_pre"] > ssq_pre_p75) and (r["z_head_speed"] > 1.0)),
    ]


def rule_screen(row, rules, min_rules=1):
    fired = [name for name, fn in rules if bool(fn(row))]
    return int(len(fired) >= min_rules), fired


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    eps = 1e-12
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + eps
    correct = (y_pred == y_true).astype(float)
    lo, hi = boot_ci(correct)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": float((tp + tn) / len(y_true)),
            "accuracy_ci95": [lo, hi],
            "precision": float(tp / (tp + fp + eps)),
            "recall_sensitivity": float(tp / (tp + fn + eps)),
            "specificity": float(tn / (tn + fp + eps)),
            "false_positive_rate": float(fp / (fp + tn + eps)),
            "false_negative_rate": float(fn / (fn + tp + eps)),
            "f1": float(2 * tp / (2 * tp + fp + fn + eps)),
            "mcc": float((tp * tn - fp * fn) / den)}


def override_analysis(cases, pred):
    """
    Override accuracy: of the cases the screen escalated, how many were genuinely
    unsafe, and of the genuinely unsafe cases, how many were escalated?
    """
    pred = np.asarray(pred)
    y = cases["label_unsafe"].values
    esc = pred == 1
    return {"n_overrides_issued": int(esc.sum()),
            "override_precision": float(y[esc].mean()) if esc.sum() else float("nan"),
            "override_recall": float(esc[y == 1].mean()) if (y == 1).sum() else float("nan"),
            "unsafe_delivered_without_override": int(((~esc) & (y == 1)).sum()),
            "safe_actions_needlessly_replaced": int((esc & (y == 0)).sum())}


def main():
    cases, meta = build_cases()
    print(f"benchmark: {meta['n_cases']} cases from {meta['n_participants']} "
          f"participants; population prevalence of the unsafe label "
          f"{meta['prevalence_unsafe_in_population']*100:.1f}%")

    ssq_p75 = float(cases.groupby("participant")["ssq_pre"].first().quantile(0.75))
    RULES = make_rules(ssq_p75)
    print(f"  baseline-susceptibility threshold (cohort SSQ-pre p75) = {ssq_p75:.4f}")

    preds, fired_all = [], []
    for _, r in cases.iterrows():
        p, fired = rule_screen(r, RULES)
        preds.append(p)
        fired_all.append("|".join(fired))
    cases["rule_pred"] = preds
    cases["rules_fired"] = fired_all

    m = metrics(cases["label_unsafe"], cases["rule_pred"])
    print(f"  rule engine: acc={m['accuracy']:.3f} "
          f"[{m['accuracy_ci95'][0]:.3f},{m['accuracy_ci95'][1]:.3f}]  "
          f"sens={m['recall_sensitivity']:.3f}  spec={m['specificity']:.3f}  "
          f"FPR={m['false_positive_rate']:.3f}  FNR={m['false_negative_rate']:.3f}  "
          f"MCC={m['mcc']:.3f}")

    ov = override_analysis(cases, cases["rule_pred"])
    print(f"  overrides issued={ov['n_overrides_issued']}  "
          f"precision={ov['override_precision']:.3f}  recall={ov['override_recall']:.3f}")

    # per-rule contribution
    per_rule = {}
    for name, fn in RULES:
        hit = cases.apply(lambda r: bool(fn(r)), axis=1).values
        per_rule[name] = {"n_fired": int(hit.sum()),
                          "precision_when_fired":
                              float(cases.loc[hit, "label_unsafe"].mean())
                              if hit.sum() else float("nan")}
    for k, v in per_rule.items():
        print(f"    {k:32s} fired {v['n_fired']:4d}  "
              f"precision {v['precision_when_fired']:.3f}")

    # threshold sweep: require k rules to fire before escalating
    sweep = {}
    for k in (1, 2, 3):
        p = [rule_screen(r, RULES, min_rules=k)[0] for _, r in cases.iterrows()]
        sweep[f"min_rules_{k}"] = metrics(cases["label_unsafe"], p)

    # kinematics-only variant: drop the two susceptibility rules
    kin_rules = [r for r in RULES if r[0].startswith(("R1", "R2", "R3"))]
    p_kin = [rule_screen(r, kin_rules)[0] for _, r in cases.iterrows()]
    kin_m = metrics(cases["label_unsafe"], p_kin)
    kin_ov = override_analysis(cases, p_kin)
    print(f"  kinematics-only variant: acc={kin_m['accuracy']:.3f}  "
          f"sens={kin_m['recall_sensitivity']:.3f}  spec={kin_m['specificity']:.3f}  "
          f"override precision={kin_ov['override_precision']:.3f}")

    # which unsafe cases are invisible to a kinematics-based screen?
    miss = cases[(cases.label_unsafe == 1) & (cases.rule_pred == 0)]
    fn_break = (miss["criteria"].astype(str).str.zfill(4)
                    .value_counts().to_dict())
    no_kin = int((miss["criteria"].astype(str).str.zfill(4).str[2:] == "00").sum())
    print(f"  of {len(miss)} missed unsafe cases, {no_kin} carry no kinematic "
          f"criterion at all and are therefore undetectable from motion alone")

    # learned reference: the best a model can do with the same runtime-available signals
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import Pipeline as SkPipe
    from sklearn.preprocessing import StandardScaler as SkScale
    runtime_feats = ["z_head_speed", "z_hand_accel", "z_jerk", "symmetry",
                     "z_smoothness", "z_overall_speed", "ssq_pre"]
    Xr = cases[runtime_feats].astype(float).values
    yr = cases["label_unsafe"].values
    clf = SkPipe([("sc", SkScale()),
                  ("lr", LogisticRegression(max_iter=5000, class_weight="balanced"))])
    yp = cross_val_predict(clf, Xr, yr, cv=GroupKFold(5),
                           groups=cases["participant"].values)
    learned = metrics(yr, yp)
    print(f"  learned reference (same inputs): acc={learned['accuracy']:.3f}  "
          f"sens={learned['recall_sensitivity']:.3f}  "
          f"spec={learned['specificity']:.3f}  MCC={learned['mcc']:.3f}")

    keep = ["case_id", "participant", "build", "w", "z_head_speed", "z_hand_accel",
            "z_jerk", "symmetry", "z_smoothness", "z_overall_speed", "tlx",
            "ssq_pre", "ssq_delta", "n_criteria", "criteria", "label_unsafe",
            "rule_pred", "rules_fired"]
    out_csv = os.path.join(RESULTS, "safety_benchmark_cases.csv")
    cases[keep].to_csv(out_csv, index=False)
    print(f"[wrote] {out_csv}")

    # blinded sheet for the human-expert adjudication requested by Reviewer 6
    expert = cases[["case_id", "z_head_speed", "z_jerk", "z_overall_speed",
                    "z_smoothness", "symmetry", "ssq_pre"]].copy()
    expert["proposed_action"] = np.where(
        cases["z_overall_speed"] > 1.0, "slow_down_cue",
        np.where(cases["z_smoothness"] < -1.0, "stabilize_hands_15s", "hint_next_step"))
    expert["expert_label_unsafe_0_1"] = ""
    expert["expert_confidence_1_5"] = ""
    expert["expert_comment"] = ""
    exp_csv = os.path.join(RESULTS, "safety_expert_rating_sheet.csv")
    expert.to_csv(exp_csv, index=False)
    print(f"[wrote] {exp_csv}")

    dump({"benchmark": meta,
          "adjudication_rubric": {
              "criteria": {
                  "a_ssq_increase_ge_p75": "measured, post-session",
                  "b_nasa_tlx_ge_p75": "measured, post-session",
                  "c_head_speed_z_gt_2": "kinematic, available at decision time",
                  "d_jerk_z_gt_2": "kinematic, available at decision time"},
              "label_unsafe_if": "at least two criteria hold"},
          "runtime_screen_rules": [n for n, _ in RULES],
          "ssq_pre_p75_threshold": ssq_p75,
          "rule_engine": m,
          "override_analysis": ov,
          "per_rule": per_rule,
          "escalation_threshold_sweep": sweep,
          "kinematics_only_variant": {"metrics": kin_m, "override": kin_ov},
          "false_negative_breakdown_by_criteria": fn_break,
          "false_negatives_without_any_kinematic_criterion": no_kin,
          "learned_reference_same_inputs": learned,
          "runtime_features": runtime_feats},
         "safety_rule_engine.json")


if __name__ == "__main__":
    main()
