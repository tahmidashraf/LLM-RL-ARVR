"""
Safety layer: cluster-correct inference, prevalence-adjusted deployment estimates,
decomposition of the label into what the screen can and cannot see, and a full
component ablation.

Three things this script fixes about the earlier evaluation:

  1. The 400 benchmark cases come from 104 participants, so windows are not independent.
     Every interval is now resampled over whole participants.
  2. The benchmark is balanced at 50% while the eligible-window prevalence is 10.1%.
     Precision on a balanced benchmark is not deployment precision, so positive and
     negative predictive value are recomputed at realistic prevalence and expressed as
     alerts per 1,000 windows.
  3. Two of the four adjudication criteria (head speed, jerk) are also runtime inputs.
     Performance is therefore reported separately for the full label, for the kinematic
     component alone, and for the hidden workload/sickness risk that carries no kinematic
     signature at all. Only the third is a genuine prediction problem.
"""
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import RESULTS, SEED, dump
from safety_benchmark import make_rules, rule_screen

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(SEED)
N_BOOT = 5000
PREVALENCES = [0.01, 0.05, 0.101, 0.20, 0.50]


# --------------------------------------------------------------------------- #
def confusion(y, p):
    y, p = np.asarray(y, int), np.asarray(p, int)
    return (int(((p == 1) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum()),
            int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum()))


def metrics(y, p):
    tp, tn, fp, fn = confusion(y, p)
    e = 1e-12
    sens = tp / (tp + fn + e)
    spec = tn / (tn + fp + e)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + e
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": float((tp + tn) / max(len(y), 1)),
            "sensitivity": float(sens), "specificity": float(spec),
            "balanced_accuracy": float((sens + spec) / 2),
            "precision_balanced_benchmark": float(tp / (tp + fp + e)),
            "npv_balanced_benchmark": float(tn / (tn + fn + e)),
            "fpr": float(fp / (fp + tn + e)), "fnr": float(fn / (fn + tp + e)),
            "mcc": float((tp * tn - fp * fn) / den)}


def cluster_bootstrap(y, p, groups, n=N_BOOT):
    """Resample whole participants; report intervals for every rate."""
    y, p = np.asarray(y, int), np.asarray(p, int)
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    keys = ["sensitivity", "specificity", "balanced_accuracy", "mcc",
            "precision_balanced_benchmark", "fpr", "fnr", "accuracy"]
    acc = {k: [] for k in keys}
    for _ in range(n):
        pick = RNG.choice(uniq, len(uniq), replace=True)
        sel = np.concatenate([idx[g] for g in pick])
        m = metrics(y[sel], p[sel])
        for k in keys:
            acc[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in acc.items()}


def prevalence_adjust(sens, spec, prev):
    """PPV/NPV and alert counts implied by sensitivity, specificity and prevalence."""
    tp = sens * prev
    fn = (1 - sens) * prev
    tn = spec * (1 - prev)
    fp = (1 - spec) * (1 - prev)
    e = 1e-12
    return {"prevalence": prev,
            "ppv": float(tp / (tp + fp + e)), "npv": float(tn / (tn + fn + e)),
            "true_alerts_per_1000": float(1000 * tp),
            "false_alerts_per_1000": float(1000 * fp),
            "missed_unsafe_per_1000": float(1000 * fn),
            "alerts_per_1000": float(1000 * (tp + fp))}


def net_benefit(sens, spec, prev, thresholds):
    """Decision-curve net benefit against treat-all and treat-none."""
    out = []
    for pt in thresholds:
        w = pt / (1 - pt)
        nb = sens * prev - (1 - spec) * (1 - prev) * w
        nb_all = prev - (1 - prev) * w
        out.append({"threshold": float(pt), "net_benefit_screen": float(nb),
                    "net_benefit_treat_all": float(nb_all),
                    "net_benefit_treat_none": 0.0})
    return out


# --------------------------------------------------------------------------- #
def load_llm(tag):
    p = os.path.join(RESULTS, f"llm_safety_transcripts_{tag}.jsonl")
    if not os.path.exists(p):
        return None
    best = {}
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("label") is not None:
            best.setdefault(r["case_id"], []).append(r["label"])
    return {k: int(np.mean(v) >= 0.5) for k, v in best.items()}


def main():
    cases = pd.read_csv(os.path.join(RESULTS, "safety_benchmark_cases.csv"))
    rule_json = json.load(open(os.path.join(RESULTS, "safety_rule_engine.json"),
                               encoding="utf-8"))
    ssq_p75 = rule_json["ssq_pre_p75_threshold"]
    RULES = make_rules(ssq_p75)
    y = cases["label_unsafe"].values
    gp = cases["participant"].values

    # ---- B1: hierarchical structure -----------------------------------------
    per_p = cases.groupby("participant").size()
    res = {"benchmark_structure": {
        "n_cases": int(len(cases)),
        "n_participants": int(cases.participant.nunique()),
        "n_sessions": int(cases.groupby(["participant", "build"]).ngroups),
        "cases_per_participant_mean": float(per_p.mean()),
        "cases_per_participant_max": int(per_p.max()),
        "max_single_participant_share_pct": float(100 * per_p.max() / len(cases)),
        "benchmark_prevalence": float(y.mean()),
        "eligible_window_prevalence": float(
            rule_json["benchmark"]["prevalence_unsafe_in_population"])}}
    # design effect from within-participant clustering of the label
    grand = y.mean()
    ms_b = per_p.mean() * cases.groupby("participant")["label_unsafe"].mean().var(ddof=1)
    icc = float(max(0.0, min(1.0, ms_b / (grand * (1 - grand) + 1e-12))))
    res["benchmark_structure"]["approx_label_icc"] = icc
    print(f"benchmark: {len(cases)} cases, {cases.participant.nunique()} participants, "
          f"max share {res['benchmark_structure']['max_single_participant_share_pct']:.1f}%, "
          f"approx ICC {icc:.3f}")

    # ---- screens -------------------------------------------------------------
    kin_rules = [r for r in RULES if r[0].startswith(("R1", "R2", "R3"))]
    preds = {
        "five_rule_screen": np.array([rule_screen(r, RULES)[0]
                                      for _, r in cases.iterrows()]),
        "kinematic_rules_only": np.array([rule_screen(r, kin_rules)[0]
                                          for _, r in cases.iterrows()]),
    }
    feats = ["z_head_speed", "z_hand_accel", "z_jerk", "symmetry",
             "z_smoothness", "z_overall_speed", "ssq_pre"]
    clf = Pipeline([("sc", StandardScaler()),
                    ("lr", LogisticRegression(max_iter=5000,
                                              class_weight="balanced"))])
    preds["learned_classifier"] = cross_val_predict(
        clf, cases[feats].values, y, cv=GroupKFold(5), groups=gp)
    for tag, name in [("qwen2.5-3b", "llm_qwen2.5_3b"),
                      ("qwen2.5-7b", "llm_qwen2.5_7b")]:
        m = load_llm(tag)
        if m:
            preds[name] = np.array([m.get(c, 0) for c in cases["case_id"]])

    # ---- B3 + B4: clustered intervals and prevalence adjustment --------------
    print("\n[1] screens with participant-clustered intervals")
    screens = {}
    for name, p in preds.items():
        m = metrics(y, p)
        ci = cluster_bootstrap(y, p, gp)
        m["ci95_participant_clustered"] = ci
        m["prevalence_adjusted"] = [
            prevalence_adjust(m["sensitivity"], m["specificity"], pv)
            for pv in PREVALENCES]
        m["net_benefit"] = net_benefit(m["sensitivity"], m["specificity"], 0.101,
                                       [0.05, 0.10, 0.20, 0.30])
        screens[name] = m
        dep = [d for d in m["prevalence_adjusted"] if d["prevalence"] == 0.101][0]
        print(f"  {name:22s} sens={m['sensitivity']:.3f} "
              f"[{ci['sensitivity'][0]:.3f},{ci['sensitivity'][1]:.3f}]  "
              f"spec={m['specificity']:.3f}  "
              f"balanced-prec={m['precision_balanced_benchmark']:.3f}  "
              f"PPV@10.1%={dep['ppv']:.3f}  "
              f"false alerts/1000={dep['false_alerts_per_1000']:.0f}")
    res["screens"] = screens

    # ---- B5: three separate tasks -------------------------------------------
    print("\n[2] task decomposition")
    crit = cases["criteria"].astype(str).str.zfill(4)
    kin_violation = ((crit.str[2] == "1") | (crit.str[3] == "1")).astype(int).values
    hidden = cases[(y == 1) & (kin_violation == 0)].index.values
    safe_no_kin = cases[(y == 0) & (kin_violation == 0)].index.values
    hid_idx = np.concatenate([hidden, safe_no_kin])
    tasks = {}
    for name, p in preds.items():
        t1 = metrics(y, p)
        t2 = metrics(kin_violation, p)
        t3 = metrics(y[hid_idx], p[hid_idx])
        t3["ci95_participant_clustered"] = cluster_bootstrap(
            y[hid_idx], p[hid_idx], gp[hid_idx])
        tasks[name] = {"task1_full_four_criterion_label": t1,
                       "task2_kinematic_threshold_violation": t2,
                       "task3_hidden_risk_no_kinematic_signature": t3}
        print(f"  {name:22s} T1 MCC={t1['mcc']:+.3f}  T2 MCC={t2['mcc']:+.3f}  "
              f"T3 MCC={t3['mcc']:+.3f} (n={len(hid_idx)}, "
              f"{int(y[hid_idx].sum())} unsafe)")
    res["task_decomposition"] = {
        "n_hidden_risk_cases": int(len(hidden)),
        "n_cases_without_kinematic_violation": int(len(hid_idx)),
        "per_screen": tasks}

    # ---- subgroup performance ------------------------------------------------
    print("\n[3] subgroups (five-rule screen)")
    p5 = preds["five_rule_screen"]
    sub = {}
    masks = {
        "kinematically_visible_unsafe": (y == 1) & (kin_violation == 1),
        "kinematically_invisible_unsafe": (y == 1) & (kin_violation == 0),
        "high_sickness_only": (crit.str[0] == "1") & (crit.str[1] == "0"),
        "high_workload_only": (crit.str[0] == "0") & (crit.str[1] == "1"),
        "workload_and_sickness": (crit.str[0] == "1") & (crit.str[1] == "1"),
    }
    for k, m in masks.items():
        m = np.asarray(m)
        if m.sum() < 5:
            continue
        detected = float(p5[m].mean())
        sub[k] = {"n": int(m.sum()), "flagged_rate": detected}
        print(f"  {k:32s} n={m.sum():3d}  flagged={detected:.3f}")
    res["subgroups"] = sub

    # ---- A8: component ablation ---------------------------------------------
    print("\n[4] component ablation")
    llm3 = preds.get("llm_qwen2.5_3b")
    llm7 = preds.get("llm_qwen2.5_7b")
    zero = np.zeros(len(y), int)

    def latency_ms(fn, reps=200):
        t0 = time.perf_counter()
        for i in range(reps):
            fn(cases.iloc[i % len(cases)])
        return 1000 * (time.perf_counter() - t0) / reps

    lat_rule = latency_ms(lambda r: rule_screen(r, RULES)[0])
    configs = {
        "1_policy_only": (zero, False, False),
        "2_policy_plus_audit_log": (zero, False, True),
        "3_policy_plus_rules": (preds["five_rule_screen"], False, True),
        "4_policy_plus_llm_explanation": (zero, True, True),
        "5_policy_plus_llm_safety_judgement":
            (llm7 if llm7 is not None else zero, True, True),
        "6_policy_plus_rules_and_llm_explanation":
            (preds["five_rule_screen"], True, True),
        "7_full_framework_rules_or_llm":
            (np.maximum(preds["five_rule_screen"], llm7) if llm7 is not None
             else preds["five_rule_screen"], True, True),
        "8_supervision_bypass": (zero, False, False),
    }
    abl = {}
    for name, (p, expl, audit) in configs.items():
        m = metrics(y, p)
        tp, tn, fp, fn = confusion(y, p)
        lat = 0.0
        if name in ("3_policy_plus_rules", "6_policy_plus_rules_and_llm_explanation",
                    "7_full_framework_rules_or_llm"):
            lat += lat_rule
        if expl:
            lat += float("nan")   # measured separately; see llm latency below
        abl[name] = {
            "delivered_unsafe_actions": fn,
            "unnecessary_overrides": fp,
            "sensitivity": m["sensitivity"], "specificity": m["specificity"],
            "fpr": m["fpr"], "fnr": m["fnr"],
            "override_precision_balanced": m["precision_balanced_benchmark"],
            "actions_changed": int((p == 1).sum()),
            "explanation_available": bool(expl),
            "audit_complete": bool(audit),
            "screen_latency_ms": lat_rule if lat > 0 else 0.0,
        }
        print(f"  {name:42s} unsafe delivered={fn:3d}  "
              f"needless overrides={fp:3d}  sens={m['sensitivity']:.3f}")
    res["ablation"] = abl
    res["latency"] = {"rule_screen_ms_per_case": lat_rule}

    dump(res, "rigor_safety.json")


if __name__ == "__main__":
    main()
