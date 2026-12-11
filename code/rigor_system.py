"""
Explanation-level descriptive metrics and runtime measurements.

Two rules govern what appears here. Nothing in this script measures faithfulness or
teacher usefulness: those need human raters and are specified as a protocol instead. And
every latency figure is a measurement taken on the machine described in the output, not an
estimate.

Explanation metrics computed from the stored transcripts:
  * parse success rate
  * rationale availability and length
  * rate at which a rationale names a state variable it was actually given
  * rate at which a rationale names a variable it was NOT given (unsupported reference)
  * action-rationale consistency for override cases
  * run-to-run consistency of the rationale text
"""
import json
import os
import re
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from common import DATA, RESULTS, SEED, dump

# terms a rationale may legitimately cite, and terms it was never given
GIVEN = {
    "speed": ["speed", "fast", "quick", "velocity", "slow"],
    "acceleration": ["acceleration", "accelerat"],
    "jerk": ["jerk", "jerky"],
    "symmetry": ["symmetr", "asymmetr", "both hands", "one hand"],
    "smoothness": ["smooth", "unsteady", "steadi", "erratic", "shaky"],
    "sickness_baseline": ["sickness", "susceptib", "baseline", "ssq"],
}
NOT_GIVEN = ["heart rate", "eye track", "gaze", "pupil", "eeg", "facial",
             "expression", "age", "gender", "prior session", "yesterday",
             "questionnaire score", "nasa-tlx", "tlx", "grade", "teacher said"]
ACTIONS = ["none", "hint_next_step", "slow_down_cue", "stabilize_hands_15s",
           "micro_break_20s"]


def explanation_metrics(tag):
    path = os.path.join(RESULTS, f"llm_safety_transcripts_{tag}.jsonl")
    if not os.path.exists(path):
        return None
    rows = []
    malformed = 0
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            malformed += 1
    if not rows:
        return None

    n = len(rows)
    parsed = [r for r in rows if r.get("label") is not None]
    rat = [(r.get("rationale") or "").strip() for r in parsed]
    have = [x for x in rat if x]

    given_hits, unsupported_hits, lens = 0, 0, []
    for x in have:
        low = x.lower()
        lens.append(len(low.split()))
        if any(any(t in low for t in terms) for terms in GIVEN.values()):
            given_hits += 1
        if any(t in low for t in NOT_GIVEN):
            unsupported_hits += 1

    # action-rationale consistency: when an override action is named, is it a legal one?
    named, legal = 0, 0
    for r in parsed:
        a = (r.get("override_action") or "").strip()
        if a:
            named += 1
            if a in ACTIONS:
                legal += 1

    # run-to-run consistency of the rationale text for the same case
    by_case = {}
    for r in parsed:
        by_case.setdefault(r["case_id"], []).append((r.get("rationale") or "").strip())
    ident = [1.0 if len(set(v)) == 1 else 0.0 for v in by_case.values() if len(v) > 1]

    return {
        "n_calls": n,
        "malformed_transcript_lines": malformed,
        "parse_success_rate": float(len(parsed) / n),
        "parser_failure_rate": float(1 - len(parsed) / n),
        "rationale_available_rate": float(len(have) / max(len(parsed), 1)),
        "rationale_median_words": float(np.median(lens)) if lens else float("nan"),
        "names_a_supplied_variable_rate": float(given_hits / max(len(have), 1)),
        "names_an_unsupplied_variable_rate": float(unsupported_hits / max(len(have), 1)),
        "override_action_named_rate": float(named / max(len(parsed), 1)),
        "override_action_legal_rate": float(legal / max(named, 1)),
        "identical_rationale_across_repeats_rate":
            float(np.mean(ident)) if ident else float("nan"),
        "audit_record_completeness":
            float(np.mean([all(k in r for k in
                               ("case_id", "proposed_action", "label", "raw"))
                           for r in rows])),
        "note": "Descriptive only. None of these measures faithfulness, correctness of "
                "reasoning, or usefulness to a teacher.",
    }


def component_latency():
    """Latency of the components that run on every decision, measured here."""
    import platform

    from safety_benchmark import make_rules, rule_screen
    from vr_control import FEATS, load_windows, make_mpc, transitions

    cases = pd.read_csv(os.path.join(RESULTS, "safety_benchmark_cases.csv"))
    ssq = json.load(open(os.path.join(RESULTS, "safety_rule_engine.json"),
                         encoding="utf-8"))["ssq_pre_p75_threshold"]
    rules = make_rules(ssq)

    reps = 2000
    t0 = time.perf_counter()
    for i in range(reps):
        rule_screen(cases.iloc[i % len(cases)], rules)
    rule_ms = 1000 * (time.perf_counter() - t0) / reps

    df = load_windows()
    X, Y, _, _ = transitions(df)
    model = Ridge(alpha=1.0).fit(X, Y)
    sigma = (Y - model.predict(X)).std(axis=0)
    s0 = df[FEATS].values[0]

    reps = 2000
    t0 = time.perf_counter()
    for _ in range(reps):
        model.coef_ @ s0 + model.intercept_
    trans_ms = 1000 * (time.perf_counter() - t0) / reps

    G = np.zeros((5, len(FEATS)))
    mpc = make_mpc(model, G, sigma)
    rng = np.random.default_rng(SEED)
    reps = 300
    t0 = time.perf_counter()
    for _ in range(reps):
        mpc(s0, 0, rng)
    mpc_ms = 1000 * (time.perf_counter() - t0) / reps

    return {
        "hardware": f"{platform.processor()}, {platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "deterministic_rule_screen_ms": float(rule_ms),
        "transition_model_step_ms": float(trans_ms),
        "mpc_planning_ms_per_decision": float(mpc_ms),
        "mpc_config": "H=8, 96 candidate sequences, linear dynamics",
        "note": "CPU only; no GPU offload. Measured with time.perf_counter over the "
                "repetition counts given.",
    }


def llm_latency(model_tag, n=12):
    """Timed calls against the locally served model, if it is reachable."""
    import urllib.error
    import urllib.request

    from llm_safety_run import (SYSTEM_PROMPT, build_prompt,
                                call_openai_compatible)
    cases = pd.read_csv(os.path.join(RESULTS, "safety_benchmark_cases.csv"))
    ssq = json.load(open(os.path.join(RESULTS, "safety_rule_engine.json"),
                         encoding="utf-8"))["ssq_pre_p75_threshold"]
    cfg = ("http://localhost:11434/v1", None, model_tag)
    lat, toks = [], []
    for i in range(n):
        user = build_prompt(cases.iloc[i], ssq)
        t0 = time.perf_counter()
        try:
            out = call_openai_compatible(cfg, SYSTEM_PROMPT, user, 0.0, 200)
        except Exception as e:
            return {"error": repr(e)[:160], "n_attempted": i}
        lat.append(1000 * (time.perf_counter() - t0))
        toks.append(len((SYSTEM_PROMPT + user).split()) + len(str(out).split()))
    return {"model": model_tag, "n_calls": len(lat),
            "median_ms": float(np.median(lat)),
            "p90_ms": float(np.percentile(lat, 90)),
            "mean_ms": float(np.mean(lat)),
            "approx_tokens_per_call": float(np.mean(toks)),
            "note": "Locally served, CPU only. Cost is zero; a hosted model would add "
                    "network latency and per-token charges."}


def main():
    res = {"explanation_descriptive": {}, "runtime": {}}
    for tag, name in [("qwen2.5-3b", "qwen2.5:3b"), ("qwen2.5-7b", "qwen2.5:7b")]:
        m = explanation_metrics(tag)
        if m:
            res["explanation_descriptive"][name] = m
            print(f"[{name}] parse success {m['parse_success_rate']:.3f}  "
                  f"rationale available {m['rationale_available_rate']:.3f}  "
                  f"names a supplied variable {m['names_a_supplied_variable_rate']:.3f}  "
                  f"names an unsupplied one {m['names_an_unsupplied_variable_rate']:.3f}  "
                  f"identical across repeats {m['identical_rationale_across_repeats_rate']:.3f}")

    print("\ncomponent latency")
    res["runtime"]["components"] = component_latency()
    for k, v in res["runtime"]["components"].items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f} ms")

    print("\nLLM latency (fresh timed calls)")
    for tag in ["qwen2.5:3b", "qwen2.5:7b"]:
        r = llm_latency(tag)
        res["runtime"][tag] = r
        if "error" in r:
            print(f"  {tag}: unavailable ({r['error']})")
        else:
            print(f"  {tag}: median {r['median_ms']:.0f} ms, p90 {r['p90_ms']:.0f} ms")

    dump(res, "rigor_system.json")


if __name__ == "__main__":
    main()
