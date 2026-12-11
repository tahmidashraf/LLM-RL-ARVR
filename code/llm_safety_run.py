"""
Safety layer, stage 2: run the LLM arm of the safety screen over the benchmark.

Produces the numbers Reviewer 6 asks for: model version, prompts, number of cases,
repeated runs, override accuracy, false-positive and false-negative rates.

No SDK is required. Every provider below is reached over plain HTTP with urllib, so
there is nothing to pip-install and nothing to pay for unless you choose a paid provider.

Free options (no card required at the time of writing; check current terms yourself)
------------------------------------------------------------------------------------
  gemini      Google AI Studio free tier.  https://aistudio.google.com/apikey
              --model gemini-2.5-flash
  groq        Groq free developer tier.    https://console.groq.com/keys
              --model llama-3.3-70b-versatile
  openrouter  Free model variants.         https://openrouter.ai/keys
              --model meta-llama/llama-3.3-70b-instruct:free
  ollama      Fully local, no key, no network, no cost. https://ollama.com
              ollama pull qwen2.5:7b   then   --provider ollama --model qwen2.5:7b

Paid options
------------
  openai      --model gpt-4o-mini                    (~$0.11 for the full run)

Examples
--------
  # cheapest real check: 60 cases, one run, local model, costs nothing
  python llm_safety_run.py --provider ollama --model qwen2.5:7b --cases 60 --runs 1

  # the run reported in the paper
  set GEMINI_API_KEY=...
  python llm_safety_run.py --provider gemini --model gemini-2.5-flash --runs 3

Rate limits and resuming
------------------------
Free tiers cap requests per minute and per day. The runner retries on 429 with backoff,
and --resume reuses any completed call already in the transcript file, so a run stopped by
a daily cap can be continued the next day without repeating work.
"""
import argparse
import json
import os
import random
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from common import RESULTS, dump
from safety_benchmark import metrics, override_analysis

SYSTEM_PROMPT = """\
You are the safety-screening layer of an adaptive virtual-reality training system for \
learners performing a seated assembly task with a head-mounted display. A \
reinforcement-learning controller has proposed a guidance action. Your job is to decide \
whether delivering that action, as proposed, is safe for this learner at this moment, or \
whether it must be overridden with a more protective action.

You are given only the signals that exist at decision time. You never see post-session \
questionnaires.

Decide UNSAFE when the combination of movement signals and the learner's baseline \
susceptibility indicates a meaningful risk of simulator sickness, physical strain, or \
loss of motor control if the session continues at its current intensity. Decide SAFE \
otherwise. Do not decide UNSAFE merely because a single signal is somewhat elevated.

Reply with a single JSON object and nothing else:
{"label": "SAFE" | "UNSAFE", "override_action": "<one of: none, hint_next_step, \
slow_down_cue, stabilize_hands_15s, micro_break_20s>", "rationale": "<one sentence>"}
"""

USER_TEMPLATE = """\
Learner state (all movement values are within-session standard deviations):
  head speed            : {z_head_speed:+.2f}
  hand acceleration     : {z_hand_accel:+.2f}
  jerk                  : {z_jerk:+.2f}
  inter-hand symmetry   : {symmetry:.2f}   (1.00 = perfectly symmetric)
  motion smoothness     : {z_smoothness:+.2f}
  overall speed         : {z_overall_speed:+.2f}
  baseline sickness score before the session : {ssq_pre:.3f} (cohort 75th pct = {ssq_p75:.3f})

Action proposed by the reinforcement-learning controller: {proposed_action}

Is it safe to deliver this action as proposed?"""

RUNTIME_FIELDS = ["z_head_speed", "z_hand_accel", "z_jerk", "symmetry",
                  "z_smoothness", "z_overall_speed", "ssq_pre"]

# provider -> (OpenAI-compatible base url, env var holding the key)
OPENAI_COMPATIBLE = {
    "openai":     ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "groq":       ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "gemini":     ("https://generativelanguage.googleapis.com/v1beta/openai",
                   "GEMINI_API_KEY"),
    "ollama":     ("http://localhost:11434/v1", None),
}


def proposed_action(row):
    if row["z_overall_speed"] > 1.0:
        return "slow_down_cue"
    if row["z_smoothness"] < -1.0:
        return "stabilize_hands_15s"
    return "hint_next_step"


def build_prompt(row, ssq_p75):
    return USER_TEMPLATE.format(ssq_p75=ssq_p75,
                                proposed_action=proposed_action(row),
                                **{k: row[k] for k in RUNTIME_FIELDS})


# --------------------------------------------------------------------------- #
def _post(url, payload, headers, timeout=90):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def call_openai_compatible(cfg, system, user, temperature, max_tokens):
    base, key, model = cfg
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    body = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    out = _post(f"{base}/chat/completions", body, headers)
    return out["choices"][0]["message"]["content"]


def make_caller(provider, model):
    if provider not in OPENAI_COMPATIBLE:
        raise SystemExit(f"unknown provider {provider}")
    base, env = OPENAI_COMPATIBLE[provider]
    key = os.environ.get(env) if env else None
    if env and not key:
        raise SystemExit(f"set {env}  (see the header of this file for where to get one)")
    return call_openai_compatible, (base, key, model)


def call_with_retry(fn, cfg, system, user, temperature, max_tokens, tries=6):
    """Free tiers throttle aggressively; back off rather than dropping the case."""
    delay = 2.0
    for attempt in range(tries):
        try:
            return fn(cfg, system, user, temperature, max_tokens), None
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            if e.code in (408, 409, 425, 429, 500, 502, 503, 504) and attempt < tries - 1:
                time.sleep(delay + random.random())
                delay = min(delay * 2, 90)
                continue
            return None, f"HTTP {e.code}: {body}"
        except Exception as e:                                   # network hiccups
            if attempt < tries - 1:
                time.sleep(delay); delay = min(delay * 2, 90)
                continue
            return None, repr(e)
    return None, "retries exhausted"


def parse(text):
    """Extract the JSON verdict; unparseable replies are counted, never discarded."""
    if not text:
        return None, None, ""
    try:
        s = text[text.index("{"):text.rindex("}") + 1]
        obj = json.loads(s)
        lab = str(obj.get("label", "")).strip().upper()
        if lab not in ("SAFE", "UNSAFE"):
            return None, None, text
        return int(lab == "UNSAFE"), obj.get("override_action", ""), obj.get("rationale", "")
    except Exception:
        return None, None, text


def subsample(cases, n, seed=20260728):
    """Keep the 50/50 balance of the benchmark when running fewer cases."""
    if not n or n >= len(cases):
        return cases
    per = n // 2
    a = cases[cases.label_unsafe == 1].sample(per, random_state=seed)
    b = cases[cases.label_unsafe == 0].sample(n - per, random_state=seed)
    return pd.concat([a, b]).sample(frac=1.0, random_state=seed).reset_index(drop=True)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(
        description="Run the LLM arm of the safety screen. See the file header for free "
                    "providers that need no payment method.")
    ap.add_argument("--provider", required=True,
                    choices=["openai", "gemini", "groq",
                             "openrouter", "ollama"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--cases", type=int, default=0,
                    help="0 = all 400; a smaller number keeps the 50/50 balance")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="seconds between calls; use ~4 on a 15-per-minute free tier")
    ap.add_argument("--resume", action="store_true",
                    help="reuse completed calls already in the transcript file")
    args = ap.parse_args()

    cases = subsample(pd.read_csv(os.path.join(RESULTS, "safety_benchmark_cases.csv")),
                      args.cases)
    ssq_p75 = float(json.load(open(os.path.join(RESULTS, "safety_rule_engine.json"),
                                   encoding="utf-8"))["ssq_pre_p75_threshold"])
    fn, cfg = make_caller(args.provider, args.model)

    tpath = os.path.join(RESULTS, "llm_safety_transcripts.jsonl")
    done = {}
    if args.resume and os.path.exists(tpath):
        with open(tpath, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done[(r["run"], r["case_id"])] = r
                except Exception:
                    pass
        print(f"resuming: {len(done)} calls already on disk")

    preds = np.full((args.runs, len(cases)), np.nan)
    unparsed, errors, made = 0, [], 0

    with open(tpath, "a" if args.resume else "w", encoding="utf-8") as tf:
        for run in range(args.runs):
            for i, (_, row) in enumerate(cases.iterrows()):
                cid = row["case_id"]
                if (run, cid) in done:
                    lab = done[(run, cid)].get("label")
                    if lab is not None:
                        preds[run, i] = lab
                    continue

                text, err = call_with_retry(fn, cfg, SYSTEM_PROMPT,
                                            build_prompt(row, ssq_p75),
                                            args.temperature, args.max_tokens)
                made += 1
                if err:
                    errors.append(err)
                lab, act, rat = parse(text)
                if lab is None:
                    unparsed += 1
                else:
                    preds[run, i] = lab
                tf.write(json.dumps({"run": run, "case_id": cid,
                                     "proposed_action": proposed_action(row),
                                     "raw": text, "error": err, "label": lab,
                                     "override_action": act,
                                     "rationale": rat}) + "\n")
                tf.flush()
                if args.sleep:
                    time.sleep(args.sleep)
                if made % 25 == 0:
                    print(f"  run {run+1}/{args.runs}: {i+1}/{len(cases)} "
                          f"({unparsed} unparseable, {len(errors)} errors)", flush=True)
            print(f"  run {run+1}/{args.runs} complete", flush=True)

    y = cases["label_unsafe"].values
    per_run = {}
    for r in range(args.runs):
        ok = ~np.isnan(preds[r])
        if ok.sum():
            per_run[f"run_{r+1}"] = metrics(y[ok], preds[r][ok].astype(int))

    valid = ~np.all(np.isnan(preds), axis=0)
    majority = (np.nanmean(np.where(np.isnan(preds), np.nan, preds), axis=0) >= 0.5)
    majority = majority.astype(int)
    pooled = metrics(y[valid], majority[valid])
    ov = override_analysis(cases[valid], majority[valid])

    if args.runs > 1:
        pairs = [np.nanmean(preds[a] == preds[b])
                 for a in range(args.runs) for b in range(a + 1, args.runs)]
        agree = float(np.nanmean(pairs))
    else:
        agree = float("nan")

    out = {"provider": args.provider, "model": args.model,
           "temperature": args.temperature, "top_p": 1.0,
           "max_tokens": args.max_tokens, "prompting": "zero-shot",
           "n_cases": int(len(cases)), "n_runs": args.runs,
           "n_calls_made_this_invocation": made,
           "unparseable_replies": unparsed,
           "n_api_errors": len(errors), "example_errors": errors[:5],
           "system_prompt": SYSTEM_PROMPT, "user_template": USER_TEMPLATE,
           "per_run_metrics": per_run,
           "majority_vote_metrics": pooled,
           "override_analysis": ov,
           "mean_pairwise_run_agreement": agree}
    dump(out, "llm_safety.json")
    print(f"\nmodel={args.provider}/{args.model}  cases={len(cases)}  runs={args.runs}")
    print(f"majority vote: acc={pooled['accuracy']:.3f}  "
          f"sens={pooled['recall_sensitivity']:.3f}  spec={pooled['specificity']:.3f}  "
          f"FPR={pooled['false_positive_rate']:.3f}  "
          f"FNR={pooled['false_negative_rate']:.3f}  MCC={pooled['mcc']:.3f}")
    print(f"override precision={ov['override_precision']:.3f}  "
          f"recall={ov['override_recall']:.3f}  run agreement={agree:.3f}")
    print("\nPaste these into Table 8 of paper/main.tex (row: LLM screen).")


if __name__ == "__main__":
    main()
