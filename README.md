# LLM-RL-ARVR

Component-wise validation of an LLM-assisted reinforcement-learning pipeline for AR and VR education.

This repository contains the analysis code, result files and figures for the manuscript

> M. T. A. Chowdhury and F. Ullah. "Component-Wise Validation of an LLM-Assisted Reinforcement Learning Pipeline for AR and VR Education." Submitted to *Array* (under review).

## What the study does

An adaptive AR/VR tutor needs three working parts: a reward model that predicts learning from what the system observes, a policy that chooses guidance, and a safety layer that blocks harmful guidance. The study tests each part separately on two public datasets, instead of reporting one end-to-end number.

- **AR branch** (ARETE Pilot-3, socio-emotional learning). An arithmetic audit shows that the composite outcome used by an earlier version of this work is the exact sum of subscales that were also in the feature matrix, so a model can recover it perfectly. The scripts measure that leakage, rebuild the reward model without it, validate it leave-one-classroom-out, and evaluate AR/non-AR policies with off-policy estimators (DM, IPS, SNIPS, DR).
- **VR branch** (FAST, a seated assembly task with head and hand tracking). The scripts window all 217 sessions, learn short-horizon movement dynamics, and compare controllers that choose guidance cues. The FAST data contain no recorded guidance interventions, so the cue effects are a disclosed simulator.
- **Safety layer.** A 400-case benchmark is screened by a deterministic rule engine and by two local language models (qwen2.5:3b and qwen2.5:7b through Ollama, three runs each, temperature 0). The full prompts and every model reply are in `results/`.

The results are reported as they came out, including the negative ones. Learning gain was not predictable from the available features, and neither language model separated safe from unsafe cases better than chance.

## Repository layout

```
code/
  common.py              paths, seed and shared helpers
  vr_features.py         window the FAST sessions
  ar_leakage.py          leakage audit and leakage-free reward model
  ar_bandit.py           recorded two-arm off-policy evaluation and three-arm benchmark
  vr_control.py          VR dynamics, action model and controller comparison
  safety_benchmark.py    400-case benchmark and deterministic rule screen
  llm_safety_run.py      language-model arm of the safety screen (plain HTTP, no SDK)
  rigor_*.py             grouped validation, negative controls, cluster-robust intervals
  make_*.py              figures and schematic diagrams
scripts/download_fast.py download the FAST tracking files from Hugging Face
results/                 JSON results, benchmark cases, model transcripts, per-participant tables
figs/                    figures used in the manuscript
```

## Data

The datasets are public and are not redistributed here.

- **ARETE Pilot-3**: [zenodo.org/records/7876959](https://zenodo.org/records/7876959). Place the CSV files in `data/arete/`.
- **FAST**: [huggingface.co/datasets/XraiLab/FAST-Dataset](https://huggingface.co/datasets/XraiLab/FAST-Dataset). Put `FAST_Participants.xlsx` and `FAST_Scores.xlsx` in `data/fast/`, then fetch the tracking files with

```bash
mkdir -p data/fast/Tracking
python scripts/download_fast.py
```

## Reproducing the analyses

Python 3.10 with the packages in `requirements.txt`. Run the scripts from the `code/` folder in this order.

```bash
cd code
python vr_features.py        # windows all FAST sessions
python ar_leakage.py         # 10-20 minutes
python ar_bandit.py
python vr_control.py         # 10-20 minutes
python safety_benchmark.py   # writes the benchmark that the LLM runner reads
python rigor_ar.py; python rigor_vr.py; python rigor_policy.py; python rigor_safety.py; python rigor_system.py
python make_figures.py; python make_rigor_figures.py; python make_diagrams.py
```

### Language-model arm

The runner needs no SDK. It reads API keys from environment variables and also runs fully offline through Ollama.

```bash
ollama pull qwen2.5:7b
python llm_safety_run.py --provider ollama --model qwen2.5:7b --runs 3
```

Other providers (`gemini`, `groq`, `openrouter`, `openai`) are listed in the docstring of `llm_safety_run.py`. Use `--resume` to continue an interrupted run.

## Earlier version

The first version of this project is in [LLM-Assisted-Reinforcement-Learning-Framework-for-AR-and-VR-Educational-Environments](https://github.com/tahmidashraf/LLM-Assisted-Reinforcement-Learning-Framework-for-AR-and-VR-Educational-Environments). Its headline R² for the AR reward model came from the target leakage described above, and this repository supersedes it.

## Citation

The citation will be updated once the paper is published.

```bibtex
@misc{chowdhury2026llmrlarvr,
  author = {Chowdhury, Md. Tahmid Ashraf and Ullah, Fasee},
  title  = {Component-Wise Validation of an LLM-Assisted Reinforcement Learning Pipeline for AR and VR Education},
  year   = {2026},
  url    = {https://github.com/tahmidashraf/LLM-RL-ARVR}
}
```

## License

The code is released under the [MIT License](LICENSE). The ARETE and FAST datasets keep their own licences.

## Contact

Md. Tahmid Ashraf Chowdhury, Department of Computing, Universiti Teknologi PETRONAS, Malaysia.
