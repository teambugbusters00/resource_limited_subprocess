# Post-Training Alignment Benchmark: RFT vs. GRPO vs. Online DPO (`Qwen2.5-1.5B-Instruct`)

> **Notebook:** [`resource_limited_subprocess_(`GUARD`),_selects_checkpoints_strictly_on_`dev`_(falling_back_to_`base`_on_ties_regressions),_and_reports_`pass_1`_and_`pass_k`_with_4,000_resample_paired_bootstrap_95_confi (2).ipynb`](resource_limited_subprocess_%28%60GUARD%60%29%2C_selects_checkpoints_strictly_on_%60dev%60_%28falling_back_to_%60base%60_on_ties_regressions%29%2C_and_reports_%60pass_1%60_and_%60pass_k%60_with_4%2C000_resample_paired_bootstrap_95_confi%20%282%29.ipynb)

[![Model](https://img.shields.io/badge/Model-Qwen2.5--1.5B--Instruct-6d28d9?style=for-the-badge)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
[![Framework](https://img.shields.io/badge/PyTorch-LoRA%20r%3D16-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Methods](https://img.shields.io/badge/Methods-RFT%20%7C%20GRPO%20%7C%20Online%20DPO-2563eb?style=for-the-badge)](#end-to-end-benchmark-workflow)
[![Benchmarks](https://img.shields.io/badge/Eval-MBPP%20%2B%20HumanEval%20OOD-059669?style=for-the-badge)](#quantitative-results-cell-11-output)
[![Hardware](https://img.shields.io/badge/GPU-Colab%20Tesla%20T4%20(15.6GB)-f59e0b?style=for-the-badge&logo=googlecolab&logoColor=white)](#running-the-notebook)
[![Sandbox](https://img.shields.io/badge/Sandbox-GUARD%20Subprocess-0f172a?style=for-the-badge)](#experiment-design--guardrails)

---

## End-to-End Benchmark Workflow

```mermaid
flowchart TD
    BASE["Base Checkpoint\nQwen2.5-1.5B-Instruct + LoRA r=16"] --> PROF["Difficulty-Filtered Pool Profiling\nMBPP Train n=200, k=8 at T=1.0"]
    PROF -->|"53 Never Solved (p=0) + 21 Always Solved (p=1)"| DROP["Filtered Out\nPrevents Zero-Advantage No-Ops"]
    PROF -->|"126 Learnable Tasks (0 < pass_rate < 1)"| SPLIT["Parallel Training from Same Base Weights"]

    SPLIT --> RFT["RFT (Offline Rejection Sampling)\n246 Passing Solutions | 62 Steps | 0 Online Rollouts"]
    SPLIT --> GRPO["GRPO-Style Online RL\nSigned Group Advantages | 16 Steps | 1,024 Rollouts"]
    SPLIT --> DPO["Online DPO\nZero-VRAM Ref via disable_adapter() + NLL | 16 Rounds | 1,024 Rollouts"]

    RFT --> GUARD["GUARD Sandboxed Grading\nSubprocess Limits: 3GB RAM, 10s CPU, OS/IO Disabled"]
    GRPO --> GUARD
    DPO --> GUARD

    GUARD --> DEV["Strict DEV-Only Checkpoint Selection\nMBPP Dev (n=90, k=4) | Fallback to Base on Ties"]
    DEV -->|"Selected: rft_s62, grpo_s16, dpo_s8"| EVAL["Untouched Test & OOD Evaluation\n4,000-Resample Paired Bootstrap 95% CIs"]

    EVAL --> RES1["MBPP Test (Held-out, n=150, k=4)\nRFT +0.045 [+0.010, +0.078] Sig. > 0\nDPO +0.037 | GRPO +0.013"]
    EVAL --> RES2["HumanEval (OOD, n=164, k=2)\nGRPO +0.030 (59.1% pass@1)\nRFT -0.034 | DPO -0.021"]
    EVAL --> RES3["Token Efficiency\nGRPO ~80 -> ~52 Tokens (~35% Reduction)\n0% Truncation (Zero Length-Hacking)"]

    classDef baseNode fill:#1e293b,stroke:#64748b,stroke-width:2px,color:#f8fafc
    classDef filterNode fill:#4c1d95,stroke:#8b5cf6,stroke-width:2px,color:#f5f3ff
    classDef dropNode fill:#334155,stroke:#94a3b8,stroke-width:1.5px,color:#cbd5e1
    classDef rftNode fill:#1d4ed8,stroke:#60a5fa,stroke-width:2px,color:#eff6ff
    classDef grpoNode fill:#c2410c,stroke:#fb923c,stroke-width:2px,color:#fff7ed
    classDef dpoNode fill:#15803d,stroke:#4ade80,stroke-width:2px,color:#f0fdf4
    classDef guardNode fill:#991b1b,stroke:#f87171,stroke-width:2px,color:#fef2f2
    classDef evalNode fill:#0f766e,stroke:#2dd4bf,stroke-width:2px,color:#f0fdfa
    classDef winNode fill:#065f46,stroke:#34d399,stroke-width:2px,color:#ecfdf5

    class BASE,SPLIT baseNode
    class PROF filterNode
    class DROP dropNode
    class RFT rftNode
    class GRPO grpoNode
    class DPO dpoNode
    class GUARD guardNode
    class DEV,EVAL evalNode
    class RES1,RES2,RES3 winNode
```

---

## Why This Lab Exists: Training Loss vs. Unseen Generalization

> **Most LLM fine-tuning demos look great on training loss and quietly overfit or regress on unseen benchmarks.**

I built a controlled post-training lab from scratch on a free **Google Colab T4 GPU (15.6 GB VRAM)** to benchmark **RFT** vs. **GRPO-style Online RL** vs. **Online DPO** head-to-head on **`Qwen2.5-1.5B-Instruct`** across **MBPP** (`train` / `dev` / `test`) and **HumanEval** (out-of-distribution). Reading engineering blogs from AI labs and infrastructure teams—including **Google DeepMind**, **Fireworks AI**, and the **PyTorch** and **Qwen** ecosystems—keeps surfacing the exact gap between clean training curves and real-world serving or generalization bottlenecks, so I decided to test it directly.

### How the Comparison Stays Fair & Eliminates Silent RL/DPO No-Ops

* 🎯 **Difficulty-Filtered Training Pool:** Profiled the base model (`k=8, T=1.0`) across `200` MBPP training tasks first to train only on **learnable tasks** (`0 < pass_rate < 1` — `126` learnable problems alongside `53` never-solved and `21` always-solved tasks) where advantage signals are strictly non-zero.
* ⚡ **Parallel Training from One Base:** Trained **RFT**, **GRPO** (signed group-normalized advantages), and **Online DPO** (zero-extra-VRAM base reference via `disable_adapter()` toggling + NLL anchor) independently from the exact same base weights.
* 🛡️ **Strict Statistical Guardrails:** Graded completions inside a resource-limited subprocess (`GUARD`), selected checkpoints on **`DEV` only** (falling back to `base` on ties/regressions), and ran **4,000-resample paired-bootstrap 95% CIs** on untouched test splits.

### What the Full Run Revealed

* 📊 **In-Distribution vs. OOD Trade-Off:** **RFT** (`rft_s62`) delivered a statistically significant **`+4.5%` (`+0.045`) `pass@1` gain** on held-out **MBPP Test** (`0.462 → 0.507`, 95% CI `[+0.010, +0.078]`, strictly `> 0`), but dipped **`-3.4%` (`-0.034`)** OOD on **HumanEval** (`0.561 → 0.527`) due to style overfitting. **GRPO** (`grpo_s16`) was the only method to post a positive OOD gain on **HumanEval** (**`+3.0%` / `+0.030`**, reaching **`59.1%` / `0.591` `pass@1`**) while holding MBPP Test gains (`+0.013`).
* 📈 **Online DPO Momentum:** **Online DPO** (`dpo_s8`) nearly matched RFT on held-out **MBPP Test** (**`+3.7%` / `+0.037` `pass@1`**, `0.462 → 0.498`, CI `[+0.000, +0.072]`) as implicit preference logits margins broke out to **`~+0.25` by step 16** (Panel 2 of the diagnostics dashboard).
* ✂️ **~35% Token Reduction (Zero Length-Hacking):** Instead of becoming verbose, **GRPO** cut mean response length on MBPP Test from **`~80` tokens** (`base`) down to **`~52` tokens** (`grpo`) with **`0%` truncation** (Panel 5 of the diagnostics dashboard).

> *Sandboxed evaluation harness and RLVR-style benchmark inspired by post-training and inference engineering work across **Google DeepMind**, **Fireworks AI**, **PyTorch**, and **Qwen**.*
>
> `#MachineLearning` `#LLM` `#ReinforcementLearning` `#PostTraining` `#GRPO` `#DPO` `#PyTorch` `#AIEngineering`

---

## Executed Output Picture

Snapshot of the verified Colab notebook execution outputs across setup, difficulty profiling, training checkpoint selection, and the 4,000-resample paired-bootstrap final evaluation table:

![Executed Notebook Output Summary](assets/terminal_output_summary.png)

---

## Diagnostic & Benchmark Graphs

### 1. Post-Training Performance Diagnostics Dashboard (Notebook Cell 15 Output)
Six-panel diagnostic generated directly by the notebook run (`research_comprehensive_dashboard.png`), covering optimization trajectories (RFT policy loss & GRPO mean reward), DPO implicit margin & loss, paired-bootstrap significance deltas, `pass@1` comparisons, response length vs. truncation, and multi-criteria footprint:

![Post-Training Performance Diagnostics Dashboard](assets/research_comprehensive_dashboard.png)

### 2. Evaluation Results, Paired-Bootstrap CIs & Pool Profiling Summary
Summary of `pass@1` (with 95% CIs) and `pass@k` across all three splits (`MBPP dev`, held-out `MBPP test`, `HumanEval OOD`), paired-bootstrap deltas vs. `base`, `dev` checkpoint selection curves, and difficulty-filtered pool distribution:

![Benchmark Results and Bootstrap Summary](assets/benchmark_results_summary.png)

---

## Experiment Design & Guardrails

| Component | Configuration / Guardrail |
| :--- | :--- |
| **Base Model & LoRA** | `Qwen/Qwen2.5-1.5B-Instruct`, LoRA `r=16`, `lora_alpha=32` on `q/k/v/o/gate/up/down_proj`, `max_seq=640`, `max_new=320`, `eval_temp=0.6`, `seed=7` |
| **Benchmarks & Splits** | **MBPP** (`google-research-datasets/mbpp`, `full`): `pool=200`, `dev=90` (`k=4`), held-out `test=150` (`k=4`); **HumanEval** (`openai/openai_humaneval`): `164` tasks (`k=2`) as OOD check |
| **Sandboxed Grading (`GUARD`)** | Subprocess execution with `RLIMIT_AS=3 GB`, `RLIMIT_CPU=10 s`, 10 s timeout, and disabled destructive `os` / `shutil` / `subprocess.Popen` calls (`reference pass rate=1.00`, `guard active`) |
| **Difficulty Filtering** | Profiles base model on `pool=200` (`k=8`, `T=1.0`) to isolate learnable tasks (`0 < p < 1`): **53** never solved, **126** learnable, **21** always solved (mean base pass rate `0.425`) |
| **Parallel Training** | **RFT** (`246` filtered passing examples, `62` steps, `lr=1e-4`), **GRPO** (`16` steps, `8` prompts × `8` rollouts/step, `lr=5e-5`), **Online DPO** (`16` rounds, `beta=0.1`, `alpha_nll=0.2`, `lr=3e-5`, zero-extra-VRAM base reference via `disable_adapter()`) |
| **Checkpoint Selection & Stats** | Checkpoints selected strictly on `dev pass@1` (falling back to `base` on ties/regressions); final evaluation uses **4,000-resample paired bootstrap 95% CIs** |

---

## Quantitative Results (Cell 11 Output)

### Checkpoint Selection & Rollout Budget

| Method | Selected Checkpoint | Online Train Sequences Generated | Notes |
| :--- | :--- | :---: | :--- |
| **Base** | `base` | `—` | Reference checkpoint (`dev=0.481`, `test=0.462`, `he=0.561`) |
| **RFT** | `rft_s62` | `0` | Offline rejection sampling from `pool` (`246` passing examples, `62` steps; `rft_s31=0.467`, `rft_s62=0.486` on `dev`) |
| **GRPO** | `grpo_s16` | `1,024` | `100%` steps with non-zero advantage signal; reward `0.625 → 0.547`; `dev` progression `0.475 → 0.467 → 0.508 → 0.522` |
| **Online DPO** | `dpo_s8` | `1,024` | `100%` rounds produced pairs (mean `9.6` pairs/round); `dev` progression `0.486 → 0.492 → 0.483 → 0.461` |

### Final Benchmark Evaluation (`pass@1`, `pass@k`, and Paired-Bootstrap Δ vs. Base)

| Split | Method | Selected | `pass@1` | 95% CI | `pass@k` | Δ vs. Base | Δ 95% CI | Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `dev` (`n=90, k=4`) | `base` | `base` | `0.481` | `[0.386, 0.572]` | `0.633` | `—` | `—` | `—` |
| `dev` (`n=90, k=4`) | `rft` | `rft_s62` | `0.486` | `[0.397, 0.578]` | `0.589` | `+0.006` | `[-0.044, +0.056]` | no significant change |
| `dev` (`n=90, k=4`) | `grpo` | `grpo_s16` | `0.522` | `[0.428, 0.617]` | `0.633` | `+0.042` | `[-0.011, +0.097]` | no significant change |
| `dev` (`n=90, k=4`) | `dpo` | `dpo_s8` | `0.492` | `[0.397, 0.589]` | `0.589` | `+0.011` | `[-0.036, +0.061]` | no significant change |
| `test` (`n=150, k=4`) | `base` | `base` | `0.462` | `[0.393, 0.533]` | `0.593` | `—` | `—` | `—` |
| `test` (`n=150, k=4`) | **`rft`** | **`rft_s62`** | **`0.507`** | `[0.437, 0.578]` | **`0.640`** | **`+0.045`** | **`[+0.010, +0.078]`** | **improved (95% CI above 0)** |
| `test` (`n=150, k=4`) | `grpo` | `grpo_s16` | `0.475` | `[0.403, 0.548]` | `0.587` | `+0.013` | `[-0.030, +0.057]` | no significant change |
| `test` (`n=150, k=4`) | `dpo` | `dpo_s8` | `0.498` | `[0.427, 0.570]` | `0.627` | `+0.037` | `[+0.000, +0.072]` | no significant change |
| `he` (`n=164, k=2`) | `base` | `base` | `0.561` | `[0.494, 0.628]` | `0.646` | `—` | `—` | `—` |
| `he` (`n=164, k=2`) | `rft` | `rft_s62` | `0.527` | `[0.460, 0.598]` | `0.610` | `-0.034` | `[-0.079, +0.012]` | no significant change |
| `he` (`n=164, k=2`) | `grpo` | `grpo_s16` | `0.591` | `[0.524, 0.655]` | `0.665` | `+0.030` | `[-0.009, +0.073]` | no significant change |
| `he` (`n=164, k=2`) | `dpo` | `dpo_s8` | `0.540` | `[0.470, 0.607]` | `0.622` | `-0.021` | `[-0.064, +0.021]` | no significant change |

### Key Takeaways
- **Held-out MBPP Test:** **RFT (`rft_s62`)** delivered the only statistically significant improvement (`+0.045 pass@1`, 95% CI `[+0.010, +0.078]`, `pass@k` `0.593 → 0.640`) with zero online training rollouts beyond pool profiling. **Online DPO (`dpo_s8`)** reached `+0.037` (`[+0.000, +0.072]`) at midpoint step 8 before over-optimizing by step 16.
- **Out-of-Distribution Generalization (HumanEval):** **GRPO (`grpo_s16`)** achieved the highest scores on both `dev` (`0.522`) and `HumanEval` (`0.591`, `+0.030 [-0.009, +0.073]`), while offline RFT and DPO showed slight negative OOD point shifts (`-0.034` and `-0.021`), though all HumanEval 95% CIs cross zero.

---

## Repository Structure

```text
.
├── README.md
├── .gitignore
├── assets/
│   ├── terminal_output_summary.png          # Rendered Colab execution output picture
│   ├── research_comprehensive_dashboard.png # 6-panel diagnostic chart from notebook Cell 15
│   └── benchmark_results_summary.png        # Summary metrics, CIs, dev curves & pool chart
└── resource_limited_subprocess_(`GUARD`),_..._(2).ipynb
```

## Running the Notebook

1. Open the `.ipynb` file in **Google Colab** with a GPU runtime (tested on **Tesla T4**, `torch 2.14.1+cu130`).
2. Add your Hugging Face token as a Colab Secret named `HF_TOKEN` (or export `HF_TOKEN` in the environment)—hardcoded tokens were removed for security.
3. Run cells sequentially; checkpoints, evaluation JSONLs, and exported Drive charts (`charts/` & `results/`) persist under `/content/drive/MyDrive/local-lab-v2` so interrupted runs resume automatically.
4. *(Optional)* The final cell (**Cell 16**) includes a **Systems Diagnostic** comparing greedy batch-invariance (`bs=1` vs. `bs=8` vs. `bs=24`) and FP16 vs. 4-bit NF4 quantization skew (`bitsandbytes`); in the saved notebook snapshot, it initialized adapter `grpo_s16` without saving a completed plot.
