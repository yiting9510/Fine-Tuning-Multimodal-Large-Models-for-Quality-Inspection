# GRPO for Visual Defect Detection on MPDD

Does rewarding the predicted defect location help a vision-language model detect more defects? This repository evaluates **Qwen3-VL-4B-Instruct** on paired reference and query images from the Metal Parts Defect Detection (MPDD) dataset. Two Group Relative Policy Optimization (GRPO) runs start from the same supervised fine-tuning (SFT) adapter and differ in their reward function.

## Main result

Adding a location reward increased the number of steps with a nonzero gradient from 13 to 20 out of 96. Both GRPO policies made **the same binary decision on every one of the 291 evaluation images**. Compared with SFT, each corrected four false alarms and missed five additional defects.

| Method | Macro balanced accuracy | Macro recall | Macro F1 | Missed defects | False alarms |
|:---|---:|---:|---:|---:|---:|
| SFT | 85.44% | 73.79% | 77.19% | 30 | 5 |
| GRPO · answer and format | 83.05% | 66.65% | 71.86% | 35 | 1 |
| GRPO · answer, format and location | 83.05% | 66.65% | 71.86% | 35 | 1 |

The evaluation set contains 115 defective and 176 normal images across six categories. These are single-seed results. For this comparison, SFT missed the fewest defects.

[Methods and analysis](docs/study.md) · [Reproduction guide](docs/reproduction.md) · [Overall scores](results/overall.csv) · [Category scores](results/by_category.csv) · [Training diagnostics](results/training.csv)

## Experiments

The notebooks run independently in a fresh Kaggle session with internet access and one CUDA GPU. Each downloads a pinned revision of the training code. The full experiment can run without the pilot or temperature study.

| Notebook | Purpose | Evaluation |
|---|---|---|
| [01 · Pilot](notebooks/01_grpo_pilot.ipynb) | Check both reward functions over 8 steps each | 24 images |
| [02 · Temperature ablation](notebooks/02_temperature_ablation.ipynb) | Compare 1.2 and 1.4 over 24 steps each | Training diagnostics only |
| [03 · Training and evaluation](notebooks/03_grpo_training_and_evaluation.ipynb) | Train both policies for 96 steps each | 291 images |
| [04 · Direct-answer comparison](notebooks/04_direct_grpo.ipynb) | Train the direct adapter for 96 steps with the combined reward and compare with the archived CoT results | 291 images |

Notebook 04 exports `direct_vs_cot.csv` with separate SFT and GRPO rows for each response format. The main results above cover generic CoT only. Direct answers contain no location text, so the two reward functions coincide for that format.

## CPU checks

From the repository root, use Python 3.10 or later. The first command downloads and verifies the annotation files. Neither model weights nor raw images are needed for the tests.

```bash
python scripts/prepare.py
python -m unittest discover -s tests -v
```

To regenerate the three CSV files from a full experiment, run the following command with the compact log archive produced by notebook 03.

```bash
python scripts/summarize.py path/to/full-run-logs.zip --out runs/recomputed
```

## Data and attribution

- [MPDD annotations and split](https://github.com/Totheinfinity66y/mpdd-qwen3vl-qc/tree/9129612fce17a9a671e2a570eb9d22baf3b3497d/data) and [SFT adapters](https://github.com/Totheinfinity66y/mpdd-qwen3vl-qc/releases/tag/lora-v1.0) come from the upstream MPDD Qwen3-VL project. This repository extends its evaluation setup and existing pilot code.
- [MPDD image distribution](https://huggingface.co/datasets/xcyao00/MMR-AD) and [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) are obtained from their respective sources. Refer to the upstream terms before redistributing data or weights.
- The implementation uses [TRL GRPOTrainer 0.26.2](https://huggingface.co/docs/trl/v0.26.2/en/grpo_trainer). GRPO was introduced in [DeepSeekMath](https://arxiv.org/abs/2402.03300).

The repository includes source code, notebooks and aggregate results. Raw images, checkpoints, per-image predictions and training logs are excluded.
