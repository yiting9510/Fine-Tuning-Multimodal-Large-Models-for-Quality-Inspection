# MPDD 多模态质检 · GRPO Bonus

K4 已完成。[291 张正式对照](REPORT.md#k4-正式对照)中，通用 CoT 的六类宏均衡准确率从 SFT 的 **85.44%** 降至两种 GRPO 的 **83.05%**。误报从 5 次降至 1 次，漏检从 30 次升至 35 次。若优先减少漏检，三种设置中建议保留 SFT。

[实验记录](EXPERIMENTS.md) · [Kaggle 正式训练](Kaggle_K4.ipynb) · [实验报告与答辩讲稿](REPORT.md)

## 在 CPU 上核对交接结果

使用 Python 3.10 或更高版本。在仓库根目录执行以下命令。第一行从[组长仓库](https://github.com/Totheinfinity66y/mpdd-qwen3vl-qc/tree/9129612fce17a9a671e2a570eb9d22baf3b3497d/data)下载七份标注并校验 SHA-256，同时从本地交接包读取必要日志。只有训练需求时可省略 ZIP 参数和最后一行。

```bash
python bonus/prepare.py "Bonus_组内交接_lora-v1.0.zip"
python bonus/test_bonus.py
python bonus/audit.py
```

pilot/scores.csv 汇总六行成绩，changes.csv 列出文本变化，replay.csv 逐组比较两种奖励的标准差。回放依次输出原奖励非恒定组数、新奖励非恒定组数和原训练非零梯度步数，预期为 direct [1,1,1]、cot_generic [2,3,2]、cot_prior [4,4,4]。

## 单卡正式实验

优先跑通用 CoT 的两组对照。需要支持 BF16 的 NVIDIA GPU。使用 Python 3.10，先按驱动安装 CUDA 版 torch 2.10.0 和 torchvision 0.25.0。两组使用相同 SFT 适配器、样本顺序、种子、学习率、解码和训练预算。

1. 按[数据卡](https://github.com/Totheinfinity66y/mpdd-qwen3vl-qc/blob/main/data/README.md)下载并校验 MPDD，解压后应能找到 data/raw/mpdd/bracket_black/train_good/000.png。
2. 从 [Release](https://github.com/Totheinfinity66y/mpdd-qwen3vl-qc/releases/tag/lora-v1.0) 将 lora-cot_generic.zip 放入 archives/。只在本地保存权重。
3. 执行下列命令。若已运行 CPU 核对，可以跳过 prepare.py。

```bash
python bonus/prepare.py
python -m pip install -r bonus/requirements.txt bitsandbytes==0.49.2
hf download Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --local-dir models/Qwen3-VL-4B-Instruct
python bonus/release.py archives --styles cot_generic
python bonus/series.py check --styles cot_generic
python bonus/series.py train --styles cot_generic --nf4 --micro 1 --temperature 1.2 --steps 96 --reward-mode combined --out runs/control
python bonus/release.py archives --styles cot_generic --runs runs/control
python bonus/series.py train --styles cot_generic --nf4 --micro 1 --temperature 1.2 --steps 96 --reward-mode grounded --out runs/location
python bonus/release.py archives --styles cot_generic --runs runs/location
```

每次使用空输出目录。先核对两组 cot_generic/sft.json 的预测一致，再对比 comparison.csv、diagnostics.csv 以及分支目录下的 paired.csv、by_class.csv、verification.json。若需三分支原奖励基准，另备其余两个适配器，用不带 --styles 的 release.py、check 和 combined 训练命令，另选输出目录。直接回答没有位置文本，无需重复做位置奖励实验。

课程提交时保留报告、前后预测与指标、data/sft 下的 VQA JSON 和各次训练自动生成的 trainer/trainer_state.json。短测原日志在交接包的 02_实验记录/evidence 各分支目录。请区分历史基准、短测和新跑的正式结果。
