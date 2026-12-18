# 运行说明：在 RTX 5070 上跑 ResNet-18 微调实验

按顺序执行，每一步都有"检查点"，结果不符合就先停下来在群里说一声，不要改代码绕过。

## 背景

- 项目：MO106 蘑菇物种分类（106 类，29,100 张图），课程项目，目标是"中等水平"，不追求极致调参。
- 仓库：https://github.com/beiwei251/mushroom-resnet18-baseline
- **Baseline（已训练好，不需要重训）：** 组员训练的冻结主干 ResNet-18，只训练最后一层，15 个 epoch，lr 1e-3，seed 42。测试集 accuracy 0.5929，macro-F1 0.5838，weighted-F1 0.5924。checkpoint 发布在 Release v1.0.0。
- **本次要做：** 在 `fine-tune` 分支上，用同一个 ImageNet 预训练 ResNet-18 做全网络微调（迁移学习，不是从头训练），并和 baseline 在同一个测试集上对比。
- 微调设置（`src/config.py`）：25 epoch，batch 64，AdamW，主干 lr 1e-4、分类头 ×10，2 epoch 线性 warmup + 余弦衰减，label smoothing 0.1，AMP 混合精度，每个 epoch 打乱训练顺序，按验证集 macro-F1 选 checkpoint。

## 0. 获取代码

如果 `fine-tune` 分支已推送到 GitHub：

```bash
git clone https://github.com/beiwei251/mushroom-resnet18-baseline.git
cd mushroom-resnet18-baseline
git checkout fine-tune
```

如果还没推送，用附带的 patch（`fine-tune.patch`）：

```bash
git clone https://github.com/beiwei251/mushroom-resnet18-baseline.git
cd mushroom-resnet18-baseline
git checkout -b fine-tune
git am /path/to/fine-tune.patch
```

**检查点：** `git log --oneline -3` 里能看到 fine-tune 分支的两个新提交。

## 1. 环境（RTX 5070 必须用 CUDA 12.8+ 版本的 PyTorch）

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

**检查点：** 输出 torch 版本 ≥ 2.7、`True`、`NVIDIA GeForce RTX 5070`。如果是 `False` 或报 "sm_120 is not compatible"，说明装的不是 cu128 版本，重装 torch，不要继续。

注意：不要用旧的 `torch==2.2.2`，它不支持 50 系显卡。

## 2. 数据和划分

数据集解压后目录形如 `MO106/<物种名>/<图片>`。下面用 `$DATA` 代表这个路径。

```bash
python -m src.main prepare --data-dir "$DATA"
```

**检查点：** 输出 `Found 106 classes and 29,100 images` 和 `20,370 train / 4,365 validation / 4,365 test`。数字不对就停下来说一声。

## 3. 下载 baseline checkpoint

```bash
mkdir -p checkpoints
curl -L -o checkpoints/resnet18_frozen_best.pth \
  https://github.com/beiwei251/mushroom-resnet18-baseline/releases/download/v1.0.0/resnet18_frozen_best.pth
```

## 4. 用新指标重新评估 baseline（同时验证划分是否和原来一致）

```bash
python -m src.main evaluate --data-dir "$DATA" \
  --checkpoint checkpoints/resnet18_frozen_best.pth --run-name frozen
```

**检查点（重要）：** 输出的 `frozen test: accuracy` 应该是 **0.5929**（和 README 里原结果一致）。
- 一致：说明划分和原 baseline 完全相同，继续。
- 不一致（比如差 1% 以上）：说明划分和组员当时的不同，baseline 的测试集被"看过"了。停下来说一声，请组员提供她原来的 `data/splits/*.csv`。

约 2 到 3 分钟。

## 5. 学习率小扫描

```bash
python -m src.main sweep --data-dir "$DATA"
```

4 个主干学习率（3e-5、1e-4、3e-4、1e-3）各训练 8 个 epoch，只看验证集 macro-F1，不碰测试集。结束时打印最佳学习率和下一步命令，汇总在 `results/sweep/sweep_summary.csv`。

预计 15 到 30 分钟。看第一个 epoch 打印的秒数，乘以 32 就是总时间。

## 6. 正式微调

用第 5 步选出的学习率（下面以 1e-4 为例）：

```bash
python -m src.main train --data-dir "$DATA" --mode finetune --learning-rate 1e-4
```

25 个 epoch，预计 12 到 25 分钟。训练结束后会自动在测试集上评估一次，并生成 top-5、Unsure、热力图、最易混淆 10 对等结果。

## 7. 生成对比报告

```bash
python -m src.main compare --runs frozen finetune
```

输出在 `results/comparison/comparison.md`。

然后生成报告用图（`results/figures/`）和 Grad-CAM 示例：

```bash
python -m src.plots --data-dir "$DATA"
python -m src.gradcam --data-dir "$DATA"
```

## 7b. 后续实验：320 分辨率、TTA、集成、重复图检查

```bash
# 320 分辨率微调，其他设置不变（5070 上约 97 秒一轮，共约 41 分钟）
python -m src.main train --data-dir "$DATA" --mode finetune --learning-rate 3e-4 \
  --image-size 320 --run-name finetune_320 --num-workers 4

# TTA（原图和水平翻转取平均）。evaluate 会把 Unsure 阈值写回 checkpoint，所以先复制一份
cp checkpoints/resnet18_finetune_best.pth checkpoints/resnet18_finetune_tta_eval.pth
python -m src.main evaluate --data-dir "$DATA" --tta \
  --checkpoint checkpoints/resnet18_finetune_tta_eval.pth --run-name finetune_tta
cp checkpoints/resnet18_finetune_320_best.pth checkpoints/resnet18_finetune_320_tta_eval.pth
python -m src.main evaluate --data-dir "$DATA" --tta \
  --checkpoint checkpoints/resnet18_finetune_320_tta_eval.pth --run-name finetune_320_tta

# 两个模型的概率取平均（只读已保存的 .npz，不需要 GPU）
python -m src.ensemble --runs finetune_tta finetune_320_tta --run-name ensemble_224_320_tta

# 测试集和训练集的近似重复图检查，并在去掉重复图的"干净子集"上重新算指标
python -m src.leakage --data-dir "$DATA"

# 指标柱状图加上最终模型
python -m src.plots --data-dir "$DATA" --final-run finetune_320_tta --final-label "Fine-tuned 320 + TTA"
```

`--augment trivial` 会额外改颜色和对比度，蘑菇分类很依赖颜色，所以最终结果没有用它。

## 8. 需要交回的结果

把下面的文件发回来（或 `git add -f` 后提交到 `fine-tune` 分支）：

- `data/splits/*.csv`、`data/splits/classes.json`（划分文件，以后要提交到仓库）
- `results/comparison/` 整个文件夹
- `results/frozen_test_metrics.json`、`results/finetune_test_metrics.json`
- `results/frozen_unsure.json`、`results/finetune_unsure.json`
- `results/*_test_confusion_heatmap.png`、`results/*_test_coverage_vs_accuracy.png`
- `results/finetune_training_history.csv`、`results/finetune_config.json`
- `results/sweep/sweep_summary.csv`
- 第 4 步和第 6 步的终端输出

checkpoint（`checkpoints/resnet18_finetune_best.pth`，约 45MB）不要提交到 git，可以之后传到 GitHub Release。

## 常见问题

- **每个 epoch 很慢（超过 2 分钟）：** 多半是数据加载慢。把数据放到 SSD，试 `--num-workers 8` 或 `--num-workers 12`。Windows 上默认已经是 4 个 worker；如果报 WinError 1455（页面文件太小），再调小 `--num-workers` 或调大页面文件。
- **显存不足：** 加 `--batch-size 32`。
- **loss 变成 nan：** 加 `--no-amp` 重跑并在群里说一声。
- **不要加 `--no-pretrained`**，那会从头训练，不是我们要的实验。

## 总时间预估

环境 10 分钟 + 评估 baseline 3 分钟 + 扫描 15 到 30 分钟 + 微调 12 到 25 分钟 + 对比 1 分钟，**合计约 45 到 70 分钟**（估算，未在 5070 上实测）。
