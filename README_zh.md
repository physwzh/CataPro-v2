# CataPro-v2

[English](README.md) | **中文**

CataPro-v2 根据酶序列和底物 SMILES 预测催化周转数（kcat）、米氏常数（Km）和催化效率（kcat/Km）。模型结合 ProtT5 蛋白质嵌入、MolT5 底物嵌入和 MACCS 指纹，并通过**以酶–底物组为中心的突变效应残差**学习同组突变体之间的动力学差异。

对 kcat 和 Km，模型将冻结的绝对值预测与可训练的残差修正相加：

```text
out = out_abs(x) + scale · tanh(delta(x − group_mean(x)))
scale = delta_max · sigmoid(gate)
```

kcat/Km 模型将预测的 log₁₀ kcat 与 log₁₀ Km 之差和独立的融合预测结合，再加上该任务的有界残差修正。CataPro-v2 使用 RMSE 和成对 hinge 排序损失进行微调。

<img src="models/fig1_architecture.png" alt="CataPro-v2 模型架构">

## 1. 创建 CataPro-v2 环境

```bash
conda create -n catapro-v2 -c conda-forge python=3.9 rdkit numpy pandas scipy scikit-learn sentencepiece
conda activate catapro-v2
pip install torch transformers
```

下载以下预训练编码器的模型权重和分词器文件，并放到对应位置：

| 编码器 | 用途 | 放置位置 |
|---|---|---|
| [ProtT5](https://huggingface.co/Rostlab/prot_t5_xl_uniref50) | 酶序列编码（1024 维） | `models/prot_t5_xl_uniref50/` |
| [MolT5](https://huggingface.co/laituan245/molt5-base-smiles2caption) | 底物 SMILES 编码（768 维） | `models/molt5-base-smiles2caption/` |

在仓库根目录下载这两个模型仓库（需要安装 Git LFS）：

```bash
git lfs install
git clone https://huggingface.co/Rostlab/prot_t5_xl_uniref50 models/prot_t5_xl_uniref50
git clone https://huggingface.co/laituan245/molt5-base-smiles2caption models/molt5-base-smiles2caption
```

两个编码器目录由 `.gitignore` 排除。推理从 `finetune/train/` 加载微调权重；`models/` 下的三个任务权重目录用于初始化训练。

## 2. 仓库结构

```text
CataPro-v2/
├── README.md
├── README_zh.md
├── LICENSE
├── models/
│   ├── fig1_architecture.png
│   ├── kcat_models/              # kcat 的十折初始权重
│   ├── Km_models/                # Km 的十折初始权重
│   ├── act_models/               # kcat/Km 的十折初始权重
│   ├── prot_t5_xl_uniref50/      # 需单独下载
│   └── molt5-base-smiles2caption/ # 需单独下载
├── samples/
│   └── sample_inp.csv
├── inference/
│   ├── predict_v2.py             # 推理入口
│   └── utils.py                  # ProtT5、MolT5 和 MACCS 特征
└── finetune/
    ├── datasets/
    │   ├── kcat_mutant.csv
    │   ├── Km_mutant.csv
    │   └── kcat-over-Km_mutant.csv
    └── train/
        ├── common/               # 特征缓存、模型、损失函数及训练代码
        ├── run_training.py        # 读取逐折配置并启动训练
        ├── kcat/                 # 四种方法
        ├── Km/                   # 四种方法
        └── kcat_over_Km/         # CataPro-v2
```

`kcat/` 和 `Km/` 各含 `CataPro-v2/`、`dual-residual/`、`lambdarank/` 和 `single-stream/`。`kcat_over_Km/` 提供 `CataPro-v2/`。每个方法目录都有 `train.sh` 和 `fold0/` 至 `fold9/`；每折包含 `model.pth` 和 `run_config.json`。仓库共提供 **90 份微调权重**和 **30 份初始权重**。

## 3. 使用

### 3.1 准备输入文件

输入 CSV 需要保留第一列索引，格式见 [samples/sample_inp.csv](samples/sample_inp.csv)。其余列为酶标识 `Enzyme_id`、野生型或突变体名称 `type`、对应的完整蛋白质序列 `sequence` 和底物 `smiles`。

| Enzyme_id | type | sequence（仅展示前缀） | smiles |
|---|---|---|---|
| P10632 | wild | MEPFVVLVLCLSFMLLFSLWRQSCRR… | CCCCCC=CCC=CCC=CCC=CCCCC(=O)O |
| P10632 | V181I | MEPFVVLVLCLSFMLLFSLWRQSCRR… | CCCCCC=CCC=CCC=CCC=CCCCC(=O)O |
| P10632 | I331T | MEPFVVLVLCLSFMLLFSLWRQSCRR… | CCCCCC=CCC=CCC=CCC=CCCCC(=O)O |

示例文件包含细胞色素 P450 2C8（P10632）的野生型和四个单点突变体。一个 CSV 可以包含不同的酶和底物，推理按 `Enzyme_id` 和 `smiles` 的组合分组，每组独立计算特征均值。

- 同一酶的野生型和突变体使用相同的 `Enzyme_id`，`sequence` 填各自的完整序列；不同酶使用不同 ID。
- `smiles` 按字符串分组，不会自动将等价写法归一化。同一底物请统一使用完全相同的 SMILES。
- 每组均值由本次输入文件中该组的全部行计算。需要一起比较的突变体应放在同一个文件中；增删组内样本或拆分文件可能改变该组预测。可以不包含野生型。
- 组内只有一行时，残差通路的输入是零向量。残差网络仍会被执行，修正值不保证为零。

### 3.2 运行推理

在仓库根目录运行：

```bash
python inference/predict_v2.py \
    -inp_fpath samples/sample_inp.csv \
    -out_fpath catapro_v2_predict_score.csv \
    -model_dpath models \
    -device cpu
```

GPU 推理可使用 `-device cuda:0`。脚本从 `finetune/train/<任务>/CataPro-v2/fold0/` 加载三个任务的权重。输出是下列 CSV 列，预测值均为 log₁₀ 尺度：

```text
fasta_id, smiles, pred_log10[kcat(s^-1)], pred_log10[Km(M)], pred_log10[kcat/Km(s^-1 M^-1)]
```

### 3.3 运行微调

```bash
bash finetune/train/kcat/CataPro-v2/train.sh --fold 0 --device cuda:0
```

将 `--fold 0` 换为 `--all-folds` 可依次训练十折。入口读取每折的配置，首次运行会从 CSV 和编码器生成特征缓存。输出默认写入 `finetune/runs/<任务>/<方法>/foldN/`，可用 `--output-root` 修改。kcat/Km 微调使用相同折号的 kcat 和 Km 权重；使用自己训练的两组权重时，可传入 `--dependency-root finetune/runs`。

## 联系

wangzh336699@gmail.com
