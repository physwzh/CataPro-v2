# CataPro-v2

**English** | [中文](README_zh.md)

CataPro-v2 predicts enzyme turnover (kcat), the Michaelis constant (Km), and catalytic efficiency (kcat/Km) from an enzyme sequence and substrate SMILES. It combines ProtT5 protein embeddings, MolT5 substrate embeddings, and MACCS fingerprints. A residual stream learns kinetic differences among variants of the same enzyme–substrate pair.

For kcat and Km, the model adds a trainable residual correction to a frozen absolute prediction:

```text
out = out_abs(x) + scale · tanh(delta(x − group_mean(x)))
scale = delta_max · sigmoid(gate)
```

The kcat/Km model combines the difference between predicted log₁₀ kcat and log₁₀ Km with a separate fusion prediction and adds its own bounded residual correction. Fine-tuning uses RMSE and a pairwise hinge ranking loss.

<img src="models/fig1_architecture.png" alt="CataPro-v2 model architecture">

## 1. Set up the environment

```bash
conda create -n catapro-v2 -c conda-forge python=3.9 rdkit numpy pandas scipy scikit-learn sentencepiece
conda activate catapro-v2
pip install torch transformers
```

Download the model and tokenizer files for the two pretrained encoders:

| Encoder | Purpose | Location |
|---|---|---|
| [ProtT5](https://huggingface.co/Rostlab/prot_t5_xl_uniref50) | Enzyme sequence encoding (1024 dimensions) | `models/prot_t5_xl_uniref50/` |
| [MolT5](https://huggingface.co/laituan245/molt5-base-smiles2caption) | Substrate SMILES encoding (768 dimensions) | `models/molt5-base-smiles2caption/` |

Download both model repositories from the repository root (requires Git LFS):

```bash
git lfs install
git clone https://huggingface.co/Rostlab/prot_t5_xl_uniref50 models/prot_t5_xl_uniref50
git clone https://huggingface.co/laituan245/molt5-base-smiles2caption models/molt5-base-smiles2caption
```

The encoder directories are excluded by `.gitignore`. Inference loads the fine-tuned checkpoints from `finetune/train/`. The three task-specific checkpoint directories under `models/` provide the training initialization weights.

## 2. Repository layout

```text
CataPro-v2/
├── README.md
├── README_zh.md
├── LICENSE
├── models/
│   ├── fig1_architecture.png
│   ├── kcat_models/              # Initial weights for ten kcat folds
│   ├── Km_models/                # Initial weights for ten Km folds
│   ├── act_models/               # Initial weights for ten kcat/Km folds
│   ├── prot_t5_xl_uniref50/      # Download separately
│   └── molt5-base-smiles2caption/ # Download separately
├── samples/
│   └── sample_inp.csv
├── inference/
│   ├── predict_v2.py             # Inference entry point
│   └── utils.py                  # ProtT5, MolT5 and MACCS features
└── finetune/
    ├── datasets/
    │   ├── kcat_mutant.csv
    │   ├── Km_mutant.csv
    │   └── kcat-over-Km_mutant.csv
    └── train/
        ├── common/               # Feature cache, models, losses and trainer
        ├── run_training.py        # Launches training with per-fold settings
        ├── kcat/                 # Four methods
        ├── Km/                   # Four methods
        └── kcat_over_Km/         # CataPro-v2
```

The `kcat/` and `Km/` directories each include `CataPro-v2/`, `dual-residual/`, `lambdarank/`, and `single-stream/`. The `kcat_over_Km/` directory provides `CataPro-v2/`. Each method has a `train.sh` launcher and directories `fold0/` through `fold9/`, each containing `model.pth` and `run_config.json`. The repository contains **90 fine-tuned checkpoints** and **30 initial checkpoints**.

## 3. Usage

### 3.1 Prepare the input

Keep an index as the first CSV column, as in [samples/sample_inp.csv](samples/sample_inp.csv). The other columns are `Enzyme_id`, `type` (the variant label), `sequence` (the full protein sequence of that variant), and `smiles`.

| Enzyme_id | type | sequence (prefix only) | smiles |
|---|---|---|---|
| P10632 | wild | MEPFVVLVLCLSFMLLFSLWRQSCRR… | CCCCCC=CCC=CCC=CCC=CCCCC(=O)O |
| P10632 | V181I | MEPFVVLVLCLSFMLLFSLWRQSCRR… | CCCCCC=CCC=CCC=CCC=CCCCC(=O)O |
| P10632 | I331T | MEPFVVLVLCLSFMLLFSLWRQSCRR… | CCCCCC=CCC=CCC=CCC=CCCCC(=O)O |

The sample contains the wild type and four single mutants of cytochrome P450 2C8 (P10632). One CSV can contain different enzymes and substrates. Inference groups rows by the combination of `Enzyme_id` and `smiles` and computes a separate feature mean for each group.

- Use the same `Enzyme_id` for the wild type and mutants of one enzyme, and supply each variant's full sequence. Use distinct IDs for different enzymes.
- Grouping uses the SMILES string as written; equivalent SMILES are not normalized. Use exactly the same representation for the same substrate.
- Each group mean uses all rows in that group in the current input file. Put variants to be compared in the same file. Adding or removing variants or splitting them across files can change predictions. A wild-type row is not required.
- A group with one row receives a zero vector as input to the residual stream. The residual network still runs, and its correction is not guaranteed to be zero.

### 3.2 Run inference

From the repository root:

```bash
python inference/predict_v2.py \
    -inp_fpath samples/sample_inp.csv \
    -out_fpath catapro_v2_predict_score.csv \
    -model_dpath models \
    -device cpu
```

Use `-device cuda:0` for GPU inference. The script loads the three checkpoints from `finetune/train/<task>/CataPro-v2/fold0/`. Predictions are in log₁₀ units, with the following output columns:

```text
fasta_id, smiles, pred_log10[kcat(s^-1)], pred_log10[Km(M)], pred_log10[kcat/Km(s^-1 M^-1)]
```

### 3.3 Run fine-tuning

```bash
bash finetune/train/kcat/CataPro-v2/train.sh --fold 0 --device cuda:0
```

Use `--all-folds` to train all ten folds. The launcher reads each fold's configuration. On the first run, the trainer builds the feature cache from the CSV and encoders. Outputs go to `finetune/runs/<task>/<method>/foldN/` by default. Use `--output-root` to select another location. Fine-tuning kcat/Km uses kcat and Km checkpoints from the same fold. To use checkpoints you trained, pass `--dependency-root finetune/runs`.

## Contact

wangzh336699@gmail.com
