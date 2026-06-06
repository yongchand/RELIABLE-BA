<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/reliable_ba_logo_dark.png">
    <img src="assets/reliable_ba_logo.png" width="520" alt="RELIABLE-BA" />
  </picture>
</p>

<p align="center">
  <strong>Reliable binding-affinity prediction by fusing multiple docking engines with calibrated uncertainty</strong>
</p>

<p align="center">
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License">
  </a>
</p>

---

RELIABLE-BA combines four docking engines (GNINA, BIND, FlowDock, DynamicBind) through a
**Mixture of Normal-Inverse-Gamma (MoNIG)** model. For every protein–ligand complex it
produces a binding-affinity prediction together with calibrated epistemic and aleatoric
uncertainty, plus per-engine reliability.

# Installation

### Conda

```bash
conda create -n reliable-ba python=3.10
conda activate reliable-ba
pip install -r requirements.txt
```

### Pip

```bash
pip install -r requirements.txt
```

# Usage

RELIABLE-BA is driven through `main.py` with three modes: `train`, `infer`, and `analyze`.

```bash
# 1. Train a model on your dataset
python main.py train --csv_path your_data.csv --model_type MoNIG

# 2. Run inference (writes per-engine + aggregated predictions and uncertainties)
python main.py infer \
  --model_path saved_models/best_MoNIG_emb.pt \
  --csv_path your_data.csv \
  --split test \
  --output_path results.csv

# 3. Analyze and plot the uncertainty
python main.py analyze --csv results.csv --output_prefix results_uncertainty
```

### Input data

The input CSV needs the following columns:

| Column | Description |
| --- | --- |
| `ComplexID` | Unique complex identifier |
| `Binding_Affinity` | Affinity string, e.g. `Kd=19nM`, `Ki=6.7uM`|
| `GNINA_Affinity`, `BIND_pIC50`, `flowdock_score`, `DynamicBind_score` | The four engine scores |
| `Emb_0` … `Emb_N` | Molecular/protein embedding vector |

The train/validation/test split is defined by the ID lists in `data/`. If those files are
absent, an automatic split by `ComplexID` is derived from `--split_ratios` and `--seed`
(see `python main.py train --help`).

# License

MIT License