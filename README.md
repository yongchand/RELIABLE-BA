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
reliability-aware **Mixture of Normal-Inverse-Gamma (MoNIG)** model. For every protein–ligand complex it
produces a binding-affinity prediction together with calibrated epistemic and aleatoric
uncertainty, plus per-engine reliability. We can also get aggregated binding affinity across engines.

# Installation

```bash
conda create -n reliable-ba python=3.10
conda activate reliable-ba
pip install -r requirements.txt
```

# Usage

> **Quick demo:** `bash examples/run_example.sh` runs the full train → infer → analyze
> pipeline on a small bundled sample dataset. See [`examples/`](examples/).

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
| `ComplexID` | Unique complex identifier (used for train/val/test splits) |
| `Binding_Affinity` | The **true** measured affinity, e.g. `Kd=19nM`, `Ki=6.7uM` |
| `GNINA_Affinity`, `BIND_pIC50`, `flowdock_score`, `DynamicBind_score` | The **engine predictions** |
| `Emb_0` … `Emb_N` | Molecular/protein embedding vector |

**What you prepare:** a `ComplexID`, the ligand **SMILES**, the **true affinity**, and one
**engine-prediction** column per docking engine. The `Emb_*` columns can come from any
embedding method (just use the **same one for train and infer**). As a reference recipe for
the single-target case, `examples/generate_embeddings.py` builds them from SMILES + a
protein structure:

```bash
pip install transformers biopython   # extra deps, only for this step
python examples/generate_embeddings.py \
  --input_csv ligands.csv --protein_pdb target.pdb --output_csv dataset.csv
```

See [`examples/`](examples/#preparing-your-own-data) for the full data-prep walkthrough.

The engines above are the default. To use a different set or number of engines,
pass `--engine_cols COL1 COL2 ...` (with column names from your CSV) to both `train`
and `infer` — the model adapts to however many you provide.

The train/validation/test split is defined by the ID lists in `data/`. If those files are
absent, an automatic split by `ComplexID` is derived from `--split_ratios` and `--seed`
(see `python main.py train --help`).

# Engines

The engine-prediction columns come from four external docking/affinity tools:

| Engine | Repository |
| --- | --- |
| GNINA | https://github.com/gnina/gnina |
| BIND | https://github.com/Chokyotager/BIND |
| FlowDock | https://github.com/BioinfoMachineLearning/FlowDock |
| DynamicBind | https://github.com/luwei0917/DynamicBind |

You generate these predictions with the tools above and place them in the engine-score
columns of your input CSV. **Step-by-step instructions for running each engine will be
included in a future version of this repository.**

# License

MIT License