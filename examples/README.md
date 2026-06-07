# Example: end-to-end RELIABLE-BA run

A self-contained demo that trains a model, runs inference, and analyzes
uncertainty on a small sample dataset.

> `sample_data.csv` is a small slice of real PDBbind complexes (150 total) carved
> from the full RELIABLE-BA dataset. It is small enough to train in seconds on CPU
> and is meant to demonstrate the pipeline and the expected CSV format — it is far
> too small to produce a useful model.

## Run it

From the repository root:

```bash
bash examples/run_example.sh
```

This runs all three modes and writes everything under `examples/output/`:

| Step | Command | Output |
| --- | --- | --- |
| Train | `main.py train ... --save_dir examples/output` | `best_MoNIG_emb.pt`, `best_MoNIG_emb_norm_stats.npz` |
| Infer | `main.py infer ...` | `sample_predictions.csv` |
| Analyze | `main.py analyze ...` | `sample_uncertainty_figures/*.png` |

Training runs for 20 epochs on CPU and finishes in well under a minute.

## Files

- `sample_data.csv` — the bundled sample (100 train / 25 valid / 25 test real
  PDBbind complexes, with `SMILES`, true `Binding_Affinity`, the four engine scores,
  and 704-dim embeddings). Complex IDs come from `data/`, so the default file-based
  split works with no extra flags. (`SMILES` is included for illustration; the
  pipeline itself does not read it.)
- `generate_sample_data.py` — documents how the sample was carved from the full
  dataset; run `python examples/generate_sample_data.py --source <full_dataset.csv>`
  to regenerate or enlarge it.
- `generate_embeddings.py` — turns raw inputs (SMILES + a protein structure) into the
  `Emb_*` columns the pipeline needs. See "Preparing your own data" below.
- `run_example.sh` — the end-to-end driver.
- `output/` — generated artifacts (git-ignored).

## Preparing your own data

The pipeline trains on a single CSV that contains, per protein–ligand pair:

| Column | What it is |
| --- | --- |
| `ComplexID` | A unique id per row (used for train/val/test splits) |
| `Binding_Affinity` | The **true** measured affinity, e.g. `Kd=19nM`, `Ki=6.7uM`, `IC50=5.2mM` |
| one column per engine | Your **engine predictions**, e.g. `GNINA_Affinity`, `BIND_pIC50`, `flowdock_score`, `DynamicBind_score` |
| `Emb_0 … Emb_N` | The molecular/protein **embedding** for the pair |

You provide the first three groups yourself: per ligand, a `ComplexID`, its **SMILES**,
the measured **affinity**, and one **engine-prediction** column per engine.

The `Emb_*` columns can come from **any** embedding method — the only hard requirement
is that you use the **same method for both training and inference**. The model just reads
whatever `Emb_*` columns are present.

As a reference recipe, `examples/generate_embeddings.py` builds 704-D embeddings
(ChemBERTa ligand + ESM2 protein) for the **single-target** case — one protein, many
ligands, e.g. a virtual screen:

```bash
# Optional preprocessing for the single-target case (needs extra deps)
pip install transformers biopython
python examples/generate_embeddings.py \
  --input_csv  my_ligands.csv \   # has: ComplexID, SMILES, Binding_Affinity, engine cols
  --protein_pdb my_target.pdb \
  --output_csv my_dataset.csv \
  --smiles_col SMILES
```

It concatenates a ligand embedding (ChemBERTa) with the target's protein embedding (ESM2)
into `Emb_0 … Emb_703`, preserving all your other columns. It applies one protein PDB to
every ligand; for multiple targets, run it once per target (each with its own PDB and that
target's ligands) and concatenate the output rows.

> The bundled `sample_data.csv` is **not** produced by this script — it uses precomputed
> multi-target PDBbind embeddings (every complex has a different protein). It's here to
> demonstrate the train/infer/analyze pipeline, not the embedding step.

Then train on the resulting CSV (use `--engine_cols` if your engine columns differ from
the defaults):

```bash
python main.py train --csv_path my_dataset.csv --model_type MoNIG \
  --engine_cols GNINA_Affinity BIND_pIC50 flowdock_score DynamicBind_score
```

`generate_embeddings.py` produces **704-D** embeddings by default (384-D ligand + 320-D
protein). The model builds its input layer from whatever `Emb_*` columns are in your
training CSV, so a different width works too — but **inference must use the same
embedding width the model was trained on** (the bundled sample and any pretrained
checkpoints are 704-D).
