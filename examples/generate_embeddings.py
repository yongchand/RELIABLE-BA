#!/usr/bin/env python3
"""
Generate molecular + protein embeddings for RELIABLE-BA.

Given a single protein target (a PDB structure) and a table of ligands (SMILES +
engine scores + binding affinity), this produces the ``Emb_0 ... Emb_{D-1}`` columns
that ``main.py train/infer`` expect. Each row's embedding is the concatenation of a
ligand embedding (ChemBERTa, 384-D) and the protein embedding (ESM2, 320-D) = 704-D
by default. All original columns are preserved in the output.

This is a *preprocessing* step and needs two extra dependencies that are not in
requirements.txt (they are heavy and only needed here):

    pip install transformers biopython

Example:
    python examples/generate_embeddings.py \
        --input_csv  ligands.csv \
        --protein_pdb target.pdb \
        --output_csv dataset.csv \
        --smiles_col SMILES

The input CSV should contain at least: a SMILES column, your engine-score columns,
a `Binding_Affinity` column, and a `ComplexID` column (used for train/val/test
splits). Everything except the embeddings is passed through unchanged.

Note: this assumes one protein target for all ligands (the typical single-target
screening setup). For multiple targets, run it once per target and concatenate.
"""
import argparse
import sys

import numpy as np
import pandas as pd
import torch


def _lazy_imports():
    """Import the heavy optional deps with a helpful message if they're missing."""
    try:
        from transformers import AutoTokenizer, AutoModel
    except ImportError:
        sys.exit("Missing dependency 'transformers'. Install the embedding extras:\n"
                 "    pip install transformers biopython")
    try:
        from Bio.PDB import PDBParser, PPBuilder
    except ImportError:
        sys.exit("Missing dependency 'biopython'. Install the embedding extras:\n"
                 "    pip install transformers biopython")
    return AutoTokenizer, AutoModel, PDBParser, PPBuilder


def ligand_embedding(smiles, tokenizer, model, device):
    inputs = tokenizer(smiles, return_tensors="pt", truncation=True).to(device)
    with torch.no_grad():
        out = model(**inputs)
    return out.last_hidden_state.mean(dim=1).cpu().numpy().flatten()


def protein_embedding(pdb_path, tokenizer, model, device, max_len, PDBParser, PPBuilder):
    structure = PDBParser(QUIET=True).get_structure("prot", pdb_path)
    seq = "".join(str(pp.get_sequence()) for pp in PPBuilder().build_peptides(structure))
    if not seq:
        raise ValueError(f"No protein sequence could be extracted from {pdb_path}")
    seq = seq[:max_len]
    inputs = tokenizer(seq, return_tensors="pt", truncation=True).to(device)
    with torch.no_grad():
        out = model(**inputs)
    return out.last_hidden_state.mean(dim=1).cpu().numpy().flatten()


def main():
    ap = argparse.ArgumentParser(description="Generate ChemBERTa+ESM2 embeddings for RELIABLE-BA.")
    ap.add_argument('--input_csv', required=True, help='Ligand table (SMILES + engine scores + affinity)')
    ap.add_argument('--protein_pdb', required=True, help='Protein structure (PDB) for the target')
    ap.add_argument('--output_csv', required=True, help='Where to write the embeddings CSV')
    ap.add_argument('--smiles_col', default='SMILES', help='SMILES column name (default: SMILES)')
    ap.add_argument('--ligand_model', default='DeepChem/ChemBERTa-77M-MTR',
                    help='HuggingFace ligand model (default: ChemBERTa-77M-MTR, 384-D)')
    ap.add_argument('--protein_model', default='facebook/esm2_t6_8M_UR50D',
                    help='HuggingFace protein model (default: ESM2 t6 8M, 320-D)')
    ap.add_argument('--max_protein_len', type=int, default=1024, help='Max protein residues (ESM2 limit)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    AutoTokenizer, AutoModel, PDBParser, PPBuilder = _lazy_imports()

    df = pd.read_csv(args.input_csv)
    if args.smiles_col not in df.columns:
        sys.exit(f"SMILES column '{args.smiles_col}' not found. Columns: {list(df.columns)}")
    for expected in ('ComplexID', 'Binding_Affinity'):
        if expected not in df.columns:
            print(f"  Warning: '{expected}' column not found -- you will need it for "
                  f"train/infer. Embeddings will still be generated.")
    print(f"Loaded {len(df)} ligands from {args.input_csv}")

    print(f"Loading models on {args.device} ...")
    chem_tok = AutoTokenizer.from_pretrained(args.ligand_model)
    chem_model = AutoModel.from_pretrained(args.ligand_model).to(args.device).eval()
    prot_tok = AutoTokenizer.from_pretrained(args.protein_model)
    prot_model = AutoModel.from_pretrained(args.protein_model).to(args.device).eval()

    print("Computing protein embedding ...")
    prot_emb = protein_embedding(args.protein_pdb, prot_tok, prot_model,
                                 args.device, args.max_protein_len, PDBParser, PPBuilder)

    rows = []
    for i, row in df.iterrows():
        try:
            lig_emb = ligand_embedding(str(row[args.smiles_col]), chem_tok, chem_model, args.device)
            combined = np.concatenate([lig_emb, prot_emb])
            out_row = row.to_dict()
            out_row.update({f"Emb_{j}": float(v) for j, v in enumerate(combined)})
            rows.append(out_row)
        except Exception as e:
            print(f"  Skipped row {i} (SMILES={row.get(args.smiles_col)!r}): {e}")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.output_csv, index=False)
    emb_dim = len([c for c in out_df.columns if c.startswith('Emb_')])
    print(f"\nSaved {len(out_df)} rows to {args.output_csv} "
          f"(shape {out_df.shape}, {emb_dim}-D embeddings).")
    print("This CSV is ready for: python main.py train --csv_path "
          f"{args.output_csv}")


if __name__ == "__main__":
    main()
