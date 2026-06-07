#!/usr/bin/env python
"""
Build the bundled sample dataset (examples/sample_data.csv) by subsetting a full
RELIABLE-BA dataset.

The committed sample is a small slice of real PDBbind complexes, so you normally do
NOT need to run this. It is provided to document how the sample was produced and to
let you regenerate / enlarge it from your own full dataset.

Usage (from the repository root):
    python examples/generate_sample_data.py --source path/to/full_dataset.csv \
        --smi_dir path/to/pdbbind_structures   # optional: adds a SMILES column

Complex IDs are taken from the split-list files in ``data/`` so the resulting sample
works with the default file-based split (no extra flags needed). The committed sample
also carries a SMILES column (added via --smi_dir) for illustration; the pipeline
itself does not read SMILES.
"""
import argparse
import os
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(REPO_ROOT, 'examples', 'sample_data.csv')

# Only the documented schema is kept (extra columns in the full file are dropped).
CORE_COLS = ['ComplexID', 'Binding_Affinity',
             'GNINA_Affinity', 'BIND_pIC50', 'flowdock_score', 'DynamicBind_score']

# Parseable affinity units (keeps the demo clean; skips inequalities and odd units).
CLEAN_UNIT = r'^(?:kd|ki|ic50)=[0-9.]+(?:nm|um|mm|pm|m)$'


def split_ids(rel_path):
    path = os.path.join(REPO_ROOT, rel_path)
    return set(pd.read_csv(path, header=None).iloc[:, 0].astype(str).str.lower())


def main():
    ap = argparse.ArgumentParser(description="Carve examples/sample_data.csv from a full dataset.")
    ap.add_argument('--source', default='pdbbind_descriptors_with_experts_and_binding.csv',
                    help='Path to the full dataset CSV to subset from')
    ap.add_argument('--n_train', type=int, default=100)
    ap.add_argument('--n_valid', type=int, default=25)
    ap.add_argument('--n_test', type=int, default=25)
    ap.add_argument('--round', type=int, default=5,
                    help='Decimal places to round embeddings to (keeps file size small)')
    ap.add_argument('--smi_dir', default=None,
                    help='Optional PDBbind structures dir (containing <code>/<code>_ligand.smi). '
                         'If given, a SMILES column is added by looking up each ComplexID.')
    args = ap.parse_args()

    cols = pd.read_csv(args.source, nrows=0).columns.tolist()
    emb_cols = [c for c in cols if c.startswith('Emb_')]
    df = pd.read_csv(args.source, usecols=CORE_COLS + emb_cols)[CORE_COLS + emb_cols]

    cid = df['ComplexID'].astype(str).str.lower()
    ba = df['Binding_Affinity'].astype(str).str.lower()
    clean = ba.str.fullmatch(CLEAN_UNIT)

    parts = []
    for name, rel, n in [('train', 'data/train_pdbs.csv', args.n_train),
                         ('valid', 'data/validation_pdbs.csv', args.n_valid),
                         ('test', 'data/test_pdbs.csv', args.n_test)]:
        sub = df[cid.isin(split_ids(rel)) & clean].head(n)
        print(f"{name}: {len(sub)} complexes")
        parts.append(sub)

    out = pd.concat(parts, ignore_index=True)
    out[emb_cols] = out[emb_cols].round(args.round)

    # Optionally add a SMILES column from PDBbind ligand .smi files, placed up front.
    if args.smi_dir:
        import glob
        code2smi = {}
        for p in glob.glob(os.path.join(args.smi_dir, '**', '*_ligand.smi'), recursive=True):
            code = os.path.basename(p).replace('_ligand.smi', '').lower()
            with open(p) as fh:
                code2smi[code] = fh.readline().split('\t')[0].strip()
        out['SMILES'] = out['ComplexID'].astype(str).str.lower().map(code2smi)
        n_missing = out['SMILES'].isna().sum()
        if n_missing:
            print(f"  Warning: no SMILES found for {n_missing} complexes")
        out = out[['ComplexID', 'SMILES', 'Binding_Affinity']
                  + [c for c in out.columns if c not in ('ComplexID', 'SMILES', 'Binding_Affinity')]]

    out.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH}: {out.shape[0]} complexes x {out.shape[1]} columns "
          f"({len(emb_cols)}-dim embeddings, {os.path.getsize(OUT_PATH)/1e6:.2f} MB)")


if __name__ == '__main__':
    main()
