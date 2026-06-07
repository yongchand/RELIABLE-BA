import os
import numpy as np
import pandas as pd
from torch.utils.data.dataset import Dataset
import torch
import re


# Default engine (expert) score columns, in order. Override via --engine_cols to use
# a different set/number of engines -- the model adapts to however many are provided.
DEFAULT_ENGINE_COLS = [
    'GNINA_Affinity',
    'BIND_pIC50',
    'flowdock_score',
    'DynamicBind_score',
]

# Suffixes stripped to turn an engine column into a short display name
# (e.g. 'GNINA_Affinity' -> 'GNINA'). Unknown columns are shown verbatim.
_ENGINE_NAME_SUFFIXES = ('_Affinity', '_pIC50', '_score', '_prediction', '_pred')


def engine_display_name(col):
    """Short, human-readable name for an engine score column."""
    for suffix in _ENGINE_NAME_SUFFIXES:
        if col.endswith(suffix):
            return col[:-len(suffix)]
    return col


def engine_display_names(cols):
    """Display names for a list of engine score columns."""
    return [engine_display_name(c) for c in cols]


def load_pdb_ids(file_path):
    """Load complex/PDB IDs from a list file.

    Handles both a headerless single-column list (one ID per line) and a CSV
    with a 'name' column. Returns a list of IDs, or None if the file is missing.
    """
    if not file_path or not os.path.isfile(file_path):
        return None
    df = pd.read_csv(file_path, header=None)
    # Headerless single-column list (most common case)
    if len(df.columns) == 1 and str(df.iloc[0, 0]).lower() != 'name':
        return df.iloc[:, 0].astype(str).tolist()
    # File has a header row
    df = pd.read_csv(file_path)
    if 'name' in df.columns:
        return df['name'].astype(str).tolist()
    return df.iloc[:, 0].astype(str).tolist()


def resolve_split_ids(csv_path, train_ids_path=None, valid_ids_path=None,
                      test_ids_path=None, split_ratios=(0.8, 0.1, 0.1), seed=42):
    """Resolve train/valid/test complex-ID lists.

    If all three ID-list files exist, they are loaded as-is (a fixed, reproducible
    split). Otherwise a deterministic random split by ComplexID is derived from the
    CSV using ``split_ratios`` and ``seed`` -- this is fully determined by
    (csv_path, split_ratios, seed), so inference can reproduce the exact same test
    set that training used without persisting the split to disk.

    Returns (train_ids, valid_ids, test_ids).
    """
    train_ids = load_pdb_ids(train_ids_path)
    valid_ids = load_pdb_ids(valid_ids_path)
    test_ids = load_pdb_ids(test_ids_path)

    if train_ids is not None and valid_ids is not None and test_ids is not None:
        print(f"Using provided split files: {train_ids_path}, {valid_ids_path}, {test_ids_path}")
        return train_ids, valid_ids, test_ids

    # Fall back to a deterministic random split by ComplexID
    if abs(sum(split_ratios) - 1.0) > 1e-6:
        raise ValueError(
            f"--split_ratios must sum to 1.0, got {tuple(split_ratios)} (sum={sum(split_ratios):.4f})")
    if 'ComplexID' not in pd.read_csv(csv_path, nrows=0).columns:
        raise ValueError(f"CSV {csv_path} has no 'ComplexID' column; cannot auto-split.")

    unique_ids = sorted(set(str(c) for c in pd.read_csv(csv_path, usecols=['ComplexID'])['ComplexID'].values))
    rng = np.random.default_rng(seed)
    shuffled = [unique_ids[i] for i in rng.permutation(len(unique_ids))]

    n = len(shuffled)
    n_train = int(round(split_ratios[0] * n))
    n_valid = int(round(split_ratios[1] * n))
    train_ids = shuffled[:n_train]
    valid_ids = shuffled[n_train:n_train + n_valid]
    test_ids = shuffled[n_train + n_valid:]
    print(f"No split files found -- auto random split by ComplexID "
          f"(seed={seed}, ratios={tuple(split_ratios)}): "
          f"{len(train_ids)} train / {len(valid_ids)} valid / {len(test_ids)} test")
    return train_ids, valid_ids, test_ids


class DrugDiscoveryDatasetEmb(Dataset):
    """
    Dataset for drug discovery with expert scores and molecular embeddings.
    Uses explicit train/valid/test splits via PDB ID lists.
    """
    def __init__(self, csv_path, split='train', seed=42, normalization_stats=None,
                 train_pdb_ids=None, valid_pdb_ids=None, test_pdb_ids=None,
                 engine_cols=None):
        super(DrugDiscoveryDatasetEmb, self).__init__()

        # Load data
        df = pd.read_csv(csv_path)

        if split == 'train':
            print(f"Loaded CSV with {len(df)} rows and {len(df.columns)} columns")

        # Extract embedding columns (Emb_0 to Emb_703)
        emb_cols = [col for col in df.columns if col.startswith('Emb_')]
        if split == 'train':
            print(f"Found {len(emb_cols)} embedding dimensions")

        # Engine (expert) score columns, in order. Defaults to the four docking
        # engines; pass engine_cols to use a different set/number of engines.
        ordered_expert_cols = list(engine_cols) if engine_cols else list(DEFAULT_ENGINE_COLS)
        missing = [c for c in ordered_expert_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"Engine score column(s) not found in CSV: {missing}. "
                f"Requested engines: {ordered_expert_cols}. "
                f"Pass --engine_cols with column names present in your CSV."
            )
        self.expert_cols = ordered_expert_cols
        if split == 'train':
            print(f"Using {len(self.expert_cols)} engine columns (ordered): {self.expert_cols}")
        
        # Parse binding affinity labels and get valid indices
        labels, affinity_valid_mask = self._parse_affinity(df['Binding_Affinity'].values)
        
        # Filter out invalid samples (both affinity parsing and NaN expert scores)
        expert_nan_mask = ~df[self.expert_cols].isna().any(axis=1).values
        valid_mask = affinity_valid_mask & expert_nan_mask
        
        valid_indices = np.where(valid_mask)[0]
        if split == 'train':
            print(f"Valid samples: {len(valid_indices)} / {len(df)} ({len(valid_indices)/len(df)*100:.1f}%)")
        
        # Extract features for valid samples only
        embeddings = df[emb_cols].values[valid_indices].astype(np.float32)
        expert_scores = df[self.expert_cols].values[valid_indices].astype(np.float32)
        labels = labels[valid_mask]
        complex_ids = df['ComplexID'].values[valid_indices]
        
        # Get the PDB IDs for the requested split
        if split == 'train':
            pdb_ids = train_pdb_ids
        elif split == 'valid':
            pdb_ids = valid_pdb_ids
        elif split == 'test':
            pdb_ids = test_pdb_ids
        else:
            raise ValueError(f"Unknown split: {split}. Must be 'train', 'valid', or 'test'")
        
        if pdb_ids is None:
            raise ValueError(f"PDB IDs must be provided for {split} split")
        
        # Filter to only include PDBs that exist in this split
        pdb_set = set(str(pdb_id).lower() for pdb_id in pdb_ids)
        split_mask = np.array([str(cid).lower() in pdb_set for cid in complex_ids])
        
        if split == 'train':
            print(f"Split '{split}': requested {len(pdb_ids)} PDBs, found {np.sum(split_mask)} in data")
        
        # Apply filter
        embeddings = embeddings[split_mask]
        expert_scores = expert_scores[split_mask]
        labels = labels[split_mask]
        complex_ids = complex_ids[split_mask]
        
        if len(embeddings) == 0:
            raise ValueError(f"No samples found for {split} split")
        
        # Normalization
        if normalization_stats is not None:
            self.emb_mean = np.asarray(normalization_stats['mean'], dtype=np.float32)
            self.emb_std = np.asarray(normalization_stats['std'], dtype=np.float32)
        else:
            if split != 'train':
                raise ValueError("Normalization stats must be provided for non-training splits")
            self.emb_mean = embeddings.mean(axis=0).astype(np.float32)
            self.emb_std = (embeddings.std(axis=0) + 1e-8).astype(np.float32)
        
        embeddings = (embeddings - self.emb_mean) / self.emb_std
        
        # Store tensors
        self.embeddings = torch.tensor(embeddings).cpu()
        self.expert_scores = torch.tensor(expert_scores).cpu()
        self.labels = torch.tensor(labels).cpu()
        self.complex_ids = complex_ids
        
        print(f"{split} set: {len(self.labels)} samples")
    
    def _parse_affinity(self, affinity_strings):
        """
        Parse binding affinity from strings like 'Kd=6.67uM', 'Ki=19uM'
        Convert to pKd/pKi values (negative log of molar concentration)
        """
        labels = []
        valid_mask = []
        
        for s in affinity_strings:
            try:
                s_str = str(s)
                
                # Skip inequality values
                if '>' in s_str or '<' in s_str:
                    labels.append(0.0)
                    valid_mask.append(False)
                    continue
                
                # Extract numeric value and unit
                match = re.search(r'([0-9.]+)([a-zA-Z]+)', s_str)
                if match:
                    value = float(match.group(1))
                    unit = match.group(2).lower()
                    
                    # Convert to Molar
                    if 'nm' in unit:
                        molar = value * 1e-9
                    elif 'um' in unit or 'μm' in unit:
                        molar = value * 1e-6
                    elif 'mm' in unit:
                        molar = value * 1e-3
                    elif 'pm' in unit:
                        molar = value * 1e-12
                    elif 'm' in unit:
                        molar = value
                    else:
                        labels.append(0.0)
                        valid_mask.append(False)
                        continue
                    
                    p_value = -np.log10(molar)
                    labels.append(p_value)
                    valid_mask.append(True)
                else:
                    labels.append(0.0)
                    valid_mask.append(False)
            except Exception:
                labels.append(0.0)
                valid_mask.append(False)
        
        return np.array(labels, dtype=np.float32), np.array(valid_mask, dtype=bool)
    
    def get_dim(self):
        """Return dimensions of embeddings and expert scores"""
        return self.embeddings.shape[1], self.expert_scores.shape[1]
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, index):
        return (self.expert_scores[index], 
                self.embeddings[index]), self.labels[index], self.complex_ids[index]
