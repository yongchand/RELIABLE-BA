#!/usr/bin/env bash
#
# End-to-end RELIABLE-BA demo on the bundled synthetic sample dataset.
# Runs: train -> infer -> analyze, writing all artifacts under examples/output/.
#
# Usage (from anywhere):
#     bash examples/run_example.sh
#
set -euo pipefail

# Resolve repository root (parent of this script's directory) and run from there.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

DATA="examples/sample_data.csv"
OUT="examples/output"
mkdir -p "$OUT"

# Regenerate the sample dataset if it is missing.
if [ ! -f "$DATA" ]; then
    echo "Sample data not found, generating it..."
    python examples/generate_sample_data.py
fi

echo "=================================================="
echo "[1/3] Training MoNIG on the sample dataset"
echo "=================================================="
python main.py train \
    --csv_path "$DATA" \
    --model_type MoNIG \
    --epochs 20 \
    --device cpu \
    --save_dir "$OUT"

echo "=================================================="
echo "[2/3] Running inference on the test split"
echo "=================================================="
python main.py infer \
    --model_path "$OUT/best_MoNIG_emb.pt" \
    --csv_path "$DATA" \
    --split test \
    --output_path "$OUT/sample_predictions.csv" \
    --device cpu

echo "=================================================="
echo "[3/3] Analyzing uncertainty and generating plots"
echo "=================================================="
python main.py analyze \
    --csv "$OUT/sample_predictions.csv" \
    --output_prefix "$OUT/sample_uncertainty"

echo
echo "Done. Artifacts written to $OUT/:"
echo "  - best_MoNIG_emb.pt / best_MoNIG_emb_norm_stats.npz  (trained model)"
echo "  - sample_predictions.csv                              (per-engine + aggregated predictions)"
echo "  - sample_uncertainty_figures/                         (uncertainty plots)"
