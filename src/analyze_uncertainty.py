"""
Comprehensive Uncertainty Analysis for MoNIG Inference Results
Uses uncertainty_toolbox for rigorous uncertainty quantification metrics
"""
import os
import sys
import json
from pathlib import Path

# Allow running this file directly (python src/analyze_uncertainty.py) as well as
# being imported as src.analyze_uncertainty.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

# Import uncertainty_toolbox
import uncertainty_toolbox as uct

from src.drug_dataset_emb import DEFAULT_ENGINE_COLS, engine_display_names


def load_engine_names(csv_path):
    """Load engine display names from the sidecar written next to an inference CSV.

    Inference writes ``<output>_engines.json`` alongside the predictions CSV. Returns
    the list of names, or None if the sidecar is missing/unreadable.
    """
    base, _ = os.path.splitext(str(csv_path))
    sidecar = base + '_engines.json'
    if os.path.isfile(sidecar):
        try:
            with open(sidecar) as f:
                names = json.load(f)
            if isinstance(names, list) and names:
                return [str(x) for x in names]
        except Exception:
            return None
    return None


def resolve_expert_names(num_experts, engine_names=None):
    """Return a label for each expert.

    Uses ``engine_names`` when provided (e.g. from the sidecar or --engine_names),
    otherwise falls back to the default engine names. Always padded/truncated to
    exactly ``num_experts`` entries, with a generic ``Engine N`` for any extras.
    """
    names = list(engine_names) if engine_names else engine_display_names(DEFAULT_ENGINE_COLS)
    return [names[i] if i < len(names) else f'Engine {i + 1}' for i in range(num_experts)]


def compute_interval_ece(y_pred, y_std, y_true):
    """Expected calibration error from interval coverage."""
    exp_props, obs_props = uct.get_proportion_lists_vectorized(
        y_pred, y_std, y_true, prop_type='interval'
    )
    return float(np.mean(np.abs(exp_props - obs_props)))


def compute_picp(y_pred, y_std, y_true, coverage=0.95):
    """Prediction interval coverage probability for symmetric intervals."""
    z = norm.ppf(0.5 + coverage / 2.0)
    lower = y_pred - z * y_std
    upper = y_pred + z * y_std
    inside = (y_true >= lower) & (y_true <= upper)
    return float(np.mean(inside))

def analyze_uncertainty(csv_path, engine_names=None):
    """
    Comprehensive uncertainty analysis using uncertainty_toolbox
    """
    df = pd.read_csv(csv_path)

    # Resolve engine display names: explicit override, else the sidecar written by
    # inference, else the default engine names.
    if engine_names is None:
        engine_names = load_engine_names(csv_path)

    # Calculate prediction errors
    df['MoNIG_Error'] = np.abs(df['MoNIG_Prediction'] - df['True_Affinity'])
    
    # Detect number of experts from columns
    expert_cols = [col for col in df.columns if col.startswith('Expert') and '_Prediction' in col]
    num_experts = len(expert_cols)
    
    # Calculate errors and uncertainties for all experts dynamically
    for j in range(num_experts):
        expert_num = j + 1
        df[f'Expert{expert_num}_Error'] = np.abs(df[f'Expert{expert_num}_Prediction'] - df['True_Affinity'])
        df[f'Expert{expert_num}_Total_Uncertainty'] = df[f'Expert{expert_num}_Epistemic'] + df[f'Expert{expert_num}_Aleatoric']
        df[f'Expert{expert_num}_Std'] = np.sqrt(df[f'Expert{expert_num}_Total_Uncertainty'])
    
    # Total uncertainty (epistemic + aleatoric) = predicted standard deviation
    df['MoNIG_Total_Uncertainty'] = df['MoNIG_Epistemic'] + df['MoNIG_Aleatoric']
    
    # Predicted std (square root of total uncertainty for uncertainty_toolbox)
    df['MoNIG_Std'] = np.sqrt(df['MoNIG_Total_Uncertainty'])
    
    print("="*80)
    print("UNCERTAINTY ANALYSIS REPORT (using uncertainty_toolbox)")
    print("="*80)
    
    # ===== 1. Uncertainty Toolbox Metrics - MoNIG =====
    print("\nUNCERTAINTY_TOOLBOX METRICS - MoNIG")
    print("-" * 80)
    
    y_pred = df['MoNIG_Prediction'].values
    y_true = df['True_Affinity'].values
    y_std = df['MoNIG_Std'].values
    
    # Get all metrics at once
    metrics = uct.metrics.get_all_metrics(y_pred, y_std, y_true, verbose=False)
    
    # Extract nested values
    accuracy_metrics = metrics.get('accuracy', {})
    calibration_metrics = metrics.get('avg_calibration', {})
    sharpness_metrics = metrics.get('sharpness', {})
    scoring_metrics = metrics.get('scoring_rule', {})
    
    print("\nPrediction Quality:")
    print(f"  MAE:  {accuracy_metrics.get('mae', accuracy_metrics.get('ma', 'N/A'))}")
    print(f"  RMSE: {accuracy_metrics.get('rmse', 'N/A')}")
    print(f"  MDAE: {accuracy_metrics.get('mdae', 'N/A')} (Median Absolute Error)")
    
    print("\nCalibration Metrics:")
    print(f"  Mean Absolute Calibration:  {calibration_metrics.get('ma_cal', 'N/A'):.4f}")
    print(f"  RMS Calibration Error:      {calibration_metrics.get('rms_cal', 'N/A'):.4f}")
    print(f"  Miscalibration Area:        {calibration_metrics.get('miscal_area', 'N/A'):.4f}")
    
    print("\nSharpness (how confident is the model?):")
    print(f"  Mean Predicted Std: {sharpness_metrics.get('sharp', 'N/A'):.4f}")
    
    print("\nScoring Rules (lower is better):")
    print(f"  Negative Log-Likelihood: {scoring_metrics.get('nll', 'N/A')}")
    print(f"  CRPS: {scoring_metrics.get('crps', 'N/A')}")
    print(f"  Check Score: {scoring_metrics.get('check', 'N/A')}")
    print(f"  Interval Score: {scoring_metrics.get('interval', 'N/A')}")
    
    # Additional calibration diagnostics
    ece = compute_interval_ece(y_pred, y_std, y_true)
    picp_90 = compute_picp(y_pred, y_std, y_true, coverage=0.90)
    picp_95 = compute_picp(y_pred, y_std, y_true, coverage=0.95)
    print("\nAdditional Calibration Diagnostics:")
    print(f"  Expected Calibration Error (ECE): {ece:.4f}")
    print(f"  PICP@90%: {picp_90:.4f} (target 0.9000)")
    print(f"  PICP@95%: {picp_95:.4f} (target 0.9500)")

    # ===== 2. Expert Comparison with uncertainty_toolbox =====
    print("\n\nEXPERT-WISE CALIBRATION METRICS")
    print("-" * 80)
    
    expert_names = resolve_expert_names(num_experts, engine_names)
    for j in range(num_experts):
        expert_num = j + 1
        expert_name = expert_names[j] if j < len(expert_names) else f'Expert {expert_num}'
        pred_col = f'Expert{expert_num}_Prediction'
        std_col = f'Expert{expert_num}_Std'
        
        y_pred_exp = df[pred_col].values
        y_std_exp = df[std_col].values
        metrics_exp = uct.metrics.get_all_metrics(y_pred_exp, y_std_exp, y_true, verbose=False)
        
        exp_accuracy = metrics_exp.get('accuracy', {})
        exp_calibration = metrics_exp.get('avg_calibration', {})
        exp_sharpness = metrics_exp.get('sharpness', {})
        exp_scoring = metrics_exp.get('scoring_rule', {})
        
        print(f"\nExpert {expert_num} ({expert_name}):")
        print(f"  MAE:             {exp_accuracy.get('mae', exp_accuracy.get('ma', 'N/A'))}")
        print(f"  Avg Calibration: {exp_calibration.get('ma_cal', 'N/A'):.4f}")
        print(f"  Sharpness:       {exp_sharpness.get('sharp', 'N/A'):.4f}")
        print(f"  NLL:             {exp_scoring.get('nll', 'N/A')}")
    
    # ===== 3. Epistemic vs Aleatoric Decomposition =====
    print("\n\nEPISTEMIC vs ALEATORIC DECOMPOSITION")
    print("-" * 80)
    
    print(f"\n{'Metric':<30} {'Mean':<12} {'Median':<12} {'Std':<12}")
    print("-" * 80)
    
    metrics_list = [
        ('MoNIG_Epistemic', 'MoNIG Epistemic'),
        ('MoNIG_Aleatoric', 'MoNIG Aleatoric'),
        ('MoNIG_Total_Uncertainty', 'MoNIG Total'),
    ]
    
    # Add expert-specific metrics dynamically
    expert_names = resolve_expert_names(num_experts, engine_names)
    for j in range(num_experts):
        expert_num = j + 1
        expert_name = expert_names[j] if j < len(expert_names) else f'Expert {expert_num}'
        metrics_list.extend([
            (f'Expert{expert_num}_Epistemic', f'Expert{expert_num} ({expert_name}) Epistemic'),
            (f'Expert{expert_num}_Confidence_nu', f'Expert{expert_num} ({expert_name}) Confidence (ν)'),
        ])
    
    for col, label in metrics_list:
        mean = df[col].mean()
        median = df[col].median()
        std = df[col].std()
        print(f"{label:<30} {mean:<12.4f} {median:<12.4f} {std:<12.4f}")
    
    epistemic_ratio = df['MoNIG_Epistemic'] / (df['MoNIG_Epistemic'] + df['MoNIG_Aleatoric'])
    aleatoric_ratio = df['MoNIG_Aleatoric'] / (df['MoNIG_Epistemic'] + df['MoNIG_Aleatoric'])
    
    print(f"\nAverage epistemic ratio: {epistemic_ratio.mean():.2%}")
    print(f"Average aleatoric ratio: {aleatoric_ratio.mean():.2%}")
    
    epistemic_dominant = (epistemic_ratio > 0.5).sum()
    aleatoric_dominant = (epistemic_ratio <= 0.5).sum()
    
    print(f"\nEpistemic-dominant cases: {epistemic_dominant} ({epistemic_dominant/len(df)*100:.1f}%)")
    print(f"Aleatoric-dominant cases: {aleatoric_dominant} ({aleatoric_dominant/len(df)*100:.1f}%)")
    
    # ===== 4. High vs Low Uncertainty Predictions =====
    print("\n\nHIGH vs LOW UNCERTAINTY CASES")
    print("-" * 80)
    
    # Split by uncertainty quartiles
    q25 = df['MoNIG_Total_Uncertainty'].quantile(0.25)
    q75 = df['MoNIG_Total_Uncertainty'].quantile(0.75)
    
    low_unc = df[df['MoNIG_Total_Uncertainty'] <= q25]
    high_unc = df[df['MoNIG_Total_Uncertainty'] >= q75]
    
    print(f"Low uncertainty (Q1, n={len(low_unc)}):")
    print(f"  Avg Total Uncertainty: {low_unc['MoNIG_Total_Uncertainty'].mean():.4f}")
    print(f"  Avg Error:             {low_unc['MoNIG_Error'].mean():.4f}")
    print(f"  Avg Epistemic:         {low_unc['MoNIG_Epistemic'].mean():.4f}")
    print(f"  Avg Aleatoric:         {low_unc['MoNIG_Aleatoric'].mean():.4f}")
    
    print(f"\nHigh uncertainty (Q4, n={len(high_unc)}):")
    print(f"  Avg Total Uncertainty: {high_unc['MoNIG_Total_Uncertainty'].mean():.4f}")
    print(f"  Avg Error:             {high_unc['MoNIG_Error'].mean():.4f}")
    print(f"  Avg Epistemic:         {high_unc['MoNIG_Epistemic'].mean():.4f}")
    print(f"  Avg Aleatoric:         {high_unc['MoNIG_Aleatoric'].mean():.4f}")
    
    error_increase = (high_unc['MoNIG_Error'].mean() / low_unc['MoNIG_Error'].mean() - 1) * 100
    print(f"\n  Error increase from low->high uncertainty: {error_increase:+.1f}%")
    
    # ===== 5. Most/Least Certain Predictions =====
    print("\n\nMOST CERTAIN PREDICTIONS (Top 5)")
    print("-" * 80)
    most_certain = df.nsmallest(5, 'MoNIG_Total_Uncertainty')
    print(most_certain[['ComplexID', 'True_Affinity', 'MoNIG_Prediction', 'MoNIG_Error',
                        'MoNIG_Epistemic', 'MoNIG_Aleatoric', 'MoNIG_Total_Uncertainty']].to_string(index=False))
    
    print("\n\nMOST UNCERTAIN PREDICTIONS (Top 5)")
    print("-" * 80)
    most_uncertain = df.nlargest(5, 'MoNIG_Total_Uncertainty')
    print(most_uncertain[['ComplexID', 'True_Affinity', 'MoNIG_Prediction', 'MoNIG_Error',
                          'MoNIG_Epistemic', 'MoNIG_Aleatoric', 'MoNIG_Total_Uncertainty']].to_string(index=False))
    
    # ===== 6. Expert Confidence Analysis =====
    print("\n\nEXPERT CONFIDENCE ANALYSIS")
    print("-" * 80)
    
    # When experts agree vs disagree (use existing column if available, otherwise compute)
    if 'Expert_Disagreement' not in df.columns:
        # Compute max pairwise disagreement
        predictions = [df[f'Expert{j+1}_Prediction'].values for j in range(num_experts)]
        max_disagreements = []
        for i in range(len(df)):
            max_disag = max(abs(predictions[j][i] - predictions[k][i]) 
                          for j in range(num_experts) 
                          for k in range(j+1, num_experts)) if num_experts >= 2 else 0.0
            max_disagreements.append(max_disag)
        df['Expert_Disagreement'] = max_disagreements
    
    high_disagreement = df[df['Expert_Disagreement'] > df['Expert_Disagreement'].median()]
    low_disagreement = df[df['Expert_Disagreement'] <= df['Expert_Disagreement'].median()]
    
    print(f"When experts AGREE (low disagreement, n={len(low_disagreement)}):")
    print(f"  Avg MoNIG Epistemic:  {low_disagreement['MoNIG_Epistemic'].mean():.4f}")
    print(f"  Avg MoNIG Error:      {low_disagreement['MoNIG_Error'].mean():.4f}")
    
    print(f"\nWhen experts DISAGREE (high disagreement, n={len(high_disagreement)}):")
    print(f"  Avg MoNIG Epistemic:  {high_disagreement['MoNIG_Epistemic'].mean():.4f}")
    print(f"  Avg MoNIG Error:      {high_disagreement['MoNIG_Error'].mean():.4f}")
    
    print("\n" + "="*80)
    
    return df, metrics


def visualize_uncertainty(df, output_prefix='uncertainty', engine_names=None):
    """
    Create comprehensive uncertainty visualizations using uncertainty_toolbox
    """
    # Detect number of experts from columns
    expert_cols = [col for col in df.columns if col.startswith('Expert') and '_Prediction' in col]
    num_experts = len(expert_cols)
    
    y_pred = df['MoNIG_Prediction'].values
    y_true = df['True_Affinity'].values
    y_std = df['MoNIG_Std'].values
    
    # Define colors for experts
    colors = ['coral', 'skyblue', 'lightgreen', 'orange', 'purple']
    
    base_path = Path(output_prefix)
    base_dir = base_path.parent if str(base_path.parent) != '.' else Path('.')
    stem = base_path.name
    
    # Create single subdirectory
    output_dir = base_dir / f"{stem}_figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # ===== 1. Use uncertainty_toolbox's main plot =====
    print("\nGenerating uncertainty_toolbox visualizations...")
    
    try:
        _ = uct.viz.plot_calibration(y_pred, y_std, y_true)
        cal_path = output_dir / f'{stem}_uct_calibration.png'
        plt.savefig(cal_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {cal_path}")
        plt.close()
    except Exception as e:
        print(f"  Skipped calibration plot: {e}")
    
    try:
        _ = uct.viz.plot_intervals(y_pred, y_std, y_true, n_subset=min(200, len(y_pred)))
        intervals_path = output_dir / f'{stem}_uct_intervals.png'
        plt.savefig(intervals_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {intervals_path}")
        plt.close()
    except Exception as e:
        print(f"  Skipped intervals plot: {e}")
    
    # ===== 2. Expert diagnostics =====
    fig_diag, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Compute bins from all experts
    all_confidences = np.concatenate([df[f'Expert{j+1}_Confidence_nu'].values for j in range(num_experts)])
    bins = np.logspace(np.log10(max(all_confidences.min(), 1e-3)),
                       np.log10(all_confidences.max()), 40)
    expert_names = resolve_expert_names(num_experts, engine_names)
    for j in range(num_experts):
        expert_num = j + 1
        expert_name = expert_names[j] if j < len(expert_names) else f'Expert {expert_num}'
        axes[0].hist(df[f'Expert{expert_num}_Confidence_nu'], bins=bins, alpha=0.6, 
                    label=f'Expert {expert_num} ({expert_name})', color=colors[j % len(colors)])
    axes[0].set_xscale('log')
    axes[0].set_xlabel('Confidence (ν)')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Expert Confidence Distribution')
    axes[0].legend()
    
    for j in range(num_experts):
        expert_num = j + 1
        axes[1].hist(df[f'Expert{expert_num}_Weight'], bins=40, alpha=0.7, 
                    label=f'Expert {expert_num}', color=colors[j % len(colors)])
    if num_experts > 1:
        axes[1].axvline(1.0/num_experts, color='red', linestyle='--', linewidth=1.5, label='Equal weight')
    axes[1].set_xlabel('Expert Weight')
    axes[1].set_ylabel('Count')
    axes[1].set_title('MoNIG Expert Weight Distribution')
    axes[1].legend()
    
    maes = [df[f'Expert{j+1}_Error'].mean() for j in range(num_experts)]
    maes.append(df['MoNIG_Error'].mean())
    mae_labels = [f'Expert {j+1}' for j in range(num_experts)] + ['MoNIG']
    mae_colors = colors[:num_experts] + ['#81c784']
    axes[2].bar(mae_labels, maes, color=mae_colors)
    axes[2].set_ylabel('Mean Absolute Error')
    axes[2].set_title('Prediction Accuracy Comparison')
    for idx, mae in enumerate(maes):
        axes[2].text(idx, mae + 0.01, f"{mae:.3f}", ha='center', va='bottom', fontsize=11)
    
    plt.tight_layout()
    diag_path = output_dir / f'{stem}_expert_stats.png'
    plt.savefig(diag_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {diag_path}")
    plt.close(fig_diag)
    
    print(f"\nAll visualizations saved under: {output_dir.resolve()}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze Uncertainty from Inference Results using uncertainty_toolbox')
    parser.add_argument('--csv', type=str, default='test_inference_results.csv',
                       help='Path to inference results CSV (default: test_inference_results.csv from test split)')
    parser.add_argument('--output_prefix', type=str, default='test_uncertainty',
                       help='Prefix for output files (default: test_uncertainty)')
    parser.add_argument('--engine_names', type=str, nargs='+', default=None, metavar='NAME',
                       help='Engine display names for plot labels (default: auto-detected from '
                            'the inference sidecar, else the default engine names)')

    args = parser.parse_args()

    # Resolve engine names: explicit override, else the inference sidecar.
    engine_names = args.engine_names if args.engine_names else load_engine_names(args.csv)

    # Run analysis
    df, metrics = analyze_uncertainty(args.csv, engine_names=engine_names)

    # Create visualizations
    visualize_uncertainty(df, args.output_prefix, engine_names=engine_names)
    
    base = Path(args.output_prefix)
    stem = base.name
    base_dir = base.parent if str(base.parent) != '.' else Path('.')
    output_dir = base_dir / f"{stem}_figures"
    print("\n" + "="*80)
    print("Uncertainty analysis complete!")
    print("="*80)
    print("\nGenerated directories/files:")
    print(f"  - {output_dir} ->")
    print(f"      - {stem}_uct_calibration.png")
    print(f"      - {stem}_uct_intervals.png")
    print(f"      - {stem}_expert_stats.png")
    print("="*80)

