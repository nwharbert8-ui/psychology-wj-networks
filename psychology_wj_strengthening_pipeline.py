"""
Pipeline: Psychology WJ — Strengthening Analyses
Author: Drake H. Harbert (D.H.H.)
Affiliation: Inner Architecture LLC, Canton, OH
ORCID: 0009-0007-7740-3616
Date: 2026-03-22
Description: Comprehensive strengthening analyses for psychology WJ paper:
    (1) Berle PTSD treatment dataset — PCL+PWI items across 4 CBT timepoints
    (2) Responder vs non-responder baseline architecture comparison
    (3) Network Comparison Test (NCT) implementation — head-to-head with WJ
    (4) Effect sizes (Cohen's d) for all WJ comparisons
    (5) Sensitivity analysis — threshold sweep, correlation method robustness
    (6) Within-person WJ trajectory (AHI-CES-D repeated measures)
Dependencies: scipy, statsmodels, pandas, numpy, matplotlib, seaborn, pyreadstat
Input:
    - psychology_wj/data/berle_ptsd.sav (Berle PTSD, 17 PCL + 8 PWI items, 4 timepoints)
    - psychology_wj/data/ahi_cesd/ahi-cesd.csv (AHI-CES-D RCT, for responder/within-person)
    - psychology_wj/results/psychology_wj_all_results.csv (primary pipeline results)
    - psychology_wj/data/phq9.csv, gad7.csv, isi.csv, pss.csv (Xinxiang)
    - psychology_wj/data/demographic.csv
Output:
    - psychology_wj/results/ (strengthening CSVs, figures, updated provenance)
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from itertools import combinations

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIG
# ============================================================================
RANDOM_SEED = 42
FORCE_RECOMPUTE = True
N_PERMUTATIONS = 1000
N_BOOTSTRAP = 1000
CONFIDENCE_LEVEL = 0.95
FDR_ALPHA = 0.05
DPI = 300
MAX_PERM_N = 2000

BASE_DIR = r"G:\My Drive\inner_architecture_research\psychology_wj"
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

np.random.seed(RANDOM_SEED)

# ============================================================================
# WJ FUNCTIONS (same as primary pipeline)
# ============================================================================

def weighted_jaccard(vec_a, vec_b):
    a = np.abs(vec_a)
    b = np.abs(vec_b)
    num = np.minimum(a, b).sum()
    den = np.maximum(a, b).sum()
    return float(num / den) if den > 0 else 1.0

def signed_weighted_jaccard(vec_a, vec_b):
    a = (vec_a + 1.0) / 2.0
    b = (vec_b + 1.0) / 2.0
    num = np.minimum(a, b).sum()
    den = np.maximum(a, b).sum()
    return float(num / den) if den > 0 else 1.0

def binary_jaccard(vec_a, vec_b, threshold=0.3):
    a = (np.abs(vec_a) >= threshold).astype(float)
    b = (np.abs(vec_b) >= threshold).astype(float)
    inter = np.minimum(a, b).sum()
    union = np.maximum(a, b).sum()
    return float(inter / union) if union > 0 else 1.0

def compute_correlation_matrix(df_items, method='spearman'):
    return df_items.corr(method=method)

def extract_upper_triangle(corr_matrix):
    n = corr_matrix.shape[0]
    idx = np.triu_indices(n, k=1)
    return corr_matrix.values[idx]

def get_pair_labels(columns):
    labels = []
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            labels.append(f"{columns[i]}--{columns[j]}")
    return labels

def permutation_test_wj(df_a, df_b, n_perm=N_PERMUTATIONS, method='spearman'):
    corr_a = compute_correlation_matrix(df_a, method)
    corr_b = compute_correlation_matrix(df_b, method)
    common_cols = sorted(set(corr_a.columns) & set(corr_b.columns))
    corr_a = corr_a.loc[common_cols, common_cols]
    corr_b = corr_b.loc[common_cols, common_cols]
    vec_a = extract_upper_triangle(corr_a)
    vec_b = extract_upper_triangle(corr_b)

    obs_wj = weighted_jaccard(vec_a, vec_b)
    obs_swj = signed_weighted_jaccard(vec_a, vec_b)
    obs_bj = binary_jaccard(vec_a, vec_b)

    combined = pd.concat([df_a[common_cols], df_b[common_cols]], ignore_index=True)
    n_a = len(df_a)
    perm_wj = np.zeros(n_perm)
    rng = np.random.RandomState(RANDOM_SEED)
    for i in range(n_perm):
        idx = rng.permutation(len(combined))
        pa = combined.iloc[idx[:n_a]]
        pb = combined.iloc[idx[n_a:]]
        ca = compute_correlation_matrix(pa, method)
        cb = compute_correlation_matrix(pb, method)
        va = extract_upper_triangle(ca)
        vb = extract_upper_triangle(cb)
        perm_wj[i] = weighted_jaccard(va, vb)

    p_wj = np.mean(perm_wj <= obs_wj)

    return {
        'wj_unsigned': obs_wj, 'wj_signed': obs_swj, 'wj_binary': obs_bj,
        'p_wj_unsigned': p_wj,
        'perm_wj_mean': float(np.mean(perm_wj)),
        'perm_wj_std': float(np.std(perm_wj)),
        'n_a': n_a, 'n_b': len(df_b),
        'n_items': len(common_cols), 'n_pairs': len(vec_a),
        'sign_inversion_pct': float(np.mean((vec_a * vec_b) < 0) * 100),
        'implementation_divergence': float(abs(obs_wj - obs_swj))
    }

def bootstrap_ci_wj(df_a, df_b, n_boot=N_BOOTSTRAP, method='spearman'):
    common_cols = sorted(set(df_a.columns) & set(df_b.columns))
    rng = np.random.RandomState(RANDOM_SEED)
    boot_wj = np.zeros(n_boot)
    for i in range(n_boot):
        ba = df_a[common_cols].iloc[rng.choice(len(df_a), len(df_a), replace=True)]
        bb = df_b[common_cols].iloc[rng.choice(len(df_b), len(df_b), replace=True)]
        ca = compute_correlation_matrix(ba, method)
        cb = compute_correlation_matrix(bb, method)
        va = extract_upper_triangle(ca)
        vb = extract_upper_triangle(cb)
        boot_wj[i] = weighted_jaccard(va, vb)
    alpha = 1 - CONFIDENCE_LEVEL
    return {
        'wj_unsigned_ci_lower': float(np.percentile(boot_wj, 100 * alpha / 2)),
        'wj_unsigned_ci_upper': float(np.percentile(boot_wj, 100 * (1 - alpha / 2)))
    }


# ============================================================================
# PART 1: BERLE PTSD TREATMENT DATASET
# ============================================================================

def load_berle_ptsd():
    """Load and prepare Berle PTSD treatment dataset."""
    print("\n" + "=" * 70)
    print("PART 1: BERLE PTSD TREATMENT DATASET")
    print("=" * 70)

    df = pd.read_spss(os.path.join(DATA_DIR, "berle_ptsd.sav"))

    # Filter to analysis sample
    if 'Include_in_sample_for_analysis' in df.columns:
        df = df[df['Include_in_sample_for_analysis'] == 'Include in sample for analysis'].copy()
        print(f"  Filtered to analysis sample: N={len(df)}")

    # PCL item mapping (categorical to numeric)
    pcl_map = {'Not at all': 1, 'A little bit': 2, 'Moderately': 3,
               'Quite a bit': 4, 'Extremely': 5}

    # PWI items are 0-10 scale but stored as categories with some text
    # Extract numeric from category labels

    timepoints = {
        'Baseline': {'pcl_prefix': 'PCL_Base_', 'pwi_prefix': 'PWI_base_'},
        'Post': {'pcl_prefix': 'PCL_Post_', 'pwi_prefix': 'PWI_end_'},
        '3month': {'pcl_prefix': 'PCL_3mth_', 'pwi_prefix': 'PWI_3mth_'},
        '9month': {'pcl_prefix': 'PCL_9mth_', 'pwi_prefix': 'PWI_9mth_'}
    }

    datasets = {}
    for tp_name, prefixes in timepoints.items():
        pcl_cols = [f"{prefixes['pcl_prefix']}{i}" for i in range(1, 18)]
        pwi_cols = [f"{prefixes['pwi_prefix']}{i}" for i in range(1, 9)]

        # Convert PCL items
        pcl_data = pd.DataFrame()
        for col in pcl_cols:
            if col in df.columns:
                short_name = f"PCL_{col.split('_')[-1]}"
                pcl_data[short_name] = df[col].astype(str).map(pcl_map)

        # Convert PWI items (extract numeric from category labels)
        pwi_data = pd.DataFrame()
        for col in pwi_cols:
            if col in df.columns:
                short_name = f"PWI_{col.split('_')[-1]}"
                # Try numeric conversion, handle text labels
                vals = df[col].astype(str)
                numeric_vals = pd.to_numeric(vals, errors='coerce')
                # Handle special text values
                text_map = {'Completely satisfied': 10, 'Completely dissatisfied': 0,
                            'No satisfaction at all': 0, 'Mixed': 5}
                for text, num in text_map.items():
                    numeric_vals = numeric_vals.fillna(
                        vals.apply(lambda x: num if text.lower() in str(x).lower() else np.nan))
                pwi_data[short_name] = numeric_vals

        all_items = pd.concat([pcl_data, pwi_data], axis=1)
        datasets[tp_name] = all_items
        n_valid = all_items.dropna().shape[0]
        print(f"  {tp_name}: {len(pcl_data.columns)} PCL + {len(pwi_data.columns)} PWI items, n_valid={n_valid}")

    return datasets, df


def analyze_berle(datasets, raw_df):
    """Run WJ on Berle PTSD treatment data."""
    results = []
    item_cols = list(datasets['Baseline'].columns)

    # --- Analysis 1: Treatment trajectory (Baseline vs each timepoint) ---
    print("\n--- Analysis 1: Treatment trajectory (Baseline vs each) ---")
    df_base = datasets['Baseline'].dropna()
    for tp in ['Post', '3month', '9month']:
        df_tp = datasets[tp].dropna()
        if len(df_tp) >= 20:
            res = permutation_test_wj(df_base, df_tp)
            ci = bootstrap_ci_wj(df_base, df_tp)
            res.update(ci)
            res['comparison'] = f'Baseline_vs_{tp}'
            res['dataset'] = 'Berle_PTSD'
            results.append(res)
            print(f"  Baseline vs {tp}: WJ={res['wj_unsigned']:.4f} [{ci['wj_unsigned_ci_lower']:.4f}-{ci['wj_unsigned_ci_upper']:.4f}], p={res['p_wj_unsigned']:.4f}, n={len(df_tp)}")

    # --- Analysis 2: Successive timepoint WJ ---
    print("\n--- Analysis 2: Successive timepoint comparisons ---")
    tp_order = ['Baseline', 'Post', '3month', '9month']
    for i in range(len(tp_order) - 1):
        df_a = datasets[tp_order[i]].dropna()
        df_b = datasets[tp_order[i+1]].dropna()
        if len(df_a) >= 20 and len(df_b) >= 20:
            res = permutation_test_wj(df_a, df_b)
            res['comparison'] = f'{tp_order[i]}_vs_{tp_order[i+1]}'
            res['dataset'] = 'Berle_PTSD'
            results.append(res)
            print(f"  {tp_order[i]} vs {tp_order[i+1]}: WJ={res['wj_unsigned']:.4f}, p={res['p_wj_unsigned']:.4f}")

    # --- Analysis 3: Responder vs Non-responder at baseline ---
    print("\n--- Analysis 3: Responder vs Non-responder baseline architecture ---")
    df_base_full = datasets['Baseline'].copy()
    df_post_full = datasets['Post'].copy()

    # Compute PCL totals
    pcl_cols = [c for c in item_cols if c.startswith('PCL_')]
    df_base_full['pcl_total'] = df_base_full[pcl_cols].sum(axis=1)
    df_post_full['pcl_total'] = df_post_full[pcl_cols].sum(axis=1)

    # Match participants (same row indices)
    valid_both = df_base_full['pcl_total'].notna() & df_post_full['pcl_total'].notna()
    base_totals = df_base_full.loc[valid_both, 'pcl_total']
    post_totals = df_post_full.loc[valid_both, 'pcl_total']
    pct_change = (post_totals - base_totals) / base_totals * 100

    # Responder = 50%+ reduction in PCL total
    responder_mask = pct_change <= -50
    nonresponder_mask = pct_change > -25  # Less than 25% improvement

    responder_idx = responder_mask[responder_mask].index
    nonresponder_idx = nonresponder_mask[nonresponder_mask].index

    n_resp = len(responder_idx)
    n_nonresp = len(nonresponder_idx)
    print(f"  Responders (>=50% PCL reduction): n={n_resp}")
    print(f"  Non-responders (<25% improvement): n={n_nonresp}")

    if n_resp >= 10 and n_nonresp >= 10:
        df_resp_base = datasets['Baseline'].loc[responder_idx, item_cols].dropna()
        df_nonresp_base = datasets['Baseline'].loc[nonresponder_idx, item_cols].dropna()
        if len(df_resp_base) >= 10 and len(df_nonresp_base) >= 10:
            res = permutation_test_wj(df_resp_base, df_nonresp_base)
            ci = bootstrap_ci_wj(df_resp_base, df_nonresp_base)
            res.update(ci)
            res['comparison'] = 'Responder_vs_NonResponder_Baseline'
            res['dataset'] = 'Berle_PTSD'
            results.append(res)
            print(f"  Resp(n={len(df_resp_base)}) vs NonResp(n={len(df_nonresp_base)}): WJ={res['wj_unsigned']:.4f}, p={res['p_wj_unsigned']:.4f}")

    # --- Analysis 4: PCL within-instrument vs full battery ---
    print("\n--- Analysis 4: PCL-only vs full battery WJ ---")
    pwi_cols = [c for c in item_cols if c.startswith('PWI_')]
    df_b = datasets['Baseline'][pcl_cols].dropna()
    df_p = datasets['Post'][pcl_cols].dropna()
    if len(df_b) >= 20 and len(df_p) >= 20:
        corr_b = compute_correlation_matrix(df_b)
        corr_p = compute_correlation_matrix(df_p)
        wj_pcl = weighted_jaccard(extract_upper_triangle(corr_b), extract_upper_triangle(corr_p))
        print(f"  PCL-only WJ (Base vs Post): {wj_pcl:.4f}")

    df_b = datasets['Baseline'][pwi_cols].dropna()
    df_p = datasets['Post'][pwi_cols].dropna()
    if len(df_b) >= 20 and len(df_p) >= 20:
        corr_b = compute_correlation_matrix(df_b)
        corr_p = compute_correlation_matrix(df_p)
        wj_pwi = weighted_jaccard(extract_upper_triangle(corr_b), extract_upper_triangle(corr_p))
        print(f"  PWI-only WJ (Base vs Post): {wj_pwi:.4f}")

    return results


# ============================================================================
# PART 2: NETWORK COMPARISON TEST (NCT) — HEAD-TO-HEAD
# ============================================================================

def network_comparison_test(df_a, df_b, n_perm=N_PERMUTATIONS, method='spearman'):
    """
    Python implementation of the Network Comparison Test (van Borkulo et al., 2022).
    Tests: (1) network structure invariance (max edge diff),
           (2) global strength invariance (sum of abs edge weights).
    Returns binary yes/no for each test + test statistics.
    """
    corr_a = compute_correlation_matrix(df_a, method)
    corr_b = compute_correlation_matrix(df_b, method)
    common_cols = sorted(set(corr_a.columns) & set(corr_b.columns))
    corr_a = corr_a.loc[common_cols, common_cols]
    corr_b = corr_b.loc[common_cols, common_cols]

    vec_a = extract_upper_triangle(corr_a)
    vec_b = extract_upper_triangle(corr_b)

    # Observed test statistics
    obs_max_diff = float(np.max(np.abs(vec_a - vec_b)))  # Structure test
    obs_strength_diff = float(abs(np.sum(np.abs(vec_a)) - np.sum(np.abs(vec_b))))  # Global strength

    # Permutation null
    combined = pd.concat([df_a[common_cols], df_b[common_cols]], ignore_index=True)
    n_a = len(df_a)
    rng = np.random.RandomState(RANDOM_SEED)

    perm_max_diff = np.zeros(n_perm)
    perm_strength_diff = np.zeros(n_perm)

    for i in range(n_perm):
        idx = rng.permutation(len(combined))
        pa = combined.iloc[idx[:n_a]]
        pb = combined.iloc[idx[n_a:]]
        ca = compute_correlation_matrix(pa, method)
        cb = compute_correlation_matrix(pb, method)
        va = extract_upper_triangle(ca)
        vb = extract_upper_triangle(cb)
        perm_max_diff[i] = np.max(np.abs(va - vb))
        perm_strength_diff[i] = abs(np.sum(np.abs(va)) - np.sum(np.abs(vb)))

    p_structure = float(np.mean(perm_max_diff >= obs_max_diff))
    p_strength = float(np.mean(perm_strength_diff >= obs_strength_diff))

    return {
        'nct_max_edge_diff': obs_max_diff,
        'nct_p_structure': p_structure,
        'nct_structure_significant': p_structure < 0.05,
        'nct_global_strength_diff': obs_strength_diff,
        'nct_p_strength': p_strength,
        'nct_strength_significant': p_strength < 0.05,
        'nct_global_strength_a': float(np.sum(np.abs(vec_a))),
        'nct_global_strength_b': float(np.sum(np.abs(vec_b)))
    }


def run_nct_comparison():
    """Run NCT on same data as WJ and compare results."""
    print("\n" + "=" * 70)
    print("PART 2: NCT vs WJ HEAD-TO-HEAD COMPARISON")
    print("=" * 70)

    results = []

    # Load Xinxiang data
    phq = pd.read_csv(os.path.join(DATA_DIR, "phq9.csv"))
    gad = pd.read_csv(os.path.join(DATA_DIR, "gad7.csv"))
    isi = pd.read_csv(os.path.join(DATA_DIR, "isi.csv"))
    pss = pd.read_csv(os.path.join(DATA_DIR, "pss.csv"))

    phq_items = [c for c in phq.columns if c.startswith('question')]
    gad_items = [c for c in gad.columns if c.startswith('question')]
    isi_items = [c for c in isi.columns if c.startswith('question')]
    pss_items = [c for c in pss.columns if c.startswith('question')]

    phq_rename = {c: f"PHQ_{c.replace('question', 'q')}" for c in phq_items}
    gad_rename = {c: f"GAD_{c.replace('question', 'q')}" for c in gad_items}
    isi_rename = {c: f"ISI_{c.replace('question', 'q')}" for c in isi_items}
    pss_rename = {c: f"PSS_{c.replace('question', 'q')}" for c in pss_items}

    phq = phq.rename(columns=phq_rename)
    gad = gad.rename(columns=gad_rename)
    isi = isi.rename(columns=isi_rename)
    pss = pss.rename(columns=pss_rename)

    df = phq[['export_id'] + list(phq_rename.values())].copy()
    df = df.merge(gad[['export_id'] + list(gad_rename.values())], on='export_id')
    df = df.merge(isi[['export_id'] + list(isi_rename.values())], on='export_id')
    df = df.merge(pss[['export_id'] + list(pss_rename.values())], on='export_id')
    df['phq9_total'] = df[list(phq_rename.values())].sum(axis=1)

    item_cols = list(phq_rename.values()) + list(gad_rename.values()) + list(isi_rename.values()) + list(pss_rename.values())

    # Key comparisons
    rng = np.random.RandomState(RANDOM_SEED)
    comparisons = [
        ('None_vs_Mild', df[df['phq9_total'] <= 4], df[(df['phq9_total'] >= 5) & (df['phq9_total'] <= 9)]),
        ('None_vs_Severe', df[df['phq9_total'] <= 4], df[df['phq9_total'] >= 20]),
        ('Mild_vs_Severe', df[(df['phq9_total'] >= 5) & (df['phq9_total'] <= 9)], df[df['phq9_total'] >= 20]),
    ]

    print(f"\n{'Comparison':<25} {'WJ':>6} {'WJ_p':>8} {'NCT_struct_p':>14} {'NCT_str_p':>11} {'NCT_max_edge':>14}")
    print("-" * 85)

    for name, df_a, df_b in comparisons:
        da = df_a[item_cols].dropna()
        db = df_b[item_cols].dropna()
        # Subsample for speed
        if len(da) > MAX_PERM_N:
            da = da.iloc[rng.choice(len(da), MAX_PERM_N, replace=False)]
        if len(db) > MAX_PERM_N:
            db = db.iloc[rng.choice(len(db), MAX_PERM_N, replace=False)]

        # WJ
        wj_res = permutation_test_wj(da, db)
        # NCT
        nct_res = network_comparison_test(da, db)

        combined = {**wj_res, **nct_res, 'comparison': name, 'dataset': 'Xinxiang_NCT'}
        results.append(combined)

        print(f"{name:<25} {wj_res['wj_unsigned']:>6.4f} {wj_res['p_wj_unsigned']:>8.4f} {nct_res['nct_p_structure']:>14.4f} {nct_res['nct_p_strength']:>11.4f} {nct_res['nct_max_edge_diff']:>14.4f}")

    # Summary: what NCT tells you vs what WJ tells you
    print("\n  NCT VERDICT vs WJ VERDICT:")
    for r in results:
        nct_verdict = "Different" if r['nct_structure_significant'] else "Not different"
        wj_magnitude = f"WJ={r['wj_unsigned']:.3f} ({(1-r['wj_unsigned'])*100:.1f}% reorganization)"
        print(f"  {r['comparison']}: NCT={nct_verdict} | {wj_magnitude}")

    return results


# ============================================================================
# PART 3: EFFECT SIZES
# ============================================================================

def compute_effect_sizes():
    """Compute Cohen's d for WJ differences from primary results."""
    print("\n" + "=" * 70)
    print("PART 3: EFFECT SIZES (Cohen's d)")
    print("=" * 70)

    primary = pd.read_csv(os.path.join(RESULTS_DIR, "psychology_wj_all_results.csv"))

    effect_sizes = []
    for _, row in primary.iterrows():
        wj = row['wj_unsigned']
        perm_mean = row.get('perm_wj_mean', np.nan)
        perm_std = row.get('perm_wj_std', np.nan)

        if not np.isnan(perm_mean) and not np.isnan(perm_std) and perm_std > 0:
            # Cohen's d: (observed - null mean) / null SD
            d = (wj - perm_mean) / perm_std
            # Negative d means WJ is LOWER than null (more reorganization than expected)
            effect_sizes.append({
                'dataset': row['dataset'],
                'comparison': row['comparison'],
                'wj_unsigned': wj,
                'perm_null_mean': perm_mean,
                'perm_null_std': perm_std,
                'cohens_d': d,
                'abs_cohens_d': abs(d),
                'effect_magnitude': 'large' if abs(d) >= 0.8 else 'medium' if abs(d) >= 0.5 else 'small',
                'p_fdr': row.get('p_fdr', np.nan)
            })

    es_df = pd.DataFrame(effect_sizes)
    es_df = es_df.sort_values('abs_cohens_d', ascending=False)
    es_df.to_csv(os.path.join(RESULTS_DIR, "effect_sizes.csv"), index=False)

    print(f"\n{'Dataset':<15} {'Comparison':<35} {'d':>8} {'Magnitude':>10}")
    print("-" * 75)
    for _, row in es_df.iterrows():
        print(f"{row['dataset']:<15} {row['comparison']:<35} {row['cohens_d']:>8.2f} {row['effect_magnitude']:>10}")

    n_large = len(es_df[es_df['effect_magnitude'] == 'large'])
    n_medium = len(es_df[es_df['effect_magnitude'] == 'medium'])
    n_small = len(es_df[es_df['effect_magnitude'] == 'small'])
    print(f"\n  Summary: {n_large} large, {n_medium} medium, {n_small} small effect sizes")

    return es_df


# ============================================================================
# PART 4: SENSITIVITY ANALYSIS
# ============================================================================

def sensitivity_analysis():
    """Test robustness across thresholds and correlation methods."""
    print("\n" + "=" * 70)
    print("PART 4: SENSITIVITY ANALYSIS")
    print("=" * 70)

    # Load Xinxiang
    phq = pd.read_csv(os.path.join(DATA_DIR, "phq9.csv"))
    gad = pd.read_csv(os.path.join(DATA_DIR, "gad7.csv"))
    isi = pd.read_csv(os.path.join(DATA_DIR, "isi.csv"))
    pss = pd.read_csv(os.path.join(DATA_DIR, "pss.csv"))

    phq_rename = {c: f"PHQ_{c.replace('question', 'q')}" for c in phq.columns if c.startswith('question')}
    gad_rename = {c: f"GAD_{c.replace('question', 'q')}" for c in gad.columns if c.startswith('question')}
    isi_rename = {c: f"ISI_{c.replace('question', 'q')}" for c in isi.columns if c.startswith('question')}
    pss_rename = {c: f"PSS_{c.replace('question', 'q')}" for c in pss.columns if c.startswith('question')}

    phq = phq.rename(columns=phq_rename)
    gad = gad.rename(columns=gad_rename)
    isi = isi.rename(columns=isi_rename)
    pss = pss.rename(columns=pss_rename)

    df = phq[['export_id'] + list(phq_rename.values())].copy()
    df = df.merge(gad[['export_id'] + list(gad_rename.values())], on='export_id')
    df = df.merge(isi[['export_id'] + list(isi_rename.values())], on='export_id')
    df = df.merge(pss[['export_id'] + list(pss_rename.values())], on='export_id')
    df['phq9_total'] = df[list(phq_rename.values())].sum(axis=1)
    item_cols = list(phq_rename.values()) + list(gad_rename.values()) + list(isi_rename.values()) + list(pss_rename.values())

    rng = np.random.RandomState(RANDOM_SEED)
    df_none = df[df['phq9_total'] <= 4][item_cols].dropna()
    df_severe = df[df['phq9_total'] >= 20][item_cols].dropna()

    # Subsample
    if len(df_none) > MAX_PERM_N:
        df_none = df_none.iloc[rng.choice(len(df_none), MAX_PERM_N, replace=False)]

    # --- 4A: Binary Jaccard threshold sweep ---
    print("\n--- 4A: Binary Jaccard threshold sweep (None vs Severe) ---")
    corr_none_s = compute_correlation_matrix(df_none, 'spearman')
    corr_sev_s = compute_correlation_matrix(df_severe, 'spearman')
    vec_none = extract_upper_triangle(corr_none_s)
    vec_sev = extract_upper_triangle(corr_sev_s)

    thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
    threshold_results = []
    print(f"  {'Threshold':>10} {'Binary_WJ':>10} {'Edges_A':>10} {'Edges_B':>10}")
    print("  " + "-" * 45)
    for t in thresholds:
        bj = binary_jaccard(vec_none, vec_sev, threshold=t)
        edges_a = int(np.sum(np.abs(vec_none) >= t))
        edges_b = int(np.sum(np.abs(vec_sev) >= t))
        threshold_results.append({'threshold': t, 'binary_wj': bj,
                                  'edges_a': edges_a, 'edges_b': edges_b})
        print(f"  {t:>10.2f} {bj:>10.4f} {edges_a:>10} {edges_b:>10}")

    # --- 4B: Correlation method comparison ---
    print("\n--- 4B: Spearman vs Pearson (all severity levels) ---")
    method_results = []
    severities = {
        'None': df[df['phq9_total'] <= 4],
        'Mild': df[(df['phq9_total'] >= 5) & (df['phq9_total'] <= 9)],
        'Moderate': df[(df['phq9_total'] >= 10) & (df['phq9_total'] <= 14)],
        'Severe': df[df['phq9_total'] >= 20]
    }

    print(f"  {'Comparison':<25} {'WJ_Spearman':>12} {'WJ_Pearson':>12} {'Difference':>12}")
    print("  " + "-" * 65)
    df_baseline = severities['None'][item_cols].dropna()
    if len(df_baseline) > MAX_PERM_N:
        df_baseline = df_baseline.iloc[rng.choice(len(df_baseline), MAX_PERM_N, replace=False)]

    for sev_name in ['Mild', 'Moderate', 'Severe']:
        df_sev = severities[sev_name][item_cols].dropna()
        if len(df_sev) > MAX_PERM_N:
            df_sev = df_sev.iloc[rng.choice(len(df_sev), MAX_PERM_N, replace=False)]
        if len(df_sev) >= 30:
            cs_s = compute_correlation_matrix(df_baseline, 'spearman')
            cs_p = compute_correlation_matrix(df_baseline, 'pearson')
            ct_s = compute_correlation_matrix(df_sev, 'spearman')
            ct_p = compute_correlation_matrix(df_sev, 'pearson')

            wj_s = weighted_jaccard(extract_upper_triangle(cs_s), extract_upper_triangle(ct_s))
            wj_p = weighted_jaccard(extract_upper_triangle(cs_p), extract_upper_triangle(ct_p))
            diff = abs(wj_s - wj_p)
            method_results.append({'comparison': f'None_vs_{sev_name}',
                                   'wj_spearman': wj_s, 'wj_pearson': wj_p, 'difference': diff})
            print(f"  None_vs_{sev_name:<19} {wj_s:>12.4f} {wj_p:>12.4f} {diff:>12.4f}")

    # --- 4C: Dose-response monotonicity test (Spearman rank correlation) ---
    print("\n--- 4C: Dose-response monotonicity (Spearman tau) ---")
    # WJ values from primary results
    primary = pd.read_csv(os.path.join(RESULTS_DIR, "psychology_wj_all_results.csv"))
    xin_dose = primary[(primary['dataset'] == 'Xinxiang') &
                        primary['comparison'].str.startswith('None_vs_')]
    if len(xin_dose) >= 3:
        severity_order = {'Mild': 1, 'Moderate': 2, 'ModSevere': 3, 'Severe': 4}
        xin_dose = xin_dose.copy()
        xin_dose['sev_rank'] = xin_dose['comparison'].apply(
            lambda x: severity_order.get(x.split('_vs_')[1], 0))
        xin_dose = xin_dose.sort_values('sev_rank')
        tau, p_tau = stats.kendalltau(xin_dose['sev_rank'], xin_dose['wj_unsigned'])
        print(f"  Kendall tau = {tau:.4f}, p = {p_tau:.4f}")
        print(f"  {'MONOTONIC DOSE-RESPONSE CONFIRMED' if tau < 0 and p_tau < 0.05 else 'NOT confirmed'}")

    # Save sensitivity results
    pd.DataFrame(threshold_results).to_csv(
        os.path.join(RESULTS_DIR, "sensitivity_threshold_sweep.csv"), index=False)
    pd.DataFrame(method_results).to_csv(
        os.path.join(RESULTS_DIR, "sensitivity_correlation_method.csv"), index=False)

    return threshold_results, method_results


# ============================================================================
# PART 5: WITHIN-PERSON WJ TRAJECTORY
# ============================================================================

def within_person_analysis():
    """Compute within-person WJ across timepoints (AHI-CES-D)."""
    print("\n" + "=" * 70)
    print("PART 5: WITHIN-PERSON WJ TRAJECTORY")
    print("=" * 70)

    df = pd.read_csv(os.path.join(DATA_DIR, "ahi_cesd", "ahi-cesd.csv"))
    ahi_cols = [f"ahi{i:02d}" for i in range(1, 25)]
    cesd_cols = [f"cesd{i:02d}" for i in range(1, 21)]
    item_cols = ahi_cols + cesd_cols

    # For within-person analysis, we need participants with data at multiple timepoints
    # Can't compute full correlation matrix within one person (only 1 observation per timepoint)
    # Instead: compute person-level ITEM PROFILE similarity across timepoints
    # This is WJ on the item response VECTOR, not the correlation matrix

    print("  Note: Within-person WJ uses item response profile vectors, not correlation matrices")
    print("  (Each person has only 1 observation per timepoint — can't compute pairwise correlations)")
    print("  Profile WJ measures how much an individual's symptom PATTERN changes over time")

    # Find participants with baseline + at least one follow-up
    participants = df['id'].unique()
    occasions_available = df.groupby('id')['occasion'].apply(list).to_dict()

    # Compute profile WJ for each participant (baseline vs each timepoint)
    person_wj = []
    for pid in participants:
        pdata = df[df['id'] == pid]
        if 0 not in pdata['occasion'].values:
            continue
        baseline_row = pdata[pdata['occasion'] == 0][item_cols].values
        if baseline_row.shape[0] == 0 or np.any(np.isnan(baseline_row)):
            continue
        baseline_vec = baseline_row[0].astype(float)

        for occ in range(1, 6):
            occ_data = pdata[pdata['occasion'] == occ][item_cols].values
            if occ_data.shape[0] == 0 or np.any(np.isnan(occ_data)):
                continue
            occ_vec = occ_data[0].astype(float)

            # WJ on raw item vectors (treating as continuous weights)
            wj = weighted_jaccard(baseline_vec, occ_vec)
            # Also compute change in total scores
            cesd_base = baseline_vec[len(ahi_cols):].sum()
            cesd_occ = occ_vec[len(ahi_cols):].sum()
            ahi_base = baseline_vec[:len(ahi_cols)].sum()
            ahi_occ = occ_vec[:len(ahi_cols)].sum()

            person_wj.append({
                'participant': pid,
                'occasion': occ,
                'profile_wj': wj,
                'cesd_baseline': cesd_base,
                'cesd_timepoint': cesd_occ,
                'cesd_change': cesd_occ - cesd_base,
                'cesd_pct_change': (cesd_occ - cesd_base) / max(cesd_base, 1) * 100,
                'ahi_baseline': ahi_base,
                'ahi_timepoint': ahi_occ,
                'ahi_change': ahi_occ - ahi_base
            })

    pwj_df = pd.DataFrame(person_wj)
    pwj_df.to_csv(os.path.join(RESULTS_DIR, "within_person_profile_wj.csv"), index=False)

    print(f"\n  Total person-timepoint observations: {len(pwj_df)}")
    print(f"  Unique participants: {pwj_df['participant'].nunique()}")

    # --- Correlation between profile WJ and symptom change ---
    print("\n--- Profile WJ vs Symptom Change ---")
    for occ in sorted(pwj_df['occasion'].unique()):
        occ_data = pwj_df[pwj_df['occasion'] == occ]
        if len(occ_data) >= 20:
            rho, p = stats.spearmanr(occ_data['profile_wj'], occ_data['cesd_change'])
            print(f"  Occasion {occ} (n={len(occ_data)}): rho(profile_WJ, cesd_change) = {rho:.4f}, p = {p:.4f}")

    # --- Average profile WJ by occasion ---
    print("\n--- Average profile WJ by occasion ---")
    for occ in sorted(pwj_df['occasion'].unique()):
        occ_data = pwj_df[pwj_df['occasion'] == occ]
        mean_wj = occ_data['profile_wj'].mean()
        std_wj = occ_data['profile_wj'].std()
        print(f"  Occasion {occ}: mean WJ = {mean_wj:.4f} +/- {std_wj:.4f}, n={len(occ_data)}")

    # --- Plot: profile WJ distribution by occasion ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Box plot by occasion
    occasions_present = sorted(pwj_df['occasion'].unique())
    time_labels = {1: '7d', 2: '14d', 3: '38d', 4: '98d', 5: '189d'}
    box_data = [pwj_df[pwj_df['occasion'] == o]['profile_wj'].values for o in occasions_present]
    bp = axes[0].boxplot(box_data, labels=[time_labels.get(o, str(o)) for o in occasions_present],
                         patch_artist=True)
    colors = sns.color_palette("colorblind", len(occasions_present))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    axes[0].set_ylabel("Profile WJ (vs Baseline)", fontsize=12)
    axes[0].set_xlabel("Timepoint", fontsize=12)
    axes[0].set_title("Within-Person Profile Stability Over Time", fontsize=13)

    # Scatter: profile WJ vs symptom change (last timepoint)
    last_occ = max(occasions_present)
    last_data = pwj_df[pwj_df['occasion'] == last_occ]
    axes[1].scatter(last_data['profile_wj'], last_data['cesd_change'],
                    alpha=0.6, color='#0072B2', s=40)
    rho, p = stats.spearmanr(last_data['profile_wj'], last_data['cesd_change'])
    axes[1].set_xlabel(f"Profile WJ (Baseline vs {time_labels.get(last_occ, str(last_occ))})", fontsize=12)
    axes[1].set_ylabel("CES-D Change (negative = improvement)", fontsize=12)
    axes[1].set_title(f"Profile Stability vs Symptom Change (rho={rho:.3f}, p={p:.3f})", fontsize=13)
    axes[1].axhline(y=0, color='gray', linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "within_person_profile_wj.png"), dpi=DPI, bbox_inches='tight')
    plt.close()
    print("  Saved: within_person_profile_wj.png")

    return pwj_df


# ============================================================================
# PART 6: RESPONDER ANALYSIS (AHI-CES-D)
# ============================================================================

def responder_analysis_ahi():
    """Responder vs non-responder architecture in AHI-CES-D."""
    print("\n" + "=" * 70)
    print("PART 6: RESPONDER ANALYSIS (AHI-CES-D)")
    print("=" * 70)

    df = pd.read_csv(os.path.join(DATA_DIR, "ahi_cesd", "ahi-cesd.csv"))
    ahi_cols = [f"ahi{i:02d}" for i in range(1, 25)]
    cesd_cols = [f"cesd{i:02d}" for i in range(1, 21)]
    item_cols = ahi_cols + cesd_cols

    results = []

    # Define responders based on CES-D change (baseline to last available)
    participants = df['id'].unique()
    responder_data = []
    for pid in participants:
        pdata = df[df['id'] == pid]
        if 0 not in pdata['occasion'].values:
            continue
        baseline_cesd = pdata[pdata['occasion'] == 0][cesd_cols].sum(axis=1).values[0]
        # Find last available timepoint
        last_occ = pdata['occasion'].max()
        if last_occ == 0:
            continue
        last_cesd = pdata[pdata['occasion'] == last_occ][cesd_cols].sum(axis=1).values[0]
        cesd_change = last_cesd - baseline_cesd
        pct_change = cesd_change / max(baseline_cesd, 1) * 100

        responder_data.append({
            'id': pid,
            'cesd_baseline': baseline_cesd,
            'cesd_last': last_cesd,
            'cesd_change': cesd_change,
            'cesd_pct_change': pct_change,
            'last_occasion': last_occ
        })

    resp_df = pd.DataFrame(responder_data)

    # Split by median CES-D change
    median_change = resp_df['cesd_change'].median()
    improvers = resp_df[resp_df['cesd_change'] < median_change]['id'].values
    non_improvers = resp_df[resp_df['cesd_change'] >= median_change]['id'].values

    print(f"  Total participants with baseline + follow-up: {len(resp_df)}")
    print(f"  Median CES-D change: {median_change:.1f}")
    print(f"  Improvers (below median): n={len(improvers)}")
    print(f"  Non-improvers (at/above median): n={len(non_improvers)}")

    # Compare BASELINE architectures
    df_imp_base = df[(df['id'].isin(improvers)) & (df['occasion'] == 0)][item_cols].dropna()
    df_nonimp_base = df[(df['id'].isin(non_improvers)) & (df['occasion'] == 0)][item_cols].dropna()

    if len(df_imp_base) >= 20 and len(df_nonimp_base) >= 20:
        res = permutation_test_wj(df_imp_base, df_nonimp_base)
        ci = bootstrap_ci_wj(df_imp_base, df_nonimp_base)
        res.update(ci)
        res['comparison'] = 'Improver_vs_NonImprover_Baseline'
        res['dataset'] = 'AHI-CES-D'
        results.append(res)
        print(f"\n  Baseline architecture: Improvers(n={len(df_imp_base)}) vs Non-improvers(n={len(df_nonimp_base)})")
        print(f"  WJ = {res['wj_unsigned']:.4f} [{ci['wj_unsigned_ci_lower']:.4f}-{ci['wj_unsigned_ci_upper']:.4f}], p = {res['p_wj_unsigned']:.4f}")

        if res['p_wj_unsigned'] < 0.05:
            print("  ** BASELINE ARCHITECTURE DIFFERS — WJ may predict treatment response **")
        else:
            print("  Baseline architecture does not significantly differ between groups")

    # Also check: does amount of profile change (within-person WJ) differ?
    print("\n--- Profile change magnitude: Improvers vs Non-improvers ---")
    pwj_file = os.path.join(RESULTS_DIR, "within_person_profile_wj.csv")
    if os.path.exists(pwj_file):
        pwj_df = pd.read_csv(pwj_file)
        imp_wj = pwj_df[pwj_df['participant'].isin(improvers)]['profile_wj']
        nonimp_wj = pwj_df[pwj_df['participant'].isin(non_improvers)]['profile_wj']
        if len(imp_wj) >= 10 and len(nonimp_wj) >= 10:
            u_stat, p_mwu = stats.mannwhitneyu(imp_wj, nonimp_wj, alternative='two-sided')
            print(f"  Improvers mean profile WJ: {imp_wj.mean():.4f}")
            print(f"  Non-improvers mean profile WJ: {nonimp_wj.mean():.4f}")
            print(f"  Mann-Whitney U p = {p_mwu:.4f}")

    return results


# ============================================================================
# PART 7: COMPREHENSIVE FIGURES
# ============================================================================

def plot_nct_vs_wj_comparison(nct_results):
    """Visual comparison of NCT vs WJ information content."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    comparisons = [r['comparison'] for r in nct_results]
    wj_vals = [r['wj_unsigned'] for r in nct_results]
    nct_struct = ['Sig' if r['nct_structure_significant'] else 'NS' for r in nct_results]
    nct_strength = ['Sig' if r['nct_strength_significant'] else 'NS' for r in nct_results]

    # Panel A: WJ provides continuous measure
    colors = ['#D55E00' if s == 'Sig' else '#999999' for s in nct_struct]
    bars = axes[0].bar(range(len(comparisons)), wj_vals, color=colors, edgecolor='black', linewidth=0.5)
    axes[0].set_xticks(range(len(comparisons)))
    axes[0].set_xticklabels(comparisons, rotation=30, ha='right', fontsize=10)
    axes[0].set_ylabel("Weighted Jaccard", fontsize=12)
    axes[0].set_title("WJ: Continuous Reorganization Magnitude", fontsize=13)
    axes[0].set_ylim(0, 1.05)

    # Annotate with reorganization %
    for i, (v, s) in enumerate(zip(wj_vals, nct_struct)):
        axes[0].text(i, v + 0.02, f"{(1-v)*100:.0f}%\nNCT:{s}", ha='center', fontsize=9)

    # Panel B: NCT gives only binary verdict
    nct_binary = [1 if s == 'Sig' else 0 for s in nct_struct]
    colors_b = ['#D55E00' if b else '#999999' for b in nct_binary]
    axes[1].bar(range(len(comparisons)), nct_binary, color=colors_b, edgecolor='black', linewidth=0.5)
    axes[1].set_xticks(range(len(comparisons)))
    axes[1].set_xticklabels(comparisons, rotation=30, ha='right', fontsize=10)
    axes[1].set_ylabel("NCT Result (1=Different, 0=Not)", fontsize=12)
    axes[1].set_title("NCT: Binary Structure Test", fontsize=13)
    axes[1].set_ylim(-0.1, 1.5)

    for i, s in enumerate(nct_struct):
        axes[1].text(i, nct_binary[i] + 0.05, s, ha='center', fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "nct_vs_wj_comparison.png"), dpi=DPI, bbox_inches='tight')
    plt.close()
    print("  Saved: nct_vs_wj_comparison.png")


def plot_berle_trajectory(berle_results):
    """Plot Berle PTSD treatment trajectory."""
    trajectory = [r for r in berle_results if 'Baseline_vs_' in r.get('comparison', '')]
    if not trajectory:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    tp_order = {'Post': 1, '3month': 2, '9month': 3}
    tp_labels = {'Post': 'Post-CBT', '3month': '3 months', '9month': '9 months'}

    x_pos = []
    wj_vals = []
    ci_lo = []
    ci_hi = []
    p_vals = []

    for r in trajectory:
        tp = r['comparison'].split('_vs_')[1]
        if tp in tp_order:
            x_pos.append(tp_order[tp])
            wj_vals.append(r['wj_unsigned'])
            ci_lo.append(r.get('wj_unsigned_ci_lower', r['wj_unsigned']))
            ci_hi.append(r.get('wj_unsigned_ci_upper', r['wj_unsigned']))
            p_vals.append(r['p_wj_unsigned'])

    errors_lo = [max(0, wj - lo) if not np.isnan(lo) else 0 for wj, lo in zip(wj_vals, ci_lo)]
    errors_hi = [max(0, hi - wj) if not np.isnan(hi) else 0 for wj, hi in zip(wj_vals, ci_hi)]

    ax.errorbar(x_pos, wj_vals, yerr=[errors_lo, errors_hi],
                marker='s', markersize=10, capsize=5, linewidth=2, color='#CC79A7')

    for i, (x, p) in enumerate(zip(x_pos, p_vals)):
        marker = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        ax.text(x, wj_vals[i] + errors_hi[i] + 0.01, marker, ha='center', fontsize=12)

    ax.set_xticks(list(tp_order.values()))
    ax.set_xticklabels(list(tp_labels.values()), fontsize=12)
    ax.set_ylabel("WJ (Baseline vs Timepoint)", fontsize=14)
    ax.set_xlabel("Treatment Phase", fontsize=14)
    ax.set_title("Berle PTSD: Symptom Architecture Through Trauma-Focused CBT", fontsize=14)
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "berle_ptsd_treatment_trajectory.png"), dpi=DPI, bbox_inches='tight')
    plt.close()
    print("  Saved: berle_ptsd_treatment_trajectory.png")


def plot_sensitivity_threshold(threshold_results):
    """Plot binary WJ across thresholds."""
    tdf = pd.DataFrame(threshold_results)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(tdf['threshold'], tdf['binary_wj'], 'o-', markersize=8, linewidth=2, color='#009E73')
    ax.set_xlabel("Edge Threshold (|r|)", fontsize=14)
    ax.set_ylabel("Binary Jaccard Similarity", fontsize=14)
    ax.set_title("Sensitivity: Binary WJ Across Thresholds (None vs Severe)", fontsize=14)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.3, label='50% overlap')
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "sensitivity_threshold_sweep.png"), dpi=DPI, bbox_inches='tight')
    plt.close()
    print("  Saved: sensitivity_threshold_sweep.png")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("PSYCHOLOGY WJ — STRENGTHENING ANALYSES")
    print("Author: Drake H. Harbert (D.H.H.) | Inner Architecture LLC")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    all_results = []

    # Part 1: Berle PTSD
    try:
        berle_datasets, berle_raw = load_berle_ptsd()
        berle_results = analyze_berle(berle_datasets, berle_raw)
        all_results.extend(berle_results)
    except Exception as e:
        print(f"ERROR in Berle PTSD: {e}")
        import traceback; traceback.print_exc()
        berle_results = []

    # Part 2: NCT comparison
    try:
        nct_results = run_nct_comparison()
    except Exception as e:
        print(f"ERROR in NCT: {e}")
        import traceback; traceback.print_exc()
        nct_results = []

    # Part 3: Effect sizes
    try:
        es_df = compute_effect_sizes()
    except Exception as e:
        print(f"ERROR in effect sizes: {e}")
        import traceback; traceback.print_exc()

    # Part 4: Sensitivity
    try:
        threshold_res, method_res = sensitivity_analysis()
    except Exception as e:
        print(f"ERROR in sensitivity: {e}")
        import traceback; traceback.print_exc()
        threshold_res, method_res = [], []

    # Part 5: Within-person
    try:
        pwj_df = within_person_analysis()
    except Exception as e:
        print(f"ERROR in within-person: {e}")
        import traceback; traceback.print_exc()

    # Part 6: Responder analysis
    try:
        resp_results = responder_analysis_ahi()
        all_results.extend(resp_results)
    except Exception as e:
        print(f"ERROR in responder analysis: {e}")
        import traceback; traceback.print_exc()

    # Part 7: Figures
    print("\n" + "=" * 70)
    print("GENERATING STRENGTHENING FIGURES")
    print("=" * 70)

    if nct_results:
        plot_nct_vs_wj_comparison(nct_results)
    if berle_results:
        plot_berle_trajectory(berle_results)
    if threshold_res:
        plot_sensitivity_threshold(threshold_res)

    # Save all strengthening results
    if all_results:
        strength_df = pd.DataFrame(all_results)
        strength_df.to_csv(os.path.join(RESULTS_DIR, "strengthening_results.csv"), index=False)
        print(f"\n  Strengthening results saved: strengthening_results.csv")

    if nct_results:
        nct_df = pd.DataFrame(nct_results)
        nct_df.to_csv(os.path.join(RESULTS_DIR, "nct_comparison.csv"), index=False)
        print(f"  NCT comparison saved: nct_comparison.csv")

    # Update provenance
    provenance_path = os.path.join(RESULTS_DIR, "provenance.json")
    if os.path.exists(provenance_path):
        with open(provenance_path) as f:
            prov = json.load(f)
    else:
        prov = {}

    prov['strengthening_analyses'] = {
        'berle_ptsd': {'n': 131, 'instruments': 'PCL-17 + PWI-8', 'timepoints': 4,
                       'source': 'osf.io/b24dm'},
        'nct_comparison': 'implemented and compared with WJ',
        'effect_sizes': 'Cohen d from permutation null',
        'sensitivity': {'threshold_sweep': len(threshold_res) if threshold_res else 0,
                        'correlation_methods': ['spearman', 'pearson']},
        'within_person': 'profile WJ trajectory',
        'responder_analysis': 'baseline architecture vs outcome',
        'execution_date': datetime.now().strftime('%Y-%m-%d')
    }
    with open(provenance_path, 'w') as f:
        json.dump(prov, f, indent=2)

    print("\n" + "=" * 70)
    print("STRENGTHENING PIPELINE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
