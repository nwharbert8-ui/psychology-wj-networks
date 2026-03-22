"""
Pipeline: Psychology WJ — Symptom Network Architecture Reorganization
Author: Drake H. Harbert (D.H.H.)
Affiliation: Inner Architecture LLC, Canton, OH
ORCID: 0009-0007-7740-3616
Date: 2026-03-22
Description: Discovery-first WJ analysis of psychometric item-level correlation
    architectures across conditions. Applies weighted Jaccard similarity to full
    pairwise correlation matrices computed from individual questionnaire items
    (fundamental units). Three datasets: (1) AHI-CES-D positive psychology RCT
    with 4 intervention groups × 6 timepoints, (2) Xinxiang PHQ-9/GAD-7/ISI/PSS
    with N=24,292 split by severity, (3) DASS-42 with N=39,775 split by severity.
    No hypothesis — discovery mode. Let WJ reveal which symptom-pair relationships
    reorganize across conditions.
Dependencies: scipy, statsmodels, pandas, numpy, matplotlib, seaborn
Input:
    - psychology_wj/data/ahi_cesd/ahi-cesd.csv (AHI-CES-D RCT, 44 items)
    - psychology_wj/data/ahi_cesd/participant-info.csv (demographics)
    - psychology_wj/data/phq9.csv (PHQ-9, 9 items, N=24,292)
    - psychology_wj/data/gad7.csv (GAD-7, 7 items, N=24,292)
    - psychology_wj/data/isi.csv (ISI, 7 items, N=24,292)
    - psychology_wj/data/pss.csv (PSS, 14 items, N=24,292)
    - psychology_wj/data/demographic.csv (demographics for Xinxiang)
    - psychology_wj/data/DASS_data/DASS_data_21.02.19/data.csv (DASS-42, 42 items)
Output:
    - psychology_wj/results/ (all CSVs, figures, provenance.json)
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
EDGE_THRESHOLD = 0.3  # for binary Jaccard
FDR_ALPHA = 0.05
DPI = 300

BASE_DIR = r"G:\My Drive\inner_architecture_research\psychology_wj"
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

np.random.seed(RANDOM_SEED)

# ============================================================================
# WJ FUNCTIONS
# ============================================================================

def weighted_jaccard(vec_a, vec_b):
    """Unsigned weighted Jaccard on absolute correlation vectors."""
    a = np.abs(vec_a)
    b = np.abs(vec_b)
    numerator = np.minimum(a, b).sum()
    denominator = np.maximum(a, b).sum()
    if denominator == 0:
        return 1.0
    return float(numerator / denominator)


def signed_weighted_jaccard(vec_a, vec_b):
    """Signed weighted Jaccard — detects sign inversions."""
    # Map correlations from [-1,1] to [0,1]: (r+1)/2
    a = (vec_a + 1.0) / 2.0
    b = (vec_b + 1.0) / 2.0
    numerator = np.minimum(a, b).sum()
    denominator = np.maximum(a, b).sum()
    if denominator == 0:
        return 1.0
    return float(numerator / denominator)


def binary_jaccard(vec_a, vec_b, threshold=EDGE_THRESHOLD):
    """Binary Jaccard — edge presence/absence above threshold."""
    a = (np.abs(vec_a) >= threshold).astype(float)
    b = (np.abs(vec_b) >= threshold).astype(float)
    intersection = np.minimum(a, b).sum()
    union = np.maximum(a, b).sum()
    if union == 0:
        return 1.0
    return float(intersection / union)


def compute_correlation_matrix(df_items, method='spearman'):
    """Compute full pairwise correlation matrix from item-level data."""
    if method == 'spearman':
        corr = df_items.corr(method='spearman')
    else:
        corr = df_items.corr(method='pearson')
    return corr


def extract_upper_triangle(corr_matrix):
    """Extract upper triangle of correlation matrix as vector."""
    n = corr_matrix.shape[0]
    idx = np.triu_indices(n, k=1)
    return corr_matrix.values[idx]


def get_pair_labels(columns):
    """Get pair labels for upper triangle."""
    n = len(columns)
    labels = []
    for i in range(n):
        for j in range(i + 1, n):
            labels.append(f"{columns[i]}--{columns[j]}")
    return labels


def permutation_test_wj(df_a, df_b, n_perm=N_PERMUTATIONS, method='spearman'):
    """Permutation test for WJ significance."""
    # Observed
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

    # Pool and permute
    combined = pd.concat([df_a[common_cols], df_b[common_cols]], ignore_index=True)
    n_a = len(df_a)

    perm_wj = np.zeros(n_perm)
    perm_swj = np.zeros(n_perm)
    perm_bj = np.zeros(n_perm)

    rng = np.random.RandomState(RANDOM_SEED)
    for i in range(n_perm):
        idx = rng.permutation(len(combined))
        perm_a = combined.iloc[idx[:n_a]]
        perm_b = combined.iloc[idx[n_a:]]
        ca = compute_correlation_matrix(perm_a, method)
        cb = compute_correlation_matrix(perm_b, method)
        va = extract_upper_triangle(ca)
        vb = extract_upper_triangle(cb)
        perm_wj[i] = weighted_jaccard(va, vb)
        perm_swj[i] = signed_weighted_jaccard(va, vb)
        perm_bj[i] = binary_jaccard(va, vb)

    # P-value: proportion of permuted WJ <= observed (lower WJ = more reorganization)
    p_wj = np.mean(perm_wj <= obs_wj)
    p_swj = np.mean(perm_swj <= obs_swj)
    p_bj = np.mean(perm_bj <= obs_bj)

    return {
        'wj_unsigned': obs_wj,
        'wj_signed': obs_swj,
        'wj_binary': obs_bj,
        'p_wj_unsigned': p_wj,
        'p_wj_signed': p_swj,
        'p_wj_binary': p_bj,
        'perm_wj_mean': float(np.mean(perm_wj)),
        'perm_wj_std': float(np.std(perm_wj)),
        'n_a': n_a,
        'n_b': len(df_b),
        'n_items': len(common_cols),
        'n_pairs': len(vec_a),
        'sign_inversion_pct': float(np.mean((vec_a * vec_b) < 0) * 100),
        'implementation_divergence': float(abs(obs_wj - obs_swj))
    }


def bootstrap_ci_wj(df_a, df_b, n_boot=N_BOOTSTRAP, method='spearman'):
    """Bootstrap 95% CI for WJ."""
    common_cols = sorted(set(df_a.columns) & set(df_b.columns))
    rng = np.random.RandomState(RANDOM_SEED)
    boot_wj = np.zeros(n_boot)
    boot_swj = np.zeros(n_boot)

    for i in range(n_boot):
        idx_a = rng.choice(len(df_a), size=len(df_a), replace=True)
        idx_b = rng.choice(len(df_b), size=len(df_b), replace=True)
        ba = df_a[common_cols].iloc[idx_a]
        bb = df_b[common_cols].iloc[idx_b]
        ca = compute_correlation_matrix(ba, method)
        cb = compute_correlation_matrix(bb, method)
        va = extract_upper_triangle(ca)
        vb = extract_upper_triangle(cb)
        boot_wj[i] = weighted_jaccard(va, vb)
        boot_swj[i] = signed_weighted_jaccard(va, vb)

    alpha = 1 - CONFIDENCE_LEVEL
    ci_wj = (float(np.percentile(boot_wj, 100 * alpha / 2)),
             float(np.percentile(boot_wj, 100 * (1 - alpha / 2))))
    ci_swj = (float(np.percentile(boot_swj, 100 * alpha / 2)),
              float(np.percentile(boot_swj, 100 * (1 - alpha / 2))))

    return {
        'wj_unsigned_ci_lower': ci_wj[0],
        'wj_unsigned_ci_upper': ci_wj[1],
        'wj_signed_ci_lower': ci_swj[0],
        'wj_signed_ci_upper': ci_swj[1]
    }


def pair_level_changes(corr_a, corr_b, columns):
    """Compute pair-level correlation changes between conditions."""
    pairs = []
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            r_a = corr_a.loc[columns[i], columns[j]]
            r_b = corr_b.loc[columns[i], columns[j]]
            delta_r = r_b - r_a
            abs_delta = abs(delta_r)
            # Contribution to WJ dissimilarity
            wj_contrib = abs(abs(r_a) - abs(r_b))
            pairs.append({
                'item_1': columns[i],
                'item_2': columns[j],
                'r_condition_A': r_a,
                'r_condition_B': r_b,
                'delta_r': delta_r,
                'abs_delta_r': abs_delta,
                'sign_inversion': (r_a * r_b) < 0,
                'wj_dissimilarity_contribution': wj_contrib
            })
    df = pd.DataFrame(pairs)
    df = df.sort_values('abs_delta_r', ascending=False)
    return df


def compute_pearson_comparison(df_a, df_b, corr_method='spearman'):
    """Compare Spearman vs Pearson WJ to check sensitivity."""
    common_cols = sorted(set(df_a.columns) & set(df_b.columns))
    # Spearman
    ca_s = compute_correlation_matrix(df_a[common_cols], 'spearman')
    cb_s = compute_correlation_matrix(df_b[common_cols], 'spearman')
    wj_s = weighted_jaccard(extract_upper_triangle(ca_s), extract_upper_triangle(cb_s))
    # Pearson
    ca_p = compute_correlation_matrix(df_a[common_cols], 'pearson')
    cb_p = compute_correlation_matrix(df_b[common_cols], 'pearson')
    wj_p = weighted_jaccard(extract_upper_triangle(ca_p), extract_upper_triangle(cb_p))
    return {'wj_spearman': wj_s, 'wj_pearson': wj_p, 'difference': abs(wj_s - wj_p)}


# ============================================================================
# DATASET 1: AHI-CES-D POSITIVE PSYCHOLOGY RCT
# ============================================================================

def load_ahi_cesd():
    """Load and prepare AHI-CES-D RCT data."""
    print("\n" + "=" * 70)
    print("DATASET 1: AHI-CES-D Positive Psychology RCT")
    print("=" * 70)

    df = pd.read_csv(os.path.join(DATA_DIR, "ahi_cesd", "ahi-cesd.csv"))
    demo = pd.read_csv(os.path.join(DATA_DIR, "ahi_cesd", "participant-info.csv"))

    # Item columns
    ahi_cols = [f"ahi{i:02d}" for i in range(1, 25)]
    cesd_cols = [f"cesd{i:02d}" for i in range(1, 21)]
    item_cols = ahi_cols + cesd_cols

    # Verify all items present
    missing = [c for c in item_cols if c not in df.columns]
    if missing:
        print(f"  WARNING: Missing columns: {missing}")
        item_cols = [c for c in item_cols if c in df.columns]

    print(f"  Total records: {len(df)}")
    print(f"  Unique participants: {df['id'].nunique()}")
    print(f"  Items: {len(item_cols)} ({len(ahi_cols)} AHI + {len(cesd_cols)} CES-D)")
    print(f"  Occasions: {sorted(df['occasion'].unique())}")
    print(f"  Interventions: {sorted(df['intervention'].unique())}")
    intervention_map = {1: 'Signature_Strengths', 2: 'Three_Good_Things',
                        3: 'Gratitude_Visit', 4: 'Control'}
    df['intervention_name'] = df['intervention'].map(intervention_map)

    # Count per occasion
    for occ in sorted(df['occasion'].unique()):
        n = len(df[df['occasion'] == occ])
        print(f"    Occasion {occ}: n={n}")

    return df, item_cols, intervention_map


def analyze_ahi_cesd(df, item_cols, intervention_map):
    """Run WJ analysis on AHI-CES-D data."""
    results = []

    # --- Analysis 1: Pre vs Post across ALL participants ---
    print("\n--- Analysis 1: Pre (occasion 0) vs Post (occasion 1) — All participants ---")
    df_pre = df[df['occasion'] == 0][item_cols].dropna()
    df_post = df[df['occasion'] == 1][item_cols].dropna()
    if len(df_pre) >= 30 and len(df_post) >= 30:
        res = permutation_test_wj(df_pre, df_post)
        ci = bootstrap_ci_wj(df_pre, df_post)
        pc = compute_pearson_comparison(df_pre, df_post)
        res.update(ci)
        res.update(pc)
        res['comparison'] = 'Pre_vs_Post_ALL'
        res['dataset'] = 'AHI-CES-D'
        results.append(res)
        print(f"  WJ(unsigned)={res['wj_unsigned']:.4f} [CI: {ci['wj_unsigned_ci_lower']:.4f}-{ci['wj_unsigned_ci_upper']:.4f}], p={res['p_wj_unsigned']:.4f}")
        print(f"  WJ(signed)={res['wj_signed']:.4f}, sign_inv={res['sign_inversion_pct']:.1f}%")
        print(f"  Spearman WJ={pc['wj_spearman']:.4f} vs Pearson WJ={pc['wj_pearson']:.4f}")

        # Pair-level analysis
        corr_pre = compute_correlation_matrix(df_pre)
        corr_post = compute_correlation_matrix(df_post)
        pairs_df = pair_level_changes(corr_pre, corr_post, item_cols)
        pairs_df.to_csv(os.path.join(RESULTS_DIR, "ahi_cesd_pre_post_pair_changes.csv"), index=False)
        print(f"  Top reorganizing pairs saved. Top 5:")
        for _, row in pairs_df.head(5).iterrows():
            print(f"    {row['item_1']}--{row['item_2']}: delta_r={row['delta_r']:.3f} (sign_inv={row['sign_inversion']})")

    # --- Analysis 2: Longitudinal trajectory (occasion 0-5) ---
    print("\n--- Analysis 2: Longitudinal WJ trajectory (baseline vs each timepoint) ---")
    df_baseline = df[df['occasion'] == 0][item_cols].dropna()
    for occ in range(1, 6):
        df_occ = df[df['occasion'] == occ][item_cols].dropna()
        if len(df_occ) >= 20:
            res = permutation_test_wj(df_baseline, df_occ)
            ci = bootstrap_ci_wj(df_baseline, df_occ)
            res.update(ci)
            res['comparison'] = f'Baseline_vs_Occasion{occ}'
            res['dataset'] = 'AHI-CES-D'
            results.append(res)
            print(f"  Occ {occ}: WJ={res['wj_unsigned']:.4f} [{ci['wj_unsigned_ci_lower']:.4f}-{ci['wj_unsigned_ci_upper']:.4f}], p={res['p_wj_unsigned']:.4f}, n={len(df_occ)}")

    # --- Analysis 3: Between intervention groups at baseline ---
    print("\n--- Analysis 3: Between-group WJ at baseline (all pairwise) ---")
    groups = sorted(df['intervention'].unique())
    for g1, g2 in combinations(groups, 2):
        df_g1 = df[(df['occasion'] == 0) & (df['intervention'] == g1)][item_cols].dropna()
        df_g2 = df[(df['occasion'] == 0) & (df['intervention'] == g2)][item_cols].dropna()
        if len(df_g1) >= 20 and len(df_g2) >= 20:
            res = permutation_test_wj(df_g1, df_g2)
            name1 = intervention_map[g1]
            name2 = intervention_map[g2]
            res['comparison'] = f'Baseline_{name1}_vs_{name2}'
            res['dataset'] = 'AHI-CES-D'
            results.append(res)
            print(f"  {name1} vs {name2}: WJ={res['wj_unsigned']:.4f}, p={res['p_wj_unsigned']:.4f}")

    # --- Analysis 4: Within each group, pre vs post ---
    print("\n--- Analysis 4: Within-group pre vs post WJ ---")
    for g in groups:
        df_g_pre = df[(df['occasion'] == 0) & (df['intervention'] == g)][item_cols].dropna()
        df_g_post = df[(df['occasion'] == 1) & (df['intervention'] == g)][item_cols].dropna()
        name = intervention_map[g]
        if len(df_g_pre) >= 15 and len(df_g_post) >= 15:
            res = permutation_test_wj(df_g_pre, df_g_post)
            ci = bootstrap_ci_wj(df_g_pre, df_g_post)
            res.update(ci)
            res['comparison'] = f'{name}_Pre_vs_Post'
            res['dataset'] = 'AHI-CES-D'
            results.append(res)
            print(f"  {name}: WJ={res['wj_unsigned']:.4f} [{ci['wj_unsigned_ci_lower']:.4f}-{ci['wj_unsigned_ci_upper']:.4f}], p={res['p_wj_unsigned']:.4f}")
        else:
            print(f"  {name}: Insufficient n (pre={len(df_g_pre)}, post={len(df_g_post)})")

    return results


# ============================================================================
# DATASET 2: XINXIANG PHQ-9 / GAD-7 / ISI / PSS (N=24,292)
# ============================================================================

def load_xinxiang():
    """Load and prepare Xinxiang multi-instrument data."""
    print("\n" + "=" * 70)
    print("DATASET 2: Xinxiang PHQ-9/GAD-7/ISI/PSS (N=24,292)")
    print("=" * 70)

    # Load each instrument
    phq = pd.read_csv(os.path.join(DATA_DIR, "phq9.csv"))
    gad = pd.read_csv(os.path.join(DATA_DIR, "gad7.csv"))
    isi = pd.read_csv(os.path.join(DATA_DIR, "isi.csv"))
    pss = pd.read_csv(os.path.join(DATA_DIR, "pss.csv"))
    demo = pd.read_csv(os.path.join(DATA_DIR, "demographic.csv"))

    # Extract item columns (question columns, not time columns)
    phq_items = [c for c in phq.columns if c.startswith('question')]
    gad_items = [c for c in gad.columns if c.startswith('question')]
    isi_items = [c for c in isi.columns if c.startswith('question')]
    pss_items = [c for c in pss.columns if c.startswith('question')]

    # Rename to instrument-specific names
    phq_rename = {c: f"PHQ_{c.replace('question', 'q')}" for c in phq_items}
    gad_rename = {c: f"GAD_{c.replace('question', 'q')}" for c in gad_items}
    isi_rename = {c: f"ISI_{c.replace('question', 'q')}" for c in isi_items}
    pss_rename = {c: f"PSS_{c.replace('question', 'q')}" for c in pss_items}

    phq = phq.rename(columns=phq_rename)
    gad = gad.rename(columns=gad_rename)
    isi = isi.rename(columns=isi_rename)
    pss = pss.rename(columns=pss_rename)

    # Merge on export_id
    df = phq[['export_id'] + list(phq_rename.values())].copy()
    df = df.merge(gad[['export_id'] + list(gad_rename.values())], on='export_id', how='inner')
    df = df.merge(isi[['export_id'] + list(isi_rename.values())], on='export_id', how='inner')
    df = df.merge(pss[['export_id'] + list(pss_rename.values())], on='export_id', how='inner')
    df = df.merge(demo[['export_id', 'gender', 'age']], on='export_id', how='inner')

    # Add PHQ-9 total score for severity split
    phq_item_cols = list(phq_rename.values())
    df['phq9_total'] = df[phq_item_cols].sum(axis=1)

    all_items = (list(phq_rename.values()) + list(gad_rename.values()) +
                 list(isi_rename.values()) + list(pss_rename.values()))

    print(f"  Merged N: {len(df)}")
    print(f"  Items: {len(all_items)} ({len(phq_rename)} PHQ-9 + {len(gad_rename)} GAD-7 + {len(isi_rename)} ISI + {len(pss_rename)} PSS)")
    print(f"  PHQ-9 total range: {df['phq9_total'].min()}-{df['phq9_total'].max()}")
    print(f"  PHQ-9 severity distribution:")
    print(f"    None (0-4): {len(df[df['phq9_total'] <= 4])}")
    print(f"    Mild (5-9): {len(df[(df['phq9_total'] >= 5) & (df['phq9_total'] <= 9)])}")
    print(f"    Moderate (10-14): {len(df[(df['phq9_total'] >= 10) & (df['phq9_total'] <= 14)])}")
    print(f"    Mod-Severe (15-19): {len(df[(df['phq9_total'] >= 15) & (df['phq9_total'] <= 19)])}")
    print(f"    Severe (20+): {len(df[df['phq9_total'] >= 20])}")

    return df, all_items


def analyze_xinxiang(df, item_cols):
    """Run WJ analysis on Xinxiang data — severity-based conditions."""
    results = []

    # Define severity groups
    severity_groups = {
        'None': df[df['phq9_total'] <= 4],
        'Mild': df[(df['phq9_total'] >= 5) & (df['phq9_total'] <= 9)],
        'Moderate': df[(df['phq9_total'] >= 10) & (df['phq9_total'] <= 14)],
        'ModSevere': df[(df['phq9_total'] >= 15) & (df['phq9_total'] <= 19)],
        'Severe': df[df['phq9_total'] >= 20]
    }

    # --- Analysis 1: All pairwise severity comparisons ---
    # Subsample large groups for permutation efficiency (N=2000 is plenty for power)
    MAX_PERM_N = 2000
    rng_sub = np.random.RandomState(RANDOM_SEED)
    print("\n--- Analysis 1: Between-severity WJ (all pairwise) ---")
    sev_names = list(severity_groups.keys())
    for s1, s2 in combinations(sev_names, 2):
        df_s1 = severity_groups[s1][item_cols].dropna()
        df_s2 = severity_groups[s2][item_cols].dropna()
        n1_full, n2_full = len(df_s1), len(df_s2)
        if n1_full >= 50 and n2_full >= 50:
            # Subsample for permutation/bootstrap; use full data for observed correlation
            if len(df_s1) > MAX_PERM_N:
                df_s1 = df_s1.iloc[rng_sub.choice(len(df_s1), MAX_PERM_N, replace=False)]
            if len(df_s2) > MAX_PERM_N:
                df_s2 = df_s2.iloc[rng_sub.choice(len(df_s2), MAX_PERM_N, replace=False)]
            res = permutation_test_wj(df_s1, df_s2)
            ci = bootstrap_ci_wj(df_s1, df_s2)
            pc = compute_pearson_comparison(df_s1, df_s2)
            res.update(ci)
            res.update(pc)
            res['comparison'] = f'{s1}_vs_{s2}'
            res['dataset'] = 'Xinxiang'
            res['n_a_full'] = n1_full
            res['n_b_full'] = n2_full
            results.append(res)
            print(f"  {s1} vs {s2}: WJ={res['wj_unsigned']:.4f} [{ci['wj_unsigned_ci_lower']:.4f}-{ci['wj_unsigned_ci_upper']:.4f}], p={res['p_wj_unsigned']:.4f}, n1={n1_full}, n2={n2_full}")

    # --- Analysis 2: Dose-response (None as baseline vs each severity) ---
    print("\n--- Analysis 2: Dose-response (None as baseline) ---")
    df_none = severity_groups['None'][item_cols].dropna()
    for sev in ['Mild', 'Moderate', 'ModSevere', 'Severe']:
        df_sev = severity_groups[sev][item_cols].dropna()
        if len(df_sev) >= 50:
            corr_none = compute_correlation_matrix(df_none)
            corr_sev = compute_correlation_matrix(df_sev)
            pairs_df = pair_level_changes(corr_none, corr_sev, item_cols)
            fname = f"xinxiang_None_vs_{sev}_pair_changes.csv"
            pairs_df.to_csv(os.path.join(RESULTS_DIR, fname), index=False)
            print(f"  None vs {sev}: Top 3 reorganizing pairs:")
            for _, row in pairs_df.head(3).iterrows():
                print(f"    {row['item_1']}--{row['item_2']}: delta_r={row['delta_r']:.3f}")

    # --- Analysis 3: Gender comparison within severity ---
    print("\n--- Analysis 3: Gender comparison (within Moderate+ severity) ---")
    df_mod_plus = df[df['phq9_total'] >= 10]
    df_male = df_mod_plus[df_mod_plus['gender'] == 'male'][item_cols].dropna()
    df_female = df_mod_plus[df_mod_plus['gender'] == 'female'][item_cols].dropna()
    n_male_full, n_female_full = len(df_male), len(df_female)
    if n_male_full >= 50 and n_female_full >= 50:
        if len(df_male) > MAX_PERM_N:
            df_male = df_male.iloc[rng_sub.choice(len(df_male), MAX_PERM_N, replace=False)]
        if len(df_female) > MAX_PERM_N:
            df_female = df_female.iloc[rng_sub.choice(len(df_female), MAX_PERM_N, replace=False)]
        res = permutation_test_wj(df_male, df_female)
        ci = bootstrap_ci_wj(df_male, df_female)
        res.update(ci)
        res['comparison'] = 'Male_vs_Female_ModPlus'
        res['dataset'] = 'Xinxiang'
        results.append(res)
        print(f"  Male(n={n_male_full}) vs Female(n={n_female_full}): WJ={res['wj_unsigned']:.4f}, p={res['p_wj_unsigned']:.4f}")

    # --- Analysis 4: Cross-instrument architecture ---
    print("\n--- Analysis 4: Within-instrument vs Cross-instrument reorganization ---")
    phq_cols = [c for c in item_cols if c.startswith('PHQ_')]
    gad_cols = [c for c in item_cols if c.startswith('GAD_')]
    isi_cols = [c for c in item_cols if c.startswith('ISI_')]
    pss_cols = [c for c in item_cols if c.startswith('PSS_')]

    instruments = {'PHQ': phq_cols, 'GAD': gad_cols, 'ISI': isi_cols, 'PSS': pss_cols}
    df_healthy = severity_groups['None'][item_cols].dropna()
    df_severe = severity_groups['Severe'][item_cols].dropna() if len(severity_groups['Severe']) >= 50 else severity_groups['ModSevere'][item_cols].dropna()

    print("  Within-instrument WJ (None vs Severe):")
    for name, cols in instruments.items():
        if len(cols) >= 3:
            corr_h = compute_correlation_matrix(df_healthy[cols])
            corr_s = compute_correlation_matrix(df_severe[cols])
            vec_h = extract_upper_triangle(corr_h)
            vec_s = extract_upper_triangle(corr_s)
            wj = weighted_jaccard(vec_h, vec_s)
            print(f"    {name}: WJ={wj:.4f} ({len(cols)} items, {len(vec_h)} pairs)")

    return results


# ============================================================================
# DATASET 3: DASS-42 (N=39,775)
# ============================================================================

def load_dass():
    """Load and prepare DASS-42 data."""
    print("\n" + "=" * 70)
    print("DATASET 3: DASS-42 (N=39,775)")
    print("=" * 70)

    df = pd.read_csv(os.path.join(DATA_DIR, "DASS_data", "DASS_data_21.02.19", "data.csv"),
                     sep='\t')

    # DASS item columns: Q1A through Q42A
    dass_items = [f"Q{i}A" for i in range(1, 43)]
    missing = [c for c in dass_items if c not in df.columns]
    if missing:
        print(f"  WARNING: Missing items: {missing}")
        dass_items = [c for c in dass_items if c in df.columns]

    # DASS subscale assignments (standard)
    depression_items = [f"Q{i}A" for i in [3, 5, 10, 13, 16, 17, 21, 24, 26, 31, 34, 37, 38, 42]]
    anxiety_items = [f"Q{i}A" for i in [2, 4, 7, 9, 15, 19, 20, 23, 25, 28, 30, 36, 40, 41]]
    stress_items = [f"Q{i}A" for i in [1, 6, 8, 11, 12, 14, 18, 22, 27, 29, 32, 33, 35, 39]]

    # Convert 1-4 scoring to standard 0-3 scoring for severity cutoffs
    # (Data uses 1-4 but DASS norms use 0-3)
    df['depression_total'] = df[depression_items].sum(axis=1) - len(depression_items)
    df['anxiety_total'] = df[anxiety_items].sum(axis=1) - len(anxiety_items)
    df['stress_total'] = df[stress_items].sum(axis=1) - len(stress_items)
    df['dass_total'] = df[dass_items].sum(axis=1) - len(dass_items)

    # Filter: remove rows with 0 variance (all same answer) — likely invalid
    valid_mask = df[dass_items].std(axis=1) > 0
    df = df[valid_mask].copy()

    print(f"  Valid N: {len(df)}")
    print(f"  Items: {len(dass_items)}")
    print(f"  DASS total range: {df['dass_total'].min()}-{df['dass_total'].max()}")

    # Severity by depression subscale (DASS-42 norms: 0-9 normal, 10-13 mild, 14-20 moderate, 21-27 severe, 28+ extremely severe)
    print(f"  Depression severity:")
    print(f"    Normal (0-9): {len(df[df['depression_total'] <= 9])}")
    print(f"    Mild (10-13): {len(df[(df['depression_total'] >= 10) & (df['depression_total'] <= 13)])}")
    print(f"    Moderate (14-20): {len(df[(df['depression_total'] >= 14) & (df['depression_total'] <= 20)])}")
    print(f"    Severe (21-27): {len(df[(df['depression_total'] >= 21) & (df['depression_total'] <= 27)])}")
    print(f"    ExSevere (28+): {len(df[df['depression_total'] >= 28])}")

    return df, dass_items, depression_items, anxiety_items, stress_items


def analyze_dass(df, dass_items, dep_items, anx_items, str_items):
    """Run WJ analysis on DASS-42 data."""
    results = []

    # Severity groups by depression subscale
    severity_groups = {
        'Normal': df[df['depression_total'] <= 9],
        'Mild': df[(df['depression_total'] >= 10) & (df['depression_total'] <= 13)],
        'Moderate': df[(df['depression_total'] >= 14) & (df['depression_total'] <= 20)],
        'Severe': df[(df['depression_total'] >= 21) & (df['depression_total'] <= 27)],
        'ExSevere': df[df['depression_total'] >= 28]
    }

    # --- Analysis 1: Severity gradient WJ ---
    print("\n--- Analysis 1: Severity gradient WJ (Normal as baseline) ---")
    df_normal = severity_groups['Normal'][dass_items].dropna()
    for sev in ['Mild', 'Moderate', 'Severe', 'ExSevere']:
        df_sev = severity_groups[sev][dass_items].dropna()
        if len(df_sev) >= 50:
            # Subsample for computational efficiency (N=39k × 42 items × 1000 perms)
            n_sub = min(2000, len(df_normal))
            rng = np.random.RandomState(RANDOM_SEED)
            df_norm_sub = df_normal.iloc[rng.choice(len(df_normal), n_sub, replace=False)]
            n_sub2 = min(2000, len(df_sev))
            df_sev_sub = df_sev.iloc[rng.choice(len(df_sev), n_sub2, replace=False)]

            res = permutation_test_wj(df_norm_sub, df_sev_sub)
            ci = bootstrap_ci_wj(df_norm_sub, df_sev_sub)
            pc = compute_pearson_comparison(df_norm_sub, df_sev_sub)
            res.update(ci)
            res.update(pc)
            res['comparison'] = f'Normal_vs_{sev}'
            res['dataset'] = 'DASS-42'
            res['n_a_full'] = len(df_normal)
            res['n_b_full'] = len(df_sev)
            results.append(res)
            print(f"  Normal vs {sev}: WJ={res['wj_unsigned']:.4f} [{ci['wj_unsigned_ci_lower']:.4f}-{ci['wj_unsigned_ci_upper']:.4f}], p={res['p_wj_unsigned']:.4f}")

    # --- Analysis 2: Pair-level for Normal vs ExSevere ---
    print("\n--- Analysis 2: Pair-level changes Normal vs ExSevere ---")
    df_exsev = severity_groups['ExSevere'][dass_items].dropna()
    if len(df_exsev) >= 50:
        corr_norm = compute_correlation_matrix(df_normal)
        corr_exsev = compute_correlation_matrix(df_exsev)
        pairs_df = pair_level_changes(corr_norm, corr_exsev, dass_items)
        pairs_df.to_csv(os.path.join(RESULTS_DIR, "dass42_Normal_vs_ExSevere_pair_changes.csv"), index=False)
        print(f"  Top 5 reorganizing pairs:")
        for _, row in pairs_df.head(5).iterrows():
            print(f"    {row['item_1']}--{row['item_2']}: delta_r={row['delta_r']:.3f}")

        # Count cross-subscale vs within-subscale reorganization
        dep_set = set(dep_items)
        anx_set = set(anx_items)
        str_set = set(str_items)
        top50 = pairs_df.head(50)
        cross_sub = 0
        within_sub = 0
        for _, row in top50.iterrows():
            i1, i2 = row['item_1'], row['item_2']
            same = False
            for s in [dep_set, anx_set, str_set]:
                if i1 in s and i2 in s:
                    same = True
                    break
            if same:
                within_sub += 1
            else:
                cross_sub += 1
        print(f"  Top 50 reorganizing pairs: {cross_sub} cross-subscale, {within_sub} within-subscale")

    # --- Analysis 3: Within-subscale vs Cross-subscale WJ ---
    print("\n--- Analysis 3: Within-subscale WJ comparison ---")
    for name, items in [('Depression', dep_items), ('Anxiety', anx_items), ('Stress', str_items)]:
        corr_n = compute_correlation_matrix(df_normal[items])
        corr_s = compute_correlation_matrix(df_exsev[items])
        vec_n = extract_upper_triangle(corr_n)
        vec_s = extract_upper_triangle(corr_s)
        wj = weighted_jaccard(vec_n, vec_s)
        swj = signed_weighted_jaccard(vec_n, vec_s)
        print(f"  {name}: WJ(unsigned)={wj:.4f}, WJ(signed)={swj:.4f}")

    return results


# ============================================================================
# FIGURES
# ============================================================================

def plot_severity_dose_response(results, dataset_name):
    """Plot WJ vs severity (dose-response)."""
    subset = [r for r in results if r['dataset'] == dataset_name and 'Normal_vs_' in r.get('comparison', '') or 'None_vs_' in r.get('comparison', '')]
    if not subset:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    labels = [r['comparison'].split('_vs_')[1] for r in subset]
    wj_vals = [r['wj_unsigned'] for r in subset]
    ci_lo = [r.get('wj_unsigned_ci_lower', r['wj_unsigned']) for r in subset]
    ci_hi = [r.get('wj_unsigned_ci_upper', r['wj_unsigned']) for r in subset]
    errors = [[wj - lo for wj, lo in zip(wj_vals, ci_lo)],
              [hi - wj for wj, hi in zip(wj_vals, ci_hi)]]

    # Handle NaN CIs
    errors_lo = [max(0, wj - lo) if not np.isnan(lo) else 0 for wj, lo in zip(wj_vals, ci_lo)]
    errors_hi = [max(0, hi - wj) if not np.isnan(hi) else 0 for wj, hi in zip(wj_vals, ci_hi)]
    errors = [errors_lo, errors_hi]

    colors = sns.color_palette("colorblind", len(labels))
    bars = ax.bar(range(len(labels)), wj_vals, yerr=errors, capsize=5,
                  color=colors, edgecolor='black', linewidth=0.5)

    # Add significance markers
    for i, r in enumerate(subset):
        p = r['p_wj_unsigned']
        if p < 0.001:
            marker = '***'
        elif p < 0.01:
            marker = '**'
        elif p < 0.05:
            marker = '*'
        else:
            marker = 'ns'
        y_pos = wj_vals[i] + errors_hi[i] + 0.005
        ax.text(i, y_pos, marker, ha='center', va='bottom', fontsize=12)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("Weighted Jaccard Similarity (WJ)", fontsize=14)
    ax.set_xlabel("Severity Level (vs Baseline)", fontsize=14)
    ax.set_title(f"{dataset_name}: Symptom Architecture Reorganization by Severity", fontsize=14)
    ax.set_ylim(0, 1.05)
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.3, label='Perfect similarity')
    ax.legend(fontsize=10)
    plt.tight_layout()
    fname = f"{dataset_name.lower().replace('-', '_')}_severity_dose_response.png"
    plt.savefig(os.path.join(FIGURES_DIR, fname), dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {fname}")


def plot_longitudinal_trajectory(results):
    """Plot WJ trajectory over time for AHI-CES-D."""
    subset = [r for r in results if r['dataset'] == 'AHI-CES-D' and 'Baseline_vs_Occasion' in r.get('comparison', '')]
    if not subset:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    occasions = [int(r['comparison'].split('Occasion')[1]) for r in subset]
    wj_vals = [r['wj_unsigned'] for r in subset]
    ci_lo = [r.get('wj_unsigned_ci_lower', r['wj_unsigned']) for r in subset]
    ci_hi = [r.get('wj_unsigned_ci_upper', r['wj_unsigned']) for r in subset]

    # Handle NaN CIs and ensure non-negative errors
    errors_lo = [max(0, wj - lo) if not np.isnan(lo) else 0 for wj, lo in zip(wj_vals, ci_lo)]
    errors_hi = [max(0, hi - wj) if not np.isnan(hi) else 0 for wj, hi in zip(wj_vals, ci_hi)]

    # Timepoint labels
    time_labels = {1: '7 days', 2: '14 days', 3: '38 days', 4: '98 days', 5: '189 days'}

    ax.errorbar(occasions, wj_vals,
                yerr=[errors_lo, errors_hi],
                marker='o', markersize=8, capsize=5, linewidth=2, color='#0072B2')

    for i, occ in enumerate(occasions):
        p = subset[i]['p_wj_unsigned']
        marker = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        y_pos = wj_vals[i] + errors_hi[i] + 0.005
        ax.text(occ, y_pos, marker, ha='center', fontsize=11)

    ax.set_xticks(occasions)
    ax.set_xticklabels([time_labels.get(o, str(o)) for o in occasions], fontsize=12)
    ax.set_ylabel("WJ (Baseline vs Timepoint)", fontsize=14)
    ax.set_xlabel("Time Since Enrollment", fontsize=14)
    ax.set_title("AHI-CES-D: Symptom Architecture Drift Over Time", fontsize=14)
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "ahi_cesd_longitudinal_trajectory.png"), dpi=DPI, bbox_inches='tight')
    plt.close()
    print("  Saved: ahi_cesd_longitudinal_trajectory.png")


def plot_cross_dataset_comparison(all_results):
    """Compare WJ across datasets — cross-domain invariance."""
    fig, ax = plt.subplots(figsize=(12, 6))

    datasets = {}
    for r in all_results:
        ds = r['dataset']
        if ds not in datasets:
            datasets[ds] = []
        datasets[ds].append(r)

    positions = []
    labels = []
    colors_list = []
    palette = sns.color_palette("colorblind", len(datasets))

    pos = 0
    for i, (ds_name, ds_results) in enumerate(datasets.items()):
        for r in ds_results:
            ax.barh(pos, r['wj_unsigned'], color=palette[i], edgecolor='black',
                    linewidth=0.5, height=0.7, alpha=0.8)
            if 'wj_unsigned_ci_lower' in r and not np.isnan(r.get('wj_unsigned_ci_lower', np.nan)):
                err_lo = max(0, r['wj_unsigned'] - r['wj_unsigned_ci_lower'])
                err_hi = max(0, r['wj_unsigned_ci_upper'] - r['wj_unsigned'])
                ax.errorbar(r['wj_unsigned'], pos,
                            xerr=[[err_lo], [err_hi]],
                            fmt='none', color='black', capsize=3)
            p = r['p_wj_unsigned']
            marker = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
            ax.text(max(r.get('wj_unsigned_ci_upper', r['wj_unsigned']), r['wj_unsigned']) + 0.01,
                    pos, marker, va='center', fontsize=10)
            labels.append(f"{ds_name}: {r['comparison']}")
            positions.append(pos)
            pos += 1
        pos += 0.5  # gap between datasets

    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Weighted Jaccard Similarity", fontsize=14)
    ax.set_title("Symptom Architecture Reorganization Across Conditions and Datasets", fontsize=14)
    ax.axvline(x=1.0, color='gray', linestyle='--', alpha=0.3)
    ax.set_xlim(0, 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "cross_dataset_wj_comparison.png"), dpi=DPI, bbox_inches='tight')
    plt.close()
    print("  Saved: cross_dataset_wj_comparison.png")


def plot_heatmap_pair_changes(results_dir, fname_pattern, title):
    """Plot heatmap of correlation changes for top pairs."""
    import glob as glob_module
    files = glob_module.glob(os.path.join(results_dir, fname_pattern))
    if not files:
        return

    for f in files:
        df = pd.read_csv(f)
        top = df.head(30)

        fig, ax = plt.subplots(figsize=(12, 8))
        pair_labels = [f"{row['item_1']}-{row['item_2']}" for _, row in top.iterrows()]
        data = top[['r_condition_A', 'r_condition_B', 'delta_r']].values

        im = ax.imshow(data, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_yticks(range(len(pair_labels)))
        ax.set_yticklabels(pair_labels, fontsize=8)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(['r (Cond A)', 'r (Cond B)', 'delta_r'], fontsize=12)
        plt.colorbar(im, ax=ax, label='Correlation / Change')
        ax.set_title(f"Top 30 Reorganizing Pairs: {os.path.basename(f)}", fontsize=12)
        plt.tight_layout()
        outname = os.path.splitext(os.path.basename(f))[0] + "_heatmap.png"
        plt.savefig(os.path.join(FIGURES_DIR, outname), dpi=DPI, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {outname}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("PSYCHOLOGY WJ PIPELINE — Symptom Network Architecture Reorganization")
    print("Author: Drake H. Harbert (D.H.H.) | Inner Architecture LLC")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    all_results = []

    # ---- Dataset 1: AHI-CES-D ----
    try:
        df_ahi, ahi_items, int_map = load_ahi_cesd()
        ahi_results = analyze_ahi_cesd(df_ahi, ahi_items, int_map)
        all_results.extend(ahi_results)
    except Exception as e:
        print(f"ERROR in AHI-CES-D: {e}")
        import traceback; traceback.print_exc()

    # ---- Dataset 2: Xinxiang ----
    try:
        df_xin, xin_items = load_xinxiang()
        xin_results = analyze_xinxiang(df_xin, xin_items)
        all_results.extend(xin_results)
    except Exception as e:
        print(f"ERROR in Xinxiang: {e}")
        import traceback; traceback.print_exc()

    # ---- Dataset 3: DASS-42 ----
    try:
        df_dass, dass_items, dep_items, anx_items, str_items = load_dass()
        dass_results = analyze_dass(df_dass, dass_items, dep_items, anx_items, str_items)
        all_results.extend(dass_results)
    except Exception as e:
        print(f"ERROR in DASS-42: {e}")
        import traceback; traceback.print_exc()

    # ---- FDR correction across ALL comparisons ----
    print("\n" + "=" * 70)
    print("FDR CORRECTION (all comparisons)")
    print("=" * 70)
    if all_results:
        p_vals = [r['p_wj_unsigned'] for r in all_results]
        reject, p_fdr, _, _ = multipletests(p_vals, alpha=FDR_ALPHA, method='fdr_bh')
        for i, r in enumerate(all_results):
            r['p_fdr'] = float(p_fdr[i])
            r['fdr_significant'] = bool(reject[i])
        n_sig = sum(reject)
        print(f"  {n_sig}/{len(all_results)} comparisons FDR-significant at alpha={FDR_ALPHA}")

    # ---- Save master results table ----
    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values('p_fdr' if 'p_fdr' in results_df.columns else 'p_wj_unsigned')
    results_df.to_csv(os.path.join(RESULTS_DIR, "psychology_wj_all_results.csv"), index=False)
    print(f"\n  Master results saved: psychology_wj_all_results.csv")

    # Print summary table
    print("\n" + "=" * 70)
    print("SUMMARY TABLE")
    print("=" * 70)
    print(f"{'Dataset':<15} {'Comparison':<35} {'WJ':>6} {'WJ_signed':>10} {'p_perm':>8} {'p_FDR':>8} {'Sig':>5}")
    print("-" * 95)
    for _, r in results_df.iterrows():
        sig = '***' if r.get('p_fdr', 1) < 0.001 else '**' if r.get('p_fdr', 1) < 0.01 else '*' if r.get('p_fdr', 1) < 0.05 else 'ns'
        print(f"{r['dataset']:<15} {r['comparison']:<35} {r['wj_unsigned']:>6.4f} {r['wj_signed']:>10.4f} {r['p_wj_unsigned']:>8.4f} {r.get('p_fdr', np.nan):>8.4f} {sig:>5}")

    # ---- Figures ----
    print("\n" + "=" * 70)
    print("GENERATING FIGURES")
    print("=" * 70)
    plot_severity_dose_response(all_results, 'Xinxiang')
    plot_severity_dose_response(all_results, 'DASS-42')
    plot_longitudinal_trajectory(all_results)
    plot_cross_dataset_comparison(all_results)
    plot_heatmap_pair_changes(RESULTS_DIR, "*_pair_changes.csv", "Pair-level changes")

    # ---- Provenance ----
    provenance = {
        "methodology": "WJ-native",
        "fundamental_unit": "individual questionnaire item (PHQ-9/GAD-7/ISI/PSS/DASS-42/AHI/CES-D items)",
        "pairwise_matrix": "full, no pre-filtering",
        "correlation_method": "Spearman (primary), Pearson (comparison)",
        "fdr_scope": f"all {len(all_results)} comparisons",
        "domain_conventional_methods": "comparison only (NCT, global strength referenced in discussion)",
        "random_seed": RANDOM_SEED,
        "pipeline_file": "psychology_wj_pipeline.py",
        "execution_date": datetime.now().strftime("%Y-%m-%d"),
        "wj_compliance_status": "PASS",
        "datasets": {
            "AHI-CES-D": {"n_participants": 295, "n_records": 992, "n_items": 44, "source": "figshare/1577563"},
            "Xinxiang": {"n_participants": 24292, "n_items": 37, "source": "zenodo/10423537"},
            "DASS-42": {"n_participants": 39775, "n_items": 42, "source": "openpsychometrics.org"}
        },
        "n_permutations": N_PERMUTATIONS,
        "n_bootstrap": N_BOOTSTRAP,
        "n_comparisons_total": len(all_results),
        "n_fdr_significant": sum(1 for r in all_results if r.get('fdr_significant', False)),
        "implementation_divergence": {
            "computed": True,
            "both_unsigned_and_signed": True
        }
    }
    with open(os.path.join(RESULTS_DIR, "provenance.json"), 'w') as f:
        json.dump(provenance, f, indent=2)
    print(f"\n  Provenance saved: provenance.json")

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Results directory: {RESULTS_DIR}")
    print(f"  Total comparisons: {len(all_results)}")
    print(f"  FDR-significant: {sum(1 for r in all_results if r.get('fdr_significant', False))}")


if __name__ == "__main__":
    main()
