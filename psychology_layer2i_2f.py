"""
Above-and-beyond additions for the Psychology WJ paper (DASS-42), threshold-free / assumption-light.
Author: Drake H. Harbert (D.H.H.) | ORCID 0009-0007-7740-3616 | 2026-07-01
(1) Layer 2I: direct sign-flip rate stratified by min(|r|), tested against a WITHIN-GROUP split-half
    null (the corrected replacement for reporting a raw unstratified sign-inversion percentage).
(2) Layer 2F: per-item (per-node) row WJ between conditions -> which symptoms are reorganization hubs.
(3) Layer 2H Type 1: continuous WJ vs binary Jaccard across a magnitude sweep (the gap localizes where
    divergence concentrates). No fixed threshold. seed=42.
"""
import os, json, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
np.random.seed(42)
BASE = r"G:\My Drive\inner_architecture_research\psychology_wj"
OUT = os.path.join(BASE, "results", "layer2i_2f"); os.makedirs(OUT, exist_ok=True)
STRATA = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
N_SUB, N_REP = 3000, 100

# ---- load DASS-42 (same grouping as the paper) ----
df = pd.read_csv(os.path.join(BASE, "data", "DASS_data", "DASS_data_21.02.19", "data.csv"), sep="\t")
items = [f"Q{i}A" for i in range(1, 43)]
dep = [f"Q{i}A" for i in [3, 5, 10, 13, 16, 17, 21, 24, 26, 31, 34, 37, 38, 42]]
df = df.dropna(subset=items)
df["dep_total"] = df[dep].sum(axis=1) - len(dep)   # 1-4 coding -> 0-3
groups = {"Normal": df[df.dep_total <= 9], "Mild": df[(df.dep_total >= 10) & (df.dep_total <= 13)],
          "Moderate": df[(df.dep_total >= 14) & (df.dep_total <= 20)],
          "Severe": df[(df.dep_total >= 21) & (df.dep_total <= 27)], "ExSevere": df[df.dep_total >= 28]}
print({k: len(v) for k, v in groups.items()})

def cmat(g): return spearmanr(g[items].values)[0]
def tri(m): return m[np.triu_indices(m.shape[0], k=1)]
def flip_strata(ca, cb):
    ra, rb = tri(ca), tri(cb); mn = np.minimum(np.abs(ra), np.abs(rb)); fl = np.sign(ra) != np.sign(rb)
    return {t: (float(fl[mn >= t].mean()) if (mn >= t).sum() >= 10 else np.nan) for t in STRATA}
def wj_vec(a, b):
    A, B = np.abs(a), np.abs(b); d = np.maximum(A, B).sum()
    return float(np.minimum(A, B).sum() / d) if d > 0 else np.nan
def binary_jac(a, b, thr):
    ba, bb = np.abs(a) >= thr, np.abs(b) >= thr
    u = (ba | bb).sum()
    return float((ba & bb).sum() / u) if u > 0 else np.nan

# ---- (1) Layer 2I: Normal vs ExSevere, stratified flip vs within-Normal split-half null ----
A, B = groups["Normal"], groups["ExSevere"]
obs = {t: [] for t in STRATA}; null = {t: [] for t in STRATA}
for _ in range(N_REP):
    a = A.sample(N_SUB, random_state=np.random.randint(1_000_000))
    b = B.sample(N_SUB, random_state=np.random.randint(1_000_000))
    fo = flip_strata(cmat(a), cmat(b))
    aa = A.sample(2 * N_SUB, random_state=np.random.randint(1_000_000))
    fn = flip_strata(cmat(aa.iloc[:N_SUB]), cmat(aa.iloc[N_SUB:]))
    for t in STRATA:
        obs[t].append(fo[t]); null[t].append(fn[t])
layer2i = {}
for t in STRATA:
    o, n = np.nanmean(obs[t]), np.nanmean(null[t])
    layer2i[f"thr_{t}"] = {"observed_flip": round(float(o), 4), "within_group_null_flip": round(float(n), 4),
                           "observed_minus_null": round(float(o - n), 4),
                           "obs_exceeds_null_frac": round(float(np.mean(np.array(obs[t]) > np.array(null[t]))), 3)}

# ---- (2) Layer 2F: per-item row WJ (which symptoms reorganize most), Normal vs ExSevere ----
ca, cb = cmat(A.sample(min(len(A), 6000), random_state=42)), cmat(B.sample(min(len(B), 6000), random_state=42))
rows = []
for i, it in enumerate(items):
    ra = np.delete(ca[i], i); rb = np.delete(cb[i], i)
    rows.append({"item": it, "row_reorg": round(1 - wj_vec(ra, rb), 4)})
per_item = pd.DataFrame(rows).sort_values("row_reorg", ascending=False)
per_item.to_csv(os.path.join(OUT, "dass_per_item_reorg.csv"), index=False)

# ---- (3) Layer 2H Type 1: WJ vs binary Jaccard across magnitude sweep ----
va, vb = tri(ca), tri(cb)
wj_cont = wj_vec(va, vb)
type1 = {"wj_continuous": round(wj_cont, 4),
         "binary_jaccard_by_threshold": {str(t): round(binary_jac(va, vb, t), 4) for t in [0.1, 0.2, 0.3, 0.4, 0.5]}}
type1["type1_gap_by_threshold"] = {k: round(wj_cont - v, 4) for k, v in type1["binary_jaccard_by_threshold"].items()}

summary = {"dataset": "DASS-42", "comparison": "Normal vs ExSevere (depression severity)",
           "n_items": len(items), "layer2i_signflip": layer2i,
           "layer2f_top5_reorg_items": per_item.head(5).to_dict("records"),
           "layer2f_bottom3_reorg_items": per_item.tail(3).to_dict("records"),
           "layer2h_type1": type1,
           "note": ("Layer 2I: observed between-severity sign-flip rate vs within-Normal split-half null. "
                    "If observed collapses under stratification and approaches the within-group null, the "
                    "sign inversions are magnitude-driven (near-zero correlations), not real inversions.")}
json.dump(summary, open(os.path.join(OUT, "dass_layer2i_2f_summary.json"), "w"), indent=2)
print(json.dumps(summary, indent=2))
