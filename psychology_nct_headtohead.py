"""
Fair WJ vs NCT head-to-head + within-group WJ baseline (DASS-42 severity ladder).
Author: Drake H. Harbert (D.H.H.) | ORCID 0009-0007-7740-3616 | 2026-07-01
For each severity-pair: WJ divergence (bounded, model-free), NCT global-strength difference
(continuous but unbounded, permutation-tested), NCT structure test, and a within-group
split-half WJ baseline (the divergence two random halves of one group produce, so headline
WJ magnitudes are anchored). Reports whether WJ and NCT global strength ORDER the pairs the
same way. seed=42.
"""
import os, json, itertools, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
np.random.seed(42)
BASE = r"G:\My Drive\inner_architecture_research\psychology_wj"
OUT = os.path.join(BASE, "results", "layer2i_2f"); os.makedirs(OUT, exist_ok=True)
N_SUB, N_PERM, N_BASE = 2000, 300, 25

df = pd.read_csv(os.path.join(BASE, "data", "DASS_data", "DASS_data_21.02.19", "data.csv"), sep="\t")
items = [f"Q{i}A" for i in range(1, 43)]
dep = [f"Q{i}A" for i in [3, 5, 10, 13, 16, 17, 21, 24, 26, 31, 34, 37, 38, 42]]
df = df.dropna(subset=items); df["dep_total"] = df[dep].sum(axis=1) - len(dep)
order = ["Normal", "Mild", "Moderate", "Severe", "ExSevere"]
groups = {"Normal": df[df.dep_total <= 9], "Mild": df[(df.dep_total >= 10) & (df.dep_total <= 13)],
          "Moderate": df[(df.dep_total >= 14) & (df.dep_total <= 20)],
          "Severe": df[(df.dep_total >= 21) & (df.dep_total <= 27)], "ExSevere": df[df.dep_total >= 28]}

def cmat(g): return np.corrcoef(np.apply_along_axis(lambda c: pd.Series(c).rank().values, 0, g[items].values).T)
def tri(m): return m[np.triu_indices(m.shape[0], 1)]
def wj(a, b):
    A, B = np.abs(a), np.abs(b); d = np.maximum(A, B).sum()
    return float(np.minimum(A, B).sum() / d) if d > 0 else np.nan
def gstrength(v): return float(np.abs(v).sum())

def compare(ga, gb):
    a = ga.sample(min(len(ga), N_SUB), random_state=1); b = gb.sample(min(len(gb), N_SUB), random_state=2)
    va, vb = tri(cmat(a)), tri(cmat(b))
    wj_div = 1 - wj(va, vb)
    gs_diff = abs(gstrength(va) - gstrength(vb)); struct = float(np.abs(va - vb).max())
    comb = pd.concat([a[items], b[items]]); na = len(a)
    pgs = pstr = 0
    for _ in range(N_PERM):
        idx = np.random.permutation(len(comb))
        pa = tri(cmat(comb.iloc[idx[:na]])); pb = tri(cmat(comb.iloc[idx[na:]]))
        if abs(gstrength(pa) - gstrength(pb)) >= gs_diff: pgs += 1
        if np.abs(pa - pb).max() >= struct: pstr += 1
    return wj_div, gs_diff, (pgs + 1) / (N_PERM + 1), struct, (pstr + 1) / (N_PERM + 1)

def within_floor(g):
    divs = []
    for _ in range(N_BASE):
        s = g.sample(2 * N_SUB, random_state=np.random.randint(1e9)) if len(g) >= 2 * N_SUB else g.sample(len(g))
        h = len(s) // 2
        divs.append(1 - wj(tri(cmat(s.iloc[:h])), tri(cmat(s.iloc[h:]))))
    return float(np.mean(divs))

rows = []
for a, b in itertools.combinations(order, 2):
    wj_div, gs_diff, pgs, struct, pstr = compare(groups[a], groups[b])
    floor = within_floor(groups[a])
    rows.append({"comparison": f"{a}_vs_{b}", "wj_divergence": round(wj_div, 4),
                 "within_group_floor": round(floor, 4), "wj_above_floor": round(wj_div - floor, 4),
                 "nct_global_strength_diff": round(gs_diff, 3), "nct_gs_p": round(pgs, 4),
                 "nct_structure_maxdiff": round(struct, 4), "nct_structure_p": round(pstr, 4)})
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "nct_headtohead_dass.csv"), index=False)

rho_order = spearmanr(res["wj_divergence"], res["nct_global_strength_diff"]).correlation
summary = {"n_comparisons": len(res),
           "wj_ordering (most divergent first)": res.sort_values("wj_divergence", ascending=False)["comparison"].tolist(),
           "nct_gs_ordering (largest first)": res.sort_values("nct_global_strength_diff", ascending=False)["comparison"].tolist(),
           "spearman_rank_wj_vs_nct_gs": round(float(rho_order), 3),
           "median_wj_divergence": round(float(res["wj_divergence"].median()), 4),
           "median_within_group_floor": round(float(res["within_group_floor"].median()), 4),
           "note": ("WJ = architectural reorganization (bounded, model-free). NCT global strength = "
                    "difference in total connectivity (unbounded, scale-dependent). Rank agreement "
                    "below ~0.8 means they order the comparisons differently -> they measure "
                    "different constructs. within_group_floor = divergence from splitting one group "
                    "in half; wj_above_floor is the reorganization exceeding subsampling noise.")}
json.dump(summary, open(os.path.join(OUT, "nct_headtohead_summary.json"), "w"), indent=2)
print(res.to_string(index=False)); print(json.dumps(summary, indent=2))
