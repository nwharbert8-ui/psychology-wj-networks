# Weighted Jaccard Similarity for Psychometric Correlation Network Reorganization

**Author:** Drake H. Harbert (D.H.H.)
**Affiliation:** Inner Architecture LLC, Canton, OH
**ORCID:** [0009-0007-7740-3616](https://orcid.org/0009-0007-7740-3616)

## Overview

This repository contains the analysis code for applying weighted Jaccard similarity (WJ) as a continuous measure of symptom correlation network reorganization in psychometric data. WJ quantifies how much a correlation architecture has changed between conditions, complementing the Network Comparison Test (NCT; van Borkulo et al., 2022) which provides binary classification.

## Key Findings

- **Monotonic dose-response**: Symptom architecture reorganizes proportionally to depression severity (WJ = 0.605 mild to 0.474 severe; all p < .001 FDR)
- **Cascade staging**: Reorganization originates within depression items (PHQ-9) at mild severity and propagates to cross-instrument pairs (ISI-PSS) at severe levels
- **Temporal dynamics**: Architecture reorganization requires ~2 weeks to manifest (AHI-CES-D) and ~3 months post-CBT (Berle PTSD)
- **Clinical correlate**: Within-person profile reorganization correlates with symptom improvement (rho = 0.179-0.270; improvers vs. non-improvers p < .001)
- **Gender architecture**: Males and females at equivalent severity exhibit different symptom architectures (WJ = 0.670, p < .001)

## Datasets

| Dataset | N | Items | Instruments | Source |
|---------|---|-------|-------------|--------|
| AHI-CES-D RCT | 295 | 44 | AHI (24) + CES-D (20) | [figshare](https://doi.org/10.6084/m9.figshare.1577563.v1) |
| Xinxiang Mental Health | 24,292 | 37 | PHQ-9, GAD-7, ISI, PSS | [Zenodo](https://doi.org/10.5281/zenodo.10423537) |
| DASS-42 | 39,775 | 42 | DASS Depression/Anxiety/Stress | [openpsychometrics.org](https://openpsychometrics.org/_rawdata/) |
| Berle PTSD Treatment | 124 | 25 | PCL (17) + PWI (8) | [OSF](https://osf.io/b24dm/) |

All datasets are publicly available under open licenses.

## Reproduction

```bash
pip install -r requirements.txt

# Download datasets (see URLs above) into data/ directory

# Run primary analysis
python psychology_wj_pipeline.py

# Run strengthening analyses (NCT comparison, effect sizes, sensitivity, within-person)
python psychology_wj_strengthening_pipeline.py

# Generate manuscript
python generate_manuscript_psychology_wj.py
```

## Pipeline Files

- `psychology_wj_pipeline.py` — Primary WJ analysis across all four datasets
- `psychology_wj_strengthening_pipeline.py` — NCT comparison, effect sizes, sensitivity analysis, within-person trajectory, responder analysis
- `generate_manuscript_psychology_wj.py` — Manuscript generation (.docx, APA 7th edition)

## Dependencies

- Python >= 3.10
- numpy, pandas, scipy, statsmodels, matplotlib, seaborn, pyreadstat, python-docx

## License

MIT

## Citation

Harbert, D. H. (2026). Weighted Jaccard similarity as a continuous measure of psychometric correlation network reorganization. *Psychological Methods*. [Manuscript submitted for publication].
