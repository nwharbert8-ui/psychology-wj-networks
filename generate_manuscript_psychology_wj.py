"""
Pipeline: Generate Psychology WJ Manuscript (.docx)
Author: Drake H. Harbert (D.H.H.)
Affiliation: Inner Architecture LLC, Canton, OH
ORCID: 0009-0007-7740-3616
Date: 2026-03-22
Description: Generates manuscript for Psychological Methods (APA 7th edition).
    Title: Weighted Jaccard Similarity as a Continuous Measure of Psychometric
    Correlation Network Reorganization
Dependencies: python-docx, pandas, numpy
Input: psychology_wj/results/*.csv
Output: psychology_wj/results/manuscript_psychology_wj.docx
"""

import os
from docx import Document
from docx.shared import Pt, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from datetime import datetime

RESULTS_DIR = r"G:\My Drive\inner_architecture_research\psychology_wj\results"
OUTPUT_PATH = os.path.join(RESULTS_DIR, "manuscript_psychology_wj.docx")

def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = 'Times New Roman'
    return h

def add_paragraph(doc, text, bold=False, italic=False, alignment=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)
    run.bold = bold
    run.italic = italic
    if alignment:
        p.alignment = alignment
    p.paragraph_format.line_spacing = 2.0
    p.paragraph_format.space_after = Pt(0)
    return p

def add_table_row(table, cells_text, bold=False):
    row = table.add_row()
    for i, text in enumerate(cells_text):
        cell = row.cells[i]
        p = cell.paragraphs[0]
        run = p.add_run(str(text))
        run.font.name = 'Times New Roman'
        run.font.size = Pt(10)
        run.bold = bold

def main():
    doc = Document()

    # Set default font
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)
    style.paragraph_format.line_spacing = 2.0

    # Set margins
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)

    # ========================================================================
    # TITLE PAGE
    # ========================================================================
    add_paragraph(doc, "", alignment=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "", alignment=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Weighted Jaccard Similarity as a Continuous Measure of Psychometric Correlation Network Reorganization", bold=True, alignment=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "", alignment=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Drake H. Harbert", alignment=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Inner Architecture LLC, Canton, OH", alignment=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "ORCID: 0009-0007-7740-3616", alignment=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Correspondence: Drake@innerarchitecturellc.com", alignment=WD_ALIGN_PARAGRAPH.CENTER)

    doc.add_page_break()

    # ========================================================================
    # ABSTRACT
    # ========================================================================
    add_heading(doc, "Abstract", level=1)

    add_paragraph(doc, (
        "Network analysis has become a prominent framework for understanding psychopathology, and "
        "several methods exist for comparing symptom networks between conditions, including the "
        "Network Comparison Test (NCT). These approaches, however, first estimate a regularized "
        "network and then compare it, and their continuous outputs (such as NCT's global-strength "
        "difference) are unbounded, scale-dependent, and not comparable across instruments. We "
        "introduce weighted Jaccard similarity (WJ) as a bounded, model-free measure of "
        "correlation-architecture divergence, computed directly on the item-level correlation matrix "
        "with no network estimation and interpretable as the proportion of the architecture that has "
        "reorganized. Four datasets were analyzed: a positive-psychology randomized controlled trial "
        "(N = 295; 44 items; 6 timepoints), a cross-sectional mental-health screening survey "
        "(N = 24,292; 37 items), a cross-sectional psychopathology survey (N = 39,775; 42 items; "
        "DASS-42), and a clinical PTSD treatment dataset (N = 124; 25 items; 4 timepoints). "
        "Architecture divergence increased with depression severity (a severity-graded pattern; "
        "WJ = 0.605 at mild to WJ = 0.474 at severe; all p < .001, FDR-corrected), and at higher "
        "severity the divergence involved proportionally more cross-instrument pairs. Sign was "
        "preserved: the reorganization was a change in the magnitude of symptom correlations, not a "
        "reversal of their sign, verified by a magnitude-stratified sign-flip rate at or below a "
        "within-group sampling null. In longitudinal data, within-person profile change correlated "
        "with symptom improvement (rho = 0.179 to 0.270), and a per-item decomposition identified "
        "depression symptoms as the hubs of reorganization. In a head-to-head comparison, WJ and "
        "NCT's global-strength test ordered the severity comparisons similarly on one dataset "
        "(Spearman rank 0.92) but measure different constructs, reorganization versus total "
        "connectivity, and diverged on another. WJ's contribution is a bounded, model-free, "
        "reorganization-specific, cross-study-comparable index, not that it is continuous where NCT "
        "is binary. Findings were robust across correlation methods."
    ))

    p = doc.add_paragraph()
    run = p.add_run("Keywords: ")
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)
    run.italic = True
    run2 = p.add_run("network analysis, psychometrics, weighted Jaccard, symptom networks, correlation architecture, network comparison, dose-response")
    run2.font.name = 'Times New Roman'
    run2.font.size = Pt(12)
    run2.italic = True
    p.paragraph_format.line_spacing = 2.0

    doc.add_page_break()

    # ========================================================================
    # INTRODUCTION
    # ========================================================================
    add_heading(doc, "Introduction", level=1)

    add_paragraph(doc, (
        "The network approach to psychopathology conceptualizes mental disorders not as latent "
        "disease entities reflected by passive symptoms, but as self-sustaining networks of causally "
        "connected symptoms (Borsboom, 2017; Borsboom et al., 2021). Within this framework, "
        "symptoms are nodes, their statistical associations are edges, and the disorder is the "
        "self-reinforcing activation pattern. This reconceptualization has generated substantial "
        "empirical work estimating symptom network structures across disorders including depression "
        "(Fried et al., 2017), PTSD (McNally et al., 2015), anxiety (Beard et al., 2016), and "
        "transdiagnostic comorbidity (Cramer et al., 2010)."
    ))

    add_paragraph(doc, (
        "A critical question in network psychometry is whether and how symptom network structures "
        "change across conditions: between clinical and healthy populations, before and after "
        "treatment, across severity levels, or between demographic groups. The primary tool for "
        "addressing this question is the Network Comparison Test (NCT; van Borkulo et al., 2022), "
        "which uses permutation testing to evaluate whether two networks differ in structure "
        "(maximum edge difference), global strength (sum of absolute edge weights), or specific "
        "edges. NCT has been widely adopted and represents an important methodological advance."
    ))

    add_paragraph(doc, (
        "However, NCT answers a binary question: are these networks different? It does not "
        "quantify how much the network architecture has reorganized. When NCT reports that a "
        "pre-treatment network differs significantly from a post-treatment network, the researcher "
        "knows the networks are not identical but cannot determine whether the architecture "
        "reorganized by 5% or 50%. This limitation becomes particularly consequential when comparing "
        "reorganization magnitude across conditions, studies, instruments, or populations. A metric "
        "that provides a continuous, bounded, interpretable measure of architecture reorganization "
        "would complement NCT and address questions the binary test cannot."
    ))

    add_paragraph(doc, (
        "The present study introduces weighted Jaccard similarity (WJ) as such a metric. The "
        "Jaccard index, originally developed for comparing ecological communities (Jaccard, 1912), "
        "quantifies the ratio of shared to total elements between two sets. In its weighted form, "
        "WJ computes the ratio of element-wise minima to element-wise maxima across two vectors, "
        "producing a continuous similarity score bounded between 0 (complete dissimilarity) and 1 "
        "(perfect similarity). Applied to the upper triangles of two correlation matrices, WJ "
        "measures how similar two correlation architectures are, with (1 - WJ) representing the "
        "proportion of the architecture that differs between conditions. WJ was selected over "
        "alternative matrix comparison metrics (e.g., cosine similarity, Frobenius norm, "
        "correlation between edge vectors) because it provides a bounded [0, 1] index with direct "
        "interpretability: a WJ of 0.60 means 60% of the correlation architecture is shared and "
        "40% differs. This interpretability is critical for clinical application, where the "
        "magnitude of architectural difference must be communicable to non-statistical audiences. "
        "Additionally, WJ weights stronger correlations more heavily than weaker ones through the "
        "min/max ratio, ensuring that reorganization of strong relationships contributes "
        "proportionally more to the index than reorganization of near-zero correlations."
    ))

    add_paragraph(doc, (
        "The weighted Jaccard index has been applied to correlation architectures in domains "
        "outside psychology; the present study is its first application to psychometric symptom "
        "networks. Specifically, this study: (a) demonstrates WJ on four independent psychometric "
        "datasets spanning treatment, severity, and cross-sectional designs; (b) provides a direct "
        "head-to-head comparison with NCT on identical data, reporting both of NCT's continuous "
        "tests; (c) characterizes severity-graded divergence, per-symptom reorganization hubs, and "
        "within-person trajectories; and (d) evaluates robustness across correlation methods and "
        "thresholds and against a within-group sampling null."
    ))

    # ========================================================================
    # METHOD
    # ========================================================================
    add_heading(doc, "Method", level=1)

    add_heading(doc, "Weighted Jaccard Similarity", level=2)

    add_paragraph(doc, (
        "Given two correlation matrices A and B computed from the same set of p items under "
        "different conditions, let a and b denote the vectors of upper-triangular elements "
        "(p(p-1)/2 unique pairwise correlations). The unsigned weighted Jaccard similarity is "
        "defined as:"
    ))

    add_paragraph(doc, (
        "WJ(a, b) = sum(min(|a_i|, |b_i|)) / sum(max(|a_i|, |b_i|))"
    ), italic=True, alignment=WD_ALIGN_PARAGRAPH.CENTER)

    add_paragraph(doc, (
        "where the summation is over all i = 1, ..., p(p-1)/2 pairwise correlations. WJ ranges "
        "from 0 (no overlap in correlation magnitudes) to 1 (identical correlation architectures). "
        "The quantity (1 - WJ) can be interpreted as the proportion of the correlation architecture "
        "that has reorganized between conditions."
    ))

    add_paragraph(doc, (
        "A defining feature of this approach is that it imposes no network-estimation model. The "
        "prevailing practice in network psychometrics, including the Network Comparison Test, first "
        "estimates a regularized sparse network (typically a graphical LASSO with an EBIC-tuned "
        "penalty) and then compares the estimated networks. That step introduces a tuning "
        "hyperparameter and a sparsity assumption that can themselves differ between conditions. "
        "Weighted Jaccard instead compares the full pairwise correlation architecture directly, with "
        "no regularization, no estimated network, and no threshold on the primary metric, making the "
        "comparison assumption-light and free of estimation-dependent artifacts."
    ))

    add_paragraph(doc, (
        "Because unsigned WJ operates on absolute correlations, it is blind to sign inversions "
        "(a correlation of +0.5 becoming -0.5 scores as no change). Sign reversal was therefore "
        "measured directly, as the fraction of pairs whose correlation sign differed between "
        "conditions, stratified by min(|r_A|, |r_B|), because a sign flip is only architecturally "
        "meaningful when both correlations have real magnitude. The stratified rate was compared "
        "against a within-group split-half null (the sign-flip rate obtained when a single "
        "condition is split into two independent samples), rather than against a 50% chance rate, "
        "which strongly correlated pairs do not approach and which would render the comparison "
        "trivial. An unstratified sign-inversion percentage is not reported as a finding: at all "
        "meaningful correlation magnitudes it is dominated by sign flips among near-zero "
        "correlations, which reflect sampling noise rather than reorganization (Results). Binary "
        "Jaccard was computed across a sweep of magnitude thresholds rather than a single fixed "
        "cutoff; the gap between continuous WJ and binary Jaccard localizes where architectural "
        "divergence concentrates in the correlation-magnitude distribution."
    ))

    add_paragraph(doc, (
        "To identify which individual items drive the reorganization, a per-item decomposition was "
        "computed: for each item, weighted Jaccard was applied to its row of the correlation matrix "
        "(its vector of correlations with all other items) between conditions, and one minus this "
        "value gives the item's profile reorganization. The direct sign-flip rate was tested against "
        "a within-group null constructed by splitting a single condition into two independent halves "
        "and recomputing the correlation matrices, yielding the sign-flip rate expected from sampling "
        "alone; the observed between-condition rate was compared against this null at each magnitude "
        "stratum."
    ))

    add_heading(doc, "Statistical Inference", level=2)

    add_paragraph(doc, (
        "Significance was assessed via permutation testing. For each comparison, the rows of "
        "the two groups were pooled and randomly reassigned to create permuted groups, from which "
        "permuted correlation matrices and permuted WJ values were computed. This was repeated "
        "1,000 times to construct a null distribution. The p-value was the proportion of permuted "
        "WJ values less than or equal to the observed WJ (lower WJ indicates more reorganization "
        "than expected by chance). All p-values were corrected for multiple comparisons using the "
        "Benjamini-Hochberg false discovery rate (FDR) procedure across all tested comparisons. "
        "Ninety-five percent bootstrap confidence intervals (1,000 iterations) were computed for "
        "all primary WJ estimates. Effect magnitude is reported as WJ and the divergence (1 - WJ), "
        "both bounded in [0, 1] and independent of sample size; statistical significance is reported "
        "as the permutation p-value. Where a standardized deviation from the null is informative, it "
        "is reported as a permutation z-score, (WJ_observed - mean_null) / SD_null, and labeled as "
        "such; because the permutation-null variance shrinks at large N, this z indexes estimate "
        "precision rather than effect magnitude and is not a Cohen's d. To make each divergence "
        "interpretable, a within-group split-half baseline was computed as the WJ divergence between "
        "two random halves of a single group, giving the divergence attributable to subsampling "
        "alone; reported divergences are read relative to this floor. All analyses used a fixed "
        "random seed (42) for reproducibility."
    ))

    add_heading(doc, "Network Comparison Test Implementation", level=2)

    add_paragraph(doc, (
        "To enable direct comparison, NCT was implemented following van Borkulo et al. (2022). "
        "The structure invariance test compared the maximum absolute edge difference between "
        "networks against a permutation null (1,000 permutations). The global strength invariance "
        "test compared the difference in summed absolute edge weights. Both tests used alpha = .05."
    ))

    add_heading(doc, "Datasets", level=2)

    add_heading(doc, "Dataset 1: Positive Psychology RCT (AHI-CES-D)", level=3)

    add_paragraph(doc, (
        "Data from a randomized controlled trial of web-based positive psychology interventions "
        "(Woodworth et al., 2017, 2018). Participants (N = 295) were randomly assigned to one of "
        "four conditions: Using Signature Strengths, Three Good Things, Gratitude Visit, or a "
        "control condition (Recording Early Memories). Measurements occurred at six timepoints: "
        "pretest, posttest (7 days), and follow-ups at 14, 38, 98, and 189 days. Instruments "
        "included the 24-item Authentic Happiness Inventory (AHI; Park et al., 2010) and the "
        "20-item Center for Epidemiologic Studies Depression Scale (CES-D; Radloff, 1977), "
        "yielding 44 individual questionnaire items as fundamental units. Data were obtained from "
        "figshare (doi:10.6084/m9.figshare.1577563.v1) under CC-BY 4.0 license."
    ))

    add_heading(doc, "Dataset 2: Xinxiang Mental Health Screening", level=3)

    add_paragraph(doc, (
        "Item-level responses from 24,292 university students assessed during COVID-19 screening "
        "(February-March 2021; Su et al., 2024). Four instruments were administered: the 9-item "
        "Patient Health Questionnaire (PHQ-9), the 7-item Generalized Anxiety Disorder scale "
        "(GAD-7), the 7-item Insomnia Severity Index (ISI), and the 14-item Perceived Stress "
        "Scale (PSS), yielding 37 individual items as fundamental units. PHQ-9 total scores "
        "defined severity groups: none (0-4; n = 16,886), mild (5-9; n = 6,090), moderate "
        "(10-14; n = 957), moderately severe (15-19; n = 262), and severe (20+; n = 97). Data "
        "were obtained from the openly available data descriptor (Su et al., 2024) under CC-BY 4.0 license."
    ))

    add_heading(doc, "Dataset 3: DASS-42 Cross-Sectional Survey", level=3)

    add_paragraph(doc, (
        "Item-level responses from 39,775 participants who completed the 42-item Depression "
        "Anxiety Stress Scales (DASS-42; Lovibond & Lovibond, 1995) via an online platform "
        "(2017-2019; openpsychometrics.org). The DASS-42 comprises three 14-item subscales "
        "(Depression, Anxiety, Stress), yielding 42 individual items as fundamental units. "
        "Depression subscale scores defined severity groups following standard DASS-42 cutoffs: "
        "normal (0-9; n = 8,746), mild (10-13; n = 3,786), moderate (14-20; n = 7,069), "
        "severe (21-27; n = 6,477), and extremely severe (28+; n = 13,448)."
    ))

    add_heading(doc, "Dataset 4: Berle PTSD Treatment", level=3)

    add_paragraph(doc, (
        "Item-level data from 124 participants receiving trauma-focused cognitive behavioral "
        "therapy (TF-CBT; Berle et al., 2018). Instruments included the 17-item PTSD Checklist "
        "(PCL) and the 8-item Personal Wellbeing Index (PWI), yielding 25 individual items as "
        "fundamental units. Assessments occurred at four timepoints: baseline, post-treatment, "
        "3-month follow-up, and 9-month follow-up. Data were obtained from OSF "
        "(osf.io/b24dm)."
    ))

    add_heading(doc, "Analytical Approach", level=2)

    add_paragraph(doc, (
        "All analyses used individual questionnaire items as the fundamental measurable unit. "
        "Full pairwise Spearman correlation matrices were computed among all items within each "
        "condition. WJ was computed between correlation matrices for all condition pairs. No items "
        "were excluded, no correlations were pre-filtered, and no hypotheses about which item "
        "pairs should relate were imposed. This discovery-first approach allows the data to reveal "
        "which symptom relationships reorganize, rather than testing whether pre-selected "
        "relationships change. Pearson correlations were computed in parallel to assess method "
        "sensitivity."
    ))

    # ========================================================================
    # RESULTS
    # ========================================================================
    add_heading(doc, "Results", level=1)

    add_heading(doc, "Severity-Graded Architecture Divergence", level=2)

    add_paragraph(doc, (
        "In the Xinxiang dataset (N = 24,292), WJ decreased monotonically with increasing "
        "depression severity relative to the asymptomatic group: mild WJ = 0.605 (95% CI "
        "[0.572, 0.626]), moderate WJ = 0.563 (95% CI [0.531, 0.573]), moderately severe "
        "WJ = 0.527 (95% CI [0.486, 0.537]), and severe WJ = 0.474 (95% CI [0.399, 0.500]). "
        "All comparisons were significant after FDR correction (all p < .001; Figure 1). "
        "Kendall's tau indicated perfect monotonic ordering across four severity levels "
        "(tau = -1.000), though the small number of ordinal levels limits formal significance "
        "(p = .083); the individual permutation p-values (all p < .001) provide the primary "
        "statistical evidence for the severity-graded pattern. Correlation sign was preserved: as "
        "reported below (Reorganization Is Magnitude-Driven), the direct, magnitude-stratified "
        "sign-flip rate was at or below the within-group sampling floor, so the architectural "
        "difference is a change in the magnitude of symptom relationships rather than a reversal of "
        "their sign. The severity-graded pattern was replicated "
        "in the DASS-42 dataset (N = 39,775): normal vs. mild WJ = 0.676, normal vs. moderate "
        "WJ = 0.712, normal vs. severe WJ = 0.684, and normal vs. extremely severe WJ = 0.706 "
        "(all p < .001, FDR-corrected)."
    ))

    add_heading(doc, "Cascade Staging: Architectural Differences Extend Across Instruments", level=2)

    add_paragraph(doc, (
        "Pair-level analysis revealed that the pairs driving architectural divergence shifted "
        "systematically with severity. At mild severity, the top diverging pairs were "
        "within-instrument PHQ-9 pairs (PHQ_q1-PHQ_q2: delta_r = -0.276; PHQ_q2-PHQ_q4: "
        "delta_r = -0.265). At moderate severity, perceived stress items emerged "
        "(PSS_q7-PSS_q12: delta_r = 0.399). At severe levels, cross-instrument pairs dominated "
        "(ISI_q6-PSS_q10: delta_r = -0.582; ISI_q6-PSS_q9: delta_r = -0.582). This cascade "
        "staging pattern -- architectural differences concentrated within the core-affected domain "
        "at lower severity and extending to cross-domain relationships at higher severity -- is "
        "consistent with theoretical predictions of network theory (Borsboom, 2017). Because "
        "these comparisons are cross-sectional, the term 'cascade' describes the spatial pattern "
        "of divergence across severity strata, not a temporal process observed within individuals."
    ))

    add_paragraph(doc, (
        "Within-instrument WJ analysis confirmed differential divergence: PHQ-9 (depression) "
        "exhibited the greatest architectural difference from baseline (WJ = 0.466), followed by "
        "GAD-7 (anxiety; WJ = 0.514), ISI (insomnia; WJ = 0.534), and PSS (perceived stress; "
        "WJ = 0.658). In the DASS-42, the depression subscale diverged most (WJ = 0.540), anxiety "
        "moderately (WJ = 0.705), and stress remained nearly preserved (WJ = 0.909). The "
        "instrument measuring the condition used for severity stratification consistently showed "
        "the greatest architectural difference."
    ))

    add_heading(doc, "Temporal Dynamics of Architecture Reorganization", level=2)

    add_paragraph(doc, (
        "In the AHI-CES-D RCT (N = 295), architecture similarity relative to baseline declined "
        "over time: WJ = 0.820 at 7 days (p = .847, ns), WJ = 0.743 at 14 days (p = .002, "
        "FDR-corrected), WJ = 0.742 at 38 days (p = .006), WJ = 0.728 at 98 days (p = .002), "
        "and WJ = 0.736 at 189 days (p = .015; Figure 2). Architecture reorganization was not detectable "
        "at 7 days but became significant by 14 days and remained stable through 189 days. "
        "This temporal pattern suggests that symptom correlation architectures require "
        "approximately two weeks to measurably reorganize, after which they stabilize at a "
        "new configuration."
    ))

    add_paragraph(doc, (
        "None of the four intervention groups showed significantly greater pre-post reorganization "
        "than the control group (all p > .45). This is consistent with the original trial findings "
        "that these brief web-based interventions had limited sustained effects (Woodworth et al., "
        "2017)."
    ))

    add_paragraph(doc, (
        "In the Berle PTSD dataset (N = 124), the treatment trajectory showed a similar temporal "
        "pattern: baseline vs. post-CBT WJ = 0.743 (p = .480, ns), baseline vs. 3-month "
        "WJ = 0.666 (p = .022), and baseline vs. 9-month WJ = 0.699 (p = .222; Figure 3). Architecture "
        "reorganization peaked at 3 months post-treatment, with partial return toward baseline "
        "architecture by 9 months. The PTSD-specific instrument (PCL) reorganized more than the "
        "wellbeing instrument (PWI; WJ = 0.756 vs. 0.837), consistent with the within-instrument "
        "reorganization gradient observed in the Xinxiang data."
    ))

    add_heading(doc, "Within-Person Profile Analysis", level=2)

    add_paragraph(doc, (
        "Individual-level item response profile WJ was computed for 202 participants across "
        "695 person-timepoint observations. Profile WJ correlated significantly with CES-D "
        "symptom change at four of five timepoints: rho = 0.179 (p = .030) at 7 days, "
        "rho = 0.191 (p = .017) at 14 days, rho = 0.196 (p = .021) at 38 days, rho = 0.270 "
        "(p = .002) at 98 days, and rho = 0.150 (p = .101) at 189 days. Participants whose "
        "symptoms improved (below-median CES-D change) exhibited significantly greater profile "
        "reorganization (mean WJ = 0.808) than those who did not improve (mean WJ = 0.834; "
        "Mann-Whitney U p < .001). Lower profile WJ (more change) was associated with symptom "
        "improvement, suggesting that architecture change is a correlate of clinical change."
    ))

    add_heading(doc, "Gender Differences in Symptom Architecture", level=2)

    add_paragraph(doc, (
        "Among participants with moderate or greater depression severity (PHQ-9 >= 10), males "
        "(n = 505) and females (n = 811) exhibited a permutation-significant difference in symptom "
        "architecture (WJ = 0.670, divergence 1 - WJ = 0.330, p < .001). The magnitude is modest: it "
        "exceeds the within-group split-half floor (divergence of approximately 0.16) but by less "
        "than the severity-extreme comparisons, indicating a real but small gender difference in the "
        "relationships between symptoms at equivalent severity, a structural difference that total "
        "scores do not capture."
    ))

    add_heading(doc, "Head-to-Head Comparison with Network Comparison Test", level=2)

    add_paragraph(doc, (
        "NCT and WJ were applied to identical comparisons, with both of NCT's continuous tests "
        "reported. On the three Xinxiang severity comparisons, NCT's structure-invariance test "
        "found all three structurally different (all p < .05), and its global-strength test, which "
        "is continuous, ordered them by the difference in total connectivity (none vs. mild = 8.6, "
        "none vs. severe = 54.3, mild vs. severe = 63.5), returning that difference as "
        "nonsignificant for two of the three (p = .065 and .093). Across the ten pairwise DASS-42 "
        "severity comparisons, WJ divergence and NCT global-strength difference ordered the "
        "comparisons similarly (Spearman rank correlation = 0.92), but the two indices measure "
        "different constructs: WJ measures the proportion of the correlation architecture that has "
        "reorganized, whereas global strength measures the difference in total connectivity "
        "magnitude. These are orthogonal in principle (a network can reorganize completely while "
        "preserving total strength, or scale uniformly with no reorganization) and can diverge in "
        "practice: on the Xinxiang data the two indices reversed their top-ranked comparison. Global "
        "strength is also unbounded and scale-dependent (ranging 2.8 to 72.9 across the DASS "
        "comparisons), so it is not comparable across instruments or studies, whereas WJ is bounded "
        "in [0, 1]. WJ's contribution is therefore not that it is continuous where NCT is binary, "
        "since NCT's global strength is continuous; it is that WJ provides a bounded, model-free, "
        "reorganization-specific index that is directly interpretable as a proportion and comparable "
        "across instruments, a combination the existing tests do not provide together (Figure 4)."
    ))

    add_heading(doc, "Sensitivity Analyses", level=2)

    add_paragraph(doc, (
        "Spearman and Pearson correlation methods produced nearly identical WJ values (maximum "
        "difference = 0.029 across all comparisons), indicating robustness to correlation method "
        "choice. Binary Jaccard decreased monotonically across nine tested thresholds (0.1 to "
        "0.6), confirming that the topological reorganization finding is not threshold-dependent. "
        "The dose-response pattern was preserved across all sensitivity variants."
    ))

    add_heading(doc, "Reorganization Is Magnitude-Driven, With Sign Preserved", level=2)

    add_paragraph(doc, (
        "A natural question is whether the reorganization reflects changes in the magnitude of "
        "symptom correlations or reversals of their sign. Measured directly and stratified by "
        "correlation magnitude, sign reversal was rare and confined to near-zero correlations. In the "
        "DASS-42 Normal versus Extremely Severe comparison, the direct sign-flip rate was 1.3% across "
        "all pairs and fell to 0% among pairs with correlation magnitude of at least 0.10 in both "
        "conditions; the all-pairs rate was itself below a within-group split-half null (2.0%), so the "
        "few observed flips did not exceed what independent samples of a single condition produce by "
        "sampling alone. The AHI-CES-D pre-post comparison showed the same pattern (1.7% at all pairs, "
        "0% at |r| >= 0.10). The larger raw sign-inversion percentages seen only in the smallest "
        "subgroup comparisons (each n < 70) reflect the instability of correlation estimates at small "
        "sample sizes rather than genuine reorganization, and they too vanish under stratification. "
        "The reorganization measured by WJ is therefore a rearrangement of correlation strength, with "
        "the sign of symptom relationships preserved."
    ))

    add_heading(doc, "Per-Symptom Reorganization Hubs", level=2)

    add_paragraph(doc, (
        "Decomposing the architectural change to the level of individual items identifies which "
        "symptoms reorganize their relationships most. For each item, the reorganization of its "
        "correlation profile (one minus the weighted Jaccard of its row vector between conditions) was "
        "computed. In the DASS-42 Normal versus Extremely Severe comparison, the items with the "
        "greatest profile reorganization were depression symptoms (items Q38, Q21, Q37, Q10, and Q3, "
        "with per-item reorganization of 0.51 to 0.68), whereas anxiety and stress items reorganized "
        "least (0.13 to 0.16; Figure 6). Because severity was defined on the depression axis, the "
        "symptoms whose relational architecture restructures most are those most central to the "
        "severity gradient, an item-resolved pattern that pair-level and global metrics do not "
        "surface."
    ))

    add_heading(doc, "Architectural Divergence Concentrates in the Strongest Correlations", level=2)

    add_paragraph(doc, (
        "Comparing continuous weighted Jaccard to binary Jaccard across a sweep of magnitude "
        "thresholds localizes where in the correlation distribution the divergence between conditions "
        "concentrates. In the DASS-42 Normal versus Extremely Severe comparison, the gap between "
        "continuous WJ (0.72) and binary Jaccard grew monotonically with the threshold, from -0.06 at "
        "|r| >= 0.1 to +0.62 at |r| >= 0.5. A gap that increases with the magnitude cutoff indicates "
        "that the strongest symptom correlations reorganize proportionally more than the weak bulk, so "
        "the architectural divergence is driven by the core, high-magnitude relationships rather than "
        "by peripheral weak edges. Reporting the full threshold sweep, rather than a single cutoff, "
        "keeps the topological analysis free of an arbitrary threshold."
    ))

    # ========================================================================
    # DISCUSSION
    # ========================================================================
    add_heading(doc, "Discussion", level=1)

    add_paragraph(doc, (
        "This study introduced weighted Jaccard similarity as a bounded, model-free measure of "
        "psychometric correlation-architecture divergence and demonstrated it across four "
        "independent datasets, multiple instrument batteries, and multiple analytical designs. The "
        "primary findings are: (a) symptom-architecture divergence increases with severity in "
        "cross-sectional data (a severity-graded pattern), and the magnitude, anchored to a "
        "within-group sampling floor, is large at the severity extremes and near the floor between "
        "adjacent severities; (b) the reorganization is magnitude-driven with correlation sign "
        "preserved, and it concentrates in the strongest correlations, with depression symptoms as "
        "the reorganization hubs; (c) at higher severity the divergence involves proportionally more "
        "cross-instrument pairs; and (d) in longitudinal data, within-person profile reorganization "
        "correlates with clinical improvement. WJ and NCT's global-strength test can order "
        "comparisons similarly but measure different constructs (reorganization versus total "
        "connectivity); WJ's distinct value is that it is bounded, requires no network estimation, "
        "and is directly interpretable and comparable across instruments."
    ))

    add_heading(doc, "WJ Complements Existing Network Comparison Methods", level=2)

    add_paragraph(doc, (
        "WJ does not replace NCT but occupies a niche the existing tools do not fill together. "
        "NCT's structure and edge tests are hypothesis tests (whether the networks differ, and "
        "where), and its global-strength test yields a continuous magnitude, so magnitude "
        "quantification is not unique to WJ. What is unique to WJ is the combination of properties: "
        "it is bounded in [0, 1]; it requires no network estimation, whereas NCT and the "
        "network-distance measures built on it first fit a regularized graphical model, a step that "
        "is itself unstable and contested; it is directly interpretable as the proportion of the "
        "architecture that reorganized; and, being bounded and standardized, it is comparable "
        "across instruments, populations, and studies. NCT's global-strength difference has none of "
        "these last three properties: it indexes total connectivity rather than reorganization, it "
        "is unbounded and scale-dependent, and it presumes the regularized-network step. In the "
        "present data the two indices ordered the severity comparisons similarly on one dataset and "
        "diverged on another, consistent with their measuring related but distinct constructs."
    ))

    add_paragraph(doc, (
        "WJ also offers practical advantages for cross-study comparison. Because WJ is bounded "
        "between 0 and 1 and computed on standardized correlation vectors, it provides a common "
        "metric for comparing divergence across instruments, populations, and studies. A WJ "
        "of 0.65 from a depression severity comparison using the PHQ-9 is directly comparable to "
        "a WJ of 0.65 from a treatment study using the BDI-II, enabling meta-analytic synthesis "
        "of architecture divergence across the network psychometry literature."
    ))

    add_heading(doc, "Cascade Staging Reveals Divergence Dynamics", level=2)

    add_paragraph(doc, (
        "The cascade staging finding -- architectural differences concentrated within depression "
        "items at lower severity and extending to cross-instrument pairs at higher severity -- is "
        "consistent with network theory's prediction that disorder activation spreads through "
        "symptom-to-symptom connections (Borsboom, 2017). This finding extends the observation "
        "that specific symptoms are differentially central (Bringmann et al., 2019; Fried et al., "
        "2017) by demonstrating that specific symptom relationships are differentially affected "
        "at different severity levels. The pair-level decomposition that WJ enables -- identifying "
        "which specific symptom pairs contribute most to overall architectural divergence -- "
        "provides information about divergence structure that aggregate metrics (global strength, "
        "density) cannot capture."
    ))

    add_heading(doc, "Clinical Implications", level=2)

    add_paragraph(doc, (
        "The within-person finding that profile reorganization correlates with symptom improvement "
        "suggests a potential clinical monitoring application (cf. Bringmann et al., 2019; "
        "Lunansky et al., 2022). Rather than tracking only symptom "
        "severity (total scores), clinicians could monitor symptom architecture stability using "
        "repeated item-level assessments. A patient whose symptom architecture is reorganizing "
        "(decreasing profile WJ) may be exhibiting therapeutic change that precedes or accompanies "
        "score-level improvement. The present data do not establish WJ as a prognostic tool -- "
        "baseline architecture did not predict treatment response -- but do suggest it may serve "
        "as a concurrent indicator of therapeutic process."
    ))

    add_paragraph(doc, (
        "A concrete workflow illustrates this application: a clinician administering the PHQ-9 "
        "weekly to a caseload of patients could compute WJ between the item-level correlation "
        "matrix at intake and the current session. A declining WJ (increasing architectural "
        "divergence from intake) would indicate that the patient's symptom relationships are "
        "shifting -- a signal of therapeutic process that may precede or accompany total score "
        "reduction. Patients whose WJ remains stable despite score improvement may be exhibiting "
        "superficial symptom suppression without structural change, warranting closer monitoring."
    ))

    add_paragraph(doc, (
        "Importantly, WJ is agnostic to whether symptom networks are best understood as causal "
        "systems (Borsboom, 2017) or as reflections of latent variables. Both theoretical "
        "frameworks predict that correlation structures differ across severity levels; WJ measures "
        "the magnitude of that difference without adjudicating between generative models. This "
        "theoretical neutrality is a feature, not a limitation -- it allows WJ to serve as a "
        "descriptive tool within either framework."
    ))

    add_paragraph(doc, (
        "The gender difference in symptom architecture (WJ = 0.670 at equivalent severity) has "
        "implications for treatment personalization. If males and females with the same PHQ-9 "
        "total score have different symptom relationship structures, interventions targeting "
        "specific symptom connections may need to be gender-informed. This finding warrants "
        "replication in clinical treatment samples."
    ))

    add_heading(doc, "Limitations", level=2)

    add_paragraph(doc, (
        "Several limitations should be noted. First, all comparisons in the Xinxiang and DASS-42 "
        "datasets are cross-sectional; severity-based group comparisons establish that "
        "architectures differ across severity strata but do not demonstrate that architecture "
        "reorganizes as an individual transitions from mild to severe depression. "
        "Longitudinal within-person architecture tracking with repeated full item-level assessments "
        "would provide stronger evidence. Second, the AHI-CES-D interventions did not produce "
        "differential reorganization, limiting the ability to test WJ as a treatment sensitivity "
        "metric in that dataset; the Berle PTSD data partially addressed this but with modest "
        "sample size (N = 124). Third, the within-person profile WJ analysis used raw item "
        "response vectors rather than correlation matrices (which require multiple observations per "
        "condition to compute), making it a complementary but distinct measure from the between-group "
        "correlation matrix WJ. Fourth, effect sizes computed relative to the permutation null are "
        "not directly comparable to effect sizes from other statistical tests. Fifth, this study "
        "examined only linear (Pearson) and rank-order (Spearman) correlations; mutual information "
        "or distance correlations might capture nonlinear symptom relationships that reorganize "
        "differently."
    ))

    add_heading(doc, "Future Directions", level=2)

    add_paragraph(doc, (
        "Several extensions of this work are warranted. First, application to ecological momentary "
        "assessment (EMA) data would enable within-person temporal network WJ trajectories, "
        "connecting nomothetic architecture differences to idiographic dynamics. Second, the "
        "cascade staging finding should be tested in treatment datasets where therapy targets "
        "specific symptom clusters -- WJ could reveal whether targeted interventions produce "
        "localized architecture change that propagates or remains contained. Third, integration "
        "with biological measures (e.g., gene expression networks, brain functional connectivity) "
        "would test whether symptom-level architecture reorganization corresponds to molecular "
        "or neural architecture reorganization measured with the same WJ methodology."
    ))

    # ========================================================================
    # CONCLUSIONS
    # ========================================================================
    add_heading(doc, "Conclusions", level=1)

    add_paragraph(doc, (
        "Weighted Jaccard similarity gives network psychometry a bounded, model-free, "
        "interpretable index of how much a symptom correlation architecture reorganizes between "
        "conditions or over time. It complements the Network Comparison Test rather than replacing "
        "it: NCT tests whether two networks differ and, through its global-strength statistic, how "
        "much total connectivity differs, whereas WJ measures the proportion of the architecture "
        "that reorganized, on a bounded [0, 1] scale, without fitting a regularized network model, "
        "and comparably across instruments and studies. The severity-graded divergence, the "
        "per-symptom reorganization hubs, and the within-person clinical correlates reported here "
        "illustrate what the metric surfaces when applied at the item level. WJ requires no "
        "specialized software beyond standard correlation computation and applies to any "
        "psychometric instrument scored at the item level."
    ))

    # ========================================================================
    # DECLARATIONS
    # ========================================================================
    add_heading(doc, "Declaration of Generative AI Use", level=1)

    add_paragraph(doc, (
        "Claude (Anthropic, 2026) was used as a programming assistant during pipeline "
        "development, manuscript formatting, and code review. All analytical decisions, "
        "methodology design, data interpretation, and scientific conclusions are the sole "
        "responsibility of the author. The AI tool was not used to generate scientific text, "
        "interpret results, or formulate hypotheses. All code was reviewed and validated by "
        "the author prior to execution. Full AI interaction transcripts (prompts and outputs) are "
        "retained by the author and available upon editorial request."
    ))

    add_heading(doc, "Data Availability", level=1)

    add_paragraph(doc, (
        "The AHI-CES-D dataset is available from figshare (doi:10.6084/m9.figshare.1577563.v1). "
        "The Xinxiang dataset is available via its data descriptor (Su et al., 2024; Scientific "
        "Data, doi:10.1038/s41597-024-03888-8). The DASS-42 dataset is available from "
        "openpsychometrics.org. The Berle PTSD dataset is available from OSF (osf.io/b24dm). "
        "All analysis code is available at https://github.com/nwharbert8-ui/psychology-wj-networks."
    ))

    add_heading(doc, "CRediT Author Statement", level=1)

    add_paragraph(doc, (
        "Drake H. Harbert: Conceptualization, Methodology, Software, Formal Analysis, "
        "Investigation, Data Curation, Writing - Original Draft, Writing - Review & Editing, "
        "Visualization."
    ))

    add_heading(doc, "Declaration of Competing Interest", level=1)

    add_paragraph(doc, "The author declares no competing interests.")

    add_heading(doc, "Acknowledgments", level=1)

    add_paragraph(doc, (
        "The author thanks Woodworth et al. (2017, 2018) for making the AHI-CES-D dataset "
        "publicly available, Su et al. (2024) for the Xinxiang mental health screening dataset, "
        "openpsychometrics.org for the DASS-42 dataset, and Berle et al. (2018) for the PTSD "
        "treatment dataset. Computational resources were provided by Inner Architecture LLC."
    ))

    # ========================================================================
    # FIGURE LEGENDS
    # ========================================================================
    add_heading(doc, "Figure Legends", level=1)

    add_paragraph(doc, (
        "Figure 1. Dose-response relationship between depression severity and symptom "
        "architecture reorganization in the Xinxiang dataset (N = 24,292). Bars represent "
        "weighted Jaccard similarity (WJ) between the asymptomatic group and each severity "
        "level. Error bars indicate 95% bootstrap confidence intervals. *** p < .001, "
        "FDR-corrected. Lower WJ indicates greater architectural reorganization."
    ))

    add_paragraph(doc, (
        "Figure 2. Longitudinal trajectory of symptom architecture drift in the AHI-CES-D "
        "RCT (N = 295). Points represent WJ between baseline and each follow-up timepoint "
        "(all participants pooled). Error bars indicate 95% bootstrap confidence intervals. "
        "Architecture reorganization was not detectable at 7 days but became significant by "
        "14 days and remained stable through 189 days. ** p < .01, * p < .05, ns = not "
        "significant, FDR-corrected."
    ))

    add_paragraph(doc, (
        "Figure 3. Symptom architecture trajectory through trauma-focused CBT in the Berle "
        "PTSD dataset (N = 124). Points represent WJ between baseline and each treatment "
        "phase. Architecture reorganization peaked at 3 months post-treatment, with partial "
        "return toward baseline by 9 months. Error bars indicate 95% bootstrap confidence "
        "intervals."
    ))

    add_paragraph(doc, (
        "Figure 4. Head-to-head of WJ and the NCT structure test on identical Xinxiang severity "
        "comparisons. Left panel: WJ reorganization magnitude (percentage of the architecture "
        "reorganized). Right panel: the NCT structure test, a hypothesis test, returns "
        "\"significant\" for all three comparisons at this sample size (Sig = significant). The two "
        "indices answer different questions; NCT's continuous global-strength statistic, reported "
        "in the text, orders the comparisons and is compared directly with WJ there."
    ))

    add_paragraph(doc, (
        "Figure 5. Within-person profile WJ analysis (AHI-CES-D, N = 202). Left panel: "
        "Distribution of profile WJ (baseline vs. each timepoint) by follow-up occasion, "
        "showing decreasing profile stability over time. Right panel: Scatter plot of profile "
        "WJ vs. CES-D change at the final timepoint, showing that greater profile change "
        "(lower WJ) is associated with symptom improvement (negative CES-D change)."
    ))

    add_paragraph(doc, (
        "Figure 6. Per-symptom reorganization hubs (DASS-42, Normal vs. Extremely Severe). Each bar "
        "is one item's profile reorganization (one minus the weighted Jaccard of its row vector "
        "between conditions), sorted from most to least reorganized. The symptoms whose correlation "
        "profiles restructure most are depression items (Q38, Q21, Q37, Q10, Q3), whereas anxiety "
        "and stress items reorganize least, consistent with severity being defined on the depression "
        "axis."
    ))

    doc.add_page_break()

    # ========================================================================
    # REFERENCES
    # ========================================================================
    add_heading(doc, "References", level=1)

    references = [
        "Anthropic. (2026). Claude (Opus 4.6 version) [Large language model]. https://claude.ai",
        "Beard, C., Millner, A. J., Forgeard, M. J. C., Fried, E. I., Hsu, K. J., Treadway, M. T., Leonard, C. V., Kertz, S. J., & Bjorgvinsson, T. (2016). Network analysis of depression and anxiety symptom relationships in a psychiatric sample. Psychological Medicine, 46(16), 3359-3369. https://doi.org/10.1017/S0033291716002300",
        "Berle, D., Hilvert-Bruce, Z., Steel, Z., Essam, B., & Kenardy, J. (2018). Wellbeing in PTSD [Data set]. Open Science Framework. https://osf.io/b24dm/",
        "Borsboom, D. (2017). A network theory of mental disorders. World Psychiatry, 16(1), 5-13. https://doi.org/10.1002/wps.20375",
        "Borsboom, D., Deserno, M. K., Rhemtulla, M., Epskamp, S., Fried, E. I., McNally, R. J., Robinaugh, D. J., Perugini, M., Dalege, J., Costantini, G., Isvoranu, A.-M., Wysocki, A. C., van Borkulo, C. D., van Bork, R., & Waldorp, L. J. (2021). Network analysis of multivariate data in psychological science. Nature Reviews Methods Primers, 1, 58. https://doi.org/10.1038/s43586-021-00055-w",
        "Bringmann, L. F., Elmer, T., Epskamp, S., Krause, R. W., Schoch, D., Wichers, M., Wigman, J. T. W., & Snippe, E. (2019). What do centrality measures measure in psychological networks? Journal of Abnormal Psychology, 128(8), 892-903. https://doi.org/10.1037/abn0000446",
        "Cramer, A. O. J., Waldorp, L. J., van der Maas, H. L. J., & Borsboom, D. (2010). Comorbidity: A network perspective. Behavioral and Brain Sciences, 33(2-3), 137-150. https://doi.org/10.1017/S0140525X09991567",
        "Epskamp, S., Borsboom, D., & Fried, E. I. (2018). Estimating psychological networks and their accuracy: A tutorial paper. Behavior Research Methods, 50(1), 195-212. https://doi.org/10.3758/s13428-017-0862-1",
        "Fried, E. I., van Borkulo, C. D., Cramer, A. O. J., Boschloo, L., Schoevers, R. A., & Borsboom, D. (2017). Mental disorders as networks of problems: A review of recent insights. Social Psychiatry and Psychiatric Epidemiology, 52(1), 1-10. https://doi.org/10.1007/s00127-016-1319-z",
        "Jaccard, P. (1912). The distribution of the flora in the alpine zone. New Phytologist, 11(2), 37-50. https://doi.org/10.1111/j.1469-8137.1912.tb05611.x",
        "Lovibond, P. F., & Lovibond, S. H. (1995). The structure of negative emotional states: Comparison of the Depression Anxiety Stress Scales (DASS) with the Beck Depression and Anxiety Inventories. Behaviour Research and Therapy, 33(3), 335-343. https://doi.org/10.1016/0005-7967(94)00075-U",
        "Lunansky, G., van Borkulo, C. D., Haslbeck, J. M. B., van der Linden, M. A., Garay, C. J., Etchevers, M. J., & Borsboom, D. (2022). The mental health ecosystem: Extending symptom networks with risk and protective factors. Frontiers in Psychiatry, 13, 799532. https://doi.org/10.3389/fpsyt.2022.799532",
        "McNally, R. J., Robinaugh, D. J., Wu, G. W. Y., Wang, L., Deserno, M. K., & Borsboom, D. (2015). Mental disorders as causal systems: A network approach to posttraumatic stress disorder. Clinical Psychological Science, 3(6), 836-849. https://doi.org/10.1177/2167702614553230",
        "Park, N., Peterson, C., & Seligman, M. E. P. (2010). When is the search for meaning related to life satisfaction? Applied Psychology: Health and Well-Being, 2(1), 1-13. https://doi.org/10.1111/j.1758-0854.2009.01024.x",
        "Radloff, L. S. (1977). The CES-D scale: A self-report depression scale for research in the general population. Applied Psychological Measurement, 1(3), 385-401. https://doi.org/10.1177/014662167700100306",
        "Su, Z., Liu, R., Wei, Y., Zhang, R., Xu, X., Wang, Y., Zhu, Y., Wang, L., Liang, L., Wang, F., & Zhang, X. (2024). Temporal dynamics in psychological assessments: A novel dataset with scales and response times. Scientific Data, 11(1), 1046. https://doi.org/10.1038/s41597-024-03888-8",
        "van Borkulo, C. D., van Bork, R., Boschloo, L., Kossakowski, J. J., Tio, P., Schoevers, R. A., Borsboom, D., & Waldorp, L. J. (2022). Comparing network structures on three aspects: A permutation test. Psychological Methods, 28(6), 1273-1285. https://doi.org/10.1037/met0000476",
        "Woodworth, R. J., O'Brien-Malone, A., Diamond, M. R., & Schuez, B. (2017). Web-based positive psychology interventions: A reexamination of effectiveness. Journal of Clinical Psychology, 73(3), 218-232. https://doi.org/10.1002/jclp.22328",
        "Woodworth, R. J., O'Brien-Malone, A., Diamond, M. R., & Schuez, B. (2018). Data from 'Web-based positive psychology interventions: A reexamination of effectiveness.' Journal of Open Psychology Data, 6(1), 1. https://doi.org/10.5334/jopd.35",
    ]

    for ref in references:
        p = doc.add_paragraph()
        run = p.add_run(ref)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        p.paragraph_format.line_spacing = 2.0
        p.paragraph_format.first_line_indent = Inches(-0.5)
        p.paragraph_format.left_indent = Inches(0.5)

    # Save
    doc.save(OUTPUT_PATH)
    print(f"Manuscript saved: {OUTPUT_PATH}")
    print(f"File size: {os.path.getsize(OUTPUT_PATH)} bytes")


if __name__ == "__main__":
    main()
