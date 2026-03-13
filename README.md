# APCNF PMDS Impact Study — Analysis Pipeline Demo

Econometric analysis pipeline for evaluating the impact of Pre-Monsoon Dry Sowing (PMDS), a natural farming practice, on agricultural, economic, and social outcomes among 917 smallholder farmers in Andhra Pradesh, India.

**Note:** This is a demo version showing the analysis methodology and code. The underlying survey data is confidential and not included. This work was conducted for CEEW (Council on Energy, Environment and Water).

## Study Design

- **Sample:** 917 households across 13 districts
- **Survey rounds:** 3 rounds (Y1R3, Y2R2, Y2R3)
- **Estimation:** ANCOVA with district fixed effects, SEs clustered at mandal level (77 clusters)

## Key Methods Demonstrated

- **ANCOVA estimation** with lagged dependent variable controls
- **IHS (inverse hyperbolic sine) transformation** for cost variables with zeros
- **Propensity Score Matching** and **Inverse Probability Weighting**
- **Oster bounds** for selection on unobservables
- **Benjamini-Hochberg FDR correction** for multiple testing
- **Heterogeneity analysis** by caste, education, farm size
- **Agro-climatic zone stratification**
- **Use intention decomposition** (consumption vs soil purpose)

## Pipeline Structure

```
regression/
├── reg_utils.py              # Shared: ANCOVA runner, IHS transform, controls
├── reg_00_data_prep.py       # Step 1: Panel construction → analysis pickle
├── reg_09a_input_data_prep.py # Step 2: Input cost variable extraction
├── reg_01_diet.py            # Diet diversity (HDDS, food groups)
├── reg_02_empowerment.py     # Women's empowerment (WEAI-adapted)
├── reg_03_agriculture.py     # Agricultural practices
├── reg_04_robustness.py      # PSM, IPW, Oster bounds, BH-FDR
├── reg_05_acz_stratified.py  # Agro-climatic zone stratification
├── reg_06_heterogeneity.py   # Heterogeneity analysis
├── reg_08_use_intention.py   # Consumption vs soil use decomposition
├── reg_09_inputs.py          # Input cost regressions (IHS)
├── reg_10_ipm_exploration.py # IPM practice exploration
├── reg_11_pmds_coc.py        # Cost of cultivation
├── reg_12_cost_disaggregation.py # Disaggregated costs
├── reg_13_crop_stratified.py # Crop-stratified analysis
└── METHODOLOGY.md            # Full methodology documentation
```

## Tech Stack

Python, pandas, NumPy, statsmodels, linearmodels, matplotlib, Plotly, LaTeX (Beamer)

## Key Findings (Summary)

| Domain | Key Result |
|--------|-----------|
| Women's empowerment | +0.56 participation score (p=0.009) |
| Kitchen garden adoption | +18 pp (p<0.001) |
| Chemical fertilizer costs | -92% (IHS, p<0.001) |
| Pesticide costs | -86% (IHS, p<0.01) |
| Diet diversity (consumption adopters) | +0.95 HDDS (p<0.001) |

## Data Requirements

The analysis requires confidential survey microdata not included in this repository:
- APCNF household panel (917 x 372)
- Raw ODK survey pickles (3 rounds)

Contact CEEW for data access inquiries.
