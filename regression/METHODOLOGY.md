# PMDS Impact Study: Regression Methodology

## 1. Study Design and Sample

This study evaluates the impact of Pre-Monsoon Dry Sowing (PMDS) adoption on four broad outcome families -- dietary diversity, women's empowerment, agricultural diversification, and cost of cultivation -- among 917 farming households in Andhra Pradesh, India. The households form a balanced panel across 13 districts and 6 agro-climatic zones (ACZs) under the APCNF (Andhra Pradesh Community-managed Natural Farming) programme.

### Survey Rounds

Data were collected in three rounds spanning two agricultural years:

| Round | Label | Role |
|-------|-------|------|
| Y1R3 | Year 1, Round 3 | Baseline (pre-period) |
| Y2R2 | Year 2, Round 2 | Mid-line (used only in panel regressions) |
| Y2R3 | Year 2, Round 3 | Endline (primary outcome round) |

### Treatment Definition

The treatment variable (`pmds_Y2R3`) is a binary indicator equal to 1 if the household self-reported PMDS adoption at endline. Adoption is observational, not randomised. Treatment status can also be decomposed into:

- **Cohort dummies**: continuing adopter, new adopter, dropper, never-adopter
- **Use-type dummies**: consumption, soil improvement, grazing, sale

### Why ANCOVA Instead of Difference-in-Differences

With only one true pre-period (Y1R3) and potential baseline imbalance between adopters and non-adopters, we use ANCOVA -- which controls directly for the baseline level of each outcome -- rather than difference-in-differences. ANCOVA does not require a parallel-trends assumption and, as McKenzie (2012) shows, dominates DiD in statistical power when the autocorrelation of outcomes is low to moderate, which is typical for agricultural and dietary data.


## 2. Core Specification

### The ANCOVA Model

Every primary regression follows this structure:

```
Y_{i,endline} = alpha + beta_1 * PMDS_i + beta_2 * Y_{i,baseline} + gamma' X_i + delta_d + epsilon_i
```

Where:

- **Y at endline** is the outcome of interest for household *i* (measured in levels, IHS-transformed, or per acre)
- **PMDS** is the binary treatment indicator
- **Y at baseline** is the same outcome measured at Y1R3 (the lagged dependent variable)
- **X** is a vector of household-level controls (described below)
- **delta_d** represents district fixed effects (13 districts, drop-first encoding)
- **epsilon** is the error term, clustered at the mandal level

The coefficient **beta_1** is the parameter of interest: the average difference in the outcome between PMDS adopters and non-adopters, conditional on baseline outcome, household characteristics, and district.

### Control Variables

The standard control set (used in all regressions) includes:

**Demographics:**
- Household head age, gender, and education level (ordinal)
- Primary woman's education level (ordinal)
- Household size
- Caste indicators (SC, ST, OBC; General is the reference category)
- Religion indicators (Islam, Christianity, Others; Hindu is the reference)

**Livelihoods and assets:**
- Primary occupation dummies (cultivation, agricultural labour, wage work, non-agricultural, pension)
- MGNREGA participation
- Ration card holder status
- Bovine animal ownership

**Farm characteristics:**
- Net sown area (acres)
- Years of natural farming experience
- Baseline irrigation status

For input and cost regressions, an **extended** control set adds four NF practice indicators: kashayam use, border cropping, trap cropping, and kitchen garden presence. These capture the intensity of natural farming practice adoption beyond PMDS itself.

### District Fixed Effects

Dummy variables for each of the 13 districts absorb time-invariant district-level differences such as agro-ecological conditions, local input prices, extension programme intensity, and state policy variation.

### Mandal-Level Clustering

Standard errors are clustered at the mandal level. This is because APCNF rolls out through mandal-level extension workers, so treatment penetration varies at this level and within-mandal outcome correlation must be accounted for.

### The IHS Transform

Monetary outcomes (costs in rupees) and count variables with heavy right skew are transformed using the inverse hyperbolic sine (IHS):

```
IHS(x) = ln(x + sqrt(x^2 + 1))
```

The IHS has two key advantages over a standard log transform: it handles zero values naturally, and it approximates ln(2x) for large values. We interpret IHS coefficients in two ways:

- **Approximate percentage change**: (exp(beta) - 1) x 100 -- valid when the control-group mean is large
- **Exact level change**: We back-transform using the IHS inverse to compute the exact rupee change at the control-group mean

### Per-Acre Normalisation

For cost outcomes, we also report per-acre specifications (denoted with `_pa`). These divide the cost by net sown area (replacing zeros with NaN to avoid division by zero) and then apply the IHS transform. Note that 219 control-group households report zero net sown area and therefore drop from all per-acre regressions.


## 3. Outcome Families and Regression Tables

All primary regressions use the ANCOVA specification described above. Panel specifications (noted in the table) use household and time fixed effects via panel OLS on long-format data across 2 or 3 rounds.

| Table | Script | Outcome Family | Key Outcomes | Notes |
|-------|--------|----------------|-------------|-------|
| 1 | reg_00 | Summary Statistics | Descriptive means by treatment group | Balance table with t-tests |
| 2 | reg_00 | Baseline Balance | Covariate balance across treatment arms | Differential attrition test |
| 3 | reg_01 | Diet Diversity | HDDS, healthy/unhealthy diet scores, 10 food-group indicators | BH FDR correction on food groups |
| 4 | reg_02 | Empowerment | Participation, autonomy, food autonomy scores; 7 domain indicators | BH FDR correction on domains |
| 5 | reg_03 | Agricultural Diversification | Kitchen garden adoption, crop counts, fruit trees, cropping intensity | Panel FE for KG/fruit; ANCOVA for intensity |
| 6 | reg_04 | Robustness | PSM, CEM, IPW, Oster bounds, wild bootstrap | Across HDDS, empowerment, and KG |
| 7 | reg_05 | ACZ Stratification | HDDS, empowerment, KG by agro-climatic zone | Interaction terms + Chow test |
| 8 | reg_06 | Heterogeneity | Cohort effects, use-type channels, interaction terms | Subgroup regressions |
| 8b | reg_08 | Use Intention | 4 design variants x 3 outcome families | Full sample + adopters-only |
| 9 | reg_09 | Input Costs (primary) | Labor, chemicals, bio-inputs, machinery, seeds, total cost | BH FDR; winsorised and per-acre robustness |
| 10 | reg_10 | IPM Exploration | Chemical costs with/without IPM and irrigation controls | Mediation test for chemical reduction |
| 11 | reg_11 | Full Cost of Cultivation | Energy, NF inputs, out-of-pocket, in-pocket costs | Extends Table 9 with additional components |
| 12 | reg_12 | Cost Disaggregation | Fertiliser types, seed sources, machinery types, cohort trends | Granular cost decomposition |
| 13 | reg_13 | Crop Stratification | Paddy vs non-paddy subsamples for all cost outcomes | Interaction: PMDS x paddy |

### Consolidated Regression Notebook

All 13 tables are reproduced in a single executable Jupyter notebook: `regression/Consolidated_Regression_Analysis.ipynb` (64 cells). The notebook loads the analysis dataset (`reg_analysis_data.pkl`), runs every specification documented above, and displays results inline. It serves as the single source of truth for verifying that individual script outputs are consistent.

Key notebook sections beyond the table-by-table regressions include:

- **Seed source disaggregation** (cell 46): Regressions for own, purchased, and certified seed use, plus seed source count
- **Machinery type disaggregation** (cell 47): Regressions for 8 machine types and type-specific costs (with minimum sample size guards)
- **Alternative estimators** (cell 29): Poisson, Logit, and Ordered Probit with a minimal control set
- **Use-intention decomposition** (cells 49-50): Four design variants with F-tests for joint significance


## 4. Cost of Cultivation Variables

### How Cost Variables Are Constructed

All cost variables are extracted from raw survey data by `reg_09a_input_data_prep.py` and merged into the analysis dataset. The main aggregates are:

**Total input cost** = hired labour + chemical inputs + machinery (total) + seed cost. Each component is filled with zero if missing; the total is NaN only when all four components are missing.

**Chemical cost** = fertiliser + pesticide + herbicide costs.

**Machinery total cost** = hired machinery cost (cash payments) + own machinery cost (imputed depreciation).

**Out-of-pocket cost** = all cash expenditure items: hired labour + chemicals + hired machinery + seeds + fuel + power + irrigation + NF input materials. This excludes own-machinery depreciation since it is not a cash outflow.

**In-pocket cost** = own machinery depreciation only. This is the non-cash portion of total machinery cost.

**NF input cost** = sum of 10 material cost columns for bio-input preparation (jaggery, pulse flour, soil, lime, bacterium, pheromone traps, sticky traps, cowdung, cow urine, others). No labour cost is included because the survey has no NF-specific labour module. Note that cowdung cost includes imputed own-value for farmers who own cattle, so this is not purely a cash measure.

**Energy cost** = fuel + power + irrigation costs.

### Seed Source Variables

Farmers report the source of seeds they use for each crop. These are coded as: 1 = own saved seed, 2 = purchased, 3 = certified. We extract three binary indicators and one count variable:

| Variable | What It Captures |
|----------|-----------------|
| Seed own | Whether the household used any own saved seed (across all crops and seasons) |
| Seed purchased | Whether the household purchased any seed |
| Seed certified | Whether the household used any certified seed |
| Seed source count | Total number of distinct seed source types used (0 to 3) |

Each binary indicator takes the value 1 if that seed source was used for any crop in either season.

### Machinery Type Variables

The survey records whether households hired each of 8 machinery types and the cost paid. We extract a binary use indicator and a cost variable for each type:

| Machinery Type | What It Includes |
|---------------|-----------------|
| Tractor | Tractor hire for land preparation |
| Powertiller | Powertiller hire |
| Harvester | Combine harvester hire |
| Rotavator | Rotavator hire |
| Sprayer | Sprayer equipment hire |
| Manual tools | Manual tool hire (non-powered) |
| Bedmaker | Bed/ridge maker hire |
| Irrigation | Irrigation equipment hire |

For each type, we create:
- A **binary indicator** (1 if hired in any season)
- A **total cost** variable (rupees, summed across seasons), plus IHS, per-acre, log, and winsorised versions
- An overall **machinery type count** (how many distinct types were hired, 0 to 8)

**Important note on sample sizes:** Several machinery types (powertiller, harvester, rotavator, bedmaker) have very few households reporting use in the 917-household panel. After dropping observations with missing controls and applying district fixed effects, the effective regression sample falls below 30 for these types. In the consolidated notebook, regressions with fewer than 30 observations are skipped. Only tractor (N approximately 294) and irrigation equipment (N approximately 103) have large enough samples for meaningful type-level inference.

### Labour Variables

- **Hired labour cost**: Cash wages paid to hired workers for land preparation, sowing, weeding, and harvesting. Not specific to natural farming activities.
- **Own labour (person-days)**: Total household person-days across all farming activities. NF bio-input preparation time is embedded within this aggregate and cannot be separately identified.
- **Female labour shares**: Proportion of hired workers (or own-labour person-days) contributed by women.

### NF Preparation Time

The variable `nf_pmdstime` records self-reported hours spent on NF practices (mean approximately 8 hours, range 0-10, N=660). This time is **never monetised** into cost figures anywhere in the analysis. If it were imputed at the MGNREGA wage rate (approximately Rs 300/day), it would add roughly Rs 300 per farmer to the cost of NF adoption.

### The Net Sown Area Problem

Per-acre variables divide costs by net sown area. However, **219 control-group observations** report zero net sown area and drop from all per-acre regressions. All 219 are non-adopters. Of these, 56 report positive NF input costs and 78 report positive hired labour costs, suggesting they are real farming households with anomalous land-area reporting. The per-acre control sample is therefore smaller and potentially less representative than the full sample.


## 5. Robustness and Sensitivity

### Alternative Estimators

To assess the sensitivity of our findings to modelling choices, we apply several alternative estimators:

- **Propensity Score Matching (PSM)**: 1:1 nearest-neighbour matching on propensity scores estimated from baseline demographics. ANCOVA is then run on the matched sample.
- **Coarsened Exact Matching (CEM)**: Exact matching on coarsened (binned) versions of baseline variables.
- **Inverse Probability Weighting (IPW)**: ANCOVA weighted by the inverse of estimated propensity scores.
- **Alternative functional forms**: Poisson regression for count outcomes, Logit for binary outcomes, Ordered Probit for ordinal outcomes.

### Addressing Selection on Unobservables

We use **Oster (2019) bounds** to assess how much selection on unobservable factors would be needed to explain away our treatment effects. The method computes:

- **Delta**: the ratio of selection on unobservables to selection on observables required to reduce the treatment effect to zero. A delta greater than 1 means unobservable confounding would need to be stronger than what we already control for.
- **Beta-star**: the bias-adjusted coefficient assuming the maximum R-squared equals 1.0.

### Inference Robustness

With only 13 districts, asymptotic cluster-robust standard errors may be unreliable. We address this with **wild cluster bootstrap** inference, which provides a finite-cluster correction. Mandal-level clustering remains the default; the bootstrap serves as a robustness check.

### Sensitivity Checks

| Check | What Changes | Purpose |
|-------|-------------|---------|
| ACZ fixed effects instead of district FE | 6 zone dummies replace 13 district dummies | Tests whether results depend on how finely we control for geography |
| Drop NF practice controls | Remove kashayam, border crop, trap crop, and kitchen garden from extended controls | These may be mediators; including them could absorb part of the treatment effect |
| Winsorise at 1st/99th percentile | Extreme values are trimmed | Tests sensitivity to outliers |

### Multiple Testing Correction

Within each outcome family, we apply Benjamini-Hochberg FDR correction to account for testing multiple hypotheses simultaneously:

- 10 food-group indicators in Table 3
- 7 empowerment domain indicators in Table 4
- Multiple input cost outcomes in Table 9

This controls the false discovery rate at 5%.


## 6. Known Limitations

1. **Selection into PMDS adoption.** Treatment assignment is observational and self-reported. While we control for a rich set of baseline covariates and apply matching and weighting methods, unobserved confounders -- such as farmer motivation, quality of extension agent contact, or social network effects -- could bias the estimates. Oster bounds provide a partial diagnostic but cannot fully rule out omitted variable bias.

2. **Limited number of geographic clusters.** With 13 districts, asymptotic cluster-robust inference may be unreliable. Wild cluster bootstrap addresses this concern, but statistical power for detecting geographic heterogeneity remains limited.

3. **Missing land area for 219 control households.** These observations drop from all per-acre regressions, reducing the control sample and potentially introducing selection bias. The fact that all 219 are non-adopters means the per-acre treatment effect is estimated on a more selected (and smaller) comparison group.

4. **NF-specific labour is unmeasured.** The survey does not separately track time spent on natural farming activities. Own labour person-days capture all farming work, and NF bio-input preparation time is embedded within this aggregate. We cannot estimate the labour cost of NF adoption.

5. **Cowdung cost includes imputed own-value.** Farmers who own cattle report the imputed value of their own cowdung as an NF input cost. This means the NF input cost variable mixes cash expenditure with non-cash imputation, making it an imperfect measure of actual spending.

6. **NF preparation time is not monetised.** Self-reported NF preparation time (averaging about 8 hours per farmer) exists in the data but is never converted to a rupee value in any cost analysis. The true cost of NF practices is therefore understated by roughly Rs 300 per farmer.

7. **Self-reported treatment status.** PMDS adoption is based entirely on farmer self-report, which is subject to social desirability bias in the APCNF programme context. No administrative or observational verification of adoption status is available.
