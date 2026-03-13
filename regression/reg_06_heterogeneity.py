"""
reg_06_heterogeneity.py — Heterogeneity analysis for PMDS impact study.

Specifications:
  1. Cohort heterogeneity (new adopter vs continuing vs dropper) across all primary outcomes
  2. Use-type channels for diet outcomes
  3. Interaction regressions (PMDS x land, KG, gender, NF duration, education)
  4. Land size subgroup analysis
  5. Gender subgroup analysis
  6. NF practice bundle analysis

Output:
  - Table_8_Heterogeneity.xlsx (sheets: Cohort, UseType, Interactions, Subgroups)
  - coefplot_cohort_comparison.png
  - coefplot_heterogeneity.png
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from reg_utils import (
    run_ancova, coefficient_plot, save_table_to_excel, get_controls, _stars,
    PMDS_USE_TYPES, OUTPUT_DIR, FIGURES_DIR,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_treat_coef(res, treat_var):
    """Extract (coef, se, pval) for a treatment variable from results."""
    if treat_var in res.params.index:
        return (res.params[treat_var], res.bse[treat_var], res.pvalues[treat_var])
    return (np.nan, np.nan, np.nan)


def results_to_rows(label, res, treat_vars):
    """Convert a regression result into coef/SE row-pairs for a table."""
    if isinstance(treat_vars, str):
        treat_vars = [treat_vars]
    rows = []
    for tv in treat_vars:
        c, s, p = extract_treat_coef(res, tv)
        coef_row = {'Variable': tv, 'Label': label,
                    'Coef': f'{c:.4f}{_stars(p)}' if not np.isnan(c) else '',
                    'SE': f'({s:.4f})' if not np.isnan(s) else '',
                    'p-value': f'{p:.4f}' if not np.isnan(p) else '',
                    'N': int(res.nobs), 'R2': f'{res.rsquared:.4f}'}
        rows.append(coef_row)
    return rows


def f_test_equality(res, var1, var2):
    """F-test for equality of two coefficients: H0: var1 = var2."""
    if var1 not in res.params.index or var2 not in res.params.index:
        return np.nan, np.nan
    idx1 = list(res.params.index).index(var1)
    idx2 = list(res.params.index).index(var2)
    R = np.zeros((1, len(res.params)))
    R[0, idx1] = 1
    R[0, idx2] = -1
    try:
        f_stat = res.f_test(R)
        return float(f_stat.fvalue), float(f_stat.pvalue)
    except Exception:
        return np.nan, np.nan


# ---------------------------------------------------------------------------
# Primary outcomes & baselines
# ---------------------------------------------------------------------------

PRIMARY_OUTCOMES = {
    'hdds_Y2R3':                  'hdds_Y1R3',
    'diet_healthy_score_Y2R3':    'diet_healthy_score_Y1R3',
    'diet_unhealthy_score_Y2R3':  'diet_unhealthy_score_Y1R3',
    'emp_participation_score_Y2R3': 'emp_participation_score_Y1R3',
    'emp_autonomy_score_Y2R3':    'emp_autonomy_score_Y1R3',
    'emp_food_autonomy_Y2R3':     'emp_food_autonomy_Y1R3',
    'kg_has_Y2R3':                'kg_has_Y1R3',
}

OUTCOME_LABELS = {
    'hdds_Y2R3':                  'HDDS',
    'diet_healthy_score_Y2R3':    'Healthy Diet',
    'diet_unhealthy_score_Y2R3':  'Unhealthy Diet',
    'emp_participation_score_Y2R3': 'Emp: Participation',
    'emp_autonomy_score_Y2R3':    'Emp: Autonomy',
    'emp_food_autonomy_Y2R3':     'Emp: Food Autonomy',
    'kg_has_Y2R3':                'KG Adoption',
}

DIET_OUTCOMES = ['hdds_Y2R3', 'diet_healthy_score_Y2R3', 'diet_unhealthy_score_Y2R3']

EMP_OUTCOMES = [
    'emp_participation_score_Y2R3',
    'emp_autonomy_score_Y2R3',
    'emp_food_autonomy_Y2R3',
]


# ===================================================================
# SECTION 1: Cohort Heterogeneity
# ===================================================================

def run_cohort_heterogeneity(df, controls):
    """Cohort effects across all primary outcomes."""
    print("\n" + "=" * 60)
    print("SECTION 1: COHORT HETEROGENEITY")
    print("=" * 60)

    cohort_vars = ['is_new_adopter', 'is_continuing', 'is_dropper']
    rows = []

    cohort_coefs = {}  # for plotting

    for dep_var, bl_var in PRIMARY_OUTCOMES.items():
        label = OUTCOME_LABELS[dep_var]
        print(f"\n--- {label} ---")

        try:
            res = run_ancova(df, dep_var, cohort_vars, bl_var, controls,
                             fe_var='district', cluster_var='mandal')

            # Extract coefficients
            for cv in cohort_vars:
                c, s, p = extract_treat_coef(res, cv)
                rows.append({
                    'Outcome': label,
                    'Cohort': cv,
                    'Coef': f'{c:.4f}{_stars(p)}' if not np.isnan(c) else '',
                    'SE': f'({s:.4f})' if not np.isnan(s) else '',
                    'p-value': f'{p:.4f}' if not np.isnan(p) else '',
                    'N': int(res.nobs),
                    'R2': f'{res.rsquared:.4f}',
                })
                if cv in ['is_new_adopter', 'is_continuing', 'is_dropper']:
                    key = f"{label}: {cv.replace('is_', '')}"
                    cohort_coefs[key] = (c, s, p)

            # F-test: new_adopter = continuing
            f_val, f_pval = f_test_equality(res, 'is_new_adopter', 'is_continuing')
            print(f"  F-test (new=continuing): F={f_val:.4f}, p={f_pval:.4f}"
                  if not np.isnan(f_val) else "  F-test: could not compute")
            rows.append({
                'Outcome': label,
                'Cohort': 'F-test: new=cont',
                'Coef': f'F={f_val:.4f}' if not np.isnan(f_val) else '',
                'SE': '',
                'p-value': f'{f_pval:.4f}' if not np.isnan(f_pval) else '',
                'N': '',
                'R2': '',
            })

        except Exception as e:
            print(f"  ERROR: {e}")
            for cv in cohort_vars:
                rows.append({
                    'Outcome': label, 'Cohort': cv,
                    'Coef': 'ERROR', 'SE': '', 'p-value': '', 'N': '', 'R2': '',
                })

    cohort_df = pd.DataFrame(rows)
    return cohort_df, cohort_coefs


# ===================================================================
# SECTION 2: Use-Type Channels (diet outcomes)
# ===================================================================

def run_use_type_channels(df, controls):
    """Use-type channels for diet outcomes."""
    print("\n" + "=" * 60)
    print("SECTION 2: USE-TYPE CHANNELS")
    print("=" * 60)

    rows = []
    for dep_var in DIET_OUTCOMES:
        bl_var = PRIMARY_OUTCOMES[dep_var]
        label = OUTCOME_LABELS[dep_var]
        print(f"\n--- {label} ---")

        try:
            res = run_ancova(df, dep_var, PMDS_USE_TYPES, bl_var, controls,
                             fe_var='district', cluster_var='mandal')
            for ut in PMDS_USE_TYPES:
                c, s, p = extract_treat_coef(res, ut)
                rows.append({
                    'Outcome': label,
                    'Use-Type': ut.replace('pmds_use_', '').replace('_Y2R3', ''),
                    'Coef': f'{c:.4f}{_stars(p)}' if not np.isnan(c) else '',
                    'SE': f'({s:.4f})' if not np.isnan(s) else '',
                    'p-value': f'{p:.4f}' if not np.isnan(p) else '',
                    'N': int(res.nobs),
                    'R2': f'{res.rsquared:.4f}',
                })
        except Exception as e:
            print(f"  ERROR: {e}")

    usetype_df = pd.DataFrame(rows)
    return usetype_df


# ===================================================================
# SECTION 3: Interaction Regressions
# ===================================================================

def run_interactions(df, controls):
    """Interaction regressions for HDDS."""
    print("\n" + "=" * 60)
    print("SECTION 3: INTERACTION REGRESSIONS")
    print("=" * 60)

    dep_var = 'hdds_Y2R3'
    bl_var = 'hdds_Y1R3'
    rows = []
    interaction_coefs = {}  # for plotting

    # ---- 3a: PMDS x land size ----
    print("\n--- 3a: PMDS x Land Size ---")
    median_land = df['net_sown_area'].median()
    df['land_above_median'] = (df['net_sown_area'] > median_land).astype(float)
    df['pmds_x_land'] = df['pmds_Y2R3'] * df['land_above_median']
    print(f"  Median net_sown_area = {median_land:.2f}")
    print(f"  land_above_median: {df['land_above_median'].sum():.0f} / {df['land_above_median'].notna().sum():.0f}")

    try:
        res_land = run_ancova(df, dep_var, 'pmds_Y2R3', bl_var, controls,
                              fe_var='district', cluster_var='mandal',
                              add_vars=['pmds_x_land', 'land_above_median'])
        for v in ['pmds_Y2R3', 'pmds_x_land', 'land_above_median']:
            rows.extend(results_to_rows('PMDS x Land', res_land, v))
        c, s, p = extract_treat_coef(res_land, 'pmds_x_land')
        interaction_coefs['PMDS x Land (above median)'] = (c, s, p)
    except Exception as e:
        print(f"  ERROR: {e}")

    # ---- 3b: PMDS x KG adoption ----
    print("\n--- 3b: PMDS x KG Adoption ---")
    print("  NOTE: kg_has_Y2R3 may be a 'bad control' (mediator) -- interpret with caution")
    df['pmds_x_kg'] = df['pmds_Y2R3'] * df['kg_has_Y2R3']

    try:
        res_kg = run_ancova(df, dep_var, 'pmds_Y2R3', bl_var, controls,
                            fe_var='district', cluster_var='mandal',
                            add_vars=['pmds_x_kg', 'kg_has_Y2R3'])
        for v in ['pmds_Y2R3', 'pmds_x_kg', 'kg_has_Y2R3']:
            rows.extend(results_to_rows('PMDS x KG', res_kg, v))
        c, s, p = extract_treat_coef(res_kg, 'pmds_x_kg')
        interaction_coefs['PMDS x KG adoption'] = (c, s, p)
        # Flag bad control
        rows.append({'Variable': '', 'Label': 'PMDS x KG',
                     'Coef': 'CAUTION: kg_has may be mediator (bad control)',
                     'SE': '', 'p-value': '', 'N': '', 'R2': ''})
    except Exception as e:
        print(f"  ERROR: {e}")

    # ---- 3c: PMDS x Gender ----
    print("\n--- 3c: PMDS x Gender (HH head male) ---")
    df['pmds_x_male'] = df['pmds_Y2R3'] * df['hh_head_male']

    try:
        res_gen = run_ancova(df, dep_var, 'pmds_Y2R3', bl_var, controls,
                             fe_var='district', cluster_var='mandal',
                             add_vars=['pmds_x_male', 'hh_head_male'])
        for v in ['pmds_Y2R3', 'pmds_x_male', 'hh_head_male']:
            rows.extend(results_to_rows('PMDS x Gender', res_gen, v))
        c, s, p = extract_treat_coef(res_gen, 'pmds_x_male')
        interaction_coefs['PMDS x Male HH head'] = (c, s, p)
    except Exception as e:
        print(f"  ERROR: {e}")

    # ---- 3d: PMDS x NF duration ----
    print("\n--- 3d: PMDS x NF Duration ---")
    nf_positive = df.loc[df['nf_duration'] > 0, 'nf_duration']
    nf_median = nf_positive.median() if len(nf_positive) > 0 else 0
    df['nf_experienced'] = ((df['nf_duration'] > nf_median) & (df['nf_duration'] > 0)).astype(float)
    df['pmds_x_nf_exp'] = df['pmds_Y2R3'] * df['nf_experienced']
    print(f"  Median NF duration (among >0) = {nf_median:.1f}")
    print(f"  nf_experienced: {df['nf_experienced'].sum():.0f} / {df['nf_experienced'].notna().sum():.0f}")

    try:
        res_nf = run_ancova(df, dep_var, 'pmds_Y2R3', bl_var, controls,
                            fe_var='district', cluster_var='mandal',
                            add_vars=['pmds_x_nf_exp', 'nf_experienced'])
        for v in ['pmds_Y2R3', 'pmds_x_nf_exp', 'nf_experienced']:
            rows.extend(results_to_rows('PMDS x NF Exp', res_nf, v))
        c, s, p = extract_treat_coef(res_nf, 'pmds_x_nf_exp')
        interaction_coefs['PMDS x NF experienced'] = (c, s, p)
    except Exception as e:
        print(f"  ERROR: {e}")

    # ---- 3e: PMDS x Education ----
    print("\n--- 3e: PMDS x Education ---")
    df['edu_above_primary'] = (df['edu_hh_head_ord'] >= 4).astype(float)
    df['pmds_x_edu'] = df['pmds_Y2R3'] * df['edu_above_primary']
    print(f"  edu_above_primary: {df['edu_above_primary'].sum():.0f} / {df['edu_above_primary'].notna().sum():.0f}")

    try:
        res_edu = run_ancova(df, dep_var, 'pmds_Y2R3', bl_var, controls,
                             fe_var='district', cluster_var='mandal',
                             add_vars=['pmds_x_edu', 'edu_above_primary'])
        for v in ['pmds_Y2R3', 'pmds_x_edu', 'edu_above_primary']:
            rows.extend(results_to_rows('PMDS x Education', res_edu, v))
        c, s, p = extract_treat_coef(res_edu, 'pmds_x_edu')
        interaction_coefs['PMDS x Education (above primary)'] = (c, s, p)
    except Exception as e:
        print(f"  ERROR: {e}")

    interact_df = pd.DataFrame(rows)
    return interact_df, interaction_coefs


# ===================================================================
# SECTION 4: Land Size Subgroup Analysis
# ===================================================================

def run_land_subgroups(df, controls):
    """Split-sample analysis by land size."""
    print("\n" + "=" * 60)
    print("SECTION 4: LAND SIZE SUBGROUP ANALYSIS")
    print("=" * 60)

    dep_var = 'hdds_Y2R3'
    bl_var = 'hdds_Y1R3'
    rows = []

    subgroups = {
        'Small (<2 acres)':  df[df['net_sown_area'] < 2],
        'Medium (2-5 acres)': df[(df['net_sown_area'] >= 2) & (df['net_sown_area'] <= 5)],
        'Large (>5 acres)':  df[df['net_sown_area'] > 5],
    }

    for name, sub_df in subgroups.items():
        print(f"\n--- {name} (N={len(sub_df)}) ---")
        try:
            res = run_ancova(sub_df, dep_var, 'pmds_Y2R3', bl_var, controls,
                             fe_var='district', cluster_var='mandal')
            c, s, p = extract_treat_coef(res, 'pmds_Y2R3')
            rows.append({
                'Subgroup': name,
                'Outcome': 'HDDS',
                'Coef': f'{c:.4f}{_stars(p)}' if not np.isnan(c) else '',
                'SE': f'({s:.4f})' if not np.isnan(s) else '',
                'p-value': f'{p:.4f}' if not np.isnan(p) else '',
                'N': int(res.nobs),
                'R2': f'{res.rsquared:.4f}',
            })
        except Exception as e:
            print(f"  ERROR (possibly singular matrix for small subgroup): {e}")
            rows.append({
                'Subgroup': name, 'Outcome': 'HDDS',
                'Coef': 'ERROR', 'SE': str(e)[:60], 'p-value': '',
                'N': len(sub_df), 'R2': '',
            })

    return pd.DataFrame(rows)


# ===================================================================
# SECTION 5: Gender Subgroup Analysis
# ===================================================================

def run_gender_subgroups(df, controls):
    """Split-sample analysis by gender of HH head."""
    print("\n" + "=" * 60)
    print("SECTION 5: GENDER SUBGROUP ANALYSIS")
    print("=" * 60)

    rows = []
    # Remove hh_head_male from controls for subgroup (constant within subgroup)
    controls_no_gender = [c for c in controls if c != 'hh_head_male']

    subgroups = {
        'Male-headed HH':   df[df['hh_head_male'] == 1],
        'Female-headed HH': df[df['hh_head_male'] == 0],
    }

    # Run empowerment outcomes + HDDS
    outcomes_to_run = {
        'hdds_Y2R3': 'hdds_Y1R3',
        'emp_participation_score_Y2R3': 'emp_participation_score_Y1R3',
        'emp_autonomy_score_Y2R3': 'emp_autonomy_score_Y1R3',
        'emp_food_autonomy_Y2R3': 'emp_food_autonomy_Y1R3',
    }

    for name, sub_df in subgroups.items():
        print(f"\n--- {name} (N={len(sub_df)}) ---")
        for dep_var, bl_var in outcomes_to_run.items():
            label = OUTCOME_LABELS.get(dep_var, dep_var)
            try:
                res = run_ancova(sub_df, dep_var, 'pmds_Y2R3', bl_var,
                                 controls_no_gender,
                                 fe_var='district', cluster_var='mandal')
                c, s, p = extract_treat_coef(res, 'pmds_Y2R3')
                rows.append({
                    'Subgroup': name,
                    'Outcome': label,
                    'Coef': f'{c:.4f}{_stars(p)}' if not np.isnan(c) else '',
                    'SE': f'({s:.4f})' if not np.isnan(s) else '',
                    'p-value': f'{p:.4f}' if not np.isnan(p) else '',
                    'N': int(res.nobs),
                    'R2': f'{res.rsquared:.4f}',
                })
            except Exception as e:
                print(f"  ERROR ({label}): {e}")
                rows.append({
                    'Subgroup': name, 'Outcome': label,
                    'Coef': 'ERROR', 'SE': str(e)[:60], 'p-value': '',
                    'N': len(sub_df), 'R2': '',
                })

    return pd.DataFrame(rows)


# ===================================================================
# SECTION 6: NF Practice Bundles
# ===================================================================

def run_nf_bundles(df, controls):
    """NF practice bundle analysis."""
    print("\n" + "=" * 60)
    print("SECTION 6: NF PRACTICE BUNDLES")
    print("=" * 60)

    dep_var = 'hdds_Y2R3'
    bl_var = 'hdds_Y1R3'
    rows = []

    # Check which NF practice columns exist
    candidate_nf_cols = ['kg_has_Y2R3', 'nf_kash_0_Y2R3', 'nf_bordercrop_Y2R3',
                         'nf_trapcrop_Y2R3']
    existing_nf_cols = [c for c in candidate_nf_cols if c in df.columns]
    print(f"  NF practice columns found: {existing_nf_cols}")

    if not existing_nf_cols:
        # Try to find alternative names
        nf_candidates = [c for c in df.columns if 'nf_' in c.lower() or 'kash' in c.lower()
                         or 'bordercrop' in c.lower() or 'trapcrop' in c.lower()]
        print(f"  Alternative NF columns in data: {nf_candidates[:20]}")
        if nf_candidates:
            existing_nf_cols = nf_candidates[:4]
            print(f"  Using: {existing_nf_cols}")

    if existing_nf_cols:
        # Create bundle count
        df['nf_bundle_count'] = df[existing_nf_cols].sum(axis=1)
        df['pmds_x_bundle'] = df['pmds_Y2R3'] * df['nf_bundle_count']
        print(f"  nf_bundle_count distribution:")
        print(df['nf_bundle_count'].value_counts().sort_index().to_string())

        try:
            res_bundle = run_ancova(df, dep_var, 'pmds_Y2R3', bl_var, controls,
                                    fe_var='district', cluster_var='mandal',
                                    add_vars=['pmds_x_bundle', 'nf_bundle_count'])
            for v in ['pmds_Y2R3', 'pmds_x_bundle', 'nf_bundle_count']:
                c, s, p = extract_treat_coef(res_bundle, v)
                rows.append({
                    'Specification': 'Bundle Count Interaction',
                    'Variable': v,
                    'Coef': f'{c:.4f}{_stars(p)}' if not np.isnan(c) else '',
                    'SE': f'({s:.4f})' if not np.isnan(s) else '',
                    'p-value': f'{p:.4f}' if not np.isnan(p) else '',
                    'N': int(res_bundle.nobs),
                    'R2': f'{res_bundle.rsquared:.4f}',
                    'NF Practices': ', '.join(existing_nf_cols),
                })
        except Exception as e:
            print(f"  ERROR: {e}")

        # Categorical: PMDS only vs PMDS+KG vs PMDS+KG+more
        if 'kg_has_Y2R3' in existing_nf_cols:
            other_nf = [c for c in existing_nf_cols if c != 'kg_has_Y2R3']
            other_nf_sum = df[other_nf].sum(axis=1) if other_nf else pd.Series(0, index=df.index)

            df['nf_cat_pmds_only'] = ((df['pmds_Y2R3'] == 1) &
                                       (df['kg_has_Y2R3'] == 0)).astype(float)
            df['nf_cat_pmds_kg'] = ((df['pmds_Y2R3'] == 1) &
                                     (df['kg_has_Y2R3'] == 1) &
                                     (other_nf_sum == 0)).astype(float)
            df['nf_cat_pmds_kg_plus'] = ((df['pmds_Y2R3'] == 1) &
                                          (df['kg_has_Y2R3'] == 1) &
                                          (other_nf_sum > 0)).astype(float)

            cat_vars = ['nf_cat_pmds_only', 'nf_cat_pmds_kg', 'nf_cat_pmds_kg_plus']
            print(f"\n  Categorical NF bundles:")
            for cv in cat_vars:
                print(f"    {cv}: {df[cv].sum():.0f}")

            try:
                res_cat = run_ancova(df, dep_var, cat_vars, bl_var, controls,
                                     fe_var='district', cluster_var='mandal')
                for v in cat_vars:
                    c, s, p = extract_treat_coef(res_cat, v)
                    rows.append({
                        'Specification': 'Bundle Categories',
                        'Variable': v.replace('nf_cat_', ''),
                        'Coef': f'{c:.4f}{_stars(p)}' if not np.isnan(c) else '',
                        'SE': f'({s:.4f})' if not np.isnan(s) else '',
                        'p-value': f'{p:.4f}' if not np.isnan(p) else '',
                        'N': int(res_cat.nobs),
                        'R2': f'{res_cat.rsquared:.4f}',
                        'NF Practices': ', '.join(existing_nf_cols),
                    })
            except Exception as e:
                print(f"  ERROR (categorical bundles): {e}")
    else:
        print("  WARNING: No NF practice columns found. Skipping bundle analysis.")

    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ===================================================================
# FIGURES
# ===================================================================

def plot_cohort_comparison(cohort_coefs, save_path):
    """Coefficient plot: new vs continuing vs dropper across outcomes."""
    print(f"\n  Plotting cohort comparison...")

    if not cohort_coefs:
        print("  No cohort coefficients to plot.")
        return

    # Organize by outcome and cohort
    outcomes_order = list(OUTCOME_LABELS.values())
    cohort_names = ['new_adopter', 'continuing', 'dropper']
    cohort_colors = {'new_adopter': '#2166ac', 'continuing': '#b2182b', 'dropper': '#999999'}

    fig, ax = plt.subplots(figsize=(12, 8))
    bar_height = 0.25
    y_positions = {}

    for i, outcome in enumerate(outcomes_order):
        y_positions[outcome] = i * 1.2

    for j, cohort in enumerate(cohort_names):
        y_vals, x_vals, x_errs, colors = [], [], [], []
        for outcome in outcomes_order:
            key = f"{outcome}: {cohort}"
            if key in cohort_coefs:
                c, s, p = cohort_coefs[key]
                if not np.isnan(c):
                    y_vals.append(y_positions[outcome] + (j - 1) * bar_height)
                    x_vals.append(c)
                    x_errs.append(1.96 * s)
                    colors.append(cohort_colors[cohort])

        if y_vals:
            ax.barh(y_vals, x_vals, xerr=x_errs, height=bar_height,
                    color=cohort_colors[cohort], edgecolor='white',
                    capsize=2, label=cohort.replace('_', ' ').title(),
                    error_kw={'lw': 1})

    ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_yticks([y_positions[o] for o in outcomes_order])
    ax.set_yticklabels(outcomes_order)
    ax.set_xlabel('Coefficient estimate (95% CI)')
    ax.set_title('Cohort Heterogeneity: New Adopter vs Continuing vs Dropper')
    ax.legend(loc='lower right')
    sns.despine(left=True, bottom=True)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved figure -> {save_path}")
    plt.close(fig)


def plot_heterogeneity_interactions(interaction_coefs, save_path):
    """Coefficient plot: interaction terms."""
    print(f"\n  Plotting interaction coefficients...")

    if not interaction_coefs:
        print("  No interaction coefficients to plot.")
        return

    coefficient_plot(interaction_coefs,
                     title='Heterogeneity: Interaction Coefficients (HDDS)',
                     figsize=(10, 6), save_path=save_path)


# ===================================================================
# SAVE TO EXCEL
# ===================================================================

def save_all_tables(cohort_df, usetype_df, interact_df, subgroup_land_df,
                    subgroup_gender_df, nf_bundle_df, save_path):
    """Save all heterogeneity tables to a single Excel workbook."""
    print(f"\n  Saving tables to {save_path}...")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    try:
        import openpyxl
        from openpyxl.styles import Font, Alignment, Border, Side
        from openpyxl.utils import get_column_letter

        wb = openpyxl.Workbook()

        def _write_sheet(ws, df, title):
            bold = Font(bold=True)
            thin_border = Border(bottom=Side(style='thin'))
            ws.cell(row=1, column=1, value=title).font = Font(bold=True, size=13)
            start_row = 3
            for j, col in enumerate(df.columns, start=1):
                cell = ws.cell(row=start_row, column=j, value=col)
                cell.font = bold
                cell.border = thin_border
                cell.alignment = Alignment(horizontal='center')
            for i, (_, row) in enumerate(df.iterrows(), start=start_row + 1):
                for j, val in enumerate(row, start=1):
                    cell = ws.cell(row=i, column=j, value=val)
                    if j > 1:
                        cell.alignment = Alignment(horizontal='center')
            for j in range(1, len(df.columns) + 1):
                col_letter = get_column_letter(j)
                max_len = max(
                    len(str(ws.cell(row=r, column=j).value or ''))
                    for r in range(start_row, start_row + len(df) + 1)
                )
                ws.column_dimensions[col_letter].width = min(max_len + 4, 45)

        # Sheet 1: Cohort
        ws_cohort = wb.active
        ws_cohort.title = 'Cohort'
        _write_sheet(ws_cohort, cohort_df, 'Table 8a: Cohort Heterogeneity')

        # Sheet 2: UseType
        ws_use = wb.create_sheet('UseType')
        _write_sheet(ws_use, usetype_df, 'Table 8b: Use-Type Channels (Diet Outcomes)')

        # Sheet 3: Interactions
        ws_int = wb.create_sheet('Interactions')
        _write_sheet(ws_int, interact_df, 'Table 8c: Interaction Regressions (HDDS)')

        # Sheet 4: Subgroups
        ws_sub = wb.create_sheet('Subgroups')
        # Combine land + gender subgroups
        combined_sub = pd.concat([
            subgroup_land_df.assign(Analysis='Land Size'),
            subgroup_gender_df.assign(Analysis='Gender'),
        ], ignore_index=True)
        if not nf_bundle_df.empty:
            # Add NF bundles as separate section
            nf_bundle_renamed = nf_bundle_df.copy()
            nf_bundle_renamed['Analysis'] = 'NF Bundles'
            # Harmonize columns
            for col in combined_sub.columns:
                if col not in nf_bundle_renamed.columns:
                    nf_bundle_renamed[col] = ''
            for col in nf_bundle_renamed.columns:
                if col not in combined_sub.columns:
                    combined_sub[col] = ''
            combined_sub = pd.concat([combined_sub, nf_bundle_renamed], ignore_index=True)
        _write_sheet(ws_sub, combined_sub, 'Table 8d: Subgroup Analyses')

        wb.save(save_path)
        print(f"  Saved -> {save_path}")

    except ImportError:
        # Fallback: save each sheet as separate CSV or use basic Excel
        with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
            cohort_df.to_excel(writer, sheet_name='Cohort', index=False)
            usetype_df.to_excel(writer, sheet_name='UseType', index=False)
            interact_df.to_excel(writer, sheet_name='Interactions', index=False)
            combined = pd.concat([
                subgroup_land_df.assign(Analysis='Land Size'),
                subgroup_gender_df.assign(Analysis='Gender'),
            ], ignore_index=True)
            combined.to_excel(writer, sheet_name='Subgroups', index=False)
        print(f"  Saved (basic format) -> {save_path}")


# ===================================================================
# MAIN
# ===================================================================

def main():
    print("=" * 60)
    print("HETEROGENEITY ANALYSIS")
    print("=" * 60)

    # Load data
    data_path = os.path.join(OUTPUT_DIR, 'reg_analysis_data.pkl')
    df = pd.read_pickle(data_path)
    print(f"\nLoaded data: {df.shape[0]} rows, {df.shape[1]} columns")

    controls = get_controls()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Verify key variables exist
    required_vars = ['pmds_Y2R3', 'is_new_adopter', 'is_continuing', 'is_dropper',
                     'hh_head_male', 'net_sown_area', 'nf_duration', 'edu_hh_head_ord',
                     'district', 'mandal']
    missing = [v for v in required_vars if v not in df.columns]
    if missing:
        print(f"\nWARNING: Missing variables: {missing}")
        print(f"Available columns ({len(df.columns)}): {sorted(df.columns.tolist())[:50]}")

    # ---- Section 1: Cohort Heterogeneity ----
    cohort_df, cohort_coefs = run_cohort_heterogeneity(df, controls)

    # ---- Section 2: Use-Type Channels ----
    usetype_df = run_use_type_channels(df, controls)

    # ---- Section 3: Interaction Regressions ----
    interact_df, interaction_coefs = run_interactions(df, controls)

    # ---- Section 4: Land Size Subgroups ----
    subgroup_land_df = run_land_subgroups(df, controls)

    # ---- Section 5: Gender Subgroups ----
    subgroup_gender_df = run_gender_subgroups(df, controls)

    # ---- Section 6: NF Practice Bundles ----
    nf_bundle_df = run_nf_bundles(df, controls)

    # ---- Save Tables ----
    table_path = os.path.join(OUTPUT_DIR, 'Table_8_Heterogeneity.xlsx')
    save_all_tables(cohort_df, usetype_df, interact_df,
                    subgroup_land_df, subgroup_gender_df, nf_bundle_df,
                    table_path)

    # ---- Figures ----
    plot_cohort_comparison(
        cohort_coefs,
        os.path.join(FIGURES_DIR, 'coefplot_cohort_comparison.png')
    )
    plot_heterogeneity_interactions(
        interaction_coefs,
        os.path.join(FIGURES_DIR, 'coefplot_heterogeneity.png')
    )

    print("\n" + "=" * 60)
    print("HETEROGENEITY ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
