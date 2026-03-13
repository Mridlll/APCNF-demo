"""
reg_10_ipm_exploration.py -- Exploratory IPM & Irrigation Analysis.

This script explores whether pest management practices and irrigation mediate
the PMDS effect on chemical input reduction.  The hypothesis is that PMDS
farmers adopt more IPM practices (kashayam, border crops, trap crops, pheromone
traps, sticky traps), and that these practices — along with irrigation status —
partially explain the observed reduction in chemical pesticide/herbicide/
fertilizer expenditure.

Sections:
  1. Data loading (from reg_analysis_data.pkl)
  2. IPM dummy construction (1 if farmer uses ANY of 5 practices)
  2b. Irrigation dummy construction (w0 Yes/No -> 0/1)
  3. Descriptive statistics: adoption rates, cross-tab with PMDS, chi-square
  3b. Irrigation descriptive statistics
  3c. Cross-tab: IPM x Irrigation x PMDS
  4. Mechanism test: chemical input regressions with and without IPM control
  5. Irrigation mediation regressions (base, +IPM, +irrigation, +both)
  6. Output: console summary + Table_10_IPM_Exploration.xlsx

Run:  python regression/reg_10_ipm_exploration.py   (from project root)
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from scipy import stats as sp_stats
from reg_utils import (
    run_ancova, get_controls, save_table_to_excel, _stars,
    OUTPUT_DIR, FIGURES_DIR,
)

try:
    import openpyxl
    from openpyxl.styles import Font, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TREAT_VAR = 'pmds_Y2R3'

# IPM practice columns to look for (Y2R3 round).
# We try multiple naming variants because some have '_0' and some don't.
IPM_PRACTICE_CANDIDATES = {
    'Kashayam':       ['nf_kash_0_Y2R3', 'nf_kash_Y2R3'],
    'Border crops':   ['nf_bordercrop_0_Y2R3', 'nf_bordercrop_Y2R3'],
    'Trap crops':     ['nf_trapcrop_0_Y2R3', 'nf_trapcrop_Y2R3'],
    'Pheromone traps':['nf_phero_0_Y2R3', 'nf_phero_Y2R3'],
    'Sticky traps':   ['nf_sticky_0_Y2R3', 'nf_sticky_Y2R3'],
}

# Irrigation variable (w0 = "Did you irrigate your fields recently?")
# Raw data has Yes/No strings; we encode to binary 0/1.
IRRIGATION_COL = 'w0_Y2R3'

# Chemical input outcomes for the mechanism test.
# (dep_var_stem, label, var_type) -- same naming as INPUT_OUTCOMES in reg_utils
CHEMICAL_SPECS = {
    'D5':  ('pesticide_cost',  'Pesticide Cost (Rs)',      'ihs'),
    'D6':  ('herbicide_cost',  'Herbicide Cost (Rs)',      'ihs'),
    'D6a': ('chemical_cost',   'Chemical Cost (aggregate)', 'ihs'),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_dep_var(stem, round_suffix, var_type, df):
    """Construct the dependent variable column name based on variable type."""
    if var_type == 'ihs':
        return f'{stem}_{round_suffix}_ihs'
    elif var_type == 'level':
        return f'{stem}_{round_suffix}'
    return None


def get_baseline_var(stem, var_type, df):
    """Construct the baseline (Y1R3) variable column name."""
    return get_dep_var(stem, 'Y1R3', var_type, df)


def extract_treat_coef(res, treat_var):
    """Extract (coef, se, pval) for a treatment variable from results."""
    if treat_var in res.params.index:
        return (res.params[treat_var], res.bse[treat_var], res.pvalues[treat_var])
    return (np.nan, np.nan, np.nan)


def resolve_ipm_columns(df):
    """Find which IPM practice columns actually exist in the data.

    Returns
    -------
    found : dict
        {practice_label: column_name} for practices found in df.
    missing : list
        Practice labels that could not be resolved.
    """
    found = {}
    missing = []
    for label, candidates in IPM_PRACTICE_CANDIDATES.items():
        matched = False
        for col in candidates:
            if col in df.columns:
                found[label] = col
                matched = True
                break
        if not matched:
            missing.append(label)
    return found, missing


def encode_irrigation(df):
    """Encode w0 irrigation columns from Yes/No strings to binary 0/1.

    Follows the same pattern used for bovine_bin and other Yes/No variables
    in reg_00_data_prep.py: .map({'Yes': 1, 'No': 0}).

    Creates irrigation_dummy (from w0_Y2R3) and irrigation_bl (from w0_Y1R3)
    for use as controls / baseline.
    """
    irr_cols_map = {
        'w0_Y1R3': 'irrigation_bl',
        'w0_Y2R2': 'irrigation_Y2R2',
        'w0_Y2R3': 'irrigation_dummy',
    }
    encoded = {}
    for raw_col, new_col in irr_cols_map.items():
        if raw_col in df.columns:
            df[new_col] = df[raw_col].map({'Yes': 1, 'No': 0})
            n_valid = df[new_col].notna().sum()
            n_yes = int((df[new_col] == 1).sum())
            print(f"    {raw_col} -> {new_col}: {n_valid} valid, {n_yes} irrigators")
            encoded[raw_col] = new_col
        else:
            print(f"    {raw_col}: NOT FOUND in data")
    return encoded


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("IPM & IRRIGATION EXPLORATION — reg_10")
    print("=" * 70)

    # ==================================================================
    # 1. LOAD DATA
    # ==================================================================
    data_path = os.path.join(OUTPUT_DIR, 'reg_analysis_data.pkl')
    df = pd.read_pickle(data_path)
    print(f"\nLoaded data: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Treatment: {TREAT_VAR} — "
          f"treated={int((df[TREAT_VAR]==1).sum())}, "
          f"control={int((df[TREAT_VAR]==0).sum())}")

    controls = get_controls()

    # ==================================================================
    # 2. CONSTRUCT IPM DUMMY
    # ==================================================================
    print("\n" + "=" * 70)
    print("SECTION 2: IPM Dummy Construction")
    print("=" * 70)

    found_cols, missing_cols = resolve_ipm_columns(df)

    print(f"\n  IPM practice columns found ({len(found_cols)}/{len(IPM_PRACTICE_CANDIDATES)}):")
    for label, col in found_cols.items():
        n_yes = int((df[col] == 1).sum())
        print(f"    {label:<20s} -> {col:<30s}  (n={n_yes} adopters)")

    if missing_cols:
        print(f"\n  NOT FOUND ({len(missing_cols)}):")
        for label in missing_cols:
            tried = IPM_PRACTICE_CANDIDATES[label]
            print(f"    {label:<20s} — tried: {tried}")

    if not found_cols:
        print("\n  ERROR: No IPM practice columns found. Cannot proceed.")
        return

    # Build the composite IPM dummy (1 if ANY practice adopted)
    ipm_cols = list(found_cols.values())
    df['ipm_dummy'] = (df[ipm_cols].fillna(0).sum(axis=1) > 0).astype(int)

    # Also create individual practice dummies (already binary, but ensure clean 0/1)
    for label, col in found_cols.items():
        clean_name = f'ipm_{label.lower().replace(" ", "_")}'
        df[clean_name] = df[col].fillna(0).astype(int)

    print(f"\n  Composite ipm_dummy: {int(df['ipm_dummy'].sum())} farmers use "
          f"at least one IPM practice ({df['ipm_dummy'].mean()*100:.1f}%)")

    # ==================================================================
    # 2b. CONSTRUCT IRRIGATION DUMMY
    # ==================================================================
    print("\n" + "=" * 70)
    print("SECTION 2b: Irrigation Dummy Construction")
    print("=" * 70)
    print("  w0 = 'Did you irrigate your fields recently?' (Yes/No -> 0/1)")
    print()

    irr_encoded = encode_irrigation(df)

    if 'irrigation_dummy' not in df.columns:
        print("\n  ERROR: Could not encode irrigation variable. Cannot proceed.")
        return

    n_irr = int(df['irrigation_dummy'].sum())
    n_irr_valid = int(df['irrigation_dummy'].notna().sum())
    pct_irr = n_irr / n_irr_valid * 100 if n_irr_valid > 0 else 0
    print(f"\n  irrigation_dummy (Y2R3): {n_irr} irrigators out of "
          f"{n_irr_valid} valid ({pct_irr:.1f}%)")

    # ==================================================================
    # 3. DESCRIPTIVE STATISTICS — IPM
    # ==================================================================
    print("\n" + "=" * 70)
    print("SECTION 3: Descriptive Statistics — IPM")
    print("=" * 70)

    N = len(df)
    n_ipm = int(df['ipm_dummy'].sum())
    pct_ipm = n_ipm / N * 100

    print(f"\n  Total sample:            {N}")
    print(f"  Any IPM practice:        {n_ipm}  ({pct_ipm:.1f}%)")
    print(f"  No IPM practice:         {N - n_ipm}  ({100 - pct_ipm:.1f}%)")

    # --- Individual practice breakdown ---
    print(f"\n  {'Practice':<20s}  {'Count':>6s}  {'%':>7s}")
    print("  " + "-" * 37)

    practice_desc_rows = []
    for label, col in found_cols.items():
        n_adopt = int((df[col].fillna(0) == 1).sum())
        pct_adopt = n_adopt / N * 100
        print(f"  {label:<20s}  {n_adopt:>6d}  {pct_adopt:>6.1f}%")
        practice_desc_rows.append({
            'Practice': label,
            'Column': col,
            'N adopters': n_adopt,
            '% of sample': round(pct_adopt, 1),
        })

    # Any IPM summary row
    practice_desc_rows.append({
        'Practice': 'Any IPM (composite)',
        'Column': 'ipm_dummy',
        'N adopters': n_ipm,
        '% of sample': round(pct_ipm, 1),
    })

    # --- Cross-tab: IPM x PMDS ---
    print(f"\n  --- IPM Adoption by PMDS Treatment Status ---")

    ct = pd.crosstab(df[TREAT_VAR], df['ipm_dummy'], margins=True)
    ct.index = ct.index.map(lambda x: {0: 'Control', 1: 'PMDS', 'All': 'All'}.get(x, x))
    ct.columns = ct.columns.map(lambda x: {0: 'No IPM', 1: 'IPM', 'All': 'Total'}.get(x, x))
    print(f"\n{ct.to_string()}")

    # IPM rate by treatment group
    pmds_mask = df[TREAT_VAR] == 1
    ctrl_mask = df[TREAT_VAR] == 0

    ipm_rate_pmds = df.loc[pmds_mask, 'ipm_dummy'].mean() * 100
    ipm_rate_ctrl = df.loc[ctrl_mask, 'ipm_dummy'].mean() * 100
    n_pmds = int(pmds_mask.sum())
    n_ctrl = int(ctrl_mask.sum())

    print(f"\n  IPM rate among PMDS farmers:    {ipm_rate_pmds:.1f}%  (N={n_pmds})")
    print(f"  IPM rate among control farmers: {ipm_rate_ctrl:.1f}%  (N={n_ctrl})")
    print(f"  Difference:                     {ipm_rate_pmds - ipm_rate_ctrl:+.1f} pp")

    # Chi-square test
    contingency = pd.crosstab(df[TREAT_VAR], df['ipm_dummy'])
    chi2, chi2_p, dof, expected = sp_stats.chi2_contingency(contingency)
    print(f"\n  Chi-square test: chi2={chi2:.3f}, df={dof}, p={chi2_p:.4f}{_stars(chi2_p)}")

    # Build descriptive rows for Excel (by treatment status)
    desc_by_treat_rows = []
    for label, col in found_cols.items():
        rate_pmds = df.loc[pmds_mask, col].fillna(0).mean() * 100
        rate_ctrl = df.loc[ctrl_mask, col].fillna(0).mean() * 100
        desc_by_treat_rows.append({
            'Practice': label,
            'PMDS rate (%)': round(rate_pmds, 1),
            'Control rate (%)': round(rate_ctrl, 1),
            'Difference (pp)': round(rate_pmds - rate_ctrl, 1),
        })
    # Add composite row
    desc_by_treat_rows.append({
        'Practice': 'Any IPM (composite)',
        'PMDS rate (%)': round(ipm_rate_pmds, 1),
        'Control rate (%)': round(ipm_rate_ctrl, 1),
        'Difference (pp)': round(ipm_rate_pmds - ipm_rate_ctrl, 1),
    })
    desc_by_treat_rows.append({
        'Practice': '',
        'PMDS rate (%)': '',
        'Control rate (%)': '',
        'Difference (pp)': '',
    })
    desc_by_treat_rows.append({
        'Practice': f'Chi-square: {chi2:.3f}, p={chi2_p:.4f}',
        'PMDS rate (%)': f'N PMDS={n_pmds}',
        'Control rate (%)': f'N Control={n_ctrl}',
        'Difference (pp)': f'Total={N}',
    })

    desc_df = pd.DataFrame(desc_by_treat_rows)

    # ==================================================================
    # 3b. DESCRIPTIVE STATISTICS — IRRIGATION
    # ==================================================================
    print("\n" + "=" * 70)
    print("SECTION 3b: Descriptive Statistics — Irrigation")
    print("=" * 70)

    # Overall irrigation rate
    irr_valid = df['irrigation_dummy'].dropna()
    N_irr = len(irr_valid)
    n_irr = int(irr_valid.sum())
    pct_irr = n_irr / N_irr * 100

    print(f"\n  Total with irrigation data:  {N_irr}")
    print(f"  Irrigators:                  {n_irr}  ({pct_irr:.1f}%)")
    print(f"  Non-irrigators:              {N_irr - n_irr}  ({100 - pct_irr:.1f}%)")

    # Irrigation by PMDS status
    irr_rate_pmds = df.loc[pmds_mask, 'irrigation_dummy'].mean() * 100
    irr_rate_ctrl = df.loc[ctrl_mask, 'irrigation_dummy'].mean() * 100
    n_irr_pmds = int(df.loc[pmds_mask, 'irrigation_dummy'].sum())
    n_irr_ctrl = int(df.loc[ctrl_mask, 'irrigation_dummy'].sum())

    print(f"\n  --- Irrigation by PMDS Treatment Status ---")
    print(f"  Irrigation rate among PMDS farmers:    {irr_rate_pmds:.1f}%  "
          f"({n_irr_pmds}/{int(df.loc[pmds_mask, 'irrigation_dummy'].notna().sum())})")
    print(f"  Irrigation rate among control farmers:  {irr_rate_ctrl:.1f}%  "
          f"({n_irr_ctrl}/{int(df.loc[ctrl_mask, 'irrigation_dummy'].notna().sum())})")
    print(f"  Difference:                             {irr_rate_pmds - irr_rate_ctrl:+.1f} pp")

    # Cross-tab: Irrigation x PMDS
    ct_irr = pd.crosstab(df[TREAT_VAR], df['irrigation_dummy'], margins=True)
    ct_irr.index = ct_irr.index.map(lambda x: {0: 'Control', 1: 'PMDS', 'All': 'All'}.get(x, x))
    ct_irr.columns = ct_irr.columns.map(lambda x: {0: 'No Irrigation', 1: 'Irrigated', 'All': 'Total'}.get(x, x))
    print(f"\n{ct_irr.to_string()}")

    # Chi-square test for irrigation x PMDS
    contingency_irr = pd.crosstab(df[TREAT_VAR], df['irrigation_dummy']).dropna()
    chi2_irr, chi2_irr_p, dof_irr, _ = sp_stats.chi2_contingency(contingency_irr)
    print(f"\n  Chi-square test: chi2={chi2_irr:.3f}, df={dof_irr}, "
          f"p={chi2_irr_p:.4f}{_stars(chi2_irr_p)}")

    # Build irrigation descriptive rows for Excel
    irr_desc_rows = [
        {
            'Variable': 'Irrigation (Y2R3)',
            'Overall rate (%)': round(pct_irr, 1),
            'PMDS rate (%)': round(irr_rate_pmds, 1),
            'Control rate (%)': round(irr_rate_ctrl, 1),
            'Difference (pp)': round(irr_rate_pmds - irr_rate_ctrl, 1),
            'N valid': N_irr,
        },
        {
            'Variable': '',
            'Overall rate (%)': '',
            'PMDS rate (%)': '',
            'Control rate (%)': '',
            'Difference (pp)': '',
            'N valid': '',
        },
        {
            'Variable': f'Chi-square: {chi2_irr:.3f}, p={chi2_irr_p:.4f}',
            'Overall rate (%)': '',
            'PMDS rate (%)': f'N PMDS={n_pmds}',
            'Control rate (%)': f'N Control={n_ctrl}',
            'Difference (pp)': '',
            'N valid': f'Total={N_irr}',
        },
    ]

    # Baseline irrigation (Y1R3) if available
    if 'irrigation_bl' in df.columns:
        bl_irr_rate = df['irrigation_bl'].mean() * 100
        bl_irr_pmds = df.loc[pmds_mask, 'irrigation_bl'].mean() * 100
        bl_irr_ctrl = df.loc[ctrl_mask, 'irrigation_bl'].mean() * 100
        n_bl_valid = int(df['irrigation_bl'].notna().sum())
        print(f"\n  Baseline irrigation (Y1R3): {bl_irr_rate:.1f}% overall "
              f"(PMDS={bl_irr_pmds:.1f}%, Control={bl_irr_ctrl:.1f}%)")
        irr_desc_rows.insert(1, {
            'Variable': 'Irrigation (Y1R3, baseline)',
            'Overall rate (%)': round(bl_irr_rate, 1),
            'PMDS rate (%)': round(bl_irr_pmds, 1),
            'Control rate (%)': round(bl_irr_ctrl, 1),
            'Difference (pp)': round(bl_irr_pmds - bl_irr_ctrl, 1),
            'N valid': n_bl_valid,
        })

    irr_desc_df = pd.DataFrame(irr_desc_rows)

    # ==================================================================
    # 3c. CROSS-TAB: IPM x Irrigation x PMDS
    # ==================================================================
    print("\n" + "=" * 70)
    print("SECTION 3c: Cross-tab — IPM x Irrigation x PMDS")
    print("=" * 70)

    # Create combined groups
    df['ipm_irr_group'] = (
        df['ipm_dummy'].astype(str) + '_' +
        df['irrigation_dummy'].astype(str)
    )

    group_labels = {
        '0_0.0': 'No IPM, No Irrigation',
        '0_1.0': 'No IPM, Irrigated',
        '1_0.0': 'IPM, No Irrigation',
        '1_1.0': 'IPM, Irrigated',
    }

    print(f"\n  --- Distribution of IPM x Irrigation groups ---")
    for group_key, group_label in group_labels.items():
        mask = df['ipm_irr_group'] == group_key
        n_g = int(mask.sum())
        n_g_pmds = int((mask & pmds_mask).sum())
        n_g_ctrl = int((mask & ctrl_mask).sum())
        pct_g = n_g / N * 100
        print(f"    {group_label:<30s}: N={n_g:>4d} ({pct_g:5.1f}%)  "
              f"[PMDS={n_g_pmds}, Control={n_g_ctrl}]")

    # Full cross-tab
    ct_3way = pd.crosstab(
        [df[TREAT_VAR].map({0: 'Control', 1: 'PMDS'})],
        [df['ipm_dummy'].map({0: 'No IPM', 1: 'IPM'}),
         df['irrigation_dummy'].map({0.0: 'No Irr', 1.0: 'Irrigated'})],
        margins=True,
    )
    print(f"\n{ct_3way.to_string()}")

    # Build cross-tab rows for Excel
    crosstab_rows = []
    for group_key, group_label in group_labels.items():
        mask = df['ipm_irr_group'] == group_key
        n_g = int(mask.sum())
        n_g_pmds = int((mask & pmds_mask).sum())
        n_g_ctrl = int((mask & ctrl_mask).sum())
        pct_pmds = n_g_pmds / n_pmds * 100 if n_pmds > 0 else 0
        pct_ctrl = n_g_ctrl / n_ctrl * 100 if n_ctrl > 0 else 0
        crosstab_rows.append({
            'Group': group_label,
            'N Total': n_g,
            '% of Total': round(n_g / N * 100, 1),
            'N PMDS': n_g_pmds,
            '% of PMDS': round(pct_pmds, 1),
            'N Control': n_g_ctrl,
            '% of Control': round(pct_ctrl, 1),
        })
    crosstab_df = pd.DataFrame(crosstab_rows)

    # ==================================================================
    # 4. MECHANISM TEST: Chemical inputs with/without IPM control
    # ==================================================================
    print("\n" + "=" * 70)
    print("SECTION 4: Mechanism Test — Chemical Input Regressions (IPM only)")
    print("=" * 70)
    print("  Comparing PMDS coefficient with and without IPM control")

    regression_rows = []

    for spec_id, (stem, label, var_type) in CHEMICAL_SPECS.items():
        dep_col = get_dep_var(stem, 'Y2R3', var_type, df)
        bl_col = get_baseline_var(stem, var_type, df)

        if dep_col is None or dep_col not in df.columns:
            print(f"\n  {spec_id} ({label}): SKIPPED — '{dep_col}' not found")
            continue
        if bl_col is not None and bl_col not in df.columns:
            print(f"\n  {spec_id} ({label}): WARNING — baseline '{bl_col}' not found")
            bl_col = None

        print(f"\n  --- {spec_id}: {label} ---")
        print(f"      dep={dep_col}, baseline={bl_col}")

        # Model 1: Without IPM control
        print(f"\n    Model 1 (without IPM):")
        try:
            res_no_ipm = run_ancova(df, dep_col, TREAT_VAR, bl_col, controls)
            c1, s1, p1 = extract_treat_coef(res_no_ipm, TREAT_VAR)
            n1 = int(res_no_ipm.nobs)
            r2_1 = res_no_ipm.rsquared
        except Exception as e:
            print(f"      ERROR: {e}")
            continue

        # Model 2: With IPM control
        print(f"    Model 2 (with IPM):")
        try:
            res_with_ipm = run_ancova(df, dep_col, TREAT_VAR, bl_col, controls,
                                       add_vars=['ipm_dummy'])
            c2, s2, p2 = extract_treat_coef(res_with_ipm, TREAT_VAR)
            n2 = int(res_with_ipm.nobs)
            r2_2 = res_with_ipm.rsquared

            # IPM coefficient
            c_ipm, s_ipm, p_ipm = extract_treat_coef(res_with_ipm, 'ipm_dummy')
        except Exception as e:
            print(f"      ERROR: {e}")
            continue

        # Print comparison
        print(f"\n    Comparison:")
        print(f"      PMDS coef (no IPM):   {c1:9.4f}  SE={s1:.4f}  p={p1:.4f}{_stars(p1)}")
        print(f"      PMDS coef (with IPM): {c2:9.4f}  SE={s2:.4f}  p={p2:.4f}{_stars(p2)}")
        print(f"      IPM coef:             {c_ipm:9.4f}  SE={s_ipm:.4f}  p={p_ipm:.4f}{_stars(p_ipm)}")

        if abs(c1) > 1e-8:
            attenuation = (1 - abs(c2) / abs(c1)) * 100
            direction = "attenuates" if abs(c2) < abs(c1) else "strengthens"
            print(f"      -> PMDS effect {direction} by {abs(attenuation):.1f}% "
                  f"when controlling for IPM")
        else:
            attenuation = np.nan

        # Store for Excel
        regression_rows.append({
            'Spec': spec_id,
            'Outcome': label,
            'Model': 'Without IPM',
            'PMDS coef': f'{c1:.4f}{_stars(p1)}',
            'PMDS SE': f'({s1:.4f})',
            'PMDS p': f'{p1:.4f}',
            'IPM coef': '',
            'IPM SE': '',
            'IPM p': '',
            'N': n1,
            'R2': f'{r2_1:.4f}',
        })
        regression_rows.append({
            'Spec': spec_id,
            'Outcome': label,
            'Model': 'With IPM',
            'PMDS coef': f'{c2:.4f}{_stars(p2)}',
            'PMDS SE': f'({s2:.4f})',
            'PMDS p': f'{p2:.4f}',
            'IPM coef': f'{c_ipm:.4f}{_stars(p_ipm)}',
            'IPM SE': f'({s_ipm:.4f})',
            'IPM p': f'{p_ipm:.4f}',
            'N': n2,
            'R2': f'{r2_2:.4f}',
        })
        regression_rows.append({
            'Spec': '',
            'Outcome': '',
            'Model': '',
            'PMDS coef': '',
            'PMDS SE': '',
            'PMDS p': '',
            'IPM coef': '',
            'IPM SE': '',
            'IPM p': '',
            'N': '',
            'R2': '',
        })

    reg_df = pd.DataFrame(regression_rows) if regression_rows else pd.DataFrame()

    # ==================================================================
    # 5. IRRIGATION MEDIATION REGRESSIONS
    # ==================================================================
    print("\n" + "=" * 70)
    print("SECTION 5: Irrigation Mediation — Chemical Input Regressions")
    print("=" * 70)
    print("  4-model comparison: Base, +IPM, +Irrigation, +Both")

    irr_regression_rows = []

    for spec_id, (stem, label, var_type) in CHEMICAL_SPECS.items():
        dep_col = get_dep_var(stem, 'Y2R3', var_type, df)
        bl_col = get_baseline_var(stem, var_type, df)

        if dep_col is None or dep_col not in df.columns:
            print(f"\n  {spec_id} ({label}): SKIPPED — '{dep_col}' not found")
            continue
        if bl_col is not None and bl_col not in df.columns:
            bl_col = None

        print(f"\n  --- {spec_id}: {label} ---")
        print(f"      dep={dep_col}, baseline={bl_col}")

        models = {}

        # Model A: Base (PMDS only with standard controls)
        print(f"\n    Model A (Base — PMDS only):")
        try:
            res_a = run_ancova(df, dep_col, TREAT_VAR, bl_col, controls)
            ca, sa, pa = extract_treat_coef(res_a, TREAT_VAR)
            models['A'] = {
                'res': res_a, 'pmds_coef': ca, 'pmds_se': sa, 'pmds_p': pa,
                'n': int(res_a.nobs), 'r2': res_a.rsquared,
            }
        except Exception as e:
            print(f"      ERROR: {e}")
            continue

        # Model B: + IPM dummy
        print(f"    Model B (+ IPM):")
        try:
            res_b = run_ancova(df, dep_col, TREAT_VAR, bl_col, controls,
                               add_vars=['ipm_dummy'])
            cb, sb, pb = extract_treat_coef(res_b, TREAT_VAR)
            c_ipm_b, s_ipm_b, p_ipm_b = extract_treat_coef(res_b, 'ipm_dummy')
            models['B'] = {
                'res': res_b, 'pmds_coef': cb, 'pmds_se': sb, 'pmds_p': pb,
                'ipm_coef': c_ipm_b, 'ipm_se': s_ipm_b, 'ipm_p': p_ipm_b,
                'n': int(res_b.nobs), 'r2': res_b.rsquared,
            }
        except Exception as e:
            print(f"      ERROR: {e}")
            models['B'] = None

        # Model C: + Irrigation dummy
        print(f"    Model C (+ Irrigation):")
        try:
            res_c = run_ancova(df, dep_col, TREAT_VAR, bl_col, controls,
                               add_vars=['irrigation_dummy'])
            cc, sc, pc = extract_treat_coef(res_c, TREAT_VAR)
            c_irr_c, s_irr_c, p_irr_c = extract_treat_coef(res_c, 'irrigation_dummy')
            models['C'] = {
                'res': res_c, 'pmds_coef': cc, 'pmds_se': sc, 'pmds_p': pc,
                'irr_coef': c_irr_c, 'irr_se': s_irr_c, 'irr_p': p_irr_c,
                'n': int(res_c.nobs), 'r2': res_c.rsquared,
            }
        except Exception as e:
            print(f"      ERROR: {e}")
            models['C'] = None

        # Model D: + Both IPM and Irrigation
        print(f"    Model D (+ IPM + Irrigation):")
        try:
            res_d = run_ancova(df, dep_col, TREAT_VAR, bl_col, controls,
                               add_vars=['ipm_dummy', 'irrigation_dummy'])
            cd, sd, pd_ = extract_treat_coef(res_d, TREAT_VAR)
            c_ipm_d, s_ipm_d, p_ipm_d = extract_treat_coef(res_d, 'ipm_dummy')
            c_irr_d, s_irr_d, p_irr_d = extract_treat_coef(res_d, 'irrigation_dummy')
            models['D'] = {
                'res': res_d, 'pmds_coef': cd, 'pmds_se': sd, 'pmds_p': pd_,
                'ipm_coef': c_ipm_d, 'ipm_se': s_ipm_d, 'ipm_p': p_ipm_d,
                'irr_coef': c_irr_d, 'irr_se': s_irr_d, 'irr_p': p_irr_d,
                'n': int(res_d.nobs), 'r2': res_d.rsquared,
            }
        except Exception as e:
            print(f"      ERROR: {e}")
            models['D'] = None

        # Print comparison summary
        print(f"\n    === Coefficient Comparison for {spec_id}: {label} ===")
        base_coef = ca
        print(f"      {'Model':<25s}  {'PMDS coef':>12s}  {'Atten %':>9s}  "
              f"{'IPM coef':>12s}  {'Irr coef':>12s}  {'N':>5s}  {'R2':>7s}")
        print(f"      {'-'*90}")

        for model_key, model_label in [('A', 'Base (PMDS only)'),
                                         ('B', '+ IPM'),
                                         ('C', '+ Irrigation'),
                                         ('D', '+ IPM + Irrigation')]:
            m = models.get(model_key)
            if m is None:
                print(f"      {model_label:<25s}  {'FAILED':>12s}")
                continue

            mc = m['pmds_coef']
            mp = m['pmds_p']
            mn = m['n']
            mr2 = m['r2']

            # Attenuation relative to base model
            if abs(base_coef) > 1e-8:
                att = (1 - abs(mc) / abs(base_coef)) * 100
                att_str = f'{att:+.1f}%'
            else:
                att_str = 'n/a'

            ipm_str = ''
            if 'ipm_coef' in m:
                ic = m['ipm_coef']
                ip = m['ipm_p']
                ipm_str = f'{ic:.4f}{_stars(ip)}'

            irr_str = ''
            if 'irr_coef' in m:
                irc = m['irr_coef']
                irp = m['irr_p']
                irr_str = f'{irc:.4f}{_stars(irp)}'

            print(f"      {model_label:<25s}  {mc:>9.4f}{_stars(mp):<3s}  "
                  f"{att_str:>9s}  {ipm_str:>12s}  {irr_str:>12s}  "
                  f"{mn:>5d}  {mr2:>7.4f}")

        # Store for Excel: one row per model
        for model_key, model_label in [('A', 'Base (PMDS only)'),
                                         ('B', '+ IPM'),
                                         ('C', '+ Irrigation'),
                                         ('D', '+ IPM + Irrigation')]:
            m = models.get(model_key)
            if m is None:
                continue

            mc = m['pmds_coef']
            ms = m['pmds_se']
            mp = m['pmds_p']

            if abs(base_coef) > 1e-8:
                att = (1 - abs(mc) / abs(base_coef)) * 100
                att_str = f'{att:+.1f}%'
            else:
                att_str = 'n/a'

            row = {
                'Spec': spec_id,
                'Outcome': label,
                'Model': model_label,
                'PMDS coef': f'{mc:.4f}{_stars(mp)}',
                'PMDS SE': f'({ms:.4f})',
                'PMDS p': f'{mp:.4f}',
                'Attenuation': att_str if model_key != 'A' else '(base)',
                'IPM coef': '',
                'IPM p': '',
                'Irrigation coef': '',
                'Irrigation p': '',
                'N': m['n'],
                'R2': f'{m["r2"]:.4f}',
            }

            if 'ipm_coef' in m:
                row['IPM coef'] = f'{m["ipm_coef"]:.4f}{_stars(m["ipm_p"])}'
                row['IPM p'] = f'{m["ipm_p"]:.4f}'
            if 'irr_coef' in m:
                row['Irrigation coef'] = f'{m["irr_coef"]:.4f}{_stars(m["irr_p"])}'
                row['Irrigation p'] = f'{m["irr_p"]:.4f}'

            irr_regression_rows.append(row)

        # Spacer row between outcomes
        irr_regression_rows.append({k: '' for k in [
            'Spec', 'Outcome', 'Model', 'PMDS coef', 'PMDS SE', 'PMDS p',
            'Attenuation', 'IPM coef', 'IPM p', 'Irrigation coef',
            'Irrigation p', 'N', 'R2',
        ]})

    irr_reg_df = pd.DataFrame(irr_regression_rows) if irr_regression_rows else pd.DataFrame()

    # ==================================================================
    # 6. SAVE TO EXCEL
    # ==================================================================
    print("\n" + "=" * 70)
    print("SECTION 6: Save Results")
    print("=" * 70)

    xlsx_path = os.path.join(OUTPUT_DIR, 'Table_10_IPM_Exploration.xlsx')

    if HAS_OPENPYXL:
        wb = openpyxl.Workbook()
        _write_sheet(wb, 'IPM_Descriptive', desc_df,
                     'IPM Adoption Rates by PMDS Treatment Status', is_first=True)
        if not reg_df.empty:
            _write_sheet(wb, 'IPM_Regression', reg_df,
                         'Chemical Input Regressions: With vs Without IPM Control',
                         is_first=False)
        _write_sheet(wb, 'Irrigation_Descriptive', irr_desc_df,
                     'Irrigation Rates by PMDS Treatment Status',
                     is_first=False)
        _write_sheet(wb, 'IPM_x_Irrigation', crosstab_df,
                     'Cross-tab: IPM x Irrigation x PMDS',
                     is_first=False)
        if not irr_reg_df.empty:
            _write_sheet(wb, 'Irrigation_Mediation', irr_reg_df,
                         'Chemical Input Regressions: IPM & Irrigation Mediation',
                         is_first=False)
        wb.save(xlsx_path)
        print(f"  Saved -> {xlsx_path}")
    else:
        # Fallback: save without formatting
        with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
            desc_df.to_excel(writer, sheet_name='IPM_Descriptive', index=False)
            if not reg_df.empty:
                reg_df.to_excel(writer, sheet_name='IPM_Regression', index=False)
            irr_desc_df.to_excel(writer, sheet_name='Irrigation_Descriptive', index=False)
            crosstab_df.to_excel(writer, sheet_name='IPM_x_Irrigation', index=False)
            if not irr_reg_df.empty:
                irr_reg_df.to_excel(writer, sheet_name='Irrigation_Mediation', index=False)
        print(f"  Saved (unformatted) -> {xlsx_path}")

    print("\n" + "=" * 70)
    print("DONE — IPM & Irrigation Exploration complete.")
    print("=" * 70)


def _write_sheet(wb, sheet_name, data_df, title, is_first=False):
    """Write a DataFrame to an openpyxl sheet with formatting."""
    if is_first:
        ws = wb.active
        ws.title = sheet_name
    else:
        ws = wb.create_sheet(sheet_name)

    bold = Font(bold=True)
    thin_border = Border(bottom=Side(style='thin'))

    # Title
    ws.cell(row=1, column=1, value=title).font = Font(bold=True, size=13)
    row = 3

    # Headers
    for j, col in enumerate(data_df.columns, 1):
        c = ws.cell(row=row, column=j, value=col)
        c.font = bold
        c.border = thin_border
        c.alignment = Alignment(horizontal='center')
    row += 1

    # Data
    for _, data_row in data_df.iterrows():
        for j, val in enumerate(data_row, 1):
            cell = ws.cell(row=row, column=j, value=val)
            if j > 1:
                cell.alignment = Alignment(horizontal='center')
        row += 1

    # Auto-width
    for col_idx in range(1, len(data_df.columns) + 1):
        col_letter = get_column_letter(col_idx)
        max_len = 0
        for r in range(1, ws.max_row + 1):
            val = ws.cell(row=r, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[col_letter].width = min(max_len + 4, 40)


if __name__ == '__main__':
    main()
