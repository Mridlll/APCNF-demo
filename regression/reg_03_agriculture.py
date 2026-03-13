"""
reg_03_agriculture.py -- Agricultural Diversification regressions (Family C).

Specifications:
  C1: Panel LPM for Kitchen Garden adoption (3 rounds)
  C2: Panel for KG crop count rabi (2 rounds: Y1R3, Y2R3)
  C3: Panel LPM for Fruit tree adoption (3 rounds)
  C4: Panel for Fruit count (3 rounds)
  C5: Cross-sectional ANCOVA for Cropping Intensity

Outputs:
  Table 5 -> output/Table_5_Agriculture.xlsx  (sheets: Panel, CrossSection)
  Coefficient plot -> output/figures/coefplot_agriculture.png

Run:  python reg_03_agriculture.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import statsmodels.api as sm
from reg_utils import (
    run_ancova, run_panel_fe, reshape_to_panel, coefficient_plot,
    save_table_to_excel, get_controls, bh_correction, _stars,
    OUTPUT_DIR, FIGURES_DIR, ROUND_MAP, HAS_LINEARMODELS,
)

try:
    import openpyxl
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False


# ============================================================================
# Helpers
# ============================================================================

def run_pooled_ols(df_long, dep_var, treat_var='pmds', cluster_var='mandal',
                   entity_var='HHID', time_var='round'):
    """Pooled OLS with round dummies and mandal-clustered SEs."""
    reg = df_long[[dep_var, treat_var, cluster_var, entity_var, time_var]].dropna().copy()

    y = reg[dep_var]
    X_parts = [reg[[treat_var]]]

    # Time dummies
    time_dummies = pd.get_dummies(reg[time_var], prefix='round', drop_first=True, dtype=float)
    X_parts.append(time_dummies)

    X = pd.concat(X_parts, axis=1)
    X = sm.add_constant(X)

    model = sm.OLS(y, X)
    results = model.fit()

    # Cluster-robust SEs
    if cluster_var in reg.columns:
        groups = reg[cluster_var]
        results = model.fit(cov_type='cluster', cov_kwds={'groups': groups})

    coef = results.params[treat_var]
    se = results.bse[treat_var]
    pv = results.pvalues[treat_var]
    print(f"  Pooled OLS — {dep_var} ~ {treat_var}: coef={coef:9.4f}, "
          f"SE={se:.4f}, p={pv:.4f}{_stars(pv)}  |  N={int(results.nobs)}, "
          f"R²={results.rsquared:.4f}")
    return results


def build_panel(df, var_stem, rounds, extra_time_invariant=None):
    """Reshape variable to long panel, bringing along pmds, mandal, district."""
    long = reshape_to_panel(
        df, var_stem, rounds, id_var='HHID',
        extra_vars=['pmds'],
    )
    # Merge time-invariant columns (mandal, district)
    id_cols = ['HHID']
    merge_cols = ['HHID', 'mandal', 'district']
    if extra_time_invariant:
        merge_cols.extend(extra_time_invariant)
    merge_df = df[merge_cols].drop_duplicates(subset='HHID')
    long = long.merge(merge_df, on='HHID', how='left')
    return long


def run_panel_fe_safe(df_long, dep_var, treat_var, entity_var='HHID',
                      time_var='round', controls=None, cluster_var='mandal'):
    """Panel FE with mandal-clustered SEs (handles linearmodels cluster format)."""
    from linearmodels.panel import PanelOLS

    if isinstance(treat_var, str):
        treat_var = [treat_var]

    rhs_vars = list(treat_var)
    if controls:
        rhs_vars.extend(controls)

    all_vars = [dep_var] + rhs_vars + [entity_var, time_var]
    if cluster_var is not None:
        all_vars.append(cluster_var)

    panel = df_long[all_vars].dropna().copy()
    panel = panel.set_index([entity_var, time_var])

    y = panel[dep_var]
    X = sm.add_constant(panel[rhs_vars])

    mod = PanelOLS(y, X, entity_effects=True, time_effects=True)

    if cluster_var is not None and cluster_var in panel.columns:
        # Encode cluster var as integers in a DataFrame with the panel MultiIndex
        cluster_codes = pd.Categorical(panel[cluster_var]).codes
        cluster_df = pd.DataFrame(cluster_codes, index=panel.index, columns=[cluster_var])
        results = mod.fit(cov_type='clustered', cluster_entity=False,
                          clusters=cluster_df)
    else:
        results = mod.fit(cov_type='clustered', cluster_entity=True)

    return results


def extract_treat_coef(result, treat_var='pmds'):
    """Extract (coef, se, pval) for the treatment variable from a result object."""
    # linearmodels results
    if hasattr(result, 'params') and treat_var in result.params.index:
        return (result.params[treat_var],
                result.std_errors[treat_var] if hasattr(result, 'std_errors') else result.bse[treat_var],
                result.pvalues[treat_var])
    # statsmodels results
    if hasattr(result, 'params') and treat_var in result.params:
        return (result.params[treat_var], result.bse[treat_var], result.pvalues[treat_var])
    return (np.nan, np.nan, np.nan)


def panel_result_row(result, treat_var='pmds'):
    """Build a dict of summary stats from a panel FE result."""
    c, s, p = extract_treat_coef(result, treat_var)
    nobs = int(result.nobs) if hasattr(result, 'nobs') else ''
    r2 = result.rsquared if hasattr(result, 'rsquared') else ''
    return {
        'coef': f'{c:.4f}{_stars(p)}' if not np.isnan(c) else '',
        'se': f'({s:.4f})' if not np.isnan(s) else '',
        'N': str(nobs),
        'R2': f'{r2:.4f}' if isinstance(r2, float) else str(r2),
    }


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 60)
    print("AGRICULTURAL DIVERSIFICATION REGRESSIONS (Family C)")
    print("=" * 60)

    df = pd.read_pickle(os.path.join(OUTPUT_DIR, 'reg_analysis_data.pkl'))
    controls = get_controls()
    print(f"  Loaded data: {df.shape[0]} rows x {df.shape[1]} columns")

    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Storage for coefficient plot
    coef_dict = {}

    # ------------------------------------------------------------------
    # C1: Panel LPM — Kitchen Garden adoption (3 rounds)
    # ------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("C1: Panel LPM — Kitchen Garden Adoption (kg_has)")
    print("-" * 60)

    rounds_3 = ['Y1R3', 'Y2R2', 'Y2R3']
    long_c1 = build_panel(df, 'kg_has', rounds_3)
    print(f"  Panel: {long_c1.shape[0]} obs, {long_c1['HHID'].nunique()} HHs, "
          f"{long_c1['round'].nunique()} rounds")

    # Pooled OLS
    res_c1_pooled = run_pooled_ols(long_c1, 'kg_has')

    # Panel FE
    res_c1_fe = None
    if HAS_LINEARMODELS:
        try:
            res_c1_fe = run_panel_fe_safe(long_c1, 'kg_has', 'pmds',
                                     cluster_var='mandal')
            c, s, p = extract_treat_coef(res_c1_fe)
            print(f"  Panel FE — kg_has ~ pmds: coef={c:9.4f}, SE={s:.4f}, "
                  f"p={p:.4f}{_stars(p)}")
        except Exception as e:
            print(f"  Panel FE failed: {e}")
    else:
        print("  linearmodels not available — skipping Panel FE")

    coef_dict['C1: KG Adoption (FE)'] = extract_treat_coef(
        res_c1_fe if res_c1_fe is not None else res_c1_pooled)

    # ------------------------------------------------------------------
    # C2: Panel — KG crop count rabi (2 rounds: Y1R3, Y2R3)
    # ------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("C2: Panel — KG Crop Count Rabi (kg_crop_count_rabi)")
    print("-" * 60)

    rounds_2 = ['Y1R3', 'Y2R3']
    long_c2 = build_panel(df, 'kg_crop_count_rabi', rounds_2)
    print(f"  Panel: {long_c2.shape[0]} obs, {long_c2['HHID'].nunique()} HHs, "
          f"{long_c2['round'].nunique()} rounds")

    # Pooled OLS
    res_c2_pooled = run_pooled_ols(long_c2, 'kg_crop_count_rabi')

    # Panel FE
    res_c2_fe = None
    if HAS_LINEARMODELS:
        try:
            res_c2_fe = run_panel_fe_safe(long_c2, 'kg_crop_count_rabi', 'pmds',
                                     cluster_var='mandal')
            c, s, p = extract_treat_coef(res_c2_fe)
            print(f"  Panel FE — kg_crop_count_rabi ~ pmds: coef={c:9.4f}, "
                  f"SE={s:.4f}, p={p:.4f}{_stars(p)}")
        except Exception as e:
            print(f"  Panel FE failed: {e}")
    else:
        print("  linearmodels not available — skipping Panel FE")

    coef_dict['C2: KG Crop Count (FE)'] = extract_treat_coef(
        res_c2_fe if res_c2_fe is not None else res_c2_pooled)

    # ------------------------------------------------------------------
    # C3: Panel LPM — Fruit tree adoption (3 rounds)
    # ------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("C3: Panel LPM — Fruit Tree Adoption (fruit_has)")
    print("-" * 60)

    long_c3 = build_panel(df, 'fruit_has', rounds_3)
    print(f"  Panel: {long_c3.shape[0]} obs, {long_c3['HHID'].nunique()} HHs, "
          f"{long_c3['round'].nunique()} rounds")

    # Pooled OLS
    res_c3_pooled = run_pooled_ols(long_c3, 'fruit_has')

    # Panel FE
    res_c3_fe = None
    if HAS_LINEARMODELS:
        try:
            res_c3_fe = run_panel_fe_safe(long_c3, 'fruit_has', 'pmds',
                                     cluster_var='mandal')
            c, s, p = extract_treat_coef(res_c3_fe)
            print(f"  Panel FE — fruit_has ~ pmds: coef={c:9.4f}, SE={s:.4f}, "
                  f"p={p:.4f}{_stars(p)}")
        except Exception as e:
            print(f"  Panel FE failed: {e}")
    else:
        print("  linearmodels not available — skipping Panel FE")

    coef_dict['C3: Fruit Adoption (FE)'] = extract_treat_coef(
        res_c3_fe if res_c3_fe is not None else res_c3_pooled)

    # ------------------------------------------------------------------
    # C4: Panel — Fruit count (3 rounds)
    # ------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("C4: Panel — Fruit Tree Count (fruit_count)")
    print("-" * 60)

    long_c4 = build_panel(df, 'fruit_count', rounds_3)
    print(f"  Panel: {long_c4.shape[0]} obs, {long_c4['HHID'].nunique()} HHs, "
          f"{long_c4['round'].nunique()} rounds")

    # Pooled OLS
    res_c4_pooled = run_pooled_ols(long_c4, 'fruit_count')

    # Panel FE
    res_c4_fe = None
    if HAS_LINEARMODELS:
        try:
            res_c4_fe = run_panel_fe_safe(long_c4, 'fruit_count', 'pmds',
                                     cluster_var='mandal')
            c, s, p = extract_treat_coef(res_c4_fe)
            print(f"  Panel FE — fruit_count ~ pmds: coef={c:9.4f}, SE={s:.4f}, "
                  f"p={p:.4f}{_stars(p)}")
        except Exception as e:
            print(f"  Panel FE failed: {e}")
    else:
        print("  linearmodels not available — skipping Panel FE")

    coef_dict['C4: Fruit Count (FE)'] = extract_treat_coef(
        res_c4_fe if res_c4_fe is not None else res_c4_pooled)

    # ------------------------------------------------------------------
    # C5: Cross-sectional ANCOVA — Cropping Intensity
    # ------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("C5: ANCOVA — Cropping Intensity")
    print("-" * 60)

    res_c5 = run_ancova(
        df,
        dep_var='Cropping_Intensity',
        treat_var='pmds_Y2R3',
        baseline_var=None,          # No baseline available
        controls=controls,
        fe_var='district',
        cluster_var='mandal',
    )
    coef_dict['C5: Cropping Intensity'] = (
        res_c5.params['pmds_Y2R3'],
        res_c5.bse['pmds_Y2R3'],
        res_c5.pvalues['pmds_Y2R3'],
    )

    # ==================================================================
    # BH FDR correction across all 5 specifications
    # ==================================================================
    print("\n" + "-" * 60)
    print("Benjamini-Hochberg FDR correction (5 tests)")
    print("-" * 60)

    pvals_dict = {k: v[2] for k, v in coef_dict.items() if not np.isnan(v[2])}
    bh = bh_correction(pvals_dict)
    for lab, (orig_p, adj_p, sig) in bh.items():
        print(f"  {lab}: p={orig_p:.4f} -> q={adj_p:.4f} {'(sig)' if sig else ''}")

    # ==================================================================
    # Table 5: Panel sheet
    # ==================================================================
    print("\n" + "-" * 60)
    print("Building Table 5")
    print("-" * 60)

    table_path = os.path.join(OUTPUT_DIR, 'Table_5_Agriculture.xlsx')

    # --- Panel sheet ---
    panel_rows = []
    specs = [
        ('C1: KG Adoption', 'kg_has', res_c1_pooled, res_c1_fe),
        ('C2: KG Crop Count', 'kg_crop_count_rabi', res_c2_pooled, res_c2_fe),
        ('C3: Fruit Adoption', 'fruit_has', res_c3_pooled, res_c3_fe),
        ('C4: Fruit Count', 'fruit_count', res_c4_pooled, res_c4_fe),
    ]

    for label, dep, pooled_res, fe_res in specs:
        # Pooled OLS row
        pr = panel_result_row(pooled_res)
        row_coef = {
            'Specification': label,
            'Dep. Variable': dep,
            'Pooled OLS': pr['coef'],
            'HH FE': '',
        }
        row_se = {'Specification': '', 'Dep. Variable': '', 'Pooled OLS': pr['se'], 'HH FE': ''}
        row_n = {'Specification': '', 'Dep. Variable': '', 'Pooled OLS': pr['N'], 'HH FE': ''}

        if fe_res is not None:
            fr = panel_result_row(fe_res)
            row_coef['HH FE'] = fr['coef']
            row_se['HH FE'] = fr['se']
            row_n['HH FE'] = fr['N']

        panel_rows.extend([row_coef, row_se, row_n,
                           {'Specification': '', 'Dep. Variable': '', 'Pooled OLS': '', 'HH FE': ''}])

    panel_df = pd.DataFrame(panel_rows)

    # --- CrossSection sheet ---
    cs_rows = []
    treat_var_cs = 'pmds_Y2R3'
    c5_coef = res_c5.params[treat_var_cs]
    c5_se = res_c5.bse[treat_var_cs]
    c5_p = res_c5.pvalues[treat_var_cs]
    cs_rows.append({
        'Specification': 'C5: Cropping Intensity',
        'Dep. Variable': 'Cropping_Intensity',
        'Coef': f'{c5_coef:.4f}{_stars(c5_p)}',
        'SE': f'({c5_se:.4f})',
        'N': str(int(res_c5.nobs)),
        'R2': f'{res_c5.rsquared:.4f}',
        'Controls': 'Yes',
        'District FE': 'Yes',
        'Cluster SE': 'Mandal',
    })
    cs_df = pd.DataFrame(cs_rows)

    # Save to Excel with two sheets
    if HAS_OPENPYXL:
        with pd.ExcelWriter(table_path, engine='openpyxl') as writer:
            panel_df.to_excel(writer, sheet_name='Panel', index=False)
            cs_df.to_excel(writer, sheet_name='CrossSection', index=False)
        print(f"  Saved -> {table_path}")
    else:
        panel_df.to_excel(table_path, sheet_name='Panel', index=False)
        print(f"  Saved (panel only) -> {table_path}")

    # ==================================================================
    # Coefficient plot
    # ==================================================================
    print("\n" + "-" * 60)
    print("Coefficient plot")
    print("-" * 60)

    fig_path = os.path.join(FIGURES_DIR, 'coefplot_agriculture.png')
    coefficient_plot(
        coef_dict,
        title='Agricultural Diversification — Treatment Effects (PMDS)',
        figsize=(10, 6),
        save_path=fig_path,
    )

    print("\n" + "=" * 60)
    print("DONE — Family C regressions complete.")
    print("=" * 60)


if __name__ == '__main__':
    main()
