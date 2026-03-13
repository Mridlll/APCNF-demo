"""
reg_09_inputs.py -- Agricultural Input regressions (Family D).

Examines how PMDS adoption affects agricultural input use:
  - Hired labor (cost, female share)
  - Own/family labor (person-days, female share)
  - Chemical inputs (fertilizer, pesticide, herbicide, aggregate)
  - Bio-input adoption count
  - Machinery costs
  - Seed costs
  - Total input costs

Primary design: ANCOVA (Y2R3 outcome ~ pmds_Y2R3 + Y1R3 baseline + controls)
Robustness: Winsorized outcomes, per-acre normalization, BH FDR correction

Output:
  - Table_9_Inputs.xlsx  (4 sheets: ANCOVA_Primary, Robustness_Winsorized,
                           Per_Acre, BH_Correction)
  - coefplot_inputs_primary.png
  - coefplot_inputs_labor_gender.png
  - Console summary

Run:  python reg_09_inputs.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from reg_utils import (
    run_ancova, coefficient_plot, save_table_to_excel, get_controls,
    bh_correction, ihs_transform, ihs_interpret, format_ihs_interpretation,
    _stars,
    INPUT_OUTCOMES, OUTPUT_DIR, FIGURES_DIR, ROUND_MAP,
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

# Specs that are primary (for BH correction)
PRIMARY_SPECS = [k for k, v in INPUT_OUTCOMES.items()
                 if not k.endswith('a')]  # D1-D10, excluding D1a, D3a, D6a, D10a
# Actually D3a (own female share) IS primary per the dict — panel_eligible=True.
# Let's use the spec IDs that are conceptually primary for BH:
# D1, D2, D3, D3a, D4, D5, D6, D7, D8 — all with panel_eligible=True
BH_SPECS = [k for k, v in INPUT_OUTCOMES.items() if v[3] is True]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_dep_var(stem, round_suffix, var_type, df):
    """Construct the dependent variable column name based on variable type.

    For ihs_pa type, creates the column inline (arcsinh of per-acre value)
    if it doesn't already exist.

    Returns the column name (str).
    """
    if var_type == 'ihs':
        return f'{stem}_{round_suffix}_ihs'
    elif var_type == 'ihs_pa':
        # Per-acre + IHS: arcsinh of per-acre value
        pa_col = f'{stem}_{round_suffix}_pa'
        ihs_pa_col = f'{stem}_{round_suffix}_pa_ihs'
        if ihs_pa_col not in df.columns:
            if pa_col in df.columns:
                df[ihs_pa_col] = np.arcsinh(df[pa_col])
            else:
                return None
        return ihs_pa_col
    elif var_type == 'level':
        return f'{stem}_{round_suffix}'
    return None


def get_baseline_var(stem, var_type, df):
    """Construct the baseline (Y1R3) variable column name."""
    return get_dep_var(stem, 'Y1R3', var_type, df)


def get_winsorized_dep_var(stem, round_suffix, var_type, df):
    """Construct the winsorized dependent variable column name."""
    if var_type == 'ihs':
        return f'{stem}_{round_suffix}_w99_ihs'
    elif var_type == 'ihs_pa':
        w99_pa_col = f'{stem}_{round_suffix}_w99_pa'
        w99_pa_ihs_col = f'{stem}_{round_suffix}_w99_pa_ihs'
        if w99_pa_ihs_col not in df.columns:
            if w99_pa_col in df.columns:
                df[w99_pa_ihs_col] = np.arcsinh(df[w99_pa_col])
            else:
                return None
        return w99_pa_ihs_col
    elif var_type == 'level':
        # Level variables (shares, counts) are not winsorized
        return f'{stem}_{round_suffix}'
    return None


def get_winsorized_baseline(stem, var_type, df):
    """Construct the winsorized baseline (Y1R3) variable."""
    return get_winsorized_dep_var(stem, 'Y1R3', var_type, df)


def extract_treat_coef(res, treat_var=TREAT_VAR):
    """Extract (coef, se, pval) for the treatment variable."""
    if treat_var in res.params.index:
        return (res.params[treat_var], res.bse[treat_var], res.pvalues[treat_var])
    return (np.nan, np.nan, np.nan)


def results_to_row(spec_id, label, c, s, p, n, r2):
    """Format a single result into a dict for DataFrame."""
    return {
        'Spec': spec_id,
        'Outcome': label,
        'Coef': f'{c:.4f}{_stars(p)}' if not np.isnan(c) else '',
        'SE': f'({s:.4f})' if not np.isnan(s) else '',
        'p-value': f'{p:.4f}' if not np.isnan(p) else '',
        'N': int(n) if not np.isnan(n) else '',
        'R2': f'{r2:.4f}' if not np.isnan(r2) else '',
    }


def write_sheet(wb, sheet_name, data_df, title, is_first=False):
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("AGRICULTURAL INPUT REGRESSIONS (Family D) — reg_09")
    print("=" * 70)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    data_path = os.path.join(OUTPUT_DIR, 'reg_analysis_data.pkl')
    df = pd.read_pickle(data_path)
    print(f"\nLoaded data: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Treatment: {TREAT_VAR} — "
          f"treated={int((df[TREAT_VAR]==1).sum())}, "
          f"control={int((df[TREAT_VAR]==0).sum())}")

    controls = get_controls()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ==================================================================
    # 1. PRIMARY ANCOVA REGRESSIONS
    # ==================================================================
    print("\n" + "=" * 70)
    print("SECTION 1: Primary ANCOVA Regressions")
    print("=" * 70)

    primary_rows = []
    coef_primary = {}    # for coefficient plot
    coef_gender = {}     # for gender-specific coefficient plot
    ancova_results = {}  # store raw results for BH

    for spec_id, (stem, label, var_type, panel_elig) in INPUT_OUTCOMES.items():
        dep_col = get_dep_var(stem, 'Y2R3', var_type, df)
        bl_col = get_baseline_var(stem, var_type, df)

        # Check columns exist
        if dep_col is None or dep_col not in df.columns:
            print(f"\n  {spec_id} ({label}): SKIPPED — dep var '{dep_col}' not found")
            continue
        if bl_col is not None and bl_col not in df.columns:
            print(f"\n  {spec_id} ({label}): WARNING — baseline '{bl_col}' not found, "
                  f"running without baseline")
            bl_col = None

        print(f"\n  --- {spec_id}: {label} ---")
        print(f"      dep={dep_col}, baseline={bl_col}, type={var_type}")

        try:
            res = run_ancova(df, dep_col, TREAT_VAR, bl_col, controls)
            c, s, p = extract_treat_coef(res)
            n = int(res.nobs)
            r2 = res.rsquared

            primary_rows.append(results_to_row(spec_id, label, c, s, p, n, r2))
            ancova_results[spec_id] = res

            # Store for coefficient plot (primary specs only)
            if spec_id in BH_SPECS:
                coef_primary[f'{spec_id}: {label}'] = (c, s, p)

            # Gender-specific plot
            if spec_id in ('D2', 'D3a'):
                coef_gender[f'{spec_id}: {label}'] = (c, s, p)

        except Exception as e:
            print(f"      ERROR: {e}")
            primary_rows.append(results_to_row(spec_id, label,
                                               np.nan, np.nan, np.nan, np.nan, np.nan))

    primary_df = pd.DataFrame(primary_rows)

    # ==================================================================
    # 1b. IHS INTERPRETATION: Control Means & Back-Transformed Effects
    # ==================================================================
    print("\n" + "=" * 70)
    print("IHS INTERPRETATION: Back-Transformed Effects")
    print("=" * 70)

    # Compute control group means in levels for IHS outcomes
    control_mask = df[TREAT_VAR] == 0
    ihs_interpretations = {}

    for spec_id, (stem, label, var_type, panel_elig) in INPUT_OUTCOMES.items():
        if var_type not in ('ihs', 'ihs_pa'):
            continue
        if spec_id not in ancova_results:
            continue

        # Get the level (untransformed) variable for control mean
        if var_type == 'ihs':
            level_col = f'{stem}_Y2R3'
        else:  # ihs_pa
            level_col = f'{stem}_Y2R3_pa'

        if level_col not in df.columns:
            continue

        ctrl_mean = df.loc[control_mask, level_col].mean()
        if np.isnan(ctrl_mean) or ctrl_mean == 0:
            continue

        c, s, p = extract_treat_coef(ancova_results[spec_id])
        if np.isnan(c):
            continue

        unit = 'person-days' if 'persondays' in stem else 'Rs'
        interp = ihs_interpret(c, ctrl_mean)
        interp_str = format_ihs_interpretation(c, ctrl_mean, unit=unit)

        ihs_interpretations[spec_id] = {
            'label': label,
            'coef': c,
            'p': p,
            'control_mean': ctrl_mean,
            'pct_change': interp['pct_change'],
            'level_change': interp['level_change'],
            'implied_treat_mean': interp['implied_treat_mean'],
            'interp_str': interp_str,
        }

        sig_marker = _stars(p) if p < 0.10 else ' (n.s.)'
        print(f"\n  {spec_id}: {label}{sig_marker}")
        print(f"      IHS coef = {c:.3f}, Control mean = {unit} {ctrl_mean:,.0f}" if unit == 'Rs'
              else f"      IHS coef = {c:.3f}, Control mean = {ctrl_mean:,.1f} {unit}")
        print(f"      -> {interp_str}")

    # Build interpretation DataFrame for Excel export
    interp_rows = []
    for spec_id, info in ihs_interpretations.items():
        interp_rows.append({
            'Spec': spec_id,
            'Outcome': info['label'],
            'IHS Coef': f"{info['coef']:.4f}{_stars(info['p'])}",
            'Control Mean (levels)': f"{info['control_mean']:,.0f}",
            'Approx % Change': f"{info['pct_change']:+.1f}%",
            'Implied Level Change': f"{info['level_change']:+,.0f}",
            'Implied Treat Mean': f"{info['implied_treat_mean']:,.0f}",
        })
    interp_df = pd.DataFrame(interp_rows) if interp_rows else pd.DataFrame()

    # ==================================================================
    # 2. BH FDR CORRECTION (across primary specs)
    # ==================================================================
    print("\n" + "=" * 70)
    print("SECTION 2: Benjamini-Hochberg FDR Correction")
    print("=" * 70)

    bh_pvals = {}
    for spec_id in BH_SPECS:
        if spec_id in ancova_results:
            res = ancova_results[spec_id]
            c, s, p = extract_treat_coef(res)
            if not np.isnan(p):
                label = INPUT_OUTCOMES[spec_id][1]
                bh_pvals[f'{spec_id}: {label}'] = p

    bh_rows = []
    if len(bh_pvals) >= 2:
        bh_results = bh_correction(bh_pvals)
        print(f"\n  Testing {len(bh_pvals)} primary specifications:")
        for lab, (orig_p, adj_p, sig) in bh_results.items():
            sig_str = 'YES' if sig else 'no'
            print(f"    {lab:<40s}: p={orig_p:.4f} -> q={adj_p:.4f}  [{sig_str}]")
            bh_rows.append({
                'Specification': lab,
                'Original p': f'{orig_p:.4f}',
                'BH-adjusted q': f'{adj_p:.4f}',
                'Significant (q<0.05)': sig_str,
            })
    else:
        print("  Not enough valid p-values for BH correction")

    bh_df = pd.DataFrame(bh_rows) if bh_rows else pd.DataFrame()

    # ==================================================================
    # 3. ROBUSTNESS: WINSORIZED OUTCOMES
    # ==================================================================
    print("\n" + "=" * 70)
    print("SECTION 3: Robustness — Winsorized Outcomes (99th percentile)")
    print("=" * 70)

    winsor_rows = []
    for spec_id, (stem, label, var_type, panel_elig) in INPUT_OUTCOMES.items():
        dep_col = get_winsorized_dep_var(stem, 'Y2R3', var_type, df)
        bl_col = get_winsorized_baseline(stem, var_type, df)

        if dep_col is None or dep_col not in df.columns:
            continue
        if bl_col is not None and bl_col not in df.columns:
            bl_col = None

        print(f"\n  --- {spec_id} (winsorized): {label} ---")

        try:
            res = run_ancova(df, dep_col, TREAT_VAR, bl_col, controls)
            c, s, p = extract_treat_coef(res)
            n = int(res.nobs)
            r2 = res.rsquared
            winsor_rows.append(results_to_row(spec_id, label, c, s, p, n, r2))
        except Exception as e:
            print(f"      ERROR: {e}")

    winsor_df = pd.DataFrame(winsor_rows) if winsor_rows else pd.DataFrame()

    # ==================================================================
    # 4. PER-ACRE SPECIFICATIONS
    # ==================================================================
    print("\n" + "=" * 70)
    print("SECTION 4: Per-Acre Normalized Specifications")
    print("=" * 70)

    pa_rows = []
    # Run per-acre versions for all cost variables (not shares/counts)
    pa_specs = {
        'D1a': ('hired_labor_cost_Rs', 'Hired Labor Cost/acre', 'ihs_pa'),
        'D4a': ('fertilizer_cost',     'Fertilizer Cost/acre',  'ihs_pa'),
        'D5a': ('pesticide_cost',      'Pesticide Cost/acre',   'ihs_pa'),
        'D6b': ('herbicide_cost',      'Herbicide Cost/acre',   'ihs_pa'),
        'D6c': ('chemical_cost',       'Chemical Cost/acre',    'ihs_pa'),
        'D8a': ('machinery_total_cost','Machinery Cost/acre',   'ihs_pa'),
        'D9a': ('seed_cost',           'Seed Cost/acre',        'ihs_pa'),
        'D10a':('total_input_cost',    'Total Input Cost/acre', 'ihs_pa'),
    }

    for spec_id, (stem, label, var_type) in pa_specs.items():
        dep_col = get_dep_var(stem, 'Y2R3', var_type, df)
        bl_col = get_baseline_var(stem, var_type, df)

        if dep_col is None or dep_col not in df.columns:
            print(f"\n  {spec_id}: SKIPPED — '{dep_col}' not found")
            continue
        if bl_col is not None and bl_col not in df.columns:
            bl_col = None

        print(f"\n  --- {spec_id}: {label} ---")

        try:
            res = run_ancova(df, dep_col, TREAT_VAR, bl_col, controls)
            c, s, p = extract_treat_coef(res)
            n = int(res.nobs)
            r2 = res.rsquared
            pa_rows.append(results_to_row(spec_id, label, c, s, p, n, r2))
        except Exception as e:
            print(f"      ERROR: {e}")

    pa_df = pd.DataFrame(pa_rows) if pa_rows else pd.DataFrame()

    # ==================================================================
    # 5. SAVE TABLE 9: Excel with multiple sheets
    # ==================================================================
    print("\n" + "=" * 70)
    print("SAVING TABLE 9: Agricultural Input Results")
    print("=" * 70)

    table_path = os.path.join(OUTPUT_DIR, 'Table_9_Inputs.xlsx')

    if HAS_OPENPYXL:
        wb = openpyxl.Workbook()

        write_sheet(wb, 'ANCOVA_Primary', primary_df,
                    'Table 9: Agricultural Input Outcomes — ANCOVA (Family D)',
                    is_first=True)

        if not winsor_df.empty:
            write_sheet(wb, 'Robustness_Winsorized', winsor_df,
                        'Robustness: Winsorized Outcomes (99th percentile)')

        if not pa_df.empty:
            write_sheet(wb, 'Per_Acre', pa_df,
                        'Per-Acre Normalized Specifications')

        if not bh_df.empty:
            write_sheet(wb, 'BH_Correction', bh_df,
                        'Benjamini-Hochberg FDR Correction (Primary Specs)')

        if not interp_df.empty:
            write_sheet(wb, 'IHS_Interpretation', interp_df,
                        'IHS Back-Transformation: Interpretable Effects')

        wb.save(table_path)
        print(f"  Saved -> {table_path}")
    else:
        with pd.ExcelWriter(table_path) as writer:
            primary_df.to_excel(writer, sheet_name='ANCOVA_Primary', index=False)
            if not winsor_df.empty:
                winsor_df.to_excel(writer, sheet_name='Robustness_Winsorized', index=False)
            if not pa_df.empty:
                pa_df.to_excel(writer, sheet_name='Per_Acre', index=False)
            if not bh_df.empty:
                bh_df.to_excel(writer, sheet_name='BH_Correction', index=False)
            if not interp_df.empty:
                interp_df.to_excel(writer, sheet_name='IHS_Interpretation', index=False)
        print(f"  Saved -> {table_path}")

    # ==================================================================
    # 6. COEFFICIENT PLOTS
    # ==================================================================
    print("\n" + "=" * 70)
    print("SAVING COEFFICIENT PLOTS")
    print("=" * 70)

    # Primary coefficient plot (all BH specs)
    if coef_primary:
        coefficient_plot(
            coef_primary,
            title='Agricultural Input Outcomes — PMDS Treatment Effects (ANCOVA)',
            figsize=(12, 8),
            save_path=os.path.join(FIGURES_DIR, 'coefplot_inputs_primary.png'),
        )

    # Gender-disaggregated labor plot
    # Add hired female share and own female share plus the total labor specs
    gender_labor_specs = {}
    for spec_id in ['D1', 'D2', 'D3', 'D3a']:
        key = f'{spec_id}: {INPUT_OUTCOMES[spec_id][1]}'
        if spec_id in ancova_results:
            c, s, p = extract_treat_coef(ancova_results[spec_id])
            gender_labor_specs[key] = (c, s, p)

    if gender_labor_specs:
        coefficient_plot(
            gender_labor_specs,
            title='Labor Outcomes by Gender — PMDS Treatment Effects',
            figsize=(10, 5),
            save_path=os.path.join(FIGURES_DIR, 'coefplot_inputs_labor_gender.png'),
        )

    # ==================================================================
    # 7. CONSOLE SUMMARY
    # ==================================================================
    print("\n" + "=" * 70)
    print("SUMMARY: Significant Primary Results (p < 0.10)")
    print("=" * 70)

    n_sig = 0
    for _, row in primary_df.iterrows():
        pval_str = row.get('p-value', '')
        if pval_str and pval_str != '':
            try:
                pval = float(pval_str)
                if pval < 0.10:
                    n_sig += 1
                    print(f"  {row['Spec']:<6s} {row['Outcome']:<30s} "
                          f"coef={row['Coef']:>14s}  p={pval_str}")
            except (ValueError, TypeError):
                pass

    if n_sig == 0:
        print("  No significant results at p < 0.10")

    # Direction summary
    print(f"\n  --- Direction of Effects ---")
    for _, row in primary_df.iterrows():
        coef_str = row.get('Coef', '')
        if coef_str and coef_str != '':
            try:
                coef_val = float(coef_str.rstrip('*'))
                direction = '+' if coef_val > 0 else '-'
                print(f"  {row['Spec']:<6s} {row['Outcome']:<30s} {direction} ({coef_str})")
            except (ValueError, TypeError):
                pass

    print("\n" + "=" * 70)
    print("AGRICULTURAL INPUT REGRESSIONS COMPLETE (reg_09)")
    print("=" * 70)


if __name__ == '__main__':
    main()
