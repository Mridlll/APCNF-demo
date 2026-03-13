"""
reg_01_diet.py — Diet Diversity regressions (Family A) for PMDS impact study.

Specifications:
  A1 (Primary): HDDS ~ PMDS adoption
  A2: Healthy diet score ~ PMDS
  A3: Unhealthy diet score ~ PMDS
  A4: Food-group LPMs (10 regressions, BH-corrected)
  A5: First-difference (diet_change ~ PMDS)
  A1-cohort: HDDS ~ cohort dummies
  A1-intensity: HDDS ~ area / crop count
  A1-use-type: HDDS ~ PMDS use-type dummies

Output:
  - Table_3_Diet_ANCOVA.xlsx  (sheets: Main, Food Groups, Cohort, Intensity, UseType)
  - coefplot_diet.png
  - coefplot_diet_foodgroups.png
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from reg_utils import (
    run_ancova, coefficient_plot, format_regression_table,
    bh_correction, save_table_to_excel, get_controls, _stars,
    FOOD_GROUPS, PMDS_USE_TYPES, OUTPUT_DIR, FIGURES_DIR,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_treat_coef(res, treat_var):
    """Extract (coef, se, pval) for a treatment variable from results."""
    if treat_var in res.params.index:
        return (res.params[treat_var], res.bse[treat_var], res.pvalues[treat_var])
    return (np.nan, np.nan, np.nan)


def build_results_df(rows, columns=None):
    """Build a formatted results DataFrame from a list of row-dicts."""
    return pd.DataFrame(rows, columns=columns)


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
                    'N': int(res.nobs), 'R²': f'{res.rsquared:.4f}'}
        rows.append(coef_row)
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("DIET DIVERSITY REGRESSIONS (Family A)")
    print("=" * 60)

    # Load data
    data_path = os.path.join(OUTPUT_DIR, 'reg_analysis_data.pkl')
    df = pd.read_pickle(data_path)
    print(f"\nLoaded data: {df.shape[0]} rows, {df.shape[1]} columns")

    controls = get_controls()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ==================================================================
    # A1 — Primary: HDDS
    # ==================================================================
    print("\n--- A1: HDDS (Primary) ---")
    res_a1 = run_ancova(df, 'hdds_Y2R3', 'pmds_Y2R3', 'hdds_Y1R3', controls)

    # ==================================================================
    # A2 — Healthy diet score
    # ==================================================================
    print("\n--- A2: Healthy Diet Score ---")
    res_a2 = run_ancova(df, 'diet_healthy_score_Y2R3', 'pmds_Y2R3',
                        'diet_healthy_score_Y1R3', controls)

    # ==================================================================
    # A3 — Unhealthy diet score
    # ==================================================================
    print("\n--- A3: Unhealthy Diet Score ---")
    res_a3 = run_ancova(df, 'diet_unhealthy_score_Y2R3', 'pmds_Y2R3',
                        'diet_unhealthy_score_Y1R3', controls)

    # ==================================================================
    # A5 — First-difference
    # ==================================================================
    print("\n--- A5: First-difference (diet_change) ---")
    res_a5 = run_ancova(df, 'diet_change', 'pmds_Y2R3', None, controls)

    # ==================================================================
    # A4 — Food-group LPMs with BH correction
    # ==================================================================
    print("\n--- A4: Food Group LPMs ---")
    fg_results = {}
    fg_pvals = {}
    for fg in FOOD_GROUPS:
        dep = f'{fg}_Y2R3'
        base = f'{fg}_Y1R3'
        if dep not in df.columns:
            print(f"  WARNING: {dep} not found in data, skipping.")
            continue
        res = run_ancova(df, dep, 'pmds_Y2R3', base if base in df.columns else None,
                         controls)
        fg_results[fg] = res
        c, s, p = extract_treat_coef(res, 'pmds_Y2R3')
        fg_pvals[fg] = p

    # BH correction
    bh = bh_correction(fg_pvals)
    print("\n  Benjamini-Hochberg corrected p-values:")
    for fg, (orig, adj, sig) in bh.items():
        flag = " *" if sig else ""
        print(f"    {fg}: p_orig={orig:.4f}, p_adj={adj:.4f}{flag}")

    # ==================================================================
    # A1-cohort — Cohort dummies
    # ==================================================================
    print("\n--- A1-cohort: HDDS ~ cohort dummies ---")
    cohort_vars = ['is_new_adopter', 'is_continuing', 'is_dropper']
    res_cohort = run_ancova(df, 'hdds_Y2R3', cohort_vars, 'hdds_Y1R3', controls)

    # ==================================================================
    # A1-intensity — Area and crop count
    # ==================================================================
    print("\n--- A1-intensity: HDDS ~ PMDS area ---")
    res_int_area = run_ancova(df, 'hdds_Y2R3', 'pmds_area_Y2R3', 'hdds_Y1R3',
                              controls)

    print("\n--- A1-intensity: HDDS ~ PMDS crop count ---")
    res_int_crop = run_ancova(df, 'hdds_Y2R3', 'pmds_crop_count_Y2R3', 'hdds_Y1R3',
                              controls)

    # ==================================================================
    # A1-use-type — Use-type dummies
    # ==================================================================
    print("\n--- A1-use-type: HDDS ~ PMDS use types ---")
    res_usetype = run_ancova(df, 'hdds_Y2R3', PMDS_USE_TYPES, 'hdds_Y1R3', controls)

    # ==================================================================
    # Table 3 — Excel workbook
    # ==================================================================
    print("\n" + "=" * 60)
    print("SAVING TABLE 3")
    print("=" * 60)

    table_path = os.path.join(OUTPUT_DIR, 'Table_3_Diet_ANCOVA.xlsx')

    import openpyxl
    from openpyxl.styles import Font, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    wb = openpyxl.Workbook()

    # ---- Sheet 1: Main (A1, A2, A3, A5) ----
    ws_main = wb.active
    ws_main.title = 'Main'
    main_specs = [
        ('A1: HDDS', res_a1, 'pmds_Y2R3'),
        ('A2: Healthy Score', res_a2, 'pmds_Y2R3'),
        ('A3: Unhealthy Score', res_a3, 'pmds_Y2R3'),
        ('A5: Diet Change (FD)', res_a5, 'pmds_Y2R3'),
    ]
    _write_sheet(ws_main, main_specs, title='Diet Diversity — Main ANCOVA Results')

    # ---- Sheet 2: Food Groups (A4) ----
    ws_fg = wb.create_sheet('Food Groups')
    fg_rows = []
    for fg in FOOD_GROUPS:
        if fg not in fg_results:
            continue
        res = fg_results[fg]
        c, s, p = extract_treat_coef(res, 'pmds_Y2R3')
        orig_p, adj_p, sig = bh[fg]
        fg_rows.append({
            'Food Group': fg,
            'Coef': f'{c:.4f}',
            'SE': f'{s:.4f}',
            'p-value': f'{p:.4f}',
            'BH adj. p': f'{adj_p:.4f}',
            'Sig (BH)': 'Yes' if sig else 'No',
            'Stars': _stars(p),
            'N': int(res.nobs),
            'R²': f'{res.rsquared:.4f}',
        })
    fg_df = pd.DataFrame(fg_rows)
    _write_df_to_sheet(ws_fg, fg_df, title='A4: Food Group LPMs (BH-corrected)')

    # ---- Sheet 3: Cohort ----
    ws_coh = wb.create_sheet('Cohort')
    cohort_specs = [('A1-cohort: HDDS', res_cohort, cohort_vars)]
    _write_sheet(ws_coh, cohort_specs, title='A1-cohort: HDDS ~ Cohort Dummies',
                 multi_treat=True)

    # ---- Sheet 4: Intensity ----
    ws_int = wb.create_sheet('Intensity')
    int_specs = [
        ('Area', res_int_area, 'pmds_area_Y2R3'),
        ('Crop Count', res_int_crop, 'pmds_crop_count_Y2R3'),
    ]
    _write_sheet(ws_int, int_specs, title='A1-intensity: HDDS ~ PMDS Intensity')

    # ---- Sheet 5: UseType ----
    ws_ut = wb.create_sheet('UseType')
    ut_specs = [('A1-use-type: HDDS', res_usetype, PMDS_USE_TYPES)]
    _write_sheet(ws_ut, ut_specs, title='A1-use-type: HDDS ~ PMDS Use Types',
                 multi_treat=True)

    wb.save(table_path)
    print(f"  Saved Table 3 -> {table_path}")

    # ==================================================================
    # Coefficient plots
    # ==================================================================
    print("\n" + "=" * 60)
    print("SAVING COEFFICIENT PLOTS")
    print("=" * 60)

    # Plot 1: Main treatment coefficients (A1-A3, A5)
    main_coefs = {}
    for label, res, tv in main_specs:
        main_coefs[label] = extract_treat_coef(res, tv)

    coefficient_plot(
        main_coefs,
        title='Diet Diversity: PMDS Treatment Effects (ANCOVA)',
        figsize=(10, 5),
        save_path=os.path.join(FIGURES_DIR, 'coefplot_diet.png'),
    )

    # Plot 2: Food-group coefficients
    fg_coefs = {}
    for fg in FOOD_GROUPS:
        if fg not in fg_results:
            continue
        fg_coefs[fg] = extract_treat_coef(fg_results[fg], 'pmds_Y2R3')

    coefficient_plot(
        fg_coefs,
        title='Food Group LPMs: PMDS Treatment Effects',
        figsize=(10, 7),
        save_path=os.path.join(FIGURES_DIR, 'coefplot_diet_foodgroups.png'),
    )

    print("\n" + "=" * 60)
    print("DIET REGRESSIONS COMPLETE")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Excel writing helpers
# ---------------------------------------------------------------------------

def _write_sheet(ws, specs, title='', multi_treat=False):
    """Write regression results to a worksheet.

    Parameters
    ----------
    ws : openpyxl Worksheet
    specs : list of (label, result, treat_var(s))
    title : str
    multi_treat : bool
        If True, treat_var is a list and each gets its own row.
    """
    from openpyxl.styles import Font, Alignment, Border, Side

    bold = Font(bold=True)
    thin_border = Border(bottom=Side(style='thin'))
    row = 1

    if title:
        ws.cell(row=row, column=1, value=title).font = Font(bold=True, size=13)
        row += 2

    if multi_treat:
        # For multi-treatment specs: Variable | Coef | SE | p-value | N | R²
        headers = ['Variable', 'Coef', 'SE', 'p-value', 'N', 'R²']
        for j, h in enumerate(headers, 1):
            c = ws.cell(row=row, column=j, value=h)
            c.font = bold
            c.border = thin_border
            c.alignment = Alignment(horizontal='center')
        row += 1

        for label, res, tvars in specs:
            # Label row
            ws.cell(row=row, column=1, value=label).font = bold
            row += 1
            if isinstance(tvars, str):
                tvars = [tvars]
            for tv in tvars:
                coef, se, pv = extract_treat_coef(res, tv)
                ws.cell(row=row, column=1, value=tv)
                ws.cell(row=row, column=2, value=f'{coef:.4f}{_stars(pv)}').alignment = Alignment(horizontal='center')
                ws.cell(row=row, column=3, value=f'({se:.4f})').alignment = Alignment(horizontal='center')
                ws.cell(row=row, column=4, value=f'{pv:.4f}').alignment = Alignment(horizontal='center')
                ws.cell(row=row, column=5, value=int(res.nobs)).alignment = Alignment(horizontal='center')
                ws.cell(row=row, column=6, value=f'{res.rsquared:.4f}').alignment = Alignment(horizontal='center')
                row += 1
            # Blank separator
            row += 1
    else:
        # One treatment variable per specification
        # Columns: Variable | spec1 | spec2 | ...
        headers = [''] + [label for label, _, _ in specs]
        for j, h in enumerate(headers, 1):
            c = ws.cell(row=row, column=j, value=h)
            c.font = bold
            c.border = thin_border
            c.alignment = Alignment(horizontal='center')
        row += 1

        # Treatment coef row
        ws.cell(row=row, column=1, value='pmds_Y2R3 (coef)')
        for j, (_, res, tv) in enumerate(specs, 2):
            coef, se, pv = extract_treat_coef(res, tv)
            ws.cell(row=row, column=j,
                    value=f'{coef:.4f}{_stars(pv)}').alignment = Alignment(horizontal='center')
        row += 1

        # SE row
        ws.cell(row=row, column=1, value='(SE)')
        for j, (_, res, tv) in enumerate(specs, 2):
            _, se, _ = extract_treat_coef(res, tv)
            ws.cell(row=row, column=j,
                    value=f'({se:.4f})').alignment = Alignment(horizontal='center')
        row += 1

        # p-value row
        ws.cell(row=row, column=1, value='p-value')
        for j, (_, res, tv) in enumerate(specs, 2):
            _, _, pv = extract_treat_coef(res, tv)
            ws.cell(row=row, column=j,
                    value=f'{pv:.4f}').alignment = Alignment(horizontal='center')
        row += 1

        # Blank
        row += 1

        # N
        ws.cell(row=row, column=1, value='N').font = bold
        for j, (_, res, _) in enumerate(specs, 2):
            ws.cell(row=row, column=j,
                    value=int(res.nobs)).alignment = Alignment(horizontal='center')
        row += 1

        # R²
        ws.cell(row=row, column=1, value='R²').font = bold
        for j, (_, res, _) in enumerate(specs, 2):
            ws.cell(row=row, column=j,
                    value=f'{res.rsquared:.4f}').alignment = Alignment(horizontal='center')
        row += 1

        # Cluster SEs
        ws.cell(row=row, column=1, value='Cluster SEs').font = bold
        for j in range(2, len(specs) + 2):
            ws.cell(row=row, column=j,
                    value='Mandal').alignment = Alignment(horizontal='center')
        row += 1

        # District FE
        ws.cell(row=row, column=1, value='District FE').font = bold
        for j in range(2, len(specs) + 2):
            ws.cell(row=row, column=j,
                    value='Yes').alignment = Alignment(horizontal='center')
        row += 1

    # Auto-width
    from openpyxl.utils import get_column_letter
    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)
        max_len = 0
        for r in range(1, ws.max_row + 1):
            val = ws.cell(row=r, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[col_letter].width = min(max_len + 4, 40)


def _write_df_to_sheet(ws, df, title=''):
    """Write a DataFrame to a worksheet with formatting."""
    from openpyxl.styles import Font, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    bold = Font(bold=True)
    thin_border = Border(bottom=Side(style='thin'))
    row = 1

    if title:
        ws.cell(row=row, column=1, value=title).font = Font(bold=True, size=13)
        row += 2

    # Headers
    for j, col in enumerate(df.columns, 1):
        c = ws.cell(row=row, column=j, value=col)
        c.font = bold
        c.border = thin_border
        c.alignment = Alignment(horizontal='center')
    row += 1

    # Data
    for _, data_row in df.iterrows():
        for j, val in enumerate(data_row, 1):
            cell = ws.cell(row=row, column=j, value=val)
            if j > 1:
                cell.alignment = Alignment(horizontal='center')
        row += 1

    # Auto-width
    for col_idx in range(1, len(df.columns) + 1):
        col_letter = get_column_letter(col_idx)
        max_len = 0
        for r in range(1, ws.max_row + 1):
            val = ws.cell(row=r, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[col_letter].width = min(max_len + 4, 40)


if __name__ == '__main__':
    main()
