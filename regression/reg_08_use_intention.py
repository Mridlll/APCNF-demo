"""
reg_08_use_intention.py -- PMDS Use-Intention regressions across all 3 families.

Examines how the *purpose* of PMDS adoption (consumption, soil, grazing, sale)
relates to outcomes across diet, empowerment, and agriculture.

Four design variants:
  D1: Full sample, all 4 use-type dummies simultaneously (non-adopters = 0)
  D2: Full sample, each use type one-at-a-time
  D3: Adopters only, all 4 use-type dummies simultaneously
  D4: Mutually exclusive dominant-purpose groups vs non-adopters

Three outcome families:
  A (Diet):         HDDS, Healthy Score, Unhealthy Score
  B (Empowerment):  Participation Score, Autonomy Score, Food Autonomy
  C (Agriculture):  KG Adoption (ANCOVA), Cropping Intensity (ANCOVA)

Output:
  - Table_8_UseIntention.xlsx  (one sheet per design)
  - coefplot_use_intention.png
  - Console summary

Run:  python reg_08_use_intention.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from reg_utils import (
    run_ancova, coefficient_plot, save_table_to_excel, get_controls, _stars,
    PMDS_USE_TYPES, OUTPUT_DIR, FIGURES_DIR,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

USE_TYPE_LABELS = {
    'pmds_use_consumption_Y2R3': 'Consumption',
    'pmds_use_soil_Y2R3': 'Soil',
    'pmds_use_grazing_Y2R3': 'Grazing',
    'pmds_use_sale_Y2R3': 'Sale',
}

# For full-sample designs, we need versions with NaN filled to 0
USE_TYPE_FILLED = [f'{ut}_filled' for ut in PMDS_USE_TYPES]

# Outcomes across all 3 families
OUTCOMES = {
    # (dep_var, baseline_var, family_label)
    'HDDS':               ('hdds_Y2R3', 'hdds_Y1R3', 'Diet'),
    'Healthy Score':      ('diet_healthy_score_Y2R3', 'diet_healthy_score_Y1R3', 'Diet'),
    'Unhealthy Score':    ('diet_unhealthy_score_Y2R3', 'diet_unhealthy_score_Y1R3', 'Diet'),
    'Participation':      ('emp_participation_score_Y2R3', 'emp_participation_score_Y1R3', 'Empowerment'),
    'Autonomy':           ('emp_autonomy_score_Y2R3', 'emp_autonomy_score_Y1R3', 'Empowerment'),
    'Food Autonomy':      ('emp_food_autonomy_Y2R3', 'emp_food_autonomy_Y1R3', 'Empowerment'),
    'KG Adoption':        ('kg_has_Y2R3', 'kg_has_Y1R3', 'Agriculture'),
    'Cropping Intensity': ('Cropping_Intensity', None, 'Agriculture'),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_treat_coef(res, treat_var):
    """Extract (coef, se, pval) for a treatment variable."""
    if treat_var in res.params.index:
        return (res.params[treat_var], res.bse[treat_var], res.pvalues[treat_var])
    return (np.nan, np.nan, np.nan)


def run_and_extract(df, dep_var, treat_vars, baseline_var, controls, label=''):
    """Run ANCOVA and return dict of {treat_var: (coef, se, p, N, R2)}."""
    try:
        res = run_ancova(df, dep_var, treat_vars, baseline_var, controls)
    except Exception as e:
        print(f"  ERROR running {label}: {e}")
        return {}

    out = {}
    if isinstance(treat_vars, str):
        treat_vars = [treat_vars]
    for tv in treat_vars:
        c, s, p = extract_treat_coef(res, tv)
        out[tv] = (c, s, p, int(res.nobs), res.rsquared)
    return out


def results_to_row(outcome_label, treat_label, c, s, p, n, r2):
    """Format a single result into a dict for DataFrame."""
    return {
        'Outcome': outcome_label,
        'Use Type': treat_label,
        'Coef': f'{c:.4f}{_stars(p)}' if not np.isnan(c) else '',
        'SE': f'({s:.4f})' if not np.isnan(s) else '',
        'p-value': f'{p:.4f}' if not np.isnan(p) else '',
        'N': int(n) if not np.isnan(n) else '',
        'R2': f'{r2:.4f}' if not np.isnan(r2) else '',
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("PMDS USE-INTENTION REGRESSIONS (reg_08)")
    print("All 3 outcome families x 4 design variants")
    print("=" * 70)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    data_path = os.path.join(OUTPUT_DIR, 'reg_analysis_data.pkl')
    df = pd.read_pickle(data_path)
    print(f"\nLoaded data: {df.shape[0]} rows, {df.shape[1]} columns")

    controls = get_controls()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # Prepare use-type variables
    # ------------------------------------------------------------------
    # For full-sample designs: fill NaN (non-adopters) with 0
    for ut in PMDS_USE_TYPES:
        filled_col = f'{ut}_filled'
        df[filled_col] = df[ut].fillna(0)

    # Check distributions
    print("\nUse-type distributions (original, among adopters):")
    for ut in PMDS_USE_TYPES:
        vc = df[ut].value_counts(dropna=False)
        n1 = int(vc.get(1.0, 0))
        n0 = int(vc.get(0.0, 0))
        nna = int(vc.get(np.nan, 0)) if np.nan in vc.index else df[ut].isna().sum()
        print(f"  {ut}: Yes={n1}, No={n0}, NaN(non-adopter)={nna}")

    # Create dominant purpose variable for Design 4
    # Priority: consumption > sale > soil > grazing (by policy relevance)
    def dominant_purpose(row):
        if pd.isna(row['pmds_Y2R3']) or row['pmds_Y2R3'] == 0:
            return 'non_adopter'
        if row.get('pmds_use_consumption_Y2R3') == 1:
            return 'consumption'
        if row.get('pmds_use_sale_Y2R3') == 1:
            return 'sale'
        if row.get('pmds_use_soil_Y2R3') == 1:
            return 'soil'
        if row.get('pmds_use_grazing_Y2R3') == 1:
            return 'grazing'
        return 'other'

    df['pmds_dominant_purpose'] = df.apply(dominant_purpose, axis=1)
    print(f"\nDominant purpose distribution:")
    print(df['pmds_dominant_purpose'].value_counts().to_string())

    # Create dummies for dominant purpose (reference = non_adopter)
    dom_dummies = ['dom_consumption', 'dom_sale', 'dom_soil', 'dom_grazing', 'dom_other']
    for cat in ['consumption', 'sale', 'soil', 'grazing', 'other']:
        df[f'dom_{cat}'] = (df['pmds_dominant_purpose'] == cat).astype(float)

    # ------------------------------------------------------------------
    # Storage for all results
    # ------------------------------------------------------------------
    d1_rows, d2_rows, d3_rows, d4_rows = [], [], [], []
    coef_plot_data = {}  # For the summary coefficient plot

    # ------------------------------------------------------------------
    # Run all 4 designs x all outcomes
    # ------------------------------------------------------------------
    for outcome_label, (dep_var, bl_var, family) in OUTCOMES.items():
        if dep_var not in df.columns:
            print(f"\n  WARNING: {dep_var} not in data, skipping {outcome_label}")
            continue

        print(f"\n{'='*70}")
        print(f"  {family} >> {outcome_label} ({dep_var})")
        print(f"{'='*70}")

        # ==============================================================
        # Design 1: Full sample, all 4 use dummies simultaneously
        # ==============================================================
        print(f"\n  --- D1: Full sample, simultaneous ---")
        d1 = run_and_extract(df, dep_var, USE_TYPE_FILLED, bl_var, controls,
                             label=f'D1-{outcome_label}')
        for tv, (c, s, p, n, r2) in d1.items():
            label = USE_TYPE_LABELS.get(tv.replace('_filled', ''), tv)
            d1_rows.append(results_to_row(outcome_label, label, c, s, p, n, r2))

        # ==============================================================
        # Design 2: Full sample, one-at-a-time
        # ==============================================================
        print(f"\n  --- D2: Full sample, one-at-a-time ---")
        for ut in PMDS_USE_TYPES:
            filled = f'{ut}_filled'
            d2 = run_and_extract(df, dep_var, filled, bl_var, controls,
                                 label=f'D2-{outcome_label}-{ut}')
            for tv, (c, s, p, n, r2) in d2.items():
                label = USE_TYPE_LABELS.get(ut, tv)
                d2_rows.append(results_to_row(outcome_label, label, c, s, p, n, r2))
                # Store for coefplot: one-at-a-time is most interpretable
                coef_plot_data[f'{outcome_label}: {label}'] = (c, s, p)

        # ==============================================================
        # Design 3: Adopters only, simultaneous
        # ==============================================================
        print(f"\n  --- D3: Adopters only, simultaneous ---")
        df_adopters = df[df['pmds_Y2R3'] == 1].copy()
        d3 = run_and_extract(df_adopters, dep_var, PMDS_USE_TYPES, bl_var, controls,
                             label=f'D3-{outcome_label}')
        for tv, (c, s, p, n, r2) in d3.items():
            label = USE_TYPE_LABELS.get(tv, tv)
            d3_rows.append(results_to_row(outcome_label, label, c, s, p, n, r2))

        # ==============================================================
        # Design 4: Dominant purpose groups vs non-adopters
        # ==============================================================
        print(f"\n  --- D4: Dominant purpose groups ---")
        # Remove 'dom_other' if very few obs
        active_dummies = [d for d in dom_dummies if df[d].sum() >= 10]
        d4 = run_and_extract(df, dep_var, active_dummies, bl_var, controls,
                             label=f'D4-{outcome_label}')
        for tv, (c, s, p, n, r2) in d4.items():
            label = tv.replace('dom_', '').title()
            d4_rows.append(results_to_row(outcome_label, label, c, s, p, n, r2))

    # ==================================================================
    # Save Table 8: Excel with 4 sheets
    # ==================================================================
    print("\n" + "=" * 70)
    print("SAVING TABLE 8: Use-Intention Results")
    print("=" * 70)

    table_path = os.path.join(OUTPUT_DIR, 'Table_8_UseIntention.xlsx')

    d1_df = pd.DataFrame(d1_rows)
    d2_df = pd.DataFrame(d2_rows)
    d3_df = pd.DataFrame(d3_rows)
    d4_df = pd.DataFrame(d4_rows)

    try:
        import openpyxl
        from openpyxl.styles import Font, Alignment, Border, Side
        from openpyxl.utils import get_column_letter

        wb = openpyxl.Workbook()

        def write_design_sheet(wb, sheet_name, data_df, title, is_first=False):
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
            prev_outcome = None
            for _, data_row in data_df.iterrows():
                curr_outcome = data_row.get('Outcome', '')
                # Add separator between outcome groups
                if prev_outcome is not None and curr_outcome != prev_outcome and curr_outcome != '':
                    row += 1  # blank row
                prev_outcome = curr_outcome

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

        write_design_sheet(wb, 'D1_Simultaneous',
                          d1_df,
                          'D1: Full Sample, All 4 Use Types Simultaneously (ref=non-adopter)',
                          is_first=True)
        write_design_sheet(wb, 'D2_OneAtATime',
                          d2_df,
                          'D2: Full Sample, Each Use Type Separately (ref=non-adopter)')
        write_design_sheet(wb, 'D3_AdoptersOnly',
                          d3_df,
                          'D3: Adopters Only, All 4 Use Types Simultaneously')
        write_design_sheet(wb, 'D4_DominantPurpose',
                          d4_df,
                          'D4: Dominant Purpose Groups vs Non-Adopters')

        wb.save(table_path)
        print(f"  Saved -> {table_path}")

    except ImportError:
        with pd.ExcelWriter(table_path) as writer:
            d1_df.to_excel(writer, sheet_name='D1_Simultaneous', index=False)
            d2_df.to_excel(writer, sheet_name='D2_OneAtATime', index=False)
            d3_df.to_excel(writer, sheet_name='D3_AdoptersOnly', index=False)
            d4_df.to_excel(writer, sheet_name='D4_DominantPurpose', index=False)
        print(f"  Saved -> {table_path}")

    # ==================================================================
    # Coefficient plot (D2 one-at-a-time, most interpretable)
    # ==================================================================
    print("\n" + "=" * 70)
    print("SAVING COEFFICIENT PLOT")
    print("=" * 70)

    coefficient_plot(
        coef_plot_data,
        title='PMDS Use-Intention Effects by Outcome (D2: One-at-a-Time)',
        figsize=(12, 10),
        save_path=os.path.join(FIGURES_DIR, 'coefplot_use_intention.png'),
    )

    # ==================================================================
    # Summary table
    # ==================================================================
    print("\n" + "=" * 70)
    print("SUMMARY: Significant results (p < 0.10)")
    print("=" * 70)

    for design_name, design_df in [('D1', d1_df), ('D2', d2_df),
                                     ('D3', d3_df), ('D4', d4_df)]:
        sig_rows = design_df[
            design_df['p-value'].apply(
                lambda x: float(x) < 0.10 if x and x != '' else False
            )
        ]
        if len(sig_rows) > 0:
            print(f"\n  {design_name}:")
            for _, r in sig_rows.iterrows():
                print(f"    {r['Outcome']:20s} | {r['Use Type']:12s} | "
                      f"coef={r['Coef']:>12s} | p={r['p-value']}")

    print("\n" + "=" * 70)
    print("USE-INTENTION REGRESSIONS COMPLETE")
    print("=" * 70)


if __name__ == '__main__':
    main()
