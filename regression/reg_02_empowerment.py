"""
reg_02_empowerment.py -- Women's Empowerment regressions (Family B) for PMDS impact study.

Specifications:
  B1: Participation score (ANCOVA)
  B2: Autonomy score (ANCOVA)
  B3: Food autonomy (ANCOVA)
  B4: Domain-specific participation LPMs (7 regressions, BH-corrected)
  B1-cohort: Participation score by adoption cohort

Outputs:
  Table 4 -> output/Table_4_Empowerment_ANCOVA.xlsx  (sheets: Main, Domains, Cohort)
  Coefficient plot -> output/figures/coefplot_empowerment.png

Run:  python reg_02_empowerment.py   (from the regression/ directory)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from reg_utils import *
from reg_utils import _stars

# ============================================================================
# Constants
# ============================================================================

TABLE_PATH = os.path.join(OUTPUT_DIR, 'Table_4_Empowerment_ANCOVA.xlsx')
COEFPLOT_PATH = os.path.join(FIGURES_DIR, 'coefplot_empowerment.png')


def main():
    print("=" * 60)
    print("WOMEN'S EMPOWERMENT REGRESSIONS (Family B)")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    df = pd.read_pickle(os.path.join(OUTPUT_DIR, 'reg_analysis_data.pkl'))
    print(f"\nLoaded data: {df.shape[0]} rows x {df.shape[1]} columns")
    controls = get_controls()

    # Quick check that key variables exist
    agg_vars = ['emp_participation_score', 'emp_autonomy_score', 'emp_food_autonomy']
    for v in agg_vars:
        for suffix in ['_Y1R3', '_Y2R3']:
            col = v + suffix
            n_valid = df[col].notna().sum() if col in df.columns else 0
            print(f"  {col}: {n_valid} non-missing")

    # ------------------------------------------------------------------
    # B1: Participation score
    # ------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("B1: Participation Score (ANCOVA)")
    print("-" * 60)

    res_b1 = run_ancova(
        df,
        dep_var='emp_participation_score_Y2R3',
        treat_var='pmds_Y2R3',
        baseline_var='emp_participation_score_Y1R3',
        controls=controls,
    )

    # ------------------------------------------------------------------
    # B2: Autonomy score
    # ------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("B2: Autonomy Score (ANCOVA)")
    print("-" * 60)

    res_b2 = run_ancova(
        df,
        dep_var='emp_autonomy_score_Y2R3',
        treat_var='pmds_Y2R3',
        baseline_var='emp_autonomy_score_Y1R3',
        controls=controls,
    )

    # ------------------------------------------------------------------
    # B3: Food autonomy
    # ------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("B3: Food Autonomy (ANCOVA)")
    print("-" * 60)

    res_b3 = run_ancova(
        df,
        dep_var='emp_food_autonomy_Y2R3',
        treat_var='pmds_Y2R3',
        baseline_var='emp_food_autonomy_Y1R3',
        controls=controls,
    )

    # ------------------------------------------------------------------
    # B4: Domain-specific participation LPMs (7 regressions)
    # ------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("B4: Domain-Specific Participation LPMs")
    print("-" * 60)

    domain_results = {}
    domain_pvals = {}

    for domain in EMP_DOMAINS:
        dep = f'emp_{domain}_participate_Y2R3'
        base = f'emp_{domain}_participate_Y1R3'

        # Check columns exist
        if dep not in df.columns:
            print(f"  WARNING: {dep} not found in data, skipping.")
            continue
        if base not in df.columns:
            print(f"  WARNING: {base} not found in data, using no baseline.")
            base = None

        res = run_ancova(
            df,
            dep_var=dep,
            treat_var='pmds_Y2R3',
            baseline_var=base,
            controls=controls,
        )
        domain_results[domain] = res

        # Extract treatment p-value
        if 'pmds_Y2R3' in res.params.index:
            domain_pvals[domain] = res.pvalues['pmds_Y2R3']

    # BH correction across 7 domain p-values
    print("\n  Benjamini-Hochberg correction across domains:")
    if domain_pvals:
        bh_results = bh_correction(domain_pvals)
        for domain, (orig_p, adj_p, sig) in bh_results.items():
            sig_str = "SIGNIFICANT" if sig else ""
            print(f"    {domain:12s}  p_raw={orig_p:.4f}  p_adj={adj_p:.4f}  {sig_str}")
    else:
        bh_results = {}
        print("    No valid domain p-values to correct.")

    # ------------------------------------------------------------------
    # B1-cohort: Participation score by adoption cohort
    # ------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("B1-cohort: Participation Score by Adoption Cohort")
    print("-" * 60)

    cohort_vars = ['is_new_adopter', 'is_continuing', 'is_dropper']
    missing_cohort = [v for v in cohort_vars if v not in df.columns]
    if missing_cohort:
        print(f"  WARNING: Missing cohort variables: {missing_cohort}")
        res_cohort = None
    else:
        res_cohort = run_ancova(
            df,
            dep_var='emp_participation_score_Y2R3',
            treat_var=cohort_vars,
            baseline_var='emp_participation_score_Y1R3',
            controls=controls,
        )

    # ==================================================================
    # Table 4: Excel output
    # ==================================================================
    print("\n" + "=" * 60)
    print("Saving Table 4: Empowerment ANCOVA")
    print("=" * 60)

    # --- Sheet 1: Main (B1-B3) ---
    main_table = format_regression_table(
        results_list=[res_b1, res_b2, res_b3],
        dep_var_names=[
            'Participation Score',
            'Autonomy Score',
            'Food Autonomy',
        ],
        model_names=['B1: Participation', 'B2: Autonomy', 'B3: Food Autonomy'],
    )

    # --- Sheet 2: Domains (B4 with BH-corrected p-values) ---
    domain_rows = []
    for domain in EMP_DOMAINS:
        if domain not in domain_results:
            continue
        res = domain_results[domain]
        tv = 'pmds_Y2R3'
        if tv not in res.params.index:
            continue
        coef = res.params[tv]
        se = res.bse[tv]
        raw_p = res.pvalues[tv]
        adj_p = bh_results[domain][1] if domain in bh_results else np.nan
        sig_bh = bh_results[domain][2] if domain in bh_results else False
        n = int(res.nobs)
        r2 = res.rsquared

        domain_rows.append({
            'Domain': domain,
            'Coef': f'{coef:.4f}{_stars(raw_p)}',
            'SE': f'({se:.4f})',
            'p (raw)': f'{raw_p:.4f}',
            'p (BH-adj)': f'{adj_p:.4f}',
            'BH Sig (5%)': 'Yes' if sig_bh else 'No',
            'N': n,
            'R-squared': f'{r2:.4f}',
        })
    domains_table = pd.DataFrame(domain_rows)

    # --- Sheet 3: Cohort (B1-cohort) ---
    if res_cohort is not None:
        cohort_table = format_regression_table(
            results_list=[res_cohort],
            dep_var_names=['Participation Score (cohort)'],
            model_names=['B1-cohort'],
        )
    else:
        cohort_table = pd.DataFrame({'Note': ['Cohort variables not available']})

    # Write all sheets to one Excel file
    os.makedirs(os.path.dirname(TABLE_PATH), exist_ok=True)
    if HAS_OPENPYXL:
        import openpyxl
        from openpyxl.styles import Font, Alignment, Border, Side
        from openpyxl.utils import get_column_letter

        wb = openpyxl.Workbook()

        # Helper to write a DataFrame to a worksheet
        def write_sheet(wb, sheet_name, table_df, title_text):
            if sheet_name == 'Sheet':
                ws = wb.active
                ws.title = sheet_name
            else:
                ws = wb.create_sheet(title=sheet_name)

            bold = Font(bold=True)
            thin_border = Border(bottom=Side(style='thin'))

            row_offset = 1
            ws.cell(row=1, column=1, value=title_text).font = Font(bold=True, size=13)
            row_offset = 3

            # Headers
            for j, col in enumerate(table_df.columns, start=1):
                cell = ws.cell(row=row_offset, column=j, value=col)
                cell.font = bold
                cell.border = thin_border
                cell.alignment = Alignment(horizontal='center')

            # Data
            for i, (_, row) in enumerate(table_df.iterrows(), start=row_offset + 1):
                for j, val in enumerate(row, start=1):
                    cell = ws.cell(row=i, column=j, value=val)
                    if j > 1:
                        cell.alignment = Alignment(horizontal='center')

            # Auto-width
            for j in range(1, len(table_df.columns) + 1):
                col_letter = get_column_letter(j)
                max_len = max(
                    len(str(ws.cell(row=r, column=j).value or ''))
                    for r in range(row_offset, row_offset + len(table_df) + 1)
                )
                ws.column_dimensions[col_letter].width = min(max_len + 4, 40)

        write_sheet(wb, 'Main', main_table, 'Table 4: Empowerment ANCOVA (B1-B3)')
        write_sheet(wb, 'Domains', domains_table,
                    'Table 4: Domain-Specific Participation (B4, BH-corrected)')
        write_sheet(wb, 'Cohort', cohort_table,
                    'Table 4: Participation Score by Adoption Cohort')

        # Remove default sheet if extra
        if 'Sheet' in wb.sheetnames and 'Main' in wb.sheetnames:
            del wb['Sheet']

        wb.save(TABLE_PATH)
        print(f"  Saved Table 4 -> {TABLE_PATH}")
    else:
        with pd.ExcelWriter(TABLE_PATH, engine='openpyxl') as writer:
            main_table.to_excel(writer, sheet_name='Main', index=False)
            domains_table.to_excel(writer, sheet_name='Domains', index=False)
            cohort_table.to_excel(writer, sheet_name='Cohort', index=False)
        print(f"  Saved Table 4 -> {TABLE_PATH}")

    # ==================================================================
    # Coefficient plot: B1-B3 + 7 domain coefficients
    # ==================================================================
    print("\n" + "=" * 60)
    print("Saving Coefficient Plot")
    print("=" * 60)

    coef_dict = {}

    # B1-B3 aggregate scores
    agg_labels = {
        'B1: Participation Score': res_b1,
        'B2: Autonomy Score': res_b2,
        'B3: Food Autonomy': res_b3,
    }
    for label, res in agg_labels.items():
        tv = 'pmds_Y2R3'
        if tv in res.params.index:
            coef_dict[label] = (
                res.params[tv],
                res.bse[tv],
                res.pvalues[tv],
            )

    # Domain-specific coefficients
    for domain in EMP_DOMAINS:
        if domain not in domain_results:
            continue
        res = domain_results[domain]
        tv = 'pmds_Y2R3'
        if tv in res.params.index:
            label = f'{domain.replace("_", " ").title()}'
            coef_dict[label] = (
                res.params[tv],
                res.bse[tv],
                res.pvalues[tv],
            )

    coefficient_plot(
        coef_dict,
        title="Women's Empowerment: PMDS Treatment Effects",
        figsize=(10, 7),
        save_path=COEFPLOT_PATH,
    )

    # ==================================================================
    # Summary
    # ==================================================================
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    for label, res in [('B1: Participation', res_b1),
                       ('B2: Autonomy', res_b2),
                       ('B3: Food Autonomy', res_b3)]:
        tv = 'pmds_Y2R3'
        if tv in res.params.index:
            coef = res.params[tv]
            p = res.pvalues[tv]
            print(f"  {label:30s}  coef={coef:+.4f}  p={p:.4f}{_stars(p)}")

    if domain_pvals:
        n_raw_sig = sum(1 for p in domain_pvals.values() if p < 0.05)
        n_bh_sig = sum(1 for v in bh_results.values() if v[2])
        print(f"\n  Domain LPMs: {n_raw_sig}/7 raw-significant, "
              f"{n_bh_sig}/7 BH-significant at 5%")

    if res_cohort is not None:
        print("\n  Cohort effects on participation score:")
        for cv in cohort_vars:
            if cv in res_cohort.params.index:
                coef = res_cohort.params[cv]
                p = res_cohort.pvalues[cv]
                print(f"    {cv:20s}  coef={coef:+.4f}  p={p:.4f}{_stars(p)}")

    print("\nDone.")


if __name__ == '__main__':
    main()
