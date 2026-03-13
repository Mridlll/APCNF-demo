"""
reg_11_pmds_coc.py -- PMDS Cost of Cultivation Analysis.

Systematically tests how PMDS (Pre-Monsoon Dry Sowing) affects Cost of
Cultivation components.  Dry sowing means farmers sow seeds before monsoon
rains, which should affect land preparation, weed pressure, nutrient timing,
and ultimately total input costs.

Hypotheses:
  A. Cost Reduction — machinery, herbicide, fertilizer, pesticide
  B. Cost Increase / Ambiguous — seed, hired labor, own labor
  C. Net Effect — total input cost (level and per-acre)

Design: ANCOVA (Y2R3 outcome ~ pmds_Y2R3 + Y1R3 baseline + controls + district FE)
        Cluster-robust SEs at mandal level.

Output:
  - Console summary with 4 sections
  - regression/output/Table_11_PMDS_CoC.xlsx
  - regression/output/figures/coefplot_pmds_coc.png

Run:  python regression/reg_11_pmds_coc.py   (from project root)
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from reg_utils import (
    run_ancova, coefficient_plot, save_table_to_excel, get_controls,
    bh_correction, ihs_transform, _stars,
    ihs_interpret, format_ihs_interpretation,
    INPUT_OUTCOMES, OUTPUT_DIR, FIGURES_DIR,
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

# Section A: Cost Reduction Hypotheses (PMDS should REDUCE these)
COST_REDUCTION_SPECS = {
    'A1':  ('machinery_total_cost', 'Machinery/Land Prep Cost',   'ihs',    'reduce'),
    'A1a': ('machinery_total_cost', 'Machinery Cost / acre',      'ihs_pa', 'reduce'),
    'A2':  ('herbicide_cost',       'Herbicide/Weed Mgmt Cost',   'ihs',    'reduce'),
    'A2a': ('herbicide_cost',       'Herbicide Cost / acre',      'ihs_pa', 'reduce'),
    'A3':  ('fertilizer_cost',      'Fertilizer Cost',            'ihs',    'reduce'),
    'A3a': ('fertilizer_cost',      'Fertilizer Cost / acre',     'ihs_pa', 'reduce'),
    'A4':  ('pesticide_cost',       'Pesticide Cost',             'ihs',    'reduce'),
    'A4a': ('pesticide_cost',       'Pesticide Cost / acre',      'ihs_pa', 'reduce'),
    'A5':  ('chemical_cost',        'Chemical Cost (aggregate)',   'ihs',    'reduce'),
    'A5a': ('chemical_cost',        'Chemical Cost / acre',       'ihs_pa', 'reduce'),
}

# Section B: Cost Increase / Ambiguous Hypotheses
COST_AMBIG_SPECS = {
    'B1':  ('seed_cost',            'Seed Cost',                  'ihs',    'ambiguous'),
    'B1a': ('seed_cost',            'Seed Cost / acre',           'ihs_pa', 'ambiguous'),
    'B2':  ('hired_labor_cost_Rs',  'Hired Labor Cost',           'ihs',    'ambiguous'),
    'B2a': ('hired_labor_cost_Rs',  'Hired Labor Cost / acre',    'ihs_pa', 'ambiguous'),
    'B3':  ('own_total_persondays', 'Own Labor (person-days)',     'ihs',    'ambiguous'),
}

# Section C: Net Effect
NET_EFFECT_SPECS = {
    'C1':  ('total_input_cost',     'Total Input Cost',           'ihs',    'reduce'),
    'C1a': ('total_input_cost',     'Total Input Cost / acre',    'ihs_pa', 'reduce'),
}

# Combine all specs for iteration
ALL_SPECS = {}
ALL_SPECS.update(COST_REDUCTION_SPECS)
ALL_SPECS.update(COST_AMBIG_SPECS)
ALL_SPECS.update(NET_EFFECT_SPECS)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_dep_var(stem, round_suffix, var_type, df):
    """Construct dependent variable column name; create ihs_pa inline if needed."""
    if var_type == 'ihs':
        return f'{stem}_{round_suffix}_ihs'
    elif var_type == 'ihs_pa':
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


def extract_treat_coef(res, treat_var=TREAT_VAR):
    """Extract (coef, se, pval) for the treatment variable."""
    if treat_var in res.params.index:
        return (res.params[treat_var], res.bse[treat_var], res.pvalues[treat_var])
    return (np.nan, np.nan, np.nan)


def results_to_row(spec_id, label, c, s, p, n, r2, hyp_direction):
    """Format a single result into a dict for the summary DataFrame."""
    if np.isnan(c):
        return {
            'Spec': spec_id, 'Outcome': label,
            'PMDS_coef': '', 'SE': '', 'p_value': '', 'Stars': '',
            'N': '', 'R2': '',
            'Hypothesis_Direction': hyp_direction, 'Confirmed': '',
        }

    stars = _stars(p)

    # Determine if hypothesis is confirmed
    if hyp_direction == 'reduce':
        confirmed = 'Yes' if c < 0 and p < 0.10 else ('Direction ok' if c < 0 else 'No')
    elif hyp_direction == 'increase':
        confirmed = 'Yes' if c > 0 and p < 0.10 else ('Direction ok' if c > 0 else 'No')
    else:
        confirmed = 'Positive' if c > 0 else 'Negative'
        if p < 0.10:
            confirmed += ' (sig.)'

    return {
        'Spec': spec_id,
        'Outcome': label,
        'PMDS_coef': round(c, 4),
        'SE': round(s, 4),
        'p_value': round(p, 4),
        'Stars': stars,
        'N': int(n),
        'R2': round(r2, 4),
        'Hypothesis_Direction': hyp_direction,
        'Confirmed': confirmed,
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

    ws.cell(row=1, column=1, value=title).font = Font(bold=True, size=13)
    row = 3

    for j, col in enumerate(data_df.columns, 1):
        c = ws.cell(row=row, column=j, value=col)
        c.font = bold
        c.border = thin_border
        c.alignment = Alignment(horizontal='center')
    row += 1

    for _, data_row in data_df.iterrows():
        for j, val in enumerate(data_row, 1):
            cell = ws.cell(row=row, column=j, value=val)
            if j > 1:
                cell.alignment = Alignment(horizontal='center')
        row += 1

    for col_idx in range(1, len(data_df.columns) + 1):
        col_letter = get_column_letter(col_idx)
        max_len = 0
        for r in range(1, ws.max_row + 1):
            val = ws.cell(row=r, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[col_letter].width = min(max_len + 4, 40)


def run_section(df, specs, section_name, controls):
    """Run ANCOVA regressions for a set of specs. Returns list of result rows
    and a dict of (coef, se, pval) for coefficient plotting."""
    rows = []
    coef_dict = {}

    print(f"\n{'=' * 70}")
    print(f"  {section_name}")
    print(f"{'=' * 70}")

    for spec_id, (stem, label, var_type, hyp_dir) in specs.items():
        dep_col = get_dep_var(stem, 'Y2R3', var_type, df)
        bl_col = get_baseline_var(stem, var_type, df)

        if dep_col is None or dep_col not in df.columns:
            print(f"\n  {spec_id} ({label}): SKIPPED -- dep var '{dep_col}' not found")
            rows.append(results_to_row(spec_id, label,
                                       np.nan, np.nan, np.nan, np.nan, np.nan,
                                       hyp_dir))
            continue

        if bl_col is not None and bl_col not in df.columns:
            print(f"\n  {spec_id} ({label}): WARNING -- baseline '{bl_col}' not found, "
                  f"running without baseline")
            bl_col = None

        print(f"\n  --- {spec_id}: {label} ---")
        print(f"      dep={dep_col}, baseline={bl_col}, type={var_type}")

        try:
            res = run_ancova(df, dep_col, TREAT_VAR, bl_col, controls)
            c, s, p = extract_treat_coef(res)
            n = int(res.nobs)
            r2 = res.rsquared

            rows.append(results_to_row(spec_id, label, c, s, p, n, r2, hyp_dir))
            coef_dict[f'{spec_id}: {label}'] = (c, s, p)

        except Exception as e:
            print(f"      ERROR: {e}")
            rows.append(results_to_row(spec_id, label,
                                       np.nan, np.nan, np.nan, np.nan, np.nan,
                                       hyp_dir))

    return rows, coef_dict


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("PMDS COST OF CULTIVATION ANALYSIS -- reg_11")
    print("=" * 70)

    # ==================================================================
    # Load Data
    # ==================================================================
    data_path = os.path.join(OUTPUT_DIR, 'reg_analysis_data.pkl')
    df = pd.read_pickle(data_path)
    print(f"\nLoaded data: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Treatment: {TREAT_VAR} -- "
          f"treated={int((df[TREAT_VAR]==1).sum())}, "
          f"control={int((df[TREAT_VAR]==0).sum())}")

    controls = get_controls()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Quick check: which outcome variables exist?
    print(f"\n  --- Variable Availability Check ---")
    for spec_id, (stem, label, var_type, _) in ALL_SPECS.items():
        dep_col = get_dep_var(stem, 'Y2R3', var_type, df)
        bl_col = get_baseline_var(stem, var_type, df)
        dep_ok = dep_col is not None and dep_col in df.columns
        bl_ok = bl_col is not None and bl_col in df.columns
        print(f"  {spec_id:<5s} {label:<30s}  dep={'OK' if dep_ok else 'MISSING':<8s} "
              f"baseline={'OK' if bl_ok else 'MISSING':<8s}")

    all_rows = []
    all_coefs = {}

    # ==================================================================
    # SECTION 1: Cost Reduction Hypotheses
    # ==================================================================
    rows_a, coefs_a = run_section(
        df, COST_REDUCTION_SPECS,
        "SECTION 1: Cost Reduction Hypotheses (PMDS should REDUCE these)",
        controls,
    )
    all_rows.extend(rows_a)
    all_coefs.update(coefs_a)

    # ==================================================================
    # SECTION 2: Cost Increase / Ambiguous Hypotheses
    # ==================================================================
    rows_b, coefs_b = run_section(
        df, COST_AMBIG_SPECS,
        "SECTION 2: Cost Increase / Ambiguous Hypotheses",
        controls,
    )
    all_rows.extend(rows_b)
    all_coefs.update(coefs_b)

    # ==================================================================
    # SECTION 3: Net Effect
    # ==================================================================
    rows_c, coefs_c = run_section(
        df, NET_EFFECT_SPECS,
        "SECTION 3: Net Effect",
        controls,
    )
    all_rows.extend(rows_c)
    all_coefs.update(coefs_c)

    # ==================================================================
    # SECTION 4: Summary Table
    # ==================================================================
    summary_df = pd.DataFrame(all_rows)

    print(f"\n{'=' * 70}")
    print(f"  SECTION 4: Summary Table")
    print(f"{'=' * 70}")

    print(f"\n  {'Spec':<6s} {'Outcome':<30s} {'Coef':>10s} {'SE':>10s} "
          f"{'p-val':>8s} {'N':>6s} {'R2':>7s} {'Hyp':>10s} {'Confirmed':>15s}")
    print(f"  {'-'*110}")

    for _, row in summary_df.iterrows():
        coef_str = f"{row['PMDS_coef']:.4f}" if row['PMDS_coef'] != '' else '---'
        se_str = f"{row['SE']:.4f}" if row['SE'] != '' else '---'
        p_str = f"{row['p_value']:.4f}" if row['p_value'] != '' else '---'
        n_str = str(row['N']) if row['N'] != '' else '---'
        r2_str = f"{row['R2']:.4f}" if row['R2'] != '' else '---'
        stars = row.get('Stars', '')

        print(f"  {row['Spec']:<6s} {row['Outcome']:<30s} "
              f"{coef_str:>10s}{stars:<3s} {se_str:>10s} {p_str:>8s} "
              f"{n_str:>6s} {r2_str:>7s} {row['Hypothesis_Direction']:>10s} "
              f"{row['Confirmed']:>15s}")

    # ==================================================================
    # BH FDR Correction (across all primary level specs, excluding per-acre)
    # ==================================================================
    print(f"\n{'=' * 70}")
    print(f"  Benjamini-Hochberg FDR Correction")
    print(f"{'=' * 70}")

    bh_pvals = {}
    for _, row in summary_df.iterrows():
        if row['p_value'] != '' and not row['Outcome'].endswith('/ acre'):
            bh_pvals[f"{row['Spec']}: {row['Outcome']}"] = float(row['p_value'])

    bh_rows = []
    if len(bh_pvals) >= 2:
        bh_results = bh_correction(bh_pvals)
        print(f"\n  Testing {len(bh_pvals)} primary specifications:")
        for lab, (orig_p, adj_p, sig) in bh_results.items():
            sig_str = 'YES' if sig else 'no'
            print(f"    {lab:<45s}: p={orig_p:.4f} -> q={adj_p:.4f}  [{sig_str}]")
            bh_rows.append({
                'Specification': lab,
                'Original p': round(orig_p, 4),
                'BH-adjusted q': round(adj_p, 4),
                'Significant (q<0.05)': sig_str,
            })
    else:
        print("  Not enough valid p-values for BH correction")

    bh_df = pd.DataFrame(bh_rows) if bh_rows else pd.DataFrame()

    # ==================================================================
    # Interpretation Summary
    # ==================================================================
    print(f"\n{'=' * 70}")
    print(f"  Interpretation Summary")
    print(f"{'=' * 70}")

    sig_reduce = [r for r in all_rows
                  if r['p_value'] != '' and float(r['p_value']) < 0.10
                  and r['PMDS_coef'] != '' and float(r['PMDS_coef']) < 0]
    sig_increase = [r for r in all_rows
                    if r['p_value'] != '' and float(r['p_value']) < 0.10
                    and r['PMDS_coef'] != '' and float(r['PMDS_coef']) > 0]
    not_sig = [r for r in all_rows
               if r['p_value'] != '' and float(r['p_value']) >= 0.10]

    print(f"\n  Significant cost REDUCTIONS (p < 0.10): {len(sig_reduce)}")
    for r in sig_reduce:
        print(f"    {r['Spec']}: {r['Outcome']} (coef={r['PMDS_coef']:.4f}, "
              f"p={r['p_value']:.4f})")

    print(f"\n  Significant cost INCREASES (p < 0.10): {len(sig_increase)}")
    for r in sig_increase:
        print(f"    {r['Spec']}: {r['Outcome']} (coef={r['PMDS_coef']:.4f}, "
              f"p={r['p_value']:.4f})")

    print(f"\n  Not significant (p >= 0.10): {len(not_sig)}")
    for r in not_sig:
        coef_val = r['PMDS_coef']
        direction = '+' if coef_val != '' and float(str(coef_val)) > 0 else '-'
        print(f"    {r['Spec']}: {r['Outcome']} ({direction}, p={r['p_value']:.4f})")

    # ==================================================================
    # IHS Interpretation: Back-Transformed Effects
    # ==================================================================
    print(f"\n{'=' * 70}")
    print(f"  IHS Back-Transformation: Interpretable Effects")
    print(f"{'=' * 70}")

    control_mask = df[TREAT_VAR] == 0
    interp_rows = []

    for spec_id, (stem, label, var_type, hyp_dir) in ALL_SPECS.items():
        if var_type not in ('ihs', 'ihs_pa'):
            continue

        # Get level variable for control mean
        if var_type == 'ihs':
            level_col = f'{stem}_Y2R3'
        else:  # ihs_pa
            level_col = f'{stem}_Y2R3_pa'

        if level_col not in df.columns:
            continue

        ctrl_mean = df.loc[control_mask, level_col].mean()
        if np.isnan(ctrl_mean) or ctrl_mean == 0:
            continue

        # Find coefficient from all_rows
        matching = [r for r in all_rows if r['Spec'] == spec_id and r['PMDS_coef'] != '']
        if not matching:
            continue

        c = float(matching[0]['PMDS_coef'])
        p = float(matching[0]['p_value'])

        unit = 'person-days' if 'persondays' in stem else 'Rs'
        interp = ihs_interpret(c, ctrl_mean)
        interp_str = format_ihs_interpretation(c, ctrl_mean, unit=unit)

        interp_rows.append({
            'Spec': spec_id,
            'Outcome': label,
            'IHS Coef': f"{c:.4f}{_stars(p)}",
            'Control Mean (levels)': f"{ctrl_mean:,.0f}" if unit == 'Rs' else f"{ctrl_mean:,.1f}",
            'Approx % Change': f"{interp['pct_change']:+.1f}%",
            'Implied Level Change': f"{interp['level_change']:+,.0f}" if unit == 'Rs' else f"{interp['level_change']:+,.1f}",
            'Implied Treat Mean': f"{interp['implied_treat_mean']:,.0f}" if unit == 'Rs' else f"{interp['implied_treat_mean']:,.1f}",
        })

        sig_marker = _stars(p) if p < 0.10 else ' (n.s.)'
        print(f"\n  {spec_id}: {label}{sig_marker}")
        if unit == 'Rs':
            print(f"      IHS coef = {c:.3f}, Control mean = Rs {ctrl_mean:,.0f}")
        else:
            print(f"      IHS coef = {c:.3f}, Control mean = {ctrl_mean:,.1f} {unit}")
        print(f"      -> {interp_str}")

    interp_df = pd.DataFrame(interp_rows) if interp_rows else pd.DataFrame()

    # ==================================================================
    # Save to Excel
    # ==================================================================
    print(f"\n{'=' * 70}")
    print(f"  Saving Results")
    print(f"{'=' * 70}")

    xlsx_path = os.path.join(OUTPUT_DIR, 'Table_11_PMDS_CoC.xlsx')

    if HAS_OPENPYXL:
        wb = openpyxl.Workbook()

        write_sheet(wb, 'Summary', summary_df,
                    'Table 11: PMDS Cost of Cultivation Analysis',
                    is_first=True)

        # Section-specific sheets
        section_a_df = pd.DataFrame([r for r in all_rows if r['Spec'].startswith('A')])
        section_b_df = pd.DataFrame([r for r in all_rows if r['Spec'].startswith('B')])
        section_c_df = pd.DataFrame([r for r in all_rows if r['Spec'].startswith('C')])

        if not section_a_df.empty:
            write_sheet(wb, 'Cost_Reduction', section_a_df,
                        'Section A: Cost Reduction Hypotheses')
        if not section_b_df.empty:
            write_sheet(wb, 'Cost_Ambiguous', section_b_df,
                        'Section B: Cost Increase / Ambiguous Hypotheses')
        if not section_c_df.empty:
            write_sheet(wb, 'Net_Effect', section_c_df,
                        'Section C: Net Effect on Total Input Cost')

        if not bh_df.empty:
            write_sheet(wb, 'BH_Correction', bh_df,
                        'Benjamini-Hochberg FDR Correction')

        if not interp_df.empty:
            write_sheet(wb, 'IHS_Interpretation', interp_df,
                        'IHS Back-Transformation: Interpretable Effects')

        wb.save(xlsx_path)
        print(f"  Saved -> {xlsx_path}")
    else:
        summary_df.to_excel(xlsx_path, sheet_name='Summary', index=False)
        print(f"  Saved (unformatted) -> {xlsx_path}")
        if not interp_df.empty:
            interp_df.to_excel(xlsx_path.replace('.xlsx', '_interp.xlsx'),
                              sheet_name='IHS_Interpretation', index=False)

    # ==================================================================
    # Coefficient Plot
    # ==================================================================
    if all_coefs:
        coefficient_plot(
            all_coefs,
            title='PMDS Effects on Cost of Cultivation Components (ANCOVA)',
            figsize=(12, 8),
            save_path=os.path.join(FIGURES_DIR, 'coefplot_pmds_coc.png'),
        )

    print(f"\n{'=' * 70}")
    print(f"DONE -- PMDS Cost of Cultivation Analysis complete (reg_11).")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()
