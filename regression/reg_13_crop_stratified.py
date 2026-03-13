"""
reg_13_crop_stratified.py — Paddy vs Non-Paddy stratified regressions.

Splits the sample by PMDS crop type and reruns key input/cost specifications:
  - Paddy subsample: all non-PMDS + PMDS farmers who grew paddy
  - Non-paddy subsample: all non-PMDS + PMDS farmers who did NOT grow paddy

Also runs pooled interaction specification (pmds_Y2R3 x pmds_crop_paddy).

Output:
  - Table_13_Crop_Stratified.xlsx (sheets: Stratified, Interactions)
  - coefplot_crop_stratified.png
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from reg_utils import (
    run_ancova, coefficient_plot, save_table_to_excel, get_controls,
    ihs_transform, ihs_interpret, _stars,
    INPUT_OUTCOMES, OUTPUT_DIR, FIGURES_DIR,
)
import statsmodels.api as sm

try:
    import openpyxl
    from openpyxl.styles import Font, Alignment
    from openpyxl.utils import get_column_letter
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TREAT_VAR = 'pmds_Y2R3'

# Key specs to stratify (from reg_09 inputs and reg_11 CoC)
STRAT_SPECS = {
    # spec_id: (dep_var_stem, label, var_type)
    'D1':  ('hired_labor_cost_Rs',    'Hired Labor Cost (Rs)',     'ihs'),
    'D3':  ('own_total_persondays',   'Own Labor (person-days)',   'ihs'),
    'D4':  ('fertilizer_cost',        'Fertilizer Cost (Rs)',      'ihs'),
    'D5':  ('pesticide_cost',         'Pesticide Cost (Rs)',       'ihs'),
    'D6':  ('herbicide_cost',         'Herbicide Cost (Rs)',       'ihs'),
    'D7':  ('bio_input_count',        'Bio-Input Count (0-5)',     'level'),
    'D8':  ('machinery_total_cost',   'Machinery Cost (Rs)',       'ihs'),
    'D9':  ('seed_cost',              'Seed Cost (Rs)',            'ihs'),
    'D10': ('total_input_cost',       'Total Input Cost (Rs)',     'ihs'),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_dep_var(stem, round_suffix, var_type, df):
    """Construct dependent variable column, applying IHS if needed."""
    if var_type == 'ihs':
        level_col = f'{stem}_{round_suffix}'
        ihs_col = f'ihs_{stem}_{round_suffix}'
        if ihs_col not in df.columns and level_col in df.columns:
            df[ihs_col] = ihs_transform(df[level_col])
        return ihs_col if ihs_col in df.columns else level_col
    elif var_type == 'ihs_pa':
        pa_col = f'{stem}_{round_suffix}_pa'
        ihs_col = f'ihs_{stem}_{round_suffix}_pa'
        if ihs_col not in df.columns and pa_col in df.columns:
            df[ihs_col] = ihs_transform(df[pa_col])
        return ihs_col
    else:
        return f'{stem}_{round_suffix}'


def get_baseline_var(stem, var_type, df):
    """Get baseline variable column name."""
    if var_type == 'ihs':
        level_col = f'{stem}_Y1R3'
        ihs_col = f'ihs_{stem}_Y1R3'
        if level_col in df.columns:
            if ihs_col not in df.columns:
                df[ihs_col] = ihs_transform(df[level_col])
            return ihs_col
    elif var_type == 'ihs_pa':
        pa_col = f'{stem}_Y1R3_pa'
        ihs_col = f'ihs_{stem}_Y1R3_pa'
        if pa_col in df.columns:
            if ihs_col not in df.columns:
                df[ihs_col] = ihs_transform(df[pa_col])
            return ihs_col
    else:
        col = f'{stem}_Y1R3'
        if col in df.columns:
            return col
    return None


def extract_treat_coef(res, var_name=None):
    """Extract treatment coefficient, SE, and p-value."""
    if var_name is None:
        var_name = TREAT_VAR
    if var_name in res.params.index:
        return (res.params[var_name],
                res.bse[var_name],
                res.pvalues[var_name])
    return np.nan, np.nan, np.nan


# ---------------------------------------------------------------------------
# Part 1: Stratified regressions
# ---------------------------------------------------------------------------

def run_stratified(df, controls):
    """Run each spec on paddy and non-paddy subsamples."""

    # Define subsamples
    paddy_mask = (df[TREAT_VAR] == 0) | (df['pmds_crop_paddy'] == 1)
    nonpaddy_mask = (df[TREAT_VAR] == 0) | (df['pmds_crop_paddy'] == 0)

    df_paddy = df[paddy_mask].copy()
    df_nonpaddy = df[nonpaddy_mask].copy()

    n_pmds_paddy = (df_paddy[TREAT_VAR] == 1).sum()
    n_pmds_nonpaddy = (df_nonpaddy[TREAT_VAR] == 1).sum()
    n_ctrl = (df[TREAT_VAR] == 0).sum()

    print(f"  Paddy subsample:     N={len(df_paddy)} "
          f"(PMDS={n_pmds_paddy}, Control={n_ctrl})")
    print(f"  Non-paddy subsample: N={len(df_nonpaddy)} "
          f"(PMDS={n_pmds_nonpaddy}, Control={n_ctrl})")

    # Remove crop dummies from controls for stratified regressions
    # (they're collinear within strata)
    strat_controls = [c for c in controls
                      if not c.startswith('pmds_crop_')]

    rows = []
    coefs_paddy = {}
    coefs_nonpaddy = {}

    for spec_id, (stem, label, var_type) in STRAT_SPECS.items():
        dep_col = get_dep_var(stem, 'Y2R3', var_type, df)
        bl_col = get_baseline_var(stem, var_type, df)

        if dep_col is None or dep_col not in df.columns:
            print(f"\n  {spec_id}: SKIPPED -- '{dep_col}' not found")
            continue
        if bl_col is not None and bl_col not in df.columns:
            bl_col = None

        print(f"\n  --- {spec_id}: {label} ---")

        # Paddy subsample
        try:
            # Ensure IHS columns exist in subsample
            get_dep_var(stem, 'Y2R3', var_type, df_paddy)
            get_baseline_var(stem, var_type, df_paddy)
            res_p = run_ancova(df_paddy, dep_col, TREAT_VAR, bl_col, strat_controls)
            cp, sp, pp = extract_treat_coef(res_p)
            np_p = int(res_p.nobs)
            r2_p = res_p.rsquared
            print(f"      Paddy:     coef={cp:+.4f}, SE={sp:.4f}, "
                  f"p={pp:.4f}{_stars(pp)}, N={np_p}")
            coefs_paddy[f'{spec_id}: {label}'] = (cp, sp, pp)
        except Exception as e:
            print(f"      Paddy: ERROR -- {e}")
            cp, sp, pp, np_p, r2_p = [np.nan] * 5

        # Non-paddy subsample
        try:
            get_dep_var(stem, 'Y2R3', var_type, df_nonpaddy)
            get_baseline_var(stem, var_type, df_nonpaddy)
            res_np = run_ancova(df_nonpaddy, dep_col, TREAT_VAR, bl_col, strat_controls)
            cnp, snp, pnp = extract_treat_coef(res_np)
            np_np = int(res_np.nobs)
            r2_np = res_np.rsquared
            print(f"      Non-paddy: coef={cnp:+.4f}, SE={snp:.4f}, "
                  f"p={pnp:.4f}{_stars(pnp)}, N={np_np}")
            coefs_nonpaddy[f'{spec_id}: {label}'] = (cnp, snp, pnp)
        except Exception as e:
            print(f"      Non-paddy: ERROR -- {e}")
            cnp, snp, pnp, np_np, r2_np = [np.nan] * 5

        rows.append({
            'Spec': spec_id,
            'Outcome': label,
            'Paddy_coef': cp, 'Paddy_SE': sp, 'Paddy_p': pp,
            'Paddy_N': np_p, 'Paddy_R2': r2_p,
            'NonPaddy_coef': cnp, 'NonPaddy_SE': snp, 'NonPaddy_p': pnp,
            'NonPaddy_N': np_np, 'NonPaddy_R2': r2_np,
        })

    strat_df = pd.DataFrame(rows)
    return strat_df, coefs_paddy, coefs_nonpaddy


# ---------------------------------------------------------------------------
# Part 2: Interaction specification (pooled)
# ---------------------------------------------------------------------------

def run_interactions(df, controls):
    """Run pooled regressions with pmds x paddy interaction."""

    # Remove individual crop dummies; we'll add paddy interaction manually
    int_controls = [c for c in controls
                    if not c.startswith('pmds_crop_')]

    rows = []
    print()

    for spec_id, (stem, label, var_type) in STRAT_SPECS.items():
        dep_col = get_dep_var(stem, 'Y2R3', var_type, df)
        bl_col = get_baseline_var(stem, var_type, df)

        if dep_col is None or dep_col not in df.columns:
            continue
        if bl_col is not None and bl_col not in df.columns:
            bl_col = None

        # Create interaction term
        df['pmds_x_paddy'] = df[TREAT_VAR] * df['pmds_crop_paddy']

        # Run ANCOVA with interaction via add_vars
        try:
            res = run_ancova(df, dep_col, TREAT_VAR, bl_col, int_controls,
                             add_vars=['pmds_crop_paddy', 'pmds_x_paddy'])

            c_main, s_main, p_main = extract_treat_coef(res, TREAT_VAR)
            c_int, s_int, p_int = extract_treat_coef(res, 'pmds_x_paddy')
            n = int(res.nobs)

            # Paddy effect = main + interaction
            c_paddy_total = c_main + c_int

            print(f"  {spec_id}: {label}")
            print(f"      PMDS (non-paddy base): {c_main:+.4f} (p={p_main:.4f}{_stars(p_main)})")
            print(f"      PMDS x Paddy:          {c_int:+.4f} (p={p_int:.4f}{_stars(p_int)})")
            print(f"      Total paddy effect:     {c_paddy_total:+.4f}")

            rows.append({
                'Spec': spec_id,
                'Outcome': label,
                'PMDS_coef': c_main, 'PMDS_SE': s_main, 'PMDS_p': p_main,
                'PMDSxPaddy_coef': c_int, 'PMDSxPaddy_SE': s_int, 'PMDSxPaddy_p': p_int,
                'Paddy_total_effect': c_paddy_total,
                'N': n,
            })
        except Exception as e:
            print(f"  {spec_id}: ERROR -- {e}")

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("CROP-STRATIFIED REGRESSIONS (Paddy vs Non-Paddy) — reg_13")
    print("=" * 70)

    data_path = os.path.join(OUTPUT_DIR, 'reg_analysis_data.pkl')
    df = pd.read_pickle(data_path)
    print(f"\nLoaded data: {df.shape[0]} rows, {df.shape[1]} columns")

    controls = get_controls()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Sample composition
    pmds = df[df[TREAT_VAR] == 1]
    print(f"\nPMDS adopters: {len(pmds)}")
    print(f"  Paddy growers:     {pmds['pmds_crop_paddy'].sum()} "
          f"({100*pmds['pmds_crop_paddy'].mean():.0f}%)")
    print(f"  Non-paddy:         {(pmds['pmds_crop_paddy'] == 0).sum()} "
          f"({100*(pmds['pmds_crop_paddy'] == 0).mean():.0f}%)")

    # ==================================================================
    # Part 1: Stratified regressions
    # ==================================================================
    print("\n" + "=" * 70)
    print("PART 1: Stratified Regressions (separate subsamples)")
    print("=" * 70)

    strat_df, coefs_paddy, coefs_nonpaddy = run_stratified(df, controls)

    # ==================================================================
    # Part 2: Interaction specification
    # ==================================================================
    print("\n" + "=" * 70)
    print("PART 2: Pooled Interaction (pmds_Y2R3 x pmds_crop_paddy)")
    print("=" * 70)

    interact_df = run_interactions(df, controls)

    # ==================================================================
    # Summary
    # ==================================================================
    print("\n" + "=" * 70)
    print("SUMMARY: Significant Differences by Crop Type")
    print("=" * 70)

    if len(interact_df) > 0:
        sig_int = interact_df[interact_df['PMDSxPaddy_p'] < 0.10]
        if len(sig_int) > 0:
            print("\n  Significant interactions (p < 0.10):")
            for _, r in sig_int.iterrows():
                print(f"    {r['Spec']}: {r['Outcome']}")
                print(f"      Interaction: {r['PMDSxPaddy_coef']:+.4f} "
                      f"(p={r['PMDSxPaddy_p']:.4f}{_stars(r['PMDSxPaddy_p'])})")
        else:
            print("\n  No significant paddy interactions at p < 0.10")

    print("\n  --- Stratified Comparison ---")
    print(f"  {'Spec':<6s} {'Outcome':<30s} {'Paddy coef':>12s} {'p':>8s} "
          f"{'NonPaddy coef':>14s} {'p':>8s}")
    print("  " + "-" * 82)
    for _, r in strat_df.iterrows():
        p_str = f"{r['Paddy_p']:.4f}" if pd.notna(r['Paddy_p']) else "   ."
        np_str = f"{r['NonPaddy_p']:.4f}" if pd.notna(r['NonPaddy_p']) else "   ."
        c_p = f"{r['Paddy_coef']:+.4f}" if pd.notna(r['Paddy_coef']) else "      ."
        c_np = f"{r['NonPaddy_coef']:+.4f}" if pd.notna(r['NonPaddy_coef']) else "      ."
        stars_p = _stars(r['Paddy_p']) if pd.notna(r['Paddy_p']) else ''
        stars_np = _stars(r['NonPaddy_p']) if pd.notna(r['NonPaddy_p']) else ''
        print(f"  {r['Spec']:<6s} {r['Outcome']:<30s} {c_p:>12s}{stars_p:<4s} "
              f"{p_str:>8s} {c_np:>14s}{stars_np:<4s} {np_str:>8s}")

    # ==================================================================
    # Save results
    # ==================================================================
    print("\n" + "=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)

    table_path = os.path.join(OUTPUT_DIR, 'Table_13_Crop_Stratified.xlsx')

    if HAS_OPENPYXL:
        with pd.ExcelWriter(table_path, engine='openpyxl') as writer:
            strat_df.to_excel(writer, sheet_name='Stratified', index=False)
            if len(interact_df) > 0:
                interact_df.to_excel(writer, sheet_name='Interactions', index=False)

        wb = openpyxl.load_workbook(table_path)
        for ws in wb.worksheets:
            bold_font = Font(bold=True)
            for cell in ws[1]:
                cell.font = bold_font
                cell.alignment = Alignment(horizontal='center')
            for col_idx in range(1, ws.max_column + 1):
                col_letter = get_column_letter(col_idx)
                max_len = max(
                    len(str(ws.cell(row=r, column=col_idx).value or ''))
                    for r in range(1, min(ws.max_row + 1, 50))
                )
                ws.column_dimensions[col_letter].width = min(max_len + 3, 35)
        wb.save(table_path)
    else:
        with pd.ExcelWriter(table_path) as writer:
            strat_df.to_excel(writer, sheet_name='Stratified', index=False)
            if len(interact_df) > 0:
                interact_df.to_excel(writer, sheet_name='Interactions', index=False)

    print(f"  Saved -> {table_path}")

    # Coefficient plot: side-by-side paddy vs non-paddy
    if coefs_paddy and coefs_nonpaddy:
        try:
            # Build combined dict with suffixed labels
            combined = {}
            for key in coefs_paddy:
                combined[f'{key} [Paddy]'] = coefs_paddy[key]
            for key in coefs_nonpaddy:
                combined[f'{key} [Non-Paddy]'] = coefs_nonpaddy[key]

            fig_path = os.path.join(FIGURES_DIR, 'coefplot_crop_stratified.png')
            coefficient_plot(
                combined,
                title='PMDS Effect on Inputs: Paddy vs Non-Paddy',
                save_path=fig_path,
            )
            print(f"  Saved figure -> {fig_path}")
        except Exception as e:
            print(f"  Figure error: {e}")

    print("\n" + "=" * 70)
    print("CROP-STRATIFIED REGRESSIONS COMPLETE (reg_13)")
    print("=" * 70)


if __name__ == '__main__':
    main()
