"""
reg_05_acz_stratified.py — ACZ-stratified regressions for PMDS impact study.

Specifications:
  Part 1: Pooled with ACZ x PMDS interaction terms (3 primary outcomes)
  Part 2: Separate regressions per ACZ group (3 groups, all primary outcomes)
  Part 3: Separate regressions per individual ACZ (6 zones, top 3 outcomes)
  Part 4: Chow test for coefficient equality across ACZ groups

Output:
  - Table_7_ACZ_Stratified.xlsx  (sheets: Interactions, By ACZ Group, By Individual ACZ)
  - coefplot_acz_comparison.png
  - coefplot_diet_by_acz.png
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from scipy import stats as scipy_stats
from reg_utils import (
    run_ancova, coefficient_plot, save_table_to_excel, get_controls,
    get_acz_groups, _stars, OUTPUT_DIR, FIGURES_DIR,
)

try:
    import openpyxl
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

# ---------------------------------------------------------------------------
# Outcome definitions
# ---------------------------------------------------------------------------

PRIMARY_OUTCOMES = {
    # outcome_var: (baseline_var, label)
    'hdds_Y2R3':                    ('hdds_Y1R3',                    'HDDS'),
    'diet_healthy_score_Y2R3':      ('diet_healthy_score_Y1R3',      'Healthy Diet Score'),
    'diet_unhealthy_score_Y2R3':    ('diet_unhealthy_score_Y1R3',    'Unhealthy Diet Score'),
    'emp_participation_score_Y2R3': ('emp_participation_score_Y1R3', 'Participation Score'),
    'emp_autonomy_score_Y2R3':      ('emp_autonomy_score_Y1R3',      'Autonomy Score'),
    'emp_food_autonomy_Y2R3':       ('emp_food_autonomy_Y1R3',       'Food Autonomy'),
    'kg_has_Y2R3':                  ('kg_has_Y1R3',                  'Ag Output (kg/ha)'),
    'fruit_has_Y2R3':               ('fruit_has_Y1R3',               'Fruit Output (kg/ha)'),
    'Cropping_Intensity':           (None,                           'Cropping Intensity'),
}

TOP3_OUTCOMES = {
    'hdds_Y2R3':                    ('hdds_Y1R3',                    'HDDS'),
    'emp_participation_score_Y2R3': ('emp_participation_score_Y1R3', 'Participation Score'),
    'kg_has_Y2R3':                  ('kg_has_Y1R3',                  'Ag Output (kg/ha)'),
}

INTERACTION_OUTCOMES = {
    'hdds_Y2R3':                    ('hdds_Y1R3',                    'HDDS'),
    'emp_participation_score_Y2R3': ('emp_participation_score_Y1R3', 'Participation Score'),
    'kg_has_Y2R3':                  ('kg_has_Y1R3',                  'Ag Output (kg/ha)'),
}

TREAT = 'pmds_Y2R3'


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_treat_coef(res, treat_var):
    """Extract (coef, se, pval) for a treatment variable from results."""
    if treat_var in res.params.index:
        return (res.params[treat_var], res.bse[treat_var], res.pvalues[treat_var])
    return (np.nan, np.nan, np.nan)


def fmt_coef(c, s, p):
    """Format coefficient as 'coef*** (SE)'."""
    if np.isnan(c):
        return ''
    return f'{c:.4f}{_stars(p)}\n({s:.4f})'


def fmt_coef_cell(c, s, p):
    """Format coefficient for Excel cell: 'coef*** (SE)'."""
    if np.isnan(c):
        return ''
    return f'{c:.4f}{_stars(p)} ({s:.4f})'


def check_variation(sub_df, treat_var):
    """Check if there are both treated and control observations."""
    n_treat = sub_df[treat_var].sum()
    n_ctrl = len(sub_df) - n_treat
    return int(n_treat), int(n_ctrl)


def safe_run_ancova(df, dep_var, treat_var, baseline_var, controls,
                    fe_var='district', cluster_var='mandal', add_vars=None,
                    label=''):
    """Wrapper around run_ancova that catches errors gracefully."""
    try:
        res = run_ancova(df, dep_var, treat_var, baseline_var, controls,
                         fe_var=fe_var, cluster_var=cluster_var,
                         add_vars=add_vars)
        return res
    except Exception as e:
        print(f"  WARNING ({label}): {dep_var} failed -- {e}")
        return None


# ---------------------------------------------------------------------------
# Part 1: Pooled with ACZ x PMDS interactions
# ---------------------------------------------------------------------------

def part1_interactions(df, controls, acz_groups):
    """Pooled regressions with ACZ group x PMDS interaction terms."""
    print("\n" + "=" * 60)
    print("PART 1: POOLED WITH ACZ x PMDS INTERACTIONS")
    print("=" * 60)

    # Create ACZ group dummies
    # Map each ACZ to its group
    acz_to_group = {}
    for grp, zones in acz_groups.items():
        for z in zones:
            acz_to_group[z] = grp

    df = df.copy()
    df['acz_group'] = df['ACZ'].map(acz_to_group)

    # Create dummies (Mixed is the reference category)
    df['acz_irrigated'] = (df['acz_group'] == 'Irrigated/High').astype(float)
    df['acz_rainfed'] = (df['acz_group'] == 'Rainfed/Low').astype(float)

    # Create interaction terms
    df['pmds_x_irrigated'] = df[TREAT] * df['acz_irrigated']
    df['pmds_x_rainfed'] = df[TREAT] * df['acz_rainfed']

    print(f"\nACZ group distribution:")
    for grp in ['Irrigated/High', 'Mixed', 'Rainfed/Low']:
        sub = df[df['acz_group'] == grp]
        n_t, n_c = check_variation(sub, TREAT)
        print(f"  {grp}: N={len(sub)}, treated={n_t}, control={n_c}")

    interaction_vars = ['acz_irrigated', 'acz_rainfed',
                        'pmds_x_irrigated', 'pmds_x_rainfed']

    results_rows = []
    interaction_results = {}

    for dep_var, (baseline_var, label) in INTERACTION_OUTCOMES.items():
        print(f"\n--- {label} ({dep_var}) ---")

        res = safe_run_ancova(
            df, dep_var, TREAT, baseline_var, controls,
            fe_var='district', cluster_var='mandal',
            add_vars=interaction_vars,
            label=f'Interaction: {label}'
        )

        if res is not None:
            interaction_results[dep_var] = res
            # Extract main effect and interaction coefficients
            for var_name in [TREAT, 'pmds_x_irrigated', 'pmds_x_rainfed']:
                c, s, p = extract_treat_coef(res, var_name)
                results_rows.append({
                    'Outcome': label,
                    'Variable': var_name,
                    'Coef (SE)': fmt_coef_cell(c, s, p),
                    'p-value': f'{p:.4f}' if not np.isnan(p) else '',
                    'N': int(res.nobs),
                    'R²': f'{res.rsquared:.4f}',
                })

            # Joint F-test for interaction terms
            try:
                r_matrix = np.zeros((2, len(res.params)))
                param_names = list(res.params.index)
                idx_irr = param_names.index('pmds_x_irrigated')
                idx_rain = param_names.index('pmds_x_rainfed')
                r_matrix[0, idx_irr] = 1
                r_matrix[1, idx_rain] = 1
                f_test = res.f_test(r_matrix)
                f_stat = float(f_test.fvalue)
                f_pval = float(f_test.pvalue)
                print(f"  Joint F-test (interactions=0): F={f_stat:.3f}, p={f_pval:.4f}")
                results_rows.append({
                    'Outcome': label,
                    'Variable': 'Joint F-test (interactions=0)',
                    'Coef (SE)': f'F={f_stat:.3f}',
                    'p-value': f'{f_pval:.4f}',
                    'N': '', 'R²': '',
                })
            except Exception as e:
                print(f"  F-test failed: {e}")

    results_df = pd.DataFrame(results_rows)
    print(f"\nPart 1 complete: {len(interaction_results)} models estimated.")
    return results_df, interaction_results, df


# ---------------------------------------------------------------------------
# Part 2: Separate regressions per ACZ group (3 groups)
# ---------------------------------------------------------------------------

def part2_by_acz_group(df, controls, acz_groups):
    """Stratified regressions for each of the 3 ACZ groups."""
    print("\n" + "=" * 60)
    print("PART 2: SEPARATE REGRESSIONS PER ACZ GROUP")
    print("=" * 60)

    # Map ACZ to group
    acz_to_group = {}
    for grp, zones in acz_groups.items():
        for z in zones:
            acz_to_group[z] = grp

    df = df.copy()
    if 'acz_group' not in df.columns:
        df['acz_group'] = df['ACZ'].map(acz_to_group)

    results_rows = []
    group_results = {}  # {(group, outcome): result}

    for grp_name in ['Irrigated/High', 'Mixed', 'Rainfed/Low']:
        zones = acz_groups[grp_name]
        sub = df[df['ACZ'].isin(zones)].copy()
        n_t, n_c = check_variation(sub, TREAT)
        print(f"\n{'='*40}")
        print(f"ACZ Group: {grp_name}")
        print(f"  N={len(sub)}, treated={n_t}, control={n_c}")
        print(f"  Zones: {zones}")

        if n_t < 10:
            print(f"  *** UNDERPOWERED: N_treated={n_t} < 10 ***")

        # Check how many districts are in this group
        n_districts = sub['district'].nunique() if 'district' in sub.columns else 0
        n_mandals = sub['mandal'].nunique() if 'mandal' in sub.columns else 0
        print(f"  Districts: {n_districts}, Mandals: {n_mandals}")

        # No district FE within ACZ subsets
        use_fe = None

        for dep_var, (baseline_var, label) in PRIMARY_OUTCOMES.items():
            # Check if outcome column exists
            if dep_var not in sub.columns:
                print(f"  Skipping {dep_var}: column not found")
                continue

            res = safe_run_ancova(
                sub, dep_var, TREAT, baseline_var, controls,
                fe_var=use_fe, cluster_var='mandal',
                label=f'{grp_name}: {label}'
            )

            if res is not None:
                group_results[(grp_name, dep_var)] = res
                c, s, p = extract_treat_coef(res, TREAT)
                power_note = '(underpowered)' if n_t < 10 else ''
                results_rows.append({
                    'ACZ Group': grp_name,
                    'Outcome': label,
                    'Coef (SE)': fmt_coef_cell(c, s, p),
                    'p-value': f'{p:.4f}' if not np.isnan(p) else '',
                    'N': int(res.nobs),
                    'N_treated': n_t,
                    'N_control': n_c,
                    'R²': f'{res.rsquared:.4f}',
                    'Note': power_note,
                })
            else:
                results_rows.append({
                    'ACZ Group': grp_name,
                    'Outcome': label,
                    'Coef (SE)': 'FAILED',
                    'p-value': '',
                    'N': len(sub),
                    'N_treated': n_t,
                    'N_control': n_c,
                    'R²': '',
                    'Note': '',
                })

    results_df = pd.DataFrame(results_rows)
    print(f"\nPart 2 complete: {len(group_results)} models estimated.")
    return results_df, group_results


# ---------------------------------------------------------------------------
# Part 3: Separate regressions per individual ACZ (6 zones)
# ---------------------------------------------------------------------------

def part3_by_individual_acz(df, controls):
    """Stratified regressions for each of the 6 individual ACZs."""
    print("\n" + "=" * 60)
    print("PART 3: SEPARATE REGRESSIONS PER INDIVIDUAL ACZ")
    print("=" * 60)

    acz_zones = [
        'North Coastal Zone', 'Godavari Zone', 'High Altitude Zone',
        'Krishna Zone', 'Southern Zone', 'Scarce rainfall zone',
    ]

    results_rows = []
    acz_results = {}  # {(acz, outcome): result}

    for acz in acz_zones:
        sub = df[df['ACZ'] == acz].copy()
        n_t, n_c = check_variation(sub, TREAT)
        n_districts = sub['district'].nunique() if 'district' in sub.columns else 0
        n_mandals = sub['mandal'].nunique() if 'mandal' in sub.columns else 0

        print(f"\n{'='*40}")
        print(f"ACZ: {acz}")
        print(f"  N={len(sub)}, treated={n_t}, control={n_c}")
        print(f"  Districts: {n_districts}, Mandals: {n_mandals}")

        underpowered = len(sub) < 100 or n_t < 10
        if underpowered:
            print(f"  *** FLAGGED: small sample (N={len(sub)}, treated={n_t}) ***")

        # No district FE within individual ACZ
        use_fe = None

        for dep_var, (baseline_var, label) in TOP3_OUTCOMES.items():
            if dep_var not in sub.columns:
                print(f"  Skipping {dep_var}: column not found")
                continue

            if n_t < 5 or n_c < 5:
                print(f"  Skipping {dep_var}: insufficient variation "
                      f"(treated={n_t}, control={n_c})")
                results_rows.append({
                    'ACZ': acz,
                    'Outcome': label,
                    'Coef (SE)': 'Insufficient N',
                    'p-value': '',
                    'N': len(sub),
                    'N_treated': n_t,
                    'N_control': n_c,
                    'R²': '',
                    'Note': 'underpowered',
                })
                continue

            res = safe_run_ancova(
                sub, dep_var, TREAT, baseline_var, controls,
                fe_var=use_fe, cluster_var='mandal',
                label=f'{acz}: {label}'
            )

            if res is not None:
                acz_results[(acz, dep_var)] = res
                c, s, p = extract_treat_coef(res, TREAT)
                note = 'underpowered' if underpowered else ''
                results_rows.append({
                    'ACZ': acz,
                    'Outcome': label,
                    'Coef (SE)': fmt_coef_cell(c, s, p),
                    'p-value': f'{p:.4f}' if not np.isnan(p) else '',
                    'N': int(res.nobs),
                    'N_treated': n_t,
                    'N_control': n_c,
                    'R²': f'{res.rsquared:.4f}',
                    'Note': note,
                })
            else:
                results_rows.append({
                    'ACZ': acz,
                    'Outcome': label,
                    'Coef (SE)': 'FAILED',
                    'p-value': '',
                    'N': len(sub),
                    'N_treated': n_t,
                    'N_control': n_c,
                    'R²': '',
                    'Note': '',
                })

    results_df = pd.DataFrame(results_rows)
    print(f"\nPart 3 complete: {len(acz_results)} models estimated.")
    return results_df, acz_results


# ---------------------------------------------------------------------------
# Part 4: Chow test for coefficient equality
# ---------------------------------------------------------------------------

def part4_chow_test(df, controls, acz_groups):
    """Test whether PMDS coefficient differs between irrigated vs rainfed groups.

    Approach: Use the pooled interaction model from Part 1.
    The F-test on the interaction term (pmds_x_rainfed vs pmds_x_irrigated)
    tests coefficient equality.

    Also implement a manual Chow-type test by comparing SSR from pooled vs
    group-specific models.
    """
    print("\n" + "=" * 60)
    print("PART 4: CHOW TEST FOR COEFFICIENT EQUALITY")
    print("=" * 60)

    acz_to_group = {}
    for grp, zones in acz_groups.items():
        for z in zones:
            acz_to_group[z] = grp

    df = df.copy()
    if 'acz_group' not in df.columns:
        df['acz_group'] = df['ACZ'].map(acz_to_group)

    # Focus on HDDS
    dep_var = 'hdds_Y2R3'
    baseline_var = 'hdds_Y1R3'

    print(f"\nOutcome: HDDS ({dep_var})")

    # --- Method 1: F-test on interaction terms in pooled model ---
    print("\nMethod 1: F-test on interaction terms (pooled model)")

    df['acz_irrigated'] = (df['acz_group'] == 'Irrigated/High').astype(float)
    df['acz_rainfed'] = (df['acz_group'] == 'Rainfed/Low').astype(float)
    df['pmds_x_irrigated'] = df[TREAT] * df['acz_irrigated']
    df['pmds_x_rainfed'] = df[TREAT] * df['acz_rainfed']

    interaction_vars = ['acz_irrigated', 'acz_rainfed',
                        'pmds_x_irrigated', 'pmds_x_rainfed']

    res_pooled = safe_run_ancova(
        df, dep_var, TREAT, baseline_var, controls,
        fe_var='district', cluster_var='mandal',
        add_vars=interaction_vars,
        label='Chow: pooled interaction'
    )

    chow_results = {}

    if res_pooled is not None:
        try:
            param_names = list(res_pooled.params.index)

            # Test: pmds_x_irrigated = pmds_x_rainfed = 0 (joint)
            r_matrix = np.zeros((2, len(res_pooled.params)))
            idx_irr = param_names.index('pmds_x_irrigated')
            idx_rain = param_names.index('pmds_x_rainfed')
            r_matrix[0, idx_irr] = 1
            r_matrix[1, idx_rain] = 1

            f_test = res_pooled.f_test(r_matrix)
            f_stat = float(f_test.fvalue)
            f_pval = float(f_test.pvalue)
            print(f"  Joint test (all interactions = 0): F={f_stat:.3f}, p={f_pval:.4f}")
            chow_results['joint_F'] = f_stat
            chow_results['joint_p'] = f_pval

            # Test: pmds_x_irrigated - pmds_x_rainfed = 0
            # (does irrigated differ from rainfed?)
            r_diff = np.zeros((1, len(res_pooled.params)))
            r_diff[0, idx_irr] = 1
            r_diff[0, idx_rain] = -1

            f_diff = res_pooled.f_test(r_diff)
            f_stat_diff = float(f_diff.fvalue)
            f_pval_diff = float(f_diff.pvalue)
            print(f"  Irrigated vs Rainfed difference: F={f_stat_diff:.3f}, "
                  f"p={f_pval_diff:.4f}")
            chow_results['diff_F'] = f_stat_diff
            chow_results['diff_p'] = f_pval_diff

        except Exception as e:
            print(f"  F-test failed: {e}")

    # --- Method 2: Manual Chow test (SSR comparison) ---
    print("\nMethod 2: Manual Chow test (SSR comparison)")

    # Pooled model without interactions
    import statsmodels.api as sm

    all_vars_base = [TREAT, baseline_var] + controls
    all_cols = [dep_var] + all_vars_base + ['district', 'mandal', 'acz_group']
    reg_df = df[all_cols].dropna().copy()

    # Pooled SSR
    y_pooled = reg_df[dep_var]
    X_pooled_parts = [reg_df[all_vars_base]]
    fe_dummies = pd.get_dummies(reg_df['district'], prefix='district',
                                drop_first=True, dtype=float)
    X_pooled_parts.append(fe_dummies)
    X_pooled = sm.add_constant(pd.concat(X_pooled_parts, axis=1))
    res_p = sm.OLS(y_pooled, X_pooled).fit()
    ssr_pooled = res_p.ssr
    n_pooled = int(res_p.nobs)
    k_pooled = len(res_p.params)

    # Group-specific SSR
    ssr_groups = 0
    n_groups_total = 0
    k_single = None

    for grp_name in ['Irrigated/High', 'Mixed', 'Rainfed/Low']:
        sub = reg_df[reg_df['acz_group'] == grp_name]
        y_g = sub[dep_var]
        X_g = sm.add_constant(sub[all_vars_base])
        try:
            res_g = sm.OLS(y_g, X_g).fit()
            ssr_groups += res_g.ssr
            n_groups_total += int(res_g.nobs)
            if k_single is None:
                k_single = len(res_g.params)
        except Exception as e:
            print(f"  Group {grp_name} OLS failed: {e}")

    if k_single is not None:
        n_groups = 3
        # Chow F = [(SSR_pooled - SSR_groups) / ((n_groups - 1) * k)] /
        #           [SSR_groups / (N - n_groups * k)]
        numerator_df = (n_groups - 1) * k_single
        denominator_df = n_groups_total - n_groups * k_single

        if denominator_df > 0:
            f_chow = ((ssr_pooled - ssr_groups) / numerator_df) / \
                     (ssr_groups / denominator_df)
            p_chow = 1 - scipy_stats.f.cdf(f_chow, numerator_df, denominator_df)
            print(f"  Chow F-statistic: {f_chow:.3f}")
            print(f"  df: ({numerator_df}, {denominator_df})")
            print(f"  p-value: {p_chow:.4f}")
            chow_results['chow_F'] = f_chow
            chow_results['chow_p'] = p_chow
        else:
            print("  Insufficient degrees of freedom for Chow test.")

    return chow_results


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def make_figures(group_results, acz_results):
    """Generate coefficient comparison plots."""
    print("\n" + "=" * 60)
    print("GENERATING FIGURES")
    print("=" * 60)

    os.makedirs(FIGURES_DIR, exist_ok=True)

    # --- Figure 1: PMDS coefficient by ACZ group for HDDS ---
    hdds_var = 'hdds_Y2R3'
    coef_dict = {}
    for grp in ['Irrigated/High', 'Mixed', 'Rainfed/Low']:
        key = (grp, hdds_var)
        if key in group_results:
            res = group_results[key]
            c, s, p = extract_treat_coef(res, TREAT)
            coef_dict[grp] = (c, s, p)

    # Also add individual ACZ results
    for acz in ['North Coastal Zone', 'Godavari Zone', 'High Altitude Zone',
                'Krishna Zone', 'Southern Zone', 'Scarce rainfall zone']:
        key = (acz, hdds_var)
        if key in acz_results:
            res = acz_results[key]
            c, s, p = extract_treat_coef(res, TREAT)
            # Shorten label
            short = acz.replace(' Zone', '').replace(' zone', '')
            coef_dict[f'  {short}'] = (c, s, p)

    if coef_dict:
        save_path = os.path.join(FIGURES_DIR, 'coefplot_acz_comparison.png')
        coefficient_plot(
            coef_dict,
            title='PMDS Effect on HDDS by ACZ Group/Zone',
            figsize=(10, 7),
            save_path=save_path,
        )

    # --- Figure 2: Diet outcomes by ACZ group ---
    diet_vars = {
        'hdds_Y2R3': 'HDDS',
        'diet_healthy_score_Y2R3': 'Healthy Score',
        'diet_unhealthy_score_Y2R3': 'Unhealthy Score',
    }

    diet_coef_dict = {}
    for grp in ['Irrigated/High', 'Mixed', 'Rainfed/Low']:
        for dvar, dlabel in diet_vars.items():
            key = (grp, dvar)
            if key in group_results:
                res = group_results[key]
                c, s, p = extract_treat_coef(res, TREAT)
                diet_coef_dict[f'{grp}: {dlabel}'] = (c, s, p)

    if diet_coef_dict:
        save_path = os.path.join(FIGURES_DIR, 'coefplot_diet_by_acz.png')
        coefficient_plot(
            diet_coef_dict,
            title='PMDS Effect on Diet Outcomes by ACZ Group',
            figsize=(10, 8),
            save_path=save_path,
        )


# ---------------------------------------------------------------------------
# Excel output
# ---------------------------------------------------------------------------

def save_to_excel(interactions_df, group_df, acz_df, chow_results):
    """Save all results to Table_7_ACZ_Stratified.xlsx."""
    print("\n" + "=" * 60)
    print("SAVING TABLE 7")
    print("=" * 60)

    output_path = os.path.join(OUTPUT_DIR, 'Table_7_ACZ_Stratified.xlsx')

    if HAS_OPENPYXL:
        from openpyxl.styles import Font, Alignment, Border, Side

        wb = openpyxl.Workbook()

        # --- Sheet 1: Interactions ---
        ws1 = wb.active
        ws1.title = 'Interactions'
        _write_sheet(ws1, interactions_df, 'Part 1: Pooled with ACZ x PMDS Interactions')

        # --- Sheet 2: By ACZ Group ---
        ws2 = wb.create_sheet('By ACZ Group')
        _write_sheet(ws2, group_df, 'Part 2: Stratified by ACZ Group')

        # --- Sheet 3: By Individual ACZ ---
        ws3 = wb.create_sheet('By Individual ACZ')
        _write_sheet(ws3, acz_df, 'Part 3: Stratified by Individual ACZ')

        # --- Sheet 4: Chow Test ---
        if chow_results:
            ws4 = wb.create_sheet('Chow Test')
            ws4.cell(row=1, column=1, value='Chow Test Results').font = Font(
                bold=True, size=13)
            row = 3
            for key, val in chow_results.items():
                ws4.cell(row=row, column=1, value=key)
                ws4.cell(row=row, column=2, value=f'{val:.4f}')
                row += 1

        wb.save(output_path)
        print(f"  Saved -> {output_path}")
    else:
        # Fallback: use pandas ExcelWriter
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            interactions_df.to_excel(writer, sheet_name='Interactions', index=False)
            group_df.to_excel(writer, sheet_name='By ACZ Group', index=False)
            acz_df.to_excel(writer, sheet_name='By Individual ACZ', index=False)
        print(f"  Saved -> {output_path}")


def _write_sheet(ws, df, title):
    """Write a DataFrame to an openpyxl worksheet with formatting."""
    from openpyxl.styles import Font, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    bold = Font(bold=True)
    thin_border = Border(bottom=Side(style='thin'))

    ws.cell(row=1, column=1, value=title).font = Font(bold=True, size=13)
    start_row = 3

    # Headers
    for j, col in enumerate(df.columns, start=1):
        cell = ws.cell(row=start_row, column=j, value=col)
        cell.font = bold
        cell.border = thin_border
        cell.alignment = Alignment(horizontal='center')

    # Data
    for i, (_, row) in enumerate(df.iterrows(), start=start_row + 1):
        for j, val in enumerate(row, start=1):
            cell = ws.cell(row=i, column=j, value=val)
            if j > 1:
                cell.alignment = Alignment(horizontal='center')

    # Auto-width
    for j in range(1, len(df.columns) + 1):
        col_letter = get_column_letter(j)
        max_len = max(
            len(str(ws.cell(row=r, column=j).value or ''))
            for r in range(start_row, start_row + len(df) + 2)
        )
        ws.column_dimensions[col_letter].width = min(max_len + 4, 45)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("ACZ-STRATIFIED REGRESSIONS")
    print("=" * 60)

    # Load data
    data_path = os.path.join(OUTPUT_DIR, 'reg_analysis_data.pkl')
    df = pd.read_pickle(data_path)
    print(f"\nLoaded data: {df.shape[0]} rows, {df.shape[1]} columns")

    controls = get_controls()
    acz_groups = get_acz_groups()

    # Check ACZ column
    if 'ACZ' not in df.columns:
        print("ERROR: 'ACZ' column not found in data.")
        print(f"Available columns: {sorted(df.columns.tolist())}")
        return

    print(f"\nACZ distribution:")
    acz_counts = df['ACZ'].value_counts()
    for acz, count in acz_counts.items():
        n_t = df.loc[df['ACZ'] == acz, TREAT].sum()
        pct_t = n_t / count * 100 if count > 0 else 0
        print(f"  {acz}: {count} ({pct_t:.0f}% PMDS)")

    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Part 1: Pooled with interactions
    interactions_df, interaction_results, df_with_groups = part1_interactions(
        df, controls, acz_groups)

    # Part 2: By ACZ group
    group_df, group_results = part2_by_acz_group(
        df_with_groups, controls, acz_groups)

    # Part 3: By individual ACZ
    acz_df, acz_results = part3_by_individual_acz(df, controls)

    # Part 4: Chow test
    chow_results = part4_chow_test(df, controls, acz_groups)

    # Save Excel
    save_to_excel(interactions_df, group_df, acz_df, chow_results)

    # Generate figures
    make_figures(group_results, acz_results)

    print("\n" + "=" * 60)
    print("ALL DONE")
    print("=" * 60)


if __name__ == '__main__':
    main()
