"""
reg_12_cost_disaggregation.py -- Cost Disaggregation & Cohort Analysis.

Disaggregates PMDS cost impacts by:
  1. Cohort-based temporal analysis (continuing vs new vs dropper vs never)
  2. Fertilizer type (urea, DAP, NPK, MOP, SSP, chemical aggregate)
  3. Seed source (own, purchased, certified)
  4. Machinery type (tractor, harvester, sprayer, irrigation, etc.)

Design: ANCOVA (Y2R3 outcome ~ treatment + Y1R3 baseline + controls + district FE)
        Cluster-robust SEs at mandal level.

Output:
  - regression/output/Table_12_Cost_Disaggregation.xlsx
  - regression/output/figures/cohort_cost_temporal.png
  - regression/output/figures/coefplot_fert_types.png
  - regression/output/figures/coefplot_mach_types.png

Run:  python regression/reg_12_cost_disaggregation.py   (from project root)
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

from reg_utils import (
    run_ancova, coefficient_plot, save_table_to_excel, get_controls,
    bh_correction, ihs_transform, _stars,
    ihs_interpret, format_ihs_interpretation,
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
PICKLE_Y1R3 = os.path.join(os.path.dirname(__file__), '..', 'RG_APCNF Round 3 data June 10, 2024.pkl')
PICKLE_Y2R3 = os.path.join(os.path.dirname(__file__), '..', 'APCNF Y2R3-Y3R1_WIDE_08_11_2024 (1).pkl')

FERT_TYPE_MAP = {
    1: 'urea', 2: 'map', 3: 'rock_phosphate', 4: 'sulfur',
    5: 'dap', 6: 'npk', 7: 'nps', 8: 'mop', 9: 'ssp',
    10: 'tsp', 11: 'others', 99: 'others',
}

# Key fertilizer types we run regressions on
FERT_TYPES_FOR_REG = ['urea', 'dap', 'npk', 'mop', 'ssp']

MACH_LETTER_MAP = {
    'a': 'tractor', 'b': 'powertiller', 'c': 'harvester',
    'f': 'rotavator', 'i': 'sprayer', 'j': 'manual',
    'k': 'bedmaker', 'n': 'irrigation',
}

COHORT_LABELS = ['continuing_recent', 'continuing_all', 'new_adopter', 'dropper']
COST_STEMS = ['fertilizer_cost', 'seed_cost', 'machinery_total_cost']
COST_LABELS = {
    'fertilizer_cost': 'Fertilizer Cost (Rs)',
    'seed_cost': 'Seed Cost (Rs)',
    'machinery_total_cost': 'Machinery Cost (Rs)',
}


# ---------------------------------------------------------------------------
# Data Extraction Functions
# ---------------------------------------------------------------------------

def cat_to_binary(series):
    """Convert a pandas Categorical Yes/No series to binary 0/1."""
    return series.astype(str).map({
        'Yes': 1, 'No': 0,
        'nan': np.nan, 'NaN': np.nan,
        'None': np.nan, '': np.nan,
    })


def cat_to_numeric(series):
    """Convert a pandas Categorical series to numeric (for cost columns)."""
    s = series.astype(str).replace({'nan': np.nan, 'NaN': np.nan, 'None': np.nan, '': np.nan})
    return pd.to_numeric(s, errors='coerce')


def extract_fertilizer_types(pickle_path, round_label):
    """Extract fertilizer type binary indicators from a raw pickle.

    Returns a DataFrame with HHID + fertilizer type columns for the given round.
    """
    print(f"\n  --- Extracting fertilizer types from {os.path.basename(pickle_path)} ({round_label}) ---")
    try:
        raw = pd.read_pickle(pickle_path)
    except Exception as e:
        print(f"    ERROR loading pickle: {e}")
        return pd.DataFrame()

    # Find fertilizer type columns
    fert_cols = [c for c in raw.columns if 'fert_mono_type' in c.lower()]
    print(f"    Found {len(fert_cols)} fertilizer type columns")
    if len(fert_cols) > 0:
        print(f"    Sample columns: {fert_cols[:8]}")

    # Find HHID column
    hhid_col = None
    for candidate in ['HHID', 'hhid', 'Hhid', 'HH_ID']:
        if candidate in raw.columns:
            hhid_col = candidate
            break
    if hhid_col is None:
        print("    ERROR: HHID column not found")
        return pd.DataFrame()

    result = pd.DataFrame({'HHID': raw[hhid_col].astype(str)})

    # --- Individual fertilizer type dummies ---
    # Pattern: fert_mono_type_{code}_{season}
    for code, name in FERT_TYPE_MAP.items():
        if name == 'others':
            continue
        vals = []
        for season in [1, 2]:
            col_pattern = f'fert_mono_type_{code}_{season}'
            matching = [c for c in fert_cols if c == col_pattern]
            if not matching:
                # Try case-insensitive
                matching = [c for c in fert_cols if c.lower() == col_pattern.lower()]
            if matching:
                vals.append(cat_to_binary(raw[matching[0]]))

        if vals:
            # Take max across seasons (1 if used in either season)
            combined = pd.concat(vals, axis=1).max(axis=1)
            result[f'fert_use_{name}_{round_label}'] = combined

    # --- Key specific types ---
    # urea (code 1), dap (5), npk (6), mop (8), ssp (9)
    # These should already be created above, verify
    for ft in FERT_TYPES_FOR_REG:
        col = f'fert_use_{ft}_{round_label}'
        if col in result.columns:
            print(f"    {col}: {int(result[col].sum())} households using")
        else:
            print(f"    {col}: NOT FOUND in pickle columns")

    # --- Any chemical fertilizer (codes 1-11) ---
    chem_cols = [c for c in result.columns
                 if c.startswith('fert_use_') and c.endswith(f'_{round_label}')
                 and 'any_chem' not in c and 'type_count' not in c]
    if chem_cols:
        result[f'fert_use_any_chem_{round_label}'] = result[chem_cols].max(axis=1)
        print(f"    fert_use_any_chem_{round_label}: {int(result[f'fert_use_any_chem_{round_label}'].sum())} households")
    else:
        result[f'fert_use_any_chem_{round_label}'] = np.nan

    # --- Fertilizer type count ---
    if chem_cols:
        result[f'fert_type_count_{round_label}'] = result[chem_cols].sum(axis=1)
        print(f"    fert_type_count_{round_label}: mean={result[f'fert_type_count_{round_label}'].mean():.2f}")
    else:
        result[f'fert_type_count_{round_label}'] = np.nan

    # --- FYM / organic indicator ---
    fym_cols = [c for c in fert_cols if 'fym' in c.lower() or 'organic' in c.lower()]
    if fym_cols:
        fym_vals = []
        for fc in fym_cols:
            fym_vals.append(cat_to_binary(raw[fc]))
        result[f'fym_use_{round_label}'] = pd.concat(fym_vals, axis=1).max(axis=1)
        print(f"    fym_use_{round_label}: {int(result[f'fym_use_{round_label}'].sum())} households")
    else:
        print(f"    fym_use_{round_label}: No FYM/organic columns found")

    print(f"    Final fertilizer extraction: {result.shape[1] - 1} variables for {result.shape[0]} households")
    return result


def extract_seed_sources(pickle_path, round_label):
    """Extract seed source type indicators from a raw pickle.

    Returns a DataFrame with HHID + seed source columns for the given round.
    """
    print(f"\n  --- Extracting seed sources from {os.path.basename(pickle_path)} ({round_label}) ---")
    try:
        raw = pd.read_pickle(pickle_path)
    except Exception as e:
        print(f"    ERROR loading pickle: {e}")
        return pd.DataFrame()

    # Find seed type columns
    seed_cols = [c for c in raw.columns if 'seed_type' in c.lower()]
    print(f"    Found {len(seed_cols)} seed type columns")
    if len(seed_cols) > 0:
        print(f"    Sample columns: {seed_cols[:8]}")

    # Also try sow_seed_type pattern
    sow_seed_cols = [c for c in raw.columns if 'sow_seed_type' in c.lower()]
    if sow_seed_cols:
        print(f"    Found {len(sow_seed_cols)} sow_seed_type columns")
        seed_cols = list(set(seed_cols + sow_seed_cols))

    # Find HHID column
    hhid_col = None
    for candidate in ['HHID', 'hhid', 'Hhid', 'HH_ID']:
        if candidate in raw.columns:
            hhid_col = candidate
            break
    if hhid_col is None:
        print("    ERROR: HHID column not found")
        return pd.DataFrame()

    result = pd.DataFrame({'HHID': raw[hhid_col].astype(str)})

    # Seed source codes: 1=own, 2=purchased, 3=certified
    source_map = {1: 'own', 2: 'purchased', 3: 'certified'}

    for code, name in source_map.items():
        # Pattern: newcrop_cost_sow_seed_type_{code}_{crop} or resown_cost_sow_seed_type_{code}_{crop}
        matching = [c for c in seed_cols if f'seed_type_{code}_' in c]
        if not matching:
            # Try alternate pattern
            matching = [c for c in seed_cols if f'seed_type_{code}' in c]

        if matching:
            vals = []
            for mc in matching:
                vals.append(cat_to_binary(raw[mc]))
            combined = pd.concat(vals, axis=1).max(axis=1)
            result[f'seed_{name}_{round_label}'] = combined
            print(f"    seed_{name}_{round_label}: {int(result[f'seed_{name}_{round_label}'].sum())} households "
                  f"(from {len(matching)} columns)")
        else:
            print(f"    seed_{name}_{round_label}: No matching columns found")

    # Seed source count
    seed_source_cols = [c for c in result.columns
                        if c.startswith('seed_') and c.endswith(f'_{round_label}')
                        and 'count' not in c]
    if seed_source_cols:
        result[f'seed_source_count_{round_label}'] = result[seed_source_cols].sum(axis=1)
        print(f"    seed_source_count_{round_label}: mean={result[f'seed_source_count_{round_label}'].mean():.2f}")

    print(f"    Final seed extraction: {result.shape[1] - 1} variables for {result.shape[0]} households")
    return result


def extract_machinery_types(pickle_path, round_label):
    """Extract machinery type usage and cost indicators from a raw pickle.

    Returns a DataFrame with HHID + machinery columns for the given round.
    """
    print(f"\n  --- Extracting machinery types from {os.path.basename(pickle_path)} ({round_label}) ---")
    try:
        raw = pd.read_pickle(pickle_path)
    except Exception as e:
        print(f"    ERROR loading pickle: {e}")
        return pd.DataFrame()

    # Find machinery columns
    mach_cols = [c for c in raw.columns if 'mach_hire' in c.lower()]
    print(f"    Found {len(mach_cols)} mach_hire columns")
    if len(mach_cols) > 0:
        print(f"    Sample columns: {mach_cols[:10]}")

    # Find HHID column
    hhid_col = None
    for candidate in ['HHID', 'hhid', 'Hhid', 'HH_ID']:
        if candidate in raw.columns:
            hhid_col = candidate
            break
    if hhid_col is None:
        print("    ERROR: HHID column not found")
        return pd.DataFrame()

    result = pd.DataFrame({'HHID': raw[hhid_col].astype(str)})

    for letter, mach_name in MACH_LETTER_MAP.items():
        # --- Binary: did they hire this machine type? ---
        # Try Y2R3 pattern: mach_hire_1_{letter}_y24_{season}
        # Try Y1R3 pattern: mach_hire_1_{letter}_{season}
        use_vals = []
        cost_vals = []

        for season in [1, 2]:
            # Binary columns - try multiple patterns
            bin_patterns = [
                f'mach_hire_1_{letter}_y24_{season}',
                f'mach_hire_1_{letter}_{season}',
                f'mach_hire_1_{letter.upper()}_y24_{season}',
                f'mach_hire_1_{letter.upper()}_{season}',
            ]
            for bp in bin_patterns:
                if bp in raw.columns:
                    use_vals.append(cat_to_binary(raw[bp]))
                    break
                # Case-insensitive search
                matching = [c for c in mach_cols if c.lower() == bp.lower()]
                if matching:
                    use_vals.append(cat_to_binary(raw[matching[0]]))
                    break

            # Cost columns - try multiple patterns
            cost_patterns = [
                f'mach_hire_tot_{letter}_y24_{season}',
                f'mach_hire_tot_{letter}_{season}',
                f'mach_hire_tot_{letter.upper()}_y24_{season}',
                f'mach_hire_tot_{letter.upper()}_{season}',
            ]
            for cp in cost_patterns:
                if cp in raw.columns:
                    cost_vals.append(cat_to_numeric(raw[cp]))
                    break
                matching = [c for c in mach_cols if c.lower() == cp.lower()]
                if matching:
                    cost_vals.append(cat_to_numeric(raw[matching[0]]))
                    break

        # Combine across seasons
        if use_vals:
            combined_use = pd.concat(use_vals, axis=1).max(axis=1)
            result[f'mach_use_{mach_name}_{round_label}'] = combined_use
            n_use = int(combined_use.sum()) if not combined_use.isna().all() else 0
            print(f"    mach_use_{mach_name}_{round_label}: {n_use} households")
        else:
            print(f"    mach_use_{mach_name}_{round_label}: No binary columns found")

        if cost_vals:
            combined_cost = pd.concat(cost_vals, axis=1).sum(axis=1, min_count=1)
            result[f'mach_cost_{mach_name}_{round_label}'] = combined_cost
            result[f'mach_cost_{mach_name}_{round_label}_ihs'] = ihs_transform(combined_cost)
            mean_cost = combined_cost.mean()
            print(f"    mach_cost_{mach_name}_{round_label}: mean={mean_cost:.0f}")
        else:
            print(f"    mach_cost_{mach_name}_{round_label}: No cost columns found")

    # Machine type count
    use_cols = [c for c in result.columns
                if c.startswith('mach_use_') and c.endswith(f'_{round_label}')]
    if use_cols:
        result[f'mach_type_count_{round_label}'] = result[use_cols].sum(axis=1)
        print(f"    mach_type_count_{round_label}: mean={result[f'mach_type_count_{round_label}'].mean():.2f}")

    print(f"    Final machinery extraction: {result.shape[1] - 1} variables for {result.shape[0]} households")
    return result


# ---------------------------------------------------------------------------
# Analysis Functions
# ---------------------------------------------------------------------------

def part1_cohort_analysis(df, controls):
    """Part 1: Cohort-based temporal analysis.

    Returns (descriptive_df, regression_rows, cohort_coef_dict).
    """
    print(f"\n{'=' * 70}")
    print(f"  PART 1: Cohort-Based Temporal Analysis")
    print(f"{'=' * 70}")

    all_rows = []
    coef_dict = {}

    # -------------------------------------------------------------------------
    # 1A. Descriptive statistics by cohort x round
    # -------------------------------------------------------------------------
    print(f"\n  --- 1A: Descriptive Statistics by Cohort x Round ---")

    if 'pmds_cohort' not in df.columns:
        print("    WARNING: pmds_cohort not in data -- skipping cohort analysis")
        return pd.DataFrame(), [], {}

    desc_records = []
    cohorts = ['never', 'new_adopter', 'continuing_recent', 'dropper', 'continuing_all']

    for stem in COST_STEMS:
        for rd in ['Y1R3', 'Y2R3']:
            col = f'{stem}_{rd}'
            if col not in df.columns:
                print(f"    {col}: NOT FOUND, skipping")
                continue
            for coh in cohorts:
                mask = df['pmds_cohort'] == coh
                vals = df.loc[mask, col].dropna()
                desc_records.append({
                    'Cost_Variable': COST_LABELS.get(stem, stem),
                    'Round': rd,
                    'Cohort': coh,
                    'N': len(vals),
                    'Mean': round(vals.mean(), 2) if len(vals) > 0 else np.nan,
                    'Median': round(vals.median(), 2) if len(vals) > 0 else np.nan,
                    'SD': round(vals.std(), 2) if len(vals) > 0 else np.nan,
                })

    desc_df = pd.DataFrame(desc_records)
    if not desc_df.empty:
        print(f"    Created descriptive table: {desc_df.shape[0]} rows")
        # Print a summary
        for stem in COST_STEMS:
            label = COST_LABELS.get(stem, stem)
            sub = desc_df[desc_df['Cost_Variable'] == label]
            if not sub.empty:
                print(f"\n    {label}:")
                for _, r in sub.iterrows():
                    mean_str = f"{r['Mean']:.0f}" if pd.notna(r['Mean']) else 'NA'
                    print(f"      {r['Cohort']:<20s} {r['Round']}: N={r['N']}, Mean={mean_str}")

    # -------------------------------------------------------------------------
    # 1A (continued). Cohort temporal line plot
    # -------------------------------------------------------------------------
    print(f"\n  --- 1A (continued): Cohort Temporal Line Plot ---")
    try:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        cohort_colors = {
            'never': '#999999',
            'new_adopter': '#2ca02c',
            'continuing_recent': '#1f77b4',
            'dropper': '#d62728',
            'continuing_all': '#ff7f0e',
        }
        cohort_markers = {
            'never': 'o', 'new_adopter': 's', 'continuing_recent': 'D',
            'dropper': 'X', 'continuing_all': '^',
        }

        for idx, stem in enumerate(COST_STEMS):
            ax = axes[idx]
            label = COST_LABELS.get(stem, stem)
            has_data = False

            for coh in cohorts:
                means = []
                rounds_present = []
                for rd in ['Y1R3', 'Y2R3']:
                    col = f'{stem}_{rd}'
                    if col in df.columns:
                        mask = df['pmds_cohort'] == coh
                        m = df.loc[mask, col].mean()
                        if pd.notna(m):
                            means.append(m)
                            rounds_present.append(rd)

                if len(means) == 2:
                    ax.plot(rounds_present, means,
                            marker=cohort_markers.get(coh, 'o'),
                            color=cohort_colors.get(coh, '#333333'),
                            label=coh.replace('_', ' ').title(),
                            linewidth=2, markersize=8)
                    has_data = True

            ax.set_title(label, fontsize=12, fontweight='bold')
            ax.set_xlabel('Round')
            ax.set_ylabel('Mean Cost (Rs)')
            ax.grid(True, alpha=0.3)
            if has_data:
                ax.legend(fontsize=8, loc='best')

        fig.suptitle('Cost Trajectories by PMDS Adoption Cohort', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()

        plot_path = os.path.join(FIGURES_DIR, 'cohort_cost_temporal.png')
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)
        fig.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"    Saved -> {plot_path}")
        plt.close(fig)
    except Exception as e:
        print(f"    ERROR creating cohort temporal plot: {e}")

    # -------------------------------------------------------------------------
    # 1B. Cohort interaction regressions
    # -------------------------------------------------------------------------
    print(f"\n  --- 1B: Cohort Interaction Regressions ---")

    # Create cohort dummies (reference = 'never')
    for cohort in COHORT_LABELS:
        df[f'cohort_{cohort}'] = (df['pmds_cohort'] == cohort).astype(int)

    cohort_dummies = [f'cohort_{c}' for c in COHORT_LABELS]

    for stem in COST_STEMS:
        dep_col = f'{stem}_Y2R3_ihs'
        bl_col = f'{stem}_Y1R3_ihs'
        label = COST_LABELS.get(stem, stem)

        if dep_col not in df.columns:
            print(f"    {dep_col}: NOT FOUND, skipping")
            continue

        bl_use = bl_col if bl_col in df.columns else None
        if bl_use is None:
            print(f"    WARNING: baseline {bl_col} not found, running without")

        print(f"\n    Cohort regression: {label}")
        try:
            res = run_ancova(df, dep_col, cohort_dummies, bl_use, controls)
            n = int(res.nobs)
            r2 = res.rsquared

            for cd in cohort_dummies:
                if cd in res.params.index:
                    c = res.params[cd]
                    s = res.bse[cd]
                    p = res.pvalues[cd]
                    stars = _stars(p)
                    cohort_name = cd.replace('cohort_', '')
                    row_label = f'{label} x {cohort_name}'
                    all_rows.append({
                        'Outcome': label,
                        'Cohort': cohort_name,
                        'Coef': round(c, 4),
                        'SE': round(s, 4),
                        'p_value': round(p, 4),
                        'Stars': stars,
                        'N': n,
                        'R2': round(r2, 4),
                        'Model': 'Cohort Interaction',
                    })
                    coef_dict[row_label] = (c, s, p)

        except Exception as e:
            print(f"    ERROR: {e}")

    # -------------------------------------------------------------------------
    # 1C. Dose-response (pmds_total_rounds)
    # -------------------------------------------------------------------------
    print(f"\n  --- 1C: Dose-Response (pmds_total_rounds) ---")

    if 'pmds_total_rounds' in df.columns:
        for stem in COST_STEMS:
            dep_col = f'{stem}_Y2R3_ihs'
            bl_col = f'{stem}_Y1R3_ihs'
            label = COST_LABELS.get(stem, stem)

            if dep_col not in df.columns:
                print(f"    {dep_col}: NOT FOUND, skipping")
                continue

            bl_use = bl_col if bl_col in df.columns else None

            print(f"\n    Dose-response regression: {label}")
            try:
                res = run_ancova(df, dep_col, 'pmds_total_rounds', bl_use, controls)
                n = int(res.nobs)
                r2 = res.rsquared

                if 'pmds_total_rounds' in res.params.index:
                    c = res.params['pmds_total_rounds']
                    s = res.bse['pmds_total_rounds']
                    p = res.pvalues['pmds_total_rounds']
                    stars = _stars(p)
                    all_rows.append({
                        'Outcome': label,
                        'Cohort': 'dose_response',
                        'Coef': round(c, 4),
                        'SE': round(s, 4),
                        'p_value': round(p, 4),
                        'Stars': stars,
                        'N': n,
                        'R2': round(r2, 4),
                        'Model': 'Dose-Response',
                    })
                    coef_dict[f'{label} (dose-response)'] = (c, s, p)

            except Exception as e:
                print(f"    ERROR: {e}")
    else:
        print("    WARNING: pmds_total_rounds not in data -- skipping dose-response")

    reg_df = pd.DataFrame(all_rows)
    return desc_df, reg_df, coef_dict


def part2_fertilizer_types(df, controls):
    """Part 2: Fertilizer type disaggregation.

    Returns (results_df, coef_dict, p_values_dict).
    """
    print(f"\n{'=' * 70}")
    print(f"  PART 2: Fertilizer Type Disaggregation")
    print(f"{'=' * 70}")

    all_rows = []
    coef_dict = {}
    pvals = {}

    # Identify fertilizer-related columns
    fert_binary_stems = [f'fert_use_{ft}' for ft in FERT_TYPES_FOR_REG]
    fert_binary_stems.append('fert_use_any_chem')
    count_stem = 'fert_type_count'
    fym_stem = 'fym_use'

    all_fert_stems = fert_binary_stems + [count_stem, fym_stem]

    for stem in all_fert_stems:
        dep_col = f'{stem}_Y2R3'
        bl_col = f'{stem}_Y1R3'

        if dep_col not in df.columns:
            print(f"\n    {dep_col}: NOT FOUND, skipping")
            continue

        bl_use = bl_col if bl_col in df.columns else None
        if bl_use is None:
            print(f"    WARNING: baseline {bl_col} not found, running without")

        print(f"\n    Regression: {stem}")
        try:
            res = run_ancova(df, dep_col, TREAT_VAR, bl_use, controls)
            n = int(res.nobs)
            r2 = res.rsquared

            if TREAT_VAR in res.params.index:
                c = res.params[TREAT_VAR]
                s = res.bse[TREAT_VAR]
                p = res.pvalues[TREAT_VAR]
                stars = _stars(p)

                all_rows.append({
                    'Outcome': stem,
                    'Dep_Var': dep_col,
                    'PMDS_coef': round(c, 4),
                    'SE': round(s, 4),
                    'p_value': round(p, 4),
                    'Stars': stars,
                    'N': n,
                    'R2': round(r2, 4),
                    'Baseline': bl_use or 'None',
                })
                coef_dict[stem] = (c, s, p)
                pvals[stem] = p

        except Exception as e:
            print(f"    ERROR: {e}")

    results_df = pd.DataFrame(all_rows)
    return results_df, coef_dict, pvals


def part3_seed_sources(df, controls):
    """Part 3: Seed source disaggregation.

    Returns (results_df, coef_dict, p_values_dict).
    """
    print(f"\n{'=' * 70}")
    print(f"  PART 3: Seed Source Disaggregation")
    print(f"{'=' * 70}")

    all_rows = []
    coef_dict = {}
    pvals = {}

    seed_stems = ['seed_own', 'seed_purchased', 'seed_certified', 'seed_source_count']

    for stem in seed_stems:
        dep_col = f'{stem}_Y2R3'
        bl_col = f'{stem}_Y1R3'

        if dep_col not in df.columns:
            print(f"\n    {dep_col}: NOT FOUND, skipping")
            continue

        bl_use = bl_col if bl_col in df.columns else None
        if bl_use is None:
            print(f"    WARNING: baseline {bl_col} not found, running without")

        print(f"\n    Regression: {stem}")
        try:
            res = run_ancova(df, dep_col, TREAT_VAR, bl_use, controls)
            n = int(res.nobs)
            r2 = res.rsquared

            if TREAT_VAR in res.params.index:
                c = res.params[TREAT_VAR]
                s = res.bse[TREAT_VAR]
                p = res.pvalues[TREAT_VAR]
                stars = _stars(p)

                all_rows.append({
                    'Outcome': stem,
                    'Dep_Var': dep_col,
                    'PMDS_coef': round(c, 4),
                    'SE': round(s, 4),
                    'p_value': round(p, 4),
                    'Stars': stars,
                    'N': n,
                    'R2': round(r2, 4),
                    'Baseline': bl_use or 'None',
                })
                coef_dict[stem] = (c, s, p)
                pvals[stem] = p

        except Exception as e:
            print(f"    ERROR: {e}")

    results_df = pd.DataFrame(all_rows)
    return results_df, coef_dict, pvals


def part4_machinery_types(df, controls):
    """Part 4: Machinery type disaggregation.

    Returns (results_df, coef_dict, p_values_dict).
    """
    print(f"\n{'=' * 70}")
    print(f"  PART 4: Machinery Type Disaggregation")
    print(f"{'=' * 70}")

    all_rows = []
    coef_dict = {}
    pvals = {}

    for letter, mach_name in MACH_LETTER_MAP.items():
        # --- Binary use ---
        use_dep = f'mach_use_{mach_name}_Y2R3'
        use_bl = f'mach_use_{mach_name}_Y1R3'

        if use_dep in df.columns:
            bl_use = use_bl if use_bl in df.columns else None
            if bl_use is None:
                print(f"    WARNING: baseline {use_bl} not found")

            print(f"\n    Regression: mach_use_{mach_name}")
            try:
                res = run_ancova(df, use_dep, TREAT_VAR, bl_use, controls)
                n = int(res.nobs)
                r2 = res.rsquared

                if TREAT_VAR in res.params.index:
                    c = res.params[TREAT_VAR]
                    s = res.bse[TREAT_VAR]
                    p = res.pvalues[TREAT_VAR]
                    stars = _stars(p)
                    outcome_label = f'mach_use_{mach_name}'

                    all_rows.append({
                        'Outcome': outcome_label,
                        'Type': 'Binary Use',
                        'Machine': mach_name,
                        'PMDS_coef': round(c, 4),
                        'SE': round(s, 4),
                        'p_value': round(p, 4),
                        'Stars': stars,
                        'N': n,
                        'R2': round(r2, 4),
                        'Baseline': bl_use or 'None',
                    })
                    coef_dict[f'Use: {mach_name}'] = (c, s, p)
                    pvals[f'mach_use_{mach_name}'] = p

            except Exception as e:
                print(f"    ERROR: {e}")
        else:
            print(f"\n    {use_dep}: NOT FOUND, skipping")

        # --- IHS cost ---
        cost_dep = f'mach_cost_{mach_name}_Y2R3_ihs'
        cost_bl = f'mach_cost_{mach_name}_Y1R3_ihs'

        if cost_dep in df.columns:
            bl_use = cost_bl if cost_bl in df.columns else None

            print(f"    Regression: mach_cost_{mach_name} (IHS)")
            try:
                res = run_ancova(df, cost_dep, TREAT_VAR, bl_use, controls)
                n = int(res.nobs)
                r2 = res.rsquared

                if TREAT_VAR in res.params.index:
                    c = res.params[TREAT_VAR]
                    s = res.bse[TREAT_VAR]
                    p = res.pvalues[TREAT_VAR]
                    stars = _stars(p)
                    outcome_label = f'mach_cost_{mach_name}'

                    all_rows.append({
                        'Outcome': outcome_label,
                        'Type': 'IHS Cost',
                        'Machine': mach_name,
                        'PMDS_coef': round(c, 4),
                        'SE': round(s, 4),
                        'p_value': round(p, 4),
                        'Stars': stars,
                        'N': n,
                        'R2': round(r2, 4),
                        'Baseline': bl_use or 'None',
                    })
                    coef_dict[f'Cost: {mach_name}'] = (c, s, p)
                    pvals[f'mach_cost_{mach_name}'] = p

            except Exception as e:
                print(f"    ERROR: {e}")

    # --- Machine type count ---
    count_dep = 'mach_type_count_Y2R3'
    count_bl = 'mach_type_count_Y1R3'

    if count_dep in df.columns:
        bl_use = count_bl if count_bl in df.columns else None
        print(f"\n    Regression: mach_type_count")
        try:
            res = run_ancova(df, count_dep, TREAT_VAR, bl_use, controls)
            n = int(res.nobs)
            r2 = res.rsquared

            if TREAT_VAR in res.params.index:
                c = res.params[TREAT_VAR]
                s = res.bse[TREAT_VAR]
                p = res.pvalues[TREAT_VAR]
                stars = _stars(p)

                all_rows.append({
                    'Outcome': 'mach_type_count',
                    'Type': 'Count',
                    'Machine': 'all',
                    'PMDS_coef': round(c, 4),
                    'SE': round(s, 4),
                    'p_value': round(p, 4),
                    'Stars': stars,
                    'N': n,
                    'R2': round(r2, 4),
                    'Baseline': bl_use or 'None',
                })
                coef_dict['Count: all types'] = (c, s, p)
                pvals['mach_type_count'] = p

        except Exception as e:
            print(f"    ERROR: {e}")

    results_df = pd.DataFrame(all_rows)
    return results_df, coef_dict, pvals


# ---------------------------------------------------------------------------
# Output Functions
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("COST DISAGGREGATION & COHORT ANALYSIS -- reg_12")
    print("=" * 70)

    # ==================================================================
    # Load Data
    # ==================================================================
    data_path = os.path.join(OUTPUT_DIR, 'reg_analysis_data.pkl')
    df = pd.read_pickle(data_path)
    print(f"\nLoaded reg_analysis_data: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Treatment: {TREAT_VAR} -- "
          f"treated={int((df[TREAT_VAR] == 1).sum())}, "
          f"control={int((df[TREAT_VAR] == 0).sum())}")

    controls = get_controls()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Ensure HHID is string for merges
    if 'HHID' in df.columns:
        df['HHID'] = df['HHID'].astype(str)

    # ==================================================================
    # Extract Variables from Raw Pickles
    # ==================================================================
    print(f"\n{'=' * 70}")
    print(f"  Extracting Variables from Raw Pickles")
    print(f"{'=' * 70}")

    # --- Fertilizer types ---
    fert_y1r3 = extract_fertilizer_types(PICKLE_Y1R3, 'Y1R3')
    fert_y2r3 = extract_fertilizer_types(PICKLE_Y2R3, 'Y2R3')

    if not fert_y1r3.empty:
        fert_y1r3['HHID'] = fert_y1r3['HHID'].astype(str)
        pre_n = len(df)
        df = df.merge(fert_y1r3, on='HHID', how='left')
        print(f"\n    Merged Y1R3 fertilizer types: {pre_n} -> {len(df)} rows, "
              f"added {fert_y1r3.shape[1] - 1} columns")

    if not fert_y2r3.empty:
        fert_y2r3['HHID'] = fert_y2r3['HHID'].astype(str)
        pre_n = len(df)
        df = df.merge(fert_y2r3, on='HHID', how='left')
        print(f"    Merged Y2R3 fertilizer types: {pre_n} -> {len(df)} rows, "
              f"added {fert_y2r3.shape[1] - 1} columns")

    # --- Seed sources ---
    seed_y1r3 = extract_seed_sources(PICKLE_Y1R3, 'Y1R3')
    seed_y2r3 = extract_seed_sources(PICKLE_Y2R3, 'Y2R3')

    if not seed_y1r3.empty:
        seed_y1r3['HHID'] = seed_y1r3['HHID'].astype(str)
        # Avoid re-merging HHID conflicts -- drop HHID-only overlap
        merge_cols = [c for c in seed_y1r3.columns if c not in df.columns or c == 'HHID']
        if len(merge_cols) > 1:
            df = df.merge(seed_y1r3[merge_cols], on='HHID', how='left')
            print(f"    Merged Y1R3 seed sources: added {len(merge_cols) - 1} columns")

    if not seed_y2r3.empty:
        seed_y2r3['HHID'] = seed_y2r3['HHID'].astype(str)
        merge_cols = [c for c in seed_y2r3.columns if c not in df.columns or c == 'HHID']
        if len(merge_cols) > 1:
            df = df.merge(seed_y2r3[merge_cols], on='HHID', how='left')
            print(f"    Merged Y2R3 seed sources: added {len(merge_cols) - 1} columns")

    # --- Machinery types ---
    mach_y1r3 = extract_machinery_types(PICKLE_Y1R3, 'Y1R3')
    mach_y2r3 = extract_machinery_types(PICKLE_Y2R3, 'Y2R3')

    if not mach_y1r3.empty:
        mach_y1r3['HHID'] = mach_y1r3['HHID'].astype(str)
        merge_cols = [c for c in mach_y1r3.columns if c not in df.columns or c == 'HHID']
        if len(merge_cols) > 1:
            df = df.merge(mach_y1r3[merge_cols], on='HHID', how='left')
            print(f"    Merged Y1R3 machinery types: added {len(merge_cols) - 1} columns")

    if not mach_y2r3.empty:
        mach_y2r3['HHID'] = mach_y2r3['HHID'].astype(str)
        merge_cols = [c for c in mach_y2r3.columns if c not in df.columns or c == 'HHID']
        if len(merge_cols) > 1:
            df = df.merge(mach_y2r3[merge_cols], on='HHID', how='left')
            print(f"    Merged Y2R3 machinery types: added {len(merge_cols) - 1} columns")

    print(f"\n    Final merged data: {df.shape[0]} rows, {df.shape[1]} columns")

    # ==================================================================
    # Run Parts 1-4
    # ==================================================================
    all_pvals = {}

    # Part 1: Cohort Analysis
    desc_df, cohort_reg_df, cohort_coefs = part1_cohort_analysis(df, controls)

    # Collect p-values from cohort regressions
    if not cohort_reg_df.empty and 'p_value' in cohort_reg_df.columns:
        for _, row in cohort_reg_df.iterrows():
            if pd.notna(row.get('p_value')):
                label = f"Cohort: {row.get('Outcome', '')} x {row.get('Cohort', '')}"
                all_pvals[label] = float(row['p_value'])

    # Part 2: Fertilizer Types
    fert_df, fert_coefs, fert_pvals = part2_fertilizer_types(df, controls)
    all_pvals.update({f'Fert: {k}': v for k, v in fert_pvals.items()})

    # Part 3: Seed Sources
    seed_df, seed_coefs, seed_pvals = part3_seed_sources(df, controls)
    all_pvals.update({f'Seed: {k}': v for k, v in seed_pvals.items()})

    # Part 4: Machinery Types
    mach_df, mach_coefs, mach_pvals = part4_machinery_types(df, controls)
    all_pvals.update({f'Mach: {k}': v for k, v in mach_pvals.items()})

    # ==================================================================
    # BH FDR Correction
    # ==================================================================
    print(f"\n{'=' * 70}")
    print(f"  Benjamini-Hochberg FDR Correction")
    print(f"{'=' * 70}")

    bh_rows = []
    if len(all_pvals) >= 2:
        bh_results = bh_correction(all_pvals)
        print(f"\n  Testing {len(all_pvals)} specifications:")
        for lab, (orig_p, adj_p, sig) in bh_results.items():
            sig_str = 'YES' if sig else 'no'
            print(f"    {lab:<55s}: p={orig_p:.4f} -> q={adj_p:.4f}  [{sig_str}]")
            bh_rows.append({
                'Specification': lab,
                'Original p': round(orig_p, 4),
                'BH-adjusted q': round(adj_p, 4),
                'Significant (q<0.05)': sig_str,
            })
    else:
        print(f"  Only {len(all_pvals)} p-values collected, need >=2 for BH correction")

    bh_df = pd.DataFrame(bh_rows) if bh_rows else pd.DataFrame()

    # ==================================================================
    # IHS Interpretation: Back-Transformed Effects
    # ==================================================================
    print(f"\n{'=' * 70}")
    print(f"  IHS Back-Transformation: Interpretable Effects")
    print(f"{'=' * 70}")

    control_mask = df[TREAT_VAR] == 0
    interp_rows = []

    # --- Part 1: Cohort regressions on IHS cost stems ---
    if not cohort_reg_df.empty:
        for _, row in cohort_reg_df.iterrows():
            outcome_label = row.get('Outcome', '')
            # Find the stem that matches this outcome label
            stem_match = None
            for stem, label in COST_LABELS.items():
                if label == outcome_label:
                    stem_match = stem
                    break
            if stem_match is None:
                continue

            level_col = f'{stem_match}_Y2R3'
            if level_col not in df.columns:
                continue

            ctrl_mean = df.loc[control_mask, level_col].mean()
            if np.isnan(ctrl_mean) or ctrl_mean == 0:
                continue

            c = float(row['Coef'])
            p = float(row['p_value'])
            cohort_name = row.get('Cohort', '')
            model_name = row.get('Model', '')

            interp = ihs_interpret(c, ctrl_mean)
            interp_str = format_ihs_interpretation(c, ctrl_mean, unit='Rs')

            interp_rows.append({
                'Section': f'Cohort ({model_name})',
                'Outcome': f'{outcome_label} x {cohort_name}',
                'IHS Coef': f"{c:.4f}{_stars(p)}",
                'Control Mean (levels)': f"{ctrl_mean:,.0f}",
                'Approx % Change': f"{interp['pct_change']:+.1f}%",
                'Implied Level Change': f"{interp['level_change']:+,.0f}",
                'Implied Treat Mean': f"{interp['implied_treat_mean']:,.0f}",
            })

            sig_marker = _stars(p) if p < 0.10 else ' (n.s.)'
            print(f"\n  Cohort {cohort_name}: {outcome_label}{sig_marker}")
            print(f"      IHS coef = {c:.3f}, Control mean = Rs {ctrl_mean:,.0f}")
            print(f"      -> {interp_str}")

    # --- Part 4: Machinery IHS cost regressions ---
    if not mach_df.empty:
        ihs_mach = mach_df[mach_df['Type'] == 'IHS Cost']
        for _, row in ihs_mach.iterrows():
            outcome = row.get('Outcome', '')  # e.g. 'mach_cost_tractor'
            level_col = f'{outcome}_Y2R3'
            if level_col not in df.columns:
                continue

            ctrl_mean = df.loc[control_mask, level_col].mean()
            if np.isnan(ctrl_mean) or ctrl_mean == 0:
                continue

            c = float(row['PMDS_coef'])
            p = float(row['p_value'])
            mach_name = row.get('Machine', outcome)

            interp = ihs_interpret(c, ctrl_mean)
            interp_str = format_ihs_interpretation(c, ctrl_mean, unit='Rs')

            interp_rows.append({
                'Section': 'Machinery Cost',
                'Outcome': f'{mach_name} (IHS cost)',
                'IHS Coef': f"{c:.4f}{_stars(p)}",
                'Control Mean (levels)': f"{ctrl_mean:,.0f}",
                'Approx % Change': f"{interp['pct_change']:+.1f}%",
                'Implied Level Change': f"{interp['level_change']:+,.0f}",
                'Implied Treat Mean': f"{interp['implied_treat_mean']:,.0f}",
            })

            sig_marker = _stars(p) if p < 0.10 else ' (n.s.)'
            print(f"\n  Machinery {mach_name}: IHS cost{sig_marker}")
            print(f"      IHS coef = {c:.3f}, Control mean = Rs {ctrl_mean:,.0f}")
            print(f"      -> {interp_str}")

    interp_df = pd.DataFrame(interp_rows) if interp_rows else pd.DataFrame()

    # ==================================================================
    # Save to Excel
    # ==================================================================
    print(f"\n{'=' * 70}")
    print(f"  Saving Results")
    print(f"{'=' * 70}")

    xlsx_path = os.path.join(OUTPUT_DIR, 'Table_12_Cost_Disaggregation.xlsx')

    if HAS_OPENPYXL:
        wb = openpyxl.Workbook()

        # Sheet 1: Cohort_Descriptive
        if not desc_df.empty:
            write_sheet(wb, 'Cohort_Descriptive', desc_df,
                        'Table 12A: Mean Costs by Cohort x Round',
                        is_first=True)
        else:
            write_sheet(wb, 'Cohort_Descriptive',
                        pd.DataFrame({'Note': ['No cohort descriptive data available']}),
                        'Table 12A: Mean Costs by Cohort x Round',
                        is_first=True)

        # Sheet 2: Cohort_Regression
        if not cohort_reg_df.empty:
            write_sheet(wb, 'Cohort_Regression', cohort_reg_df,
                        'Table 12B: Cohort Interaction & Dose-Response Regressions')
        else:
            write_sheet(wb, 'Cohort_Regression',
                        pd.DataFrame({'Note': ['No cohort regression results']}),
                        'Table 12B: Cohort Interaction & Dose-Response Regressions')

        # Sheet 3: Fertilizer_Types
        if not fert_df.empty:
            write_sheet(wb, 'Fertilizer_Types', fert_df,
                        'Table 12C: Fertilizer Type Disaggregation')
        else:
            write_sheet(wb, 'Fertilizer_Types',
                        pd.DataFrame({'Note': ['No fertilizer type results']}),
                        'Table 12C: Fertilizer Type Disaggregation')

        # Sheet 4: Seed_Sources
        if not seed_df.empty:
            write_sheet(wb, 'Seed_Sources', seed_df,
                        'Table 12D: Seed Source Disaggregation')
        else:
            write_sheet(wb, 'Seed_Sources',
                        pd.DataFrame({'Note': ['No seed source results']}),
                        'Table 12D: Seed Source Disaggregation')

        # Sheet 5: Machinery_Types
        if not mach_df.empty:
            write_sheet(wb, 'Machinery_Types', mach_df,
                        'Table 12E: Machinery Type Disaggregation')
        else:
            write_sheet(wb, 'Machinery_Types',
                        pd.DataFrame({'Note': ['No machinery type results']}),
                        'Table 12E: Machinery Type Disaggregation')

        # Sheet 6: BH_Correction
        if not bh_df.empty:
            write_sheet(wb, 'BH_Correction', bh_df,
                        'Benjamini-Hochberg FDR Correction (All Tests)')
        else:
            write_sheet(wb, 'BH_Correction',
                        pd.DataFrame({'Note': ['Insufficient p-values for BH correction']}),
                        'Benjamini-Hochberg FDR Correction')

        # Sheet 7: IHS_Interpretation
        if not interp_df.empty:
            write_sheet(wb, 'IHS_Interpretation', interp_df,
                        'IHS Back-Transformation: Interpretable Effects')
        else:
            write_sheet(wb, 'IHS_Interpretation',
                        pd.DataFrame({'Note': ['No IHS outcomes to interpret']}),
                        'IHS Back-Transformation: Interpretable Effects')

        wb.save(xlsx_path)
        print(f"  Saved -> {xlsx_path}")
    else:
        # Fallback: save summary to plain Excel
        with pd.ExcelWriter(xlsx_path) as writer:
            if not desc_df.empty:
                desc_df.to_excel(writer, sheet_name='Cohort_Descriptive', index=False)
            if not cohort_reg_df.empty:
                cohort_reg_df.to_excel(writer, sheet_name='Cohort_Regression', index=False)
            if not fert_df.empty:
                fert_df.to_excel(writer, sheet_name='Fertilizer_Types', index=False)
            if not seed_df.empty:
                seed_df.to_excel(writer, sheet_name='Seed_Sources', index=False)
            if not mach_df.empty:
                mach_df.to_excel(writer, sheet_name='Machinery_Types', index=False)
            if not bh_df.empty:
                bh_df.to_excel(writer, sheet_name='BH_Correction', index=False)
            if not interp_df.empty:
                interp_df.to_excel(writer, sheet_name='IHS_Interpretation', index=False)
        print(f"  Saved (unformatted) -> {xlsx_path}")

    # ==================================================================
    # Coefficient Plots
    # ==================================================================
    print(f"\n  --- Saving Coefficient Plots ---")

    # Fertilizer types coefplot
    if fert_coefs:
        coefficient_plot(
            fert_coefs,
            title='PMDS Effects on Fertilizer Type Usage (ANCOVA)',
            figsize=(12, 8),
            save_path=os.path.join(FIGURES_DIR, 'coefplot_fert_types.png'),
        )

    # Machinery types coefplot
    if mach_coefs:
        coefficient_plot(
            mach_coefs,
            title='PMDS Effects on Machinery Type Usage & Cost (ANCOVA)',
            figsize=(12, 10),
            save_path=os.path.join(FIGURES_DIR, 'coefplot_mach_types.png'),
        )

    # ==================================================================
    # Final Summary
    # ==================================================================
    print(f"\n{'=' * 70}")
    print(f"  Final Summary")
    print(f"{'=' * 70}")

    total_tests = len(all_pvals)
    sig_tests = sum(1 for p in all_pvals.values() if p < 0.10)
    print(f"\n  Total regression tests: {total_tests}")
    print(f"  Significant at 10%:     {sig_tests}")

    if total_tests > 0:
        print(f"\n  Significant results (p < 0.10):")
        for lab, pv in sorted(all_pvals.items(), key=lambda x: x[1]):
            if pv < 0.10:
                stars = _stars(pv)
                print(f"    {lab:<55s}: p={pv:.4f}{stars}")

    print(f"\n  Output files:")
    print(f"    Excel:  {xlsx_path}")
    print(f"    Figure: {os.path.join(FIGURES_DIR, 'cohort_cost_temporal.png')}")
    if fert_coefs:
        print(f"    Figure: {os.path.join(FIGURES_DIR, 'coefplot_fert_types.png')}")
    if mach_coefs:
        print(f"    Figure: {os.path.join(FIGURES_DIR, 'coefplot_mach_types.png')}")

    print(f"\n{'=' * 70}")
    print(f"DONE -- Cost Disaggregation & Cohort Analysis complete (reg_12).")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()
