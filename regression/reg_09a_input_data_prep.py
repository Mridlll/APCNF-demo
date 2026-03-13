"""
reg_09a_input_data_prep.py — Extract agricultural input variables from raw ODK data.

Sources:
- Y1R3: RG_APCNF Round 3 data June 10, 2024.pkl
- Y2R2: RG_APCNF Y2R2 Final data 08072024.pkl
- Y2R3: APCNF Y2R3-Y3R1_WIDE_08_11_2024 (1).pkl

Constructs ~50 variables covering:
A. Hired labor (cost, count, female share)
B. Own/family labor (person-days, hours, gender-disaggregated)
C. Chemical inputs (fertilizer, pesticide, herbicide costs)
D. Bio-input adoption (count of NF bio-inputs used)
E. Machinery costs (hired + own)
F. Seed costs
G. Energy costs (fuel, power, irrigation)
H. NF input preparation costs
I. Out-of-pocket cost (aggregate cash expenditure)
J. In-pocket cost (imputed own machinery depreciation)
K. Total input costs

Output: Updated regression/output/reg_analysis_data.pkl
"""

import warnings
warnings.filterwarnings('ignore')

import os
import sys
import numpy as np
import pandas as pd

# ============================================================================
# Paths
# ============================================================================

BASE_DIR = os.path.join(os.path.dirname(__file__), '..')  # project root
RAW_Y1R3 = os.path.join(BASE_DIR, 'RG_APCNF Round 3 data June 10, 2024.pkl')
RAW_Y2R2 = os.path.join(BASE_DIR, 'RG_APCNF Y2R2 Final data 08072024.pkl')
RAW_Y2R3 = os.path.join(BASE_DIR, 'APCNF Y2R3-Y3R1_WIDE_08_11_2024 (1).pkl')
REG_DATA = os.path.join(BASE_DIR, 'regression/output/reg_analysis_data.pkl')

# Season suffixes per round
SEASONS = {
    'Y1R3': ['_y22', '_y23', '_y23k'],
    'Y2R2': ['_y23'],
    'Y2R3': ['_y24_1', '_y24_2'],
}

# Round labels for output variable naming
ROUND_LABELS = {'Y1R3': 'Y1R3', 'Y2R2': 'Y2R2', 'Y2R3': 'Y2R3'}

# Fertilizer/pesticide/herbicide type and crop slot ranges per round
CHEM_SLOTS = {
    'Y1R3': {'types': range(1, 4), 'crops': range(1, 6)},   # 3 types × 5 crops
    'Y2R2': {'types': range(1, 3), 'crops': range(1, 6)},   # 2 types × 5 crops
    'Y2R3': {'types': range(1, 6), 'crops': range(1, 7)},   # 5 types × 6 crops
}

# Hired labor activity ranges per round
LABOR_ACTIVITIES = {
    'Y1R3': range(1, 6),  # 1-5
    'Y2R2': range(1, 6),  # 1-5
    'Y2R3': range(1, 7),  # 1-6
}

# Machinery letters
MACH_LETTERS_STD = list('abcdefghijklm')       # Y1R3, Y2R2
MACH_LETTERS_Y2R3 = list('abcdefghijklmno')     # Y2R3 has n, o extra

# Machinery letter -> human-readable type (for type-disaggregated variables)
MACH_TYPE_MAP = {
    'a': 'tractor', 'b': 'powertiller', 'c': 'harvester',
    'f': 'rotavator', 'i': 'sprayer', 'j': 'manual',
    'k': 'bedmaker', 'n': 'irrigation',
}

# Seed source codes
SEED_SOURCE_MAP = {1: 'own', 2: 'purchased', 3: 'certified'}

# ============================================================================
# Utility functions
# ============================================================================

def to_numeric_safe(series):
    """Convert a series to numeric, coercing errors to NaN."""
    return pd.to_numeric(series, errors='coerce')


def safe_sum_cols(df, col_list):
    """Sum across columns in col_list that exist in df. Returns Series.
    Uses fillna(0) before summing so partial NaN doesn't propagate.
    Returns NaN only if ALL columns are NaN for a row."""
    existing = [c for c in col_list if c in df.columns]
    if not existing:
        return pd.Series(np.nan, index=df.index)
    sub = df[existing].apply(to_numeric_safe)
    all_nan = sub.isna().all(axis=1)
    result = sub.fillna(0).sum(axis=1)
    result[all_nan] = np.nan
    return result


def binary_to_01(series):
    """Convert Yes/No or 1/0 (possibly string) to numeric 0/1."""
    s = series.copy()
    s = s.astype(str).str.strip().str.lower()
    s = s.replace({'yes': '1', 'no': '0', 'nan': np.nan, '': np.nan, 'none': np.nan})
    return pd.to_numeric(s, errors='coerce')


def winsorize_99(series):
    """Winsorize at 99th percentile (top-code only)."""
    valid = series.dropna()
    if len(valid) == 0:
        return series
    p99 = np.percentile(valid, 99)
    return series.clip(upper=p99)


def print_section(title):
    """Print a section header."""
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


# ============================================================================
# A. Hired Labor
# ============================================================================

def _compute_hired_labor_individual(df, sfx, activities):
    """Compute hired labor cost, total count, and female count from Individual
    amount columns for a single season suffix.

    Returns (cost_series, total_count_series, female_count_series).
    """
    cost = pd.Series(0.0, index=df.index)
    total_count = pd.Series(0.0, index=df.index)
    female_count = pd.Series(0.0, index=df.index)
    any_found = pd.Series(False, index=df.index)

    for act in activities:
        # --- Male workers ---
        # sfx already includes leading underscore (e.g. '_y22', '_y24_1')
        # Column pattern: lab_hire_ind_{indicator}{sfx}_{activity}
        m_num_col = f'lab_hire_ind_1{sfx}_{act}'
        m_time_col = f'lab_hire_ind_3{sfx}_{act}'
        m_time_unit_col = f'lab_hire_ind_3U{sfx}_{act}'
        m_wage_col = f'lab_hire_ind_4{sfx}_{act}'
        m_wage_unit_col = f'lab_hire_ind_4U{sfx}_{act}'

        m_num = to_numeric_safe(df[m_num_col]) if m_num_col in df.columns else pd.Series(np.nan, index=df.index)
        m_time = to_numeric_safe(df[m_time_col]) if m_time_col in df.columns else pd.Series(np.nan, index=df.index)
        m_wage = to_numeric_safe(df[m_wage_col]) if m_wage_col in df.columns else pd.Series(np.nan, index=df.index)

        # Time unit
        if m_time_unit_col in df.columns:
            m_tu = df[m_time_unit_col].astype(str).str.strip().str.lower()
            m_time_days = np.where(m_tu.str.contains('week', na=False), m_time * 7, m_time)
        else:
            m_time_days = m_time

        # Wage unit
        if m_wage_unit_col in df.columns:
            m_wu = df[m_wage_unit_col].astype(str).str.strip().str.lower()
            m_wage_day = np.where(m_wu.str.contains('week', na=False), m_wage / 7, m_wage)
        else:
            m_wage_day = m_wage

        m_time_days = pd.Series(m_time_days, index=df.index, dtype=float)
        m_wage_day = pd.Series(m_wage_day, index=df.index, dtype=float)

        male_expense = (m_num.fillna(0) * m_time_days.fillna(0) * m_wage_day.fillna(0))
        cost += male_expense
        total_count += m_num.fillna(0)
        any_found = any_found | m_num.notna()

        # --- Female workers ---
        f_num_col = f'lab_hire_ind_5{sfx}_{act}'
        f_time_col = f'lab_hire_ind_7{sfx}_{act}'
        f_time_unit_col = f'lab_hire_ind_7U{sfx}_{act}'
        f_wage_col = f'lab_hire_ind_8{sfx}_{act}'
        f_wage_unit_col = f'lab_hire_ind_8U{sfx}_{act}'

        f_num = to_numeric_safe(df[f_num_col]) if f_num_col in df.columns else pd.Series(np.nan, index=df.index)
        f_time = to_numeric_safe(df[f_time_col]) if f_time_col in df.columns else pd.Series(np.nan, index=df.index)
        f_wage = to_numeric_safe(df[f_wage_col]) if f_wage_col in df.columns else pd.Series(np.nan, index=df.index)

        if f_time_unit_col in df.columns:
            f_tu = df[f_time_unit_col].astype(str).str.strip().str.lower()
            f_time_days = np.where(f_tu.str.contains('week', na=False), f_time * 7, f_time)
        else:
            f_time_days = f_time

        if f_wage_unit_col in df.columns:
            f_wu = df[f_wage_unit_col].astype(str).str.strip().str.lower()
            f_wage_day = np.where(f_wu.str.contains('week', na=False), f_wage / 7, f_wage)
        else:
            f_wage_day = f_wage

        f_time_days = pd.Series(f_time_days, index=df.index, dtype=float)
        f_wage_day = pd.Series(f_wage_day, index=df.index, dtype=float)

        female_expense = (f_num.fillna(0) * f_time_days.fillna(0) * f_wage_day.fillna(0))
        cost += female_expense
        total_count += f_num.fillna(0)
        female_count += f_num.fillna(0)
        any_found = any_found | f_num.notna()

    # Where nothing was found at all, set to NaN
    cost = cost.where(any_found, np.nan)
    total_count = total_count.where(any_found, np.nan)
    female_count = female_count.where(any_found, np.nan)

    return cost, total_count, female_count


def extract_hired_labor(df, round_name, seasons):
    """Extract hired labor variables for one round.

    Handles BOTH reporting modes:
    - "Total amount": uses lab_hire_tot_1/2/3 columns directly
    - "Individual amount": computes from per-activity worker/time/wage columns
    """
    out = pd.DataFrame(index=df.index)
    rnd = round_name
    activities = LABOR_ACTIVITIES[round_name]

    # Accumulators for cost / count / female_count across seasons
    cost_total = pd.Series(0.0, index=df.index)
    count_total = pd.Series(0.0, index=df.index)
    female_total = pd.Series(0.0, index=df.index)
    any_season = pd.Series(False, index=df.index)

    n_total_mode = 0
    n_indiv_mode = 0

    for sfx in seasons:
        # Strip leading underscore for gate column lookup
        gate_col = f'lab_hire_type{sfx}'

        # Determine mode per row
        if gate_col in df.columns:
            mode = df[gate_col].astype(str).str.strip().str.lower()
            is_total = mode.str.contains('total', na=False)
            is_indiv = mode.str.contains('individual', na=False)
        else:
            # Fallback: treat all as total mode (original behavior)
            is_total = pd.Series(True, index=df.index)
            is_indiv = pd.Series(False, index=df.index)

        # --- Total amount path ---
        tot_cost_col = f'lab_hire_tot_1{sfx}'
        tot_count_col = f'lab_hire_tot_2{sfx}'
        tot_female_col = f'lab_hire_tot_3{sfx}'

        tot_cost = to_numeric_safe(df[tot_cost_col]) if tot_cost_col in df.columns else pd.Series(np.nan, index=df.index)
        tot_count = to_numeric_safe(df[tot_count_col]) if tot_count_col in df.columns else pd.Series(np.nan, index=df.index)
        tot_female = to_numeric_safe(df[tot_female_col]) if tot_female_col in df.columns else pd.Series(np.nan, index=df.index)

        # --- Individual amount path ---
        ind_cost, ind_count, ind_female = _compute_hired_labor_individual(df, sfx, activities)

        # Combine: use total where mode is total, individual where mode is individual
        season_cost = pd.Series(np.nan, index=df.index)
        season_count = pd.Series(np.nan, index=df.index)
        season_female = pd.Series(np.nan, index=df.index)

        season_cost = season_cost.where(~is_total, tot_cost)
        season_count = season_count.where(~is_total, tot_count)
        season_female = season_female.where(~is_total, tot_female)

        season_cost = season_cost.where(~is_indiv, ind_cost)
        season_count = season_count.where(~is_indiv, ind_count)
        season_female = season_female.where(~is_indiv, ind_female)

        has_data = season_cost.notna() | season_count.notna()
        any_season = any_season | has_data

        cost_total += season_cost.fillna(0)
        count_total += season_count.fillna(0)
        female_total += season_female.fillna(0)

        n_total_mode += is_total.sum()
        n_indiv_mode += is_indiv.sum()

    # Set to NaN where no season had data
    out[f'hired_labor_cost_Rs_{rnd}'] = cost_total.where(any_season, np.nan)
    out[f'hired_labor_count_{rnd}'] = count_total.where(any_season, np.nan)
    out[f'hired_female_count_{rnd}'] = female_total.where(any_season, np.nan)

    # Female share
    total = out[f'hired_labor_count_{rnd}']
    female = out[f'hired_female_count_{rnd}']
    out[f'hired_female_share_{rnd}'] = np.where(
        total > 0, female / total, np.nan
    )

    n_cost = out[f'hired_labor_cost_Rs_{rnd}'].notna().sum()
    print(f"    Hired labor ({rnd}): Total mode={n_total_mode}, Individual mode={n_indiv_mode}, "
          f"cost non-null={n_cost}")

    return out


# ============================================================================
# B. Own/Family Labor
# ============================================================================

def extract_own_labor(df, round_name, seasons):
    """Extract own/family labor variables for one round."""
    out = pd.DataFrame(index=df.index)
    rnd = round_name
    MAX_MEMBERS = 25  # check up to 25 members

    male_pd = pd.Series(0.0, index=df.index)   # person-days
    female_pd = pd.Series(0.0, index=df.index)
    male_hrs = pd.Series(0.0, index=df.index)
    female_hrs = pd.Series(0.0, index=df.index)
    any_found = pd.Series(False, index=df.index)

    for sfx in seasons:
        for m in range(1, MAX_MEMBERS + 1):
            # Gender column
            gender_col = f'lab_own_1{sfx}_{m}'
            if gender_col not in df.columns:
                continue

            any_found = any_found | df[gender_col].notna()

            # Hours per day
            hrs_col = f'lab_own_2{sfx}_{m}'
            hrs_per_day = to_numeric_safe(df[hrs_col]) if hrs_col in df.columns else pd.Series(0.0, index=df.index)

            # Duration
            dur_col = f'lab_own_3{sfx}_{m}'
            dur = to_numeric_safe(df[dur_col]) if dur_col in df.columns else pd.Series(0.0, index=df.index)

            # Unit (Days/Weeks)
            unit_col = f'lab_own_3U{sfx}_{m}'
            if unit_col in df.columns:
                unit_str = df[unit_col].astype(str).str.strip().str.lower()
                multiplier = np.where(unit_str.str.contains('week', na=False), 7, 1)
            else:
                multiplier = 1

            person_days = dur.fillna(0) * multiplier
            hours = hrs_per_day.fillna(0) * person_days

            # Gender classification
            gender_str = df[gender_col].astype(str).str.strip().str.lower()
            is_male = gender_str.str.contains('male', na=False) & ~gender_str.str.contains('female', na=False)
            is_female = gender_str.str.contains('female', na=False)

            male_pd += np.where(is_male, person_days, 0)
            female_pd += np.where(is_female, person_days, 0)
            male_hrs += np.where(is_male, hours, 0)
            female_hrs += np.where(is_female, hours, 0)

    out[f'own_male_persondays_{rnd}'] = male_pd
    out[f'own_female_persondays_{rnd}'] = female_pd
    out[f'own_total_persondays_{rnd}'] = male_pd + female_pd
    out[f'own_female_share_{rnd}'] = np.where(
        (male_pd + female_pd) > 0, female_pd / (male_pd + female_pd), np.nan
    )
    out[f'own_male_hours_{rnd}'] = male_hrs
    out[f'own_female_hours_{rnd}'] = female_hrs

    # Set to NaN for farmers with NO member data (survey section skipped)
    # Previously this was a global check that only triggered if no farmer had data;
    # now we correctly mask per-row so missing != zero.
    for c in out.columns:
        out[c] = out[c].where(any_found, np.nan)

    print(f"    Own labor ({rnd}): "
          f"total_pd non-zero={( out[f'own_total_persondays_{rnd}'] > 0).sum()}, "
          f"female_share mean={out[f'own_female_share_{rnd}'].mean():.3f}")

    return out


# ============================================================================
# C. Chemical Input Costs
# ============================================================================

def _compute_chemical_individual(df, round_name, prefix, peren_prefix):
    """Compute chemical cost from Individual amount columns.

    Loops over type×crop slots, computes qty_kg * rate_per_kg for each,
    sums across all slots. Also checks perennial crop columns as fallback.

    Parameters
    ----------
    df : DataFrame
    round_name : str  ('Y1R3', 'Y2R2', 'Y2R3')
    prefix : str  e.g. 'fert_mono' for fertilizer
    peren_prefix : str  e.g. 'fertperemono' for perennial fertilizer

    Returns
    -------
    cost : Series  (total cost from individual amounts)
    """
    slots = CHEM_SLOTS[round_name]
    cost = pd.Series(0.0, index=df.index)
    any_found = pd.Series(False, index=df.index)

    # Determine the rate column prefix (strips _mono from prefix)
    # fert_mono -> fert, pest_mono -> pest, herb_mono -> herb
    rate_prefix = prefix.replace('_mono', '')

    for t in slots['types']:
        for c in slots['crops']:
            # --- Main (annual) crop columns ---
            qty_col = f'{prefix}_c2a_{t}_{c}'
            qty_unit_col = f'{prefix}_c2au_{t}_{c}'
            bag_wt_qty_col = f'{prefix}_c3a_{t}_{c}'
            rate_col = f'{rate_prefix}_c4a_{t}_{c}'
            rate_unit_col = f'{rate_prefix}_c4au_{t}_{c}'
            bag_wt_rate_col = f'{rate_prefix}_c5abag_{t}_{c}'

            slot_cost = _calc_chem_slot_cost(df, qty_col, qty_unit_col,
                                              bag_wt_qty_col, rate_col,
                                              rate_unit_col, bag_wt_rate_col)

            # --- Perennial crop columns (fallback / additive) ---
            pqty_col = f'{peren_prefix}_c2a_{t}_{c}'
            pqty_unit_col = f'{peren_prefix}_c2au_{t}_{c}'
            pbag_wt_qty_col = f'{peren_prefix}_c3a_{t}_{c}'
            prate_col = f'{peren_prefix}_c4a_{t}_{c}'
            prate_unit_col = f'{peren_prefix}_c4au_{t}_{c}'
            pbag_wt_rate_col = f'{peren_prefix}_c5abag_{t}_{c}'

            peren_cost = _calc_chem_slot_cost(df, pqty_col, pqty_unit_col,
                                               pbag_wt_qty_col, prate_col,
                                               prate_unit_col, pbag_wt_rate_col)

            combined = slot_cost.fillna(0) + peren_cost.fillna(0)
            has_data = slot_cost.notna() | peren_cost.notna()
            any_found = any_found | has_data
            cost += combined.where(has_data, 0)

    cost = cost.where(any_found, np.nan)
    return cost


def _calc_chem_slot_cost(df, qty_col, qty_unit_col, bag_wt_qty_col,
                          rate_col, rate_unit_col, bag_wt_rate_col):
    """Calculate cost for a single type×crop slot: qty_kg × rate_per_kg."""
    if qty_col not in df.columns or rate_col not in df.columns:
        return pd.Series(np.nan, index=df.index)

    qty = to_numeric_safe(df[qty_col])
    rate = to_numeric_safe(df[rate_col])

    # qty unit conversion to kg
    if qty_unit_col in df.columns:
        qu = df[qty_unit_col].astype(str).str.strip().str.lower()
        is_bag_qty = qu.str.contains('bag', na=False)
        bag_wt_q = to_numeric_safe(df[bag_wt_qty_col]) if bag_wt_qty_col in df.columns else pd.Series(np.nan, index=df.index)
        qty_kg = np.where(is_bag_qty, qty * bag_wt_q.fillna(1), qty)
        qty_kg = pd.Series(qty_kg, index=df.index, dtype=float)
    else:
        qty_kg = qty

    # rate unit conversion to per-kg
    if rate_unit_col in df.columns:
        ru = df[rate_unit_col].astype(str).str.strip().str.lower()
        is_bag_rate = ru.str.contains('bag', na=False)
        bag_wt_r = to_numeric_safe(df[bag_wt_rate_col]) if bag_wt_rate_col in df.columns else pd.Series(np.nan, index=df.index)
        rate_per_kg = np.where(is_bag_rate, rate / bag_wt_r.fillna(1).replace(0, np.nan), rate)
        rate_per_kg = pd.Series(rate_per_kg, index=df.index, dtype=float)
    else:
        rate_per_kg = rate

    slot_cost = to_numeric_safe(qty_kg) * to_numeric_safe(rate_per_kg)
    return slot_cost


def extract_chemical_costs(df, round_name, seasons):
    """Extract fertilizer, pesticide, herbicide costs for one round.

    Handles BOTH reporting modes:
    - "Total amount": uses *_mono_c1 columns directly
    - "Individual amount": computes from per-type/crop qty × rate columns
    """
    out = pd.DataFrame(index=df.index)
    rnd = round_name

    # Configuration for the three chemicals
    chem_configs = [
        {
            'name': 'fertilizer',
            'gate_col': 'fert_mono_c0',
            'indicator_col': 'fert_mono_0',
            'total_col': 'fert_mono_c1',
            'prefix': 'fert_mono',
            'peren_prefix': 'fertperemono',
        },
        {
            'name': 'pesticide',
            'gate_col': 'pest_mono_c0',
            'indicator_col': 'pest_mono_0',
            'total_col': 'pest_mono_c1',
            'prefix': 'pest_mono',
            'peren_prefix': 'pestperemono',
        },
        {
            'name': 'herbicide',
            'gate_col': 'herb_mono_c0',
            'indicator_col': 'herb_mono_0',
            'total_col': 'herb_mono_c1',
            'prefix': 'herb_mono',
            'peren_prefix': 'herbperemono',
        },
    ]

    for cfg in chem_configs:
        name = cfg['name']
        gate_col = cfg['gate_col']
        indicator_col = cfg['indicator_col']
        total_col = cfg['total_col']
        prefix = cfg['prefix']
        peren_prefix = cfg['peren_prefix']

        # --- Determine reporting mode per row ---
        if gate_col in df.columns:
            mode = df[gate_col].astype(str).str.strip().str.lower()
            is_total = mode.str.contains('total', na=False)
            is_indiv = mode.str.contains('individual', na=False)
        else:
            is_total = pd.Series(True, index=df.index)
            is_indiv = pd.Series(False, index=df.index)

        # --- Total amount path ---
        if name == 'herbicide' and round_name == 'Y2R3':
            # Y2R3 herbicide: sum all herb_mono_c1_{N}_{M} columns
            herb_tot_cols = [c for c in df.columns if c.startswith('herb_mono_c1_')]
            if herb_tot_cols:
                total_val = safe_sum_cols(df, herb_tot_cols)
            else:
                total_val = to_numeric_safe(df[total_col]) if total_col in df.columns else pd.Series(np.nan, index=df.index)
        else:
            total_val = to_numeric_safe(df[total_col]) if total_col in df.columns else pd.Series(np.nan, index=df.index)

        # --- Individual amount path ---
        indiv_val = _compute_chemical_individual(df, round_name, prefix, peren_prefix)

        # --- Combine based on mode ---
        combined = pd.Series(np.nan, index=df.index)
        combined = combined.where(~is_total, total_val)
        combined = combined.where(~is_indiv, indiv_val)

        # --- Handle indicator (No usage → cost = 0) ---
        if indicator_col in df.columns:
            no_use = binary_to_01(df[indicator_col]) == 0
            combined = combined.copy()
            combined.loc[no_use & combined.isna()] = 0.0

        out[f'{name}_cost_{rnd}'] = combined

        n_total = is_total.sum()
        n_indiv = is_indiv.sum()
        n_combined = combined.notna().sum()
        print(f"    {name.capitalize()} ({rnd}): Total={n_total}, Individual={n_indiv}, "
              f"combined non-null={n_combined}")

    # --- Chemical total ---
    out[f'chemical_cost_{rnd}'] = (
        out[f'fertilizer_cost_{rnd}'].fillna(0) +
        out[f'pesticide_cost_{rnd}'].fillna(0) +
        out[f'herbicide_cost_{rnd}'].fillna(0)
    )
    # If all three components are NaN, total should be NaN
    all_nan = (out[f'fertilizer_cost_{rnd}'].isna() &
               out[f'pesticide_cost_{rnd}'].isna() &
               out[f'herbicide_cost_{rnd}'].isna())
    out.loc[all_nan, f'chemical_cost_{rnd}'] = np.nan

    print(f"    Chemical costs ({rnd}): "
          f"fert non-null={out[f'fertilizer_cost_{rnd}'].notna().sum()}, "
          f"pest non-null={out[f'pesticide_cost_{rnd}'].notna().sum()}, "
          f"herb non-null={out[f'herbicide_cost_{rnd}'].notna().sum()}")

    return out


# ============================================================================
# D. Bio-Input Adoption
# ============================================================================

def extract_bio_inputs(df, round_name, seasons):
    """Extract bio-input adoption indicators for one round."""
    out = pd.DataFrame(index=df.index)
    rnd = round_name

    bio_cols_base = ['nf_bios_0', 'nf_ngrow_0']
    if round_name == 'Y2R3':
        bio_cols_base += ['nf_biosghana_0', 'nf_biosdhrava_0']

    total = pd.Series(0.0, index=df.index)
    n_found = 0
    for col in bio_cols_base:
        if col in df.columns:
            val = binary_to_01(df[col])
            total += val.fillna(0)
            n_found += 1

    out[f'bio_input_count_{rnd}'] = total if n_found > 0 else pd.Series(np.nan, index=df.index)

    print(f"    Bio-inputs ({rnd}): "
          f"found {n_found} indicator cols, "
          f"mean count={out[f'bio_input_count_{rnd}'].mean():.2f}")

    return out


# ============================================================================
# E. Machinery Costs
# ============================================================================

def extract_machinery_costs(df, round_name, seasons):
    """Extract hired + own machinery costs for one round."""
    out = pd.DataFrame(index=df.index)
    rnd = round_name

    letters = MACH_LETTERS_Y2R3 if round_name == 'Y2R3' else MACH_LETTERS_STD

    # --- Hired machinery ---
    hire_cols = []
    for let in letters:
        for sfx in seasons:
            hire_cols.append(f'mach_hire_tot_{let}{sfx}')
    out[f'machinery_hire_cost_{rnd}'] = safe_sum_cols(df, hire_cols)

    # --- Own machinery ---
    # Naming quirk: a-k → mach_own_5a, l-o → mach_own_5_l
    own_cols = []
    for let in letters:
        if let in list('abcdefghijk'):
            prefix = f'mach_own_5{let}'
        else:
            prefix = f'mach_own_5_{let}'
        for sfx in seasons:
            own_cols.append(f'{prefix}{sfx}')
    out[f'machinery_own_cost_{rnd}'] = safe_sum_cols(df, own_cols)

    # Total
    out[f'machinery_total_cost_{rnd}'] = (
        out[f'machinery_hire_cost_{rnd}'].fillna(0) +
        out[f'machinery_own_cost_{rnd}'].fillna(0)
    )
    both_nan = (out[f'machinery_hire_cost_{rnd}'].isna() &
                out[f'machinery_own_cost_{rnd}'].isna())
    out.loc[both_nan, f'machinery_total_cost_{rnd}'] = np.nan

    print(f"    Machinery ({rnd}): "
          f"hire non-null={out[f'machinery_hire_cost_{rnd}'].notna().sum()}, "
          f"own non-null={out[f'machinery_own_cost_{rnd}'].notna().sum()}")

    return out


# ============================================================================
# F. Seed Costs
# ============================================================================

def extract_seed_costs(df, round_name, seasons):
    """Extract seed costs summed across all crops for one round."""
    out = pd.DataFrame(index=df.index)
    rnd = round_name

    seed_cols = [c for c in df.columns if c.startswith('newcrop_cost_sow_seed_total_')]
    out[f'seed_cost_{rnd}'] = safe_sum_cols(df, seed_cols)

    print(f"    Seed costs ({rnd}): "
          f"found {len(seed_cols)} seed cost columns, "
          f"non-null={out[f'seed_cost_{rnd}'].notna().sum()}")

    return out


# ============================================================================
# F2. Seed Source Disaggregation (own / purchased / certified)
# ============================================================================

def extract_seed_sources(df, round_name, seasons):
    """Extract seed source type indicators from raw data.

    Seed source codes in column pattern newcrop_cost_sow_seed_type_{code}_{crop}:
      1 = own saved seed, 2 = purchased, 3 = certified.

    Creates binary (0/1) indicators: seed_own, seed_purchased, seed_certified,
    plus seed_source_count.
    """
    out = pd.DataFrame(index=df.index)
    rnd = round_name

    # Find all seed type columns
    seed_type_cols = [c for c in df.columns if 'seed_type' in c.lower()]
    sow_seed_cols = [c for c in df.columns if 'sow_seed_type' in c.lower()]
    all_seed_cols = list(set(seed_type_cols + sow_seed_cols))

    print(f"    Seed sources ({rnd}): found {len(all_seed_cols)} seed type columns")

    for code, name in SEED_SOURCE_MAP.items():
        # Match columns containing seed_type_{code}_ or seed_type_{code} at end
        matching = [c for c in all_seed_cols if f'seed_type_{code}_' in c]
        if not matching:
            matching = [c for c in all_seed_cols if f'seed_type_{code}' in c]

        if matching:
            vals = []
            for mc in matching:
                vals.append(binary_to_01(df[mc]))
            combined = pd.concat(vals, axis=1).max(axis=1)
            out[f'seed_{name}_{rnd}'] = combined
            n = int(combined.sum()) if not combined.isna().all() else 0
            print(f"      seed_{name}_{rnd}: {n} households (from {len(matching)} cols)")
        else:
            out[f'seed_{name}_{rnd}'] = np.nan
            print(f"      seed_{name}_{rnd}: no matching columns found")

    # Seed source count
    source_cols = [c for c in out.columns
                   if c.startswith('seed_') and c.endswith(f'_{rnd}')
                   and 'count' not in c]
    if source_cols:
        out[f'seed_source_count_{rnd}'] = out[source_cols].sum(axis=1)
        mean_ct = out[f'seed_source_count_{rnd}'].mean()
        print(f"      seed_source_count_{rnd}: mean={mean_ct:.2f}")

    return out


# ============================================================================
# E2. Machinery Type Disaggregation (tractor, harvester, sprayer, etc.)
# ============================================================================

def extract_machinery_types(df, round_name, seasons):
    """Extract per-type machinery usage and cost indicators.

    For each mapped machinery letter (a=tractor, c=harvester, etc.), creates:
      - mach_use_{type}_{round}  (binary 0/1: hired in any season)
      - mach_cost_{type}_{round} (total hired cost across seasons)
    Plus mach_type_count_{round} (number of distinct types hired).
    """
    out = pd.DataFrame(index=df.index)
    rnd = round_name

    letters = MACH_LETTERS_Y2R3 if round_name == 'Y2R3' else MACH_LETTERS_STD

    for letter, mach_name in MACH_TYPE_MAP.items():
        if letter not in letters:
            continue

        use_vals = []
        cost_vals = []

        for sfx in seasons:
            # Binary: mach_hire_1_{letter}{sfx}
            bin_col = f'mach_hire_1_{letter}{sfx}'
            if bin_col in df.columns:
                use_vals.append(binary_to_01(df[bin_col]))
            else:
                # Case-insensitive fallback
                match = [c for c in df.columns if c.lower() == bin_col.lower()]
                if match:
                    use_vals.append(binary_to_01(df[match[0]]))

            # Cost: mach_hire_tot_{letter}{sfx}
            cost_col = f'mach_hire_tot_{letter}{sfx}'
            if cost_col in df.columns:
                cost_vals.append(to_numeric_safe(df[cost_col]))
            else:
                match = [c for c in df.columns if c.lower() == cost_col.lower()]
                if match:
                    cost_vals.append(to_numeric_safe(df[match[0]]))

        # Combine across seasons
        if use_vals:
            combined_use = pd.concat(use_vals, axis=1).max(axis=1)
            out[f'mach_use_{mach_name}_{rnd}'] = combined_use
            n = int(combined_use.sum()) if not combined_use.isna().all() else 0
            print(f"      mach_use_{mach_name}_{rnd}: {n} households")

        if cost_vals:
            combined_cost = pd.concat(cost_vals, axis=1).sum(axis=1, min_count=1)
            out[f'mach_cost_{mach_name}_{rnd}'] = combined_cost
            print(f"      mach_cost_{mach_name}_{rnd}: mean={combined_cost.mean():,.0f}")

    # Machinery type count (how many distinct types hired)
    use_cols = [c for c in out.columns
                if c.startswith('mach_use_') and c.endswith(f'_{rnd}')]
    if use_cols:
        out[f'mach_type_count_{rnd}'] = out[use_cols].sum(axis=1)
        print(f"      mach_type_count_{rnd}: mean={out[f'mach_type_count_{rnd}'].mean():.2f}")

    return out


# ============================================================================
# G. Energy Costs
# ============================================================================

def extract_energy_costs(df, round_name, seasons):
    """Extract fuel, power, and irrigation costs for one round.

    Columns: cost_fuel, cost_power, cost_irrigation — simple grabs from raw data.
    """
    out = pd.DataFrame(index=df.index)
    rnd = round_name

    energy_cols = {
        'fuel_cost': 'cost_fuel',
        'power_cost': 'cost_power',
        'irrigation_cost': 'cost_irrigation',
    }

    for var_name, raw_col in energy_cols.items():
        if raw_col in df.columns:
            out[f'{var_name}_{rnd}'] = to_numeric_safe(df[raw_col])
            n = out[f'{var_name}_{rnd}'].notna().sum()
            print(f"    {var_name} ({rnd}): non-null={n}")
        else:
            out[f'{var_name}_{rnd}'] = pd.Series(np.nan, index=df.index)
            print(f"    {var_name} ({rnd}): column '{raw_col}' not found")

    # Combined energy cost
    out[f'energy_cost_{rnd}'] = (
        out[f'fuel_cost_{rnd}'].fillna(0) +
        out[f'power_cost_{rnd}'].fillna(0) +
        out[f'irrigation_cost_{rnd}'].fillna(0)
    )
    all_nan = (out[f'fuel_cost_{rnd}'].isna() &
               out[f'power_cost_{rnd}'].isna() &
               out[f'irrigation_cost_{rnd}'].isna())
    out.loc[all_nan, f'energy_cost_{rnd}'] = np.nan

    print(f"    Energy total ({rnd}): non-null={out[f'energy_cost_{rnd}'].notna().sum()}")

    return out


# ============================================================================
# H. NF Input Preparation Costs
# ============================================================================

def extract_nf_input_costs(df, round_name, seasons):
    """Extract NF input preparation costs (materials for bio-input preparation).

    Sums across all nf_c_* columns: jaggery, pulse, soil, lime, bacterium,
    pheromone, sticky, cowdung, cowurine, others.
    """
    out = pd.DataFrame(index=df.index)
    rnd = round_name

    nf_cost_cols = [
        'nf_c_jaggery', 'nf_c_pulse', 'nf_c_soil', 'nf_c_lime',
        'nf_c_bacterium', 'nf_c_pheromone', 'nf_c_sticky',
        'nf_c_cowdung', 'nf_c_cowurine', 'nf_c_others',
    ]

    out[f'nf_input_cost_{rnd}'] = safe_sum_cols(df, nf_cost_cols)

    found = [c for c in nf_cost_cols if c in df.columns]
    n = out[f'nf_input_cost_{rnd}'].notna().sum()
    print(f"    NF input costs ({rnd}): found {len(found)}/{len(nf_cost_cols)} columns, "
          f"non-null={n}")

    return out


# ============================================================================
# Main
# ============================================================================

def main():
    print_section("STEP 1: Loading raw data files")

    # Load raw data
    raw_data = {}
    file_map = {'Y1R3': RAW_Y1R3, 'Y2R2': RAW_Y2R2, 'Y2R3': RAW_Y2R3}
    for rnd, path in file_map.items():
        print(f"  Loading {rnd}: {os.path.basename(path)} ...")
        df = pd.read_pickle(path)
        print(f"    Shape: {df.shape[0]} rows x {df.shape[1]} cols")
        # Convert HHID to int
        if 'HHID' in df.columns:
            df['HHID'] = pd.to_numeric(df['HHID'], errors='coerce').astype('Int64')
            print(f"    HHID: {df['HHID'].notna().sum()} valid, "
                  f"range [{df['HHID'].min()}, {df['HHID'].max()}]")
        else:
            print(f"    WARNING: HHID column not found!")
        raw_data[rnd] = df

    # ========================================================================
    print_section("STEP 2: Extracting variables from each round")
    # ========================================================================

    round_dfs = {}

    for rnd in ['Y1R3', 'Y2R2', 'Y2R3']:
        df_raw = raw_data[rnd]
        seasons = SEASONS[rnd]
        print(f"\n  --- {rnd} (seasons: {seasons}) ---")

        parts = []

        # A. Hired Labor
        try:
            parts.append(extract_hired_labor(df_raw, rnd, seasons))
        except Exception as e:
            print(f"    ERROR in hired labor ({rnd}): {e}")

        # B. Own Labor
        try:
            parts.append(extract_own_labor(df_raw, rnd, seasons))
        except Exception as e:
            print(f"    ERROR in own labor ({rnd}): {e}")

        # C. Chemical Costs
        try:
            parts.append(extract_chemical_costs(df_raw, rnd, seasons))
        except Exception as e:
            print(f"    ERROR in chemical costs ({rnd}): {e}")

        # D. Bio-Inputs
        try:
            parts.append(extract_bio_inputs(df_raw, rnd, seasons))
        except Exception as e:
            print(f"    ERROR in bio-inputs ({rnd}): {e}")

        # E. Machinery
        try:
            parts.append(extract_machinery_costs(df_raw, rnd, seasons))
        except Exception as e:
            print(f"    ERROR in machinery ({rnd}): {e}")

        # F. Seeds
        try:
            parts.append(extract_seed_costs(df_raw, rnd, seasons))
        except Exception as e:
            print(f"    ERROR in seed costs ({rnd}): {e}")

        # F2. Seed Sources (own / purchased / certified)
        try:
            parts.append(extract_seed_sources(df_raw, rnd, seasons))
        except Exception as e:
            print(f"    ERROR in seed sources ({rnd}): {e}")

        # E2. Machinery Types (tractor, harvester, sprayer, etc.)
        try:
            parts.append(extract_machinery_types(df_raw, rnd, seasons))
        except Exception as e:
            print(f"    ERROR in machinery types ({rnd}): {e}")

        # G. Energy Costs
        try:
            parts.append(extract_energy_costs(df_raw, rnd, seasons))
        except Exception as e:
            print(f"    ERROR in energy costs ({rnd}): {e}")

        # H. NF Input Preparation Costs
        try:
            parts.append(extract_nf_input_costs(df_raw, rnd, seasons))
        except Exception as e:
            print(f"    ERROR in NF input costs ({rnd}): {e}")

        # Combine all parts for this round
        round_df = pd.concat(parts, axis=1)
        round_df['HHID'] = df_raw['HHID'].values
        round_dfs[rnd] = round_df

    # ========================================================================
    print_section("STEP 3: Computing total input costs per round")
    # ========================================================================

    for rnd in ['Y1R3', 'Y2R2', 'Y2R3']:
        rdf = round_dfs[rnd]

        # --- Total input cost (original: hired + chemical + machinery + seed) ---
        cost_parts = []
        for var in [f'hired_labor_cost_Rs_{rnd}',
                    f'chemical_cost_{rnd}',
                    f'machinery_total_cost_{rnd}',
                    f'seed_cost_{rnd}']:
            if var in rdf.columns:
                cost_parts.append(rdf[var].fillna(0))

        if cost_parts:
            rdf[f'total_input_cost_{rnd}'] = sum(cost_parts)
            # If all components NaN, set total to NaN
            all_nan = True
            for var in [f'hired_labor_cost_Rs_{rnd}', f'chemical_cost_{rnd}',
                        f'machinery_total_cost_{rnd}', f'seed_cost_{rnd}']:
                if var in rdf.columns:
                    all_nan = all_nan & rdf[var].isna()
            rdf.loc[all_nan, f'total_input_cost_{rnd}'] = np.nan

            print(f"  total_input_cost_{rnd}: "
                  f"non-null={rdf[f'total_input_cost_{rnd}'].notna().sum()}, "
                  f"mean={rdf[f'total_input_cost_{rnd}'].mean():,.0f}")

        # --- Out-of-pocket cost (all cash expenditure) ---
        oop_vars = [
            f'hired_labor_cost_Rs_{rnd}',
            f'chemical_cost_{rnd}',
            f'machinery_hire_cost_{rnd}',
            f'seed_cost_{rnd}',
            f'fuel_cost_{rnd}',
            f'power_cost_{rnd}',
            f'irrigation_cost_{rnd}',
            f'nf_input_cost_{rnd}',
        ]
        oop_parts = []
        for var in oop_vars:
            if var in rdf.columns:
                oop_parts.append(rdf[var].fillna(0))
        if oop_parts:
            rdf[f'out_of_pocket_cost_{rnd}'] = sum(oop_parts)
            all_nan_oop = True
            for var in oop_vars:
                if var in rdf.columns:
                    all_nan_oop = all_nan_oop & rdf[var].isna()
            rdf.loc[all_nan_oop, f'out_of_pocket_cost_{rnd}'] = np.nan
            print(f"  out_of_pocket_cost_{rnd}: "
                  f"non-null={rdf[f'out_of_pocket_cost_{rnd}'].notna().sum()}, "
                  f"mean={rdf[f'out_of_pocket_cost_{rnd}'].mean():,.0f}")

        # --- In-pocket cost (imputed: own machinery depreciation) ---
        if f'machinery_own_cost_{rnd}' in rdf.columns:
            rdf[f'in_pocket_cost_{rnd}'] = rdf[f'machinery_own_cost_{rnd}']
            print(f"  in_pocket_cost_{rnd}: "
                  f"non-null={rdf[f'in_pocket_cost_{rnd}'].notna().sum()}, "
                  f"mean={rdf[f'in_pocket_cost_{rnd}'].mean():,.0f}")

    # ========================================================================
    print_section("STEP 4: Merging rounds into single wide DataFrame")
    # ========================================================================

    # Merge all rounds on HHID
    merged = round_dfs['Y1R3'][['HHID']].copy()
    for rnd in ['Y1R3', 'Y2R2', 'Y2R3']:
        rdf = round_dfs[rnd].drop(columns=['HHID'], errors='ignore')
        rdf['HHID'] = round_dfs[rnd]['HHID']
        merged = merged.merge(rdf, on='HHID', how='outer', suffixes=('', f'_dup_{rnd}'))

    # Drop duplicate columns if any
    dup_cols = [c for c in merged.columns if '_dup_' in c]
    if dup_cols:
        merged = merged.drop(columns=dup_cols)

    merged = merged.drop_duplicates(subset='HHID')
    print(f"  Merged input data: {merged.shape[0]} rows x {merged.shape[1]} columns")
    print(f"  Unique HHIDs: {merged['HHID'].nunique()}")

    # ========================================================================
    print_section("STEP 5: Merging with regression panel")
    # ========================================================================

    reg = pd.read_pickle(REG_DATA)
    print(f"  Existing regression panel: {reg.shape[0]} rows x {reg.shape[1]} columns")

    # Drop any pre-existing input variables to avoid conflicts
    input_var_prefixes = [
        'hired_labor_cost_Rs_', 'hired_labor_count_', 'hired_female_count_',
        'hired_female_share_', 'own_male_persondays_', 'own_female_persondays_',
        'own_total_persondays_', 'own_female_share_', 'own_male_hours_',
        'own_female_hours_', 'fertilizer_cost_', 'pesticide_cost_',
        'herbicide_cost_', 'chemical_cost_', 'bio_input_count_',
        'machinery_hire_cost_', 'machinery_own_cost_', 'machinery_total_cost_',
        'seed_cost_', 'total_input_cost_',
        'fuel_cost_', 'power_cost_', 'irrigation_cost_', 'energy_cost_',
        'nf_input_cost_', 'out_of_pocket_cost_', 'in_pocket_cost_',
        'seed_own_', 'seed_purchased_', 'seed_certified_', 'seed_source_count_',
        'mach_use_', 'mach_cost_', 'mach_type_count_',
    ]
    existing_to_drop = [c for c in reg.columns
                        if any(c.startswith(p) for p in input_var_prefixes)]
    # Also drop per-acre, ihs, log, winsorized versions
    existing_to_drop += [c for c in reg.columns
                         if any(c.startswith(p) for p in input_var_prefixes)
                         or (any(p in c for p in input_var_prefixes)
                             and any(c.endswith(s) for s in ['_pa', '_ihs', '_log', '_w99']))]
    existing_to_drop = list(set(existing_to_drop))
    if existing_to_drop:
        reg = reg.drop(columns=existing_to_drop, errors='ignore')
        print(f"  Dropped {len(existing_to_drop)} pre-existing input variable columns")

    # Ensure HHID is same type
    if 'HHID' in reg.columns:
        reg['HHID'] = pd.to_numeric(reg['HHID'], errors='coerce').astype('Int64')

    n_before = reg.shape[0]
    reg = reg.merge(merged, on='HHID', how='left')
    print(f"  After merge: {reg.shape[0]} rows x {reg.shape[1]} columns")
    assert reg.shape[0] == n_before, f"Row count changed! {n_before} -> {reg.shape[0]}"

    # ========================================================================
    print_section("STEP 6: Creating per-acre, IHS, log, and winsorized versions")
    # ========================================================================

    # Identify cost variables (all numeric input variables ending in a round label)
    cost_vars = [c for c in merged.columns if c != 'HHID' and
                 any(c.endswith(f'_{r}') for r in ['Y1R3', 'Y2R2', 'Y2R3'])]

    # Exclude share, count, and binary indicator variables from cost transforms
    share_and_count_vars = [c for c in cost_vars
                            if 'share' in c or 'bio_input_count' in c]
    binary_vars = [c for c in cost_vars
                   if c.startswith('mach_use_')
                   or c.startswith('seed_own_')
                   or c.startswith('seed_purchased_')
                   or c.startswith('seed_certified_')]
    transform_vars = [c for c in cost_vars if c not in share_and_count_vars
                      and c not in binary_vars
                      and not c.endswith('_count_Y1R3')
                      and not c.endswith('_count_Y2R2')
                      and not c.endswith('_count_Y2R3')]

    # Per-acre versions
    nsa_col = 'net_sown_area'
    if nsa_col in reg.columns:
        nsa = pd.to_numeric(reg[nsa_col], errors='coerce')
        nsa_safe = nsa.replace(0, np.nan)
        for var in transform_vars:
            reg[f'{var}_pa'] = reg[var] / nsa_safe
        print(f"  Created {len(transform_vars)} per-acre variables (_pa)")
    else:
        print(f"  WARNING: '{nsa_col}' not found in panel — skipping per-acre")

    # IHS transforms
    for var in transform_vars:
        reg[f'{var}_ihs'] = np.arcsinh(reg[var])
    print(f"  Created {len(transform_vars)} IHS-transformed variables (_ihs)")

    # Log transforms
    for var in transform_vars:
        reg[f'{var}_log'] = np.log1p(reg[var].clip(lower=0))
    print(f"  Created {len(transform_vars)} log-transformed variables (_log)")

    # Winsorized at 99th percentile
    for var in transform_vars:
        reg[f'{var}_w99'] = winsorize_99(reg[var])
    print(f"  Created {len(transform_vars)} winsorized variables (_w99)")

    # Also create per-acre + IHS for winsorized
    if nsa_col in reg.columns:
        for var in transform_vars:
            reg[f'{var}_w99_pa'] = reg[f'{var}_w99'] / nsa_safe
            reg[f'{var}_w99_ihs'] = np.arcsinh(reg[f'{var}_w99'])
        print(f"  Created {len(transform_vars)} winsorized per-acre + IHS variables")

    # ========================================================================
    print_section("STEP 7: Saving updated regression panel")
    # ========================================================================

    reg.to_pickle(REG_DATA)
    print(f"  Saved: {REG_DATA}")
    print(f"  Final shape: {reg.shape[0]} rows x {reg.shape[1]} columns")

    # ========================================================================
    print_section("STEP 8: Summary Statistics")
    # ========================================================================

    # All new variables
    new_vars = [c for c in merged.columns if c != 'HHID']
    print(f"\n  Total new base variables: {len(new_vars)}")
    print(f"  Total columns added (incl. transforms): "
          f"{reg.shape[1] - (reg.shape[1] - len([c for c in reg.columns if any(c.startswith(v) or c == v for v in new_vars)]))}")

    print(f"\n  {'Variable':<40} {'N':>6} {'Mean':>12} {'Median':>12} {'Min':>12} {'Max':>12}")
    print(f"  {'-'*40} {'-'*6} {'-'*12} {'-'*12} {'-'*12} {'-'*12}")

    for var in sorted(new_vars):
        if var in reg.columns:
            s = reg[var]
            n = s.notna().sum()
            if n > 0:
                print(f"  {var:<40} {n:>6} {s.mean():>12,.2f} {s.median():>12,.2f} "
                      f"{s.min():>12,.2f} {s.max():>12,.2f}")
            else:
                print(f"  {var:<40} {n:>6} {'---':>12} {'---':>12} {'---':>12} {'---':>12}")

    # Coverage summary by category
    print(f"\n  --- Coverage by Category (non-null counts in 917-HH panel) ---")
    categories = {
        'Hired Labor': [v for v in new_vars if v.startswith('hired_')],
        'Own Labor': [v for v in new_vars if v.startswith('own_')],
        'Chemical Costs': [v for v in new_vars if any(v.startswith(p) for p in
                          ['fertilizer_', 'pesticide_', 'herbicide_', 'chemical_cost_'])],
        'Bio-Inputs': [v for v in new_vars if v.startswith('bio_input_')],
        'Machinery': [v for v in new_vars if v.startswith('machinery_')],
        'Seed Costs': [v for v in new_vars if v.startswith('seed_cost_')],
        'Energy Costs': [v for v in new_vars if any(v.startswith(p) for p in
                         ['fuel_cost_', 'power_cost_', 'irrigation_cost_', 'energy_cost_'])],
        'NF Input Costs': [v for v in new_vars if v.startswith('nf_input_cost_')],
        'Out-of-Pocket Cost': [v for v in new_vars if v.startswith('out_of_pocket_cost_')],
        'In-Pocket Cost': [v for v in new_vars if v.startswith('in_pocket_cost_')],
        'Total Input Cost': [v for v in new_vars if v.startswith('total_input_cost_')],
    }

    for cat, vars_list in categories.items():
        print(f"\n  {cat}:")
        for var in sorted(vars_list):
            if var in reg.columns:
                n = reg[var].notna().sum()
                pct = 100 * n / reg.shape[0]
                print(f"    {var:<38} {n:>5}/{reg.shape[0]} ({pct:>5.1f}%)")

    print(f"\n{'=' * 70}")
    print(f"  DONE. Updated panel saved to: {REG_DATA}")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()
