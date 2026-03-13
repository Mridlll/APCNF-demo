"""
reg_00_data_prep.py -- Data preparation for PMDS impact regression study.

Steps:
  1. Load Expanded_Regression_Dataset.csv (917 rows x 372 cols)
  2. Encode categorical/text variables into numeric
  3. Produce Table 1 (Summary Statistics) and Table 2 (Balance Table)
  4. Test differential attrition
  5. Save analysis-ready DataFrame to regression/output/reg_analysis_data.pkl

Run:  python reg_00_data_prep.py   (from the regression/ directory)
"""

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reg_utils import *
from reg_utils import _stars

from scipy import stats

# ============================================================================
# Paths  (update these to point to your local data files)
# ============================================================================

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'Expanded_Regression_Dataset.csv')
OUT_DIR   = os.path.join(os.path.dirname(__file__), 'output')
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================================
# 1. LOAD DATA
# ============================================================================

print("=" * 70)
print("STEP 1: Loading data")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
print(f"  Loaded: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"  Columns with all NaN: {df.columns[df.isna().all()].tolist()}")

# ============================================================================
# 2. ENCODE CATEGORICAL VARIABLES
# ============================================================================

print("\n" + "=" * 70)
print("STEP 2: Encoding categorical variables")
print("=" * 70)

# --- 2a. Education ordinal mappings ---

EDU_ORD_MAP = {
    'Illiterate': 0,
    'Literate without formal schooling': 1,
    'Formal schooling below primary': 2,
    'Formal schooling primary (completed  IV standard)': 3,
    'Formal schooling primary (completed IV standard)': 3,
    'Formal schooling middle (completed VIII standard)': 4,
    'Formal schooling secondary (completed X standard)': 5,
    'Formal schooling higher secondary (completed XII standard)': 6,
    'Diploma/certificate': 7,
    'Graduate and above': 8,
}

df['edu_hh_head_ord'] = df['Education level of Household Head'].map(EDU_ORD_MAP)
df['edu_woman_ord'] = df['Education level of most educated woman '].map(EDU_ORD_MAP)
print(f"  edu_hh_head_ord: {df['edu_hh_head_ord'].notna().sum()} non-null, "
      f"mean={df['edu_hh_head_ord'].mean():.2f}")
print(f"  edu_woman_ord:   {df['edu_woman_ord'].notna().sum()} non-null, "
      f"mean={df['edu_woman_ord'].mean():.2f}")

# --- 2b. Caste dummies (General is reference) ---

caste_col = 'Caste '  # trailing space
df['caste_SC']  = (df[caste_col] == 'Scheduled caste').astype(float)
df['caste_ST']  = (df[caste_col] == 'Scheduled tribe').astype(float)
df['caste_OBC'] = (df[caste_col] == 'Other backward classes').astype(float)
# Set NaN where original is NaN
for c in ['caste_SC', 'caste_ST', 'caste_OBC']:
    df.loc[df[caste_col].isna(), c] = np.nan
print(f"  Caste dummies created (SC/ST/OBC), General=reference, "
      f"{df[caste_col].notna().sum()} non-null")

# --- 2c. Religion dummies (Hinduism is reference) ---

religion_col = 'Religion '  # trailing space
df['religion_Islam']        = (df[religion_col] == 'Islam').astype(float)
df['religion_Christianity'] = (df[religion_col] == 'Christianity').astype(float)
df['religion_Others']       = (df[religion_col] == 'Others').astype(float)
for c in ['religion_Islam', 'religion_Christianity', 'religion_Others']:
    df.loc[df[religion_col].isna(), c] = np.nan
print(f"  Religion dummies created (Islam/Christianity/Others), "
      f"Hinduism=reference, {df[religion_col].notna().sum()} non-null")

# --- 2d. Occupation dummies (casual_nonag is reference) ---

occ_col = "Household's primary occupation"
df['occ_cultivation'] = (df[occ_col] == 'Cultivation').astype(float)
df['occ_ag_labour']   = (df[occ_col] == 'Agricultural labour').astype(float)
df['occ_wage']        = (df[occ_col] == 'Wage/salaried employment').astype(float)
df['occ_non_ag']      = (df[occ_col] == 'Non-agricultural enterprises').astype(float)
df['occ_pension']     = (df[occ_col] == 'Pensions/remittances').astype(float)
# casual_nonag is the reference category, so not included as dummy
for c in ['occ_cultivation', 'occ_ag_labour', 'occ_wage', 'occ_non_ag', 'occ_pension']:
    df.loc[df[occ_col].isna(), c] = np.nan
print(f"  Occupation dummies created (5 categories), "
      f"casual_nonag=reference, {df[occ_col].notna().sum()} non-null")

# --- 2e. Gender binary ---

df['hh_head_male'] = df['HHhead_gen_Y1R3'].map({'Male': 1, 'Female': 0})
print(f"  hh_head_male: {df['hh_head_male'].notna().sum()} non-null, "
      f"mean={df['hh_head_male'].mean():.3f}")

# --- 2f. MNREGA, ration card, bovine binaries ---

df['mnrega_bin']     = df['Are you a part of MNREGA'].map({'yes': 1, 'no': 0})
df['ration_card_bin'] = df['Do you have a ration card?'].map({'yes': 1, 'no': 0})
df['bovine_bin']     = df['Bovine ownership'].map({'Yes': 1, 'No': 0})
print(f"  mnrega_bin:     {df['mnrega_bin'].notna().sum()} non-null, "
      f"mean={df['mnrega_bin'].mean():.3f}")
print(f"  ration_card_bin:{df['ration_card_bin'].notna().sum()} non-null, "
      f"mean={df['ration_card_bin'].mean():.3f}")
print(f"  bovine_bin:     {df['bovine_bin'].notna().sum()} non-null, "
      f"mean={df['bovine_bin'].mean():.3f}")

# --- 2f2. Irrigation binary ---
df['irrigation_Y1R3'] = df['w0_Y1R3'].map({'Yes': 1, 'No': 0})
print(f"  irrigation_Y1R3: {df['irrigation_Y1R3'].notna().sum()} non-null, "
      f"mean={df['irrigation_Y1R3'].mean():.3f}")

# --- 2g. Rename net_sown_area ---

df['net_sown_area'] = df['net_sown_area (in Acres)']
print(f"  net_sown_area renamed: mean={df['net_sown_area'].mean():.2f}")

# --- 2h. Collapse pmds_cohort: continuing_all -> continuing_recent ---

n_before = (df['pmds_cohort'] == 'continuing_all').sum()
df['pmds_cohort'] = df['pmds_cohort'].replace('continuing_all', 'continuing_recent')
print(f"  pmds_cohort: collapsed {n_before} 'continuing_all' into 'continuing_recent'")
print(f"  Cohort distribution:\n{df['pmds_cohort'].value_counts().to_string()}")

# --- 2i. NF practice columns -> binary (0/1) ---

nf_cols = [c for c in df.columns
           if c.startswith('nf_')
           and c not in ['nf_duration', 'nf_pmds ', 'nf_pmds_combination']]

nf_converted = 0
for col in nf_cols:
    if df[col].dtype == object:
        # Determine which values mean "Yes"
        unique_vals = df[col].dropna().unique()
        yes_vals = [v for v in unique_vals
                    if v.lower().startswith('yes')
                    or v == 'Yes']
        no_vals = [v for v in unique_vals
                   if v.lower().startswith('no')
                   or v.lower().startswith('did not')
                   or v == 'No']

        # Map: any yes-like -> 1, any no/did-not -> 0, preserve NaN
        mapping = {}
        for v in yes_vals:
            mapping[v] = 1
        for v in no_vals:
            mapping[v] = 0

        if mapping:
            df[col] = df[col].map(mapping)
            nf_converted += 1

print(f"  NF practice columns: converted {nf_converted} string columns to binary")

# Verify all nf_ cols are now numeric
nf_still_object = [c for c in nf_cols if df[c].dtype == object]
if nf_still_object:
    print(f"  WARNING: {len(nf_still_object)} NF columns still object type:")
    for c in nf_still_object:
        print(f"    {c}: {df[c].dropna().unique()[:5]}")

# ============================================================================
# 2j. PMDS CROP DUMMIES (from raw Y2R3 pickle)
# ============================================================================

print("\n" + "=" * 70)
print("STEP 2j: Creating PMDS crop dummies")
print("=" * 70)

RAW_PKL_PATH = os.path.join(os.path.dirname(__file__), '..', 'APCNF Y2R3-Y3R1_WIDE_08_11_2024 (1).pkl')
raw = pd.read_pickle(RAW_PKL_PATH)

# Crop category definitions
PADDY = {'Paddy'}
PULSES = {'Urad', 'Tur (Arhar)', 'Moong', 'Masur', 'Horse Gram',
          'Beans (Pulses)', 'Gram', 'Other Pulses'}
VEGETABLES = {'Chillies', 'Green Chillies', 'Tomato', 'Brinjal',
              "Lady'S Finger (Bhindi)", 'Onion', 'Bitter Gourd',
              'Bottle Gourd (Lauki)', 'Cabbage', 'Cauliflower', 'Cucumber',
              'Peas (Vegetable) (Green)', 'Spinach', 'Other Vegetables',
              'Other Leafy Vegetable', 'Other Gourds', 'Drumstick',
              'Colocasia/Arum', 'Elephant Foot Yam', 'Sweet Potato',
              'Watermelon', 'Other Tuber Crop', 'Amaranths (Chaulai)'}
CASH_CROPS = {'Cotton', 'Tobacco', 'Sugarcane', 'Ground Nut', 'Castor Seed',
              'Sesamum (Til)', 'Soyabean', 'Sunflower', 'Linseed', 'Oil Palm',
              'Turmeric'}
OTHER_CEREALS = {'Maize', 'Jowar', 'Bajra', 'Ragi', 'Small Millets',
                 'Other Cereals'}

# Extract crop names per HHID from raw data (aggregate across rows — raw is long-format)
newcrop_name_cols = [c for c in raw.columns
                     if c.startswith('newcrop_name_')
                     and not c.startswith('newcrop_namet')]

hhid_crops = {}  # HHID_str -> set of crop names
for _, row in raw.iterrows():
    hhid_str = str(row['HHID'])
    if hhid_str not in hhid_crops:
        hhid_crops[hhid_str] = set()
    for c in newcrop_name_cols:
        if pd.notna(row[c]):
            hhid_crops[hhid_str].add(row[c])

crop_records = []
for hhid_str, crops in hhid_crops.items():
    crop_records.append({
        'HHID_str': hhid_str,
        'pmds_crop_paddy':         int(bool(crops & PADDY)),
        'pmds_crop_pulses':        int(bool(crops & PULSES)),
        'pmds_crop_vegetables':    int(bool(crops & VEGETABLES)),
        'pmds_crop_cash':          int(bool(crops & CASH_CROPS)),
        'pmds_crop_cereals_other': int(bool(crops & OTHER_CEREALS)),
    })

crop_df = pd.DataFrame(crop_records)

# Merge into regression data (match via string HHID)
df['HHID_str'] = df['HHID'].astype(str)
df = df.merge(crop_df, on='HHID_str', how='left', suffixes=('', '_raw'))
df.drop(columns=['HHID_str'], inplace=True)

# Non-PMDS farmers and unmatched -> 0 on all crop dummies
crop_dummy_cols = ['pmds_crop_paddy', 'pmds_crop_pulses', 'pmds_crop_vegetables',
                   'pmds_crop_cash', 'pmds_crop_cereals_other']
for c in crop_dummy_cols:
    df[c] = df[c].fillna(0).astype(int)
    # Zero out for non-PMDS farmers (crop dummies only meaningful for adopters)
    df.loc[df['pmds_Y2R3'] == 0, c] = 0

# Report
pmds_mask = df['pmds_Y2R3'] == 1
n_pmds = pmds_mask.sum()
print(f"  PMDS crop dummies created for {n_pmds} adopters:")
for c in crop_dummy_cols:
    n = df.loc[pmds_mask, c].sum()
    pct = 100 * n / n_pmds
    print(f"    {c:30s}: {n:3d} ({pct:.0f}%)")
no_crop = (df.loc[pmds_mask, crop_dummy_cols].sum(axis=1) == 0).sum()
print(f"    {'(no crop data)':30s}: {no_crop:3d} ({100*no_crop/n_pmds:.0f}%)")

del raw  # free memory

# ============================================================================
# 3. TABLE 1: SUMMARY STATISTICS
# ============================================================================

print("\n" + "=" * 70)
print("STEP 3: Creating Table 1 — Summary Statistics")
print("=" * 70)

# --- 3a. By PMDS cohort ---

OUTCOME_VARS_Y1R3 = [
    'hdds_Y1R3', 'diet_healthy_score_Y1R3', 'diet_unhealthy_score_Y1R3',
    'emp_participation_score_Y1R3', 'emp_autonomy_score_Y1R3',
    'emp_food_autonomy_Y1R3',
    'kg_has_Y1R3', 'fruit_has_Y1R3', 'fruit_count_Y1R3',
    'Cropping_Intensity',
]

OUTCOME_VARS_Y2R3 = [
    'hdds_Y2R3', 'diet_healthy_score_Y2R3', 'diet_unhealthy_score_Y2R3',
    'emp_participation_score_Y2R3', 'emp_autonomy_score_Y2R3',
    'emp_food_autonomy_Y2R3',
    'kg_has_Y2R3', 'fruit_has_Y2R3', 'fruit_count_Y2R3',
    'Cropping_Intensity',
]

COHORT_ORDER = ['never', 'new_adopter', 'continuing_recent', 'dropper_recent']


def build_cohort_summary(df, cohort_col='pmds_cohort'):
    """Build summary stats by PMDS cohort with t-tests vs never."""
    rows = []
    never_mask = df[cohort_col] == 'never'

    for y1_var, y2_var in zip(OUTCOME_VARS_Y1R3, OUTCOME_VARS_Y2R3):
        var_label = y2_var.replace('_Y2R3', '').replace('_Y1R3', '')

        for round_label, var in [('Y1R3', y1_var), ('Y2R3', y2_var)]:
            row = {'Variable': var_label, 'Round': round_label}

            for cohort in COHORT_ORDER:
                mask = df[cohort_col] == cohort
                vals = df.loc[mask, var].dropna()
                row[f'{cohort}_mean'] = vals.mean()
                row[f'{cohort}_sd'] = vals.std()
                row[f'{cohort}_N'] = len(vals)

            # T-tests for Y2R3: never vs each treatment cohort
            if round_label == 'Y2R3':
                never_vals = df.loc[never_mask, var].dropna()
                for cohort in COHORT_ORDER[1:]:
                    mask = df[cohort_col] == cohort
                    cohort_vals = df.loc[mask, var].dropna()
                    if len(cohort_vals) > 1 and len(never_vals) > 1:
                        t_stat, p_val = stats.ttest_ind(
                            never_vals, cohort_vals, equal_var=False)
                        row[f'ttest_never_vs_{cohort}_p'] = p_val
                    else:
                        row[f'ttest_never_vs_{cohort}_p'] = np.nan

            rows.append(row)

    return pd.DataFrame(rows)


cohort_summary = build_cohort_summary(df)
print("  Table 1a (By Cohort) shape:", cohort_summary.shape)

# Print summary
print("\n  Key Y2R3 outcomes by cohort (means):")
y2_rows = cohort_summary[cohort_summary['Round'] == 'Y2R3']
for _, r in y2_rows.iterrows():
    line = f"    {r['Variable']:35s}"
    for coh in COHORT_ORDER:
        line += f"  {coh[:8]}={r[f'{coh}_mean']:6.2f}"
    # Show p-values for significant comparisons
    for coh in COHORT_ORDER[1:]:
        p_col = f'ttest_never_vs_{coh}_p'
        if p_col in r and pd.notna(r[p_col]) and r[p_col] < 0.1:
            line += f"  [p_never_vs_{coh[:4]}={r[p_col]:.3f}]"
    print(line)

# --- 3b. By ACZ ---

def build_acz_summary(df):
    """Build summary by Agro-Climatic Zone."""
    rows = []
    for acz in sorted(df['ACZ'].dropna().unique()):
        mask = df['ACZ'] == acz
        sub = df[mask]
        row = {
            'ACZ': acz,
            'N': len(sub),
            'PMDS_adoption_rate_Y2R3': sub['pmds_Y2R3'].mean(),
            'mean_hdds_Y2R3': sub['hdds_Y2R3'].mean(),
            'mean_hdds_Y1R3': sub['hdds_Y1R3'].mean(),
            'mean_emp_participation_Y2R3': sub['emp_participation_score_Y2R3'].mean(),
            'mean_emp_participation_Y1R3': sub['emp_participation_score_Y1R3'].mean(),
            'mean_diet_healthy_Y2R3': sub['diet_healthy_score_Y2R3'].mean(),
            'mean_diet_unhealthy_Y2R3': sub['diet_unhealthy_score_Y2R3'].mean(),
            'mean_kg_has_Y2R3': sub['kg_has_Y2R3'].mean(),
            'mean_fruit_has_Y2R3': sub['fruit_has_Y2R3'].mean(),
        }
        rows.append(row)
    return pd.DataFrame(rows)


acz_summary = build_acz_summary(df)
print(f"\n  Table 1b (By ACZ) shape: {acz_summary.shape}")
print(acz_summary.to_string(index=False))

# Save Table 1
table1_path = os.path.join(OUT_DIR, 'Table_1_Summary_Stats.xlsx')

if HAS_OPENPYXL:
    with pd.ExcelWriter(table1_path, engine='openpyxl') as writer:
        cohort_summary.to_excel(writer, sheet_name='By Cohort', index=False)
        acz_summary.to_excel(writer, sheet_name='By ACZ', index=False)

    # Apply formatting via openpyxl
    wb = openpyxl.load_workbook(table1_path)
    for sheet_name in ['By Cohort', 'By ACZ']:
        ws = wb[sheet_name]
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
    wb.save(table1_path)
else:
    with pd.ExcelWriter(table1_path) as writer:
        cohort_summary.to_excel(writer, sheet_name='By Cohort', index=False)
        acz_summary.to_excel(writer, sheet_name='By ACZ', index=False)

print(f"\n  Saved Table 1 -> {table1_path}")

# ============================================================================
# 4. TABLE 2: BALANCE TABLE
# ============================================================================

print("\n" + "=" * 70)
print("STEP 4: Creating Table 2 — Balance Table")
print("=" * 70)

BALANCE_VARS = {
    'HHhead_age_Y1R3': 'HH head age',
    'hh_head_male': 'HH head male',
    'Household Size': 'Household size',
    'edu_hh_head_ord': 'Education (HH head, ordinal)',
    'edu_woman_ord': 'Education (woman, ordinal)',
    'caste_SC': 'Caste: SC',
    'caste_ST': 'Caste: ST',
    'caste_OBC': 'Caste: OBC',
    'occ_cultivation': 'Occupation: Cultivation',
    'occ_ag_labour': 'Occupation: Ag labour',
    'occ_wage': 'Occupation: Wage/salary',
    'occ_non_ag': 'Occupation: Non-ag enterprise',
    'occ_pension': 'Occupation: Pension/remittance',
    'mnrega_bin': 'MNREGA member',
    'ration_card_bin': 'Has ration card',
    'bovine_bin': 'Owns bovines',
    'net_sown_area': 'Net sown area (acres)',
    'nf_duration': 'NF duration (years)',
    'hdds_Y1R3': 'HDDS (baseline)',
    'diet_healthy_score_Y1R3': 'Healthy diet score (baseline)',
    'diet_unhealthy_score_Y1R3': 'Unhealthy diet score (baseline)',
    'emp_participation_score_Y1R3': 'Emp participation score (baseline)',
    'emp_autonomy_score_Y1R3': 'Emp autonomy score (baseline)',
    'emp_food_autonomy_Y1R3': 'Emp food autonomy (baseline)',
    'kg_has_Y1R3': 'Has kitchen garden (baseline)',
    'fruit_has_Y1R3': 'Has fruit trees (baseline)',
    'fruit_count_Y1R3': 'Fruit tree count (baseline)',
    'Cropping_Intensity': 'Cropping intensity',
}


def build_balance_table(df, treat_var='pmds_Y2R3', balance_vars=None):
    """Compare baseline characteristics: treat vs control.

    Uses Imbens & Rubin normalized difference:
        d = (m1 - m0) / sqrt((v1 + v0) / 2)
    """
    if balance_vars is None:
        balance_vars = BALANCE_VARS

    treat_mask = df[treat_var] == 1
    ctrl_mask  = df[treat_var] == 0

    rows = []
    for var, label in balance_vars.items():
        if var not in df.columns:
            print(f"  WARNING: {var} not in DataFrame, skipping")
            continue

        treat_vals = df.loc[treat_mask, var].dropna()
        ctrl_vals  = df.loc[ctrl_mask, var].dropna()

        m1, m0 = treat_vals.mean(), ctrl_vals.mean()
        v1, v0 = treat_vals.var(), ctrl_vals.var()
        n1, n0 = len(treat_vals), len(ctrl_vals)

        diff = m1 - m0

        # Normalized difference (Imbens & Rubin)
        denom = np.sqrt((v1 + v0) / 2)
        norm_diff = diff / denom if denom > 1e-10 else np.nan

        # T-test (Welch)
        if n1 > 1 and n0 > 1:
            t_stat, p_val = stats.ttest_ind(treat_vals, ctrl_vals, equal_var=False)
        else:
            t_stat, p_val = np.nan, np.nan

        rows.append({
            'Variable': label,
            'Mean (PMDS=1)': round(m1, 4),
            'SD (PMDS=1)': round(np.sqrt(v1), 4),
            'N (PMDS=1)': n1,
            'Mean (PMDS=0)': round(m0, 4),
            'SD (PMDS=0)': round(np.sqrt(v0), 4),
            'N (PMDS=0)': n0,
            'Difference': round(diff, 4),
            'Norm. Diff.': round(norm_diff, 4) if pd.notna(norm_diff) else np.nan,
            'p-value': round(p_val, 4) if pd.notna(p_val) else np.nan,
        })

    return pd.DataFrame(rows)


balance_df = build_balance_table(df)
print(f"  Table 2 shape: {balance_df.shape}")

# Print key balance results
print("\n  Balance table (pmds_Y2R3=1 vs 0):")
print(f"  {'Variable':40s} {'Diff':>8s} {'NormD':>8s} {'p-val':>8s}")
print("  " + "-" * 66)
for _, r in balance_df.iterrows():
    flag = " *" if pd.notna(r['p-value']) and r['p-value'] < 0.05 else ""
    nd = f"{r['Norm. Diff.']:.3f}" if pd.notna(r['Norm. Diff.']) else "   ."
    pv = f"{r['p-value']:.4f}" if pd.notna(r['p-value']) else "   ."
    print(f"  {r['Variable']:40s} {r['Difference']:8.4f} {nd:>8s} {pv:>8s}{flag}")

# Count imbalanced variables (|norm_diff| > 0.25)
imbalanced = balance_df[balance_df['Norm. Diff.'].abs() > 0.25]
print(f"\n  Variables with |Normalized Diff| > 0.25 (Imbens-Rubin threshold): "
      f"{len(imbalanced)}")
if len(imbalanced) > 0:
    for _, r in imbalanced.iterrows():
        print(f"    {r['Variable']}: norm_diff = {r['Norm. Diff.']:.3f}")

# Save Table 2
table2_path = os.path.join(OUT_DIR, 'Table_2_Balance.xlsx')
save_table_to_excel(balance_df, table2_path, title='Balance Table: PMDS=1 vs PMDS=0')
print(f"\n  Saved Table 2 -> {table2_path}")

# ============================================================================
# 5. DIFFERENTIAL ATTRITION TEST
# ============================================================================

print("\n" + "=" * 70)
print("STEP 5: Differential attrition test")
print("=" * 70)

# Create missingness indicator: 1 if hdds_Y1R3 is NaN
df['missing_Y1R3'] = df['hdds_Y1R3'].isna().astype(int)
n_missing = df['missing_Y1R3'].sum()
n_total = len(df)
print(f"  Observations with missing hdds_Y1R3: {n_missing}/{n_total} "
      f"({100 * n_missing / n_total:.1f}%)")

# Cross-tab: missing_Y1R3 vs pmds_Y2R3
cross = pd.crosstab(df['missing_Y1R3'], df['pmds_Y2R3'], margins=True)
print(f"\n  Cross-tab (missing_Y1R3 x pmds_Y2R3):")
print(cross.to_string())

# Regress: missing_Y1R3 ~ pmds_Y2R3 + controls
# Use time-invariant/Y2R3 controls that are available for ALL observations
# (Y1R3 controls would be NaN for the same rows that have missing_Y1R3=1)
attrition_controls = [
    'Household Size', 'edu_hh_head_ord', 'caste_SC', 'caste_ST', 'caste_OBC',
    'mnrega_bin', 'ration_card_bin', 'net_sown_area', 'nf_duration',
]

# Build regression DataFrame (drop rows missing any control)
att_vars = ['missing_Y1R3', 'pmds_Y2R3'] + attrition_controls
att_df = df[att_vars].dropna()
print(f"\n  Attrition regression N = {len(att_df)}")
print(f"    (of which missing_Y1R3=1: {att_df['missing_Y1R3'].sum()})")

y_att = att_df['missing_Y1R3']
X_att = att_df[['pmds_Y2R3'] + attrition_controls]
X_att = sm.add_constant(X_att)

att_model = sm.OLS(y_att, X_att).fit(cov_type='HC1')

print(f"\n  Dependent variable: missing_Y1R3 (1 = hdds_Y1R3 is missing)")
print(f"  Key coefficient -- pmds_Y2R3:")
pmds_coef = att_model.params['pmds_Y2R3']
pmds_se = att_model.bse['pmds_Y2R3']
pmds_p = att_model.pvalues['pmds_Y2R3']

if pd.notna(pmds_p):
    print(f"    coef = {pmds_coef:.4f}, SE = {pmds_se:.4f}, p = {pmds_p:.4f}")
    if pmds_p < 0.05:
        print("    >>> WARNING: Differential attrition detected (p < 0.05)!")
        print("    >>> Treatment status predicts missingness at baseline.")
    else:
        print("    >>> No evidence of differential attrition (p >= 0.05).")
else:
    print(f"    coef = {pmds_coef:.6f}, SE = {pmds_se:.6f}, p = NaN")
    print("    (p-value is NaN -- possible collinearity or insufficient variation)")

print(f"\n  Full attrition regression summary:")
print(f"  {'Variable':30s} {'Coef':>10s} {'SE':>10s} {'p-value':>10s}")
print("  " + "-" * 62)
for var in att_model.params.index:
    if var == 'const':
        continue
    c = att_model.params[var]
    s = att_model.bse[var]
    p = att_model.pvalues[var]
    star = _stars(p) if pd.notna(p) else ''
    pv_str = f"{p:10.4f}" if pd.notna(p) else "       NaN"
    print(f"  {var:30s} {c:10.4f} {s:10.4f} {pv_str}{star}")

print(f"  R-squared: {att_model.rsquared:.4f}")
if hasattr(att_model, 'fvalue') and pd.notna(att_model.fvalue):
    print(f"  F-statistic: {att_model.fvalue:.4f} (p={att_model.f_pvalue:.4f})")
else:
    print("  F-statistic: not available")

# ============================================================================
# 6. SAVE ANALYSIS-READY DATA
# ============================================================================

print("\n" + "=" * 70)
print("STEP 6: Saving analysis-ready DataFrame")
print("=" * 70)

pkl_path = os.path.join(OUT_DIR, 'reg_analysis_data.pkl')
df.to_pickle(pkl_path)
print(f"  Saved: {pkl_path}")
print(f"  Shape: {df.shape}")

# Print column summary
new_cols = [
    'edu_hh_head_ord', 'edu_woman_ord',
    'caste_SC', 'caste_ST', 'caste_OBC',
    'religion_Islam', 'religion_Christianity', 'religion_Others',
    'occ_cultivation', 'occ_ag_labour', 'occ_wage', 'occ_non_ag', 'occ_pension',
    'hh_head_male', 'mnrega_bin', 'ration_card_bin', 'bovine_bin',
    'net_sown_area', 'missing_Y1R3',
]
print(f"\n  Newly created columns ({len(new_cols)}):")
for c in new_cols:
    if c in df.columns:
        nn = df[c].notna().sum()
        m = df[c].mean() if nn > 0 else np.nan
        print(f"    {c:35s}  non-null={nn:4d}  mean={m:.3f}")

# Verify NF columns are numeric
nf_numeric = [c for c in df.columns if c.startswith('nf_') and df[c].dtype in ['float64', 'int64']]
nf_object  = [c for c in df.columns if c.startswith('nf_') and df[c].dtype == 'object']
print(f"\n  NF columns: {len(nf_numeric)} numeric, {len(nf_object)} still object")

# String columns kept for FE/clustering
str_cols = ['district', 'mandal', 'ACZ', 'pmds_cohort', 'gp', 'type',
            'nf_pmds ', 'nf_pmds_combination']
str_present = [c for c in str_cols if c in df.columns]
print(f"  String columns retained for FE/clustering: {str_present}")

print("\n" + "=" * 70)
print("DATA PREPARATION COMPLETE")
print("=" * 70)
print(f"  Output files:")
print(f"    1. {pkl_path}")
print(f"    2. {table1_path}")
print(f"    3. {table2_path}")
