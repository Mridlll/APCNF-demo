"""
Create a comprehensive formatted multi-sheet Excel file from the Expanded Regression Dataset.

Produces APCNF_Regression_Panel_Dataset.xlsx with four sheets:
  1. Panel Data - The full 917x372 dataset with formatting
  2. Data Dictionary - One row per variable with detailed metadata
  3. Variable Summary by Phase - Aggregate statistics and dataset overview
  4. Coverage Heatmap - Coverage matrix by variable group and round

Requirements: pandas, openpyxl
"""

import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side, numbers
from openpyxl.utils import get_column_letter

# ---------------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------------
CSV_PATH = os.path.join(os.path.dirname(__file__), 'Expanded_Regression_Dataset.csv')
XLSX_PATH = os.path.join(os.path.dirname(__file__), 'APCNF_Regression_Panel_Dataset.xlsx')

# ---------------------------------------------------------------------------
# Read data
# ---------------------------------------------------------------------------
print("Reading CSV ...")
df = pd.read_csv(CSV_PATH)
print(f"  Shape: {df.shape}")

all_columns = list(df.columns)
N_ROWS = df.shape[0]  # 917

# ---------------------------------------------------------------------------
# Identify original vs new columns (first 85 are original)
# ---------------------------------------------------------------------------
ORIGINAL_COUNT = 85
original_cols = set(all_columns[:ORIGINAL_COUNT])
new_cols = set(all_columns[ORIGINAL_COUNT:])

# ---------------------------------------------------------------------------
# Helper: determine the round from a column name suffix
# ---------------------------------------------------------------------------
def get_round(col: str) -> str:
    if col.endswith("_Y1R3"):
        return "Y1R3"
    if col.endswith("_Y2R2"):
        return "Y2R2"
    if col.endswith("_Y2R3"):
        return "Y2R3"
    # Check for round embedded in original columns too
    if "_Y1R3" in col:
        return "Y1R3"
    if "_Y2R2" in col:
        return "Y2R2"
    if "_Y2R3" in col:
        return "Y2R3"
    return "All/Cross-round"


# ---------------------------------------------------------------------------
# Helper: determine the phase
# ---------------------------------------------------------------------------
def get_phase(col: str) -> str:
    if col in original_cols:
        return "Original"

    # 3C: Diet Scores (check before 3A to catch diet_change, diet_healthy_score, diet_unhealthy_score)
    if col.startswith("hdds_") or \
       col.startswith("diet_healthy_score") or \
       col.startswith("diet_unhealthy_score") or \
       col == "diet_change":
        return "3C: Diet Scores"

    # 4B: Empowerment Indices (check before 4A)
    if col.startswith("emp_participation_score") or \
       col.startswith("emp_autonomy_score") or \
       col.startswith("emp_food_autonomy"):
        return "4B: Empowerment Indices"

    # 4A: Empowerment Domains
    if col.startswith("emp_"):
        return "4A: Empowerment"

    # 3B: Food Groups
    if col.startswith("fg_"):
        return "3B: Food Groups"

    # 3A: Diet Items (individual diet items)
    if col.startswith("diet_"):
        return "3A: Diet Items"

    # 2B: Fruit Trees
    if col.startswith("fruit_"):
        return "2B: Fruit Trees"

    # 2A: Kitchen Garden
    if col.startswith("kg_"):
        return "2A: Kitchen Garden"

    # 1C: PMDS Area & Crops
    if col.startswith("pmds_area_") or \
       col.startswith("pmds_crop_count_") or \
       col.startswith("pmds_months_"):
        return "1C: PMDS Area & Crops"

    # 1B: PMDS Cohort
    if re.match(r"pmds_Y\d", col) or \
       col == "pmds_cohort" or \
       col == "pmds_total_rounds" or \
       col.startswith("is_"):
        return "1B: PMDS Cohort"

    # 1A: PMDS Use Types
    if col.startswith("pmds_use_"):
        return "1A: PMDS Use Types"

    return "Original"


# ---------------------------------------------------------------------------
# Helper: determine variable type (MUST be specific, never "Various")
# ---------------------------------------------------------------------------
def get_variable_type(col: str, series: pd.Series) -> str:
    # --- New variables: pattern-based rules ---
    if col not in original_cols:
        # Categorical checks first
        if col == "pmds_cohort":
            return "Categorical"
        if col.startswith("pmds_use_combo"):
            return "Categorical"
        if col.startswith("pmds_months"):
            return "Categorical"
        if col.startswith("kg_location"):
            return "Categorical"

        # Binary checks
        if "_has_" in col or col.startswith("is_") or "_participate" in col:
            return "Binary"
        if col.startswith("fg_"):
            return "Binary"
        # Individual diet items (not scores/change)
        if col.startswith("diet_") and \
           not col.startswith("diet_healthy_score") and \
           not col.startswith("diet_unhealthy_score") and \
           col != "diet_change":
            return "Binary"
        # PMDS binary adoption
        if re.match(r"pmds_Y\d", col):
            return "Binary"
        # PMDS use binary (grazing, consumption, sale, soil)
        if col.startswith("pmds_use_") and not col.startswith("pmds_use_count") and not col.startswith("pmds_use_combo"):
            return "Binary"

        # Ordinal
        if "_decides" in col:
            return "Ordinal (1-3)"
        if "_input" in col or "_income" in col:
            return "Ordinal (0-3)"
        if "_personal" in col:
            return "Ordinal (1-4)"

        # Count/Score
        if "_count" in col or "_score" in col or \
           col.startswith("hdds_") or col == "pmds_total_rounds":
            return "Count/Score"

        # Continuous
        if "_area_" in col or col == "diet_change":
            return "Continuous"

        return "Numeric"

    # --- Original variables: infer from dtype and data ---
    s = series.dropna()
    if len(s) == 0:
        return "Numeric"

    if series.dtype == object:
        return "Categorical"

    # Check if binary (only 0 and 1)
    unique_vals = set(s.unique())
    if unique_vals.issubset({0, 1, 0.0, 1.0}):
        return "Binary"

    # Check if integer-valued
    if series.dtype in (np.int64, np.int32):
        return "Integer"

    # Float with only integer values
    if series.dtype == np.float64:
        if all(v == int(v) for v in s if not np.isnan(v)):
            int_vals = set(int(v) for v in s if not np.isnan(v))
            if int_vals.issubset({0, 1}):
                return "Binary"
            return "Integer"
        return "Continuous"

    return "Numeric"


# ---------------------------------------------------------------------------
# Helper: get scale/values string
# ---------------------------------------------------------------------------
def get_scale_values(col: str, series: pd.Series, var_type: str) -> str:
    if col not in original_cols:
        # PMDS use binary
        if col.startswith("pmds_use_grazing"):
            return "0=Not used, 1=Used for grazing"
        if col.startswith("pmds_use_consumption"):
            return "0=Not used, 1=Used for consumption"
        if col.startswith("pmds_use_sale"):
            return "0=Not used, 1=Used for sale"
        if col.startswith("pmds_use_soil"):
            return "0=Not used, 1=Used for soil"
        if col.startswith("pmds_use_count"):
            s = series.dropna()
            mx = int(s.max()) if len(s) > 0 else 4
            return f"0-{mx}"
        if col.startswith("pmds_use_combo"):
            s = series.dropna()
            uniques = sorted(s.unique().astype(str))
            if len(uniques) > 10:
                return ", ".join(uniques[:10]) + ", ..."
            return ", ".join(uniques)

        if col == "pmds_cohort":
            return "never, new_adopter, continuing_recent, dropper_recent, continuing_all"
        if col == "pmds_total_rounds":
            return "0-3"
        if col.startswith("is_"):
            return "0=No, 1=Yes"
        if re.match(r"pmds_Y\d", col):
            return "0=No, 1=Yes"

        if col.startswith("pmds_months"):
            s = series.dropna()
            uniques = sorted(s.unique().astype(str))
            if len(uniques) > 10:
                return ", ".join(uniques[:10]) + ", ..."
            return ", ".join(uniques)

        if col.startswith("kg_location"):
            s = series.dropna()
            if len(s) == 0:
                return "All NaN"
            uniques = sorted(s.unique().astype(str))
            if len(uniques) > 10:
                return ", ".join(uniques[:10]) + ", ..."
            return ", ".join(uniques)

        # Binary patterns
        if "_participate" in col:
            return "0=Does not participate, 1=Participates"
        if "_has_" in col:
            return "0=No, 1=Yes"
        if col.startswith("fg_"):
            return "0=Not consumed, 1=Consumed"
        if col.startswith("diet_") and var_type == "Binary":
            return "0=Not consumed, 1=Consumed"

        # Ordinal patterns
        if "_decides" in col:
            return "1=Other HH member, 2=Spouse, 3=Self"
        if "_input" in col or "_income" in col:
            return "0=No decisions, 1=No/few input, 2=Some input, 3=Most/all input"
        if "_personal" in col:
            return "1=Not at all, 2=Small extent, 3=Medium extent, 4=High extent"

        # Score patterns
        if col.startswith("hdds_"):
            return "0-10 (food groups consumed)"
        if col.startswith("diet_healthy_score"):
            return "0-7"
        if col.startswith("diet_unhealthy_score"):
            return "0-2"
        if col.startswith("emp_participation_score"):
            return "0-7"
        if col.startswith("emp_autonomy_score"):
            return "1-4"
        if col.startswith("emp_food_autonomy"):
            return "1-4"

        # Count variables
        if "_count" in col or "_score" in col:
            s = series.dropna()
            if len(s) > 0:
                return f"0-{int(s.max())}"
            return "0-N"

        # Continuous (area, diet_change)
        if var_type == "Continuous":
            s = series.dropna()
            if len(s) > 0:
                return f"{s.min():.2f}-{s.max():.2f}"
            return ""

    # --- Original variables: compute from data ---
    s = series.dropna()
    if len(s) == 0:
        return ""

    if var_type == "Binary":
        return "0=No, 1=Yes"

    if var_type == "Categorical":
        uniques = sorted(s.unique().astype(str))
        if len(uniques) > 10:
            return ", ".join(uniques[:10]) + ", ..."
        return ", ".join(uniques)

    if var_type == "Continuous":
        return f"{s.min():.2f}-{s.max():.2f}"

    if var_type == "Integer":
        mn, mx = int(s.min()), int(s.max())
        return f"{mn}-{mx}"

    if var_type == "Count/Score":
        s_num = pd.to_numeric(s, errors="coerce").dropna()
        if len(s_num) > 0:
            return f"0-{int(s_num.max())}"
        return ""

    # Numeric fallback
    try:
        s_num = pd.to_numeric(s, errors="coerce").dropna()
        if len(s_num) > 0:
            return f"{s_num.min():.2f}-{s_num.max():.2f}"
    except Exception:
        pass
    return ""


# ---------------------------------------------------------------------------
# Round labels
# ---------------------------------------------------------------------------
_round_labels = {
    "Y1R3": "Year 1 Round 3",
    "Y2R2": "Year 2 Round 2",
    "Y2R3": "Year 2 Round 3",
}

# ---------------------------------------------------------------------------
# Description helpers
# ---------------------------------------------------------------------------

# Empowerment domain full names
_emp_domain_names = {
    "foodcrop": "food crop farming",
    "cashcrop": "cash crop farming",
    "livestock": "livestock management",
    "nonfarm": "non-farm economic activities",
    "wage": "wage/salary employment",
    "major_exp": "major household expenditures",
    "minor_exp": "minor household expenditures",
}

# Diet item descriptions
_diet_item_desc = {
    "rice": "Consumed rice/rice products in past 24 hours",
    "wheat": "Consumed wheat/wheat products in past 24 hours",
    "millet": "Consumed millet/sorghum/other grains in past 24 hours",
    "tuber": "Consumed potatoes/yams/cassava/other tubers in past 24 hours",
    "pulses": "Consumed lentils/beans/peas/other pulses in past 24 hours",
    "orange_veg": "Consumed orange-fleshed vegetables (pumpkin, carrot, sweet potato)",
    "dark_greens": "Consumed dark green leafy vegetables",
    "other_veg": "Consumed other vegetables",
    "vit_a_fruit": "Consumed vitamin A-rich fruits (mango, papaya)",
    "citrus": "Consumed citrus fruits",
    "other_fruit": "Consumed other fruits",
    "baked_sweet": "Consumed baked/grain-based sweets",
    "other_sweet": "Consumed other sweets/candy/chocolate",
    "eggs": "Consumed eggs",
    "cheese": "Consumed cheese/paneer",
    "yogurt": "Consumed yogurt/curd",
    "processed_meat": "Consumed processed meat",
    "red_meat": "Consumed red meat (beef, lamb, goat)",
    "pork": "Consumed pork",
    "fish": "Consumed fish/seafood",
    "poultry": "Consumed chicken/poultry",
    "nuts": "Consumed nuts/seeds",
    "chips": "Consumed chips/crisps/salty snacks",
    "instant_noodle": "Consumed instant noodles/packaged snacks",
    "fried": "Consumed fried foods",
    "milk": "Consumed milk/milk products",
    "sugary_drink": "Consumed sugary drinks/soda",
    "juice": "Consumed juice/fruit drinks",
    "fast_food": "Consumed fast food/restaurant food",
}

# Food group descriptions
_fg_desc = {
    "grains": "Any grains consumed (rice, wheat, millet)",
    "tubers": "Any tubers consumed",
    "pulses": "Any pulses consumed",
    "vegetables": "Any vegetables consumed (orange, dark green, other)",
    "fruits": "Any fruits consumed (vitamin A-rich, citrus, other)",
    "sweets": "Any sweets consumed (baked, other)",
    "animal": "Any animal products consumed (eggs, cheese, yogurt, meat, fish, poultry)",
    "nuts": "Any nuts/seeds consumed",
    "snacks": "Any processed snacks consumed (chips, noodles, fried)",
    "dairy_bev": "Any dairy/beverages consumed (milk, sugary drinks, juice)",
}

# Original column descriptions
_original_col_desc = {
    "HHID": "Unique household identifier",
    "UID": "Unique respondent identifier",
    "net_sown_area (in Acres)": "Net sown area in acres",
    "Total land used": "Total land area used by household",
    "Cropping_Intensity": "Cropping intensity index",
    "type": "Household type classification",
    "district": "District name",
    "mandal": "Mandal (sub-district) name",
    "gp": "Gram Panchayat (village council) name",
    "nf_pmds_combination": "PMDS practice combination code",
    "ACZ": "Agro-climatic zone",
    "nf_duration": "Duration of natural farming practice",
    "Household Size": "Number of members in household",
    "Are you a part of MNREGA": "Whether household participates in MNREGA program",
    "Do you have a ration card?": "Whether household holds a ration card",
    "Education level of Household Head": "Education attainment of household head",
    "Education level of most educated woman ": "Education attainment of most educated woman in household",
    "Household's primary occupation": "Primary occupation of the household",
    "Caste ": "Caste category of the household",
    "Religion ": "Religion of the household",
    "Bovine ownership": "Whether household owns bovine animals",
}


def _parse_original_col_name(col: str) -> str:
    """Parse an original column name into a human-readable description."""
    # Check explicit mapping first
    if col in _original_col_desc:
        return _original_col_desc[col]

    # Detect round suffix
    rnd_suffix = ""
    base = col
    for rnd_code, rnd_label in _round_labels.items():
        if f"_{rnd_code}" in col:
            rnd_suffix = f" in {rnd_label}"
            base = col.replace(f"_{rnd_code}", "").replace(f" {rnd_code}", "")
            break

    # Specific patterns for original columns
    if "crop_area" in base:
        return f"Crop area measurement (in acres){rnd_suffix}"
    if base.startswith("ttl_r"):
        return f"Total area in Rabi season (in acres){rnd_suffix}"
    if base.startswith("ttl_k"):
        return f"Total area in Kharif season (in acres){rnd_suffix}"
    if base.startswith("ttl_") or base.startswith("ttl "):
        return f"Total area (in acres){rnd_suffix}"
    if "nf_pmds" in base and base.startswith("nf_pmds"):
        return f"PMDS adoption status{rnd_suffix}"
    if base.startswith("nf_pmds"):
        return f"PMDS adoption status{rnd_suffix}"
    if base.startswith("CI_") or "CI_" in base:
        return f"Cropping intensity index{rnd_suffix}"
    if base.startswith("HHhead_age"):
        return f"Age of household head{rnd_suffix}"
    if base.startswith("HHhead_gen"):
        return f"Gender of household head{rnd_suffix}"
    if base.startswith("LILUK"):
        return f"Land inequality/use index{rnd_suffix}"
    if base.startswith("nf_kash"):
        return f"Natural farming: Kashayam (botanical pest repellent) use{rnd_suffix}"
    if base.startswith("nf_ngrow"):
        return f"Natural farming: Neemastra/Ghana Jeevamrutham use{rnd_suffix}"
    if base.startswith("nf_mulch"):
        return f"Natural farming: Mulching practice{rnd_suffix}"
    if base.startswith("nf_bordercrop"):
        return f"Natural farming: Border crop practice{rnd_suffix}"
    if base.startswith("nf_trapcrop"):
        return f"Natural farming: Trap crop practice{rnd_suffix}"
    if base.startswith("nf_phero"):
        return f"Natural farming: Pheromone trap use{rnd_suffix}"
    if base.startswith("nf_sticky"):
        return f"Natural farming: Sticky trap use{rnd_suffix}"
    if base.startswith("nf_kgcrop"):
        return f"Natural farming: Kitchen garden crop practice{rnd_suffix}"
    if base.startswith("nf_bios_0") or base.startswith("nf_bios"):
        return f"Natural farming: Biostimulant/bio-input use{rnd_suffix}"
    if base.startswith("nf_biosghana"):
        return f"Natural farming: Ghana Jeevamrutham use{rnd_suffix}"
    if base.startswith("nf_biosdhrava"):
        return f"Natural farming: Dhravajeevamrutham use{rnd_suffix}"
    if base.startswith("newcrop_nf_beejm"):
        return f"Natural farming: Beejamrutham (seed treatment) on new crops{rnd_suffix}"
    if base.startswith("w0"):
        return f"Wage/labor cost indicator{rnd_suffix}"
    if base.startswith("fert_mono"):
        return f"Monocrop fertilizer use{rnd_suffix}"
    if base.startswith("pest_mono"):
        return f"Monocrop pesticide use{rnd_suffix}"
    if base.startswith("herb_mono"):
        return f"Monocrop herbicide use{rnd_suffix}"
    if base.startswith("cropharcombine"):
        return f"Crop harvest combination code{rnd_suffix}"
    if base.startswith("lab_hire"):
        return f"Hired labor indicator{rnd_suffix}"
    if base.startswith("lab_own"):
        return f"Own/family labor indicator{rnd_suffix}"
    if "nf_pmds" in base:
        return f"PMDS practice indicator{rnd_suffix}"

    # Fallback: parse column name into words
    clean = re.sub(r"\(.*?\)", "", base).strip()
    clean = re.sub(r"_0$", "", clean)
    words = re.split(r"[_\s]+", clean)
    words = [w.capitalize() for w in words if w]
    desc = " ".join(words)
    return f"{desc}{rnd_suffix}"


def get_description(col: str) -> str:
    if col in original_cols:
        return _parse_original_col_name(col)

    rnd = get_round(col)
    # We do NOT append round suffix to new variables - it's already clear from the Round column

    # --- PMDS Use Types (1A) ---
    if col.startswith("pmds_use_grazing"):
        return "Whether PMDS biomass was used for livestock grazing"
    if col.startswith("pmds_use_consumption"):
        return "Whether PMDS biomass was used for household food consumption"
    if col.startswith("pmds_use_sale"):
        return "Whether PMDS biomass was used for market sale"
    if col.startswith("pmds_use_soil"):
        return "Whether PMDS biomass was used for soil application/mulching"
    if col.startswith("pmds_use_count"):
        return "Number of distinct PMDS biomass use types reported (0-4)"
    if col.startswith("pmds_use_combo"):
        return "Combination string of PMDS use type codes"

    # --- PMDS Cohort (1B) ---
    m = re.match(r"pmds_(Y\d+R\d+)$", col)
    if m:
        return f"Binary PMDS adoption status in {_round_labels.get(m.group(1), m.group(1))}"
    if col == "pmds_cohort":
        return "PMDS adoption trajectory category across all 3 rounds"
    if col == "pmds_total_rounds":
        return "Number of survey rounds in which household adopted PMDS (0-3)"
    if col == "is_new_adopter":
        return "Household adopted PMDS only in Y2R3 (not in Y1R3 or Y2R2)"
    if col == "is_continuing":
        return "Household adopted PMDS in Y2R3 AND at least one earlier round"
    if col == "is_dropper":
        return "Household adopted PMDS in an earlier round but NOT in Y2R3"
    if col == "is_never_adopted":
        return "Household never adopted PMDS in any round"

    # --- PMDS Area & Crops (1C) ---
    if col.startswith("pmds_area_"):
        return "Land area under PMDS cultivation, converted to acres"
    if col.startswith("pmds_crop_count_"):
        return "Number of distinct crops grown under PMDS"
    if col.startswith("pmds_months_"):
        return "Duration/months of PMDS practice (raw text codes)"

    # --- Kitchen Garden (2A) ---
    m = re.match(r"kg_has_(Y\d+R\d+)", col)
    if m:
        return "Whether household had a kitchen garden (nutri-garden)"
    if col.startswith("kg_location_"):
        return "Plot location of kitchen garden"
    m = re.match(r"kg_crop_count_rabi_(Y\d+R\d+)", col)
    if m:
        return "Number of kitchen garden crops grown in Rabi (winter) season"
    m = re.match(r"kg_crop_count_kharif_(Y\d+R\d+)", col)
    if m:
        return "Number of kitchen garden crops grown in Kharif (monsoon) season"
    m = re.match(r"kg_crop_count_(Y\d+R\d+)", col)
    if m:
        return "Total number of kitchen garden crops grown"
    m = re.match(r"kg_has_vegetables_(Y\d+R\d+)", col)
    if m:
        return "Whether any vegetable crops (800-series codes) were grown in kitchen garden"

    # --- Fruit Trees (2B) ---
    if col.startswith("fruit_has_"):
        return "Whether household had fruit tree cultivation"
    if col.startswith("fruit_count_"):
        return "Number of distinct fruit tree species cultivated"

    # --- Diet Items (3A) ---
    m = re.match(r"diet_(\w+?)_(Y\d+R\d+)$", col)
    if m:
        item_key = m.group(1)
        if item_key in _diet_item_desc:
            return _diet_item_desc[item_key]

    # --- Food Groups (3B) ---
    m = re.match(r"fg_(\w+?)_(Y\d+R\d+)$", col)
    if m:
        fg_key = m.group(1)
        if fg_key in _fg_desc:
            return _fg_desc[fg_key]

    # --- Diet Scores (3C) ---
    if col.startswith("hdds_"):
        return "Household Dietary Diversity Score - count of food groups consumed (0-10)"
    if col.startswith("diet_healthy_score_"):
        return "Healthy food group score - sum of grains, tubers, pulses, vegetables, fruits, animal, nuts (0-7)"
    if col.startswith("diet_unhealthy_score_"):
        return "Unhealthy food group score - sum of sweets and snacks (0-2)"
    if col == "diet_change":
        return "Change in HDDS from Y1R3 to Y2R3 (Y2R3 minus Y1R3)"

    # --- Empowerment Domains (4A) ---
    m = re.match(r"emp_(\w+?)_(participate|decides|input|personal|income)_(Y\d+R\d+)$", col)
    if m:
        domain_key = m.group(1)
        dim_key = m.group(2)
        domain_label = _emp_domain_names.get(domain_key, domain_key.replace("_", " "))
        dim_templates = {
            "participate": f"Whether woman participates in {domain_label} decisions",
            "decides": f"Who primarily makes {domain_label} decisions (1=Other, 2=Spouse, 3=Self)",
            "input": f"Extent of input into {domain_label} decisions (0=None, 1=Few, 2=Some, 3=Most/all)",
            "personal": f"Extent of personal influence over {domain_label} (1=None, 2=Small, 3=Medium, 4=High)",
            "income": f"Input into {domain_label} income use (0=None, 1=Few, 2=Some, 3=Most/all)",
        }
        return dim_templates.get(dim_key, f"Empowerment: {domain_label} - {dim_key}")

    # --- Empowerment Indices (4B) ---
    if col.startswith("emp_participation_score_"):
        return "Count of domains where woman participates (0-7)"
    if col.startswith("emp_autonomy_score_"):
        return "Average personal influence score across domains where woman participates (1-4)"
    if col.startswith("emp_food_autonomy_"):
        return "Average personal influence over food crop + minor expenditure decisions (1-4)"

    return f"Variable: {col}"


# ---------------------------------------------------------------------------
# Helper: get notes
# ---------------------------------------------------------------------------
# Columns that were not present in raw survey
_missing_raw_survey = {
    "diet_wheat", "diet_orange_veg", "diet_dark_greens", "diet_citrus",
}


def get_notes(col: str, series: pd.Series) -> str:
    non_null = int(series.notna().sum())

    # Y2R2 empowerment module not collected
    if col.startswith("emp_") and "_Y2R2" in col:
        return "Y2R2 did not administer empowerment module"

    # Y2R2 diet module not collected
    if (col.startswith("diet_") or col.startswith("fg_") or col.startswith("hdds_")) and "_Y2R2" in col:
        # Check if it's actually a diet/fg variable (not score)
        if col.startswith("diet_healthy_score_Y2R2") or col.startswith("diet_unhealthy_score_Y2R2") or col == "hdds_Y2R2":
            return "Y2R2 did not administer diet module"
        if col.startswith("fg_") and "_Y2R2" in col:
            return "Y2R2 did not administer diet module"
        if col.startswith("diet_") and "_Y2R2" in col and not col.startswith("diet_healthy") and not col.startswith("diet_unhealthy"):
            return "Y2R2 did not administer diet module"

    # Missing raw survey columns
    for base_name in _missing_raw_survey:
        if col.startswith(base_name + "_"):
            return "Column not present in raw survey data"

    # PMDS use Y2R2 not collected
    if col.startswith("pmds_use_") and "_Y2R2" in col and not col.startswith("pmds_use_count") and not col.startswith("pmds_use_combo"):
        return "Y2R2 did not collect PMDS use type data"

    # kg_location all NaN
    if col.startswith("kg_location_"):
        if non_null == 0:
            return "All values NaN - plot location not recorded in usable format"

    # 0 coverage explanation
    if non_null == 0:
        return "No data available for this variable"

    return ""


# ---------------------------------------------------------------------------
# Build Data Dictionary rows
# ---------------------------------------------------------------------------
print("Building data dictionary ...")
dict_rows = []
for col in all_columns:
    series = df[col]
    non_null = int(series.notna().sum())
    pct = non_null / N_ROWS * 100
    coverage = f"{non_null} / {N_ROWS} ({pct:.1f}%)"

    var_type = get_variable_type(col, series)
    phase = get_phase(col)
    rnd = get_round(col)
    scale = get_scale_values(col, series, var_type)
    description = get_description(col)
    notes = get_notes(col, series)

    # Compute mean and std dev for numeric columns
    mean_val = ""
    std_val = ""
    if var_type not in ("Categorical",):
        s_num = pd.to_numeric(series, errors="coerce")
        if s_num.notna().sum() > 0:
            mean_val = round(float(s_num.mean()), 4)
            std_val = round(float(s_num.std()), 4)

    dict_rows.append({
        "Variable Name": col,
        "Phase": phase,
        "Round": rnd,
        "Variable Type": var_type,
        "Scale/Values": scale,
        "Description": description,
        "Coverage": coverage,
        "Mean": mean_val,
        "Std Dev": std_val,
        "Notes": notes,
    })

dict_df = pd.DataFrame(dict_rows)

# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
HEADER_FILL_PANEL = PatternFill(start_color="D6E4F0", end_color="D6E4F0", fill_type="solid")
HEADER_FILL_DARK = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
HEADER_FILL_BLUE = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
ALT_ROW_FILL = PatternFill(start_color="F2F7FB", end_color="F2F7FB", fill_type="solid")
WHITE_FILL = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")

# Conditional fills for coverage heatmap
GREEN_FILL = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
YELLOW_FILL = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")
RED_FILL = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
GRAY_FILL = PatternFill(start_color="D9D9D9", end_color="D9D9D9", fill_type="solid")

FONT_WHITE_BOLD = Font(bold=True, color="FFFFFF", size=11)
FONT_BOLD = Font(bold=True, size=11)
FONT_TITLE = Font(bold=True, size=16)
FONT_SECTION = Font(bold=True, size=14)
FONT_NORMAL = Font(size=11)
THIN_BORDER = Border(
    left=Side(style="thin"),
    right=Side(style="thin"),
    top=Side(style="thin"),
    bottom=Side(style="thin"),
)
ALIGN_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
ALIGN_LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)

# ---------------------------------------------------------------------------
# Create workbook
# ---------------------------------------------------------------------------
print("Creating Excel workbook ...")
wb = Workbook()

# ========================== SHEET 1: Panel Data ===========================
ws1 = wb.active
ws1.title = "Panel Data"

# Write header
for c_idx, col_name in enumerate(all_columns, 1):
    cell = ws1.cell(row=1, column=c_idx, value=col_name)
    cell.font = FONT_BOLD
    cell.fill = HEADER_FILL_PANEL
    cell.alignment = ALIGN_CENTER
    cell.border = THIN_BORDER

# Write data
print("  Writing panel data rows ...")
for r_idx, row in enumerate(df.itertuples(index=False), 2):
    for c_idx, value in enumerate(row, 1):
        cell = ws1.cell(row=r_idx, column=c_idx)
        if pd.isna(value):
            cell.value = None
        else:
            cell.value = value
            if isinstance(value, float):
                cell.number_format = "0.00"

# Auto-fit column widths (capped at 30)
for c_idx, col_name in enumerate(all_columns, 1):
    width = min(len(str(col_name)) + 4, 30)
    ws1.column_dimensions[get_column_letter(c_idx)].width = width

# Freeze header row
ws1.freeze_panes = "A2"

# Auto-filter
ws1.auto_filter.ref = f"A1:{get_column_letter(len(all_columns))}{N_ROWS + 1}"

# ======================== SHEET 2: Data Dictionary ========================
ws2 = wb.create_sheet("Data Dictionary")

dict_headers = list(dict_df.columns)

# Write header with dark blue background
for c_idx, hdr in enumerate(dict_headers, 1):
    cell = ws2.cell(row=1, column=c_idx, value=hdr)
    cell.font = FONT_WHITE_BOLD
    cell.fill = HEADER_FILL_DARK
    cell.alignment = ALIGN_CENTER
    cell.border = THIN_BORDER

# Write data with alternating rows
print("  Writing data dictionary ...")
for r_idx, row_data in enumerate(dict_df.itertuples(index=False), 2):
    fill = ALT_ROW_FILL if r_idx % 2 == 0 else WHITE_FILL
    for c_idx, value in enumerate(row_data, 1):
        cell = ws2.cell(row=r_idx, column=c_idx)
        # Convert numpy types to native Python for openpyxl
        if isinstance(value, (np.integer,)):
            cell.value = int(value)
        elif isinstance(value, (np.floating,)):
            cell.value = float(value)
            cell.number_format = "0.0000"
        elif value == "":
            cell.value = None
        else:
            cell.value = value
        cell.font = FONT_NORMAL
        cell.fill = fill
        cell.border = THIN_BORDER
        cell.alignment = ALIGN_LEFT

# Column widths for data dictionary
dict_col_widths = {
    "Variable Name": 38,
    "Phase": 25,
    "Round": 18,
    "Variable Type": 18,
    "Scale/Values": 55,
    "Description": 75,
    "Coverage": 20,
    "Mean": 12,
    "Std Dev": 12,
    "Notes": 50,
}
for c_idx, hdr in enumerate(dict_headers, 1):
    ws2.column_dimensions[get_column_letter(c_idx)].width = dict_col_widths.get(hdr, 20)

# Freeze header row and auto-filter
ws2.freeze_panes = "A2"
ws2.auto_filter.ref = f"A1:{get_column_letter(len(dict_headers))}{len(dict_rows) + 1}"

# =================== SHEET 3: Variable Summary by Phase ===================
ws3 = wb.create_sheet("Variable Summary by Phase")

print("  Writing variable summary sheet ...")
row_num = 1

def write_cell(ws, r, c, value, font=FONT_NORMAL, fill=None, alignment=None, border=None):
    cell = ws.cell(row=r, column=c, value=value)
    cell.font = font
    if fill:
        cell.fill = fill
    if alignment:
        cell.alignment = alignment
    if border:
        cell.border = border
    return cell


# --- Phase summary table ---
write_cell(ws3, row_num, 1, "Variable Summary by Phase", font=FONT_TITLE)
row_num += 2

phase_order = [
    "Original",
    "1A: PMDS Use Types",
    "1B: PMDS Cohort",
    "1C: PMDS Area & Crops",
    "2A: Kitchen Garden",
    "2B: Fruit Trees",
    "3A: Diet Items",
    "3B: Food Groups",
    "3C: Diet Scores",
    "4A: Empowerment",
    "4B: Empowerment Indices",
]

phase_descriptions_map = {
    "Original": "Original survey/administrative variables from the base dataset",
    "1A: PMDS Use Types": "How PMDS biomass is used (grazing, consumption, sale, soil)",
    "1B: PMDS Cohort": "PMDS adoption status across rounds and cohort classification",
    "1C: PMDS Area & Crops": "Area, crop count, and months under PMDS practice",
    "2A: Kitchen Garden": "Kitchen garden presence, location, crop counts, vegetable growing",
    "2B: Fruit Trees": "Fruit tree ownership and count",
    "3A: Diet Items": "Individual food items consumed in past 24 hours (29 items per round)",
    "3B: Food Groups": "Aggregated food group consumption (10 groups per round)",
    "3C: Diet Scores": "HDDS, healthy diet score, unhealthy diet score, diet change",
    "4A: Empowerment": "Women's decision-making across 7 domains x 5 dimensions",
    "4B: Empowerment Indices": "Composite empowerment scores (participation, autonomy, food autonomy)",
}

# Compute counts by phase and type
type_categories = ["Binary", "Ordinal (1-3)", "Ordinal (0-3)", "Ordinal (1-4)",
                   "Count/Score", "Continuous", "Categorical", "Integer", "Numeric"]

# Group ordinals together for summary
def classify_for_summary(vtype):
    if vtype.startswith("Ordinal"):
        return "Ordinal"
    return vtype

summary_type_cols = ["Binary", "Ordinal", "Count/Score", "Continuous", "Categorical"]

summary_headers = ["Phase", "# Variables", "# Binary", "# Ordinal", "# Count/Score",
                   "# Continuous", "# Categorical", "Coverage Range", "Description"]

# Write summary table header
for c_idx, hdr in enumerate(summary_headers, 1):
    cell = write_cell(ws3, row_num, c_idx, hdr, font=FONT_WHITE_BOLD, border=THIN_BORDER)
    cell.fill = HEADER_FILL_DARK
    cell.alignment = ALIGN_CENTER
row_num += 1

for ph in phase_order:
    phase_mask = dict_df["Phase"] == ph
    phase_subset = dict_df[phase_mask]
    n_vars = len(phase_subset)

    # Count by type category
    type_counts = {}
    for tc in summary_type_cols:
        if tc == "Ordinal":
            type_counts[tc] = sum(1 for vt in phase_subset["Variable Type"] if vt.startswith("Ordinal"))
        else:
            type_counts[tc] = sum(1 for vt in phase_subset["Variable Type"] if vt == tc)

    # Coverage range
    coverages = []
    for cov_str in phase_subset["Coverage"]:
        m = re.search(r"\(([\d.]+)%\)", cov_str)
        if m:
            coverages.append(float(m.group(1)))
    if coverages:
        cov_range = f"{min(coverages):.0f}%-{max(coverages):.0f}%"
    else:
        cov_range = ""

    desc = phase_descriptions_map.get(ph, "")

    fill = ALT_ROW_FILL if (row_num % 2 == 0) else WHITE_FILL
    row_vals = [ph, n_vars, type_counts.get("Binary", 0), type_counts.get("Ordinal", 0),
                type_counts.get("Count/Score", 0), type_counts.get("Continuous", 0),
                type_counts.get("Categorical", 0), cov_range, desc]
    for c_idx, val in enumerate(row_vals, 1):
        cell = write_cell(ws3, row_num, c_idx, val, border=THIN_BORDER)
        cell.fill = fill
    row_num += 1

# Totals row
total_row_vals = ["TOTAL", len(dict_df)]
for tc in summary_type_cols:
    if tc == "Ordinal":
        total_row_vals.append(sum(1 for vt in dict_df["Variable Type"] if vt.startswith("Ordinal")))
    else:
        total_row_vals.append(sum(1 for vt in dict_df["Variable Type"] if vt == tc))
total_row_vals.extend(["", ""])
for c_idx, val in enumerate(total_row_vals, 1):
    cell = write_cell(ws3, row_num, c_idx, val, font=FONT_BOLD, border=THIN_BORDER)
    cell.fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
row_num += 2

# --- Dataset Overview ---
write_cell(ws3, row_num, 1, "Dataset Overview", font=FONT_SECTION)
row_num += 1
overview_items = [
    ("Total Households (rows)", N_ROWS),
    ("Total Variables (columns)", len(all_columns)),
    ("Original Variables", ORIGINAL_COUNT),
    ("New Variables Added", len(all_columns) - ORIGINAL_COUNT),
    ("Survey Rounds", "Y1R3 (Year 1 Round 3), Y2R2 (Year 2 Round 2), Y2R3 (Year 2 Round 3)"),
]
for label, val in overview_items:
    write_cell(ws3, row_num, 1, label, font=FONT_BOLD)
    write_cell(ws3, row_num, 2, val)
    row_num += 1
row_num += 1

# --- PMDS Cohort Distribution ---
write_cell(ws3, row_num, 1, "PMDS Cohort Distribution", font=FONT_SECTION)
row_num += 1
if "pmds_cohort" in df.columns:
    cohort_counts = df["pmds_cohort"].value_counts(dropna=False)
    for c_idx, hdr in enumerate(["Cohort Category", "Count", "Percentage"], 1):
        cell = write_cell(ws3, row_num, c_idx, hdr, font=FONT_WHITE_BOLD, border=THIN_BORDER)
        cell.fill = HEADER_FILL_BLUE
        cell.alignment = ALIGN_CENTER
    row_num += 1
    for cat, cnt in cohort_counts.items():
        cat_label = str(cat) if not pd.isna(cat) else "Missing/NaN"
        pct = cnt / N_ROWS * 100
        write_cell(ws3, row_num, 1, cat_label, border=THIN_BORDER)
        write_cell(ws3, row_num, 2, int(cnt), border=THIN_BORDER)
        write_cell(ws3, row_num, 3, f"{pct:.1f}%", border=THIN_BORDER)
        row_num += 1
row_num += 1

# --- Diet Diversity Summary ---
write_cell(ws3, row_num, 1, "Diet Diversity Summary", font=FONT_SECTION)
row_num += 1
for score_col in ["hdds_Y1R3", "hdds_Y2R3", "diet_healthy_score_Y1R3", "diet_healthy_score_Y2R3",
                   "diet_unhealthy_score_Y1R3", "diet_unhealthy_score_Y2R3"]:
    if score_col in df.columns:
        s = df[score_col].dropna()
        write_cell(ws3, row_num, 1, score_col, font=FONT_BOLD)
        write_cell(ws3, row_num, 2, f"Mean={s.mean():.2f}, SD={s.std():.2f}, N={len(s)}")
        row_num += 1
if "diet_change" in df.columns:
    s = df["diet_change"].dropna()
    write_cell(ws3, row_num, 1, "diet_change (Y2R3 - Y1R3)", font=FONT_BOLD)
    write_cell(ws3, row_num, 2, f"Mean={s.mean():.2f}, SD={s.std():.2f}, N={len(s)}")
    row_num += 1

# Count diet items found per round
for rnd in ["Y1R3", "Y2R2", "Y2R3"]:
    diet_cols_rnd = [c for c in all_columns if c.startswith("diet_") and c.endswith(f"_{rnd}")
                     and not c.startswith("diet_healthy") and not c.startswith("diet_unhealthy")]
    non_empty = sum(1 for c in diet_cols_rnd if df[c].notna().sum() > 0)
    write_cell(ws3, row_num, 1, f"Diet items with data ({rnd})", font=FONT_BOLD)
    write_cell(ws3, row_num, 2, f"{non_empty} / {len(diet_cols_rnd)}")
    row_num += 1
row_num += 1

# --- Empowerment Coverage ---
write_cell(ws3, row_num, 1, "Empowerment Coverage", font=FONT_SECTION)
row_num += 1
for rnd in ["Y1R3", "Y2R2", "Y2R3"]:
    part_cols = [c for c in all_columns if "_participate_" in c and c.endswith(f"_{rnd}")]
    if part_cols:
        avg_cov = np.mean([df[c].notna().sum() / N_ROWS * 100 for c in part_cols])
        write_cell(ws3, row_num, 1, f"Participation vars ({rnd})", font=FONT_BOLD)
        write_cell(ws3, row_num, 2, f"{len(part_cols)} vars, avg coverage {avg_cov:.1f}%")
        row_num += 1
    auto_cols = [c for c in all_columns if c.startswith("emp_autonomy_score_") and c.endswith(f"_{rnd}")]
    if auto_cols:
        avg_cov = np.mean([df[c].notna().sum() / N_ROWS * 100 for c in auto_cols])
        write_cell(ws3, row_num, 1, f"Autonomy score ({rnd})", font=FONT_BOLD)
        write_cell(ws3, row_num, 2, f"{len(auto_cols)} vars, avg coverage {avg_cov:.1f}%")
        row_num += 1
row_num += 1

# --- Structural Missingness ---
write_cell(ws3, row_num, 1, "Structural Missingness", font=FONT_SECTION)
row_num += 1
missingness_notes = [
    "Y2R2 did not administer diet recall module (Q2) - all diet_*_Y2R2 and fg_*_Y2R2 columns are empty",
    "Y2R2 did not administer empowerment module (Q6) - all emp_*_Y2R2 columns are empty",
    "diet_wheat, diet_orange_veg, diet_dark_greens, diet_citrus: not present in raw survey (Q2/Q6/Q7/Q10)",
    "kg_location_* columns: plot location not recorded in usable format (all NaN)",
    "Y2R2 did not collect PMDS use type data (pmds_use_grazing/consumption/sale/soil_Y2R2)",
]
for note in missingness_notes:
    write_cell(ws3, row_num, 1, f"  - {note}")
    row_num += 1

# Set column widths for summary sheet
ws3.column_dimensions["A"].width = 40
ws3.column_dimensions["B"].width = 18
ws3.column_dimensions["C"].width = 12
ws3.column_dimensions["D"].width = 12
ws3.column_dimensions["E"].width = 15
ws3.column_dimensions["F"].width = 15
ws3.column_dimensions["G"].width = 15
ws3.column_dimensions["H"].width = 18
ws3.column_dimensions["I"].width = 75

# Freeze first row
ws3.freeze_panes = "A2"

# ====================== SHEET 4: Coverage Heatmap =========================
ws4 = wb.create_sheet("Coverage Heatmap")

print("  Writing coverage heatmap ...")

# Define variable groups and their column selection logic
def _cols_for_group_round(group: str, rnd: str):
    """Return list of columns matching a variable group and round."""
    cols = []
    for c in all_columns:
        if not c.endswith(f"_{rnd}"):
            continue
        if group == "PMDS Use":
            if c.startswith("pmds_use_") and not c.startswith("pmds_use_count") and not c.startswith("pmds_use_combo"):
                cols.append(c)
        elif group == "PMDS Cohort":
            if re.match(r"pmds_Y\d", c) or c.startswith("is_") or c == f"pmds_total_rounds":
                cols.append(c)
        elif group == "PMDS Area":
            if c.startswith("pmds_area_") or c.startswith("pmds_crop_count_") or c.startswith("pmds_months_"):
                cols.append(c)
        elif group == "KG Binary":
            if c.startswith("kg_has_"):
                cols.append(c)
        elif group == "KG Crops":
            if c.startswith("kg_crop_count_") or c.startswith("kg_location_"):
                cols.append(c)
        elif group == "Fruit":
            if c.startswith("fruit_"):
                cols.append(c)
        elif group == "Diet Items":
            if c.startswith("diet_") and not c.startswith("diet_healthy") and not c.startswith("diet_unhealthy") and c != "diet_change":
                cols.append(c)
        elif group == "Food Groups":
            if c.startswith("fg_"):
                cols.append(c)
        elif group == "Diet Scores":
            if c.startswith("hdds_") or c.startswith("diet_healthy_score_") or c.startswith("diet_unhealthy_score_"):
                cols.append(c)
        elif group == "Empowerment Participation":
            if "_participate_" in c and c.startswith("emp_"):
                cols.append(c)
        elif group == "Empowerment Ordinal":
            if c.startswith("emp_") and ("_decides_" in c or "_input_" in c or "_personal_" in c or "_income_" in c):
                cols.append(c)
        elif group == "Empowerment Indices":
            if c.startswith("emp_participation_score_") or c.startswith("emp_autonomy_score_") or c.startswith("emp_food_autonomy_"):
                cols.append(c)
    # Special handling for PMDS Cohort cross-round vars
    if group == "PMDS Cohort" and rnd == "Y1R3":
        # pmds_Y1R3 column
        pass  # already matched by regex above
    return cols


heatmap_groups = [
    "PMDS Use", "PMDS Cohort", "PMDS Area", "KG Binary", "KG Crops", "Fruit",
    "Diet Items", "Food Groups", "Diet Scores",
    "Empowerment Participation", "Empowerment Ordinal", "Empowerment Indices",
]

rounds = ["Y1R3", "Y2R2", "Y2R3"]

# Write header
hm_headers = ["Variable Group", "Y1R3 Coverage", "Y2R2 Coverage", "Y2R3 Coverage"]
for c_idx, hdr in enumerate(hm_headers, 1):
    cell = write_cell(ws4, 1, c_idx, hdr, font=FONT_WHITE_BOLD, border=THIN_BORDER)
    cell.fill = HEADER_FILL_DARK
    cell.alignment = ALIGN_CENTER

hm_row = 2
for group in heatmap_groups:
    write_cell(ws4, hm_row, 1, group, font=FONT_BOLD, border=THIN_BORDER)

    for rnd_idx, rnd in enumerate(rounds, 2):
        cols_in_group = _cols_for_group_round(group, rnd)
        if len(cols_in_group) == 0:
            avg_cov = 0.0
            cell = write_cell(ws4, hm_row, rnd_idx, "0.0%", border=THIN_BORDER)
            cell.fill = GRAY_FILL
        else:
            coverages = [df[c].notna().sum() / N_ROWS * 100 for c in cols_in_group]
            avg_cov = np.mean(coverages)
            cell = write_cell(ws4, hm_row, rnd_idx, f"{avg_cov:.1f}%", border=THIN_BORDER)
            # Conditional formatting
            if avg_cov == 0:
                cell.fill = GRAY_FILL
            elif avg_cov < 30:
                cell.fill = RED_FILL
            elif avg_cov < 80:
                cell.fill = YELLOW_FILL
            else:
                cell.fill = GREEN_FILL
        cell.alignment = ALIGN_CENTER

    hm_row += 1

# Add legend
hm_row += 1
write_cell(ws4, hm_row, 1, "Legend:", font=FONT_BOLD)
hm_row += 1
legend_items = [
    (GREEN_FILL, ">80% coverage"),
    (YELLOW_FILL, "30-80% coverage"),
    (RED_FILL, "<30% coverage"),
    (GRAY_FILL, "0% (not collected)"),
]
for fill_color, label in legend_items:
    cell = write_cell(ws4, hm_row, 1, "    ", border=THIN_BORDER)
    cell.fill = fill_color
    write_cell(ws4, hm_row, 2, label)
    hm_row += 1

# Set column widths
ws4.column_dimensions["A"].width = 30
ws4.column_dimensions["B"].width = 18
ws4.column_dimensions["C"].width = 18
ws4.column_dimensions["D"].width = 18

# Freeze header row and auto-filter
ws4.freeze_panes = "A2"
ws4.auto_filter.ref = f"A1:D{1 + len(heatmap_groups)}"

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
print("Saving workbook ...")
wb.save(XLSX_PATH)
print(f"Done! Saved to: {XLSX_PATH}")
print(f"  Sheet 1 'Panel Data':              {df.shape[0]} rows x {df.shape[1]} columns")
print(f"  Sheet 2 'Data Dictionary':          {len(dict_rows)} variable entries")
print(f"  Sheet 3 'Variable Summary by Phase': Phase breakdown and dataset overview")
print(f"  Sheet 4 'Coverage Heatmap':          {len(heatmap_groups)} groups x 3 rounds")
