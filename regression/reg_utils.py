"""
reg_utils.py — Shared utilities for PMDS impact regression study.

APCNF Project Ag Scaleup
917 households, 3 survey rounds (Y1R3, Y2R2, Y2R3), Andhra Pradesh, India.
"""

import warnings
warnings.filterwarnings('ignore')

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

try:
    from linearmodels.panel import PanelOLS
    HAS_LINEARMODELS = True
except ImportError:
    HAS_LINEARMODELS = False

try:
    import openpyxl
    from openpyxl.styles import Font, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FOOD_GROUPS = [
    'fg_grains', 'fg_tubers', 'fg_pulses', 'fg_vegetables', 'fg_fruits',
    'fg_sweets', 'fg_animal', 'fg_nuts', 'fg_snacks', 'fg_dairy_bev',
]

EMP_DOMAINS = [
    'foodcrop', 'cashcrop', 'livestock', 'nonfarm', 'wage',
    'major_exp', 'minor_exp',
]

PMDS_USE_TYPES = [
    'pmds_use_consumption_Y2R3', 'pmds_use_soil_Y2R3',
    'pmds_use_grazing_Y2R3', 'pmds_use_sale_Y2R3',
]

# Family D: Agricultural Input outcomes
INPUT_OUTCOMES = {
    # spec_id: (dep_var_stem, label, type, panel_eligible)
    'D1':  ('hired_labor_cost_Rs',    'Hired Labor Cost (Rs)',     'ihs',        True),
    'D1a': ('hired_labor_cost_Rs',    'Hired Labor Cost/acre',     'ihs_pa',     False),
    'D2':  ('hired_female_share',     'Hired Female Share',        'level',      True),
    'D3':  ('own_total_persondays',   'Own Labor (person-days)',   'ihs',        True),
    'D3a': ('own_female_share',       'Own Female Share',          'level',      True),
    'D4':  ('fertilizer_cost',        'Fertilizer Cost (Rs)',      'ihs',        True),
    'D5':  ('pesticide_cost',         'Pesticide Cost (Rs)',       'ihs',        True),
    'D6':  ('herbicide_cost',         'Herbicide Cost (Rs)',       'ihs',        True),
    'D6a': ('chemical_cost',          'Chemical Cost (aggregate)', 'ihs',        False),
    'D7':  ('bio_input_count',        'Bio-Input Count (0-5)',     'level',      True),
    'D8':  ('machinery_total_cost',   'Machinery Cost (Rs)',       'ihs',        True),
    'D9':  ('seed_cost',              'Seed Cost (Rs)',            'ihs',        False),
    'D10': ('total_input_cost',       'Total Input Cost (Rs)',     'ihs',        False),
    'D10a':('total_input_cost',       'Total Input Cost/acre',     'ihs_pa',     False),
    # --- Extension: Energy, NF inputs, OOP/In-pocket ---
    'D11': ('fuel_cost',              'Fuel Cost (Rs)',            'ihs',        False),
    'D12': ('power_cost',             'Power Cost (Rs)',           'ihs',        False),
    'D13': ('irrigation_cost',        'Irrigation Cost (Rs)',      'ihs',        False),
    'D14': ('energy_cost',            'Energy Cost (aggregate)',   'ihs',        False),
    'D14a':('energy_cost',            'Energy Cost/acre',          'ihs_pa',     False),
    'D15': ('nf_input_cost',          'NF Input Prep Cost (Rs)',   'ihs',        False),
    'D15a':('nf_input_cost',          'NF Input Prep Cost/acre',   'ihs_pa',     False),
    'D16': ('out_of_pocket_cost',     'Out-of-Pocket Cost (Rs)',   'ihs',        False),
    'D16a':('out_of_pocket_cost',     'Out-of-Pocket Cost/acre',   'ihs_pa',     False),
    'D17': ('in_pocket_cost',         'In-Pocket Cost (Rs)',       'ihs',        False),
}

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output')
FIGURES_DIR = os.path.join(os.path.dirname(__file__), 'output', 'figures')

# Round-suffix to integer mapping used throughout the study.
ROUND_MAP = {'Y1R3': 1, 'Y2R2': 2, 'Y2R3': 3}


# ---------------------------------------------------------------------------
# 1. Core ANCOVA regression runner
# ---------------------------------------------------------------------------

def run_ancova(df, dep_var, treat_var, baseline_var, controls,
               fe_var='district', cluster_var='mandal', add_vars=None):
    """Run an ANCOVA OLS regression with cluster-robust standard errors.

    Parameters
    ----------
    df : pd.DataFrame
    dep_var : str
        Dependent variable column name.
    treat_var : str or list of str
        Treatment variable(s).
    baseline_var : str or None
        Lagged dependent variable (Y1R3 value).  Pass None to omit.
    controls : list of str
        Control variable column names.
    fe_var : str
        Fixed-effect variable (dummies created internally via pd.get_dummies,
        dropping the first category).
    cluster_var : str
        Variable whose groups define clusters for robust SEs.
    add_vars : list of str or None
        Additional variables to include.

    Returns
    -------
    statsmodels RegressionResultsWrapper
    """
    # Normalise treat_var to list
    if isinstance(treat_var, str):
        treat_var = [treat_var]

    # Build list of all variables entering the regression
    rhs_vars = list(treat_var)
    if baseline_var is not None:
        rhs_vars.append(baseline_var)
    rhs_vars.extend(controls)
    if add_vars:
        rhs_vars.extend(add_vars)

    all_vars = [dep_var] + rhs_vars
    if fe_var is not None:
        all_vars.append(fe_var)
    if cluster_var is not None:
        all_vars.append(cluster_var)

    # Subset and drop missing
    reg_df = df[all_vars].dropna().copy()

    # Build design matrix
    y = reg_df[dep_var]
    X_parts = [reg_df[rhs_vars]]

    # Fixed effects as dummies
    if fe_var is not None and fe_var in reg_df.columns:
        fe_dummies = pd.get_dummies(reg_df[fe_var], prefix=fe_var,
                                    drop_first=True, dtype=float)
        X_parts.append(fe_dummies)

    X = pd.concat(X_parts, axis=1)
    X = sm.add_constant(X)

    # Fit OLS with cluster-robust SEs if requested
    model = sm.OLS(y, X)
    if cluster_var is not None and cluster_var in reg_df.columns:
        groups = reg_df[cluster_var]
        results = model.fit(cov_type='cluster',
                            cov_kwds={'groups': groups})
    else:
        results = model.fit()

    # Print summary line
    for tv in treat_var:
        if tv in results.params.index:
            coef = results.params[tv]
            se = results.bse[tv]
            pv = results.pvalues[tv]
            stars = _stars(pv)
            print(f"  {dep_var} ~ {tv}: coef={coef:9.4f}, SE={se:.4f}, "
                  f"p={pv:.4f}{stars}  |  N={int(results.nobs)}, "
                  f"R²={results.rsquared:.4f}")

    return results


# ---------------------------------------------------------------------------
# 2. Panel fixed-effects regression
# ---------------------------------------------------------------------------

def run_panel_fe(df_long, dep_var, treat_var, entity_var='HHID',
                 time_var='round', controls=None, cluster_var='mandal'):
    """Run a panel fixed-effects regression using linearmodels.PanelOLS.

    Parameters
    ----------
    df_long : pd.DataFrame
        Long-format panel data.
    dep_var : str
    treat_var : str or list of str
    entity_var : str
    time_var : str
    controls : list of str or None
    cluster_var : str

    Returns
    -------
    linearmodels PanelEffectsResults
    """
    if not HAS_LINEARMODELS:
        raise ImportError("linearmodels is required for panel FE. "
                          "Install with: pip install linearmodels")

    if isinstance(treat_var, str):
        treat_var = [treat_var]

    rhs_vars = list(treat_var)
    if controls:
        rhs_vars.extend(controls)

    all_vars = [dep_var] + rhs_vars + [entity_var, time_var]
    if cluster_var is not None:
        all_vars.append(cluster_var)

    panel = df_long[all_vars].dropna().copy()
    panel = panel.set_index([entity_var, time_var])

    y = panel[dep_var]
    X = sm.add_constant(panel[rhs_vars])

    mod = PanelOLS(y, X, entity_effects=True, time_effects=True)

    if cluster_var is not None:
        results = mod.fit(cov_type='clustered',
                          cluster_entity=False,
                          clusters=df_long.loc[panel.index.get_level_values(0).isin(
                              df_long[entity_var]), cluster_var].values
                          if cluster_var not in panel.columns
                          else panel.reset_index()[cluster_var].values)
    else:
        results = mod.fit()

    return results


# ---------------------------------------------------------------------------
# 3. Reshape wide -> long panel
# ---------------------------------------------------------------------------

def reshape_to_panel(df, var_stem, rounds, id_var='HHID', extra_vars=None):
    """Convert a wide DataFrame to long panel format.

    Parameters
    ----------
    df : pd.DataFrame
    var_stem : str
        Variable name stem, e.g. 'kg_has'.
    rounds : list of str
        Round suffixes, e.g. ['Y1R3', 'Y2R2', 'Y2R3'].
    id_var : str
    extra_vars : list of str or None
        Additional time-varying variable stems to reshape.

    Returns
    -------
    pd.DataFrame
        Long format with columns [id_var, 'round', var_stem, ...].
    """
    all_stems = [var_stem]
    if extra_vars:
        all_stems.extend(extra_vars)

    frames = []
    for rd in rounds:
        row = {id_var: df[id_var]}
        row['round'] = ROUND_MAP.get(rd, rd)
        for stem in all_stems:
            col_name = f'{stem}_{rd}'
            if col_name in df.columns:
                row[stem] = df[col_name].values
            else:
                row[stem] = np.nan
        frames.append(pd.DataFrame(row))

    long_df = pd.concat(frames, ignore_index=True)
    return long_df


# ---------------------------------------------------------------------------
# 4. Coefficient plot
# ---------------------------------------------------------------------------

def coefficient_plot(results_dict, title='', figsize=(10, 6), save_path=None):
    """Plot a horizontal coefficient plot with 95 % CI error bars.

    Parameters
    ----------
    results_dict : dict
        Keys are labels.  Values are either
          (coef, se, pval) tuples **or** statsmodels result objects
          (in which case the first non-intercept/non-control coefficient
          is extracted automatically).
    title : str
    figsize : tuple
    save_path : str or None
    """
    labels, coefs, ses, pvals = [], [], [], []

    for label, val in results_dict.items():
        if isinstance(val, tuple) and len(val) == 3:
            c, s, p = val
        else:
            # Assume statsmodels result
            res = val
            idx = [i for i in res.params.index if i != 'const']
            if not idx:
                continue
            var = idx[0]
            c = res.params[var]
            s = res.bse[var]
            p = res.pvalues[var]
        labels.append(label)
        coefs.append(c)
        ses.append(s)
        pvals.append(p)

    coefs = np.array(coefs)
    ses = np.array(ses)
    pvals = np.array(pvals)
    ci95 = 1.96 * ses

    colors = ['#2166ac' if p < 0.05 else '#999999' for p in pvals]

    fig, ax = plt.subplots(figsize=figsize)
    y_pos = np.arange(len(labels))

    ax.barh(y_pos, coefs, xerr=ci95, color=colors, edgecolor='white',
            height=0.6, capsize=3, error_kw={'lw': 1.2})
    ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel('Coefficient estimate')
    ax.set_title(title)
    sns.despine(left=True, bottom=True)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved figure -> {save_path}")

    plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# 5. Stargazer-style regression table
# ---------------------------------------------------------------------------

def format_regression_table(results_list, dep_var_names, model_names,
                            save_path=None):
    """Create a stargazer-style regression table as a DataFrame.

    Parameters
    ----------
    results_list : list of statsmodels results
    dep_var_names : list of str
    model_names : list of str
    save_path : str or None
        If provided and ends with .xlsx, save via openpyxl.

    Returns
    -------
    pd.DataFrame
    """
    # Identify treatment (non-control, non-const, non-FE) variables
    # Heuristic: take the first few variables that appear before controls
    all_treat_vars = set()
    for res in results_list:
        for v in res.params.index:
            if v == 'const':
                continue
            if v.startswith('district_') or v.startswith('state_'):
                continue
            all_treat_vars.add(v)

    # Collect controls from get_controls to filter them out
    ctrl = set(get_controls(extended=True))
    treat_vars_ordered = [v for v in results_list[0].params.index
                          if v in all_treat_vars and v not in ctrl]
    if not treat_vars_ordered:
        treat_vars_ordered = [v for v in results_list[0].params.index
                              if v != 'const'][:3]

    # Build rows
    rows = []
    for v in treat_vars_ordered:
        coef_row = {'Variable': v}
        se_row = {'Variable': ''}
        for i, res in enumerate(results_list):
            col = model_names[i] if i < len(model_names) else f'({i+1})'
            if v in res.params.index:
                c = res.params[v]
                s = res.bse[v]
                p = res.pvalues[v]
                coef_row[col] = f'{c:.4f}{_stars(p)}'
                se_row[col] = f'({s:.4f})'
            else:
                coef_row[col] = ''
                se_row[col] = ''
        rows.append(coef_row)
        rows.append(se_row)

    # Footer rows
    n_row = {'Variable': 'N'}
    r2_row = {'Variable': 'R²'}
    cluster_row = {'Variable': 'Cluster SEs'}
    for i, res in enumerate(results_list):
        col = model_names[i] if i < len(model_names) else f'({i+1})'
        n_row[col] = str(int(res.nobs))
        r2_row[col] = f'{res.rsquared:.4f}'
        cluster_row[col] = 'Yes'
    rows.extend([n_row, r2_row, cluster_row])

    table_df = pd.DataFrame(rows)

    if save_path and save_path.endswith('.xlsx'):
        save_table_to_excel(table_df, save_path, title='Regression Results')
        print(f"  Saved table -> {save_path}")

    return table_df


# ---------------------------------------------------------------------------
# 6. Benjamini-Hochberg FDR correction
# ---------------------------------------------------------------------------

def bh_correction(pvals):
    """Apply Benjamini-Hochberg FDR correction.

    Parameters
    ----------
    pvals : dict or list
        If dict: {label: p_value}.
        If list: list of p-values.

    Returns
    -------
    dict : {label: (original_p, adjusted_p, significant_bool)}
    """
    if isinstance(pvals, dict):
        labels = list(pvals.keys())
        p_arr = np.array([pvals[k] for k in labels])
    else:
        labels = list(range(len(pvals)))
        p_arr = np.array(pvals)

    reject, pvals_adj, _, _ = multipletests(p_arr, alpha=0.05, method='fdr_bh')

    return {lab: (float(p_arr[i]), float(pvals_adj[i]), bool(reject[i]))
            for i, lab in enumerate(labels)}


# ---------------------------------------------------------------------------
# 7. Oster (2019) coefficient stability bounds
# ---------------------------------------------------------------------------

def oster_bounds(r_full, r_restricted, beta_full, beta_restricted, r_max=1.0):
    """Calculate Oster (2019) coefficient stability bounds.

    Parameters
    ----------
    r_full : float
        R² from the full (controlled) model.
    r_restricted : float
        R² from the restricted (treatment-only) model.
    beta_full : float
        Treatment coefficient from the full model.
    beta_restricted : float
        Treatment coefficient from the restricted model.
    r_max : float
        Hypothetical maximum R² (default 1.0).

    Returns
    -------
    dict with keys 'delta' and 'beta_star'.
    """
    denom_delta = (beta_restricted - beta_full) * (r_full - r_restricted)
    if abs(denom_delta) < 1e-12:
        delta = np.inf
    else:
        delta = (beta_full * (r_max - r_full)) / denom_delta

    denom_beta = r_full - r_restricted
    if abs(denom_beta) < 1e-12:
        beta_star = beta_full
    else:
        beta_star = (beta_full
                     - (beta_restricted - beta_full)
                     * ((r_max - r_full) / denom_beta))

    return {'delta': delta, 'beta_star': beta_star}


# ---------------------------------------------------------------------------
# 8. Standard controls vector
# ---------------------------------------------------------------------------

def get_controls(extended=False):
    """Return the standard controls as a list of column names.

    Parameters
    ----------
    extended : bool
        If True, append NF practice variables.

    Returns
    -------
    list of str
    """
    core = [
        'HHhead_age_Y1R3',
        'hh_head_male',
        'Household Size',
        'edu_hh_head_ord',
        'edu_woman_ord',
        'caste_SC',
        'caste_ST',
        'caste_OBC',
        'religion_Islam',
        'religion_Christianity',
        'religion_Others',
        'occ_cultivation',
        'occ_ag_labour',
        'occ_wage',
        'occ_non_ag',
        'occ_pension',
        'mnrega_bin',
        'ration_card_bin',
        'bovine_bin',
        'net_sown_area',
        'nf_duration',
        'irrigation_Y1R3',
    ]

    if extended:
        core.extend([
            'nf_kash_0_Y2R3',
            'nf_bordercrop_Y2R3',
            'nf_trapcrop_Y2R3',
            'kg_has_Y2R3',
        ])

    return core


# ---------------------------------------------------------------------------
# 9. ACZ (Agro-Climatic Zone) grouping
# ---------------------------------------------------------------------------

def get_acz_groups():
    """Return dict mapping ACZ group names to lists of ACZ values."""
    return {
        'Irrigated/High': [
            'North Coastal Zone',
            'Godavari Zone',
            'High Altitude Zone',
        ],
        'Mixed': [
            'Krishna Zone',
        ],
        'Rainfed/Low': [
            'Southern Zone',
            'Scarce rainfall zone',
        ],
    }


# ---------------------------------------------------------------------------
# 10. Save DataFrame to formatted Excel
# ---------------------------------------------------------------------------

def save_table_to_excel(df, path, sheet_name='Sheet1', title=None):
    """Save a DataFrame to Excel with basic formatting.

    Parameters
    ----------
    df : pd.DataFrame
    path : str
    sheet_name : str
    title : str or None
    """
    if not HAS_OPENPYXL:
        df.to_excel(path, sheet_name=sheet_name, index=False)
        return

    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name

    bold = Font(bold=True)
    thin_border = Border(
        bottom=Side(style='thin'),
    )

    start_row = 1
    if title:
        ws.cell(row=1, column=1, value=title).font = Font(bold=True, size=13)
        start_row = 3

    # Write headers
    for j, col in enumerate(df.columns, start=1):
        cell = ws.cell(row=start_row, column=j, value=col)
        cell.font = bold
        cell.border = thin_border
        cell.alignment = Alignment(horizontal='center')

    # Write data rows
    for i, (_, row) in enumerate(df.iterrows(), start=start_row + 1):
        for j, val in enumerate(row, start=1):
            cell = ws.cell(row=i, column=j, value=val)
            if j > 1:
                cell.alignment = Alignment(horizontal='center')

    # Auto-width columns
    for j in range(1, len(df.columns) + 1):
        col_letter = get_column_letter(j)
        max_len = max(
            len(str(ws.cell(row=r, column=j).value or ''))
            for r in range(start_row, start_row + len(df) + 1)
        )
        ws.column_dimensions[col_letter].width = min(max_len + 4, 40)

    wb.save(path)


# ---------------------------------------------------------------------------
# 11. IHS (inverse hyperbolic sine) transform
# ---------------------------------------------------------------------------

def ihs_transform(x):
    """Inverse hyperbolic sine transform: arcsinh(x) = ln(x + sqrt(x² + 1)).

    Handles zeros naturally (unlike log), approximately log(2x) for large x.
    """
    return np.arcsinh(x)


def ihs_interpret(beta, control_mean_level):
    """Back-transform an IHS regression coefficient into interpretable units.

    Given a coefficient β from a regression on IHS(Y), and the control group
    mean of Y in levels (rupees, person-days, etc.), compute:

    1. Approximate % change: (exp(β) - 1) × 100
       Valid when control_mean_level is large (IHS ≈ log for large values).

    2. Implied level change: sinh(IHS(control_mean) + β) - control_mean
       Exact back-transformation using the IHS inverse.

    Parameters
    ----------
    beta : float
        IHS regression coefficient.
    control_mean_level : float
        Control group mean in original units (e.g., rupees).

    Returns
    -------
    dict with keys:
        'pct_change': approximate percentage change
        'level_change': implied change in original units (rupees, etc.)
        'control_mean': the input control mean
        'implied_treat_mean': implied treatment group mean in levels
    """
    pct_change = (np.exp(beta) - 1) * 100

    control_ihs = np.arcsinh(control_mean_level)
    implied_treat_ihs = control_ihs + beta
    implied_treat_level = np.sinh(implied_treat_ihs)
    level_change = implied_treat_level - control_mean_level

    return {
        'pct_change': pct_change,
        'level_change': level_change,
        'control_mean': control_mean_level,
        'implied_treat_mean': implied_treat_level,
    }


def format_ihs_interpretation(beta, control_mean_level, unit='Rs'):
    """Format IHS interpretation as a readable string for presentations.

    Parameters
    ----------
    beta : float
        IHS regression coefficient.
    control_mean_level : float
        Control group mean in original units.
    unit : str
        Unit label (e.g., 'Rs', 'person-days').

    Returns
    -------
    str : e.g., "approx -68% (Rs 2,500 -> Rs 800, Delta = Rs -1,700)"
    """
    interp = ihs_interpret(beta, control_mean_level)
    pct = interp['pct_change']
    ctrl = interp['control_mean']
    treat = interp['implied_treat_mean']
    delta = interp['level_change']

    if unit == 'Rs':
        return (f"approx {pct:+.0f}% "
                f"(Rs {ctrl:,.0f} -> Rs {treat:,.0f}, "
                f"Delta = Rs {delta:+,.0f})")
    else:
        return (f"approx {pct:+.0f}% "
                f"({ctrl:,.1f} -> {treat:,.1f} {unit}, "
                f"Delta = {delta:+,.1f} {unit})")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _stars(p):
    """Return significance stars for a p-value."""
    if p < 0.01:
        return '***'
    elif p < 0.05:
        return '**'
    elif p < 0.10:
        return '*'
    return ''
