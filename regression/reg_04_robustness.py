"""
reg_04_robustness.py -- Full robustness suite for the PMDS impact study.

Checks implemented:
  1. Alternative estimators (Poisson, Logit, Ordered Probit)
  2. Propensity Score Matching (PSM)
  3. Coarsened Exact Matching (CEM)
  4. Inverse Probability Weighting (IPW)
  5. Oster (2019) bounds
  6. Wild cluster bootstrap
  7. Sensitivity checks (alternative FE, drop bad controls, winsorize)
  8. Multiple testing correction (Benjamini-Hochberg)

Output: Table_6_Robustness.xlsx with sheets Comparison, Oster, Sensitivity, Bootstrap
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

import statsmodels.api as sm
from statsmodels.discrete.discrete_model import Poisson, Logit
from scipy.spatial.distance import cdist
from scipy.stats import mstats

from reg_utils import (
    run_ancova, get_controls, oster_bounds, bh_correction,
    save_table_to_excel, _stars, OUTPUT_DIR, FIGURES_DIR,
    FOOD_GROUPS, EMP_DOMAINS,
)

try:
    import openpyxl
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PRIMARY_OUTCOMES = {
    'hdds_Y2R3':                 ('hdds_Y1R3',                 'HDDS (Diet Diversity)'),
    'emp_participation_score_Y2R3': ('emp_participation_score_Y1R3', 'Empowerment Score'),
    'kg_has_Y2R3':               ('kg_has_Y1R3',               'KG Practice (Ag)'),
}

TREAT = 'pmds_Y2R3'

# Baseline controls for propensity score estimation (PSM / IPW)
# Keep it simple: demographics + baseline outcomes only. No district dummies,
# no occupation dummies (nearly collinear and cause perfect separation).
PSM_BASELINE_VARS = [
    'HHhead_age_Y1R3', 'hh_head_male', 'Household Size',
    'edu_hh_head_ord', 'edu_woman_ord',
    'caste_SC', 'caste_ST', 'caste_OBC',
    'mnrega_bin', 'ration_card_bin', 'bovine_bin',
    'net_sown_area',
    'hdds_Y1R3', 'emp_participation_score_Y1R3', 'kg_has_Y1R3',
]

# Occupation dummies that cause collinearity with district/ACZ dummies
OCC_DUMMIES = ['occ_cultivation', 'occ_ag_labour', 'occ_wage', 'occ_non_ag', 'occ_pension']


# ===========================================================================
# Helper functions
# ===========================================================================

def _make_fe_dummies(df, fe_var='district'):
    """Return district FE dummies (drop_first)."""
    return pd.get_dummies(df[fe_var], prefix=fe_var, drop_first=True, dtype=float)


def _build_X(df, treat, baseline, controls, fe_var='district'):
    """Build X matrix with treatment, baseline, controls, and FE dummies."""
    rhs_cols = [treat]
    if baseline is not None:
        rhs_cols.append(baseline)
    rhs_cols.extend(controls)
    X = df[rhs_cols].copy()
    if fe_var is not None and fe_var in df.columns:
        fe_dum = _make_fe_dummies(df, fe_var)
        X = pd.concat([X, fe_dum], axis=1)
    X = sm.add_constant(X)
    return X


def _extract_treat(result, treat_var=TREAT):
    """Extract coefficient, SE, p-value for treatment variable."""
    if treat_var in result.params.index:
        return (result.params[treat_var],
                result.bse[treat_var],
                result.pvalues[treat_var])
    return (np.nan, np.nan, np.nan)


def _clean_sample(df, dep_var, baseline_var, controls, extra_cols=None):
    """Return a clean (no-NaN) subsample for all required columns."""
    cols = [dep_var, TREAT] + controls
    if baseline_var is not None:
        cols.append(baseline_var)
    cols.extend(['district', 'mandal'])
    if extra_cols:
        cols.extend(extra_cols)
    cols = [c for c in cols if c in df.columns]
    return df[cols].dropna().copy()


# ===========================================================================
# 1. Alternative Estimators
# ===========================================================================

def run_alternative_estimators(df, controls):
    """Poisson for count outcomes, Logit for binary, Ordered Probit for autonomy.

    Uses ACZ dummies (6 zones) instead of district dummies (13 districts)
    and drops occupation dummies to avoid perfect separation / singular matrix.
    """
    print("\n" + "="*60)
    print("1. ALTERNATIVE ESTIMATORS")
    print("="*60)

    results = {}

    # Reduced controls: drop occupation dummies to avoid collinearity
    alt_controls = [c for c in controls if c not in OCC_DUMMIES]
    # Use ACZ (6 zones) instead of district (13) to reduce dimensionality
    alt_fe = 'ACZ' if 'ACZ' in df.columns else 'district'
    print(f"  Using FE={alt_fe}, controls={len(alt_controls)} "
          f"(dropped {len(controls)-len(alt_controls)} occ dummies)")

    # --- Poisson for count outcomes (HDDS, participation score) ---
    for dep_var, (bl_var, label) in [
        ('hdds_Y2R3', ('hdds_Y1R3', 'HDDS')),
        ('emp_participation_score_Y2R3', ('emp_participation_score_Y1R3', 'Participation')),
    ]:
        try:
            samp = _clean_sample(df, dep_var, bl_var, alt_controls, extra_cols=[alt_fe] if alt_fe != 'district' else None)
            X = _build_X(samp, TREAT, bl_var, alt_controls, alt_fe)
            y = samp[dep_var]
            model = Poisson(y, X)
            # Cluster-robust SEs via fit() for discrete models
            cluster_groups = samp['mandal']
            res = model.fit(disp=0, maxiter=300, method='bfgs',
                            cov_type='cluster', cov_kwds={'groups': cluster_groups})
            c, s, p = _extract_treat(res)
            results[f'Poisson: {label}'] = (c, s, p, int(res.nobs))
            print(f"  Poisson {label}: coef={c:.4f}, SE={s:.4f}, p={p:.4f}{_stars(p)}")
        except Exception as e:
            print(f"  [WARN] Poisson {label} failed: {e}")
            results[f'Poisson: {label}'] = (np.nan, np.nan, np.nan, 0)

    # --- Logit for binary outcome (kg_has) ---
    try:
        dep_var = 'kg_has_Y2R3'
        bl_var = 'kg_has_Y1R3'
        samp = _clean_sample(df, dep_var, bl_var, alt_controls, extra_cols=[alt_fe] if alt_fe != 'district' else None)
        X = _build_X(samp, TREAT, bl_var, alt_controls, alt_fe)
        y = samp[dep_var]
        # Ensure binary
        y_bin = (y > 0).astype(float) if y.nunique() > 2 else y
        model = Logit(y_bin, X)
        # Cluster-robust SEs via fit() for discrete models
        cluster_groups = samp['mandal']
        res = model.fit(disp=0, maxiter=300, method='bfgs',
                        cov_type='cluster', cov_kwds={'groups': cluster_groups})
        c, s, p = _extract_treat(res)
        results['Logit: KG Practice'] = (c, s, p, int(res.nobs))
        print(f"  Logit KG Practice: coef={c:.4f}, SE={s:.4f}, p={p:.4f}{_stars(p)}")
    except Exception as e:
        print(f"  [WARN] Logit KG Practice failed: {e}")
        results['Logit: KG Practice'] = (np.nan, np.nan, np.nan, 0)

    # --- Logit for food groups ---
    for fg in FOOD_GROUPS:
        fg_y2 = f'{fg}_Y2R3'
        fg_y1 = f'{fg}_Y1R3'
        if fg_y2 not in df.columns:
            continue
        try:
            samp = _clean_sample(df, fg_y2, fg_y1 if fg_y1 in df.columns else None, alt_controls, extra_cols=[alt_fe] if alt_fe != 'district' else None)
            bl = fg_y1 if fg_y1 in df.columns else None
            X = _build_X(samp, TREAT, bl, alt_controls, alt_fe)
            y = samp[fg_y2]
            model = Logit(y, X)
            # Cluster-robust SEs via fit() for discrete models
            cluster_groups = samp['mandal']
            res = model.fit(disp=0, maxiter=300, method='bfgs',
                            cov_type='cluster', cov_kwds={'groups': cluster_groups})
            c, s, p = _extract_treat(res)
            results[f'Logit: {fg}'] = (c, s, p, int(res.nobs))
            print(f"  Logit {fg}: coef={c:.4f}, SE={s:.4f}, p={p:.4f}{_stars(p)}")
        except Exception as e:
            print(f"  [WARN] Logit {fg} failed: {e}")

    # --- Ordered Probit for autonomy score ---
    try:
        from statsmodels.miscmodels.ordinal_model import OrderedModel
        dep_var = 'emp_participation_score_Y2R3'
        bl_var = 'emp_participation_score_Y1R3'
        samp = _clean_sample(df, dep_var, bl_var, alt_controls, extra_cols=[alt_fe] if alt_fe != 'district' else None)
        X_cols = [TREAT, bl_var] + alt_controls
        X = samp[X_cols]
        # Add ACZ FE (fewer categories than district)
        fe_dum = _make_fe_dummies(samp, alt_fe)
        X = pd.concat([X, fe_dum], axis=1)
        y = samp[dep_var].astype(int)
        model = OrderedModel(y, X, distr='probit')
        res = model.fit(method='bfgs', disp=0, maxiter=500)
        if TREAT in res.params.index:
            c = res.params[TREAT]
            s = res.bse[TREAT]
            p = res.pvalues[TREAT]
            results['Ordered Probit: Participation'] = (c, s, p, len(samp))
            print(f"  Ordered Probit Participation: coef={c:.4f}, SE={s:.4f}, p={p:.4f}{_stars(p)}")
        else:
            print("  [WARN] Ordered Probit: treatment var not found in results")
    except Exception as e:
        print(f"  [WARN] Ordered Probit failed: {e}")

    return results


# ===========================================================================
# 2. Propensity Score Matching
# ===========================================================================

def estimate_propensity_scores(df):
    """Estimate propensity scores via logit on baseline variables.

    Uses a simple model (demographics + baseline outcomes, no district/occ dummies)
    to avoid perfect separation. Falls back to sklearn LogisticRegression(C=1.0)
    if statsmodels Logit fails to converge.
    """
    ps_vars = [v for v in PSM_BASELINE_VARS if v in df.columns]
    samp = df[[TREAT] + ps_vars].dropna().copy()
    X_raw = samp[ps_vars]
    y = samp[TREAT]

    # Try statsmodels Logit with BFGS first
    try:
        X_sm = sm.add_constant(X_raw)
        model = Logit(y, X_sm)
        res = model.fit(disp=0, maxiter=300, method='bfgs')
        samp['ps'] = res.predict(X_sm)
        return samp['ps'], res
    except Exception as e_sm:
        print(f"  [INFO] statsmodels Logit failed ({e_sm}), falling back to sklearn")

    # Fallback: sklearn LogisticRegression with L2 regularization
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    lr = LogisticRegression(penalty='l2', C=1.0, max_iter=1000, solver='lbfgs')
    lr.fit(X_scaled, y)
    samp['ps'] = lr.predict_proba(X_scaled)[:, 1]
    return samp['ps'], lr


def nearest_neighbor_match(df, ps_series, caliper=0.05):
    """Manual 1:1 nearest-neighbor matching without replacement.

    Returns matched indices as list of (treated_idx, control_idx) tuples.
    """
    # Align ps with df
    ps = ps_series.reindex(df.index)
    valid = ps.dropna().index
    treated_idx = df.loc[valid].index[df.loc[valid, TREAT] == 1]
    control_idx = df.loc[valid].index[df.loc[valid, TREAT] == 0]

    ps_t = ps.loc[treated_idx].values.reshape(-1, 1)
    ps_c = ps.loc[control_idx].values.reshape(-1, 1)

    # Distance matrix
    dist = cdist(ps_t, ps_c, metric='euclidean').squeeze()
    if dist.ndim == 1:
        dist = dist.reshape(1, -1) if len(treated_idx) == 1 else dist.reshape(-1, 1)

    matched_pairs = []
    used_controls = set()
    control_idx_list = list(control_idx)

    for i in range(len(treated_idx)):
        dists_i = dist[i, :]
        # Sort controls by distance
        sorted_j = np.argsort(dists_i)
        for j in sorted_j:
            if j not in used_controls and dists_i[j] <= caliper:
                matched_pairs.append((treated_idx[i], control_idx_list[j]))
                used_controls.add(j)
                break

    return matched_pairs


def run_psm(df, controls):
    """Run PSM: estimate PS, match, compute ATT on primary outcomes."""
    print("\n" + "="*60)
    print("2. PROPENSITY SCORE MATCHING (PSM)")
    print("="*60)

    results = {}

    try:
        ps, logit_res = estimate_propensity_scores(df)
        print(f"  Propensity score estimated. N={len(ps)}")
        print(f"  PS range: [{ps.min():.4f}, {ps.max():.4f}]")

        # Common support: trim non-overlapping
        ps_t = ps[df.loc[ps.index, TREAT] == 1]
        ps_c = ps[df.loc[ps.index, TREAT] == 0]
        cs_min = max(ps_t.min(), ps_c.min())
        cs_max = min(ps_t.max(), ps_c.max())
        print(f"  Common support: [{cs_min:.4f}, {cs_max:.4f}]")

        # Trim to common support
        ps_trimmed = ps[(ps >= cs_min) & (ps <= cs_max)]
        df_cs = df.loc[ps_trimmed.index].copy()
        df_cs['ps'] = ps_trimmed
        print(f"  After trimming: N={len(df_cs)} "
              f"(T={int(df_cs[TREAT].sum())}, C={int((1-df_cs[TREAT]).sum())})")

        # Match
        matched_pairs = nearest_neighbor_match(df_cs, ps_trimmed, caliper=0.1)
        print(f"  Matched pairs: {len(matched_pairs)}")

        if len(matched_pairs) < 20:
            print("  [WARN] Too few matched pairs, relaxing caliper to 0.25")
            matched_pairs = nearest_neighbor_match(df_cs, ps_trimmed, caliper=0.25)
            print(f"  Matched pairs (relaxed): {len(matched_pairs)}")

        matched_idx = set()
        for t_i, c_i in matched_pairs:
            matched_idx.add(t_i)
            matched_idx.add(c_i)
        df_matched = df.loc[list(matched_idx)].copy()

        # ATT for each primary outcome
        for dep_var, (bl_var, label) in PRIMARY_OUTCOMES.items():
            try:
                res = run_ancova(df_matched, dep_var, TREAT, bl_var, controls,
                                 fe_var='district', cluster_var='mandal')
                c, s, p = _extract_treat(res)
                results[f'PSM: {label}'] = (c, s, p, int(res.nobs))
            except Exception as e:
                print(f"  [WARN] PSM ATT for {label} failed: {e}")
                results[f'PSM: {label}'] = (np.nan, np.nan, np.nan, len(df_matched))

    except Exception as e:
        print(f"  [WARN] PSM failed: {e}")
        import traceback
        traceback.print_exc()

    return results


# ===========================================================================
# 3. Coarsened Exact Matching (CEM)
# ===========================================================================

def run_cem(df, controls):
    """Coarsened Exact Matching on district, caste, land bins, education bins."""
    print("\n" + "="*60)
    print("3. COARSENED EXACT MATCHING (CEM)")
    print("="*60)

    results = {}

    try:
        samp = df.copy()

        # --- Coarsening ---
        # District: exact (already categorical)
        samp['cem_district'] = samp['district']

        # Caste: exact bins from dummies
        def caste_group(row):
            if row.get('caste_SC', 0) == 1: return 'SC'
            if row.get('caste_ST', 0) == 1: return 'ST'
            if row.get('caste_OBC', 0) == 1: return 'OBC'
            return 'General'
        samp['cem_caste'] = samp.apply(caste_group, axis=1)

        # Land size bins: 0-1, 1-2, 2-5, 5+ acres
        samp['cem_land'] = pd.cut(
            samp['net_sown_area'],
            bins=[-np.inf, 1, 2, 5, np.inf],
            labels=['0-1', '1-2', '2-5', '5+'],
            right=True,
        )

        # Education bins: 0-2, 3-5, 6-8
        samp['cem_edu'] = pd.cut(
            samp['edu_hh_head_ord'],
            bins=[-np.inf, 2, 5, np.inf],
            labels=['0-2', '3-5', '6-8'],
            right=True,
        )

        cem_vars = ['cem_district', 'cem_caste', 'cem_land', 'cem_edu']
        samp = samp.dropna(subset=cem_vars + [TREAT])

        # Create strata
        samp['cem_strata'] = (samp[cem_vars].astype(str)
                               .apply(lambda x: '|'.join(x), axis=1))

        # Keep strata with at least 1 treated and 1 control
        strata_counts = samp.groupby('cem_strata')[TREAT].agg(['sum', 'count'])
        strata_counts['n_control'] = strata_counts['count'] - strata_counts['sum']
        valid_strata = strata_counts[
            (strata_counts['sum'] >= 1) & (strata_counts['n_control'] >= 1)
        ].index
        df_matched = samp[samp['cem_strata'].isin(valid_strata)].copy()

        n_t = int(df_matched[TREAT].sum())
        n_c = int((1 - df_matched[TREAT]).sum())
        print(f"  CEM strata with both T&C: {len(valid_strata)}")
        print(f"  Matched sample: N={len(df_matched)} (T={n_t}, C={n_c})")

        # CEM weights: within each stratum, weight controls to match treated count
        cem_weights = pd.Series(1.0, index=df_matched.index)
        for stratum in valid_strata:
            mask = df_matched['cem_strata'] == stratum
            nt_s = df_matched.loc[mask, TREAT].sum()
            nc_s = (1 - df_matched.loc[mask, TREAT]).sum()
            if nc_s > 0:
                w = nt_s / nc_s
                control_mask = mask & (df_matched[TREAT] == 0)
                cem_weights.loc[control_mask] = w

        # Run weighted ANCOVA on matched sample
        for dep_var, (bl_var, label) in PRIMARY_OUTCOMES.items():
            try:
                sub = _clean_sample(df_matched, dep_var, bl_var, controls)
                X = _build_X(sub, TREAT, bl_var, controls, 'district')
                y = sub[dep_var]
                w = cem_weights.reindex(sub.index).fillna(1.0)
                cluster_groups = sub['mandal'].values
                model = sm.WLS(y, X, weights=w)
                res = model.fit(cov_type='cluster',
                                cov_kwds={'groups': cluster_groups})
                c, s, p = _extract_treat(res)
                results[f'CEM: {label}'] = (c, s, p, int(res.nobs))
                print(f"  CEM {label}: coef={c:.4f}, SE={s:.4f}, p={p:.4f}{_stars(p)}")
            except Exception as e:
                print(f"  [WARN] CEM {label} failed: {e}")
                results[f'CEM: {label}'] = (np.nan, np.nan, np.nan, 0)

    except Exception as e:
        print(f"  [WARN] CEM failed: {e}")
        import traceback
        traceback.print_exc()

    return results


# ===========================================================================
# 4. Inverse Probability Weighting (IPW)
# ===========================================================================

def run_ipw(df, controls):
    """IPW: weight = 1/ps for treated, 1/(1-ps) for control, trim at 99th pctile."""
    print("\n" + "="*60)
    print("4. INVERSE PROBABILITY WEIGHTING (IPW)")
    print("="*60)

    results = {}

    try:
        ps, _ = estimate_propensity_scores(df)
        samp = df.loc[ps.index].copy()
        samp['ps'] = ps

        # Construct weights
        samp['ipw'] = np.where(samp[TREAT] == 1,
                               1.0 / samp['ps'],
                               1.0 / (1.0 - samp['ps']))

        # Trim extreme weights at 99th percentile
        cap = samp['ipw'].quantile(0.99)
        samp['ipw'] = samp['ipw'].clip(upper=cap)
        print(f"  IPW weights: mean={samp['ipw'].mean():.2f}, "
              f"median={samp['ipw'].median():.2f}, max(capped)={cap:.2f}")

        # Weighted ANCOVA
        for dep_var, (bl_var, label) in PRIMARY_OUTCOMES.items():
            try:
                sub = _clean_sample(samp, dep_var, bl_var, controls)
                X = _build_X(sub, TREAT, bl_var, controls, 'district')
                y = sub[dep_var]
                w = samp.loc[sub.index, 'ipw']
                cluster_groups = sub['mandal'].values
                model = sm.WLS(y, X, weights=w)
                res = model.fit(cov_type='cluster',
                                cov_kwds={'groups': cluster_groups})
                c, s, p = _extract_treat(res)
                results[f'IPW: {label}'] = (c, s, p, int(res.nobs))
                print(f"  IPW {label}: coef={c:.4f}, SE={s:.4f}, p={p:.4f}{_stars(p)}")
            except Exception as e:
                print(f"  [WARN] IPW {label} failed: {e}")
                results[f'IPW: {label}'] = (np.nan, np.nan, np.nan, 0)

    except Exception as e:
        print(f"  [WARN] IPW failed: {e}")
        import traceback
        traceback.print_exc()

    return results


# ===========================================================================
# 5. Oster (2019) Bounds
# ===========================================================================

def run_oster(df, controls):
    """Oster bounds: restricted (no controls) vs full model for each outcome."""
    print("\n" + "="*60)
    print("5. OSTER (2019) BOUNDS")
    print("="*60)

    oster_results = {}

    for dep_var, (bl_var, label) in PRIMARY_OUTCOMES.items():
        try:
            samp = _clean_sample(df, dep_var, bl_var, controls)

            # Restricted model: treatment + baseline + district FE only
            X_r = _build_X(samp, TREAT, bl_var, [], 'district')
            y = samp[dep_var]
            res_r = sm.OLS(y, X_r).fit()

            # Full model: treatment + baseline + controls + district FE
            X_f = _build_X(samp, TREAT, bl_var, controls, 'district')
            res_f = sm.OLS(y, X_f).fit()

            r_restricted = res_r.rsquared
            r_full = res_f.rsquared
            beta_restricted = res_r.params[TREAT]
            beta_full = res_f.params[TREAT]

            # R_max as Oster recommends
            r_max = min(2.2 * r_full, 1.0)

            ob = oster_bounds(r_full, r_restricted, beta_full, beta_restricted,
                              r_max=r_max)

            delta = ob['delta']
            beta_star = ob['beta_star']

            robust = abs(delta) > 1 if np.isfinite(delta) else True
            robust_str = "ROBUST" if robust else "NOT ROBUST"

            oster_results[label] = {
                'beta_restricted': beta_restricted,
                'beta_full': beta_full,
                'R2_restricted': r_restricted,
                'R2_full': r_full,
                'R_max': r_max,
                'delta': delta,
                'beta_star': beta_star,
                'robust': robust_str,
            }

            print(f"  {label}:")
            print(f"    beta_restricted={beta_restricted:.4f}, beta_full={beta_full:.4f}")
            print(f"    R2_restricted={r_restricted:.4f}, R2_full={r_full:.4f}, "
                  f"R_max={r_max:.4f}")
            print(f"    delta={delta:.4f}, beta*={beta_star:.4f} -> {robust_str}")

        except Exception as e:
            print(f"  [WARN] Oster {label} failed: {e}")
            oster_results[label] = {
                'beta_restricted': np.nan, 'beta_full': np.nan,
                'R2_restricted': np.nan, 'R2_full': np.nan,
                'R_max': np.nan, 'delta': np.nan, 'beta_star': np.nan,
                'robust': 'FAILED',
            }

    return oster_results


# ===========================================================================
# 6. Wild Cluster Bootstrap
# ===========================================================================

def run_wild_bootstrap(df, controls):
    """Wild cluster bootstrap for primary outcomes (13 district clusters)."""
    print("\n" + "="*60)
    print("6. WILD CLUSTER BOOTSTRAP")
    print("="*60)

    results = {}

    try:
        from wildboottest.wildboottest import wildboottest
        HAS_WB = True
    except ImportError:
        try:
            from wildboottest import wildboottest
            HAS_WB = True
        except ImportError:
            HAS_WB = False

    if not HAS_WB:
        print("  [INFO] wildboottest package not installed. Skipping.")
        print("  Install with: pip install wildboottest")
        return results

    for dep_var, (bl_var, label) in PRIMARY_OUTCOMES.items():
        try:
            samp = _clean_sample(df, dep_var, bl_var, controls)
            X = _build_X(samp, TREAT, bl_var, controls, 'district')
            y = samp[dep_var]
            cluster = samp['mandal']

            # wildboottest expects specific API
            wb_res = wildboottest(
                X=X, Y=y,
                cluster=cluster,
                bootcluster=samp['district'],
                B=9999,
                imposex=True,
                seed=42,
            )

            # Extract p-value for treatment variable
            treat_idx = list(X.columns).index(TREAT)
            boot_p = wb_res['Pvalue'] if isinstance(wb_res, dict) else float(wb_res)
            results[f'Bootstrap: {label}'] = boot_p
            print(f"  {label}: bootstrap p-value = {boot_p:.4f}")

        except Exception as e:
            print(f"  [WARN] Wild bootstrap {label} failed: {e}")
            results[f'Bootstrap: {label}'] = np.nan

    return results


# ===========================================================================
# 7. Sensitivity Checks
# ===========================================================================

def run_sensitivity_checks(df, controls):
    """Sensitivity: ACZ FE, drop NF controls, winsorize outcomes."""
    print("\n" + "="*60)
    print("7. SENSITIVITY CHECKS")
    print("="*60)

    results = {}

    # --- 7a. Replace district FE with ACZ FE ---
    print("\n  --- 7a. ACZ Fixed Effects (replacing district FE) ---")
    if 'ACZ' in df.columns:
        for dep_var, (bl_var, label) in PRIMARY_OUTCOMES.items():
            try:
                res = run_ancova(df, dep_var, TREAT, bl_var, controls,
                                 fe_var='ACZ', cluster_var='mandal')
                c, s, p = _extract_treat(res)
                results[f'ACZ FE: {label}'] = (c, s, p, int(res.nobs))
            except Exception as e:
                print(f"  [WARN] ACZ FE {label} failed: {e}")
                results[f'ACZ FE: {label}'] = (np.nan, np.nan, np.nan, 0)
    else:
        print("  [INFO] ACZ column not found in data. Skipping ACZ FE check.")

    # --- 7b. Drop NF practice controls (potential bad controls) ---
    print("\n  --- 7b. Drop NF Practice Controls ---")
    nf_controls_to_drop = ['nf_duration']
    # Also drop any endogenous NF practice variables if present
    nf_extras = ['nf_kash_0_Y2R3', 'nf_bordercrop_Y2R3', 'nf_trapcrop_Y2R3']
    controls_no_nf = [c for c in controls
                      if c not in nf_controls_to_drop and c not in nf_extras]

    for dep_var, (bl_var, label) in PRIMARY_OUTCOMES.items():
        try:
            res = run_ancova(df, dep_var, TREAT, bl_var, controls_no_nf,
                             fe_var='district', cluster_var='mandal')
            c, s, p = _extract_treat(res)
            results[f'No NF Controls: {label}'] = (c, s, p, int(res.nobs))
        except Exception as e:
            print(f"  [WARN] No NF Controls {label} failed: {e}")
            results[f'No NF Controls: {label}'] = (np.nan, np.nan, np.nan, 0)

    # --- 7c. Winsorize continuous outcomes at 1%/99% ---
    print("\n  --- 7c. Winsorized Outcomes (1%/99%) ---")
    df_w = df.copy()
    for dep_var, (bl_var, label) in PRIMARY_OUTCOMES.items():
        try:
            if dep_var in df_w.columns:
                vals = df_w[dep_var].dropna()
                lo, hi = np.percentile(vals, [1, 99])
                df_w[dep_var] = df_w[dep_var].clip(lo, hi)

            res = run_ancova(df_w, dep_var, TREAT, bl_var, controls,
                             fe_var='district', cluster_var='mandal')
            c, s, p = _extract_treat(res)
            results[f'Winsorized: {label}'] = (c, s, p, int(res.nobs))
        except Exception as e:
            print(f"  [WARN] Winsorized {label} failed: {e}")
            results[f'Winsorized: {label}'] = (np.nan, np.nan, np.nan, 0)

    return results


# ===========================================================================
# 8. Multiple Testing Correction
# ===========================================================================

def run_multiple_testing(df, controls):
    """BH correction for primary p-values within outcome families."""
    print("\n" + "="*60)
    print("8. MULTIPLE TESTING CORRECTION (Benjamini-Hochberg)")
    print("="*60)

    # Collect primary p-values from OLS ANCOVA
    families = {
        'Diet': [],
        'Empowerment': [],
        'Agriculture': [],
    }

    # Diet family: HDDS + food groups
    try:
        res = run_ancova(df, 'hdds_Y2R3', TREAT, 'hdds_Y1R3', controls,
                         fe_var='district', cluster_var='mandal')
        if TREAT in res.pvalues.index:
            families['Diet'].append(('HDDS', res.pvalues[TREAT]))
    except Exception:
        pass

    for fg in FOOD_GROUPS:
        fg_y2 = f'{fg}_Y2R3'
        fg_y1 = f'{fg}_Y1R3'
        if fg_y2 not in df.columns:
            continue
        try:
            bl = fg_y1 if fg_y1 in df.columns else None
            res = run_ancova(df, fg_y2, TREAT, bl, controls,
                             fe_var='district', cluster_var='mandal')
            if TREAT in res.pvalues.index:
                families['Diet'].append((fg, res.pvalues[TREAT]))
        except Exception:
            pass

    # Empowerment family: participation score + domains
    try:
        res = run_ancova(df, 'emp_participation_score_Y2R3', TREAT,
                         'emp_participation_score_Y1R3', controls,
                         fe_var='district', cluster_var='mandal')
        if TREAT in res.pvalues.index:
            families['Empowerment'].append(('Participation Score',
                                            res.pvalues[TREAT]))
    except Exception:
        pass

    for dom in EMP_DOMAINS:
        dep = f'emp_{dom}_Y2R3'
        bl = f'emp_{dom}_Y1R3'
        if dep not in df.columns:
            continue
        try:
            bl_use = bl if bl in df.columns else None
            res = run_ancova(df, dep, TREAT, bl_use, controls,
                             fe_var='district', cluster_var='mandal')
            if TREAT in res.pvalues.index:
                families['Empowerment'].append((dom, res.pvalues[TREAT]))
        except Exception:
            pass

    # Agriculture family: kg_has
    try:
        res = run_ancova(df, 'kg_has_Y2R3', TREAT, 'kg_has_Y1R3', controls,
                         fe_var='district', cluster_var='mandal')
        if TREAT in res.pvalues.index:
            families['Agriculture'].append(('KG Practice', res.pvalues[TREAT]))
    except Exception:
        pass

    # Apply BH within each family
    bh_results = {}
    for family, pvals_list in families.items():
        if not pvals_list:
            print(f"  {family}: no p-values to correct")
            continue

        pvals_dict = {name: p for name, p in pvals_list}
        corrected = bh_correction(pvals_dict)

        print(f"\n  {family} family ({len(pvals_list)} tests):")
        for name, (orig_p, adj_p, sig) in corrected.items():
            sig_str = "SIG" if sig else ""
            print(f"    {name:30s}: p={orig_p:.4f} -> q={adj_p:.4f} {sig_str}")

        bh_results[family] = corrected

    return bh_results


# ===========================================================================
# Output: Build and save Table 6
# ===========================================================================

def build_comparison_sheet(ols_results, alt_results, psm_results,
                           cem_results, ipw_results):
    """Build the 'Comparison' sheet for Table 6."""
    rows = []

    # OLS ANCOVA baseline
    for dep_var, (bl_var, label) in PRIMARY_OUTCOMES.items():
        if label in ols_results:
            c, s, p, n = ols_results[label]
            rows.append({
                'Method': 'OLS ANCOVA',
                'Outcome': label,
                'Coefficient': f'{c:.4f}{_stars(p)}' if not np.isnan(c) else '',
                'SE': f'({s:.4f})' if not np.isnan(s) else '',
                'p-value': f'{p:.4f}' if not np.isnan(p) else '',
                'N': n,
            })

    # Alternative estimators
    for key, (c, s, p, n) in alt_results.items():
        # Only primary outcomes for the comparison table
        if any(lbl in key for _, (_, lbl) in PRIMARY_OUTCOMES.items()):
            rows.append({
                'Method': key.split(':')[0].strip(),
                'Outcome': key.split(':')[1].strip() if ':' in key else key,
                'Coefficient': f'{c:.4f}{_stars(p)}' if not np.isnan(c) else '',
                'SE': f'({s:.4f})' if not np.isnan(s) else '',
                'p-value': f'{p:.4f}' if not np.isnan(p) else '',
                'N': n,
            })

    # PSM
    for key, (c, s, p, n) in psm_results.items():
        rows.append({
            'Method': 'PSM (NN 1:1)',
            'Outcome': key.split(':')[1].strip() if ':' in key else key,
            'Coefficient': f'{c:.4f}{_stars(p)}' if not np.isnan(c) else '',
            'SE': f'({s:.4f})' if not np.isnan(s) else '',
            'p-value': f'{p:.4f}' if not np.isnan(p) else '',
            'N': n,
        })

    # CEM
    for key, (c, s, p, n) in cem_results.items():
        rows.append({
            'Method': 'CEM',
            'Outcome': key.split(':')[1].strip() if ':' in key else key,
            'Coefficient': f'{c:.4f}{_stars(p)}' if not np.isnan(c) else '',
            'SE': f'({s:.4f})' if not np.isnan(s) else '',
            'p-value': f'{p:.4f}' if not np.isnan(p) else '',
            'N': n,
        })

    # IPW
    for key, (c, s, p, n) in ipw_results.items():
        rows.append({
            'Method': 'IPW',
            'Outcome': key.split(':')[1].strip() if ':' in key else key,
            'Coefficient': f'{c:.4f}{_stars(p)}' if not np.isnan(c) else '',
            'SE': f'({s:.4f})' if not np.isnan(s) else '',
            'p-value': f'{p:.4f}' if not np.isnan(p) else '',
            'N': n,
        })

    return pd.DataFrame(rows)


def build_oster_sheet(oster_results):
    """Build the 'Oster' sheet."""
    rows = []
    for label, vals in oster_results.items():
        rows.append({
            'Outcome': label,
            'beta_restricted': f"{vals['beta_restricted']:.4f}" if np.isfinite(vals.get('beta_restricted', np.nan)) else '',
            'beta_full': f"{vals['beta_full']:.4f}" if np.isfinite(vals.get('beta_full', np.nan)) else '',
            'R2_restricted': f"{vals['R2_restricted']:.4f}" if np.isfinite(vals.get('R2_restricted', np.nan)) else '',
            'R2_full': f"{vals['R2_full']:.4f}" if np.isfinite(vals.get('R2_full', np.nan)) else '',
            'R_max': f"{vals['R_max']:.4f}" if np.isfinite(vals.get('R_max', np.nan)) else '',
            'delta (Oster)': f"{vals['delta']:.4f}" if np.isfinite(vals.get('delta', np.nan)) else 'Inf',
            'beta*': f"{vals['beta_star']:.4f}" if np.isfinite(vals.get('beta_star', np.nan)) else '',
            'Robust?': vals.get('robust', ''),
        })
    return pd.DataFrame(rows)


def build_sensitivity_sheet(sens_results):
    """Build the 'Sensitivity' sheet."""
    rows = []
    for key, (c, s, p, n) in sens_results.items():
        parts = key.split(':')
        method = parts[0].strip()
        outcome = parts[1].strip() if len(parts) > 1 else key
        rows.append({
            'Specification': method,
            'Outcome': outcome,
            'Coefficient': f'{c:.4f}{_stars(p)}' if not np.isnan(c) else '',
            'SE': f'({s:.4f})' if not np.isnan(s) else '',
            'p-value': f'{p:.4f}' if not np.isnan(p) else '',
            'N': n,
        })
    return pd.DataFrame(rows)


def build_bootstrap_sheet(boot_results):
    """Build the 'Bootstrap' sheet."""
    if not boot_results:
        return pd.DataFrame({'Note': ['Wild cluster bootstrap not available (package not installed)']})
    rows = []
    for key, p in boot_results.items():
        outcome = key.split(':')[1].strip() if ':' in key else key
        rows.append({
            'Outcome': outcome,
            'Bootstrap p-value': f'{p:.4f}' if not np.isnan(p) else 'Failed',
            'Significant (5%)': 'Yes' if (not np.isnan(p) and p < 0.05) else 'No',
        })
    return pd.DataFrame(rows)


def save_table_6(comparison_df, oster_df, sensitivity_df, bootstrap_df):
    """Save all sheets to Table_6_Robustness.xlsx."""
    path = os.path.join(OUTPUT_DIR, 'Table_6_Robustness.xlsx')
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if HAS_OPENPYXL:
        with pd.ExcelWriter(path, engine='openpyxl') as writer:
            comparison_df.to_excel(writer, sheet_name='Comparison', index=False)
            oster_df.to_excel(writer, sheet_name='Oster', index=False)
            sensitivity_df.to_excel(writer, sheet_name='Sensitivity', index=False)
            bootstrap_df.to_excel(writer, sheet_name='Bootstrap', index=False)

        # Format with openpyxl
        wb = openpyxl.load_workbook(path)
        bold = openpyxl.styles.Font(bold=True)
        for ws in wb.worksheets:
            for cell in ws[1]:
                cell.font = bold
            for col in ws.columns:
                max_len = max(len(str(c.value or '')) for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 40)
        wb.save(path)
    else:
        with pd.ExcelWriter(path) as writer:
            comparison_df.to_excel(writer, sheet_name='Comparison', index=False)
            oster_df.to_excel(writer, sheet_name='Oster', index=False)
            sensitivity_df.to_excel(writer, sheet_name='Sensitivity', index=False)
            bootstrap_df.to_excel(writer, sheet_name='Bootstrap', index=False)

    print(f"\n  Saved Table 6 -> {path}")


# ===========================================================================
# Main
# ===========================================================================

def main():
    print("=" * 60)
    print("ROBUSTNESS SUITE -- PMDS Impact Study")
    print("=" * 60)

    # Load data
    data_path = os.path.join(OUTPUT_DIR, 'reg_analysis_data.pkl')
    df = pd.read_pickle(data_path)
    print(f"\nData loaded: {len(df)} rows, {len(df.columns)} columns")
    print(f"Treatment (pmds_Y2R3): T={int(df[TREAT].sum())}, "
          f"C={int((1 - df[TREAT]).sum())}")

    controls = get_controls()
    print(f"Controls: {len(controls)} variables")

    # ---- OLS ANCOVA baseline (for comparison) ----
    print("\n" + "="*60)
    print("0. OLS ANCOVA BASELINE (for comparison)")
    print("="*60)
    ols_results = {}
    for dep_var, (bl_var, label) in PRIMARY_OUTCOMES.items():
        try:
            res = run_ancova(df, dep_var, TREAT, bl_var, controls,
                             fe_var='district', cluster_var='mandal')
            c, s, p = _extract_treat(res)
            ols_results[label] = (c, s, p, int(res.nobs))
        except Exception as e:
            print(f"  [WARN] OLS {label} failed: {e}")
            ols_results[label] = (np.nan, np.nan, np.nan, 0)

    # ---- Run all robustness checks ----
    alt_results = run_alternative_estimators(df, controls)
    psm_results = run_psm(df, controls)
    cem_results = run_cem(df, controls)
    ipw_results = run_ipw(df, controls)
    oster_results = run_oster(df, controls)
    boot_results = run_wild_bootstrap(df, controls)
    sens_results = run_sensitivity_checks(df, controls)
    bh_results = run_multiple_testing(df, controls)

    # ---- Build output tables ----
    print("\n" + "="*60)
    print("BUILDING OUTPUT TABLES")
    print("="*60)

    comparison_df = build_comparison_sheet(ols_results, alt_results,
                                           psm_results, cem_results, ipw_results)
    oster_df = build_oster_sheet(oster_results)
    sensitivity_df = build_sensitivity_sheet(sens_results)
    bootstrap_df = build_bootstrap_sheet(boot_results)

    # Print summary tables
    print("\n--- Comparison Table ---")
    print(comparison_df.to_string(index=False))
    print("\n--- Oster Bounds ---")
    print(oster_df.to_string(index=False))
    print("\n--- Sensitivity Checks ---")
    print(sensitivity_df.to_string(index=False))
    print("\n--- Bootstrap ---")
    print(bootstrap_df.to_string(index=False))

    # ---- BH correction summary ----
    print("\n--- Multiple Testing (BH) Summary ---")
    for family, corrected in bh_results.items():
        print(f"  {family}:")
        for name, (orig, adj, sig) in corrected.items():
            print(f"    {name:30s}: p={orig:.4f} -> q={adj:.4f} "
                  f"{'[sig]' if sig else ''}")

    # Save
    save_table_6(comparison_df, oster_df, sensitivity_df, bootstrap_df)

    print("\n" + "="*60)
    print("ROBUSTNESS SUITE COMPLETE")
    print("="*60)


if __name__ == '__main__':
    main()
