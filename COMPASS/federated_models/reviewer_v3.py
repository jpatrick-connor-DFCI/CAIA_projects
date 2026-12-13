"""Helpers for the v3 TODO testing notebooks (COMPASS/notebooks/testing/01-08).

Only functions that do not already exist live here; the notebooks import the rest from
reviewer_questions / reviewer_extended / reviewer_sources / subgroup_transfer /
checklist_augmentation and survival_common. Patient-level frames stay in memory; callers
write aggregate tables only.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy import optimize, stats
from scipy.stats.contingency import odds_ratio

from reviewer_questions import km_risk, cox_unstandardized, risk_groups
from reviewer_extended import breslow_at
from survival_common import federated_endpoint_transfer as fet

SCORE_REQUIRED = {'person_id', 'endpoint', 'model_family', 'landmark_days', 'config', 'risk_score',
                  'duration_days', 'event'}
SCORE_IDENTITY = ['endpoint', 'bundle', 'model_family', 'landmark_days', 'config', 'model_horizon_days',
                  'person_id']
TRANSFER_ENDPOINTS = ('nepc_t1', 'nepc_t1_t2', 'nepc_t1_t2_t3', 'avpc', 'avpc_or_adjacent')
DAYS_PER_MONTH = 30.4375
SUBTYPE_TIER_TO_CLASS = {'prad': 'PRAD', 'conventional': 'PRAD', 'avpc_adjacent': 'PRAD', 'avpc': 'AVPC',
                         'nepc_t1': 'NEPC', 'nepc_t2': 'NEPC', 'nepc_t3': 'NEPC', 'nepc': 'NEPC'}


# ----------------------------------------------------------------------------- inputs
def output_dirs(fig_root, name):
    """(figure dir, data dir): PDFs go to reviewer_v3/<name>, tables to reviewer_v3_data/<name>."""
    fig = Path(fig_root) / 'reviewer_v3' / name
    data = Path(fig_root) / 'reviewer_v3_data' / name
    fig.mkdir(parents=True, exist_ok=True); data.mkdir(parents=True, exist_ok=True)
    return fig, data


def load_scores(path, config='both'):
    """transfer_scores.csv from notebook 04, validated as in the old reviewer notebook."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'{path} missing; run manuscript notebook 04 first.')
    s = pd.read_csv(path, dtype={'person_id': 'string'}, low_memory=False)
    missing = SCORE_REQUIRED - set(s)
    if missing: raise ValueError(f'Missing score columns: {sorted(missing)}')
    s['person_id'] = pd.to_numeric(s.person_id, errors='raise').astype('Int64').astype('string')
    s = s[s.config.eq(config)].copy()
    if s.empty: raise ValueError(f'No rows for config={config!r}')
    for c in ('risk_score', 'duration_days', 'event', 'landmark_days', 'model_horizon_days'):
        if c in s: s[c] = pd.to_numeric(s[c], errors='coerce')
    if s[['risk_score', 'duration_days', 'event']].isna().any().any() or not s.event.isin([0, 1]).all() \
            or (s.duration_days <= 0).any():
        raise ValueError('Invalid scores, durations or events')
    if s.duplicated([c for c in SCORE_IDENTITY if c in s]).any():
        raise ValueError('Duplicate patient/model identities in transfer scores')
    s['event'] = s.event.astype(int)
    return s


def one_model(scores, endpoint, family, landmark, horizon=None):
    """One patient frame for a single model; stops rather than pooling models."""
    d = scores[scores.endpoint.eq(endpoint) & scores.model_family.eq(family) & scores.landmark_days.eq(landmark)]
    if horizon is not None: d = d[d.model_horizon_days.eq(horizon)]
    if d.person_id.duplicated().any():
        raise ValueError(f'Several {family} models for {endpoint} at day {landmark}; select one bundle')
    return d.copy()


def bundle_for(run, scores, family, config='both'):
    """(stem, merged bundle) for a family, from notebook 04's transfer_run.json."""
    from survival_common.federated_inference import load_bundle, merge_bundles
    stems = scores.loc[scores.model_family.eq(family), 'bundle'].dropna().unique()
    if len(stems) != 1: raise ValueError(f'Expected one {family} bundle in scores, found {list(stems)}')
    stem = stems[0]
    if stem not in run['bundles']: raise ValueError(f'{stem} not recorded in transfer_run.json')
    paths = run['bundles'][stem]['paths']
    return stem, merge_bundles([load_bundle(p) for p in paths], sources=paths)


# ----------------------------------------------------------------------------- calibration
def ipcw_targets(duration, event, horizon):
    """Binary status at `horizon` with IPCW weights (unknown rows get weight 0)."""
    from COMPASS.multivariable_models.predictive_checklists.survival import CensoringDistribution, horizon_targets
    t = np.asarray(duration, float); e = np.asarray(event, int)
    y, w, _ = horizon_targets(t, e, float(horizon), CensoringDistribution.fit(t, e))
    return np.asarray(y), np.asarray(w, float)


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def weighted_logistic(y, x, w, offset=None):
    """Weighted logistic regression: returns coefficients for [intercept, *x columns]."""
    y = np.asarray(y, float); w = np.asarray(w, float)
    X = np.column_stack([np.ones(len(y))] + ([] if x is None else [np.asarray(x, float)]))
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)

    def loss(b):
        eta = X @ b + off
        return -(w * (y * eta - np.logaddexp(0, eta))).sum()

    def grad(b):
        eta = X @ b + off
        return -X.T @ (w * (y - 1 / (1 + np.exp(-eta))))

    fit = optimize.minimize(loss, np.zeros(X.shape[1]), jac=grad, method='BFGS')
    return fit.x if fit.success or np.isfinite(fit.x).all() else np.full(X.shape[1], np.nan)


def logistic_calibration(prob, duration, event, horizon):
    """Calibration intercept (slope fixed at 1; 0 is ideal) and slope (1 is ideal) at a horizon.

    Fitted on IPCW-weighted binary status at `horizon` against logit(predicted risk).
    """
    y, w = ipcw_targets(duration, event, horizon)
    keep = (y >= 0) & (w > 0) & np.isfinite(prob)
    if keep.sum() < 20 or len(np.unique(y[keep])) < 2: return np.nan, np.nan
    lp = _logit(np.asarray(prob)[keep])
    intercept = weighted_logistic(y[keep], None, w[keep], offset=lp)[0]
    slope = weighted_logistic(y[keep], lp, w[keep])[1]
    return float(intercept), float(slope)


def recalibrated_risk(train, horizon, update='baseline', score=None):
    """DFCI-recalibrated absolute risk at `horizon` from a relative score (Breslow on DFCI).

    update='baseline' keeps the score as a fixed offset; 'slope' also refits its Cox slope.
    `score` scores another frame with the fit from `train` (default: train itself).
    """
    t = train.duration_days.to_numpy(float); e = train.event.to_numpy(int)
    lp = train.risk_score.to_numpy(float)
    beta = 1.0 if update == 'baseline' else cox_unstandardized(train)
    target = (train if score is None else score).risk_score.to_numpy(float)
    if not np.isfinite(beta): return np.full(len(target), np.nan)
    h0 = breslow_at(t, e, beta * lp, horizon)
    return 1 - np.exp(-h0 * np.exp(np.clip(beta * target, -100, 100)))


def calibration_summary(d, versions, horizons, n_boot=1000, seed=0):
    """Per version x horizon: O:E, logistic intercept/slope, Brier, with patient-bootstrap CIs.

    `versions` maps a name to predict(frame, horizon) -> risk; recalibrated versions refit inside
    each bootstrap draw. Draws are not stratified: these are absolute-risk measures.
    """
    rng = np.random.default_rng(seed); rows = []
    t = d.duration_days.to_numpy(float); e = d.event.to_numpy(int)
    for h in horizons:
        obs = km_risk(t, e, h)
        for name, predict in versions.items():
            p = np.asarray(predict(d, h), float)
            if not np.isfinite(p).all() or not np.isfinite(obs): continue
            intercept, slope = logistic_calibration(p, t, e, h)
            brier = fet.ipcw_brier(t, e, p, h); ref = fet.ipcw_brier(t, e, np.full(len(t), obs), h)
            draws = []
            for _ in range(n_boot):
                z = d.iloc[rng.integers(0, len(d), len(d))]
                try:
                    q = np.asarray(predict(z, h), float); o = km_risk(z.duration_days, z.event, h)
                    draws.append((o / q.mean(), *logistic_calibration(q, z.duration_days, z.event, h)))
                except (ValueError, ZeroDivisionError, FloatingPointError):
                    continue
            draws = np.asarray(draws, float).reshape(-1, 3)
            ci = lambda j: tuple(np.nanquantile(draws[:, j], [.025, .975])) if np.isfinite(draws[:, j]).sum() >= 20 else (np.nan, np.nan)
            (oe_lo, oe_hi), (a_lo, a_hi), (b_lo, b_hi) = ci(0), ci(1), ci(2)
            rows.append(dict(version=name, horizon_days=h, n=len(d), events=int(e.sum()), observed=obs,
                             expected=p.mean(), observed_expected=obs / p.mean(), oe_lower=oe_lo, oe_upper=oe_hi,
                             calibration_intercept=intercept, intercept_lower=a_lo, intercept_upper=a_hi,
                             calibration_slope=slope, slope_lower=b_lo, slope_upper=b_hi,
                             brier=brier, scaled_brier=1 - brier / ref if ref > 0 else np.nan))
    return pd.DataFrame(rows)


def calibration_points(d, prob, horizon, n_boot=1000, seed=0, n_groups=10, min_events=10):
    """Risk deciles (pooled to `min_events`): mean predicted vs KM observed risk with bootstrap CI."""
    rng = np.random.default_rng(seed)
    tmp = d.assign(pred=np.asarray(prob, float)); rows = []
    for g in risk_groups(tmp, 'pred', n_groups, min_events):
        o = km_risk(g.duration_days, g.event, horizon)
        vals = []
        for _ in range(n_boot if np.isfinite(o) else 0):
            z = g.iloc[rng.integers(0, len(g), len(g))]
            v = km_risk(z.duration_days, z.event, horizon)
            if np.isfinite(v): vals.append(v)
        lo, hi = np.quantile(vals, [.025, .975]) if len(vals) >= 20 else (np.nan, np.nan)
        rows.append(dict(n=len(g), events=int(g.event.sum()), predicted=g.pred.mean(), observed=o, lower=lo, upper=hi))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- decision curves
def net_benefit(duration, event, prob, horizon, thresholds):
    """Survival decision curve (Vickers et al. 2008): KM risk among those flagged at prob >= pt.

    NB(pt) = P(flag)·r_flag − P(flag)·(1 − r_flag)·pt/(1 − pt); treat-all uses the cohort KM risk.
    """
    t = np.asarray(duration, float); e = np.asarray(event, int); p = np.asarray(prob, float)
    overall = km_risk(t, e, horizon); rows = []
    for pt in np.asarray(thresholds, float):
        odds = pt / (1 - pt)
        flag = p >= pt; frac = flag.mean()
        if frac == 0: nb = 0.0
        else:
            r = km_risk(t[flag], e[flag], horizon)
            if not np.isfinite(r) and e[flag].sum() == flag.sum(): r = 1.0
            nb = frac * r - frac * (1 - r) * odds if np.isfinite(r) else np.nan
        rows.append(dict(threshold=pt, flagged_fraction=frac, net_benefit=nb,
                         treat_all=overall - (1 - overall) * odds, treat_none=0.0))
    return pd.DataFrame(rows)


def net_benefit_bands(d, predict, horizon, thresholds, n_boot=200, seed=0):
    """Percentile 95% band for net benefit, refitting `predict(frame, horizon)` in every draw."""
    rng = np.random.default_rng(seed); draws = []
    for _ in range(n_boot):
        z = d.iloc[rng.integers(0, len(d), len(d))]
        try: draws.append(net_benefit(z.duration_days, z.event, predict(z, horizon), horizon, thresholds).net_benefit.to_numpy())
        except (ValueError, ZeroDivisionError, FloatingPointError): continue
    draws = np.asarray(draws, float)
    if len(draws) < 20: return pd.DataFrame({'threshold': thresholds, 'lower': np.nan, 'upper': np.nan})
    lo, hi = np.nanquantile(draws, [.025, .975], axis=0)
    return pd.DataFrame({'threshold': thresholds, 'lower': lo, 'upper': hi})


def aalen_johansen(duration, event, death_days, horizon):
    """Cumulative incidence with death as a competing event (wraps checklist_augmentation)."""
    import checklist_augmentation as ca
    frame = pd.DataFrame({ca.TIME: duration, ca.EVENT: event, 'death_days': death_days})
    return ca.cumulative_incidence(frame, horizon)


def flag_rule(d, horizon, top_fraction=0.2, death_days=None):
    """Use-case summary for 'flag the top score fraction for confirmatory testing'.

    Ties at the cut are flagged together, so the flagged share can exceed `top_fraction`.
    Sensitivity is IPCW-weighted at the horizon; PPV is KM risk among flagged patients.
    """
    t = d.duration_days.to_numpy(float); e = d.event.to_numpy(int)
    flag = d.risk_score.to_numpy(float) >= np.quantile(d.risk_score, 1 - top_fraction)
    overall = km_risk(t, e, horizon); ppv = km_risk(t[flag], e[flag], horizon)
    rest = km_risk(t[~flag], e[~flag], horizon)
    y, w = ipcw_targets(t, e, horizon)
    cases = (y == 1) & (w > 0)
    sens = float(w[cases & flag].sum() / w[cases].sum()) if w[cases].sum() > 0 else np.nan
    out = dict(horizon_days=horizon, n=len(d), events=int(e.sum()), flagged=int(flag.sum()),
               flagged_fraction=flag.mean(), events_flagged=int(e[flag].sum()), cohort_risk=overall,
               ppv=ppv, unflagged_risk=rest, fold_enrichment=ppv / overall if overall > 0 else np.nan,
               sensitivity=sens, number_needed_to_test=1 / ppv if ppv > 0 else np.nan)
    if death_days is not None:
        dd = np.asarray(death_days, float)
        out['ppv_competing'] = aalen_johansen(t[flag], e[flag], dd[flag], horizon)
        out['cohort_risk_competing'] = aalen_johansen(t, e, dd, horizon)
    return out


# ----------------------------------------------------------------------------- discrimination
def auc_curve(d, n_boot=0, seed=0):
    """AUC(t) on the federated week grid rebuilt on `d`, plus mean AUC with a stratified bootstrap CI."""
    t = d.duration_days.to_numpy(float); e = d.event.to_numpy(int); r = d.risk_score.to_numpy(float)
    grid = fet.auc_horizon_grid(t, e)
    summary, curve = fet.ipcw_metrics(t, e, r, grid)
    lo = hi = np.nan
    if n_boot and grid.size:
        lo, hi = fet._ci(fet.bootstrap_mean_auc(t, e, {'s': r}, grid, n_boot, seed)['s'])
    return dict(n=len(d), events=int(e.sum()), mean_auc=summary['mean_auc'], lower=lo, upper=hi,
                uno_c=summary['uno_c']), curve


def deephit_bundle(run, arm='dynamic'):
    """(stem, bundle) for the dynamic DeepHit family recorded in notebook 04's transfer_run.json.

    DeepHit is not in transfer_scores.csv (notebook 04 scores it for Figure 5a only), so it is
    re-scored here; only `arm`'s full models are kept, as in notebook 04.
    """
    from survival_common.federated_inference import load_bundle, merge_bundles
    stems = [s for s, b in run['bundles'].items() if b.get('model_family') == 'dynamic_deephit']
    if len(stems) != 1: raise ValueError(f'Expected one dynamic_deephit bundle in transfer_run.json, found {stems}')
    paths = run['bundles'][stems[0]]['paths']
    bundle = fet.keep_training_arm(merge_bundles([load_bundle(p) for p in paths], sources=paths), arm)
    return stems[0], bundle


def deephit_landmark_cif(local, bundle, endpoint, landmark, lab_mapping, exclusion='none', arm='dynamic'):
    """Score the full DeepHit model once on one endpoint x landmark frame (notebook 04's exact build).

    Returns (frame, model, cif): `frame` has person_id / risk_score (CIF_total, as notebook 04's C) /
    duration_days / event in landmark-frame order, `cif` the per-week CIF rows aligned with it.
    """
    from survival_common import federated_scoring as fs
    from survival_common.federated_inference import model_identity, predict_cif
    models = [m for m in bundle['models'] if int(m['landmark_days']) == int(landmark)
              and str(m.get('config')) != 'baseline' and model_identity(bundle, m)[2] == arm]
    if len(models) != 1: raise ValueError(f'Expected one {arm} DeepHit full model at day {landmark}, found {len(models)}')
    model = models[0]
    long_df, _ = fet.to_federated_long(local, endpoint, lab_mapping)
    long_df, _ = fs.apply_exclusion(long_df, exclusion)
    wide, _ = fs.build_landmark_frame(long_df, int(landmark), max_followup_days=fs.DEFAULT_MAX_FOLLOWUP_DAYS)
    ids = wide[fs.ID_COL].tolist()
    got, cif = predict_cif(long_df, model, ids=ids, cohort=wide, age_col=fs.AGE_COL)
    if list(got) != ids: raise ValueError('DeepHit predictions are not aligned to landmark patients')
    cif = np.asarray(cif, float)
    frame = pd.DataFrame({'person_id': pd.to_numeric(wide[fs.ID_COL]).astype('Int64').astype('string').to_numpy(),
                          'risk_score': cif[:, -1], 'duration_days': wide[fs.DURATION_COL].to_numpy(float),
                          'event': wide[fs.EVENT_COL].to_numpy(int)})
    return frame, model, cif


def deephit_auc_curve(frame, cif, model, n_boot=0, seed=0):
    """auc_curve for DeepHit: AUC(t) scores CIF(h) at each week of the grid rebuilt on `frame`.

    `frame` and `cif` are row-aligned subsets of deephit_landmark_cif's output, so a cohort
    subset gets its own grid exactly as notebook 04's full cohort does.
    """
    from survival_common.federated_inference import deephit_survival
    t = frame.duration_days.to_numpy(float); e = frame.event.to_numpy(int)
    cif = np.asarray(cif, float)
    if len(cif) != len(frame): raise ValueError('DeepHit CIF rows are not aligned to the frame')
    grid = fet.auc_horizon_grid(t, e)
    cif_h = (1.0 - deephit_survival(cif, model, grid * fet.DEFAULT_AUC_TIME_UNIT_DAYS).to_numpy(float)
             if grid.size else np.zeros((len(t), 0)))
    summary, curve = fet.ipcw_metrics(t, e, frame.risk_score.to_numpy(float), grid, auc_score=cif_h)
    lo = hi = np.nan
    if n_boot and grid.size:
        lo, hi = fet._ci(fet.bootstrap_mean_auc(t, e, {'s': cif_h}, grid, n_boot, seed)['s'])
    return dict(n=len(frame), events=int(e.sum()), mean_auc=summary['mean_auc'], lower=lo, upper=hi,
                uno_c=summary['uno_c']), curve


def write_figure_manifest(directory, files, **metadata):
    """figure_manifest.json for a manuscript supplement renderer: md5 of each aggregate file, written last.

    The R renderer (figures/reviewer_supplements.R) refuses files whose checksum no longer matches.
    """
    import hashlib, json
    directory = Path(directory)
    def md5(path):
        digest = hashlib.md5()
        with Path(path).open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''): digest.update(block)
        return digest.hexdigest()
    missing = [f for f in files if not (directory / f).is_file()]
    if missing: raise FileNotFoundError(f'Missing aggregate files in {directory}: {missing}')
    manifest = {'schema_version': 1, 'status': 'complete', **metadata,
                'files': [{'name': f, 'md5': md5(directory / f)} for f in files]}
    temporary = directory / 'figure_manifest.json.tmp'
    temporary.write_text(json.dumps(manifest, indent=2, default=str))
    temporary.replace(directory / 'figure_manifest.json')
    return manifest


# ----------------------------------------------------------------------------- lead time
def score_at_times(long_df, bundle, model, times, max_followup_days=None):
    """Score every at-risk patient at each time since ADT with one frozen model.

    Features use measurements strictly before each time (no lookback bound), exactly as the
    landmark frame does; duration and event are measured from that time. Applying the day-180
    model at later times is exploratory: the model was trained at day 180 only.
    """
    from survival_common import federated_scoring as fs
    from survival_common.federated_inference import predict_risk
    kw = {} if max_followup_days is None else {'max_followup_days': max_followup_days}
    frames = []
    for tau in times:
        wide, _ = fs.build_landmark_frame(long_df, int(tau), **kw)
        if wide.empty: continue
        risk = predict_risk(wide, bundle, model, age_col=fs.AGE_COL)
        frames.append(pd.DataFrame({'person_id': pd.to_numeric(wide[fs.ID_COL]).astype('Int64').astype('string'),
                                    'time_days': int(tau), 'risk_score': risk,
                                    'percentile': pd.Series(risk).rank(pct=True).to_numpy(),
                                    'duration_days': wide[fs.DURATION_COL].to_numpy(float),
                                    'event': wide[fs.EVENT_COL].to_numpy(int)}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def pre_diagnosis_trajectory(scored, bin_months=6, max_months=60, control_months=24, min_patients=10):
    """Median score percentile of future cases by months before diagnosis, against event-free patients.

    Each case contributes its latest score per bin. Controls are patients scored at the same
    time who stay event-free and under follow-up for at least `control_months`.
    """
    d = scored.copy()
    d['months_before'] = d.duration_days / DAYS_PER_MONTH
    cases = d[d.event.eq(1) & d.months_before.le(max_months)].copy()
    cases['bin'] = (np.floor(cases.months_before / bin_months) * bin_months).astype(int)
    cases = cases.sort_values('time_days').drop_duplicates(['person_id', 'bin'], keep='last')
    controls = d[d.event.eq(0) & d.months_before.ge(control_months)]
    rows = []
    for b, g in cases.groupby('bin'):
        rows.append(dict(group='future cases', months_before_lo=b, months_before_hi=b + bin_months,
                         n=g.person_id.nunique(), median=g.percentile.median() if len(g) >= min_patients else np.nan,
                         q25=g.percentile.quantile(.25) if len(g) >= min_patients else np.nan,
                         q75=g.percentile.quantile(.75) if len(g) >= min_patients else np.nan,
                         top_quintile=(g.percentile > .8).mean() if len(g) >= min_patients else np.nan))
    for tau, g in controls.groupby('time_days'):
        rows.append(dict(group='event-free controls', time_days=tau, n=len(g), median=g.percentile.median(),
                         q25=g.percentile.quantile(.25), q75=g.percentile.quantile(.75),
                         top_quintile=(g.percentile > .8).mean()))
    return pd.DataFrame(rows)


def shap_frame(wide, bundle, model):
    """XGBoost SHAP contributions on the margin scale; columns = covariates + 'bias' (rows sum to the margin)."""
    import xgboost as xgb
    from survival_common import federated_scoring as fs
    from survival_common.federated_inference import build_design_matrix, load_model
    design = build_design_matrix(wide, model, age_col=fs.AGE_COL)
    names = list(model.get('feature_names') or design.columns)
    kwargs = {'pred_contribs': True}
    if model.get('n_trees_used'): kwargs['iteration_range'] = (0, int(model['n_trees_used']))
    contrib = load_model(bundle, model).predict(xgb.DMatrix(design.to_numpy(float), feature_names=names), **kwargs)
    out = pd.DataFrame(contrib, columns=names + ['bias'])
    out.insert(0, 'person_id', pd.to_numeric(wide[fs.ID_COL]).astype('Int64').astype('string').to_numpy())
    return out, design.assign(person_id=out.person_id.to_numpy())


def shap_summary(shap, groups, top=15):
    """Mean |SHAP| per feature within each group (groups: person_id -> label), top features overall."""
    features = [c for c in shap if c not in ('person_id', 'bias')]
    d = shap.merge(groups.rename('group'), left_on='person_id', right_index=True, how='inner')
    order = d[features].abs().mean().sort_values(ascending=False).index[:top]
    long = d.groupby('group')[list(order)].apply(lambda g: g.abs().mean()).T
    signed = d.groupby('group')[list(order)].mean().T.add_suffix(' (signed)')
    return long.join(signed).reset_index(names='feature'), list(order)


FEATURE_FAMILIES = (('PSA', ('prostate_specific', 'psa')), ('Alkaline phosphatase', ('alkaline_phosphatase',)),
                    ('LDH', ('lactate_dehydrogenase', 'ldh')))


def feature_family(name):
    """PSA / Alkaline phosphatase / LDH / Age / Other for a model feature name (prefix match, case-insensitive)."""
    n = str(name).lower()
    if n == 'age': return 'Age'
    for family, prefixes in FEATURE_FAMILIES:
        if n.startswith(prefixes): return family
    return 'Other'


def shap_family_sums(shap):
    """Per patient: SHAP summed within each feature family (margin scale), plus the total without bias."""
    features = [c for c in shap if c not in ('person_id', 'bias')]
    fam = pd.Series({f: feature_family(f) for f in features})
    out = shap[features].T.groupby(fam).sum().T
    out['Total'] = shap[features].sum(axis=1)
    out.index = shap.person_id.to_numpy()
    return out


# ----------------------------------------------------------------------------- labs
def lab_values(local, lab='PSA'):
    """One row per measurement: person_id, LAB_DATE, LAB_VALUE (non-negative, numeric)."""
    from reviewer_sources import ids
    from reviewer_extended import date
    x = ids(local)
    x = x[x.LAB_NAME.astype('string').str.upper().eq(lab.upper())][['person_id', 'LAB_DATE', 'LAB_VALUE']].copy()
    x['LAB_DATE'] = date(x.LAB_DATE); x['LAB_VALUE'] = pd.to_numeric(x.LAB_VALUE, errors='coerce')
    return x[x.LAB_DATE.notna() & x.LAB_VALUE.ge(0)].drop_duplicates()


def value_near(labs, ref, before_days=180, after_days=0):
    """Last value in [ref - before_days, ref + after_days] per patient; `ref` is a person_id -> date Series."""
    d = labs.merge(ref.rename('ref_date'), left_on='person_id', right_index=True, how='inner')
    delta = (d.LAB_DATE - d.ref_date).dt.days
    d = d[delta.between(-before_days, after_days)]
    return d.sort_values('LAB_DATE').groupby('person_id').LAB_VALUE.last()


def lab_trajectory(labs, ref, groups, lo_days, hi_days, bin_days=90, min_patients=10, log=True):
    """Median/IQR across patients per time bin relative to `ref`, by `groups` (person_id -> label).

    Values are averaged within patient and bin first (as adt_intent_trajectories does), on the
    log10 scale when `log`.
    """
    d = labs.merge(ref.rename('ref_date'), left_on='person_id', right_index=True, how='inner')
    d['days'] = (d.LAB_DATE - d.ref_date).dt.days
    d = d[d.days.between(lo_days, hi_days - 1)].merge(groups.rename('group'), left_on='person_id', right_index=True)
    d['value'] = np.log10(d.LAB_VALUE.clip(lower=0.01)) if log else d.LAB_VALUE
    d['bin'] = (d.days // bin_days) * bin_days
    per = d.groupby(['group', 'bin', 'person_id']).value.mean().reset_index()
    out = per.groupby(['group', 'bin']).value.agg(median='median', q25=lambda v: v.quantile(.25),
                                                   q75=lambda v: v.quantile(.75), n_patients='size').reset_index()
    out['bin_mid_days'] = out.bin + bin_days / 2
    return out[out.n_patients >= min_patients]


NADIR_CUTS = (0.2, 4.0)   # ng/mL; SWOG 9346 nadir groups (≤0.2, >0.2–4, >4)


def psa_response(labs, anchor, baseline_days=180, window=(1, 365)):
    """Per patient: PSA response to ADT within `window` days of the anchor.

    baseline = last value in [anchor − baseline_days, anchor]; nadir = lowest value in the window
    (needs ≥1 post-ADT value); decline = 1 − nadir/baseline (NaN without a positive baseline).
    """
    d = labs.merge(anchor.rename('ref_date'), left_on='person_id', right_index=True, how='inner')
    d['days'] = (d.LAB_DATE - d.ref_date).dt.days
    base = d[d.days.between(-baseline_days, 0)].sort_values('days').groupby('person_id').LAB_VALUE.last()
    post = d[d.days.between(*window)]
    if post.empty:
        return pd.DataFrame(columns=['baseline', 'nadir', 'days_to_nadir', 'n_post', 'decline', 'nadir_group'])
    idx = post.sort_values(['LAB_VALUE', 'days']).groupby('person_id').head(1).set_index('person_id')
    out = pd.DataFrame({'nadir': idx.LAB_VALUE, 'days_to_nadir': idx.days,
                        'n_post': post.groupby('person_id').size()}).join(base.rename('baseline'))
    out['decline'] = np.where(out.baseline > 0, 1 - out.nadir / out.baseline, np.nan)
    lo, hi = NADIR_CUTS
    out['nadir_group'] = pd.cut(out.nadir, [-np.inf, lo, hi, np.inf], labels=[f'≤{lo}', f'>{lo}–{hi:g}', f'>{hi:g}'])
    return out


def lab_kinetics(labs, ref, lookback_days=365, min_values=3, min_span_days=60, floor=0.01):
    """Per patient: within-patient kinetics in [ref − lookback_days, ref].

    Least-squares slope of log2(value) on months gives the doubling time (months; only when the
    slope is positive) and a linear slope gives velocity (units/year). `direction` is 'rising'
    when the log2 slope's 95% CI excludes 0 upward, 'falling' when downward, else 'flat'.
    """
    d = labs.merge(ref.rename('ref_date'), left_on='person_id', right_index=True, how='inner')
    d['days'] = (d.LAB_DATE - d.ref_date).dt.days
    d = d[d.days.between(-lookback_days, 0)]
    rows = []
    for pid, g in d.groupby('person_id'):
        g = g.groupby('days', as_index=False).LAB_VALUE.mean()
        if len(g) < min_values or g.days.max() - g.days.min() < min_span_days: continue
        months = g.days.to_numpy(float) / DAYS_PER_MONTH; v = g.LAB_VALUE.to_numpy(float)
        res = stats.linregress(months, np.log2(np.clip(v, floor, None)))
        vel = stats.linregress(months / 12, v).slope
        half = 1.96 * res.stderr if np.isfinite(res.stderr) else np.inf
        direction = 'rising' if res.slope - half > 0 else 'falling' if res.slope + half < 0 else 'flat'
        rows.append(dict(person_id=pid, n_values=len(g), span_days=int(g.days.max() - g.days.min()),
                         last_value=float(v[-1]), log2_slope_per_month=res.slope,
                         doubling_months=1 / res.slope if res.slope > 0 else np.nan,
                         velocity_per_year=vel, direction=direction))
    return pd.DataFrame(rows).set_index('person_id') if rows else pd.DataFrame()


def psa_history_group(labs, dx_date, event_date, high=4.0, fall_fraction=0.1, gap_days=180):
    """NEPC PSA-history group: peak PSA from initial diagnosis to `gap_days` before the event,
    against the last PSA in the `gap_days` before it.

    'low throughout' (peak < high), 'fell from high' (peak ≥ high and pre-event ≤ fall_fraction × peak),
    'high at event' (otherwise), 'no PSA' (no peak or no pre-event value).
    """
    ids_ = event_date.dropna().index
    d = labs[labs.person_id.isin(ids_)].copy()
    d = d.join(pd.DataFrame({'dx': dx_date.reindex(ids_), 'ev': event_date.reindex(ids_)}), on='person_id')
    to_ev = (d.LAB_DATE - d.ev).dt.days
    early = d[(d.dx.isna() | (d.LAB_DATE >= d.dx - np.timedelta64(90, 'D'))) & (to_ev < -gap_days)]
    peak = early.groupby('person_id').LAB_VALUE.max()
    near = d[to_ev.between(-gap_days, 0)].sort_values('LAB_DATE').groupby('person_id').LAB_VALUE.last()
    out = pd.DataFrame(index=ids_).join(peak.rename('peak')).join(near.rename('pre_event'))
    out['group'] = np.select(
        [out.peak.isna() | out.pre_event.isna(), out.peak < high, out.pre_event <= fall_fraction * out.peak],
        ['no PSA', 'low throughout', 'fell from high'], 'high at event')
    return out


def cox_table(d, covariates):
    """Cox HRs (95% CI, p) for `covariates`; one row per term, plus n and events."""
    z = d[['duration_days', 'event', *covariates]].dropna()
    try:
        s = CoxPHFitter().fit(z, 'duration_days', 'event').summary
    except Exception as exc:
        return pd.DataFrame([dict(term='not estimable', note=f'{type(exc).__name__}: {exc}', n=len(z), events=int(z.event.sum()))])
    return pd.DataFrame([dict(term=c, hr=s.loc[c, 'exp(coef)'], lower=s.loc[c, 'exp(coef) lower 95%'],
                              upper=s.loc[c, 'exp(coef) upper 95%'], p=s.loc[c, 'p'], n=len(z), events=int(z.event.sum()))
                         for c in covariates])


# ----------------------------------------------------------------------------- Fisher
def enrichment_test(aggressive_pos, aggressive_neg, conventional_pos, conventional_neg):
    """2x2 aggressive vs conventional by platinum: conditional MLE OR (as R fisher.test) and both P values."""
    table = np.array([[aggressive_pos, aggressive_neg], [conventional_pos, conventional_neg]])
    res = odds_ratio(table, kind='conditional'); ci = res.confidence_interval(0.95)
    return dict(aggressive_platinum=int(aggressive_pos), aggressive_no_platinum=int(aggressive_neg),
                conventional_platinum=int(conventional_pos), conventional_no_platinum=int(conventional_neg),
                odds_ratio=float(res.statistic), or_lower=float(ci.low), or_upper=float(ci.high),
                p_two_sided=float(stats.fisher_exact(table, 'two-sided').pvalue),
                p_one_sided_greater=float(stats.fisher_exact(table, 'greater').pvalue))


# ----------------------------------------------------------------------------- quintiles
def score_quantile(x, k=5):
    """Q1..Qk as R federated_transfer_score_quantile: tied scores stay together; collapsed breaks -> NA."""
    x = pd.Series(x, dtype=float); out = pd.Series(pd.NA, index=x.index, dtype='string')
    ok = np.isfinite(x)
    if ok.sum() < k: return out
    breaks = np.unique(np.quantile(x[ok], np.linspace(0, 1, k + 1)))
    if len(breaks) != k + 1: return out
    out[ok] = 'Q' + (pd.cut(x[ok], breaks, include_lowest=True, labels=False) + 1).astype(int).astype(str)
    return out


def event_probability(d, group_col, horizon):
    """1 − KM at `horizon` with the KM 95% CI, per group (NaN when follow-up stops short)."""
    rows = []
    for g, z in d.dropna(subset=[group_col]).groupby(group_col, observed=True):
        est = lo = hi = np.nan
        if len(z) and z.duration_days.max() >= horizon:
            km = KaplanMeierFitter().fit(z.duration_days, z.event)
            ci = km.confidence_interval_survival_function_
            pos = ci.index.searchsorted(horizon, side='right') - 1
            est = 1 - float(km.predict(horizon)); lo, hi = 1 - float(ci.iloc[pos, 1]), 1 - float(ci.iloc[pos, 0])
        rows.append(dict(group=g, n=len(z), events=int(z.event.sum()), probability=est, lower=lo, upper=hi))
    return pd.DataFrame(rows)


def quintile_cox(d, group_col='quintile', k=5):
    """HR for Q2..Qk vs Q1 and a Cox trend test on the ordinal quintile."""
    z = d.dropna(subset=[group_col]).copy()
    z['ordinal'] = z[group_col].str[1:].astype(int)
    rows = []
    try:
        dummies = pd.get_dummies(z.ordinal, prefix='Q', dtype=float).drop(columns='Q_1', errors='ignore')
        fit = CoxPHFitter().fit(pd.concat([z[['duration_days', 'event']].reset_index(drop=True),
                                           dummies.reset_index(drop=True)], axis=1), 'duration_days', 'event')
        s = fit.summary
        for c in dummies:
            rows.append(dict(group=c.replace('_', ''), hr=s.loc[c, 'exp(coef)'], lower=s.loc[c, 'exp(coef) lower 95%'],
                             upper=s.loc[c, 'exp(coef) upper 95%'], p=s.loc[c, 'p']))
        trend = CoxPHFitter().fit(z[['duration_days', 'event', 'ordinal']], 'duration_days', 'event').summary.loc['ordinal']
        rows.append(dict(group='trend (per quintile)', hr=trend['exp(coef)'], lower=trend['exp(coef) lower 95%'],
                         upper=trend['exp(coef) upper 95%'], p=trend['p']))
    except Exception as exc:
        rows.append(dict(group='not estimable', note=f'{type(exc).__name__}: {exc}'))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- AVPC criteria
def criterion_patterns(labels):
    """Exact C1–C7 combinations among AVPC cases (an UpSet table)."""
    cols = [f'c{i}_met' for i in range(1, 8)]
    d = labels[labels.is_avpc.fillna(False).astype(bool)]
    flags = d[cols].fillna(False).astype(bool)
    pattern = flags.apply(lambda r: '+'.join(f'C{i}' for i in range(1, 8) if r[f'c{i}_met']) or 'none', axis=1)
    out = pattern.value_counts().rename_axis('pattern').reset_index(name='cases')
    out['n_criteria'] = out.pattern.map(lambda p: 0 if p == 'none' else p.count('+') + 1)
    return out


def criterion_dates(labels, criterion):
    """(dates, undated_ids) for one criterion: first dated met date per patient, and met-but-undated patients.

    Undated positives are excluded from that criterion's endpoint, never counted as event-free.
    """
    from reviewer_sources import ids
    from reviewer_extended import date
    i = int(str(criterion).lower().lstrip('c'))
    x = ids(labels)
    met = x[f'c{i}_met'].fillna(False).astype(bool)
    when = date(x[f'c{i}_date'])
    dated = x[met & when.notna()].assign(event_date=when[met & when.notna()])
    dates = dated.groupby('person_id', as_index=False).event_date.min()
    undated = set(x.loc[met, 'person_id']) - set(dates.person_id)
    return dates, undated
