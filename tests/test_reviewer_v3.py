import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'COMPASS' / 'federated_models'))
import reviewer_v3 as v3


def synthetic(n=600, seed=0, censor=True):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t_event = rng.exponential(1500 * np.exp(-0.8 * x))
    t_cens = rng.uniform(400, 4000, n) if censor else np.full(n, np.inf)
    t = np.minimum(t_event, t_cens)
    return pd.DataFrame({'person_id': [str(i) for i in range(n)], 'risk_score': x,
                         'duration_days': np.maximum(t, 1.0), 'event': (t_event <= t_cens).astype(int)})


def test_net_benefit_matches_hand_calculation_without_censoring():
    d = pd.DataFrame({'duration_days': [10, 20, 30, 400, 500, 600, 700, 800.],
                      'event': [1, 1, 1, 0, 0, 0, 0, 0]})
    prob = np.array([.9, .8, .1, .7, .1, .1, .1, .1])
    nb = v3.net_benefit(d.duration_days, d.event, prob, 365, [0.2])
    row = nb.iloc[0]
    prevalence, odds = 3 / 8, .2 / .8
    assert row.treat_all == pytest.approx(prevalence - (1 - prevalence) * odds)
    # Flagged: 3 patients, 2 events -> TP 2/8, FP 1/8.
    assert row.flagged_fraction == pytest.approx(3 / 8)
    assert row.net_benefit == pytest.approx(2 / 8 - 1 / 8 * odds)
    assert v3.net_benefit(d.duration_days, d.event, prob, 365, [0.95]).net_benefit.iloc[0] == 0


def test_logistic_calibration_recovers_perfect_model():
    rng = np.random.default_rng(0)
    n = 4000
    p = rng.uniform(.05, .6, n)
    event_by_h = rng.uniform(size=n) < p
    # Events before the horizon, everyone else followed well past it: no censoring before 365.
    t = np.where(event_by_h, rng.uniform(1, 364, n), rng.uniform(400, 900, n))
    intercept, slope = v3.logistic_calibration(p, t, event_by_h.astype(int), 365)
    assert abs(intercept) < .1 and abs(slope - 1) < .15
    a2, s2 = v3.logistic_calibration(np.clip(p * .5, 1e-3, 1), t, event_by_h.astype(int), 365)
    assert a2 > .4   # underpredicted risk -> positive calibration intercept


def test_recalibrated_risk_and_summary():
    d = synthetic()
    p = v3.recalibrated_risk(d, 730, 'baseline')
    assert np.all((p > 0) & (p < 1))
    # Baseline update makes mean predicted ~ KM observed.
    from reviewer_questions import km_risk
    assert p.mean() == pytest.approx(km_risk(d.duration_days, d.event, 730), rel=.15)
    versions = {'baseline': lambda z, h: v3.recalibrated_risk(z, h, 'baseline'),
                'slope': lambda z, h: v3.recalibrated_risk(z, h, 'slope')}
    s = v3.calibration_summary(d, versions, (365, 730), n_boot=30)
    assert set(s.version) == {'baseline', 'slope'} and len(s) == 4
    assert s.loc[s.version.eq('slope'), 'calibration_slope'].between(.6, 1.6).all()
    pts = v3.calibration_points(d, p, 730, n_boot=30)
    assert (pts.events >= 10).all() and pts.n.sum() == len(d)


def test_flag_rule_enrichment():
    d = synthetic(seed=2)
    out = v3.flag_rule(d, 730, .2)
    assert out['flagged_fraction'] == pytest.approx(.2, abs=.01)
    assert out['fold_enrichment'] > 1 and out['ppv'] > out['unflagged_risk']
    assert out['number_needed_to_test'] == pytest.approx(1 / out['ppv'])
    assert 0 < out['sensitivity'] < 1


def test_score_quantile_matches_r_tie_contract():
    q = v3.score_quantile(np.arange(10.), 5)
    assert q.tolist() == ['Q1', 'Q1', 'Q2', 'Q2', 'Q3', 'Q3', 'Q4', 'Q4', 'Q5', 'Q5']
    assert v3.score_quantile(np.r_[np.zeros(8), 1, 2], 5).isna().all()   # ties collapse breaks


def test_quintile_cox_and_event_probability():
    d = synthetic(seed=3)
    d['quintile'] = v3.score_quantile(d.risk_score, 5)
    cox = v3.quintile_cox(d)
    assert cox.group.tolist()[-1] == 'trend (per quintile)'
    assert cox.set_index('group').loc['Q5', 'hr'] > cox.set_index('group').loc['Q2', 'hr']
    prob = v3.event_probability(d, 'quintile', 1095)
    assert prob.probability.is_monotonic_increasing


def test_enrichment_test_two_sided_vs_one_sided():
    r = v3.enrichment_test(20, 30, 50, 900)
    assert r['odds_ratio'] > 1 and r['or_lower'] > 1
    assert r['p_one_sided_greater'] <= r['p_two_sided'] <= 2 * r['p_one_sided_greater'] + 1e-12


def test_criterion_patterns_and_dates():
    labels = pd.DataFrame({'DFCI_MRN': [1, 2, 3, 4], 'is_avpc': [True, True, True, False],
                           **{f'c{i}_met': [False] * 4 for i in range(1, 8)},
                           **{f'c{i}_date': [None] * 4 for i in range(1, 8)}})
    labels.loc[0, ['c1_met', 'c7_met']] = True; labels.loc[1, 'c7_met'] = True; labels.loc[2, 'c1_met'] = True
    labels.loc[0, 'c1_date'] = '2020-01-01'
    pat = v3.criterion_patterns(labels).set_index('pattern')
    assert pat.loc['C1+C7', 'cases'] == 1 and pat.loc['C7', 'n_criteria'] == 1
    dates, undated = v3.criterion_dates(labels, 'C1')
    assert dates.person_id.tolist() == ['1'] and undated == {'3'}


def test_lab_helpers():
    labs = pd.DataFrame({'person_id': ['1', '1', '1', '2'],
                         'LAB_DATE': pd.to_datetime(['2020-01-01', '2020-03-01', '2020-08-01', '2020-02-01']),
                         'LAB_VALUE': [10., 20., 5., 1.]})
    ref = pd.Series(pd.to_datetime(['2020-04-01', '2020-04-01']), index=['1', '2'])
    near = v3.value_near(labs, ref, before_days=180)
    assert near.to_dict() == {'1': 20., '2': 1.}
    traj = v3.lab_trajectory(labs, ref, pd.Series(['a', 'a'], index=['1', '2']), -365, 365, bin_days=90, min_patients=1)
    assert set(traj.group) == {'a'} and traj.n_patients.max() == 2


def test_pre_diagnosis_trajectory_bins_cases():
    scored = pd.DataFrame({'person_id': ['1', '1', '2', '3', '4'], 'time_days': [180, 365, 180, 180, 180],
                           'percentile': [.5, .9, .95, .2, .4], 'duration_days': [400, 215, 100, 1000, 900],
                           'event': [1, 1, 1, 0, 0]})
    out = v3.pre_diagnosis_trajectory(scored, bin_months=6, min_patients=1)
    cases = out[out.group.eq('future cases')].set_index('months_before_lo')
    assert cases.loc[0, 'n'] == 1 and cases.loc[6, 'n'] == 1 and cases.loc[12, 'n'] == 1
    controls = out[out.group.eq('event-free controls')]
    assert controls.n.sum() == 2


def test_psa_response_nadir_and_groups():
    t0 = pd.Timestamp('2020-01-01')
    labs = pd.DataFrame({'person_id': ['1', '1', '1', '1', '2', '2', '3'],
                         'LAB_DATE': t0 + pd.to_timedelta([-10, 60, 200, 400, 0, 90, -5], unit='D'),
                         'LAB_VALUE': [20., 0.1, 0.5, 0.01, 10., 6., 3.]})
    anchor = pd.Series(t0, index=['1', '2', '3'])
    r = v3.psa_response(labs, anchor)
    assert set(r.index) == {'1', '2'}                      # 3 has no post-ADT value; day-400 value ignored
    assert r.loc['1', 'nadir'] == 0.1 and r.loc['1', 'days_to_nadir'] == 60
    assert r.loc['1', 'decline'] == pytest.approx(0.995) and str(r.loc['1', 'nadir_group']) == '≤0.2'
    assert str(r.loc['2', 'nadir_group']) == '>4' and r.loc['2', 'decline'] == pytest.approx(0.4)


def test_lab_kinetics_doubling_time():
    ref = pd.Series(pd.Timestamp('2021-01-01'), index=['1', '2', '3'])
    days = np.array([-360, -240, -120, 0])
    months = days / v3.DAYS_PER_MONTH
    rows = [('1', d, 2 ** (m / 3)) for d, m in zip(days, months)]          # doubles every 3 months
    rows += [('2', d, 5.0) for d in days]                                   # flat
    rows += [('3', d, 1.0) for d in (-10, 0)]                               # too few values
    labs = pd.DataFrame(rows, columns=['person_id', 'days', 'LAB_VALUE'])
    labs['LAB_DATE'] = pd.Timestamp('2021-01-01') + pd.to_timedelta(labs.days, 'D')
    k = v3.lab_kinetics(labs.drop(columns='days'), ref)
    assert set(k.index) == {'1', '2'}
    assert k.loc['1', 'doubling_months'] == pytest.approx(3, rel=1e-6) and k.loc['1', 'direction'] == 'rising'
    assert np.isnan(k.loc['2', 'doubling_months']) and k.loc['2', 'direction'] == 'flat'


def test_psa_history_groups():
    ev = pd.Series(pd.Timestamp('2022-01-01'), index=['a', 'b', 'c', 'd'])
    dx = pd.Series(pd.Timestamp('2015-01-01'), index=['a', 'b', 'c', 'd'])
    def row(p, date, v): return dict(person_id=p, LAB_DATE=pd.Timestamp(date), LAB_VALUE=v)
    labs = pd.DataFrame([row('a', '2016-01-01', 2.), row('a', '2021-12-01', 1.),       # low throughout
                         row('b', '2016-01-01', 50.), row('b', '2021-12-01', 1.),      # fell from high
                         row('c', '2016-01-01', 50.), row('c', '2021-12-01', 40.),     # high at event
                         row('d', '2016-01-01', 50.)])                                 # no pre-event value
    g = v3.psa_history_group(labs, dx, ev).group.to_dict()
    assert g == {'a': 'low throughout', 'b': 'fell from high', 'c': 'high at event', 'd': 'no PSA'}


def test_shap_family_sums():
    assert v3.feature_family('Prostate_specific_Ag__Mass_volume__in_Serum_or_Plasma__delta') == 'PSA'
    assert v3.feature_family('Alkaline_phosphatase__Enzymatic_activity_volume__in_Serum_or_Plasma__max') == 'Alkaline phosphatase'
    assert v3.feature_family('age') == 'Age' and v3.feature_family('Body_weight__delta') == 'Other'
    shap = pd.DataFrame({'person_id': ['1', '2'], 'Prostate_specific_Ag__last': [.5, -.2], 'Prostate_specific_Ag__delta': [.1, .1],
                         'Alkaline_phosphatase__max': [0., .4], 'age': [.05, 0.], 'bias': [-3., -3.]})
    f = v3.shap_family_sums(shap)
    assert f.loc['1', 'PSA'] == pytest.approx(.6) and f.loc['2', 'Alkaline phosphatase'] == pytest.approx(.4)
    assert f.loc['2', 'Total'] == pytest.approx(.3)


# ----------------------------------------------------------------------------- DeepHit metastatic subsets
def _deephit_fixture(n=80):
    """A random-weight dynamic DeepHit bundle (plus landmark age baseline) on the transfer test frame."""
    sys.path.insert(0, str(ROOT / 'tests'))
    import test_federated_endpoint_transfer as tf
    from survival_common import federated_scoring as fs
    rng = np.random.default_rng(3)

    def weights(input_dim):
        shapes = {'gru.weight_ih_l0': (6, input_dim), 'gru.weight_hh_l0': (6, 2), 'gru.bias_ih_l0': (6,),
                  'gru.bias_hh_l0': (6,), 'head.1.weight': (2, 2), 'head.1.bias': (2,),
                  'head.4.weight': (301, 2), 'head.4.bias': (301,)}
        return {k: {'shape': list(s), 'values': rng.normal(0, 1, s).astype(np.float32).ravel().tolist()}
                for k, s in shapes.items()}

    def entry(config, arm):
        age = config == 'baseline'
        return {'landmark_days': 0, 'config': config, 'training_arm': arm,
                'architecture': {'input_dim': 1 if age else 4, 'hidden_dim': 2, 'dropout': 0.0,
                                 'n_events': 1, 'max_pred_window': 300},
                'preprocessing': ({'input_kind': 'age', 'covariate_cols': ['age'], 'centers': {'age': 65.0},
                                   'scales': {'age': 10.0}, 'source_cols': {'age': fs.AGE_COL}, 'time_unit_days': 7}
                                  if age else
                                  {'input_kind': 'labs', 'lab_names': [tf.HGB_OMOP], 'clip_lo': [None], 'clip_hi': [None],
                                   'mean': [12.0], 'std': [2.0], 'max_observed_time': 8, 'time_unit_days': 7,
                                   'include_age': True, 'age_mean': 65.0, 'age_std': 10.0,
                                   'age_source_col': fs.AGE_COL}),
                'state_dict': weights(1 if age else 4)}

    bundle = {'format': 'caia-federated-model-bundle', 'format_version': 3, 'model_family': 'dynamic_deephit',
              'analysis_label': 'adt', 'models': [entry('both', 'landmark'), entry('both', 'dynamic'),
                                                  entry('baseline', 'landmark')]}
    return tf, tf._local(n=n), bundle


def test_deephit_subset_auc_matches_notebook_04_scoring():
    from survival_common import federated_endpoint_transfer as fet
    tf, local, bundle = _deephit_fixture()
    dynamic = fet.keep_training_arm(bundle, 'dynamic')
    frame, model, cif = v3.deephit_landmark_cif(local, dynamic, 'nepc', 0, tf.MAPPING)
    assert model['training_arm'] == 'dynamic' and len(frame) == len(cif) and frame.risk_score.nunique() > 1
    full, curve = v3.deephit_auc_curve(frame, cif, model)
    ref = fet.evaluate_transfer(local, {'dh': dynamic}, endpoints=('nepc',), lab_mapping=tf.MAPPING,
                                horizons_days=(1000,), n_bootstrap=0, verbose=False)['metrics']
    ref = ref[ref.config.eq('both')].iloc[0]
    assert np.isfinite(full['mean_auc']) and full['mean_auc'] == pytest.approx(ref.mean_auc)
    assert full['uno_c'] == pytest.approx(ref.uno_c) and full['events'] == ref.n_events and len(curve)
    # A patient subset gets its own grid: identical to notebook 04 run on that subset alone.
    keep = frame.person_id.astype(int).lt(1000 + 60).to_numpy()
    sub, _ = v3.deephit_auc_curve(frame[keep], cif[keep], model)
    ref_sub = fet.evaluate_transfer(local[local.DFCI_MRN.lt(1060)], {'dh': dynamic}, endpoints=('nepc',),
                                    lab_mapping=tf.MAPPING, horizons_days=(1000,), n_bootstrap=0,
                                    verbose=False)['metrics']
    assert sub['mean_auc'] == pytest.approx(ref_sub[ref_sub.config.eq('both')].mean_auc.iloc[0], nan_ok=True)
    with pytest.raises(ValueError, match='aligned'):
        v3.deephit_auc_curve(frame, cif[:-1], model)
    with pytest.raises(ValueError, match='Expected one'):
        v3.deephit_landmark_cif(local, dynamic, 'nepc', 180, tf.MAPPING)


def test_write_figure_manifest_checksums(tmp_path):
    import hashlib, json
    pd.DataFrame({'a': [1, 2]}).to_csv(tmp_path / 'x.csv', index=False)
    m = v3.write_figure_manifest(tmp_path, ['x.csv'], figure='S7', n_bootstrap=10)
    saved = json.loads((tmp_path / 'figure_manifest.json').read_text())
    assert saved == m and saved['status'] == 'complete' and saved['figure'] == 'S7'
    assert saved['files'][0]['md5'] == hashlib.md5((tmp_path / 'x.csv').read_bytes()).hexdigest()
    with pytest.raises(FileNotFoundError):
        v3.write_figure_manifest(tmp_path, ['missing.csv'])
