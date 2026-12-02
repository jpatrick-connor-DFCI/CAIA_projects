"""Step 2, v2: NE-positive / AR-axis-negative calls for prostate OncoPanel specimens, per report part then any part.

No raw data is read. The OncoPanel specimens and their pathology-report matching are v1's: only the base / match
columns of v1's ``results/oncopanel_prostate_specimen_ihc.csv`` are kept (user-approved 2026-12-01), so the population
and ``path_matched`` are identical to v1. The calls come
from the v2 long table (``extract_prostate_ihc_v2``) and follow the rules the user approved on 2026-12-01:

* **Unit.** Each part (ACCESSION, PART) of a matched report is called on its own. A specimen is positive if any part is.
* **NE positive (part).** Any lesional positive mention of synaptophysin, chromogranin, INSM1, CD56, ASCL1, NEUROD1, DLL3
  or the NE group term (a positive and a negative mention in the same part count as positive), **or** NE histology
  (small cell / neuroendocrine carcinoma) on that part.
* **AR-axis negative (part).** Per AR-axis marker (AR, PSA, NKX3.1, PSAP, PSMA, prostein, HOXB13, prostate group term):
  positive = a strong (not weak / focal) positive mention and no negative one; negative = a negative mention and no
  strong positive one; both = discordant (neither); weak / focal positive only = neutral. The part is AR-axis negative
  when some marker is negative and none is positive, so weak or focal staining does not block it.
* **NE+/AR- (part).** NE positive and AR-axis negative in the same part.

Outputs (``v2/results``), same file names as v1:
  oncopanel_prostate_specimen_ihc.csv  v1 base columns, v2 flags (``*_v2``), pooled per-marker calls
  oncopanel_prostate_ihc_long.csv      v2 stain / histology rows on the matched reports (with parse_rule, weak_focal)
  oncopanel_prostate_part_ihc.csv      one row per matched part with its part-level flags (audit)

Run: ``python -m COMPASS.prostate_ihc.oncopanel_ihc_v2`` from the repo root, after ``extract_prostate_ihc_v2``.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from COMPASS.prostate_ihc import extract_prostate_ihc_v2 as ex2
from COMPASS.prostate_ihc import oncopanel_ihc as op
from COMPASS.prostate_ihc import paths as ihc_paths

PART_FILE = "oncopanel_prostate_part_ihc.csv"
V2_RESULT_FILES = (*ihc_paths.RESULT_FILES, PART_FILE)
NE_V2, ARX_V2, NE_HISTOLOGY = ex2.NE_V2, ex2.ARX_V2, ex2.NE_HISTOLOGY
BASE_COLUMNS = ['MRN_INT', 'SAMPLE_ID', 'UNIQUE_SAMPLE_ID', 'collection_date', 'BLOCK_ACCESSION_NBR', 'path_accession',
                'path_matched', 'PRIMARY_CANCER_DIAGNOSIS', 'ORIGINAL_PATH_DIAGNOSIS', 'NE_label_oncopanel', 'path_organs',
                'path_histologies']
PART_FLAGS = ['NE_marker_pos', 'NE_histology', 'NE_pos', 'NE_stained', 'ARaxis_pos', 'ARaxis_neg', 'AR_marker_neg',
              'NE_pos_AR_neg']
FLAGS_V2 = ['NE_marker_pos_v2', 'NE_histology_v2', 'NE_pos_v2', 'NE_stained_v2', 'ARaxis_any_pos_v2', 'ARaxis_any_neg_v2',
            'AR_marker_neg_v2', 'NE_pos_AR_neg_v2', 'amphicrine_v2']
LONG_COLUMNS_V2 = [*op.LONG_COLUMNS, 'parse_rule', 'weak_focal']
MARKER_ORDER_V2 = [*ex2.ARX_V2, *[m for m in ex2.NE_V2], NE_HISTOLOGY,
                   *[m for m in op.MARKER_ORDER if m not in ex2.ARX_V2 and m not in ex2.NE_V2]]
UNIT = ['UNIQUE_SAMPLE_ID', 'ACCESSION', 'PART']


def _part_marker_calls(les: pl.DataFrame) -> pl.DataFrame:
    """One call per part x marker (lesional stain rows)."""
    pos = pl.col('result').is_in(['positive', 'retained'])
    neg = pl.col('result').is_in(['negative', 'lost'])
    c = (les.group_by(*UNIT, 'marker_norm')
         .agg(pos.any().alias('p_any'), (pos & ~pl.col('weak_focal').fill_null(False)).any().alias('p_strong'),
              neg.any().alias('n')))
    is_ne = pl.col('marker_norm').is_in(NE_V2)
    is_ar = pl.col('marker_norm').is_in(ARX_V2)
    call = (pl.when(is_ne & pl.col('p_any')).then(pl.lit('positive'))
            .when(is_ne & pl.col('n')).then(pl.lit('negative'))
            .when(is_ar & pl.col('p_strong') & pl.col('n')).then(pl.lit('discordant'))
            .when(is_ar & pl.col('p_strong')).then(pl.lit('positive'))
            .when(is_ar & pl.col('n')).then(pl.lit('negative'))
            .when(is_ar & pl.col('p_any')).then(pl.lit('weak'))
            .when(pl.col('p_any') & pl.col('n')).then(pl.lit('discordant'))
            .when(pl.col('p_any')).then(pl.lit('positive'))
            .when(pl.col('n')).then(pl.lit('negative'))
            .otherwise(pl.lit('equivocal')))
    c = c.with_columns(call.alias('call'))
    return c.with_columns(pl.when(pl.col('marker_norm').is_in(['RB1', 'PTEN']))
                          .then(pl.col('call').replace({'positive': 'retained', 'negative': 'lost'})).otherwise('call'))


def part_calls(long: pl.DataFrame) -> pl.DataFrame:
    """Part-level flags for every matched part with a lesional stain or NE histology."""
    les = long.filter(pl.col('target') == 'lesional')
    calls = _part_marker_calls(les)
    units = long.filter(pl.col('target').is_in(['lesional', 'histology'])).select(*UNIT).unique()
    def any_call(markers, value):
        return (calls.filter(pl.col('marker_norm').is_in(markers) & (pl.col('call') == value))
                .select(*UNIT).unique().with_columns(pl.lit(True).alias('_f')))
    def flag(df, name):
        return units.join(df, on=UNIT, how='left', nulls_equal=True).select(pl.col('_f').fill_null(False).alias(name))
    hist = (long.filter((pl.col('target') == 'histology') & (pl.col('marker_norm') == NE_HISTOLOGY))
            .select(*UNIT).unique().with_columns(pl.lit(True).alias('_f')))
    stained = (calls.filter(pl.col('marker_norm').is_in(NE_V2)).select(*UNIT).unique()
               .with_columns(pl.lit(True).alias('_f')))
    out = pl.concat([units, flag(any_call(NE_V2, 'positive'), 'NE_marker_pos'), flag(hist, 'NE_histology'),
                     flag(stained, 'NE_stained'), flag(any_call(ARX_V2, 'positive'), 'ARaxis_pos'),
                     flag(any_call(ARX_V2, 'negative'), 'ARaxis_neg')], how='horizontal')
    return out.with_columns((pl.col('NE_marker_pos') | pl.col('NE_histology')).alias('NE_pos'),
                            (pl.col('ARaxis_neg') & ~pl.col('ARaxis_pos')).alias('AR_marker_neg')) \
              .with_columns((pl.col('NE_pos') & pl.col('AR_marker_neg')).alias('NE_pos_AR_neg')) \
              .select(*UNIT, *PART_FLAGS).sort(*UNIT, nulls_last=True)


def read_v1_base(v1_results_dir) -> pl.DataFrame:
    """Base / match columns of v1's step-2 specimen CSV (one row per OncoPanel prostate specimen)."""
    path = Path(v1_results_dir) / ihc_paths.ONCOPANEL_SPECIMEN_FILE
    if not path.exists():
        raise FileNotFoundError(f"Missing v1 step-2 specimen CSV {path} (needed for the OncoPanel matching).")
    text = ['SAMPLE_ID', 'UNIQUE_SAMPLE_ID', 'collection_date', 'BLOCK_ACCESSION_NBR', 'path_accession',
            'PRIMARY_CANCER_DIAGNOSIS', 'ORIGINAL_PATH_DIAGNOSIS', 'path_organs', 'path_histologies']
    base = pl.read_csv(path, infer_schema_length=None, schema_overrides={c: pl.Utf8 for c in text})
    missing = [c for c in BASE_COLUMNS if c not in base.columns]
    if missing:
        raise ValueError(f"v1 specimen CSV lacks columns {missing}")
    base = base.select(BASE_COLUMNS).with_columns(pl.col('path_matched').cast(pl.Boolean),
                                                  pl.col('NE_label_oncopanel').cast(pl.Boolean))
    if base['UNIQUE_SAMPLE_ID'].is_duplicated().any() or base['UNIQUE_SAMPLE_ID'].is_null().any():
        raise ValueError("Missing or duplicate UNIQUE_SAMPLE_ID in the v1 specimen CSV.")
    return base


def run(v1_results_dir=None, intermediate_dir=None, results_dir=None, *, write: bool = True):
    """Build the v2 OncoPanel tables from v1's specimen CSV (matching) and the v2 long table; returns
    ``(specimen, long, parts)`` and writes them to ``results_dir`` (v2). No raw data is read."""
    d = ex2.default_paths_v2()
    v1_results_dir = Path(v1_results_dir or d.v1_results_dir)
    intermediate_dir = Path(intermediate_dir or d.intermediate_dir)
    results_dir = Path(results_dir or d.results_dir)

    base = read_v1_base(v1_results_dir)
    pairs = (base.filter('path_matched').select('UNIQUE_SAMPLE_ID', pl.col('path_accession').str.split('; ').alias('ACCESSION'))
             .explode('ACCESSION').filter(pl.col('ACCESSION') != ''))

    long = (pl.read_parquet(intermediate_dir / ihc_paths.LONG_FILE).join(pairs, on='ACCESSION')
            .join(base.select('UNIQUE_SAMPLE_ID', 'SAMPLE_ID'), on='UNIQUE_SAMPLE_ID'))
    long_out = long.select(*LONG_COLUMNS_V2).sort('MRN_INT', 'SAMPLE_ID', 'group', 'marker_norm')

    parts = part_calls(long)
    spec_flags = parts.group_by('UNIQUE_SAMPLE_ID').agg(
        pl.col('NE_marker_pos').any().alias('NE_marker_pos_v2'), pl.col('NE_histology').any().alias('NE_histology_v2'),
        pl.col('NE_pos').any().alias('NE_pos_v2'), pl.col('NE_stained').any().alias('NE_stained_v2'),
        pl.col('ARaxis_pos').any().alias('ARaxis_any_pos_v2'), pl.col('ARaxis_neg').any().alias('ARaxis_any_neg_v2'),
        pl.col('AR_marker_neg').any().alias('AR_marker_neg_v2'), pl.col('NE_pos_AR_neg').any().alias('NE_pos_AR_neg_v2'),
        pl.len().alias('n_parts_v2'))

    # pooled per-marker calls across parts (descriptive; flags above are per part)
    pc = _part_marker_calls(long.filter(pl.col('target') == 'lesional'))
    pooled = (pc.group_by('UNIQUE_SAMPLE_ID', 'marker_norm').agg(pl.col('call').unique().alias('calls'))
              .with_columns(pl.when(pl.col('calls').list.contains('discordant')
                                    | (pl.col('calls').list.set_intersection(['positive', 'retained']).list.len() > 0)
                                    & (pl.col('calls').list.set_intersection(['negative', 'lost']).list.len() > 0))
                            .then(pl.lit('discordant'))
                            .when(pl.col('calls').list.contains('positive')).then(pl.lit('positive'))
                            .when(pl.col('calls').list.contains('retained')).then(pl.lit('retained'))
                            .when(pl.col('calls').list.contains('negative')).then(pl.lit('negative'))
                            .when(pl.col('calls').list.contains('lost')).then(pl.lit('lost'))
                            .when(pl.col('calls').list.contains('weak')).then(pl.lit('weak'))
                            .otherwise(pl.lit('equivocal')).alias('call')))
    wide = pooled.pivot(on='marker_norm', index='UNIQUE_SAMPLE_ID', values='call') if pooled.height else \
        pl.DataFrame({'UNIQUE_SAMPLE_ID': []}, schema={'UNIQUE_SAMPLE_ID': pl.Utf8})

    out = (base.join(spec_flags, on='UNIQUE_SAMPLE_ID', how='left').join(wide, on='UNIQUE_SAMPLE_ID', how='left')
           .with_columns([pl.col(c).fill_null(False) for c in FLAGS_V2 if c != 'amphicrine_v2'])
           .with_columns(pl.col('n_parts_v2').fill_null(0)))
    matched = pl.col('path_matched')
    out = out.with_columns([(pl.col(c) & matched).alias(c) for c in FLAGS_V2 if c != 'amphicrine_v2'])
    out = out.with_columns((pl.col('NE_pos_v2') & pl.col('ARaxis_any_pos_v2')).alias('amphicrine_v2'))
    out = out.with_columns(
        pl.when(~matched).then(pl.lit('no pathology report matched'))
        .when(pl.col('NE_pos_AR_neg_v2')).then(pl.lit('NE+, AR-axis negative in the same part (NE+/AR-)'))
        .when(pl.col('NE_pos_v2') & pl.col('ARaxis_any_pos_v2')).then(pl.lit('NE+, AR-axis positive (amphicrine)'))
        .when(pl.col('NE_pos_v2') & pl.col('AR_marker_neg_v2')).then(pl.lit('NE+ and AR-axis negative in different parts'))
        .when(pl.col('NE_pos_v2')).then(pl.lit('NE+, AR axis not called'))
        .when(pl.col('AR_marker_neg_v2')).then(pl.lit('AR-axis negative, NE not positive'))
        .when(pl.col('NE_stained_v2')).then(pl.lit('NE stained, negative'))
        .otherwise(pl.lit('no NE stain')).alias('ihc_phenotype_v2'))
    order = [c for c in MARKER_ORDER_V2 if c in out.columns]
    out = out.select(*BASE_COLUMNS, 'ihc_phenotype_v2', *FLAGS_V2, 'n_parts_v2', *order).sort('MRN_INT', 'collection_date')
    parts_out = parts.join(base.select('UNIQUE_SAMPLE_ID', 'MRN_INT', 'SAMPLE_ID'), on='UNIQUE_SAMPLE_ID') \
                     .select('MRN_INT', 'SAMPLE_ID', *UNIT, *PART_FLAGS)
    if write:
        results_dir.mkdir(parents=True, exist_ok=True)
        long_out.write_csv(results_dir / ihc_paths.ONCOPANEL_LONG_FILE)
        out.write_csv(results_dir / ihc_paths.ONCOPANEL_SPECIMEN_FILE)
        parts_out.write_csv(results_dir / PART_FILE)
    return out, long_out, parts_out


def load(results_dir=None):
    """Read the v2 step-2 CSVs: ``(specimen, long, parts)``."""
    d = Path(results_dir or ex2.default_paths_v2().results_dir)
    missing = [f for f in V2_RESULT_FILES if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing v2 step-2 outputs in {d}: {missing}. Run oncopanel_ihc_v2.run().")
    return tuple(pl.read_csv(d / f, infer_schema_length=None) for f in
                 (ihc_paths.ONCOPANEL_SPECIMEN_FILE, ihc_paths.ONCOPANEL_LONG_FILE, PART_FILE))


def summary_tables(out: pl.DataFrame) -> dict:
    def n(df, label):
        return {'step': label, 'specimens': df.height, 'patients': df['MRN_INT'].n_unique()}
    p = out.filter('path_matched')
    rows = [n(out, 'OncoPanel prostate'), n(p, 'matched to pathology report')]
    for lab, f in [('NE marker positive', 'NE_marker_pos_v2'), ('NE histology', 'NE_histology_v2'),
                   ('NE positive (marker or histology)', 'NE_pos_v2'), ('AR-axis negative', 'AR_marker_neg_v2'),
                   ('NE+/AR- (same part)', 'NE_pos_AR_neg_v2'), ('amphicrine', 'amphicrine_v2')]:
        rows.append(n(p.filter(f), f'  {lab}'))
    return {'counts': pl.DataFrame(rows),
            'phenotype': p.group_by('ihc_phenotype_v2').len().sort('len', descending=True)}


def main():
    out, long, parts = run()
    for name, table in summary_tables(out).items():
        print(f'--- {name}'); print(table)
    print('stain rows:', long.height, '| parts:', parts.height)


if __name__ == '__main__':
    main()
