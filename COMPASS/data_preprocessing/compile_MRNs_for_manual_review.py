import os
import sys

import pandas as pd
import polars as pl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from data_preprocessing_common import fast_io  # noqa: E402
from survival_common.oncopanel import keep_oncopanel_patients  # noqa: E402

# Paths
DATA_PATH = '/data/gusev/USERS/jpconnor/data/'
EMBED_PROJ_PATH = os.path.join(DATA_PATH, 'clinical_text_embedding_project/')
NEPC_PROJ_PATH = os.path.join(DATA_PATH, 'CAIA/COMPASS/')

PROFILE_PATH = '/data/gusev/PROFILE/CLINICAL/'
INTAE_DATA_PATH = os.path.join(PROFILE_PATH, 'robust_VTE_pred_project_2025_03_cohort/data/')
ONCDRS_PATH = os.path.join(PROFILE_PATH, 'OncDRS/ALL_2025_03/')

PLATINUM_MEDS = {"CARBOPLATIN", "CISPLATIN"}
PARPI_MEDS = {
    "OLAPARIB",
    "RUCAPARIB",
    "RUCAPARIB CAMSYLATE",
    "NIRAPARIB",
    "TALAZOPARIB",
    "TALAZOPARIB TOSYLATE",
}

# Load metadata
cancer_types = pd.read_csv(os.path.join(INTAE_DATA_PATH, 'first_treatments_dfci_w_inferred_cancers.csv'))[['DFCI_MRN', 'med_genomics_merged_cancer_group']]
prostate_mrns = cancer_types.loc[cancer_types['med_genomics_merged_cancer_group'] == 'PROSTATE', 'DFCI_MRN'].unique()

## ADDING INFO FOR NON-PROSTATE PRIMARY MALIGNANCIES
# Read first so its MRN set can scope the raw medications/somatic reads below
# (Stage 1 no longer persists cohort-filtered medications/somatic dumps).
prostate_icds = pd.read_csv(os.path.join(NEPC_PROJ_PATH, 'prostate_icd_data.csv'))
icd_c61_mrns = set(pd.to_numeric(prostate_icds['DFCI_MRN'], errors='coerce').dropna().astype(int).unique())

meds = (
    fast_io.recover_numeric(
        fast_io.scan_filter(
            os.path.join(ONCDRS_PATH, 'MEDICATIONS.csv'), icd_c61_mrns, table='MEDICATIONS'
        ).collect(),
        exclude=(fast_io.ID_COL,),
    )
    .with_columns(pl.col(fast_io.ID_COL).cast(pl.Float64, strict=False).cast(pl.Int64, strict=False))
    .to_pandas()
)

platinum_meds_pd = meds.copy()
platinum_meds_pd['NCI_PREFERRED_MED_NM'] = (
    platinum_meds_pd['NCI_PREFERRED_MED_NM'].astype(str).str.upper().str.strip()
)
platinum_meds = (
    platinum_meds_pd.loc[platinum_meds_pd['NCI_PREFERRED_MED_NM'].isin(PLATINUM_MEDS)]
    .assign(_med_start_dt_parsed=lambda d: pd.to_datetime(d['MED_START_DT'], errors='coerce'))
    .sort_values('_med_start_dt_parsed')
    .drop_duplicates(subset='DFCI_MRN', keep='first')
    .drop(columns='_med_start_dt_parsed')
    .rename(columns={'NCI_PREFERRED_MED_NM': 'medication', 'MED_START_DT': 'medication_start_time'})
)

unfiltered_df = (platinum_meds
                  .rename(columns={'medication_start_time' : 'PLATINUM_START_TIME',
                                    'medication' : 'PLATINUM_NM'})
                  [['DFCI_MRN', 'PLATINUM_NM', 'PLATINUM_START_TIME']])
codes = prostate_icds['DIAGNOSIS_ICD10_CD'].astype(str).str.upper().str.strip()
letter = codes.str.extract(r'^([A-Z])', expand=False)
number = pd.to_numeric(codes.str.extract(r'^[A-Z](\d{1,3})', expand=False), errors='coerce')
# C61 is the prostate code itself; exclude on the parsed number so decimal forms
# (e.g. C61.9 -> number 61) are also excluded rather than leaking in as non-prostate primaries.
prostate_icds['PRIMARY_NON_PROSTATE'] = ((letter == 'C') & (number >= 0) & (number <= 75) & (number != 61))
df_clean = (
    prostate_icds.loc[prostate_icds['PRIMARY_NON_PROSTATE'],
                      ['DFCI_MRN', 'DIAGNOSIS_ICD10_CD', 'START_DT']]
    .sort_values(['DFCI_MRN', 'DIAGNOSIS_ICD10_CD', 'START_DT'])
    .drop_duplicates(subset=['DFCI_MRN', 'DIAGNOSIS_ICD10_CD'], keep='first')
)
df_out = (
    prostate_icds.loc[
        prostate_icds['PRIMARY_NON_PROSTATE'],
        ['DFCI_MRN', 'DIAGNOSIS_ICD10_CD', 'DIAGNOSIS_ICD10_NM', 'START_DT']
    ]
    .sort_values(['DFCI_MRN', 'DIAGNOSIS_ICD10_CD', 'START_DT'])
    .drop_duplicates(['DFCI_MRN', 'DIAGNOSIS_ICD10_CD'], keep='first')
    .sort_values(['DFCI_MRN', 'START_DT'])
    .groupby('DFCI_MRN', as_index=False)
    .agg({
        'DIAGNOSIS_ICD10_CD': list,
        'DIAGNOSIS_ICD10_NM': list,
        'START_DT': list
    })
)

## ADDING INFO FOR PARP INHIBITORS
parp_df = (platinum_meds_pd.loc[platinum_meds_pd['NCI_PREFERRED_MED_NM'].isin(PARPI_MEDS)]
           .sort_values(by='MED_START_DT').drop_duplicates(subset='DFCI_MRN')
           .rename(columns={'NCI_PREFERRED_MED_NM' : 'PARPi_NM',
                            'MED_START_DT' : 'PARPi_START_TIME'}))[['DFCI_MRN', 'PARPi_NM', 'PARPi_START_TIME']]

# No table= here: complete_somatic_data_df.csv.gz is not a raw OncDRS table
# (it isn't a key in oncdrs_sources.TABLE_FILES and has no COLUMN_MAP/dedup
# rule in oncdrs_dedup), so it's left out of this port. scan_filter/apply_dedup
# would pass an unrecognized table name through unchanged rather than erroring,
# but there's no dedup rule to gain by passing one here anyway.
prostate_somatic_df = (
    fast_io.recover_numeric(
        fast_io.scan_filter(
            os.path.join(EMBED_PROJ_PATH, 'clinical_and_genomic_features/complete_somatic_data_df.csv.gz'),
            icd_c61_mrns,
        ).collect(),
        exclude=(fast_io.ID_COL,),
    )
    .with_columns(pl.col(fast_io.ID_COL).cast(pl.Float64, strict=False).cast(pl.Int64, strict=False))
    .to_pandas()
)
# OncoPanel reports only, so HAS_OncoPanel below means what it says
prostate_somatic_df = keep_oncopanel_patients(
    prostate_somatic_df, id_col='DFCI_MRN', source='complete_somatic_data_df.csv.gz'
)
brca_cols = [col for col in prostate_somatic_df.columns if 'BRCA2' in col]
brca_df = prostate_somatic_df[['DFCI_MRN'] + brca_cols].copy()
brca_df['ANY_BRCA2_MUTATION'] = brca_df[brca_cols].sum(axis=1) > 0
brca_cols.append('ANY_BRCA2_MUTATION')

filtered_df = (unfiltered_df
               .merge(df_out, on='DFCI_MRN', how='left')
               .merge(parp_df, on='DFCI_MRN', how='left')
               .merge(brca_df, on='DFCI_MRN', how='left'))

filtered_df = (filtered_df.rename(columns={'DIAGNOSIS_ICD10_CD' : 'NON_PROSTATE_PRIMARY_ICD10_CD',
                                           'DIAGNOSIS_ICD10_NM' : 'NON_PROSTATE_PRIMARY_ICD10_NM', 
                                           'START_DT' : 'NON_PROSTATE_PRIMARY_ICD10_START_TIME'})
               [['DFCI_MRN', 'PLATINUM_NM', 'PLATINUM_START_TIME', 'PARPi_NM', 'PARPi_START_TIME',
                 'NON_PROSTATE_PRIMARY_ICD10_CD', 'NON_PROSTATE_PRIMARY_ICD10_NM', 
                 'NON_PROSTATE_PRIMARY_ICD10_START_TIME'] + brca_cols])

filtered_df.to_csv(os.path.join(NEPC_PROJ_PATH, 'prostate_pxs_for_review_v2.csv'), index=False)

filtered_df['HAS_NON_PROSTATE'] = (~filtered_df['NON_PROSTATE_PRIMARY_ICD10_CD'].isna())
filtered_df['HAS_PARPi'] = (~filtered_df['PARPi_NM'].isna())
filtered_df['HAS_OncoPanel'] = (~filtered_df['ANY_BRCA2_MUTATION'].isna())

print(f"Num px with non_prostate = {filtered_df['HAS_NON_PROSTATE'].sum()}")
print(f"Num px with PARPi = {filtered_df['HAS_PARPi'].sum()}")
print(f"Num px with non_prostate AND PARPi = {(filtered_df['HAS_PARPi'] & filtered_df['HAS_NON_PROSTATE']).sum()}")
print(f"Num px with prostate AND PARPi = {(filtered_df['HAS_PARPi'] & ~filtered_df['HAS_NON_PROSTATE']).sum()} \n")

print(f"Num px with BRCA2 = {(filtered_df['ANY_BRCA2_MUTATION'].sum())}")
print(f"Num px with OncoPanel and PARPi = {(filtered_df['HAS_OncoPanel'] & filtered_df['HAS_PARPi']).sum()}")
print(f"Num px with OncoPanel + BRCA2 AND PARPi = {(filtered_df['HAS_OncoPanel'] & filtered_df['ANY_BRCA2_MUTATION'] & filtered_df['HAS_PARPi']).sum()}")
