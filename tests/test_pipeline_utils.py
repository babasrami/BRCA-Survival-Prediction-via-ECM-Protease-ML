import pandas as pd

from breast_cancer_ecm_survival.pipeline import detect_columns, parse_stage_to_ordinal


def test_detect_columns_finds_expected_fields():
    df = pd.DataFrame(
        {
            'vital_status': ['Alive', 'Dead'],
            'os_days': [100, 200],
            'pam50': ['LumA', 'Basal'],
            'age': [50, 60],
            'stage': ['Stage I', 'Stage III'],
            'MMP1_pTPM': [1.1, 2.2],
            'ADAM15_pTPM': [0.5, 1.0],
        }
    )

    status_col, time_col, subtype_col, age_col, stage_col, ptpm_cols = detect_columns(df)

    assert status_col == 'vital_status'
    assert time_col == 'os_days'
    assert subtype_col == 'pam50'
    assert age_col == 'age'
    assert stage_col == 'stage'
    assert ptpm_cols == ['MMP1_pTPM', 'ADAM15_pTPM']


def test_parse_stage_to_ordinal_handles_known_and_unknown_values():
    stage_ord, stage_raw = parse_stage_to_ordinal(
        pd.Series(['Stage IIA', 'Stage III', 'Not Available'])
    )

    assert stage_ord.tolist() == [2.0, 3.0, 0.0]
    assert stage_raw.tolist() == ['II', 'III', 'Unknown']
