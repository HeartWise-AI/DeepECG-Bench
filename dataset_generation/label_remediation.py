"""Label remediation — corrects systematic 77-class labeling defects on an already-labeled
QA dataframe, before answer generation.

This is the applied realization (for already-labeled parquets) of the upstream dictionary /
MIMIC-labeler fixes diagnosed in analysis/gt_error_diagnosis. Each rule targets a defect that
the blinded reader study surfaced as "AI rated above ground truth". Rules are vectorized on the
77 label columns and use the source report text + measured heart rate.

Rules:
  D1 sinus tachycardia mislabeled as "Atrial tachycardia (>= 100 BPM)"  -> clear atrial-tach, mark sinus
  D2 "Ventricular Rhythm" set from "ventricular response" (a rate word)  -> clear
  D3 Afib + "Atrial tachycardia" both positive (RVR salad)               -> clear atrial-tach
  D6 "Atrial tachycardia (>= 100 BPM)" with measured HR < 100            -> clear (definitionally impossible)
  D5 "Bradycardia" with measured HR >= 65                                -> clear (rate contradicts)
  D7 pacing named in report but no pacing label                          -> add pacing (+ mark abnormal)
  D4 "Sinusal" co-positive with a definite competing rhythm/pacing       -> clear sinus (competing dominates)
"""
import pandas as pd, numpy as np, re

AT = 'Atrial tachycardia (>= 100 BPM)'
COMPETING = ['Afib', 'Atrial flutter', 'Junctional rhythm', 'Ventricular tachycardia',
             'Ectopic atrial rhythm (< 100 BPM)']


def _num(s):
    return pd.to_numeric(s, errors='coerce').fillna(0)


def _hr(df):
    vr = _num(df.get('RestingECG_OriginalRestingECGMeasurements_VentricularRate')).replace(0, np.nan)
    rr = _num(df.get('rr_interval')).replace(0, np.nan)
    return vr.where(vr.notna(), 60000.0 / rr)


def _src(df):
    return (df.get('original_report', '').astype(str) + ' '
            + df.get('report', '').fillna('').astype(str) + ' '
            + df.get('translated_diagnosis', '').fillna('').astype(str)).str.lower()


def remediate_labels(df):
    """Return (remediated_df, stats). Does not mutate the input."""
    df = df.copy()
    s = _src(df); H = _hr(df); st = {}

    def setcol(col, mask, val):
        if col not in df.columns:
            df[col] = 0
        n = int((mask & (_num(df[col]) != val)).sum())
        df.loc[mask, col] = val
        return n

    m_sinustach = (_num(df[AT]) >= 1) & s.str.contains('sinus tach', na=False)
    st['D1_atrialtach_cleared'] = setcol(AT, m_sinustach, 0)
    for c in ('Sinusal', 'Regular', 'Monomorph'):
        setcol(c, m_sinustach, 1)

    m_vr = (_num(df['Ventricular Rhythm']) >= 1) & s.str.contains('ventricular response', na=False)
    st['D2_ventricular_rhythm_cleared'] = setcol('Ventricular Rhythm', m_vr, 0)

    st['D3_atrialtach_cleared'] = setcol(AT, (_num(df['Afib']) >= 1) & (_num(df[AT]) >= 1), 0)
    st['D6_atrialtach_cleared'] = setcol(AT, (_num(df[AT]) >= 1) & (H < 100) & H.notna(), 0)
    st['D5_bradycardia_cleared'] = setcol('Bradycardia', (_num(df['Bradycardia']) >= 1) & (H >= 65), 0)

    pace_lbl = (_num(df['Ventricular paced']) >= 1) | (_num(df['Atrial paced']) >= 1) | (_num(df.get('LV pacing', 0)) >= 1)
    m_pace = s.str.contains(r'\bpace|paced|pacing|pacemaker\b', na=False) & ~pace_lbl
    m_atrialpace = m_pace & s.str.contains('atrial pac', na=False)
    m_ventpace = m_pace & ~s.str.contains('atrial pac', na=False)
    st['D7_atrial_paced_added'] = setcol('Atrial paced', m_atrialpace, 1)
    st['D7_vent_paced_added'] = setcol('Ventricular paced', m_ventpace, 1)

    comp = np.zeros(len(df), bool)
    for c in COMPETING:
        comp |= (_num(df[c]) >= 1).values
    comp |= (_num(df['Ventricular paced']) >= 1).values | (_num(df['Atrial paced']) >= 1).values
    m_d4 = pd.Series((_num(df['Sinusal']) >= 1).values & comp, index=df.index)
    st['D4_sinusal_cleared'] = setcol('Sinusal', m_d4, 0)
    setcol('Regular', m_d4 & (_num(df['Afib']) >= 1), 0)  # afib is irregular

    if 'ecg_type' in df.columns:
        m_abn = m_atrialpace | m_ventpace
        st['D7_ecg_type_pathological'] = int((m_abn & (df['ecg_type'].astype(str) != 'pathological')).sum())
        df.loc[m_abn, 'ecg_type'] = 'pathological'
    return df, st
