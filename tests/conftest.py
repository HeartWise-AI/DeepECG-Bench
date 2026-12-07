import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from deepecg_bench.inputs import STANDARD_12
from golden_cases import RELEASE

#: ECGs in the small WFDB folder
N_DATASET = 10


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    """A small WFDB folder in the PhysioNet layout, built from the synthetic release (random signals, fake pages)."""
    wfdb = pytest.importorskip("wfdb")
    root = tmp_path_factory.mktemp("dataset")
    meta = pd.read_csv(RELEASE / "metadata.csv")
    ids = sorted(meta.ecg_id)[:N_DATASET]
    meta[meta.ecg_id.isin(ids)].to_csv(root / "metadata.csv", index=False)
    qa = pd.read_parquet(RELEASE / "qa_pairs.parquet")
    qa[qa.ecg_id.isin(ids)].to_parquet(root / "qa_pairs.parquet", index=False)
    rng = np.random.default_rng(0)
    rows = []
    for e in ids:
        path = f"waveforms/000/{e}"
        (root / "waveforms/000").mkdir(parents=True, exist_ok=True)
        signal = rng.normal(0, 0.3, (2500, 12)).round(3)
        wfdb.wrsamp(
            e,
            fs=250,
            units=["mV"] * 12,
            sig_name=list(STANDARD_12),
            p_signal=signal,
            fmt=["16"] * 12,
            adc_gain=[1000.0] * 12,
            baseline=[0] * 12,
            write_dir=str(root / "waveforms/000"),
        )
        page = root / "pages" / f"{path}.png"
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_bytes(b"\x89PNG fake")
        rows.append({"ecg_id": e, "patient_id": "P", "path": path, "adc_gain": 1000.0})
    pd.DataFrame(rows).to_csv(root / "record_list.csv", index=False)
    return root
