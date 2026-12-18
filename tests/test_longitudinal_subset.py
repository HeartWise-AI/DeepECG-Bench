"""The longitudinal evaluation subset: stratum rules, and the draw on the released files when they are present."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from deepecg_bench.cli import main
from deepecg_bench.longitudinal_subset import change_stratum, item_of

DATA = os.environ.get("DEEPECG_BENCH_DATA")


def test_item_of_drops_condition_and_layout() -> None:
    assert item_of("LQ_change_ab12cd_A_separate") == "LQ_change_ab12cd"
    assert item_of("LQ_sequence_ab12cd_D_side_by_side") == "LQ_sequence_ab12cd"


def test_change_strata_in_priority_order() -> None:
    def ref(new: list[str], intervals: list[str] | None = None, no_change: bool = False) -> dict[str, object]:
        return {"new": new, "intervals": intervals or [], "no_change": no_change}

    both = ["normal", "pathological"]
    assert change_stratum(ref(["Atrial fibrillation", "Left bundle branch block"]), both) == "new_af"
    assert change_stratum(ref(["Right bundle branch block"]), both) == "new_bbb"
    assert change_stratum(ref(["T wave inversion (lateral)"]), both) == "normal_to_abnormal"
    assert change_stratum(ref([], ["QRS"]), ["pathological", "pathological"]) == "interval"
    assert change_stratum(ref([], no_change=True), ["normal", "normal"]) == "no_change"
    assert change_stratum(ref(["Sinus bradycardia"]), ["pathological", "borderline"]) == "other"


@pytest.mark.skipif(not DATA, reason="set DEEPECG_BENCH_DATA to the dataset folder to check the released subset")
def test_the_released_subset_is_drawn_again(tmp_path: Path) -> None:
    out = tmp_path / "subset.csv"
    main(["longitudinal", "subset", "--data", str(DATA), "--out", str(out)])
    released = pd.read_csv(Path(str(DATA)) / "longitudinal" / "longitudinal_subset.csv")
    assert pd.read_csv(out).equals(released)
