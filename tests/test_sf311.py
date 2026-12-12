import pandas as pd

from ramp_transfer import sf311


def test_label_maps_crew_outcome():
    notes = pd.Series(["Case Resolved - No Work Needed", "case_resolved - Resolved", "Unable to Locate",
                       "Case is a Duplicate - Duplicate", "Case Resolved", "Removed - Case Resolved"])
    assert sf311.label(notes).tolist()[:3] == [1, 0, 1]
    assert sf311.label(notes).isna().tolist()[3:5] == [True, True] and sf311.label(notes).iloc[5] == 0


def test_prev_counts_only_look_back():
    t = pd.Series(pd.to_datetime(["2025-01-01 10:00", "2025-01-01 12:00", "2025-01-05 00:00", "2025-01-20 00:00"]))
    key = pd.Series(["a", "a", "a", "a"])
    assert sf311._prev_counts(t, key, 7).tolist() == [0, 1, 2, 0]
