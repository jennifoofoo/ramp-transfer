import pandas as pd

from ramp_transfer import tudobonus as tb


def test_rule_backs_off_from_sku_to_type():
    pool = pd.DataFrame({"sku": ["a"] * 10 + ["b"] * 10, "product_type": ["oven"] * 20, "brand": ["x"] * 20,
                         "y": [1] * 10 + [0] * 10})
    test = pd.DataFrame({"sku": ["a", "c"], "product_type": ["oven", "oven"], "brand": ["x", "x"]})
    p = tb.rule_rate(pool, test, "y")
    assert p[0] > 0.6 and abs(p[1] - 0.5) < 1e-9


def test_cases_drop_post_inspection_fields(tmp_path):
    m = pd.DataFrame({"interaction_id": [1, 1, 2], "sku": ["s"] * 3, "department": ["d"] * 3,
                      "product_type": ["oven"] * 3, "brand": ["b"] * 3, "color": ["c"] * 3, "voltage": ["220V"] * 3,
                      "height": ["62CM"] * 3, "width": ["60CM"] * 3, "depth": ["58CM"] * 3, "weight": ["27KG"] * 3,
                      "original_value": [1.0] * 3, "quality_label": ["Good", "Good", "New"],
                      "created_at": ["2022-01-01"] * 3, "bounding_box": ["[1,2,3,4]"] * 3,
                      "description_en": ["a dented oven"] * 3, "view": [0, 1, 0]})
    m.to_csv(tmp_path / "metadata.csv", index=False)
    c = tb.load_cases(tmp_path / "metadata.csv")
    assert len(c) == 1 and c["height"].iloc[0] == 62
    assert not {"bounding_box", "description_en", "view"} & set(c.columns)
