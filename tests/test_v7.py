import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ramp_transfer import agents, pharma

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
HAS_PHARMA = (pharma.DIR / "Laboratory.csv").exists()


def test_parse_json_takes_last_object():
    txt = 'thinking {"drop": [1]} ... final answer:\n```json\n{"drop": [3, 4], "reason": "x"}\n```'
    assert agents.parse_json(txt) == {"drop": [3, 4], "reason": "x"}
    assert agents.parse_json("no json here") is None


def test_eval_expr_is_sandboxed():
    df = pd.DataFrame({"a b": [1.0, 2.0], "c": [4.0, 0.0]})
    out = agents.eval_expr("a_b / c + log1p(c)", df, ["a b", "c"])
    assert out[0] == pytest.approx(0.25 + np.log1p(4.0)) and np.isnan(out[1])
    for bad in ["__import__('os')", "a_b.real", "open('x')", "[a_b]", "zz + 1"]:
        with pytest.raises((ValueError, SyntaxError)):
            agents.eval_expr(bad, df, ["a b", "c"])


def test_schema_roundtrip_with_true_mapping():
    feats = ["temper_T", "V", "C"]
    x = pd.DataFrame({"temper_T": [600.0, 620.0], "V": [0.1, 0.2], "C": [0.2, 0.3]})
    foreign, truth = agents.scramble_schema(x, feats, seed=3)
    assert set(foreign.columns) == set(truth)
    mapping = {a: {"feature": f, "conversion": c} for a, (f, c) in truth.items()}
    assert agents.mapping_accuracy(mapping, truth) == (1.0, 1.0)
    np.testing.assert_allclose(agents.apply_mapping(foreign, mapping, feats).to_numpy(), x.to_numpy())


def test_fault_injection_and_scores():
    src = pd.DataFrame({"process": np.repeat([0, 1, 2, 3], 10), "y": np.arange(40.0), "temper_T": 600.0})
    bad, truth = agents.inject_faults(src, "steel", n_faulty=2, seed=0)
    assert len(truth) == 2 and not bad.equals(src)
    assert agents.triage_scores(list(truth), truth)["f1"] == 1.0
    assert agents.triage_scores([], truth)["recall"] == 0.0


@pytest.mark.skipif(not HAS_PHARMA, reason="pharma raw data not present")
def test_prompts_never_depend_on_test_labels(monkeypatch):
    import run_v7

    fam = pharma.target_families(pharma.load_pharma())[0]
    ref = run_v7.prepare("pharma", fam, 0)
    orig = pharma.load_pharma

    def poisoned():
        df = orig()
        tgt = df[df["family"] == fam].reset_index(drop=True)
        te = pharma.grouped_test_idx(tgt, frac=0.3, seed=0)
        rows = df.index[df["family"] == fam][te]
        df.loc[rows, "y"] = df.loc[rows, "y"] + 1000.0
        return df

    monkeypatch.setattr(pharma, "load_pharma", poisoned)
    got = run_v7.prepare("pharma", fam, 0)
    for k in ("a1", "a2", "a3"):
        assert got[k] == ref[k]


def test_code_agent_runs_isolated_and_sees_no_labels():
    src = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 2.0, 1.0, 1.0], "y": [9.0] * 4, "process": 0})
    code = "def make_features(df):\n    assert 'y' not in df\n    return pd.DataFrame({'ab': df.a * df.b})"
    s, t, keep = agents.code_features(code, src, src.iloc[:2], ["a", "b"])
    assert keep == ["code_0"] and s["code_0"].tolist() == [2.0, 4.0, 3.0, 4.0] and len(t) == 2
    s2, _, keep2 = agents.code_features("import os\nos._exit(3)", src, src, ["a", "b"])
    assert keep2 == [] and s2 is src


@pytest.mark.skipif(not HAS_PHARMA, reason="pharma raw data not present")
def test_predictor_cold_start_returns_neighbors():
    from ramp_transfer.predictor import predict

    df = pharma.load_pharma()
    fam = pharma.target_families(df)[0]
    q = df[df["family"] == fam].head(3)[pharma.FEATURES]
    out = predict("pharma", pd.DataFrame(), q, exclude_family=fam)
    assert out["neighbors"] and all(n["family"] != fam for n in out["neighbors"])
    assert out["abstain"] or len(out["pred"]) == 3
