import numpy as np
import pytest

import ctxdist as cd


def cloud(n, scale, seed):
    rng = np.random.default_rng(seed)
    base = np.zeros(50)
    base[0] = 1
    return cd.unit(base + scale * rng.normal(size=(n, 50)))


def test_spread_ratio_direction():
    a, b = cloud(40, 0.05, 0), cloud(40, 0.3, 1)
    q = np.eye(50)[0]
    s = cd.pair_stats(q, a, b)
    assert s["MPDc"] > s["MPDb"] and s["rMPD"] > 0 and s["GL"] < 0


def test_permutation_tests_detect_change_and_not_noise():
    a, b = cloud(40, 0.05, 0), cloud(40, 0.3, 1)
    t = cd.perm_tests(a, b, n_perm=200)
    assert t["p_energy"] < 0.01 and t["p_dMPD"] < 0.01
    t0 = cd.perm_tests(cloud(40, 0.1, 2), cloud(40, 0.1, 3), n_perm=200)
    assert t0["p_dMPD"] > 0.01


def test_holm():
    assert np.allclose(cd.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_family_rules():
    assert cd.family({"material": "Super duplex stainless steel", "alloy_grade": "UNS S32750"}, "material", True) == "super duplex SS"
    assert cd.family({"algorithm": "Quantile Regression Forest"}, "ml") == "quantile regression forest"
    assert cd.family({"sensor_type": "SKF CMSS 2200 accelerometer"}, "sensor") == "SKF"


@pytest.mark.skipif(not __import__("os").path.exists("data/study.json"), reason="study data not present")
def test_study_values():
    s = cd.Study()
    assert len(s.conditions) == 19 and s.generators[0] == "gemini-2.5-flash"
    V = s.embeddings("gemini-2.5-flash", "2b__ctx")
    assert V.shape == (40, 3072)
    st = cd.pair_stats(cd.unit(s.question_embedding("2b")), *s.clouds("gemini-2.5-flash", "2b"))
    assert round(st["MPDc"] / st["MPDb"], 2) == 1.86
