"""Quality gates for item [167] Sequential sampling (SPRT)."""
import math

import numpy as np

from app.spc.supporting import sequential_sampling_sprt as sprt, sprt_evaluate as ev

D = sprt(0.01, 0.05, 0.05, 0.10)


def test_167_1():
    assert abs(D["a"] - 18.0) <= 1e-4 and abs(D["ln_a"] - 2.8904) <= 1e-4 and abs(D["b"] - 0.105263) <= 1e-6 and abs(D["ln_b"] - (-2.2513)) <= 1e-4
    assert abs(D["g_defective"] - 1.6094) <= 1e-4 and abs(D["g_good"] - (-0.0412)) <= 1e-4
    assert abs(D["h1"] - 1.3639) <= 1e-4 and abs(D["h2"] - 1.7510) <= 1e-4 and abs(D["slope"] - 0.02499) <= 1e-5 and D["min_items_to_accept"] == 55


def test_167_2():
    acc = ev(D, [0] * 60)
    assert acc["state"] == "accept" and acc["decided_at_item"] == 55 and acc["ignored_after_decision"] == 5
    rej = ev(D, [1, 1] + [0] * 5)
    assert rej["state"] == "reject" and rej["decided_at_item"] == 2
    cont = ev(D, [0] * 30 + [1])
    assert cont["state"] == "continue" and cont["decided_at_item"] is None
    assert ev(D, [0] * 54)["state"] == "continue"


def test_167_3():
    rng = np.random.default_rng(1673)
    lnA, lnB, g1, g0, mmax = D["ln_a"], D["ln_b"], D["g_defective"], D["g_good"], D["m_max"]

    def reject_rate(p, runs=100_000):
        llr = np.zeros(runs)
        alive = np.ones(runs, bool)
        rej = np.zeros(runs, bool)
        for m in range(1, mmax + 1):
            idx = np.flatnonzero(alive)
            if len(idx) == 0:
                break
            d = rng.random(len(idx)) < p
            llr[idx] += np.where(d, g1, g0)
            r, a = llr[idx] >= lnA, llr[idx] <= lnB
            rej[idx[r]] = True
            alive[idx[r | a]] = False
        left = np.flatnonzero(alive)
        rej[left] = (lnA - llr[left]) < (llr[left] - lnB)
        return rej.mean()

    alpha_hat, beta_hat = reject_rate(0.01), 1 - reject_rate(0.05)
    assert alpha_hat <= 0.05 * 1.1 and beta_hat <= 0.10 * 1.1


def test_167_4():
    d = sprt(0.01, 0.05, 0.05, 0.10)
    # a sequence whose cumulative sum lands exactly on a boundary decides there (>= ln A rejects, <= ln B accepts)
    probe = dict(d, ln_a=2 * d["g_defective"], ln_b=-1.0)
    assert ev(probe, [1, 1])["state"] == "reject" and ev(probe, [1, 1])["decided_at_item"] == 2
    probe2 = dict(d, ln_b=d["g_good"] * 3, ln_a=50.0)
    assert ev(probe2, [0, 0, 0])["state"] == "accept" and ev(probe2, [0, 0, 0])["decided_at_item"] == 3


def test_167_5():
    mmax = D["m_max"]
    seq = ([1] + [0] * 40) * 20
    r = ev(dict(D, m_max=60), seq[:200])
    assert r["state"] in ("accept", "reject") and r["decided_at_item"] <= 60 and r["m"] <= 60
    t = ev(dict(D, m_max=40), [0] * 10 + [1] + [0] * 29 + [0] * 50)
    assert t["truncated"] is True and t["decided_at_item"] == 40 and t["state"] in ("accept", "reject")
