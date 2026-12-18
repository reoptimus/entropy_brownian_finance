import numpy as np

from scripts.eba_worst_case import completed_shift, cost, implied_book, worst_case


def _cov(n=6, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    return A @ A.T + n * np.eye(n)


def test_completion_keeps_cost():
    S = _cov()
    spec = np.array([0, 1, 2])
    d_spec = np.array([-0.5, 0.2, 0.1])
    d = completed_shift(d_spec, S, spec)
    assert np.allclose(d[spec], d_spec)
    assert np.isclose(cost(d, S), 0.5 * d_spec @ np.linalg.solve(S[np.ix_(spec, spec)], d_spec))


def test_ratio_and_efficiency():
    S = _cov()
    d = np.array([-0.4, -0.3, 0.2, 0.1, 0.0, 0.05])
    rng = np.random.default_rng(1)
    for _ in range(50):
        x = rng.normal(size=6)
        r, m = worst_case(x, d, S)
        assert np.isclose(cost(m, S), r['eta'])               # worst case on the ball
        assert np.isclose(-x @ m, r['loss_wc'])
        if r['loss_eba'] > 0:
            assert r['ratio'] >= 1 - 1e-12                    # Cauchy--Schwarz
            assert np.isclose(r['efficiency'], 1 / r['ratio'] ** 2)
            assert np.isclose(r['eta_min'], r['efficiency'] * r['eta'])


def test_implied_book_is_tight():
    S = _cov()
    d = np.array([-0.4, -0.3, 0.2, 0.1, 0.0, 0.05])
    r, m = worst_case(implied_book(d, S), d, S)
    assert np.isclose(r['ratio'], 1.0)
    assert np.allclose(m, d)
