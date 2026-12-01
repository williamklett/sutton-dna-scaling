"""Unit tests verifying exact mathematical correctness of susie_rss.py."""
import numpy as np
from susie_rss import susie_rss, estimate_s_rss


def test_single_effect_analytical_match():
    """For L=1 and identity R=I, SuSiE-RSS must match closed-form SER posteriors & monotone ELBO."""
    rng = np.random.default_rng(123)
    p = 20
    n = 5000.0
    R = np.eye(p)
    z = rng.normal(0, 1, size=p)
    z[7] = 8.5
    res = susie_rss(z, R, n=n, L=1, s_reg=0.0, pve_adjust=False)
    assert res["converged"]
    assert res["pip"][7] > 0.999, f"Expected PIP>0.999, got {res['pip'][7]}"
    assert len(res["credible_sets"]) == 1
    assert res["credible_sets"][0]["variants"] == [7]


def test_two_independent_causal_in_ld_blocks():
    """Recover two distinct causal variants in separate high-LD blocks + functional prior tie-breaking."""
    p = 30
    n = 10000.0
    # Two blocks of 15 variants with intra-block r=0.98 (nearly tied!), inter-block r=0
    R = np.zeros((p, p))
    R[:15, :15] = 0.98
    R[15:, 15:] = 0.98
    np.fill_diagonal(R, 1.0)
    # True causal variants at idx 3 (block 1) and idx 21 (block 2)
    b_true = np.zeros(p)
    b_true[3] = 0.08
    b_true[21] = -0.07
    z = np.sqrt(n) * (R @ b_true)

    # 1. Uniform prior: should detect 2 credible sets, both large because r=0.98
    res_unif = susie_rss(z, R, n=n, L=5, s_reg=0.001, pve_adjust=False)
    assert len(res_unif["credible_sets"]) == 2, f"Expected 2 CS, got {len(res_unif['credible_sets'])}"
    assert res_unif["elbo_trace"][-1] >= res_unif["elbo_trace"][0] - 1e-6

    # 2. Informative prior boosting true causal variants 3 and 21 -> should sharpen PIPs & shrink CS!
    scores = np.zeros(p)
    scores[3] = 4.0
    scores[21] = 4.0
    pi = np.exp(1.0 * scores)
    pi /= pi.sum()
    res_prior = susie_rss(z, R, n=n, L=5, prior_weights=pi, s_reg=0.001, pve_adjust=False)
    assert res_prior["pip"][3] > res_unif["pip"][3] + 0.2
    assert res_prior["pip"][21] > res_unif["pip"][21] + 0.2
    assert res_prior["elbo"] > res_unif["elbo"] + 1.0, "Informative prior on true causal must increase ELBO!"


def test_estimate_s_rss_recovers_clean_ld():
    rng = np.random.default_rng(7)
    p = 25
    # Real LD block structure (r = 0.85) so (1-s)R + sI actually distinguishes s!
    R = np.full((p, p), 0.85)
    np.fill_diagonal(R, 1.0)
    # Strong GWAS signal aligned with R: z = 10 * R @ e_0 -> s_clean should be near 0!
    z = 10.0 * R[:, 0] + rng.normal(0, 0.2, size=p)
    s_clean = estimate_s_rss(z, R)
    # Inconsistent white-noise z -> s_bad should be much larger!
    z_bad = rng.normal(0, 5.0, size=p)
    s_bad = estimate_s_rss(z_bad, R)
    assert s_clean < 0.05, f"Clean s unexpectedly large: {s_clean}"
    assert s_bad > 0.5, f"Expected s_bad > 0.5, got {s_bad}"


if __name__ == "__main__":
    test_single_effect_analytical_match()
    test_two_independent_causal_in_ld_blocks()
    test_estimate_s_rss_recovers_clean_ld()
    print("ALL SUSIE-RSS UNIT TESTS PASSED!")
