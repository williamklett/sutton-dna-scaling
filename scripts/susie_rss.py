"""Exact Bayesian SuSiE-RSS (Sum of Single Effects from Summary Statistics) with custom functional priors
and Zou et al. (2022) reference-LD regularization (estimate_s_rss).

Implements Wang et al. (2020, JRSS-B) & Zou et al. (2022, PLoS Genetics) IBSS with exact
sufficient-statistic SER updates, empirical-Bayes effect variance estimation V_l >= 0,
custom variant prior weights pi_j (for functionally-informed fine-mapping), ELBO tracking,
PIP computation, and purity-filtered 95% credible sets.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


def estimate_s_rss(z: np.ndarray, R: np.ndarray, s_min: float = 1e-3, s_max: float = 0.99) -> float:
    """Zou et al. (2022) MLE for LD mismatch / regularization parameter s in R_reg = (1-s)R + sI."""
    z = np.asarray(z, dtype=np.float64)
    R = 0.5 * (np.asarray(R, dtype=np.float64) + np.asarray(R, dtype=np.float64).T)
    eigvals, eigvecs = np.linalg.eigh(R)
    eigvals = np.maximum(eigvals, 0.0)
    proj_sq = (eigvecs.T @ z) ** 2

    def neg_loglik(s: float) -> float:
        d = (1.0 - s) * eigvals + s
        d = np.maximum(d, 1e-12)
        return 0.5 * float(np.sum(np.log(d) + proj_sq / d))

    res = minimize_scalar(neg_loglik, bounds=(s_min, s_max), method="bounded")
    return float(res.x)


def regularize_ld(R: np.ndarray, s: float) -> np.ndarray:
    """Ensure PSD regularized LD matrix R_reg = (1-s)R + sI with unit diagonal."""
    R = 0.5 * (R + R.T)
    eigvals, eigvecs = np.linalg.eigh(R)
    eigvals = np.maximum(eigvals, 0.0)
    R_psd = (eigvecs * eigvals) @ eigvecs.T
    # Rescale correlation diagonal back to 1 if clipped
    diag = np.sqrt(np.maximum(np.diag(R_psd), 1e-12))
    R_psd = R_psd / np.outer(diag, diag)
    R_reg = (1.0 - s) * R_psd + s * np.eye(len(R), dtype=np.float64)
    R_reg = 0.5 * (R_reg + R_reg.T)
    np.fill_diagonal(R_reg, 1.0)
    return R_reg


def _ser_logbf(betahat: np.ndarray, s2: np.ndarray, V: float) -> np.ndarray:
    if V <= 1e-12:
        return np.zeros_like(betahat)
    return 0.5 * np.log(s2 / (V + s2)) + 0.5 * (betahat ** 2 / s2) * (V / (V + s2))


def _single_effect_regression(
    Xtr: np.ndarray,
    d: np.ndarray,
    sigma2: float,
    prior_weights: np.ndarray,
    V_init: float,
    estimate_prior_variance: bool = True,
):
    """Exact Single-Effect Regression (SER) with custom prior_weights pi."""
    p = len(Xtr)
    betahat = Xtr / d
    s2 = sigma2 / d
    log_pi = np.log(np.maximum(prior_weights, 1e-300))

    def ser_lbf_model(V: float) -> float:
        lbf = _ser_logbf(betahat, s2, V)
        return float(logsumexp(log_pi + lbf))

    if estimate_prior_variance:
        # Optimize log(V) on [log(1e-8), log(10.0)] and also compare against V=0 (null)
        res = minimize_scalar(
            lambda logV: -ser_lbf_model(float(np.exp(logV))),
            bounds=(np.log(1e-8), np.log(10.0)),
            method="bounded",
        )
        V_opt = float(np.exp(res.x))
        lbf_opt = -float(res.fun)
        lbf_zero = ser_lbf_model(0.0)  # = 0.0
        if lbf_opt <= lbf_zero + 1e-7:
            V = 0.0
        else:
            V = V_opt
    else:
        V = float(V_init)

    lbf = _ser_logbf(betahat, s2, V)
    lbf_model = float(logsumexp(log_pi + lbf))
    log_alpha = log_pi + lbf - lbf_model
    alpha = np.exp(log_alpha)
    alpha /= alpha.sum()

    if V <= 1e-12:
        mu = np.zeros(p, dtype=np.float64)
        mu2 = np.zeros(p, dtype=np.float64)
    else:
        post_var = 1.0 / (1.0 / s2 + 1.0 / V)
        mu = (post_var / s2) * betahat
        mu2 = post_var + mu ** 2

    # KL divergence contribution for exact ELBO:
    # -KL(q_l || p_l) = lbf_model + (1 / (2*sigma2)) * sum_j alpha_j * (d_j * mu2_j - 2 * Xtr_j * mu_j)
    # (Wang et al. 2020 Appendix B exact SER KL identity)
    neg_kl = lbf_model + (0.5 / sigma2) * float(np.sum(alpha * (d * mu2 - 2.0 * Xtr * mu)))
    return alpha, mu, mu2, V, lbf_model, neg_kl


def susie_rss(
    z: np.ndarray,
    R: np.ndarray,
    n: float,
    L: int = 10,
    prior_weights: np.ndarray = None,
    s_reg: float = None,
    min_s_reg: float = 0.01,
    max_iter: int = 200,
    tol: float = 1e-5,
    coverage: float = 0.95,
    min_abs_corr: float = 0.5,
    scaled_prior_variance: float = 0.2,
    pve_adjust: bool = True,
):
    """Run exact Bayesian SuSiE-RSS on summary statistics (z, R, n) with optional prior weights."""
    z = np.asarray(z, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    p = len(z)
    assert R.shape == (p, p)

    if prior_weights is None:
        pi = np.full(p, 1.0 / p, dtype=np.float64)
    else:
        pi = np.asarray(prior_weights, dtype=np.float64)
        pi = np.maximum(pi, 1e-300)
        pi = pi / pi.sum()

    # Zou et al. (2022) PVE-adjusted z-scores for large effects
    if pve_adjust and n > 2:
        adj = (n - 1.0) / (z ** 2 + n - 2.0)
        z_eff = np.sqrt(adj) * z
    else:
        z_eff = z.copy()

    # Reference-panel LD regularization
    if s_reg is None:
        s_est = estimate_s_rss(z_eff, R, s_min=1e-4, s_max=0.99)
        s_used = max(s_est, min_s_reg)
    else:
        s_est = float(s_reg)
        s_used = float(s_reg)

    R_reg = regularize_ld(R, s_used)

    # Sufficient statistics for standardized X, y (var(y) = 1, diag(XtX) = n - 1)
    n1 = float(n - 1.0)
    XtX = n1 * R_reg
    Xty = np.sqrt(n1) * z_eff
    yty = n1
    d = np.diag(XtX).copy()
    sigma2 = 1.0  # Fixed residual variance = 1.0 (standard susie_rss with standardized y)

    alpha = np.full((L, p), 1.0 / p, dtype=np.float64)
    mu = np.zeros((L, p), dtype=np.float64)
    mu2 = np.zeros((L, p), dtype=np.float64)
    V = np.full(L, scaled_prior_variance, dtype=np.float64)
    neg_kl = np.zeros(L, dtype=np.float64)
    lbf_models = np.zeros(L, dtype=np.float64)

    # Running posterior mean b_bar = sum_l alpha_l * mu_l and XtX_b = XtX @ b_bar
    b_bar = np.zeros(p, dtype=np.float64)
    XtX_b = np.zeros(p, dtype=np.float64)

    elbo_trace = []
    converged = False
    for it in range(max_iter):
        for l in range(L):
            bl_old = alpha[l] * mu[l]
            b_bar_minus = b_bar - bl_old
            XtX_b_minus = XtX_b - XtX @ bl_old
            Xtr = Xty - XtX_b_minus

            a_l, m_l, m2_l, v_l, lbf_l, nkl_l = _single_effect_regression(
                Xtr=Xtr,
                d=d,
                sigma2=sigma2,
                prior_weights=pi,
                V_init=V[l],
                estimate_prior_variance=True,
            )
            alpha[l] = a_l
            mu[l] = m_l
            mu2[l] = m2_l
            V[l] = v_l
            lbf_models[l] = lbf_l
            neg_kl[l] = nkl_l

            bl_new = a_l * m_l
            b_bar = b_bar_minus + bl_new
            XtX_b = XtX_b_minus + XtX @ bl_new

        # Exact expected residual sum of squares ERSS:
        # E[||y - Xb||^2] = yty - 2 b_bar^T Xty + b_bar^T XtX b_bar + sum_l (sum_j alpha_lj d_j mu2_lj - bl^T XtX bl)
        # Note: sum_l (alpha_l * mu_l)^T XtX (alpha_l * mu_l) vs sum_j d_j alpha_lj mu2_lj
        var_term = 0.0
        for l in range(L):
            bl = alpha[l] * mu[l]
            var_term += float(np.sum(alpha[l] * d * mu2[l])) - float(bl @ (XtX @ bl))
        erss = yty - 2.0 * float(b_bar @ Xty) + float(b_bar @ XtX_b) + var_term
        elbo = -0.5 * n * np.log(2.0 * np.pi * sigma2) - (0.5 / sigma2) * erss + float(np.sum(neg_kl))
        elbo_trace.append(elbo)

        if it > 0 and abs(elbo_trace[-1] - elbo_trace[-2]) < tol:
            converged = True
            break

    # Posterior inclusion probabilities across non-zero effects (V_l > 0)
    active_l = np.where(V > 1e-9)[0]
    if len(active_l) == 0:
        pip = np.zeros(p, dtype=np.float64)
    else:
        pip = 1.0 - np.prod(1.0 - alpha[active_l], axis=0)

    # Extract purity-filtered credible sets (using raw unregularized |R| for purity check)
    absR = np.abs(R)
    credible_sets = []
    for l in active_l:
        order = np.argsort(-alpha[l])
        csum = np.cumsum(alpha[l][order])
        k = int(np.searchsorted(csum, coverage)) + 1
        k = min(k, p)
        idx = order[:k]
        subR = absR[np.ix_(idx, idx)]
        min_r = float(np.min(subR)) if len(idx) > 1 else 1.0
        med_r = float(np.median(subR[np.triu_indices(len(idx), k=1)])) if len(idx) > 1 else 1.0
        if min_r >= min_abs_corr:
            credible_sets.append({
                "effect_idx": int(l),
                "variants": idx.tolist(),
                "size": int(len(idx)),
                "coverage": float(csum[k - 1]),
                "min_abs_corr": min_r,
                "median_abs_corr": med_r,
                "V": float(V[l]),
                "lbf": float(lbf_models[l]),
            })

    return {
        "pip": pip,
        "alpha": alpha,
        "mu": mu,
        "V": V,
        "active_effects": active_l.tolist(),
        "credible_sets": credible_sets,
        "elbo": float(elbo_trace[-1]),
        "elbo_trace": elbo_trace,
        "converged": converged,
        "n_iter": len(elbo_trace),
        "s_est": float(s_est),
        "s_used": float(s_used),
    }
