

# Standard Library
import pandas as pd
import numpy as np
import logging
from scipy.stats import binned_statistic as binstat
from scipy.stats import chi2 as chi2_dist
from scipy.special import erfinv

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)  # Set to DEBUG for detailed output


def predict_counts(null_counts, eff_ij, f_norm, fJ):
    """Expected counts in each observed-z bin for a rate fJ given in each true-z bin.

    eff_ij[i, j] is the fraction of events generated in true-z bin i that are selected in observed-z bin j, so the
    rate (and null_counts) belong on the true-z axis and the sum over i moves events into observed bins:
        E_j = f_norm_j * sum_i null_counts_i * fJ_i * eff_ij
    """
    return f_norm * ((null_counts * fJ) @ eff_ij)


def binned_rate_denominator(null_counts, N_gen, eff_ij, f_norm):
    """Factor D_j that turns the counts observed in bin j into a rate, rate_j = n_j / D_j, for plotted rate points.

        D_j = f_norm_j * sum_i N_gen_i * eff_ij / R_sim(z_j),    R_sim = N_gen / null_counts
    This uses the simulated rate to correct for migration between bins, so it is not used in the rate fit itself
    (see predict_counts). Bins with no generated events give NaN.
    """
    null_counts, N_gen = np.asarray(null_counts, dtype=float), np.asarray(N_gen, dtype=float)
    inverse_sim_rate = np.divide(null_counts, N_gen, out=np.full_like(N_gen, np.nan), where=N_gen > 0)
    return predict_counts(N_gen, eff_ij, f_norm, 1.0) * inverse_sim_rate


def calc_var_predict(null_counts, eff_ij, f_norm, x, zJ, rate_function, N_gen=None):
    """Poisson variance of the predicted counts from the finite denominator (null) simulation.

    With null_i = N_gen_i / R_sim_i and M_ij = N_gen_i * eff_ij selected sim events (Poisson),
        E_j = f_j sum_i M_ij fJ_i / R_sim_i  ->  Var(E_j) = f_j^2 sum_i (null_i^2 / N_gen_i) fJ_i^2 eff_ij,
    i.e. sum_i n_obs,ij r_i^2 f^2 with r_i = fJ_i / R_sim_i (paper eq. for sigma^2(n_predict)).
    Before 2026-12-14 this used null_i in place of null_i^2 / N_gen_i, which is too small by a factor R_sim
    (~2e-5), so the denominator noise was effectively left out. N_gen=None keeps that old (wrong) behaviour
    with a warning, for callers that have not been updated.
    """
    fJ = rate_function(zJ, x)
    if N_gen is None:
        logger.warning("calc_var_predict called without N_gen: using the old variance, which is too small "
                       "by a factor R_sim. Pass N_gen.")
        return predict_counts(null_counts, eff_ij, f_norm**2, fJ**2)
    null_counts, N_gen = np.asarray(null_counts, dtype=float), np.asarray(N_gen, dtype=float)
    w2 = np.divide(null_counts**2, N_gen, out=np.zeros_like(N_gen), where=N_gen > 0)
    return predict_counts(w2, eff_ij, f_norm**2, fJ**2)


def chi2(x, null_counts, f_norm, z_centers, eff_ij, n_data, rate_function, x0=None, cov_sys=0, x_ref=None,
         debug=False, N_gen=None):
    """chi2 of the observed counts n_data against the model counts at parameters x.

    The statistical variance of each bin is taken from the MODEL evaluated at a reference point x_ref, held fixed
    while x varies (iteratively reweighted least squares). Re-minimizing with x_ref set to the previous best fit
    until it stops changing (see runner._irls_minimize) converges to the Poisson maximum-likelihood solution.
    The previous version used the observed counts (var_data = n_data, Neyman chi2), which up-weights downward
    fluctuations and biased the power-law coverage fits (alpha low, beta high).

    x_ref=None evaluates the variance at x itself (Pearson chi2); pass the best fit as x_ref for chi2 maps and
    profile/marginal scans so they share the fit's weights. Because the covariance does not depend on x at fixed
    x_ref, there is no log-determinant term. x0 is unused and kept for call compatibility.
    """
    zJ = z_centers
    fJ = rate_function(zJ, x)
    Ei = predict_counts(null_counts, eff_ij, f_norm, fJ)

    x_ref = x if x_ref is None else x_ref
    fJ_ref = rate_function(zJ, x_ref)
    E_ref = predict_counts(null_counts, eff_ij, f_norm, fJ_ref)
    var_data = np.clip(E_ref, 1e-3, None)  # Poisson variance of the expected counts
    var_predict = calc_var_predict(null_counts, eff_ij, f_norm, x_ref, zJ, rate_function, N_gen=N_gen)

    cov_stat = np.diag(var_data + var_predict)
    if cov_sys is None:
        cov_sys = 0
    cov = cov_stat + cov_sys

    inv_cov = np.linalg.pinv(cov)
    resid_vector = n_data - Ei
    chi_squared = resid_vector.T @ inv_cov @ resid_vector

    if np.isnan(chi_squared):
        logger.error("Chi-squared is NaN. Check inputs and calculations.")
        logger.error(f"x: {x}, x_ref: {x_ref}")
        logger.error(f"var_data: {var_data}, var_predict: {var_predict}")
        raise ValueError("Chi-squared calculation resulted in NaN.")

    return chi_squared

#     inv_cov = np.linalg.pinv(cov)

#     resid_vector = n_data - Ei

#     chi_squared = resid_vector.T @ inv_cov @ resid_vector

#     # This is the X^2 contribution for each z bin. It has ALREADY been squared.
#     # This is what scipy.optimize.minimize needs.

#     # Now we calculate the Gaussian normalization term.
#     var_predict_x0 = calc_var_predict(null_counts, eff_ij, f_norm, x0, zJ, rate_function)
#     logger.debug(f"x: {x}, x0: {x0}")
#     print(f"x: {x}, x0: {x0}")
#     #logger.debug(f"var_predict: {var_predict}, var_predict_x0: {var_predict_x0}")
#     #log_argument = np.sqrt(var_predict / var_predict_x0)
#     #log_argument_quadrature_summed = np.sqrt(np.sum(log_argument**2))

#     #num = np.sqrt(np.sum(var_predict))
#     #denom = np.sqrt(np.sum(var_predict_x0))
#     #gauss_norm = 2 * np.log(num / denom)

#     num = np.sqrt(var_predict)
#     denom = np.sqrt(var_predict_x0)



#    # print("###############################################")
#     #print("x:", x, "x0:", x0)
#     #logger.debug("num: " + str(num))
#     #logger.debug("denom: " + str(denom))
#     #logger.debug("Num / Denom:" + str(num / denom))
#     gauss_norm = 2 * np.log(num / denom)
#     gauss_norm[np.where((denom == 0) & (num == 0))] = 0  # If both are zero, set to zero.
#     #logger.debug("gauss_norm:" + str(gauss_norm))
#     gauss_norm = np.sum(gauss_norm)
#     #logger.debug("gauss_norm summed:" + str(gauss_norm))
#     #logger.debug("chi sq alone:" + str(chi_squared))

#     chi_squared += np.sum(gauss_norm)
#     #logger.debug("chi sq with gauss norm:" + str(chi_squared))

#     if debug:
#         #logger.debug(f"Ei: {Ei}")
#         logger.debug(f"var_data: {var_data}")
#         logger.debug(f"var_predict: {var_predict}")
#         logger.debug(f"cov stat diag: {np.diag(cov_stat)}")
#         #logger.debug(f"resid_vector: {resid_vector}")
#         #logger.debug(f"cov_stat: {cov_stat}")
#         #logger.debug(f"cov_sys: {cov_sys}")
#         #logger.debug(f"cov: {cov}")
#         #logger.debug(f"Chi-squared: {chi_squared}")

#     if np.isnan(chi_squared):
#         logger.error("Chi-squared is NaN. Check inputs and calculations.")
#         logger.error(f"x: {x}, x0: {x0}")
#         logger.error(f"var_predict: {var_predict}, var_predict_x0: {var_predict_x0}")
#         logger.error(f"num: {num}, denom: {denom}, gauss_norm: {gauss_norm}")
#         raise ValueError("Chi-squared calculation resulted in NaN.")

    #return chi_squared

# def chi2(x, null_counts, f_norm, z_centers, eff_ij, n_data, rate_function, cov_sys=0, debug=True):

#     zJ = z_centers
#     fJ = rate_function(zJ, x)
#     Ei = np.sum(null_counts * eff_ij * f_norm * fJ, axis=0)

#     var_data = n_data
#     var_predict = calc_var_predict(null_counts, eff_ij, f_norm, x, zJ, rate_function)

#     cov_stat = np.diag(var_data + var_predict)
#     if cov_sys is None:
#         cov_sys = 0
#     cov = cov_stat + cov_sys

#     inv_cov = np.linalg.pinv(cov)
#     resid_vector = n_data - Ei
#     chi_squared = resid_vector.T @ inv_cov @ resid_vector

#     # Gaussian normalization term: ln(det(Sigma(x))), using the FULL
#     # covariance matrix (including any off-diagonal cov_sys terms).
#     sign, logdet = np.linalg.slogdet(cov)
#     if sign <= 0:
#         logger.error(f"cov matrix is not positive definite at x={x} (sign={sign}); "
#                       "this usually means cov_sys is being applied in a way that makes "
#                       "the total covariance singular or indefinite.")
#         raise ValueError("Non-positive-definite covariance matrix in chi2 normalization term.")

#     chi_squared += logdet

#     if np.isnan(chi_squared):
#         logger.error("Chi-squared is NaN. Check inputs and calculations.")
#         logger.error(f"x: {x}")
#         logger.error(f"var_predict: {var_predict}, logdet: {logdet}")
#         raise ValueError("Chi-squared calculation resulted in NaN.")

#     return chi_squared

# def chi2(x, null_counts, f_norm, z_centers, eff_ij, n_data, rate_function, x0, cov_sys=0, debug=False):
#     zJ = z_centers
#     fJ = rate_function(zJ, x)
#     Ei = np.sum(null_counts * eff_ij * f_norm * fJ, axis=0)
#     var_data = n_data
#     var_predict = calc_var_predict(null_counts, eff_ij, f_norm, x, zJ, rate_function)

#     cov_stat = np.diag(var_data + var_predict)
#     if cov_sys is None:
#         cov_sys = 0
#     cov = cov_stat + cov_sys

#     inv_cov = np.linalg.pinv(cov)
#     resid_vector = n_data - Ei
#     chi_squared = resid_vector.T @ inv_cov @ resid_vector

#     # ln det(Cov(x)) -- correct normalization when Cov itself depends on x
#     sign, logdet = np.linalg.slogdet(cov)
#     chi_squared += logdet

#     return chi_squared

def calculate_covariance_matrix_term(sys_func, sys_params, z_bins, *args, fiducial=None, return_deltas=False):
    # Calculate covariance matrix term for a given systematic function and its parameters
    # sys_func should be a function that takes sys_params and returns expected counts
    # args are additional arguments needed for sys_func.
    # fiducial is the nominal counts that the shifts are measured from. If None, the first entry of sys_params is
    # taken as the nominal, so only leave it out if that is true.
    # If return_deltas, return (C_ij, deltas, fiducial, weight) instead of C_ij, where deltas[k] is the shift in counts
    # per bin for sys_params[k], measured from fiducial, so that C_ij = weight * sum_k outer(deltas[k], deltas[k]).
    logger.info("Calculating Covariance Matrix Term...")
    expected_counts = []
    for i, param in enumerate(sys_params):
        expected_counts.append(sys_func(param, *args))

    if fiducial is None:
        fiducial = expected_counts[0]
    C_ij = np.zeros((len(fiducial), len(fiducial)))
    for E in expected_counts:
        # One of the sys_params is the nominal itself (zero shift), hence the -1.
        C_ij += np.outer(E - fiducial, E - fiducial) * 1/(len(sys_params)-1)

    var = np.diag(C_ij)
    denominator = np.outer(np.sqrt(var), np.sqrt(var))
    denominator[denominator == 0] = 1  # Avoid division by zero

    if return_deltas:
        return C_ij, np.array(expected_counts) - fiducial, fiducial, 1/(len(sys_params)-1)
    return C_ij


# Allowed values of FIT_OPTIONS: BIAS_CORRECTION in the config. The first one is the default.
#   kappa      : scale the simulated CC in each z bin so that the simulated P_Ia distribution matches the data's
#   sim_purity : take the CC-to-Ia ratio of the simulation as it is (the method used before 2026-12-17)
BIAS_CORRECTION_METHODS = ("kappa", "sim_purity")


def scone_bias_correction(n_sim_ia_pass, n_sim_all_pass, kappa=1.0):
    """Bias correction B per observed-z bin: the factor that multiplies the data counts passing the P_Ia cut.

        B  =  N_sim(Ia, pass) / [ N_sim(Ia, pass) + kappa * N_sim(CC, pass) ]        pass: P_Ia > thresh

    kappa is the CC-to-Ia ratio of the data divided by that of the simulation (see fit_kappa). kappa = 1 gives the
    purity of the simulation, N_sim(Ia, pass) / N_sim(all, pass). B = 1 in bins where no simulated SNe pass."""
    n_sim_ia_pass = np.asarray(n_sim_ia_pass, dtype=float)
    n_sim_all_pass = np.asarray(n_sim_all_pass, dtype=float)
    # All simulated SNe that pass and aren't Ia are the CC that leak through the cut
    n_sim_cc_pass = n_sim_all_pass - n_sim_ia_pass
    # Denominator of B: everything passing the cut, once the CC are scaled to the level seen in the data
    n_scaled_pass = n_sim_ia_pass + kappa * n_sim_cc_pass
    return np.divide(n_sim_ia_pass, n_scaled_pass, out=np.ones_like(n_scaled_pass), where=n_scaled_pass > 0)


def p_ia_histogram(z, p_ia, z_bins, n_p_bins=10):
    """Number of SNe per (observed-z bin, P_Ia bin), shape (len(z_bins) - 1, n_p_bins). The P_Ia bins have equal
    width from 0 to 1. SNe without a SCONE prediction (P_Ia = NaN or -9) are left out."""
    # P_Ia is binned as -P_Ia, with the edges flipped to match. np.histogram2d bins include their lower edge, so this
    # makes the P_Ia bins include their upper edge instead, like the cut P_Ia > thresh.
    flipped_edges = -np.linspace(0, 1, n_p_bins + 1)[::-1]
    counts, _, _ = np.histogram2d(np.asarray(z, dtype=float), -np.asarray(p_ia, dtype=float),
                                  bins=[np.asarray(z_bins, dtype=float), flipped_edges])
    # Flip back, so that the P_Ia bins run from 0 to 1
    return counts[:, ::-1]


def fit_kappa(n_ia, n_cc, n_data, max_iter=100):
    """Fit kappa, the scaling of the simulated CC that makes the simulated P_Ia distribution match the data's, in one
    observed-z bin.

    n_ia, n_cc and n_data are the counts N_sim(Ia, k), N_sim(CC, k) and N_data(k) per P_Ia bin k, passing and failing
    the P_Ia cut. It is a weighted least squares fit:

                                   [ N_data(k) - A * ( N_sim(Ia, k) + kappa * N_sim(CC, k) ) ]^2
        (A, kappa) = argmin sum_k  -------------------------------------------------------------
                                                            sigma_k^2

    A is the overall data-to-simulation scale. It is not used afterwards, because it cancels in the bias correction.
    sigma_k^2 is the Poisson variance of the data, using the expected counts (the observed ones would give too much
    weight to bins that fluctuate low), plus that of the finite simulation:

        sigma_k^2  =  A * [ N_sim(Ia, k) + kappa * N_sim(CC, k) ]  +  A^2 * [ N_sim(Ia, k) + kappa^2 * N_sim(CC, k) ]

    For a fixed sigma_k the solution is, with I = N_sim(Ia, k), C = N_sim(CC, k), D = N_data(k) and
    S_XY = sum_k X_k * Y_k / sigma_k^2,

                  S_II * S_CD - S_IC * S_ID                  S_CC * S_ID - S_IC * S_CD
        kappa  =  -------------------------          A  =  -------------------------
                  S_CC * S_ID - S_IC * S_CD                   S_II * S_CC - S_IC^2

    sigma_k depends on A and kappa, so the two steps are repeated until kappa stops changing. With only two P_Ia bins
    (pass and fail), kappa is the one that makes the simulated fail-to-pass ratio equal to the data's.

    kappa can be negative by chance, if fewer SNe fail the cut than expected from the Ia alone. It is not clipped,
    since that would bias the average. Returns kappa = 1 (the simulation as it is) if the bin can't constrain it.
    """
    I, C, D = (np.asarray(x, dtype=float) for x in (n_ia, n_cc, n_data))
    # Without simulated Ia, simulated CC or data there is nothing to fit
    if I.sum() <= 0 or C.sum() <= 0 or D.sum() <= 0:
        return 1.0
    # Skip P_Ia bins with no simulated SNe: the model is zero there for any kappa
    has_sim = (I + C) > 0
    I, C, D = I[has_sim], C[has_sim], D[has_sim]

    # Starting point: the simulation as it is, scaled to the number of SNe in the data
    kappa = 1.0
    A = D.sum() / (I + C).sum()
    for _ in range(max_iter):
        # sigma_k^2 for the current A and kappa. A negative kappa can't be used for a variance, so it counts as 0 here
        k_var = max(kappa, 0.0)
        var_data = A * (I + k_var * C)
        var_sim = A**2 * (I + k_var**2 * C)
        # Tiny floor, to avoid dividing by zero in bins that only have simulated CC when kappa <= 0
        var = np.maximum(var_data + var_sim, 1e-3 * A * (I + C))

        # The weighted sums S_XY = sum_k X_k * Y_k / sigma_k^2
        S_II, S_CC, S_IC = np.sum(I * I / var), np.sum(C * C / var), np.sum(I * C / var)
        S_ID, S_CD = np.sum(I * D / var), np.sum(C * D / var)

        # Determinant of the 2x2 system. It is zero if Ia and CC have the same P_Ia distribution, e.g. when all of
        # them are in one P_Ia bin. Data can't tell them apart then.
        det = S_II * S_CC - S_IC**2
        if det <= 1e-10 * S_II * S_CC:
            return 1.0
        # Best-fit scales of the Ia (A) and of the CC (A * kappa) for this sigma_k
        A_new = (S_CC * S_ID - S_IC * S_CD) / det
        A_kappa_new = (S_II * S_CD - S_IC * S_ID) / det
        # No Ia in the best fit: the CC-to-Ia ratio is undefined
        if A_new <= 0:
            return 1.0

        # Their ratio is kappa. Stop once neither parameter changes any more
        kappa_new = A_kappa_new / A_new
        converged = np.isclose(kappa_new, kappa, rtol=1e-8, atol=1e-10) and np.isclose(A_new, A, rtol=1e-8)
        A, kappa = A_new, kappa_new
        if converged:
            break
    else:
        logger.debug(f"fit_kappa did not converge in {max_iter} iterations; using kappa = {kappa}")
    return kappa


def kappa_per_z_bin(sim_ia_hist, sim_cc_hist, data_hist):
    """fit_kappa for every observed-z bin. Inputs are p_ia_histogram outputs."""
    return np.array([fit_kappa(i, c, d) for i, c, d in zip(sim_ia_hist, sim_cc_hist, data_hist)])


def rescale_CC_for_cov(rescale_vals_and_seeds, PROB_THRESH, index, survey, datasets, z_bins, cheat,
                       bias_correction=BIAS_CORRECTION_METHODS[0]):
    """Decontaminated counts after scaling the number of simulated CC of each type by rescale_vals_and_seeds[:-1] (the
    last entry is the random seed). bias_correction is one of BIAS_CORRECTION_METHODS. With "kappa", kappa is refitted
    to the rescaled CC, so only changes in the mix of CC types matter, not their total number."""
    if cheat:
        datasets[f"{survey}_DATA_ALL_{index}"] = datasets[f"{survey}_DATA_IA_{index}"]
        n_data = datasets[f"{survey}_DATA_ALL_{index}"].z_counts(z_bins)
    else:
        rescale_vals = rescale_vals_and_seeds[:-1]
        seed = int(rescale_vals_and_seeds[-1])
        # The last entry is the seed for reproducibility.
        sim_IA = datasets[f"{survey}_SIM_IA"]
        sim_CC_df_no_cut = datasets[f"{survey}_SIM_CC"].df
        types = sim_CC_df_no_cut.TYPE.unique()

        # Separate the CC SNe by type
        sim_CC_sep_on_type = [sim_CC_df_no_cut[sim_CC_df_no_cut.TYPE == t] for t in types]
        # Resample each type according to the rescale values
        sizes = np.array([len(df) for df in sim_CC_sep_on_type])
        new_sizes = np.round(sizes * rescale_vals, decimals=0).astype(int)
        new_CC_sep_on_type = [sim_CC_sep_on_type[i].sample(n=new_sizes[i], replace=True, random_state=seed)
                              for i in range(len(types))]
        new_sim_CC_df = pd.concat(new_CC_sep_on_type)

        # Now apply the probability cut. This is doing the CC decontamination.
        scone_col_name = datasets[f"{survey}_SIM_CC"].scone_col
        cc_scone_col = new_sim_CC_df[scone_col_name]
        new_sim_CC_df_cut = new_sim_CC_df[cc_scone_col > PROB_THRESH]
        sim_IA_df_cut = sim_IA.df[sim_IA.df[sim_IA.scone_col] > PROB_THRESH]
        temp_sim_all_df = pd.concat([new_sim_CC_df_cut, sim_IA_df_cut])
        temp_sim_all_cut_counts = binstat(temp_sim_all_df[datasets[f"{survey}_SIM_CC"].z_col],
                                          temp_sim_all_df[datasets[f"{survey}_SIM_CC"].z_col],
                                          statistic="count", bins=z_bins)[0]
        # Finally do the bias correction as in CC decontam in the main analysis.
        data = datasets[f"{survey}_DATA_ALL_{index}"]
        kappa = 1.0
        if bias_correction == "kappa":
            z_col = datasets[f"{survey}_SIM_CC"].z_col
            kappa = kappa_per_z_bin(p_ia_histogram(sim_IA.df[sim_IA.z_col], sim_IA.prob_scone(), z_bins),
                                    p_ia_histogram(new_sim_CC_df[z_col], cc_scone_col, z_bins),
                                    p_ia_histogram(data.df[data.z_col], data.prob_scone(), z_bins))
        n_data = data.z_counts(z_bins, prob_thresh=PROB_THRESH)
        n_data *= scone_bias_correction(sim_IA.z_counts(z_bins, prob_thresh=PROB_THRESH), temp_sim_all_cut_counts,
                                        kappa)

    return n_data


def power_law(z, x):
    alpha, beta = x
    return alpha * (1 + z)**beta


def turnover_power_law(z, x):
    try:
        alpha1, beta1, alpha2, beta2 = x
    except ValueError:
        raise ValueError("Expected 4 parameters for turnover_power_law: alpha1, beta1, alpha2, beta2, got {}".format(x))
    z_turn = 1
    fJ = np.where(z < z_turn,
                  alpha1 * (1 + z)**beta1,
                  alpha2 * (1 + z)**beta2)
    return fJ


def turnover_power_law_forced_cty(z, x):
    alpha1, beta1, beta2 = x
    z_turn = 1
    alpha2 = alpha1 * (1 + z_turn)**(beta1 - beta2) # Ensure continuity at z_turn
    fJ = np.where(z < z_turn,
                  alpha1 * (1 + z)**beta1,
                  alpha2 * (1 + z)**beta2)
    return fJ


def non_parametric_histogram(z, x):
    return x


import astropy.cosmology as cosmo
cosmology = cosmo.LambdaCDM(H0=70, Om0=0.3, Ode0=0.7)
_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # np.trapz is gone in newer NumPy


def bin_average_nodes(z_bins, cosmo=None, n_nodes=8):
    """Gauss-Legendre nodes and normalized weights for averaging a smooth rate over each z bin with the weight
    w = dV/dz / (1+z) (the weight SNANA generates with, and that calculate_null_counts averages the sim rate with):
        <R>_i = sum_k weights[i, k] * R(nodes[i, k])
    Returns nodes, weights of shape (n_bins, n_nodes). Not for rates with steps inside a bin (use a fine grid)."""
    cosmo = cosmology if cosmo is None else cosmo
    z_bins = np.asarray(z_bins, dtype=float)
    x, gl_w = np.polynomial.legendre.leggauss(n_nodes)
    lo, hi = z_bins[:-1, None], z_bins[1:, None]
    nodes = 0.5 * (hi - lo) * x[None, :] + 0.5 * (hi + lo)
    w = gl_w[None, :] * cosmo.differential_comoving_volume(nodes.ravel()).value.reshape(nodes.shape) / (1 + nodes)
    return nodes, w / w.sum(axis=1, keepdims=True)


def bin_averaged_rate(rate_function, z_bins_list, cosmo=None, n_nodes=8):
    """Wrap rate_function(z, x) so it returns the bin-averaged rate <R>_i (see bin_average_nodes) for every bin of
    every survey in z_bins_list (a list of bin-edge arrays, one per survey, concatenated in that order, as the fit's
    z_centers are). The z argument must be those bin centres and is otherwise ignored. Needed because the null counts
    are N_gen / <R_sim>_i, so the model rate they multiply must be the same kind of bin average."""
    parts = [bin_average_nodes(zb, cosmo, n_nodes) for zb in z_bins_list]
    nodes = np.concatenate([p[0] for p in parts])
    weights = np.concatenate([p[1] for p in parts])
    centers = np.concatenate([0.5 * (np.asarray(zb)[1:] + np.asarray(zb)[:-1]) for zb in z_bins_list])

    def averaged(z, x):
        z = np.atleast_1d(np.asarray(z, dtype=float))
        if z.shape != centers.shape or not np.allclose(z, centers):
            raise ValueError("bin_averaged_rate must be called with the fit's bin centres")
        r = np.asarray(rate_function(nodes.ravel(), x), dtype=float).reshape(nodes.shape)
        return np.sum(r * weights, axis=1)

    return averaged


def calculate_null_counts(z_bins, z_centers, N_gen=None, true_rate_function=None, rate_params=None,
                          time=None, solid_angle=None, cosmo=None, bin_integrate=True, n_sub=2001):
    """Calculate the number of expected counts for 1 SN / Mpc^3 / yr over the survey volume and time.

    null_i = N_gen_i / <R_sim>_i, where <R_sim>_i is the simulated rate averaged over true-z bin i with the weight
    SNANA generates with, w = dV/dz / (1+z):  <R_sim>_i = int R_sim w dz / int w dz.

    bin_integrate=False uses the rate at the bin centre instead, <R_sim>_i -> R_sim(z_centre_i) (the old behaviour).
    That is only right if R_sim is linear across each bin. It fails badly when R_sim has a step inside a bin: the
    POWERLAW2 Ia rate of the Roman/hourglass denominators drops ~5% at z = 1, which put a 3.8% error into the
    0.92-1.07 bin and biased the prompt-fraction (fP, eta_Ia) fit (2026-12-13, 20 CFM_HG2_PROMPT_WITHSYS realizations).
    """

    # Method 1, stupid method, divide N_gen by true rate.
    logging.debug("Ngen is {}, true_rate_function is {}, rate_params is {}".format(N_gen, true_rate_function, rate_params))
    if all(v is not None for v in [N_gen, true_rate_function, rate_params]):
        # check if rate_params is a string (file path) or not

        logging.debug(f"Calculating null counts using N_gen and true_rate_function with rate_params: {rate_params}")
        if not isinstance(rate_params, str):
            logging.debug(f"Using rate parameters directly: {rate_params}")

            def sim_rate(z):
                return true_rate_function(np.asarray(z, dtype=float), rate_params)
        else:
            # open the file
            logging.debug(f"Reading rate parameters from file: {rate_params}")
            df = pd.read_csv(rate_params, comment="#", header=None, names=["z", "rate"],
                             sep=r"[\s,]+", engine="python")  # whitespace- or comma-delimited

            def sim_rate(z):
                return np.interp(z, df["z"], df["rate"])

        if bin_integrate:
            cosmo = cosmology if cosmo is None else cosmo
            z_bins = np.asarray(z_bins, dtype=float)
            fJ = np.empty(len(z_bins) - 1)
            for i, (lo, hi) in enumerate(zip(z_bins[:-1], z_bins[1:])):
                z = np.linspace(lo, hi, n_sub)
                w = cosmo.differential_comoving_volume(z).value / (1 + z)
                fJ[i] = _trapezoid(sim_rate(z) * w, z) / _trapezoid(w, z)
        else:
            fJ = sim_rate(z_centers)
        total_counts = N_gen / fJ

        return np.array(total_counts)


def chi2_to_sigma(chi2_diff, dof):
    """Convert chi2 difference to sigma level."""
    # Get p-value from chi2 difference:
    # That's 1 minus the integral of the chi2 distribution from 0 to chi2_diff
    p_value = 1 - chi2_dist.cdf(chi2_diff, dof)

    # Solve for x sigma in terms of p-value:
    # 2 * p = 1 - erf(x / sqrt(2))
    # erf(x / sqrt(2)) = 1 - 2 * p
    # x / sqrt(2) = erfinv(1 - 2 * p)
    # x = sqrt(2) * erfinv(1 - 2 * p)

    sigma = np.sqrt(2) * erfinv(1 - 2 * p_value)
    return sigma


def mean_of_correlated_errors(xj, Cj):
    """ Given a list of n dimensional data vectors (xj) and each n by n covariance matrix (Cj),
    calculate the mean of the data vectors taking into account the correlations.

    xj : list of np.ndarray
        List of n-dimensional data vectors.
    Cj : list of np.ndarray
        List of n by n covariance matrices corresponding to each data vector.

    Returns:
    mean : np.ndarray
        The mean of the data vectors considering the correlations.
    mean_cov : np.ndarray
        The covariance matrix of the mean.
    """
    # Mj = []
    # for C in Cj:
    #     inv_term = (np.sum(np.diag(C) ** -1))**-1
    #     main_diag_only = C * np.eye(C.shape[0], dtype=int)
    #     Mj.append(inv_term * main_diag_only)

    # a = np.zeros_like(xj[0])
    # for M_j in Mj:
    #     a += M_j @ xj[Mj.index(M_j)]

    # mean_cov =
    cov_combined = np.zeros_like(Cj[0])
    for C in Cj:
        cov_combined += np.linalg.inv(C)
    cov_combined = np.linalg.inv(cov_combined)

    logger.debug(f"Combined covariance matrix: {cov_combined}")

    mean = np.zeros_like(xj[0])
    for x, C in zip(xj, Cj):
        mean += np.linalg.inv(C) @ x
    mean = cov_combined @ mean
    logger.debug(f"Weighted mean: {mean}")

    return mean, cov_combined