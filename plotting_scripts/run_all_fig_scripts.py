import copy
import glob
import logging
import os
import re
import pathlib
import subprocess
import sys
import numpy as np
import yaml
import matplotlib
import pandas as pd
from matplotlib import pyplot as plt
import time
from tests.test_sauron import sauron_coverage_scatterplot
from runner import LaurenNicePlots
from scipy.optimize import nnls
from runner import sauron_runner
from types import SimpleNamespace
sys.path.insert(0, str(pathlib.Path(__file__).parent))  # so latex_results is found however this is launched
import latex_results

from tests.test_sauron import (SDSS_ONLY_RATE_CONFIG, DES_ONLY_RATE_CONFIG, SDSS_PLUS_DES_COVERAGE_CONFIG,
                                SDSS_PLUS_DES_RATE_CONFIG)

config = yaml.safe_load(open(SDSS_PLUS_DES_COVERAGE_CONFIG, "r"))
print(config)
DES_DATALIKE_SIM = config["DES"]["DATA_IA"]["PATH"][0]
SDSS_DATALIKE_SIM = config["SDSS"]["DATA_ALL"]["PATH"][0] # Note that one of these is Ia and the other is all.
# is that right?
DES_SDSS_SHAREDBINS = "/home/colefmeldorf/sauron/tests/test_configs/test_config_master_SDSS_only_lowzbins.yml"

OUTPUT_DIR = pathlib.Path(__file__).parent / "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

POWER_LAW_DTD_CONFIG = "/home/colefmeldorf/sauron/tests/test_configs/test_config_all_CSFRS.yml"
APLUSB_CONFIG = "/home/colefmeldorf/sauron/tests/test_configs/test_config_AplusB_allCSFRs.yml"
# DES_DATALIKE_SIM = "/project2/rkessler/SURVEYS/" \
#     "ROMAN/USERS/cmeldorf/D5YR_RATEPZ_NEWCC_ANALYSIS/5_MERGE/MERGE_Dsys_DATADES_SIM_IA/output/" \
#     "PIP_D5YR_RATEPZ_NEWCC_SIM_NOMINAL_DATADESSIM_IA-0001/FITOPT000.FITRES.gz"
# SDSS_DATALIKE_SIM = "/project2/rkessler/SURVEYS/ROMAN/USERS/cmeldorf/CFM-SDSS-JH8/5_MERGE/"\
#     "MERGE_SDSSFIT_SDSS/output/PIP_CFM-SDSS-JH8_SDSS-0001/FITOPT000.FITRES.gz"
HOURGLASS_CONFIG = "/home/colefmeldorf/sauron/config_files/config_hourglass_photoz.yml"
HOURGLASS_PROMPT_CONFIG = "/home/colefmeldorf/sauron/config_files/config_hourglass_prompt.yml"
HOURGLASS_PROMPT_BINNED_CONFIG = "/home/colefmeldorf/sauron/config_files/config_hourglass_prompt_binned.yml"
# fig 14's config, but on every realization (DATA_ALL wildcard, as in the binned config)
HOURGLASS_PROMPT_ALLREAL_CONFIG = "/home/colefmeldorf/sauron/config_files/config_hourglass_prompt_allreal.yml"
# the DES+SDSS coverage config (fig 4/6) with a binned (non_parametric_histogram) rate
SDSS_PLUS_DES_COVERAGE_BINNED_CONFIG = ("/home/colefmeldorf/sauron/config_files/"
                                        "config_SDSS_uband_DES_SDSSMATCH_coverage_binned.yml")


def get_function_name():
    return sys._getframe(2).f_code.co_name


def fetch_from_path_and_check_new(path, starttime, caller):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    # check the file is new
    if os.path.getmtime(path) < starttime:
        raise RuntimeError(f"File is not new: {path}")
    else:
        print(f"Fetching {path}")
    # move to ./generated_figures
    generated_figures_dir = pathlib.Path(__file__).parent / "generated_figures"
    os.makedirs(generated_figures_dir, exist_ok=True)
    new_path = generated_figures_dir / os.path.basename(path)
    # Check that the new path isn't already existing
    if "summary_plot.png" in str(new_path):
        new_path = str(new_path).split(".png")[0] + "_" + caller + ".png"
        print(f"That path exists! Using {new_path} instead")

    os.rename(path, new_path)
    path = new_path
    return path


def run_a_cmd(config_path, files_to_get, extra_args=()):
    caller = get_function_name()
    print(f"Running command for {caller}")
    outpath_loc = caller + ".csv"
    starttime = time.time()
    outpath = OUTPUT_DIR / outpath_loc
    sauron_path = pathlib.Path(__file__).parent / "../sauron.py"
    cmd = ["python", str(sauron_path), str(config_path), "-o", str(outpath), "--prob_thresh", "0.5", "--plot", *extra_args]
    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {result.returncode}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    print(f"Successfully ran {get_function_name()}")
    for f in files_to_get:
        fetch_from_path_and_check_new(outpath / f, starttime, caller)

    return outpath


def load_dataframes_and_cut(config_file, survey, base_path_sim):

    files_input = yaml.safe_load(open(config_file, "r"))
    surveys = list(files_input.keys())
    if "FIT_OPTIONS" in surveys:
        surveys.remove("FIT_OPTIONS")
    print(f"Surveys found in config: {surveys}")
    try:
        base_path = files_input[survey]["DATA_ALL"]["PATH"]
    except:
        print(f"Could not find {survey} in config file {config_file}. Checking for a parent config file...")
        parent_config_path = files_input["PARENT_CONFIG"]
        try:
            parent_config = yaml.safe_load(open(parent_config_path, "r"))
        except Exception as e:
            parent_config_path = "/home/colefmeldorf/sauron/tests/test_configs/" + parent_config_path
            parent_config = yaml.safe_load(open(parent_config_path, "r"))
        print(f"Found parent config file: {parent_config_path}")

        base_path = parent_config[survey]["DATA_ALL"]["PATH"]

    if isinstance(base_path_sim, list):
        base_path_sim = base_path_sim[0]
    if isinstance(base_path, list):
        base_path = base_path[0]

    sim_df = pd.read_csv(base_path_sim, sep = r"\s+", comment="#")
    data_df = pd.read_csv(base_path, sep = r"\s+", comment="#")


    scone_cols = [c for c in data_df.columns if "PROB_SCONE" in c]
    if len(scone_cols) == 1:
        scone_col = scone_cols[0]
    else:
        raise ValueError(f"Could not find a unique PROB_SCONE column in the data, found: {scone_cols}.")

    data_df = data_df[data_df[scone_col] > 0.5]
    data_df = data_df[data_df["x1"] > -3]
    data_df = data_df[data_df["x1"] < 3]
    data_df = data_df[data_df["c"] > -0.3]
    data_df = data_df[data_df["c"] < 0.3]
    data_df = data_df[data_df["FITPROB"] > 0.001]
    sim_df = sim_df[sim_df["x1"] > -3]
    sim_df = sim_df[sim_df["x1"] < 3]
    sim_df = sim_df[sim_df["c"] > -0.3]
    sim_df = sim_df[sim_df["c"] < 0.3]
    sim_df = sim_df[sim_df["FITPROB"] > 0.001]

    return sim_df, data_df


def run_decontamination(config_path, survey):
    LaurenNicePlots()
    args = SimpleNamespace()
    args.config = config_path
    args.cheat_cc = False
    runner = sauron_runner(args)
    runner.z_bins = np.linspace(0.1, 1.0, 11)
    datasets, surveys = runner.unpack_dataframes()

    PROB_THRESH = 0.5

    pulls = []

    pulls = np.empty((50, len(runner.z_bins)-1))
    all_ntrue = np.empty((50, len(runner.z_bins)-1))
    all_ncalc = np.empty((50, len(runner.z_bins)-1))
    for i in range(50):
        index = i+1
        runner.fit_args_dict["z_bins"][survey] = runner.z_bins
        n_calc = runner.calculate_CC_contamination(PROB_THRESH, index, survey, debug=False)

        n_true = runner.datasets[f"{survey}_DATA_IA_{index}"].z_counts(runner.z_bins)
        residual = n_true - n_calc
        pull = residual / np.sqrt(n_true)

        pulls[i, :] = pull
        all_ntrue[i, :] = n_true
        all_ncalc[i, :] = n_calc

    pulls = np.array(pulls)

    mean_res = np.mean(all_ntrue - all_ncalc, axis=0)
    std_ntrue = np.std(all_ntrue, axis=0)
    z_centers = (runner.z_bins[:-1] + runner.z_bins[1:]) / 2
    plt.clf()


    plt.errorbar(z_centers, mean_res, yerr=std_ntrue/np.sqrt(50), fmt='o', label='True - Calculated CC Counts')
    plt.axhline(0, color='k', linestyle='--')
    plt.xlabel('Redshift')
    plt.ylabel('CC Counts')
    plt.legend()


def phot_redshift_plot(config_file, survey, base_path_sim):
    LaurenNicePlots()

    sim_df, data_df = load_dataframes_and_cut(config_file, survey, base_path_sim)
    if survey == "DES":
        bins = np.linspace(0.1, 0.9, 38)
    if survey == "SDSS":
        bins = np.linspace(0.05, 0.35, 19)
    lowbin = np.min(bins)
    hibin = np.max(bins)
    plt.figure(figsize = (16, 4))
    plt.subplot(1, 3, 1)
    try:
        a, _, _ , _= plt.hist2d(sim_df["SIM_ZCMB"], sim_df["zHD"], bins=(bins, bins), cmap = "Blues", label = "Sim")
    except Exception as e:
        for col in sim_df.columns:
            if "z" in col.lower():
                print(f"Found column in sim_df: {col}")

        raise ValueError(f"Error in plotting simulated data: {e}. Check that the columns 'SIM_ZCMB' and 'zHD' exist in the simulated dataframe.")
    plt.plot([lowbin, hibin], [lowbin, hibin], "k--")
    plt.xlabel("Simulated Redshift")
    plt.ylabel("Photometric Redshift")
    plt.title("Simulated Truth vs Recovered")
    plt.colorbar(label = "Counts")
    plt.subplot(1, 3, 2)
    plt.xlabel("Spectroscopic Redshift")
    b, _, _, _ = plt.hist2d(data_df["HOST_ZSPEC"], data_df["zHD"], bins=(bins, bins), cmap = "Reds", label = "Data")
    plt.plot([lowbin, hibin], [lowbin, hibin], "k--")
    plt.title("Data Spectroscopic vs Recovered")
    plt.colorbar(label = "Counts")
    plt.subplot(1, 3, 3)

    norm_factor = np.sum(a) / np.sum(b)
    normalized_a = a / norm_factor
    chi = (normalized_a - b) ** 2 / (normalized_a + b)
    chi[np.where((normalized_a + b) == 0)] = 0
    plt.imshow((b - normalized_a).T, origin = "lower", extent = [lowbin, hibin, lowbin, hibin], aspect = "auto", cmap = "seismic", vmin = -30, vmax = 30)
    # vmin = -np.max(np.abs(normalized_a-b)), vmax = np.max(np.abs(normalized_a-b)))
    plt.xlabel("Truth or Spectroscopic Redshift")
    # plt.ylabel("Recovered/phot redshift")
    plt.colorbar(label = "Data - Simulated Counts")
    plt.plot([lowbin, hibin], [lowbin, hibin], "k--")


    chi = (normalized_a - b) ** 2 / (normalized_a + b)
    chi = chi[np.where((normalized_a + b) != 0)]

    chi_2 = np.nansum((normalized_a - b) ** 2 / (normalized_a + b))

    plt.title("Data - Simulation")

    # Put the chi squared in a colored box in the bottom right corner
    props = dict(boxstyle="round", facecolor="white", alpha=0.8)
    # $\chi^2$ = {:.2f}\n
    plt.text(0.95, 0.05, r"Reduced $\chi^2$ = {:.2f}".format(chi_2 / (len(chi))),
    transform=plt.gca().transAxes, fontsize=10, verticalalignment="bottom", horizontalalignment="right", bbox=props)

    plt.subplots_adjust(wspace = 0.4)
    #plt.tight_layout()
    plt.suptitle("DES Photometric Redshift Performance Compared to Simulation", y = 1.02)
    generated_figures_dir = pathlib.Path(__file__).parent / "generated_figures"
    plt.savefig(generated_figures_dir / f"photometric_redshift_performance_{survey}.png", bbox_inches='tight')


def fetch_binned_rate_data(starttime):
    root_path = "/home/colefmeldorf/sauron/plots/"
    DES_root = "binned_rate"
    data_dict = {}
    for ext in ["_DES.npy", "_16_DES.npy", "_84_DES.npy", "_SDSS.npy", "_16_SDSS.npy", "_84_SDSS.npy"]:
        filepath = root_path + DES_root + ext
        # check that the file was made after starttime
        if os.path.exists(filepath):
            if os.path.getmtime(filepath) > starttime:
                data_dict[ext] = np.load(filepath)
            else:
                raise ValueError(f"File {filepath} is older than starttime")
        else:
            raise ValueError(f"Could not find {filepath}")

        print("EXT:", ext)
        print("values:", data_dict.get(ext, None))

    des_median = data_dict.get("_DES.npy", None)
    des_err = (data_dict.get("_84_DES.npy", None) - data_dict.get("_16_DES.npy", None)) / 2

    sdss_median = data_dict.get("_SDSS.npy", None)
    sdss_err = (data_dict.get("_84_SDSS.npy", None) - data_dict.get("_16_SDSS.npy", None)) / 2

    overall_err = np.sqrt(des_err ** 2 + sdss_err ** 2)

    return des_median, des_err, sdss_median, sdss_err, overall_err


def binned_rate_plot(starttime):
    des_median, des_err, sdss_median, sdss_err, overall_err = fetch_binned_rate_data(starttime)
    LaurenNicePlots()
    plt.figure(figsize = (7.5, 5), dpi = 200)
    z_bins = np.linspace(0.05, 0.35, 9)
    z_centers = (z_bins[:-1] + z_bins[1:]) / 2
    z_centers = z_centers[:-1]

    chi_2 = (sdss_median - des_median) ** 2 / overall_err ** 2
    print("Chi-2: ", np.sum(chi_2))
    print("dof: ", len(chi_2))
    print("reduced Chi-2: ", np.sum(chi_2) / len(chi_2))

    plt.errorbar(z_centers, sdss_median, yerr=sdss_err, fmt="o", label="SDSS", ms = 5)
    plt.errorbar(z_centers, des_median, yerr=des_err, fmt="o", label="DES", ms = 5)
    plt.grid()
    plt.legend(loc = "lower right", fontsize = 14)
    z_fine = np.linspace(0.05, 0.4, 100)
    plt.xlabel("Redshift")
    plt.ylabel("Volumetric Rate (SNe yr$^{-1}$ Mpc$^{-3}$)")

    props = dict(boxstyle="round", facecolor="white", alpha=0.8)
    # $\chi^2$ = {:.2f} \n
    # np.sum(chi_2),
    plt.text(.69, 0.15, r"Reduced $\chi^2$ = {:.2f}".format(np.sum(chi_2) / len(chi_2)),
    transform=plt.gca().transAxes, fontsize=14, verticalalignment="bottom", horizontalalignment="right", bbox=props)

    plt.title("Binned Volumetric Rate Comparison between SDSS and DES", fontsize = 16, y=1.08)
    generated_figures_dir = pathlib.Path(__file__).parent / "generated_figures"
    plt.savefig(generated_figures_dir / "binned_rate_comparison.png")


def turnover_power_law(z, x, z_turn=1):
    alpha1, beta1, alpha2, beta2 = x
    fJ = np.where(z < z_turn,
                alpha1 * (1 + z)**beta1,
                alpha2 * (1 + z)**beta2)
    return fJ


def binned_rate_hourglass(df):
    LaurenNicePlots()

    plt.figure(figsize=(10, 5), dpi = 200)

    plt.subplot(1, 2, 1)
    z_bins = np.linspace(0.2, 2.8, 16)
    z_centers = 0.5 * (z_bins[1:] + z_bins[:-1])

    all_results = np.zeros((len(df), len(z_centers)))
    for row in df.iterrows():
        rate_vals = [row[1][f"param_{i}"] for i in range(len(z_centers))]
        all_results[row[0], :] = rate_vals

    mean_rate = np.mean(all_results, axis=0)
    percentiles = np.percentile(all_results, [16, 84], axis=0)

    z_fine = np.linspace(z_centers[0], z_centers[-1], 100)
    plt.plot(z_fine, turnover_power_law(z_fine, [2.27e-5, 1.7, 7.5e-5, -0.1]), label = "Simulated Rate", color = "gray", ls = "--")

    unc_high = percentiles[1] - mean_rate
    unc_low = mean_rate - percentiles[0]
    plt.errorbar(z_centers, mean_rate, yerr=[unc_low, unc_high], fmt="o", color="black", label="Roman Forecast")
    plt.xlabel("Redshift")
    plt.ylabel("Volumetric Rate (SNe yr$^{-1}$ Mpc$^{-3}$)")

    # Redshift values and symmetric errors
    redshift = np.array([0.07, 0.19, 0.33, 0.44, 0.61, 0.81, 1.05, 1.73])
    redshift_err = np.array([0.06, 0.06, 0.08, 0.03, 0.14, 0.07, 0.17, 0.52])

    # R_Ia values with asymmetric errors [lower, upper]
    R_Ia = np.array([0.28, 0.30, 0.38, 0.35, 0.47, 0.60, 0.76, 0.61]) *1e-4
    R_Ia_err_lo = np.array([0.03, 0.02, 0.02, 0.04, 0.03, 0.04, 0.06, 0.10])*1e-4
    R_Ia_err_hi = np.array([0.04, 0.02, 0.02, 0.05, 0.03, 0.04, 0.06, 0.14])*1e-4

    # plt.errorbar expects asymmetric errors as shape (2, N): [lower, upper]
    R_Ia_err = np.array([R_Ia_err_lo, R_Ia_err_hi])

    plt.errorbar(redshift, R_Ia, xerr=redshift_err, yerr=R_Ia_err, fmt="o", label = "S20 Data Compendium")
    plt.legend(loc="lower right")
    ########################################################################

    plt.subplot(1, 2, 2)
    plt.grid(True)
    plt.errorbar(redshift, (R_Ia_err_hi + R_Ia_err_lo)/2, xerr=redshift_err, fmt="o", label="S20 Data Compendium")
    mean_err = (unc_high + unc_low) / 2
    plt.errorbar(z_centers, mean_err, xerr  = np.diff(z_centers)[0]/2, fmt="o", color="black", label="Roman Forecast")
    plt.ylabel(r"1$\sigma$ Uncertainty in Rate (SNe yr$^{-1}$ Mpc$^{-3}$)")
    plt.xlabel("Redshift")
    plt.legend()
    plt.ylim(0, 1.5e-5)
    plt.suptitle("Roman Forecast vs. S20 Data Compendium ", fontsize = 16)
    plt.tight_layout()
    generated_figures_dir = pathlib.Path(__file__).parent / "generated_figures"
    plt.savefig(generated_figures_dir / "roman_forecast_vs_s20_data_compendium.png")


from dtd_functions import (csfr_double_power_law_uncorrected, build_response_matrix, recover_dtd,
                           dtd_rate_vec, prompt_fraction_DTD)


def SNR(t, eta_Ia, fP):
    K = 7.132
    # t is measured in Gyr
    rate = np.zeros_like(t)
    rate = np.atleast_1d(rate)  # Ensure rate is at least 1D

    if len(rate) == 1:
        if t < 0.04:
            rate = 0
        elif 0.04 <= t < 0.5:
            rate = eta_Ia * fP * K / (1 - fP)
        else:  # t >= 0.5
            rate = eta_Ia * t**-1
        return rate

    rate[t < 0.04] = 0
    rate[(0.04 <= t) & (t < 0.5)] = eta_Ia * fP * K / (1 - fP)
    rate[t >= 0.5] = eta_Ia * t[t >= 0.5]**-1

    return rate


def _hourglass_z_edges(config_path, df):
    """SN redshift-bin edges for a sauron HOURGLASS binned-rate output, rebuilt from its config.

    Don't read plots/z_bin_edges_HOURGLASS.npy for this: every sauron run overwrites it, so it holds the
    bins of whichever HOURGLASS config ran last (e.g. fig 14's 18 bins, not fig 15's 24)."""
    fit_opts = yaml.safe_load(open(config_path))["HOURGLASS"]["FIT_OPTIONS"]
    edges = np.linspace(fit_opts["MIN_Z"], fit_opts["MAX_Z"], fit_opts["Z_BINS"] + 1)
    n_cols = len([c for c in df.columns if re.fullmatch(r"param_\d+", c)])
    if n_cols != len(edges) - 1:
        raise ValueError(f"{config_path} gives {len(edges) - 1} z-bins but the output has {n_cols} rates")
    return edges


def binned_dtd_plot(df, realization_row=2, error_col="stat_error"):
    """Invert ONE realization's binned rate into a binned DTD, weighted by that realization's own reported
    per-bin errors (param_i_<error_col>), i.e. exactly what a single real survey would have.

    realization_row: row of the sauron output CSV. sauron expands the DATA_ALL wildcard with an unsorted
    glob.glob (runner.py), so rows follow filesystem order, not file number. For fig 15's
    CFM_HG2_PROMPT_TRANSIENTS_PHOTZ_-00* files the order was 0006, 0007, 0004, 0001, 0003, 0005, 0002,
    so row 2 = realization 0004, the same one fig 14 uses.
    """
    LaurenNicePlots()
    # z_bins = np.linspace(0.2, 2.8, 16)
    z_sn_edges = _hourglass_z_edges(HOURGLASS_PROMPT_BINNED_CONFIG, df)
    z_centers = 0.5 * (z_sn_edges[1:] + z_sn_edges[:-1])
    print("df shape:", df.shape)
    plt.figure(figsize=(4, 4), dpi = 300)

    for k, tau_edges_Gyr in enumerate([[0.04, 0.42, 2.4, 14]]):
        tau_edges_Gyr = np.array(tau_edges_Gyr)
        # covariance_matrix = np.load(r"C:\Users\cmeldorf\Downloads\cov_mat_in_rate_HOURGLASS_.npy")
        # measured_rate = np.load(r"C:\Users\cmeldorf\Downloads\binned_rate_HOURGLASS_new.npy")

        all_results = np.zeros((len(df), len(z_centers)))
        for row in df.iterrows():
            rate_vals = [row[1][f"param_{i}"] for i in range(len(z_centers))]
            all_results[row[0], :] = rate_vals

        print(all_results)
        print("all_results shape:", all_results.shape)
        all_errors = df[[f"param_{i}_{error_col}" for i in range(len(z_centers))]].to_numpy()
        measured_rate = all_results[realization_row]
        sigma = all_errors[realization_row]
        print(f"Using realization row {realization_row}, errors from param_i_{error_col}")
        print("Reported error / scatter across realizations:",
              np.round(sigma / np.std(all_results, axis=0, ddof=1), 2))



        z_csfr_edges = np.linspace(0.001, 4.0, 400)  # fine grid, edges
        z_csfr_center = 0.5 * (z_csfr_edges[:-1] + z_csfr_edges[1:])

        psi_csfr_peryr = csfr_double_power_law_uncorrected(z_csfr_center)
        psi_csfr = psi_csfr_peryr

        # print("z_sn_edges:", z_sn_edges[:5])
        # print("z_csfr_edges:", z_csfr_edges[:5])
        # print("psi_csfr:", psi_csfr[5])
        # print("tau_edges_Gyr:", tau_edges_Gyr[:5])


        A, t_sn_center = build_response_matrix(
            z_sn_edges, z_csfr_edges, psi_csfr, tau_edges_Gyr
        )

        print("measured rate", np.shape(measured_rate))
        print("sigma", np.shape(sigma))
        print("A shape", np.shape(A))
        Phi, cov_analytic = recover_dtd_weighted(measured_rate, sigma, A, nonnegative=True)


        print("Delay bins (Gyr):     ", list(zip(tau_edges_Gyr[:-1], tau_edges_Gyr[1:])))
        print("Recovered Phi with weights (SNe/Msun/Gyr):", Phi)
        print("Analytic covariance matrix:\n", cov_analytic)
        print("errors on recovered Phi:", np.sqrt(np.diag(cov_analytic)))

        print("Recover dtd no weights")

        Phi_no_weights = recover_dtd(measured_rate, A, nonnegative=True)

        color = "C" + str(k)
        Phi_err = np.sqrt(np.diag(cov_analytic))
        tau_geo_centers = np.sqrt(tau_edges_Gyr[:-1] * tau_edges_Gyr[1:])  # bin centres on a log axis
        print("Recovered phi with weights:", Phi)
        print("Phi errors:", Phi_err)

        # Recovered DTD as flat steps (that is the model being fit), error bar at each bin's log-centre.
        plt.stairs(Phi, tau_edges_Gyr, color=color, lw=2, label="Recovered DTD")
        plt.errorbar(tau_geo_centers, Phi, yerr=Phi_err, fmt="none", color=color, lw=2, capsize=2)

        # Truth: what this estimator returns given perfect data. Forward-model the true rate with the same
        # code fig 14 fits (prompt-fraction DTD convolved with B13_uncorrected), then invert it with the
        # SAME A and SAME sigma as the measurement. Any bias from the binning (flat Phi within wide delay
        # bins, the 0.5 Gyr step inside bin 2, the z<4 CSFR grid in A) is then shared by truth and
        # measurement, so the comparison isolates noise/data problems.
        eta_val = 1.38e-4
        fP = 0.59
        true_rate = dtd_rate_vec(z_centers, prompt_fraction_DTD, (eta_val, fP), {},
                                 csfr_func=csfr_double_power_law_uncorrected)  # SNe / yr / Mpc^3
        Phi_true, _ = recover_dtd_weighted(true_rate, sigma, A, nonnegative=True, R_err_peryr=measured_rate)
        print("Measured / true rate per z-bin:", measured_rate / true_rate)
        print("Noiseless-truth inversion Phi:", Phi_true)
        print("Recovered / truth:", Phi / Phi_true)
        print("(Recovered - truth) / error:", (Phi - Phi_true) / Phi_err)

        # Calibration check: invert every realization the same way (each with its own errors and its own
        # noiseless truth); pulls should scatter with mean ~0 and std ~1 if the error bars are right.
        pulls = []
        for r in range(len(all_results)):
            Phi_r, cov_r = recover_dtd_weighted(all_results[r], all_errors[r], A, nonnegative=True)
            Phi_true_r, _ = recover_dtd_weighted(true_rate, all_errors[r], A, nonnegative=True,
                                                 R_err_peryr=all_results[r])
            pulls.append((Phi_r - Phi_true_r) / np.sqrt(np.diag(cov_r)))
        pulls = np.array(pulls)
        print("Pulls per realization (rows) per delay bin (cols):\n", np.round(pulls, 2))
        print("Pull mean:", np.round(pulls.mean(0), 2), " pull std:", np.round(pulls.std(0, ddof=1), 2))

        plt.stairs(Phi_true, tau_edges_Gyr, color=color, lw=1, ls="--",
                   label="True rate, inverted\n(same A, same weights)")

        # Underlying true DTD shape, for reference
        tau_fine = np.logspace(np.log10(tau_edges_Gyr[0]), 1, 2000)
        plt.plot(tau_fine, prompt_fraction_DTD(tau_fine, eta_val, fP), color="0.5", lw=0.8, label="True DTD")

        plt.yscale("log")
        plt.xscale("log")
        plt.xlim(0.04, 10)
        plt.title(f"Recovered DTD vs True DTD (one realization)")
        plt.xlabel("Delay time (Gyr)")
        plt.ylabel(r"$\Phi(\tau)$ [SNe / M$_\odot$ / Gyr]")

    plt.legend(fontsize=6, loc="lower left")
    generated_figures_dir = pathlib.Path(__file__).parent / "generated_figures"
    plt.savefig(generated_figures_dir / "roman_forecast_binned_dtd.png", bbox_inches="tight")
    print("saved to", generated_figures_dir / "roman_forecast_binned_dtd.png")


def _realization_labels(data_glob, n_rows):
    """Realization numbers in sauron's row order. sauron expands DATA_ALL with an unsorted glob.glob
    (runner.py), so rows follow filesystem order; re-globbing here reproduces it as long as the directory
    hasn't changed since the sauron run."""
    paths = glob.glob(data_glob)
    if len(paths) != n_rows:
        raise RuntimeError(f"{data_glob} matches {len(paths)} files but the output has {n_rows} rows")
    return [re.search(r"-(\d{4})_with_probs", os.path.basename(p)).group(1) for p in paths]


def realizations_plot(df14, df15, eta_true=1.38e-4, fP_true=0.59, tau_edges_Gyr=(0.04, 0.42, 2.4, 14),
                      error_col="stat_error"):
    """All realizations of fig 14 (parametric fP / eta_Ia fit) and fig 15 (binned DTD from the binned rate).

    Left: fitted (fP, eta_Ia) per realization with stat errors, their mean +/- error of the mean, and the
    simulated values. Right: recovered binned DTD divided by the noiseless-truth inversion (same A, same
    weights, see binned_dtd_plot) per delay bin; within each bin realizations run in file order.
    """
    LaurenNicePlots()
    tau_edges_Gyr = np.asarray(tau_edges_Gyr)
    data_glob = yaml.safe_load(open(HOURGLASS_PROMPT_BINNED_CONFIG))["HOURGLASS"]["DATA_ALL"]["PATH"]
    labels14 = _realization_labels(data_glob, len(df14))
    labels15 = _realization_labels(data_glob, len(df15))
    real_color, mean_color, truth_color = "navy", "black", "0.45"

    fig, (ax14, ax15) = plt.subplots(1, 2, figsize=(9, 4), dpi=300)

    # ---- fig 14: parametric fit, one point per realization ----
    fP, eta = df14["f_P"].to_numpy(), df14["eta_{Ia}"].to_numpy() * 1e4
    fP_err, eta_err = df14["f_P_stat_error"].to_numpy(), df14["eta_{Ia}_stat_error"].to_numpy() * 1e4
    ax14.errorbar(fP, eta, xerr=fP_err, yerr=eta_err, fmt="o", ms=4, color=real_color, lw=1, capsize=0,
                  label="Single realization (stat)")
    for x, y, lab in zip(fP, eta, labels14):
        ax14.annotate(lab[-1], (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7)
    n14 = len(df14)
    ax14.errorbar(fP.mean(), eta.mean(), xerr=fP.std(ddof=1) / np.sqrt(n14), yerr=eta.std(ddof=1) / np.sqrt(n14),
                  fmt="D", ms=6, color=mean_color, lw=1.5, capsize=2, zorder=5,
                  label=f"Mean of {n14} (error of mean)")
    ax14.axvline(fP_true, color=truth_color, ls="--", lw=1, label="Simulated value")
    ax14.axhline(eta_true * 1e4, color=truth_color, ls="--", lw=1)
    ax14.set_xlabel(r"$f_P$")
    ax14.set_ylabel(r"$\eta_{Ia}$ [$\times 10^{-4}$]")
    ax14.set_title("Parametric fit (fig. 14)", fontsize=10)
    ax14.legend(fontsize=7, loc="upper right")

    # ---- fig 15: binned DTD inversion, ratio to noiseless truth ----
    z_sn_edges = _hourglass_z_edges(HOURGLASS_PROMPT_BINNED_CONFIG, df15)
    z_centers = 0.5 * (z_sn_edges[1:] + z_sn_edges[:-1])
    n_z = len(z_centers)
    z_csfr_edges = np.linspace(0.001, 4.0, 400)  # same grid as binned_dtd_plot
    z_csfr_center = 0.5 * (z_csfr_edges[:-1] + z_csfr_edges[1:])
    A, _ = build_response_matrix(z_sn_edges, z_csfr_edges, csfr_double_power_law_uncorrected(z_csfr_center),
                                 tau_edges_Gyr)
    true_rate = dtd_rate_vec(z_centers, prompt_fraction_DTD, (eta_true, fP_true), {},
                             csfr_func=csfr_double_power_law_uncorrected)
    rates = df15[[f"param_{i}" for i in range(n_z)]].to_numpy()
    errors = df15[[f"param_{i}_{error_col}" for i in range(n_z)]].to_numpy()

    order = np.argsort(labels15)  # plot realizations in file order within each delay bin
    n15, n_dtd = len(df15), len(tau_edges_Gyr) - 1
    ratio, ratio_err = np.zeros((n15, n_dtd)), np.zeros((n15, n_dtd))
    for r in range(n15):
        Phi_r, cov_r = recover_dtd_weighted(rates[r], errors[r], A, nonnegative=True)
        Phi_true_r, _ = recover_dtd_weighted(true_rate, errors[r], A, nonnegative=True, R_err_peryr=rates[r])
        ratio[r] = Phi_r / Phi_true_r
        ratio_err[r] = np.sqrt(np.diag(cov_r)) / Phi_true_r
    print("Binned DTD / noiseless truth, rows in file order", [labels15[i] for i in order], ":\n",
          np.round(ratio[order], 3))

    offsets = np.linspace(-0.3, 0.3, n15)
    for j in range(n_dtd):
        ax15.errorbar(j + offsets, ratio[order, j], yerr=ratio_err[order, j], fmt="o", ms=4, color=real_color,
                      lw=1, capsize=0, label="Single realization (stat)" if j == 0 else None)
        ax15.errorbar(j + 0.45, ratio[:, j].mean(), yerr=ratio[:, j].std(ddof=1) / np.sqrt(n15), fmt="D", ms=6,
                      color=mean_color, lw=1.5, capsize=2, label=f"Mean of {n15} (error of mean)" if j == 0 else None)
    for x, i in zip(offsets, order):  # realization numbers above the first delay bin's error bars
        ax15.annotate(labels15[i][-1], (x, ratio[i, 0] + ratio_err[i, 0]), xytext=(0, 3),
                      textcoords="offset points", ha="center", va="bottom", fontsize=7)
    ax15.axhline(1, color=truth_color, ls="--", lw=1, label="Truth (noiseless rate,\nsame A and weights)")
    ax15.set_xticks(range(n_dtd))
    ax15.set_xticklabels([f"{lo:g}–{hi:g}" for lo, hi in zip(tau_edges_Gyr[:-1], tau_edges_Gyr[1:])])
    ax15.tick_params(axis="x", which="minor", bottom=False, top=False)  # categorical axis
    ax15.set_xlim(-0.5, n_dtd - 0.4)
    ax15.set_xlabel("Delay-time bin (Gyr)")
    ax15.set_ylabel(r"$\Phi_{\rm recovered} / \Phi_{\rm truth}$")
    ax15.set_title("Binned DTD from binned rate (fig. 15)", fontsize=10)
    ax15.legend(fontsize=7, loc="lower right")

    fig.tight_layout()
    outpath = pathlib.Path(__file__).parent / "generated_figures" / "realizations_fig14_fig15.png"
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)
    print("saved to", outpath)
    return outpath


def _combined_rows(df):
    """The combined_dataset_N rows of a sauron output, sorted by N (= realization index in the config)."""
    df = df[df["survey"].str.startswith("combined")].copy()
    df["realization"] = df["survey"].str.extract(r"_(\d+)$")[0].astype(int)
    return df.sort_values("realization").reset_index(drop=True)


def des_sdss_realizations_plot(df_param, df_binned, config_path=SDSS_PLUS_DES_COVERAGE_BINNED_CONFIG,
                               alpha_true=2.27e-5, beta_true=1.7, tau_edges_Gyr=(0.04, 0.42, 2.4, 14),
                               error_col="stat_error", dtd_weighting="model", out_suffix=""):
    """realizations_plot's layout for the DES+SDSS coverage realizations.
    dtd_weighting: recover_dtd_weighted's weighting ("model" or "data") for both inversions.

    Left: combined power-law fit (alpha, beta) per realization. Right: binned DTD recovered from the combined
    binned rate (DES bins then SDSS bins, each survey's rows of A stacked), divided by the noiseless-truth
    inversion of the simulated rate alpha_true (1+z)^beta_true with the same A and weights. A power law has
    no exact binned DTD, so that inversion is the reference. Points are coloured by their fitted beta and,
    in the right panel, sorted by beta within each delay bin, to show whether the same realizations drive
    the bias in both.
    """
    LaurenNicePlots()
    tau_edges_Gyr = np.asarray(tau_edges_Gyr)
    par, binned = _combined_rows(df_param), _combined_rows(df_binned)
    if not np.array_equal(par["realization"], binned["realization"]):
        raise ValueError("parametric and binned outputs have different realizations")

    # SN z-bins: one block per survey, in config order (as runner.py concatenates them for "combined")
    cfg = yaml.safe_load(open(config_path))
    surveys = [s for s in cfg if s != "FIT_OPTIONS"]
    survey_edges = []
    for s in surveys:
        fo = cfg[s]["FIT_OPTIONS"]
        survey_edges.append(np.linspace(fo["MIN_Z"], fo["MAX_Z"], fo["Z_BINS"] + 1))
    n_bins = [len(e) - 1 for e in survey_edges]
    n_z = sum(n_bins)
    if f"param_{n_z - 1}" not in binned.columns or f"param_{n_z}" in binned.columns:
        raise ValueError(f"{config_path} gives {n_z} z-bins, which doesn't match the binned output")
    rates = binned[[f"param_{i}" for i in range(n_z)]].to_numpy()
    errors = binned[[f"param_{i}_{error_col}" for i in range(n_z)]].to_numpy()
    # Check the block order against the single-survey rows (their binned rates are the same numbers)
    start = 0
    for s, n in zip(surveys, n_bins):
        single = df_binned[df_binned["survey"] == f"{s}_dataset_1"]
        if len(single) and not np.allclose(single[[f"param_{i}" for i in range(n)]].to_numpy()[0],
                                           rates[0, start:start + n], rtol=1e-3):
            raise ValueError(f"combined params {start}-{start + n - 1} don't match {s}: "
                             "survey order assumption is wrong")
        start += n

    z_csfr_edges = np.linspace(0.001, 4.0, 400)  # same grid as binned_dtd_plot
    psi = csfr_double_power_law_uncorrected(0.5 * (z_csfr_edges[:-1] + z_csfr_edges[1:]))
    A = np.vstack([build_response_matrix(e, z_csfr_edges, psi, tau_edges_Gyr)[0] for e in survey_edges])
    z_centers = np.concatenate([0.5 * (e[1:] + e[:-1]) for e in survey_edges])
    true_rate = alpha_true * (1 + z_centers) ** beta_true

    n_real, n_dtd = len(binned), len(tau_edges_Gyr) - 1
    ratio, ratio_err = np.zeros((n_real, n_dtd)), np.zeros((n_real, n_dtd))
    for r in range(n_real):
        Phi_r, cov_r = recover_dtd_weighted(rates[r], errors[r], A, nonnegative=True, weighting=dtd_weighting)
        Phi_true_r, _ = recover_dtd_weighted(true_rate, errors[r], A, nonnegative=True, R_err_peryr=rates[r],
                                             weighting=dtd_weighting)
        ratio[r] = Phi_r / Phi_true_r
        ratio_err[r] = np.sqrt(np.diag(cov_r)) / Phi_true_r

    alpha, beta = par["alpha"].to_numpy(), par["beta"].to_numpy()
    pulls = (ratio - 1) / ratio_err
    print("Measured / true rate, mean over realizations:", np.round(rates.mean(0) / true_rate, 3))
    print("alpha: mean", alpha.mean(), "+/-", alpha.std(ddof=1) / np.sqrt(n_real), " true", alpha_true)
    print("beta:  mean", beta.mean(), "+/-", beta.std(ddof=1) / np.sqrt(n_real), " true", beta_true)
    print("DTD / truth mean:", np.round(ratio.mean(0), 3), "+/-",
          np.round(ratio.std(0, ddof=1) / np.sqrt(n_real), 3))
    print("DTD pull mean:", np.round(pulls.mean(0), 2), " pull std:", np.round(pulls.std(0, ddof=1), 2))
    print("Pearson r(beta, DTD ratio) per delay bin:",
          np.round([np.corrcoef(beta, ratio[:, j])[0, 1] for j in range(n_dtd)], 2))

    cmap = matplotlib.colors.ListedColormap(plt.cm.Blues(np.linspace(0.35, 1.0, 256)))  # skip near-white end
    norm = matplotlib.colors.Normalize(beta.min(), beta.max())
    colors = cmap(norm(beta))
    mean_color, truth_color, err_color = "black", "0.45", "0.6"

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(9.6, 4), dpi=300, gridspec_kw={"width_ratios": [1, 1.12]})

    # ---- left: combined power-law fit ----
    a = alpha * 1e5
    axl.scatter(beta, a, c=colors, s=18, edgecolors="white", linewidths=0.5, zorder=3,
                label="Single realization")
    axl.errorbar(beta.mean(), a.mean(), xerr=beta.std(ddof=1) / np.sqrt(n_real),
                 yerr=a.std(ddof=1) / np.sqrt(n_real), fmt="D", ms=6, color=mean_color, lw=1.5, capsize=2,
                 zorder=5, label=f"Mean of {n_real} (error of mean)")
    # one representative single-realization error bar instead of 50 overlapping ones
    xr = axl.get_xlim()[0] + 0.12 * np.diff(axl.get_xlim())[0]
    yr = axl.get_ylim()[0] + 0.12 * np.diff(axl.get_ylim())[0]
    axl.errorbar(xr, yr, xerr=np.median(par["beta_stat_error"]), yerr=np.median(par["alpha_stat_error"]) * 1e5,
                 fmt="none", color=err_color, lw=1, capsize=2, label="Typical single-realization\nerror (stat)")
    axl.axvline(beta_true, color=truth_color, ls="--", lw=1, label="Simulated value")
    axl.axhline(alpha_true * 1e5, color=truth_color, ls="--", lw=1)
    axl.set_xlabel(r"$\beta$")
    axl.set_ylabel(r"$\alpha$ [$\times 10^{-5}$ SNe yr$^{-1}$ Mpc$^{-3}$]")
    axl.set_title("Power-law fit, DES + SDSS\n ", fontsize=10)  # blank line: align with right title
    axl.legend(fontsize=7, loc="upper right")

    # ---- right: binned DTD / truth, realizations sorted by beta within each bin ----
    rank = np.argsort(np.argsort(beta))
    offsets = -0.3 + 0.6 * rank / (n_real - 1)
    y_lo, y_hi = -0.15, 2.4  # the prompt bin is barely constrained at z < 0.9; don't let it set the scale
    y_cap = y_hi - 0.06
    for j in range(n_dtd):
        on = ratio[:, j] <= y_cap
        axr.scatter(j + offsets[on], ratio[on, j], c=colors[on], s=14, edgecolors="white", linewidths=0.4,
                    zorder=3, label="Single realization" if j == 0 else None)
        if (~on).any():  # off-scale realizations as triangles on the top edge
            axr.scatter(j + offsets[~on], np.full((~on).sum(), y_cap), c=colors[~on], s=16, marker="^",
                        edgecolors="white", linewidths=0.4, zorder=3, clip_on=False)
            axr.annotate(f"{(~on).sum()} above", (j, y_cap), xytext=(0, -9), textcoords="offset points",
                         ha="center", fontsize=7)
        axr.errorbar(j + 0.42, ratio[:, j].mean(), yerr=ratio[:, j].std(ddof=1) / np.sqrt(n_real), fmt="D",
                     ms=6, color=mean_color, lw=1.5, capsize=2, zorder=5,
                     label=f"Mean of {n_real} (error of mean)" if j == 0 else None)
        axr.errorbar(j - 0.42, 1, yerr=np.median(ratio_err[:, j]), fmt="none", color=err_color, lw=1, capsize=2,
                     label="Typical single-realization\nerror (stat)" if j == 0 else None)
    axr.axhline(1, color=truth_color, ls="--", lw=1, label="Truth (noiseless rate,\nsame A and weights)")
    axr.set_xticks(range(n_dtd))
    axr.set_xticklabels([f"{lo:g}–{hi:g}" for lo, hi in zip(tau_edges_Gyr[:-1], tau_edges_Gyr[1:])])
    axr.tick_params(axis="x", which="minor", bottom=False, top=False)  # categorical axis
    axr.set_xlim(-0.55, n_dtd - 0.45)
    axr.set_ylim(y_lo, y_hi)
    axr.set_xlabel("Delay-time bin (Gyr)")
    axr.set_ylabel(r"$\Phi_{\rm recovered} / \Phi_{\rm truth}$")
    axr.set_title("Binned DTD from binned rate, DES + SDSS\n"
                  r"(within each bin, realizations sorted by $\beta$, low $\rightarrow$ high)", fontsize=10)
    axr.legend(fontsize=7, loc="upper right")
    cbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axr, pad=0.02)
    cbar.set_label(r"Fitted $\beta$ (both panels)")

    fig.tight_layout()
    outpath = pathlib.Path(__file__).parent / "generated_figures" / f"realizations_DES_SDSS_powerlaw_dtd{out_suffix}.png"
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)
    print("saved to", outpath)
    return outpath


def _powerlaw_refit(z, rates, errors, weighting="data", alpha0=2.27e-5, beta0=1.7, n_iter=5, return_cov=False):
    """Fit alpha (1+z)^beta to each realization's binned rates (rows of `rates`).

    weighting="data": use the given per-bin errors. sauron's are Poisson from the observed counts
        (sigma ~ sqrt(R_measured)), like var_data = n_data in funcs.chi2, so this mimics sauron's fit.
    weighting="model": rescale each error to the model's rate, sigma_i * sqrt(model_i / R_i), iterated.
        Variance from the prediction, not the data (Pearson chi2).
    Returns (alpha, beta) arrays, plus the (n, 2, 2) fit covariances if return_cov."""
    from scipy.optimize import curve_fit

    def pl(zz, a, b):
        return a * (1 + zz) ** b

    out, covs = np.zeros((len(rates), 2)), np.zeros((len(rates), 2, 2))
    for k, (r, e) in enumerate(zip(rates, errors)):
        p, c = curve_fit(pl, z, r, p0=[alpha0, beta0], sigma=e, absolute_sigma=True)
        if weighting == "model":
            for _ in range(n_iter):
                p, c = curve_fit(pl, z, r, p0=p, sigma=e * np.sqrt(pl(z, *p) / r), absolute_sigma=True)
        out[k], covs[k] = p, c
    if return_cov:
        return out[:, 0], out[:, 1], covs
    return out[:, 0], out[:, 1]


def des_sdss_bias_diagnostics(df_param, df_binned, cc_counts_path, config_path=SDSS_PLUS_DES_COVERAGE_BINNED_CONFIG,
                              alpha_true=2.27e-5, beta_true=1.7):
    """Where does the DES+SDSS coverage bias in (alpha, beta) come from, and does CC decontamination drive it?

    df_param: fig 4/6 output (power-law fits). df_binned: binned-rate run of the same config.
    cc_counts_path: npz of per-realization true / decontaminated Ia counts from cc_decontamination_residuals
    (keys DES_ntrue, DES_ncalc, SDSS_ntrue, SDSS_ncalc).

    Perfect CC decontamination is emulated as R * n_true / n_calc: in a binned fit the rate in bin i is
    n_calc_i over a data-independent denominator, so swapping in the true Ia count is exact (checked below).
    """
    LaurenNicePlots()
    par, binned = _combined_rows(df_param), _combined_rows(df_binned)
    cfg = yaml.safe_load(open(config_path))
    surveys = [s for s in cfg if s != "FIT_OPTIONS"]
    edges = {s: np.linspace(cfg[s]["FIT_OPTIONS"]["MIN_Z"], cfg[s]["FIT_OPTIONS"]["MAX_Z"],
                            cfg[s]["FIT_OPTIONS"]["Z_BINS"] + 1) for s in surveys}
    zc = np.concatenate([0.5 * (edges[s][1:] + edges[s][:-1]) for s in surveys])
    survey_of_bin = np.concatenate([[s] * (len(edges[s]) - 1) for s in surveys])
    n_z, n_real = len(zc), len(binned)
    R = binned[[f"param_{i}" for i in range(n_z)]].to_numpy()
    E = binned[[f"param_{i}_stat_error" for i in range(n_z)]].to_numpy()
    true = alpha_true * (1 + zc) ** beta_true
    beta_err, alpha_err = par["beta"].to_numpy() - beta_true, par["alpha"].to_numpy() / alpha_true - 1

    cc = np.load(cc_counts_path)
    n_true = np.hstack([cc[f"{s}_ntrue"] for s in surveys])
    n_calc = np.hstack([cc[f"{s}_ncalc"] for s in surveys])
    if n_true.shape != R.shape:
        raise ValueError(f"CC counts {n_true.shape} don't match binned rates {R.shape}")
    denom_spread = np.std(R / n_calc, axis=0) / np.mean(R / n_calc, axis=0)
    print("Check R / n_calc is the same for every realization (max relative spread):", denom_spread.max())
    R_perfect = R * n_true / n_calc
    E_perfect = E * np.sqrt(n_true / n_calc)  # Poisson errors follow the counts
    cc_err = n_calc / n_true - 1  # fractional CC decontamination error per bin and realization

    # ---- fits: sauron vs refits ----
    fits = {"sauron\n(fig. 4/6)": (par["alpha"].to_numpy(), par["beta"].to_numpy()),
            "Refit:\ndata weights\n(as sauron)": _powerlaw_refit(zc, R, E, "data"),
            "Refit:\nmodel weights": _powerlaw_refit(zc, R, E, "model"),
            "Refit:\ndata weights,\nperfect CC": _powerlaw_refit(zc, R_perfect, E_perfect, "data")}
    a_ref, b_ref = fits["Refit:\ndata weights\n(as sauron)"]
    print("refit vs sauron: r(beta) = %.3f, r(alpha) = %.3f" % (np.corrcoef(b_ref, par["beta"])[0, 1],
                                                              np.corrcoef(a_ref, par["alpha"])[0, 1]))
    for name, (a, b) in fits.items():
        print(f"{name.replace(chr(10), ' '):38s} beta {b.mean():.4f} +/- {b.std(ddof=1) / np.sqrt(n_real):.4f}   "
              f"alpha {a.mean():.4e} +/- {a.std(ddof=1) / np.sqrt(n_real):.2e}")

    offset = R / true - 1
    r_beta = np.array([np.corrcoef(offset[:, i], beta_err)[0, 1] for i in range(n_z)])
    r_alpha = np.array([np.corrcoef(offset[:, i], alpha_err)[0, 1] for i in range(n_z)])
    print("bin | mean rate offset | r(offset, beta err) | r(offset, alpha err) | mean CC err | r(CC err, beta err)")
    for i in range(n_z):
        print(f"{survey_of_bin[i]:4s} z={zc[i]:.3f} | {offset[:, i].mean():+.3f} +/- "
              f"{offset[:, i].std(ddof=1) / np.sqrt(n_real):.3f} | {r_beta[i]:+.2f} | {r_alpha[i]:+.2f} | "
              f"{cc_err[:, i].mean():+.3f} | {np.corrcoef(cc_err[:, i], beta_err)[0, 1]:+.2f}")

    survey_colors = {"DES": "C1", "SDSS": "navy"}
    figdir = pathlib.Path(__file__).parent / "generated_figures"

    # ================= Figure 1: where the bias comes from =================
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), dpi=300)
    ax = axes[0, 0]
    for s in surveys:
        m = survey_of_bin == s
        ax.errorbar(zc[m], offset[:, m].mean(0), yerr=offset[:, m].std(0, ddof=1) / np.sqrt(n_real), fmt="o", ms=4,
                    capsize=2, color=survey_colors[s], label=s)
    ax.axhline(0, color="0.45", ls="--", lw=1)
    ax.set_xlabel("Redshift")
    ax.set_ylabel(r"Mean $R_{\rm measured}/R_{\rm true} - 1$")
    ax.set_title(f"(a) Binned rate offset, mean of {n_real} (error of mean)", fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for s in surveys:
        m = survey_of_bin == s
        ax.plot(zc[m], r_beta[m], "o-", ms=4, lw=1, color=survey_colors[s], label=s)
    ax.axhline(0, color="0.45", ls="--", lw=1)
    ax.set_xlabel("Redshift")
    ax.set_ylabel(r"$r$(rate offset, $\beta$ error)")
    ax.set_title(r"(b) Which bins move $\beta$ realization to realization", fontsize=10)
    ax.legend(fontsize=8)

    names = list(fits)
    for ax, idx, true_val, scale, lab in [(axes[1, 0], 1, beta_true, 1, r"Mean $\beta$"),
                                          (axes[1, 1], 0, alpha_true, 1e5, r"Mean $\alpha$ [$\times 10^{-5}$]")]:
        for j, name in enumerate(names):
            v = fits[name][idx] * scale
            ax.errorbar(j, v.mean(), yerr=v.std(ddof=1) / np.sqrt(n_real), fmt="D", ms=6, capsize=3, lw=1.5,
                        color="black")
        ax.axhline(true_val * scale, color="0.45", ls="--", lw=1, label="Simulated value")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, fontsize=8)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.set_ylabel(lab)
        ax.legend(fontsize=8)
    axes[1, 0].set_title(f"(c) Mean fitted $\\beta$ over {n_real} realizations", fontsize=10)
    axes[1, 1].set_title(f"(d) Mean fitted $\\alpha$ over {n_real} realizations", fontsize=10)
    fig.tight_layout()
    out1 = figdir / "bias_source_DES_SDSS.png"
    fig.savefig(out1, bbox_inches="tight")
    plt.close(fig)

    # ================= Figure 2: CC decontamination vs bias =================
    w = 1 / np.mean(E ** 2, axis=0)  # weight bins like the fit does, on average
    cc_mean = (cc_err * w).sum(1) / w.sum()
    cc_rms = np.sqrt((cc_err ** 2 * w).sum(1) / w.sum())
    b_perfect = fits["Refit:\ndata weights,\nperfect CC"][1]
    d_beta_cc = b_ref - b_perfect  # beta shift caused by CC decontamination (refit, same weighting)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), dpi=300)
    for ax, x, xl, ttl in [(axes[0], cc_mean * 100, "Mean CC error [%]",
                            "(a) Net CC decontamination error\n(bins weighted as in the fit)"),
                           (axes[1], cc_rms * 100, "RMS CC error [%]",
                            "(b) Size of CC decontamination error\n(bins weighted as in the fit)")]:
        ax.scatter(x, beta_err, s=16, color="navy", edgecolors="white", linewidths=0.5)
        r = np.corrcoef(x, beta_err)[0, 1]
        ax.text(0.03, 0.95, f"$r$ = {r:+.2f}", transform=ax.transAxes, va="top", fontsize=9)
        ax.axhline(0, color="0.45", ls="--", lw=1)
        ax.set_xlabel(xl)
        ax.set_ylabel(r"$\beta - \beta_{\rm true}$ (sauron)")
        ax.set_title(ttl, fontsize=10)
        print(f"{ttl}: r with beta error = {r:+.2f}, with |beta error| = {np.corrcoef(x, np.abs(beta_err))[0, 1]:+.2f}")
    ax = axes[2]
    ax.scatter(b_perfect, b_ref, s=16, color="navy", edgecolors="white", linewidths=0.5)
    lims = [min(b_perfect.min(), b_ref.min()) - 0.02, max(b_perfect.max(), b_ref.max()) + 0.02]
    ax.plot(lims, lims, color="0.45", ls="--", lw=1, label="1:1")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(r"$\beta$, perfect CC decontamination")
    ax.set_ylabel(r"$\beta$, sauron CC decontamination")
    ax.set_title("(c) Same realizations, with and\nwithout CC decontamination error", fontsize=10)
    ax.text(0.03, 0.95, f"mean shift {d_beta_cc.mean():+.4f} $\\pm$ {d_beta_cc.std(ddof=1) / np.sqrt(n_real):.4f}\n"
            f"scatter of shift {d_beta_cc.std(ddof=1):.3f}\n"
            f"scatter of $\\beta$ {b_ref.std(ddof=1):.3f}", transform=ax.transAxes, va="top", fontsize=8)
    ax.legend(fontsize=8, loc="lower right")
    print("beta shift from CC decontamination: mean %.4f +/- %.4f, std %.4f; total beta std %.4f" %
          (d_beta_cc.mean(), d_beta_cc.std(ddof=1) / np.sqrt(n_real), d_beta_cc.std(ddof=1), b_ref.std(ddof=1)))
    fig.tight_layout()
    out2 = figdir / "cc_decontamination_vs_bias_DES_SDSS.png"
    fig.savefig(out2, bbox_inches="tight")
    plt.close(fig)
    print("saved to", out1, "and", out2)
    return out1, out2


def coverage_plot_refit(df_binned, config_path=SDSS_PLUS_DES_COVERAGE_BINNED_CONFIG, alpha_true=2.27e-5,
                        beta_true=1.7):
    """Fig 4/6's coverage plot (sauron_coverage_scatterplot) for power-law refits of the binned rates, once with
    data-based weights (as sauron's chi2 does: the control) and once with model-based weights. Errors are the
    refits' stat-only errors in both, so the two plots differ only in the weighting."""
    binned = _combined_rows(df_binned)
    cfg = yaml.safe_load(open(config_path))
    surveys = [s for s in cfg if s != "FIT_OPTIONS"]
    zc = np.concatenate([0.5 * (e[1:] + e[:-1]) for e in
                         [np.linspace(cfg[s]["FIT_OPTIONS"]["MIN_Z"], cfg[s]["FIT_OPTIONS"]["MAX_Z"],
                                      cfg[s]["FIT_OPTIONS"]["Z_BINS"] + 1) for s in surveys]])
    R = binned[[f"param_{i}" for i in range(len(zc))]].to_numpy()
    E = binned[[f"param_{i}_stat_error" for i in range(len(zc))]].to_numpy()
    figdir = pathlib.Path(__file__).parent / "generated_figures"
    outpaths = {}
    for weighting in ["data", "model"]:
        a, b, cov = _powerlaw_refit(zc, R, E, weighting, alpha0=alpha_true, beta0=beta_true, return_cov=True)
        res = pd.DataFrame({"alpha": a, "beta": b, "alpha_error": np.sqrt(cov[:, 0, 0]),
                            "beta_error": np.sqrt(cov[:, 1, 1]), "cov_alpha_beta": cov[:, 0, 1]})
        res.to_csv(OUTPUT_DIR / f"des_sdss_powerlaw_refit_{weighting}_weights.csv", index=False)
        print(f"==== {weighting}-based weights: unweighted mean alpha {a.mean():.4e}, beta {b.mean():.4f}")
        outpaths[weighting] = figdir / f"test_coverage_scatter_SDSS_plus_DES_refit_{weighting}_weights.png"
        sauron_coverage_scatterplot(res, outpath=outpaths[weighting])
        plt.close("all")
    print("saved to", outpaths)
    return outpaths


def _whitened_solve(R_perGyr, sigma_perGyr, A, nonnegative):
    """Weighted least squares by whitening: divide each row of A and R by sigma_i, then (nn)ls."""
    A_w = A / sigma_perGyr[:, None]
    R_w = R_perGyr / sigma_perGyr
    if nonnegative:
        Phi, _ = nnls(A_w, R_w)
    else:
        Phi, *_ = np.linalg.lstsq(A_w, R_w, rcond=None)
    # analytic covariance: (A_w^T A_w)^-1  (equivalent to (A^T C^-1 A)^-1)
    return Phi, np.linalg.inv(A_w.T @ A_w)


def recover_dtd_weighted(R_sn_peryr, sigma_R_peryr, A, nonnegative=True, weighting="model", R_err_peryr=None,
                         max_iter=50, rtol=1e-6, model_floor=0.01):
    """ Same as recover_dtd, but downweights noisy SN rate bins using their
    reported uncertainty sigma_R_peryr (same units as R_sn_peryr).

    Internally this "whitens" the system: divide every row of A and the
    corresponding entry of R by sigma_i, which turns weighted least
    squares into ordinary least squares on the rescaled system. This is
    also the correct way to feed uncertainty into nnls, since nnls has
    no native `sigma=` argument.

    weighting="data": use sigma_R_peryr as given. sauron's binned errors are Poisson in the OBSERVED counts
        (sigma ~ sqrt(R_measured)), so this up-weights bins that fluctuated low (the same Neyman bias that
        was removed from sauron's chi2).
    weighting="model" (default): iteratively reweighted least squares. Rescale each error to the rate the
        current DTD predicts, sigma_i * sqrt(model_i / R_err_i), re-solve, repeat until Phi stops changing.
        This matches sauron's chi2 (variance from the model, frozen per solve) and converges to the Poisson
        maximum-likelihood DTD.
    R_err_peryr: the rate sigma_R_peryr was computed from (default R_sn_peryr). Pass the measured rate when
        inverting a different rate (e.g. the noiseless truth) with a realization's errors, so the errors are
        rescaled from the right starting point.
    model_floor: the model rate used for the weights is clipped below at this fraction of R_err, so a bin the
        DTD predicts ~0 in can't get an infinite weight.

    Returns
    -------
    Phi        : recovered DTD, SNe/Msun/Gyr
    cov_analytic : (n_dtd, n_dtd) covariance matrix (with the final weights), valid ONLY for the
                   unconstrained (nonnegative=False) solution, or for the
                   nonnegative solution if you've separately confirmed no
                   bin is sitting at the Phi_j = 0 boundary.
    """
    if weighting not in ("data", "model"):
        raise ValueError(f"weighting must be 'data' or 'model', not {weighting!r}")
    R_perGyr = np.asarray(R_sn_peryr) * 1e9
    sigma0_perGyr = np.asarray(sigma_R_peryr) * 1e9
    R_err_perGyr = R_perGyr if R_err_peryr is None else np.asarray(R_err_peryr) * 1e9

    Phi, cov_analytic = _whitened_solve(R_perGyr, sigma0_perGyr, A, nonnegative)
    if weighting == "model":
        for _ in range(max_iter):
            model = np.clip(A @ Phi, model_floor * R_err_perGyr, None)
            sigma = sigma0_perGyr * np.sqrt(model / R_err_perGyr)
            Phi_new, cov_analytic = _whitened_solve(R_perGyr, sigma, A, nonnegative)
            done = np.allclose(Phi_new, Phi, rtol=rtol, atol=rtol * np.max(np.abs(Phi_new)))
            Phi = Phi_new
            if done:
                break
        else:
            logging.warning(f"recover_dtd_weighted: model weighting did not converge in {max_iter} iterations")
    return Phi, cov_analytic


def fig_1_left_3_left_and_8():
    run_a_cmd(DES_ONLY_RATE_CONFIG,
    ["/home/colefmeldorf/sauron/plots/efficiency_matrix_DES.png",
    "/home/colefmeldorf/sauron/summary_plot.png",
    "/home/colefmeldorf/sauron/debug_plots/sanity_check_counts_DES.png"])


def fig_1_right_3_right_and_9():
    run_a_cmd(SDSS_ONLY_RATE_CONFIG,
     ["/home/colefmeldorf/sauron/plots/efficiency_matrix_SDSS.png",
     "/home/colefmeldorf/sauron/summary_plot.png",
     "/home/colefmeldorf/sauron/debug_plots/sanity_check_counts_SDSS.png"])


def _get_scone_col(df):
    potentials = [c for c in df.columns if "SCONE" in c]
    if len(potentials) == 1:
        return potentials[0]
    if "PROB_SCONE" in potentials:
        return "PROB_SCONE"
    raise ValueError(f"Could not find a unique SCONE column, found {potentials}")


def _first_path(entry):
    path = entry["PATH"] if isinstance(entry, dict) else entry
    return path[0] if isinstance(path, list) else path


def _read_fitres(path):
    df = pd.read_csv(path, sep=r"\s+", comment="#")
    df["PROB_SCONE"] = df[_get_scone_col(df)]
    return df


def _apply_config_cuts(df, survey_cfg, zcol="zHD"):
    """Apply the survey's CUTS block (lo, hi per column) and its MIN_Z/MAX_Z range."""
    for col, bounds in survey_cfg.get("CUTS", {}).items():
        lo, hi = [float(b) for b in str(bounds).split(",")]
        df = df[(df[col] > lo) & (df[col] < hi)]
    fit_opts = survey_cfg["FIT_OPTIONS"]
    df = df[(df[zcol] > fit_opts["MIN_Z"]) & (df[zcol] < fit_opts["MAX_Z"])]
    return df


def load_nominal_sim_and_data(config_path, survey):
    """Return (sim_all, data) for a survey from a sauron config, with cuts applied.
    Sim is SIM_ALL if present, otherwise SIM_IA + SIM_CC concatenated."""
    cfg = yaml.safe_load(open(config_path, "r"))[survey]
    if "SIM_ALL" in cfg:
        sim = _read_fitres(_first_path(cfg["SIM_ALL"]))
    else:
        sim = pd.concat([_read_fitres(_first_path(cfg["SIM_IA"])),
                         _read_fitres(_first_path(cfg["SIM_CC"]))], ignore_index=True)
    data = _read_fitres(_first_path(cfg["DATA_ALL"]))
    return _apply_config_cuts(sim, cfg), _apply_config_cuts(data, cfg)


def data_vs_sim_histogram(ax, sim, data, col, bins):
    """Sim (All / Ia / CC) normalized to the number of data events, with data as points.
    Same normalization and chi^2 as simple_histogram_plot in DES_SDSS_comparison_plots.py."""
    w = len(data) / len(sim)
    is_ia = np.isin(sim["SIM_GENTYPE"], [1])

    n_sim, _ = np.histogram(sim[col], bins=bins)
    n_ia, _ = np.histogram(sim[col][is_ia], bins=bins)
    n_cc, _ = np.histogram(sim[col][~is_ia], bins=bins)
    n_data, _ = np.histogram(data[col], bins=bins)

    ax.stairs(w * n_sim, bins, label="Sim All", color="C0", lw=1.5)
    ax.stairs(w * n_ia, bins, label="Sim Ia", color="C1")
    ax.stairs(w * n_cc, bins, label="Sim CC", color="C2")
    centers = 0.5 * (bins[:-1] + bins[1:])
    ax.errorbar(centers, n_data, yerr=np.sqrt(n_data), fmt="o", ms=3, color="black", label="Data")

    # chi^2 with data Poisson + scaled sim Poisson errors (empty bins get err = 1)
    data_err = np.sqrt(n_data).astype(float)
    sim_err = np.sqrt(n_sim) * w
    data_err[data_err == 0] = 1
    sim_err[sim_err == 0] = 1
    chisq = np.nansum((n_data - w * n_sim) ** 2 / (data_err ** 2 + sim_err ** 2))
    dof = len(n_data)
    ax.text(0.03, 0.97, rf"$\chi^2$/dof = {chisq:.1f}/{dof}", transform=ax.transAxes,
            ha="left", va="top", fontsize=9)
    print(f"  {col}: chi^2 = {chisq:.2f}, dof = {dof}, sim norm = {w:.4f}")

    ax.set_yscale("log")
    ax.set_xlabel(col)


def fig_3_point_5(prob_thresh=0.5, config_path=SDSS_PLUS_DES_RATE_CONFIG, tag=""):
    """Data vs. sim distributions of x1, c, PROB_SCONE and FITPROB for DES and SDSS,
    for all SNe passing the nominal cuts (CUTS + redshift range in the master config)
    and PROB_SCONE > prob_thresh (same threshold as --prob_thresh in run_a_cmd)."""
    LaurenNicePlots()
    cols_and_bins = [
        ("x1", np.linspace(-3, 3, 21)),
        ("c", np.linspace(-0.3, 0.3, 21)),
        ("PROB_SCONE", np.linspace(prob_thresh, 1, 11)),
        ("FITPROB", np.linspace(0, 1, 21)),
    ]
    surveys = ["DES", "SDSS"]

    fig, axes = plt.subplots(len(surveys), len(cols_and_bins), figsize=(16, 7), dpi=200)
    for i, survey in enumerate(surveys):
        sim, data = load_nominal_sim_and_data(config_path, survey)
        sim = sim[sim["PROB_SCONE"] > prob_thresh]
        data = data[data["PROB_SCONE"] > prob_thresh]
        print(f"{survey}: {len(data)} data, {len(sim)} sim "
              f"({np.isin(sim['SIM_GENTYPE'], [1]).sum()} Ia) passing cuts")
        for j, (col, bins) in enumerate(cols_and_bins):
            data_vs_sim_histogram(axes[i, j], sim, data, col, bins)
        axes[i, 0].set_ylabel(f"{survey}\nCounts")
    fig.suptitle(rf"Data vs. sim, $P_{{\rm Ia}}$ > {prob_thresh}")
    axes[0, -1].legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    generated_figures_dir = pathlib.Path(__file__).parent / "generated_figures"
    os.makedirs(generated_figures_dir, exist_ok=True)
    outname = generated_figures_dir / f"data_vs_sim_DES_SDSS{tag}.png"
    plt.savefig(outname)
    plt.close()
    print(f"Saved {outname}")


def cc_decontamination_residuals(config_path, survey, prob_thresh=0.5, apply_cuts=True,
                                 return_per_realization=False):
    """Run the CC decontamination step on every simulated data-like realization of one survey, and compare the
    decontaminated counts to the true number of SNe Ia in each realization (as in test_cc_decontam).

    Only `survey` is loaded from the config, so each survey is handled independently. z bins come from the
    survey's FIT_OPTIONS. If apply_cuts, the config's SUBSET and CUTS are applied first, as sauron.py does.

    Returns z_centers, mean_res, std_ntrue (per z bin, over realizations) and n_datasets. With
    return_per_realization, also returns all_ntrue and all_ncalc, each (n_datasets, n_z_bins)."""
    args = SimpleNamespace(config=config_path, cheat_cc=False, prob_thresh=prob_thresh, plot=False, debug=False)
    runner = sauron_runner(args)
    full_cfg = runner.config
    cfg = {"FIT_OPTIONS": copy.deepcopy(full_cfg.get("FIT_OPTIONS", {})), survey: copy.deepcopy(full_cfg[survey])}

    survey_cfg = cfg[survey]
    has_data_ia = "DATA_IA" in survey_cfg
    if not has_data_ia:
        # Only DATA_ALL (e.g. SDSS): get the true Ia from the sim type column. cheat_cc=True makes
        # _load_survey_datasets split DATA_ALL into DATA_IA, which needs SNTYPECOL / IA_VALS on DATA_ALL;
        # take them from SIM_ALL if the config doesn't give them (the data-like files are sims too).
        data_cfg = survey_cfg["DATA_ALL"]
        data_cfg.setdefault("SNTYPECOL", survey_cfg["SIM_ALL"]["SNTYPECOL"])
        data_cfg.setdefault("IA_VALS", survey_cfg["SIM_ALL"]["IA_VALS"])
        runner.args.cheat_cc = True
    runner._config = cfg

    runner.unpack_dataframes()
    # Same as test_cc_decontam_SDSS: cheat only to build DATA_IA, then decontaminate for real.
    runner.args.cheat_cc = False

    if apply_cuts:
        runner.apply_cuts(survey, subset_version=True)
        runner.apply_cuts(survey)

    z_bins = runner.fit_args_dict["z_bins"][survey]
    n_datasets = runner.fit_args_dict["n_datasets"][survey]
    all_ntrue = np.empty((n_datasets, len(z_bins) - 1))
    all_ncalc = np.empty((n_datasets, len(z_bins) - 1))
    for i in range(n_datasets):
        index = i + 1
        all_ncalc[i, :] = runner.calculate_CC_contamination(prob_thresh, index, survey, debug=False)
        all_ntrue[i, :] = runner.datasets[f"{survey}_DATA_IA_{index}"].z_counts(z_bins)

    mean_res = np.mean(all_ntrue - all_ncalc, axis=0)
    std_ntrue = np.std(all_ntrue, axis=0)
    z_centers = (z_bins[:-1] + z_bins[1:]) / 2

    pulls = (all_ntrue - all_ncalc) / np.sqrt(all_ntrue)
    print(f"{survey}: {n_datasets} realizations, z_bins = {z_bins}")
    print(f"{survey}: mean residual (true - calc) per bin = {mean_res}")
    print(f"{survey}: mean pull per bin = {np.mean(pulls, axis=0)} (test tolerance {1 / np.sqrt(n_datasets):.3f})")
    if return_per_realization:
        return z_centers, mean_res, std_ntrue, n_datasets, all_ntrue, all_ncalc
    return z_centers, mean_res, std_ntrue, n_datasets


def cc_decontamination_plot(config_path=SDSS_PLUS_DES_COVERAGE_CONFIG, prob_thresh=0.5, apply_cuts=True):
    """Mean (true - decontaminated) SN Ia counts per z bin over the simulated realizations, SDSS and DES each run
    separately from the same config."""
    results = {survey: cc_decontamination_residuals(config_path, survey, prob_thresh, apply_cuts)
               for survey in ["SDSS", "DES"]}

    LaurenNicePlots()
    plt.figure(figsize=(6, 4), dpi=200)
    colors = {"SDSS": "navy", "DES": "C1"}
    rows = []
    for survey, (z_centers, mean_res, std_ntrue, n_datasets) in results.items():
        plt.errorbar(z_centers, mean_res, yerr=std_ntrue / np.sqrt(n_datasets), fmt="o", ms=5, capsize=2,
                     label=survey, color=colors[survey])
        rows.append(pd.DataFrame({"survey": survey, "z_center": z_centers, "mean_res": mean_res,
                                  "std_ntrue": std_ntrue, "n_datasets": n_datasets}))
    n_label = "/".join(str(r[3]) for r in results.values())
    if len({r[3] for r in results.values()}) == 1:
        n_label = str(next(iter(results.values()))[3])

    plt.axhline(0, color="k", ls="--")
    plt.xlabel("Redshift")
    plt.ylabel("Mean Residuals in CC SNe Counts")
    plt.title(f"Accuracy of CC Decontamination on {n_label} simulated Datasets")
    plt.legend()
    plt.tight_layout()

    generated_figures_dir = pathlib.Path(__file__).parent / "generated_figures"
    os.makedirs(generated_figures_dir, exist_ok=True)
    outname = generated_figures_dir / "cc_decontamination_accuracy.png"
    plt.savefig(outname)
    plt.close()
    pd.concat(rows, ignore_index=True).to_csv(OUTPUT_DIR / "cc_decontamination_accuracy.csv", index=False)
    print(f"Saved {outname}")

    # High-z summary from the notebook (DES only reaches z > 0.4).
    z_centers, mean_res, std_ntrue, n_datasets = results["DES"]
    hi_z = z_centers > 0.4
    mean_hi_z = np.mean(mean_res[hi_z])
    quad_err = np.sqrt(np.sum(std_ntrue[hi_z] ** 2)) / (np.sum(hi_z) * np.sqrt(n_datasets))
    print("DES mean residual at z > 0.4:", mean_hi_z)
    print("DES error on mean residual at z > 0.4:", quad_err)
    return results


def fig_4_and_6():
    outpath = run_a_cmd(SDSS_PLUS_DES_COVERAGE_CONFIG, ["/home/colefmeldorf/sauron/summary_plot.png"])
    generated_figures_dir = pathlib.Path(__file__).parent / "generated_figures"

    df = pd.read_csv(outpath)
    df = df[df["survey"].str.contains("combined")]
    sauron_coverage_scatterplot(df,
    outpath=generated_figures_dir / "test_coverage_sys_scatter_SDSS_plus_DES.png")

    cc_decontamination_plot(SDSS_PLUS_DES_COVERAGE_CONFIG)



def fig_5():
    phot_redshift_plot(DES_ONLY_RATE_CONFIG, "DES", base_path_sim = DES_DATALIKE_SIM)
    phot_redshift_plot(SDSS_ONLY_RATE_CONFIG, "SDSS", base_path_sim = SDSS_DATALIKE_SIM)


def fig_7():
    starttime = time.time()
    run_a_cmd(DES_SDSS_SHAREDBINS, ["/home/colefmeldorf/sauron/summary_plot.png"])
    binned_rate_plot(starttime)


def fig_10():
    # Right panel 80% as wide in beta; Dilday's long beta error bar is allowed to run off the edges.
    run_a_cmd(SDSS_PLUS_DES_RATE_CONFIG, ["/home/colefmeldorf/sauron/summary_plot.png"],
              extra_args=["--summary-xzoom", "0.8"])


def fig_11():
    run_a_cmd(POWER_LAW_DTD_CONFIG, ["/home/colefmeldorf/sauron/summary_plot.png"])


def fig_12():
    run_a_cmd(APLUSB_CONFIG, ["/home/colefmeldorf/sauron/summary_plot.png"])


def fig_13():
    outpath = run_a_cmd(HOURGLASS_CONFIG, ["/home/colefmeldorf/sauron/summary_plot.png"])
    binned_rate_hourglass(pd.read_csv(outpath))


def fig_14():
    run_a_cmd(HOURGLASS_PROMPT_CONFIG, ["/home/colefmeldorf/sauron/summary_plot.png"])


def fig_15():
    outpath = run_a_cmd(HOURGLASS_PROMPT_BINNED_CONFIG, ["/home/colefmeldorf/sauron/summary_plot.png"] )
    binned_dtd_plot(pd.read_csv(outpath))


def hourglass_rate_vs_z_plot(df14, df15, eta_true=1.38e-4, fP_true=0.59, error_col="stat_error",
                             rates_file=None):
    """SN Ia rate vs z for the Hourglass (Roman) realizations behind figs 14 and 15.

    Top: each realization's binned rate (fig 15's run, stat errors) and its prompt-fraction fit (fig 14's fit
    on every realization), with the true rate the simulation drew from (the RATE_PARAMS file in fig 14's
    config) and the model at the true parameters. Realizations share a colour between points and curve.
    Bottom: everything divided by the true rate, plus the mean binned rate over realizations (error of mean).
    """
    from dtd_functions import dtd_rate
    LaurenNicePlots()
    cfg = yaml.safe_load(open(HOURGLASS_PROMPT_CONFIG))["HOURGLASS"]
    if rates_file is None:
        rates_file = cfg["FIT_OPTIONS"]["RATE_PARAMS"]
    z_file, r_file = np.loadtxt(rates_file, unpack=True)
    data_glob = yaml.safe_load(open(HOURGLASS_PROMPT_BINNED_CONFIG))["HOURGLASS"]["DATA_ALL"]["PATH"]
    labels14 = _realization_labels(data_glob, len(df14))
    labels15 = _realization_labels(data_glob, len(df15))
    if sorted(labels14) != sorted(labels15):
        raise ValueError(f"fig 14 and fig 15 runs have different realizations: {labels14} vs {labels15}")
    labels = sorted(labels15)
    row14 = {lab: i for i, lab in enumerate(labels14)}
    row15 = {lab: i for i, lab in enumerate(labels15)}

    z_edges = _hourglass_z_edges(HOURGLASS_PROMPT_BINNED_CONFIG, df15)
    z_c = 0.5 * (z_edges[1:] + z_edges[:-1])
    n_z = len(z_c)
    rates = df15[[f"param_{i}" for i in range(n_z)]].to_numpy()
    errs = df15[[f"param_{i}_{error_col}" for i in range(n_z)]].to_numpy()

    model = dtd_rate(prompt_fraction_DTD, csfr_func=csfr_double_power_law_uncorrected)
    z_fine = np.linspace(z_edges[0], z_edges[-1], 200)
    true_file_fine = np.interp(z_fine, z_file, r_file)
    true_file_c = np.interp(z_c, z_file, r_file)
    true_model_fine = model(z_fine, (eta_true, fP_true))

    colors = plt.cm.tab10(np.arange(len(labels)))
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(8, 7.5), sharex=True, gridspec_kw={"height_ratios": [2, 1.3]})
    offsets = (np.arange(len(labels)) - (len(labels) - 1) / 2) * 0.006  # small z jitter so bars don't overlap
    print("Binned rate / true rate (file), per realization:")
    for k, lab in enumerate(labels):
        r15, r14 = row15[lab], row14[lab]
        eta, fP = df14["eta_{Ia}"].iloc[r14], df14["f_P"].iloc[r14]
        fit_fine = model(z_fine, (eta, fP))
        ax.errorbar(z_c + offsets[k], rates[r15] * 1e5, yerr=errs[r15] * 1e5, fmt="o", ms=3, lw=0.8,
                    color=colors[k], alpha=0.8)
        ax.plot(z_fine, fit_fine * 1e5, color=colors[k], lw=1, alpha=0.9,
                label=rf"{lab}: $f_P$={fP:.3f}, $\eta$={eta * 1e4:.2f}e-4")
        axr.plot(z_c + offsets[k], rates[r15] / true_file_c, "o", ms=3, color=colors[k], alpha=0.6)
        axr.plot(z_fine, fit_fine / true_file_fine, color=colors[k], lw=1, alpha=0.9)
        print(f"  {lab}:", np.round(rates[r15] / true_file_c, 3))
    ax.plot(z_fine, true_file_fine * 1e5, color="k", lw=2.2, label="True rate (simulation input file)")
    ax.plot(z_fine, true_model_fine * 1e5, color="0.5", lw=1.5, ls="--",
            label=rf"Model at true values ($f_P$={fP_true}, $\eta$={eta_true * 1e4:.2f}e-4)")

    ratio = rates / true_file_c
    mean_ratio = ratio.mean(0)
    mean_err = ratio.std(0, ddof=1) / np.sqrt(len(ratio))
    axr.errorbar(z_c, mean_ratio, yerr=mean_err, fmt="D", ms=5, color="0.25", mec="k", lw=1.5, capsize=2,
                 zorder=5, label=f"Mean binned rate of {len(ratio)} (error of mean)")
    axr.axhline(1, color="k", lw=1.5)
    axr.plot(z_fine, true_model_fine / true_file_fine, color="0.5", lw=1.5, ls="--")
    print("Mean binned / true:", np.round(mean_ratio, 3))
    print("  pull of mean:", np.round((mean_ratio - 1) / mean_err, 1))
    print("Model at true values / true file, at bin centres:",
          np.round(model(z_c, (eta_true, fP_true)) / true_file_c, 4))

    ax.set_ylabel(r"SN Ia rate [$10^{-5}$ yr$^{-1}$ Mpc$^{-3}$]")
    ax.set_title("Hourglass (Roman) realizations: binned rate (fig 15 run) and prompt-fraction fit (fig 14)",
                 fontsize=10)
    ax.legend(fontsize=7, loc="upper left", ncol=1)
    axr.set_ylabel("Rate / true rate")
    axr.set_xlabel("Redshift")
    axr.legend(fontsize=7, loc="upper right")
    axr.set_ylim(0.85, 1.15)
    fig.tight_layout()
    outpath = pathlib.Path(__file__).parent / "generated_figures" / "hourglass_rate_vs_z_fig14_fig15.png"
    fig.savefig(outpath, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("saved to", outpath)
    return outpath


HOURGLASS_CHEAT_RUNS = {  # label -> (output csv, cheat description)
    "Nominal (photo-z, classifier)": "fig_15_nosyscov.csv",
    "True types (--cheat_cc)": "fig_15_cheat_types.csv",
    "True redshifts": "fig_15_cheat_truez.csv",
    "True types + true redshifts": "fig_15_cheat_both.csv",
}


def hourglass_cheat_rate_plot(runs=None, error_col="stat_error"):
    """Binned Hourglass (fig 15 config) rate / true rate vs z, for the nominal run and the cheat runs (true types,
    true redshifts, both), to find which step makes the low-z excess. All runs without systematic covariance.
    Top: mean over the realizations (error of the mean) for each run. Bottom: one panel per run with every
    realization."""
    LaurenNicePlots()
    runs = HOURGLASS_CHEAT_RUNS if runs is None else runs
    cfg = yaml.safe_load(open(HOURGLASS_PROMPT_CONFIG))["HOURGLASS"]
    z_file, r_file = np.loadtxt(cfg["FIT_OPTIONS"]["RATE_PARAMS"], unpack=True)
    colors = ["0.2", "#1f77b4", "#d62728", "#2ca02c"]
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, len(runs), height_ratios=[1.6, 1], hspace=0.3, wspace=0.08)
    ax = fig.add_subplot(gs[0, :])
    offsets = (np.arange(len(runs)) - (len(runs) - 1) / 2) * 0.012
    for k, (label, fname) in enumerate(runs.items()):
        df = pd.read_csv(OUTPUT_DIR / fname)
        z_edges = _hourglass_z_edges(HOURGLASS_PROMPT_BINNED_CONFIG, df)
        z_c = 0.5 * (z_edges[1:] + z_edges[:-1])
        n_z = len(z_c)
        true_c = np.interp(z_c, z_file, r_file)
        ratio = df[[f"param_{i}" for i in range(n_z)]].to_numpy() / true_c
        rel_err = df[[f"param_{i}_{error_col}" for i in range(n_z)]].to_numpy() / true_c
        mean, sem = ratio.mean(0), ratio.std(0, ddof=1) / np.sqrt(len(ratio))
        ax.errorbar(z_c + offsets[k], mean, yerr=sem, fmt="o-", ms=5, lw=1.3, capsize=2, color=colors[k],
                    label=f"{label} (mean of {len(ratio)})")
        chi2_mean = np.sum(((mean - 1) / sem) ** 2)
        print(f"{label}: mean ratio z<0.65: {mean[z_c < 0.65].mean():.4f}, 0.65<z<1.05: "
              f"{mean[(z_c > 0.65) & (z_c < 1.05)].mean():.4f}, z>1.05: {mean[z_c > 1.05].mean():.4f};"
              f" chi2(mean=1) = {chi2_mean:.1f} / {n_z}")
        print("   ", np.round(mean, 3))
        axs = fig.add_subplot(gs[1, k], sharey=None if k == 0 else fig.axes[1])
        for r in range(len(ratio)):
            axs.plot(z_c, ratio[r], "o", ms=2.5, color=colors[k], alpha=0.35)
        axs.errorbar(z_c, mean, yerr=sem, fmt="-", lw=1.5, color=colors[k])
        axs.fill_between(z_c, 1 - np.median(rel_err, 0), 1 + np.median(rel_err, 0), color="0.85", zorder=0,
                         label="Typical single-realization error")
        axs.axhline(1, color="k", lw=1)
        axs.set_title(label, fontsize=9)
        axs.set_ylim(0.8, 1.2)
        axs.set_xlabel("Redshift")
        if k == 0:
            axs.set_ylabel("Rate / true")
            axs.legend(fontsize=7, loc="lower left")
        else:
            axs.tick_params(labelleft=False)
    noise_path = OUTPUT_DIR / "hourglass_denominator_noise.npz"  # from hourglass_generation_efficiency_decomposition.py
    if noise_path.exists():
        nz = np.load(noise_path)
        ax.fill_between(nz["zc"], 1 - nz["err_den"], 1 + nz["err_den"], color="0.8", alpha=0.7, zorder=0, step="mid",
                        label="Denominator-sim stat. noise (1$\\sigma$, shared by all realizations)")
    ax.axhline(1, color="k", lw=1.2)
    ax.set_ylabel("Mean binned rate / true rate")
    ax.set_xlabel("Redshift")
    ax.set_title("Hourglass (Roman) binned rate, fig 15 config: nominal vs cheat runs (stat errors, no sys cov)",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    ax.set_ylim(0.9, 1.1)
    outpath = pathlib.Path(__file__).parent / "generated_figures" / "hourglass_cheat_rate_vs_z.png"
    fig.savefig(outpath, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("saved to", outpath)
    return outpath


def fig_14_15_rate():
    """Rate vs z for every Hourglass realization: fig 15's binned rates, fig 14's fits, and the truth.
    Reads the outputs of fig_15 and fig_14_15_realizations, so run those first."""
    hourglass_rate_vs_z_plot(pd.read_csv(OUTPUT_DIR / "fig_14_15_realizations.csv"),
                             pd.read_csv(OUTPUT_DIR / "fig_15.csv"))


def fig_14_15_realizations():
    """fig 14's fit rerun on every realization, shown next to fig 15's per-realization binned DTD.
    Reads fig 15's output, so run fig_15 first."""
    outpath = run_a_cmd(HOURGLASS_PROMPT_ALLREAL_CONFIG, [])
    realizations_plot(pd.read_csv(outpath), pd.read_csv(OUTPUT_DIR / "fig_15.csv"))


def fig_4_6_dtd_realizations():
    """The 50 DES+SDSS coverage realizations: fig 4/6's power-law (alpha, beta) next to the binned DTD
    recovered from a binned-rate run of the same config. Reads fig 4/6's output, so run fig_4_and_6 first."""
    outpath = run_a_cmd(SDSS_PLUS_DES_COVERAGE_BINNED_CONFIG, [])
    des_sdss_realizations_plot(pd.read_csv(OUTPUT_DIR / "fig_4_and_6.csv"), pd.read_csv(outpath))


# Spectroscopic TYPE codes in the data FITRES files.
#   Non-Ia = every spectroscopically confirmed non-Ia transient (CC, SLSN, AGN, TDE, ...), not split by subtype.
#   SDSS: Sako+18 Table 3 (SNDATA_ROOT/lcmerge/SDSS_allCandidates+BOSS/*.README).
#         Ia = SNIa (118, 120); non-Ia = AGN (110), SNIb (111, 115), SNIc (112), SNII (113, 117), SLSN (114).
#         Photometric types (101-106), SNIa? (119), Variable (5, not spec-typed) and Unknown (0) are excluded.
#   DES:  SNTYPE key (SNDATA_ROOT/lcmerge/DES-SN5YR/DES-SN5YR_DES/*.README).
#         Ia = SNIa (1); non-Ia = SNIIb (23), SNII (29), SNIb (32), SNIc (33), SNIbc (39), SLSN-I (41),
#         SLSN-II (66), AGN (80), TDE (81), M-Star (82).
#         Uncertain "?" types (1xx), SNIa-pec (4), SNI (5, Ia vs Ibc ambiguous) and NO_TYPE (0) are excluded.
SPEC_TYPE_COL = "TYPE"
SPEC_TYPES = {
    "SDSS": {"IA": [118, 120], "NONIA": [110, 111, 112, 113, 114, 115, 117]},
    "DES": {"IA": [1], "NONIA": [23, 29, 32, 33, 39, 41, 66, 80, 81, 82]},
}


def _masked_z_counts(dataset, mask, z_bins, prob_thresh=None):
    """z_counts of an SN_dataset restricted to a boolean mask over its rows."""
    sub = copy.copy(dataset)
    sub.df = dataset.df[mask]
    if prob_thresh is not None:
        sub.df = sub.df[sub.prob_scone() > prob_thresh]
    if len(sub.df) == 0:  # binned_statistic can't handle an empty sample
        return np.zeros(len(z_bins) - 1)
    return sub.z_counts(z_bins)


def spec_confirmed_decontamination(config_path, prob_thresh=0.5):
    """Run only the spectroscopically confirmed (Ia + non-Ia) data through sauron's cuts and non-Ia decontamination step.

    Returns {survey: dict of per-z-bin arrays} with the true spec-Ia counts and the sauron-predicted Ia counts
    (CUTS, then SCONE cut, then the sim bias correction in calculate_CC_contamination)."""
    args = SimpleNamespace(config=config_path, cheat_cc=False, prob_thresh=prob_thresh, plot=False, debug=False)
    runner = sauron_runner(args)
    # Tell SN_dataset to load the spec-type column for DATA_ALL (it only keeps it if SPEC_IA_VALS is set).
    cfg = copy.deepcopy(runner.config)
    for survey, types in SPEC_TYPES.items():
        if survey in cfg:
            cfg[survey]["DATA_ALL"]["SPEC_IA_VALS"] = types["IA"]
            cfg[survey]["DATA_ALL"]["SPEC_TYPE_COL"] = SPEC_TYPE_COL
    runner._config = cfg

    runner.parse_global_fit_options()
    runner.unpack_dataframes()

    results = {}
    for survey in runner.surveys:
        if survey not in SPEC_TYPES:
            print(f"No spec types defined for {survey}, skipping.")
            continue
        ia_vals, nonia_vals = SPEC_TYPES[survey]["IA"], SPEC_TYPES[survey]["NONIA"]
        index = 1  # Real data has a single DATA_ALL file.
        data_key = f"{survey}_DATA_ALL_{index}"
        data = runner.datasets[data_key]
        if data.spec_type_col is None:
            raise ValueError(f"Spec type column '{SPEC_TYPE_COL}' was not loaded for {data_key}.")

        # Keep only spec-confirmed Ia and non-Ia, then apply the same cuts as sauron.py.
        n_before = len(data.df)
        data.df = data.df[data.df[SPEC_TYPE_COL].isin(ia_vals + nonia_vals)]
        print(f"{survey}: kept {len(data.df)} / {n_before} data SNe with a spec Ia or non-Ia type")
        runner.apply_cuts(survey, subset_version=True)
        runner.apply_cuts(survey)

        data = runner.datasets[data_key]  # apply_cut rebinds .df, the object is the same
        z_bins = runner.fit_args_dict["z_bins"][survey]
        is_ia = data.df[SPEC_TYPE_COL].isin(ia_vals)

        # The decontamination step itself (SCONE cut + bias correction), exactly as sauron runs it.
        n_pred = np.asarray(runner.calculate_CC_contamination(prob_thresh, index, survey), dtype=float)

        # Pieces for bookkeeping.
        n_true = _masked_z_counts(data, is_ia, z_bins)
        n_nonia = _masked_z_counts(data, ~is_ia, z_bins)
        n_ia_scone = _masked_z_counts(data, is_ia, z_bins, prob_thresh)
        n_nonia_scone = _masked_z_counts(data, ~is_ia, z_bins, prob_thresh)
        n_scone = n_ia_scone + n_nonia_scone
        bias = runner.datasets[f"{survey}_SIM_ALL"].z_counts(z_bins, prob_thresh=prob_thresh) / \
            runner.datasets[f"{survey}_SIM_IA"].z_counts(z_bins)
        bias = np.nan_to_num(bias, nan=1.0, posinf=1.0, neginf=1.0)
        if not np.allclose(n_scone / bias, n_pred):
            print(f"WARNING: {survey} n_scone / bias_correction does not reproduce calculate_CC_contamination; "
                  "the table below may not match the method sauron used.")

        table = pd.DataFrame({
            "z_lo": z_bins[:-1], "z_hi": z_bins[1:],
            "N_Ia_true": n_true, "N_nonIa_true": n_nonia,
            "N_Ia_scone": n_ia_scone, "N_nonIa_scone": n_nonia_scone,
            "bias_corr": bias, "N_Ia_pred": n_pred,
            "pred-true": n_pred - n_true,
        })
        print(f"\n{survey} spec-confirmed sample, PROB_SCONE > {prob_thresh}:\n"
              f"{table.to_string(index=False, float_format=lambda v: f'{v:.3f}')}")
        print(f"{survey} totals: true Ia = {n_true.sum():.0f}, predicted Ia = {n_pred.sum():.1f} "
              f"(ratio {n_pred.sum() / n_true.sum():.3f}); non-Ia before SCONE cut = {n_nonia.sum():.0f}, "
              f"non-Ia passing SCONE = {n_nonia_scone.sum():.0f}, Ia lost to SCONE = {(n_true - n_ia_scone).sum():.0f}\n")

        results[survey] = dict(z_bins=z_bins, n_true=n_true, n_pred=n_pred, n_scone=n_scone, n_nonia=n_nonia,
                               n_nonia_scone=n_nonia_scone, n_ia_scone=n_ia_scone, bias=bias, table=table)
    return results


def figure_XX(prob_thresh=0.5, show_uncorrected=False):
    """Spectroscopically confirmed data only: number of true SNe Ia (from spec typing) vs. the number of SNe Ia
    sauron predicts after the CUTS, the SCONE cut and the bias correction of the non-Ia decontamination step.

    show_uncorrected: also draw the predicted Ia before the bias correction (everything passing the cuts and the
    SCONE cut) in the count and residual panels. Saved under a separate filename so the default figure is kept."""
    results = spec_confirmed_decontamination(SDSS_PLUS_DES_RATE_CONFIG, prob_thresh=prob_thresh)
    LaurenNicePlots()

    surveys = list(results.keys())
    fig, axes = plt.subplots(2, len(surveys), figsize=(6 * len(surveys), 6.5), dpi=200, sharex="col",
                             gridspec_kw={"height_ratios": [3, 1.3]}, squeeze=False)
    for j, survey in enumerate(surveys):
        r = results[survey]
        z_bins = r["z_bins"]
        z_centers = 0.5 * (z_bins[:-1] + z_bins[1:])
        dz = 0.15 * np.diff(z_bins)
        ax, ax_res = axes[0, j], axes[1, j]

        # Prediction as a histogram; real (spec-typed) data as points with Poisson errors.
        ax.stairs(r["n_pred"], z_bins, color="C3", lw=2, label="Predicted Ia (cuts + SCONE + bias corr.)")
        if show_uncorrected:
            ax.stairs(r["n_scone"], z_bins, color="C0", lw=1.5, ls="--",
                      label="Predicted Ia, no bias corr. (cuts + SCONE)")
        ax.errorbar(z_centers - dz, r["n_true"], yerr=np.sqrt(r["n_true"]), fmt="o", ms=5, color="black",
                    label="True Ia (spec)")
        has_nonia = r["n_nonia"] > 0  # skip empty non-Ia bins so they don't clutter the zero line
        ax.errorbar(z_centers[has_nonia] + dz[has_nonia], r["n_nonia"][has_nonia],
                    yerr=np.sqrt(r["n_nonia"][has_nonia]), fmt="^", ms=5, color="C2", label="True non-Ia (spec)")
        ax.set_ylabel("Counts")
        ax.set_title(survey)
        ax.text(0.97, 0.97,
                f"True Ia: {r['n_true'].sum():.0f}\nPredicted Ia: {r['n_pred'].sum():.1f}\n"
                + (f"Predicted Ia, no bias corr.: {r['n_scone'].sum():.0f}\n" if show_uncorrected else "") +
                f"Non-Ia passing SCONE: {r['n_nonia_scone'].sum():.0f} / {r['n_nonia'].sum():.0f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

        # Same pull definition as run_decontamination: (pred - true) / sqrt(true).
        with np.errstate(divide="ignore", invalid="ignore"):
            pull = (r["n_pred"] - r["n_true"]) / np.sqrt(r["n_true"])
        ax_res.plot(z_centers, pull, "s", ms=5, color="C3")
        if show_uncorrected:
            with np.errstate(divide="ignore", invalid="ignore"):
                pull_unc = (r["n_scone"] - r["n_true"]) / np.sqrt(r["n_true"])
            ax_res.plot(z_centers, pull_unc, "D", ms=4, mfc="none", color="C0")
        ax_res.axhline(0, color="k", ls="--", lw=1)
        ax_res.set_xlabel("Redshift")
        ax_res.set_ylabel(r"(Pred $-$ True) / $\sqrt{\rm True}$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 2 if show_uncorrected else 3), fontsize=9, bbox_to_anchor=(0.5, 0.95))
    fig.suptitle("Spectroscopically confirmed SNe: true vs. predicted Ia after non-Ia decontamination")
    plt.tight_layout(rect=(0, 0, 1, 0.89 if show_uncorrected else 0.92))

    generated_figures_dir = pathlib.Path(__file__).parent / "generated_figures"
    os.makedirs(generated_figures_dir, exist_ok=True)
    suffix = "_with_uncorrected" if show_uncorrected else ""
    outname = generated_figures_dir / f"spec_confirmed_nonIa_decontamination{suffix}.png"
    plt.savefig(outname)
    plt.close()
    for survey in surveys:
        results[survey]["table"].to_csv(OUTPUT_DIR / f"spec_confirmed_nonIa_decontamination_{survey}.csv", index=False)
    print(f"Saved {outname}")
    return results


def _count_sne_passing_cuts(config_path=SDSS_PLUS_DES_RATE_CONFIG, prob_thresh=0.5):
    """Number of data SNe per survey after the CUTS, the redshift range and PROB_SCONE > prob_thresh
    (the same selection as fig_3_point_5 and --prob_thresh in run_a_cmd)."""
    counts = {}
    for survey in ["DES", "SDSS"]:
        _, data = load_nominal_sim_and_data(config_path, survey)
        counts[survey] = int((data["PROB_SCONE"] > prob_thresh).sum())
    return counts


def write_latex_results(prob_thresh=0.5):
    """Count the data SNe, then write the LaTeX macros file (see latex_results.py)."""
    try:
        sn_counts = _count_sne_passing_cuts(prob_thresh=prob_thresh)
    except Exception as e:  # keep writing the fit results even if a FITRES file is unavailable
        print(f"Could not count SNe for LaTeX results: {e}")
        sn_counts = None
    return latex_results.write_latex_results(OUTPUT_DIR, sn_counts=sn_counts, prob_thresh=prob_thresh)


# Figure 2 is a diagram. Map each figure label to the function(s) that produce it.
# Some functions make several figures, so they appear under more than one label.
FIGURE_FUNCTIONS = {
    "1": [fig_1_left_3_left_and_8, fig_1_right_3_right_and_9],
    "3": [fig_1_left_3_left_and_8, fig_1_right_3_right_and_9],
    "8": [fig_1_left_3_left_and_8],
    "9": [fig_1_right_3_right_and_9],
    "3.5": [fig_3_point_5],
    "4": [fig_4_and_6],
    "6": [fig_4_and_6],
    "5": [fig_5],
    "7": [fig_7],
    "10": [fig_10],
    "11": [fig_11],
    "12": [fig_12],
    "13": [fig_13],
    "14": [fig_14],
    "15": [fig_15],
    "14_15": [fig_14_15_realizations],
    "14_15_rate": [fig_14_15_rate],
    "4_6_dtd": [fig_4_6_dtd_realizations],
    "XX": [figure_XX],
}

ALL_FIG_FUNCTIONS = [
    fig_1_left_3_left_and_8,
    fig_1_right_3_right_and_9,
    fig_3_point_5,
    fig_4_and_6,
    fig_5,
    fig_7,
    fig_10,
    fig_11,
    fig_12,
    fig_13,
    fig_14,
    fig_15,
    fig_14_15_realizations,
    fig_4_6_dtd_realizations,
    figure_XX,
]


def run_all_fig_scripts():
    for func in ALL_FIG_FUNCTIONS:
        func()
    write_latex_results()


def run_selected_figs(selections):
    """Run the functions for the given figure labels (e.g. "4", "3.5", "XX") or function names,
    each function at most once, in the order requested."""
    by_name = {f.__name__: f for f in ALL_FIG_FUNCTIONS}
    to_run = []
    for sel in selections:
        key = sel.upper() if sel.lower() == "xx" else sel
        if key in FIGURE_FUNCTIONS:
            funcs = FIGURE_FUNCTIONS[key]
        elif sel in by_name:
            funcs = [by_name[sel]]
        else:
            raise SystemExit(f"Unknown figure '{sel}'. Choices: {', '.join(FIGURE_FUNCTIONS)} "
                             f"or a function name ({', '.join(by_name)}).")
        for f in funcs:
            if f not in to_run:
                to_run.append(f)
    for f in to_run:
        print(f"Running {f.__name__}")
        f()
    write_latex_results()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Make paper figures. With no arguments, makes all of them.")
    parser.add_argument("figures", nargs="*",
                        help=f"Figure labels ({', '.join(FIGURE_FUNCTIONS)}) or function names to run.")
    parser.add_argument("--list", action="store_true", help="List figure labels and their functions, then exit.")
    parser.add_argument("--latex-only", action="store_true",
                        help="Only rewrite the LaTeX results file from the existing output CSVs.")
    args = parser.parse_args()

    if args.latex_only:
        write_latex_results()
    elif args.list:
        for label, funcs in FIGURE_FUNCTIONS.items():
            print(f"{label:>4}: {', '.join(f.__name__ for f in funcs)}")
    elif args.figures:
        run_selected_figs(args.figures)
    else:
        run_all_fig_scripts()
