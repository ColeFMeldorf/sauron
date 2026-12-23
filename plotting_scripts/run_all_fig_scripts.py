import copy
import glob
import os
import re
import pathlib
import subprocess
import sys
import numpy as np
import yaml
import pandas as pd
from matplotlib import pyplot as plt
import time
from tests.test_sauron import sauron_coverage_scatterplot
from plotting import LaurenNicePlots, save_png_and_pdf
from scipy.optimize import nnls
from scipy.linalg import solve_triangular
from scipy import stats as scipy_stats
from config_loader import load_config
from runner import sauron_runner, cosmo as SAURON_COSMO
from funcs import bin_average_nodes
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
# fig 13 before 2026-12-17 (fig_13_old)
HOURGLASS_CONFIG = "/home/colefmeldorf/sauron/config_files/config_hourglass_photoz.yml"
# fig 13: the same on the CFM_HOURGLASS2_WITHSYS sims (repaired SCONE model), with the 2026-12-17 LCFIT top-up
HOURGLASS_WITHSYS_CONFIG = "/home/colefmeldorf/sauron/config_files/config_hourglass_photoz_withsys_topup.yml"
HOURGLASS_PROMPT_CONFIG = "/home/colefmeldorf/sauron/config_files/config_hourglass_prompt.yml"
HOURGLASS_PROMPT_BINNED_CONFIG = "/home/colefmeldorf/sauron/config_files/config_hourglass_prompt_binned.yml"
# fig 14's config, but on every realization (DATA_ALL wildcard, as in the binned config)
HOURGLASS_PROMPT_ALLREAL_CONFIG = "/home/colefmeldorf/sauron/config_files/config_hourglass_prompt_allreal.yml"
# Figs 14 and 15 since 2026-12-10: one realization of the new prompt sims (CFM_HG2_PROMPT_FAST1 v0001) with the
# CFM_HOURGLASS2_WITHSYS denominator. fig_14_15_realizations still uses the old CFM_HG2_PROMPT configs above.
HOURGLASS_PROMPT_FAST1_CONFIG = "/home/colefmeldorf/sauron/config_files/config_hourglass_prompt_fast1.yml"
HOURGLASS_PROMPT_FAST1_BINNED_CONFIG = "/home/colefmeldorf/sauron/config_files/config_hourglass_prompt_fast1_binned.yml"
# Figs 14 and 15 on all 20 CFM_HG2_PROMPT_WITHSYS realizations (fast1 configs with DATA_ALL -> the 20 merged files)
HOURGLASS_PROMPT_WITHSYS20_CONFIG = "/home/colefmeldorf/sauron/config_files/config_hourglass_prompt_withsys20.yml"
HOURGLASS_PROMPT_WITHSYS20_BINNED_CONFIG = \
    "/home/colefmeldorf/sauron/config_files/config_hourglass_prompt_withsys20_binned.yml"

FIG_OUTPUT_DIR = "generated_figures_fresh"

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
    generated_figures_dir = pathlib.Path(__file__).parent / FIG_OUTPUT_DIR
    os.makedirs(generated_figures_dir, exist_ok=True)
    new_path = generated_figures_dir / os.path.basename(path)
    # Check that the new path isn't already existing
    if new_path.stem == "summary_plot":
        new_path = new_path.with_stem(f"summary_plot_{caller}")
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
    # Show sauron's output live and also save it to OUTPUT_DIR/<caller>.log; latex_results reads the
    # cut-flow table that sauron logs from there.
    log_path = OUTPUT_DIR / f"{caller}.log"
    with open(log_path, "w") as log_fh:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            log_fh.write(line)
        returncode = proc.wait()
    if returncode != 0:
        raise RuntimeError(f"Command failed with exit code {returncode}; full output in {log_path}")
    print(f"Successfully ran {get_function_name()}")
    for f in files_to_get:  # sauron saves each of these .png files as a .pdf too
        for suffix in (".png", ".pdf"):
            fetch_from_path_and_check_new((outpath / f).with_suffix(suffix), starttime, caller)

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


def decontaminated_ia_counts(runner, prob_thresh, index, survey):
    """calculate_CC_contamination counts, corrected for the simulated Ia lost to the P_Ia cut.

    calculate_CC_contamination returns the number of Ia that pass the cut (the fit puts the lost ones in eff_ij).
    These figures compare with all true Ia, so divide by the simulated pass fraction per observed-z bin."""
    z_bins = runner.fit_args_dict["z_bins"][survey]
    sim_ia = runner.datasets[f"{survey}_SIM_IA"]
    n_all, n_pass = sim_ia.z_counts(z_bins), sim_ia.z_counts(z_bins, prob_thresh=prob_thresh)
    n_calc = np.asarray(runner.calculate_CC_contamination(prob_thresh, index, survey, debug=False), dtype=float)
    return n_calc * np.divide(n_all, n_pass, out=np.ones_like(n_all), where=n_pass > 0)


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
        n_calc = decontaminated_ia_counts(runner, PROB_THRESH, index, survey)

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
    generated_figures_dir = pathlib.Path(__file__).parent / FIG_OUTPUT_DIR
    save_png_and_pdf(plt.gcf(), generated_figures_dir / f"photometric_redshift_performance_{survey}.png", bbox_inches='tight')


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
    generated_figures_dir = pathlib.Path(__file__).parent / FIG_OUTPUT_DIR
    save_png_and_pdf(plt.gcf(), generated_figures_dir / "binned_rate_comparison.png")


def turnover_power_law(z, x, z_turn=1):
    alpha1, beta1, alpha2, beta2 = x
    fJ = np.where(z < z_turn,
                alpha1 * (1 + z)**beta1,
                alpha2 * (1 + z)**beta2)
    return fJ


def binned_rate_hourglass(df, z_bins=None, tag="", n_drop_high=0, show_predicted=False):
    """n_drop_high: leave out this many of the highest-z bins (they are still fit, just not plotted).
    show_predicted: in the uncertainty panel, also plot sauron's own predicted 1-sigma (param_i_stat_error), mean over
    realizations with the min-max range as error bars, to compare with the scatter between realizations."""
    LaurenNicePlots()

    plt.figure(figsize=(10, 5), dpi = 200)

    plt.subplot(1, 2, 1)
    if z_bins is None:
        z_bins = np.linspace(0.2, 2.8, 16)
    z_centers = 0.5 * (z_bins[1:] + z_bins[:-1])

    all_results = np.zeros((len(df), len(z_centers)))
    for row in df.iterrows():
        rate_vals = [row[1][f"param_{i}"] for i in range(len(z_centers))]
        all_results[row[0], :] = rate_vals
    all_pred_err = df[[f"param_{i}_stat_error" for i in range(len(z_centers))]].to_numpy()
    if n_drop_high:
        z_centers, all_results = z_centers[:-n_drop_high], all_results[:, :-n_drop_high]
        all_pred_err = all_pred_err[:, :-n_drop_high]
    # Paper style: visible markers (LaurenNicePlots sets lines.markersize 1), black Roman points, light-blue S20.
    s20_color = "#348ABD"
    point_style = dict(fmt="o", ms=5, capsize=0)

    mean_rate = np.mean(all_results, axis=0)
    # 1-sigma = standard deviation across realizations (the 16-84 percentiles of only 14-20 realizations
    # scatter by ~20% from sampling alone, which made the error bars jagged)
    rate_std = np.std(all_results, axis=0, ddof=1)

    z_fine = np.linspace(z_centers[0], z_centers[-1], 100)
    plt.plot(z_fine, turnover_power_law(z_fine, [2.27e-5, 1.7, 7.5e-5, -0.1]), label = "Simulated Rate", color = "gray", ls = "--")

    unc_high = unc_low = rate_std
    plt.errorbar(z_centers, mean_rate, yerr=[unc_low, unc_high], color="black", label="Roman Forecast", **point_style)
    plt.xlabel("Redshift")
    plt.ylabel("Volumetric Rate (SNe yr$^{-1}$ Mpc$^{-3}$)")
    plt.ticklabel_format(axis="y", style="sci", scilimits=(-5, -5))  # "1e-5" offset label, as in the paper

    # Redshift values and symmetric errors
    redshift = np.array([0.07, 0.19, 0.33, 0.44, 0.61, 0.81, 1.05, 1.73])
    redshift_err = np.array([0.06, 0.06, 0.08, 0.03, 0.14, 0.07, 0.17, 0.52])

    # R_Ia values with asymmetric errors [lower, upper]
    R_Ia = np.array([0.28, 0.30, 0.38, 0.35, 0.47, 0.60, 0.76, 0.61]) *1e-4
    R_Ia_err_lo = np.array([0.03, 0.02, 0.02, 0.04, 0.03, 0.04, 0.06, 0.10])*1e-4
    R_Ia_err_hi = np.array([0.04, 0.02, 0.02, 0.05, 0.03, 0.04, 0.06, 0.14])*1e-4

    # plt.errorbar expects asymmetric errors as shape (2, N): [lower, upper]
    R_Ia_err = np.array([R_Ia_err_lo, R_Ia_err_hi])

    plt.errorbar(redshift, R_Ia, xerr=redshift_err, yerr=R_Ia_err, color=s20_color, label="S20 Data Compendium",
                 **point_style)
    plt.legend(loc="lower right")
    ########################################################################

    plt.subplot(1, 2, 2)
    plt.grid(True)
    plt.errorbar(redshift, (R_Ia_err_hi + R_Ia_err_lo)/2, xerr=redshift_err, color=s20_color,
                 label="S20 Data Compendium", **point_style)
    mean_err = (unc_high + unc_low) / 2
    if show_predicted:
        # 68% interval on a standard deviation estimated from N realizations (chi2 with N-1 dof): about +-16% for N=20
        n_real = len(all_results)
        std_lo = mean_err * np.sqrt((n_real - 1) / scipy_stats.chi2.ppf(0.84, n_real - 1))
        std_hi = mean_err * np.sqrt((n_real - 1) / scipy_stats.chi2.ppf(0.16, n_real - 1))
        plt.errorbar(z_centers, mean_err, xerr=np.diff(z_centers)[0]/2, yerr=[mean_err - std_lo, std_hi - mean_err],
                     color="black", label=f"Roman Forecast, Standard Deviation on {n_real} realizations", **point_style)
    else:
        plt.errorbar(z_centers, mean_err, xerr=np.diff(z_centers)[0]/2, color="black", label="Roman Forecast",
                     **point_style)
    if show_predicted:
        pred_mean = all_pred_err.mean(axis=0)
        pred_range = [pred_mean - all_pred_err.min(axis=0), all_pred_err.max(axis=0) - pred_mean]
        # offset slightly in z so the marker doesn't hide the scatter point it is compared with
        plt.errorbar(z_centers + 0.03, pred_mean, yerr=pred_range, color="maroon", label="Mean sauron predicted uncertainty and range",
                     **point_style)
    plt.ylabel(r"1$\sigma$ Uncertainty in Rate (SNe yr$^{-1}$ Mpc$^{-3}$)")
    plt.xlabel("Redshift")
    if show_predicted:  # one more legend entry and taller predicted points: make room above the data
        plt.legend(loc="upper left", fontsize=8)
        plt.ylim(0, 2.0e-5)
    else:
        plt.legend()
        plt.ylim(0, 1.5e-5)
    plt.ticklabel_format(axis="y", style="sci", scilimits=(-5, -5))
    plt.suptitle("Roman Forecast vs. S20 Data Compendium ", fontsize = 16)
    plt.tight_layout()
    generated_figures_dir = pathlib.Path(__file__).parent / FIG_OUTPUT_DIR
    save_png_and_pdf(plt.gcf(), generated_figures_dir / f"roman_forecast_vs_s20_data_compendium{tag}.png")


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


def _bin_averaged_true_rate(z_sn_edges, eta, fP):
    """True prompt-fraction rate averaged over each SN z bin with sauron's weight (dV/dz / (1+z)). sauron's binned
    rates are bin averages since the null counts were bin-integrated (2026-12-13), so the truth must be too."""
    nodes, weights = bin_average_nodes(z_sn_edges, cosmo=SAURON_COSMO)
    r = dtd_rate_vec(nodes.ravel(), prompt_fraction_DTD, (eta, fP), {}, csfr_func=csfr_double_power_law_uncorrected)
    return np.sum(r.reshape(nodes.shape) * weights, axis=1)  # SNe / yr / Mpc^3


def _hourglass_z_edges(config_path, df):
    """SN redshift-bin edges for a sauron HOURGLASS binned-rate output, rebuilt from its config.

    Don't read plots/z_bin_edges_HOURGLASS.npy for this: every sauron run overwrites it, so it holds the
    bins of whichever HOURGLASS config ran last (e.g. fig 14's 18 bins, not fig 15's 16).
    load_config resolves PARENT_CONFIG, so options inherited from a parent are found."""
    fit_opts = load_config(config_path)["HOURGLASS"]["FIT_OPTIONS"]
    edges = np.linspace(fit_opts["MIN_Z"], fit_opts["MAX_Z"], fit_opts["Z_BINS"] + 1)
    n_cols = len([c for c in df.columns if re.fullmatch(r"param_\d+", c)])
    if n_cols != len(edges) - 1:
        raise ValueError(f"{config_path} gives {len(edges) - 1} z-bins but the output has {n_cols} rates")
    return edges


def _binned_rate_covariance(row, n_bins):
    """sauron's total covariance of a binned-rate fit, from one output-CSV row: param_i_error on the diagonal and
    cov_param_i_param_j off it (both from sauron's final_counts["covariance"], the fit including cov_sys).
    sauron writes no stat-only off-diagonal terms, so a stat-only matrix can't be rebuilt from the CSV; mixing
    param_i_stat_error with these off-diagonals would be inconsistent. Since the eff_ij fix (rate applied at true z,
    2026-12-10) neighbouring bins are strongly anti-correlated at high z, so the inversion needs the off-diagonal
    terms, not just the errors."""
    cov = np.diag(np.array([row[f"param_{i}_error"] for i in range(n_bins)], dtype=float) ** 2)
    for i in range(n_bins):
        for j in range(i + 1, n_bins):
            cov[i, j] = cov[j, i] = row[f"cov_param_{i}_param_{j}"]
    return cov


# EXPERIMENTAL (2026-12-14), MAY BE REMOVED: denominator-only covariance of a binned-rate fit, from the
# param_i_denom_error / cov_denom_param_i_param_j columns that runner.py now writes (experimental too).
# Returns None if the CSV predates them.
def _binned_rate_denom_covariance(row, n_bins):
    if f"param_0_denom_error" not in row or not np.isfinite(row["param_0_denom_error"]):
        return None
    cov = np.diag(np.array([row[f"param_{i}_denom_error"] for i in range(n_bins)], dtype=float) ** 2)
    for i in range(n_bins):
        for j in range(i + 1, n_bins):
            cov[i, j] = cov[j, i] = row[f"cov_denom_param_{i}_param_{j}"]
    return cov


def binned_dtd_plot(df, config_path=HOURGLASS_PROMPT_FAST1_BINNED_CONFIG, realization_row=0, error_col="error"):
    """Invert ONE realization's binned rate into a binned DTD, weighted by that realization's own reported
    covariance (sauron's total covariance, see _binned_rate_covariance), i.e. exactly what a single real survey
    would have. error_col only sets which per-bin errors are compared with the scatter across realizations.

    realization_row: row of the sauron output CSV. The fast1 config has one realization, so row 0. (With a DATA_ALL
    wildcard, sauron's unsorted glob.glob puts rows in filesystem order, not file number: for the old
    CFM_HG2_PROMPT_TRANSIENTS_PHOTZ_-00* files row 2 was realization 0004.)
    """
    LaurenNicePlots()
    z_sn_edges = _hourglass_z_edges(config_path, df)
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
        all_covs = [_binned_rate_covariance(df.iloc[r], len(z_centers)) for r in range(len(df))]
        measured_rate = all_results[realization_row]
        sigma = all_covs[realization_row]  # full covariance; recover_dtd_weighted also accepts 1-D errors
        print(f"Using realization row {realization_row}, sauron's total covariance (param_i_error + cov_param_i_param_j)")
        if len(df) > 1:
            print("Reported error / scatter across realizations:",
                  np.round(all_errors[realization_row] / np.std(all_results, axis=0, ddof=1), 2))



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
        true_rate = _bin_averaged_true_rate(z_sn_edges, eta_val, fP)  # SNe / yr / Mpc^3
        Phi_true, _ = recover_dtd_weighted(true_rate, sigma, A, nonnegative=True)
        print("Measured / true rate per z-bin:", measured_rate / true_rate)
        print("Noiseless-truth inversion Phi:", Phi_true)
        print("Recovered / truth:", Phi / Phi_true)
        print("(Recovered - truth) / error:", (Phi - Phi_true) / Phi_err)

        # Calibration check: invert every realization the same way (each with its own errors and its own
        # noiseless truth); pulls should scatter with mean ~0 and std ~1 if the error bars are right.
        pulls = []
        for r in range(len(all_results)):
            Phi_r, cov_r = recover_dtd_weighted(all_results[r], all_covs[r], A, nonnegative=True)
            Phi_true_r, _ = recover_dtd_weighted(true_rate, all_covs[r], A, nonnegative=True)
            pulls.append((Phi_r - Phi_true_r) / np.sqrt(np.diag(cov_r)))
        pulls = np.array(pulls)
        print("Pulls per realization (rows) per delay bin (cols):\n", np.round(pulls, 2))
        if len(pulls) > 1:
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
    generated_figures_dir = pathlib.Path(__file__).parent / FIG_OUTPUT_DIR
    save_png_and_pdf(plt.gcf(), generated_figures_dir / "roman_forecast_binned_dtd.png", bbox_inches="tight")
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
    true_rate = _bin_averaged_true_rate(z_sn_edges, eta_true, fP_true)
    rates = df15[[f"param_{i}" for i in range(n_z)]].to_numpy()
    errors = df15[[f"param_{i}_{error_col}" for i in range(n_z)]].to_numpy()

    order = np.argsort(labels15)  # plot realizations in file order within each delay bin
    n15, n_dtd = len(df15), len(tau_edges_Gyr) - 1
    ratio, ratio_err = np.zeros((n15, n_dtd)), np.zeros((n15, n_dtd))
    for r in range(n15):
        Phi_r, cov_r = recover_dtd_weighted(rates[r], errors[r], A, nonnegative=True)
        Phi_true_r, _ = recover_dtd_weighted(true_rate, errors[r], A, nonnegative=True)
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
    outpath = pathlib.Path(__file__).parent / FIG_OUTPUT_DIR / "realizations_fig14_fig15.png"
    save_png_and_pdf(fig, outpath, bbox_inches="tight")
    plt.close(fig)
    print("saved to", outpath)
    return outpath


def recover_dtd_weighted(R_sn_peryr, sigma_R_peryr, A, nonnegative=True):
    """ Same as recover_dtd, but downweights noisy SN rate bins using their
    reported uncertainty sigma_R_peryr (same units as R_sn_peryr): either 1-D
    per-bin errors, or a 2-D covariance matrix (units of R squared).

    Internally this "whitens" the system: divide every row of A and the
    corresponding entry of R by sigma_i (for a covariance C = L L^T, multiply
    by L^-1), which turns weighted least squares into ordinary least squares
    on the rescaled system. This is also the correct way to feed uncertainty
    into nnls, since nnls has no native `sigma=` argument.

    Returns
    -------
    Phi        : recovered DTD, SNe/Msun/Gyr
    cov_analytic : (n_dtd, n_dtd) covariance matrix, valid ONLY for the
                   unconstrained (nonnegative=False) solution, or for the
                   nonnegative solution if you've separately confirmed no
                   bin is sitting at the Phi_j = 0 boundary.
    """
    R_perGyr = R_sn_peryr * 1e9
    sigma_R_peryr = np.asarray(sigma_R_peryr, dtype=float)

    if sigma_R_peryr.ndim == 2:
        # whiten with the Cholesky factor of the covariance: C = L L^T, solve L x = (A, R)
        L = np.linalg.cholesky(sigma_R_peryr * 1e18)
        A_w = solve_triangular(L, A, lower=True)
        R_w = solve_triangular(L, R_perGyr, lower=True)
    else:
        # whiten: divide each equation by its uncertainty
        sigma_perGyr = sigma_R_peryr * 1e9
        A_w = A / sigma_perGyr[:, None]
        R_w = R_perGyr / sigma_perGyr

    if nonnegative:
        Phi, resid = nnls(A_w, R_w)
    else:
        Phi, *_ = np.linalg.lstsq(A_w, R_w, rcond=None)
    print("Phi:", Phi)
    # analytic covariance: (A_w^T A_w)^-1  (equivalent to (A^T C^-1 A)^-1)
    cov_analytic = np.linalg.inv(A_w.T @ A_w)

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
    Same normalization and chi^2 as simple_histogram_plot in DES_SDSS_comparison_plots.py (chi^2 is only printed)."""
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
    print(f"  {col}: chi^2 = {chisq:.2f}, dof = {dof}, sim norm = {w:.4f}")

    ax.set_yscale("log")
    ax.set_xlabel(col)


def fig_3_point_5(prob_thresh=0.5, config_path=SDSS_PLUS_DES_RATE_CONFIG, tag=""):
    """Data vs. sim distributions of x1, c, mB, mBERR, PROB_SCONE and FITPROB for DES and SDSS.
    Every panel shows the same SNe: those passing all the nominal cuts (CUTS, i.e. x1, c and FITPROB, + redshift range
    in the master config) and PROB_SCONE > prob_thresh (same threshold as --prob_thresh in run_a_cmd)."""
    LaurenNicePlots()
    cols_and_bins = [
        ("x1", np.linspace(-3, 3, 21)),
        ("c", np.linspace(-0.3, 0.3, 21)),
        ("mB", {"DES": np.linspace(18.5, 25.5, 29), "SDSS": np.linspace(17, 23, 25)}),  # 0.25 mag bins
        ("mBERR", np.linspace(0, 1, 21)),
        ("PROB_SCONE", np.linspace(prob_thresh, 1, 11)),
        ("FITPROB", np.linspace(0, 1, 21)),
    ]
    surveys = ["DES", "SDSS"]

    # 3 columns x 4 rows: DES in the top two rows, SDSS in the bottom two, with a line between them
    n_cols = 3
    n_rows = int(np.ceil(len(cols_and_bins) / n_cols))  # per survey
    fig = plt.figure(figsize=(12, 14), dpi=200)
    left, right = 0.08, 0.985  # same panel edges for both surveys, so the columns line up
    x_mid = 0.5 * (left + right)  # titles are centered on the panels, not on the page
    panel_tops, block_height, line_y = [0.942, 0.465], 0.39, 0.507  # figure fractions
    for i, survey in enumerate(surveys):
        sim, data = load_nominal_sim_and_data(config_path, survey)
        sim = sim[sim["PROB_SCONE"] > prob_thresh]
        data = data[data["PROB_SCONE"] > prob_thresh]
        print(f"{survey}: {len(data)} data, {len(sim)} sim "
              f"({np.isin(sim['SIM_GENTYPE'], [1]).sum()} Ia) passing cuts")
        axes = fig.add_gridspec(n_rows, n_cols, left=left, right=right, top=panel_tops[i],
                                bottom=panel_tops[i] - block_height, wspace=0.2, hspace=0.28).subplots()
        for j, (col, bins) in enumerate(cols_and_bins):
            data_vs_sim_histogram(axes.flat[j], sim, data, col, bins[survey] if isinstance(bins, dict) else bins)
            if col == "PROB_SCONE":
                axes.flat[j].set_xlabel(r"$P_{\rm Ia}$")
        for ax in axes[:, 0]:
            ax.set_ylabel("Counts")
        fig.text(x_mid, panel_tops[i] + 0.008, survey, fontsize=18, fontweight="bold", ha="center", va="bottom")
    fig.add_artist(plt.Line2D([left, right], [line_y, line_y], color="0.3", lw=1.5))  # separates DES from SDSS
    handles, labels = axes.flat[0].get_legend_handles_labels()  # same entries in every panel
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(x_mid, 0.005), ncol=len(labels), fontsize=13)
    fig.align_ylabels()
    fig.suptitle(rf"Data vs. sim, $P_{{\rm Ia}}$ > {prob_thresh}", x=x_mid, y=0.985)

    generated_figures_dir = pathlib.Path(__file__).parent / FIG_OUTPUT_DIR
    os.makedirs(generated_figures_dir, exist_ok=True)
    outname = generated_figures_dir / f"data_vs_sim_DES_SDSS{tag}.png"
    save_png_and_pdf(plt.gcf(), outname)
    plt.close()
    print(f"Saved {outname}")


def cc_decontamination_residuals(config_path, survey, prob_thresh=0.5, apply_cuts=True):
    """Run the CC decontamination step on every simulated data-like realization of one survey, and compare the
    decontaminated counts to the true number of SNe Ia in each realization (as in test_cc_decontam).

    Only `survey` is loaded from the config, so each survey is handled independently. z bins come from the
    survey's FIT_OPTIONS. If apply_cuts, the config's SUBSET and CUTS are applied first, as sauron.py does.

    Returns z_centers, mean_res, std_ntrue (per z bin, over realizations) and n_datasets."""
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
        all_ncalc[i, :] = decontaminated_ia_counts(runner, prob_thresh, index, survey)
        all_ntrue[i, :] = runner.datasets[f"{survey}_DATA_IA_{index}"].z_counts(z_bins)

    mean_res = np.mean(all_ntrue - all_ncalc, axis=0)
    std_ntrue = np.std(all_ntrue, axis=0)
    z_centers = (z_bins[:-1] + z_bins[1:]) / 2

    pulls = (all_ntrue - all_ncalc) / np.sqrt(all_ntrue)
    print(f"{survey}: {n_datasets} realizations, z_bins = {z_bins}")
    print(f"{survey}: mean residual (true - calc) per bin = {mean_res}")
    print(f"{survey}: mean pull per bin = {np.mean(pulls, axis=0)} (test tolerance {1 / np.sqrt(n_datasets):.3f})")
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

    generated_figures_dir = pathlib.Path(__file__).parent / FIG_OUTPUT_DIR
    os.makedirs(generated_figures_dir, exist_ok=True)
    outname = generated_figures_dir / "cc_decontamination_accuracy.png"
    save_png_and_pdf(plt.gcf(), outname)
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
    generated_figures_dir = pathlib.Path(__file__).parent / FIG_OUTPUT_DIR

    df = pd.read_csv(outpath)
    df = df[df["survey"].str.contains("combined")]
    outpath = generated_figures_dir / "test_coverage_sys_scatter_SDSS_plus_DES.png"
    sauron_coverage_scatterplot(df, outpath=outpath)
    plt.savefig(outpath.with_suffix(".pdf"))  # the function only saves the PNG and leaves its figure open

    cc_decontamination_plot(SDSS_PLUS_DES_COVERAGE_CONFIG)



def fig_5():
    phot_redshift_plot(DES_ONLY_RATE_CONFIG, "DES", base_path_sim = DES_DATALIKE_SIM)
    phot_redshift_plot(SDSS_ONLY_RATE_CONFIG, "SDSS", base_path_sim = SDSS_DATALIKE_SIM)


def fig_7():
    starttime = time.time()
    run_a_cmd(DES_SDSS_SHAREDBINS, ["/home/colefmeldorf/sauron/summary_plot.png"])
    binned_rate_plot(starttime)


def fig_10():
    starttime = time.time()
    # Right panel 80% as wide in beta; Dilday's long beta error bar is allowed to run off the edges.
    outpath = run_a_cmd(SDSS_PLUS_DES_RATE_CONFIG, ["/home/colefmeldorf/sauron/summary_plot.png"],
                        extra_args=["--summary-xzoom", "0.8"])
    deltas_path = outpath.with_name(f"{outpath.stem}_sys_deltas.csv")
    # sauron writes no deltas file when no systematics are calculated, so don't plot one left by an earlier run
    if not deltas_path.exists() or deltas_path.stat().st_mtime < starttime:
        raise RuntimeError(f"sauron did not write {deltas_path}")
    sys_error_breakdown_plot(deltas_path)


# Legend labels for the SYSTEMATIC_FITOPTS names in test_config_DES_SDSS_master.yml: SNANA option, nominal -> varied
# value (from the FITOPT lists and nominal values in the LCFIT .nml files).
FITOPT_LABELS = {
    "SDSS2_F001": r"PRIOR_MJDSIG 5 $\rightarrow$ 10",
    "SDSS2_F003": r"NBINt_COURSE_PHOTOZ 1 $\rightarrow$ 7",
    "DES_F002": r"PRIOR_MJDSIG 5 $\rightarrow$ 10",
    "DES_SM_F001": r"NBINt_COURSE_PHOTOZ 1 $\rightarrow$ 7",
}


def sys_error_contributions(table):
    """(total, pieces) for one survey of a sauron _sys_deltas.csv table: the total systematic error on the counts per
    z bin, sqrt(diag(cov_sys)), and a z_bin x systematic table of pieces that add up to it.

    The total is shared out in proportion to the size of each systematic's shift, |delta_k| / sum_k |delta_k|, so the
    pieces add linearly. Each light-curve fit option and cut variation is its own systematic. The SCONE threshold and
    the CC rates have several variations averaged into one covariance term, so their |delta| is the 1 sigma of that
    term, sqrt(sum weight * delta^2)."""
    table = table.assign(variation=table["variation"].replace(FITOPT_LABELS)
                         # the upper FITPROB limit (1000) is not a real cut, so only show the lower one
                         .str.replace(r"^FITPROB: ([^,]+), .*$", r"FITPROB > \1", regex=True))
    size2 = {}
    for systematic, prefix in (("fitopt", ""), ("cuts", "Cut "), ("prob_thresh", ""), ("cc_rate", "")):
        rows = table[table["systematic"] == systematic]
        single_term = {"prob_thresh": "SCONE threshold", "cc_rate": "CC rates"}.get(systematic)
        for name, g in rows.assign(name=single_term or prefix + rows["variation"]).groupby("name", sort=False):
            size2[name] = (g["weight"] * g["delta_counts"] ** 2).groupby(g["z_bin"]).sum()
    size2 = pd.DataFrame(size2)
    total, size = np.sqrt(size2.sum(axis=1)), np.sqrt(size2)
    return total, size.div(size.sum(axis=1), axis=0).fillna(0).mul(total, axis=0)


def sys_error_breakdown_plot(deltas_path):
    """Stacked bars of the systematic error on the data counts per z bin, split by systematic, for each survey in the
    <output>_sys_deltas.csv file that sauron.py writes next to its results."""
    LaurenNicePlots()
    table = pd.read_csv(deltas_path)
    surveys = [s for s in ("DES", "SDSS") if s in set(table["survey"])]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig, axes = plt.subplots(1, len(surveys), figsize=(6 * len(surveys), 5), dpi=200, squeeze=False)
    for ax, survey in zip(axes[0], surveys):
        rows = table[table["survey"] == survey]
        total, pieces = sys_error_contributions(rows)
        if pieces.shape[1] > len(colors):
            raise ValueError(f"{survey} has {pieces.shape[1]} systematics but there are only {len(colors)} colors")
        bins = rows.drop_duplicates("z_bin").sort_values("z_bin")
        z_centers = 0.5 * (bins["z_min"] + bins["z_max"]).to_numpy()
        width = 0.8 * (bins["z_max"] - bins["z_min"]).to_numpy()
        top = np.zeros(len(z_centers))
        # Each bar runs from 0 to the top of its level, behind the levels below it, so that PDF viewers don't show
        # thin white seams between levels.
        for i, (name, color) in enumerate(zip(pieces, colors)):
            top += pieces[name].to_numpy()
            ax.bar(z_centers, top, width=width, color=color, lw=0, label=name, zorder=1 - 0.01 * i)
        for z, err in zip(z_centers, total):
            ax.annotate(f"{err:.1f}", (z, err), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
        ax.set_ylim(0, 1.45 * total.max())  # room for the legend
        ax.set_xlabel("Redshift")
        ax.set_title(survey)
        ax.legend(loc="upper left", ncol=2, fontsize=9)
        print(f"{survey} systematic error per z bin:\n{pieces.assign(total=total).round(2).to_string()}")
    axes[0, 0].set_ylabel("Systematic Error (Counts per Bin)")
    plt.tight_layout()

    generated_figures_dir = pathlib.Path(__file__).parent / FIG_OUTPUT_DIR
    os.makedirs(generated_figures_dir, exist_ok=True)
    outname = generated_figures_dir / "sys_error_breakdown.png"
    save_png_and_pdf(fig, outname)
    print(f"Saved {outname} and .pdf")
    plt.close(fig)


def fig_11():
    run_a_cmd(POWER_LAW_DTD_CONFIG, ["/home/colefmeldorf/sauron/summary_plot.png"])


def fig_12():
    run_a_cmd(APLUSB_CONFIG, ["/home/colefmeldorf/sauron/summary_plot.png"])


def fig_13():
    """Roman rate forecast on the 20 CFM_HOURGLASS2_WITHSYS realizations (LCFIT top-up included), with their independent
    10-unit denominator. The default since 2026-12-17; fig_13_old is the previous version."""
    outpath = run_a_cmd(HOURGLASS_WITHSYS_CONFIG, ["/home/colefmeldorf/sauron/summary_plot.png"])
    df = pd.read_csv(outpath)
    # The two highest bins (z = 2.56, 2.72) are fit but not plotted: z = 2.56 scatters by >50% across realizations.
    binned_rate_hourglass(df, z_bins=_hourglass_z_edges(HOURGLASS_WITHSYS_CONFIG, df), n_drop_high=2,
                          show_predicted=True)


def fig_13_old():
    """fig 13 before 2026-12-17, on the CFM_HOURGLASS2 sims (since wiped, so no LCFIT top-up). Its denominator is the sum
    of its own 14 data realizations. Outputs are tagged, so fig 13's files are not overwritten."""
    outpath = run_a_cmd(HOURGLASS_CONFIG, ["/home/colefmeldorf/sauron/summary_plot.png"])
    df = pd.read_csv(outpath)
    binned_rate_hourglass(df, z_bins=_hourglass_z_edges(HOURGLASS_CONFIG, df), tag="_old", n_drop_high=2)


def fig_14():
    run_a_cmd(HOURGLASS_PROMPT_FAST1_CONFIG, ["/home/colefmeldorf/sauron/summary_plot.png"])


def fig_15():
    outpath = run_a_cmd(HOURGLASS_PROMPT_FAST1_BINNED_CONFIG, ["/home/colefmeldorf/sauron/summary_plot.png"])
    binned_dtd_plot(pd.read_csv(outpath), config_path=HOURGLASS_PROMPT_FAST1_BINNED_CONFIG, realization_row=0)


def fig_14_15_realizations():
    """fig 14's fit rerun on every realization, shown next to the per-realization binned DTD.

    Still on the OLD CFM_HG2_PROMPT sims (7 realizations, matching denominator). Since 2026-12-10 fig_15 makes
    fig_15.csv from the one-realization fast1 config, so this runs the old binned config itself instead of
    reading fig_15.csv. Move it to the new sims once all 20 CFM_HG2_PROMPT_WITHSYS realizations are merged."""
    outpath = run_a_cmd(HOURGLASS_PROMPT_ALLREAL_CONFIG, [])
    binned_out = OUTPUT_DIR / "fig_14_15_realizations_binned.csv"
    cmd = ["python", str(pathlib.Path(__file__).parent / "../sauron.py"), HOURGLASS_PROMPT_BINNED_CONFIG,
           "-o", str(binned_out), "--prob_thresh", "0.5"]
    subprocess.run(cmd, check=True)
    realizations_plot(pd.read_csv(outpath), pd.read_csv(binned_out))


def withsys20_realizations_plot(df14, df15, eta_true=1.38e-4, fP_true=0.59, tau_edges_Gyr=(0.04, 0.42, 2.4, 14)):
    """Figs 14 and 15 over the 20 CFM_HG2_PROMPT_WITHSYS realizations: bias and per-survey uncertainty.

    Rows of df14/df15 are realizations 0001..0020 in order (explicit DATA_ALL list). Fig 15's DTD is inverted
    exactly as in binned_dtd_plot: each realization weighted by its own full covariance, compared with the
    noiseless true rate inverted with the same A and the same covariance.

    Left: (fP, eta_Ia) per realization, mean +/- error of the mean, 1-sigma scatter ellipse, truth.
    Right: recovered / truth per delay bin, with mean +/- error of the mean.
    Writes a summary CSV (mean, bias / error of mean, scatter across realizations, median reported error,
    pull mean and std) to OUTPUT_DIR/fig_14_15_withsys20_summary.csv."""
    LaurenNicePlots()
    tau_edges_Gyr = np.asarray(tau_edges_Gyr)
    n14, n15 = len(df14), len(df15)
    real_color, mean_color, truth_color = "navy", "black", "0.45"
    summary = []

    def _summ(name, vals, errs, truth):
        n = len(vals)
        mean, scatter = vals.mean(), vals.std(ddof=1)
        eom = scatter / np.sqrt(n)
        pulls = (vals - truth) / errs
        summary.append(dict(quantity=name, truth=truth, mean=mean, bias=mean - truth, error_of_mean=eom,
                            bias_over_eom=(mean - truth) / eom, scatter=scatter, median_reported_error=np.median(errs),
                            reported_over_scatter=np.median(errs) / scatter, pull_mean=pulls.mean(),
                            pull_std=pulls.std(ddof=1), n_realizations=n))

    fig, (ax14, ax15) = plt.subplots(1, 2, figsize=(9, 4), dpi=300)

    # ---- fig 14: parametric fit ----
    fP, eta = df14["f_P"].to_numpy(), df14["eta_{Ia}"].to_numpy() * 1e4
    fP_err, eta_err = df14["f_P_error"].to_numpy(), df14["eta_{Ia}_error"].to_numpy() * 1e4
    _summ("f_P", fP, fP_err, fP_true)
    _summ("eta_Ia_x1e4", eta, eta_err, eta_true * 1e4)
    ax14.errorbar(fP, eta, xerr=fP_err, yerr=eta_err, fmt="o", ms=3, color=real_color, lw=0.7, alpha=0.6,
                  capsize=0, label=f"Single realization ({n14})")
    # 1-sigma scatter ellipse of the realizations (the uncertainty one survey would have)
    cov = np.cov(fP, eta)
    evals, evecs = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, 200)
    ell = evecs @ (np.sqrt(evals)[:, None] * np.array([np.cos(t), np.sin(t)]))
    ax14.plot(fP.mean() + ell[0], eta.mean() + ell[1], color=mean_color, lw=1, ls=":",
              label="1$\\sigma$ scatter of realizations")
    ax14.errorbar(fP.mean(), eta.mean(), xerr=fP.std(ddof=1) / np.sqrt(n14), yerr=eta.std(ddof=1) / np.sqrt(n14),
                  fmt="D", ms=6, color=mean_color, lw=1.5, capsize=2, zorder=5, label="Mean (error of mean)")
    ax14.axvline(fP_true, color=truth_color, ls="--", lw=1, label="Simulated value")
    ax14.axhline(eta_true * 1e4, color=truth_color, ls="--", lw=1)
    ax14.set_xlabel(r"$f_P$")
    ax14.set_ylabel(r"$\eta_{Ia}$ [$\times 10^{-4}$]")
    ax14.set_title("Parametric fit (fig. 14)", fontsize=10)
    ax14.legend(fontsize=6, loc="upper right")

    # ---- fig 15: binned DTD inversion ----
    z_sn_edges = _hourglass_z_edges(HOURGLASS_PROMPT_WITHSYS20_BINNED_CONFIG, df15)
    z_centers = 0.5 * (z_sn_edges[1:] + z_sn_edges[:-1])
    n_z, n_dtd = len(z_centers), len(tau_edges_Gyr) - 1
    z_csfr_edges = np.linspace(0.001, 4.0, 400)  # same grid as binned_dtd_plot
    z_csfr_center = 0.5 * (z_csfr_edges[:-1] + z_csfr_edges[1:])
    A, _ = build_response_matrix(z_sn_edges, z_csfr_edges, csfr_double_power_law_uncorrected(z_csfr_center),
                                 tau_edges_Gyr)
    true_rate = _bin_averaged_true_rate(z_sn_edges, eta_true, fP_true)
    rates = df15[[f"param_{i}" for i in range(n_z)]].to_numpy()
    print("Binned rate / true rate, mean over realizations:", np.round((rates / true_rate).mean(0), 3))
    print("  scatter / sqrt(N):                               ",
          np.round((rates / true_rate).std(0, ddof=1) / np.sqrt(n15), 3))

    ratio, ratio_err = np.zeros((n15, n_dtd)), np.zeros((n15, n_dtd))
    Phi_all, Phi_err_all, Phi_true_all = (np.zeros((n15, n_dtd)) for _ in range(3))
    for r in range(n15):
        cov_r = _binned_rate_covariance(df15.iloc[r], n_z)
        Phi_r, covPhi_r = recover_dtd_weighted(rates[r], cov_r, A, nonnegative=True)
        Phi_true_r, _ = recover_dtd_weighted(true_rate, cov_r, A, nonnegative=True)
        Phi_all[r], Phi_err_all[r], Phi_true_all[r] = Phi_r, np.sqrt(np.diag(covPhi_r)), Phi_true_r
        ratio[r] = Phi_r / Phi_true_r
        ratio_err[r] = Phi_err_all[r] / Phi_true_r
    if np.any(Phi_all == 0):
        print("WARNING: some DTD bins hit the nnls Phi=0 bound; their analytic errors are not valid:",
              np.argwhere(Phi_all == 0).tolist())
    for j in range(n_dtd):
        _summ(f"Phi_ratio_{tau_edges_Gyr[j]:g}-{tau_edges_Gyr[j + 1]:g}Gyr", ratio[:, j], ratio_err[:, j], 1.0)

    offsets = np.linspace(-0.3, 0.3, n15)
    for j in range(n_dtd):
        ax15.errorbar(j + offsets, ratio[:, j], yerr=ratio_err[:, j], fmt="o", ms=3, color=real_color, lw=0.7,
                      alpha=0.6, capsize=0, label=f"Single realization ({n15})" if j == 0 else None)
        sd = ratio[:, j].std(ddof=1)
        ax15.errorbar(j + 0.45, ratio[:, j].mean(), yerr=sd / np.sqrt(n15), fmt="D", ms=6, color=mean_color,
                      lw=1.5, capsize=2, label="Mean (error of mean)" if j == 0 else None)
        # scatter across realizations = the fractional uncertainty a single survey would have on this bin
        ax15.text(j, 0.98, f"$\\sigma$ = {sd:.2f}", transform=ax15.get_xaxis_transform(), fontsize=7,
                  ha="center", va="top")
    ax15.axhline(1, color=truth_color, ls="--", lw=1, label="Truth (noiseless rate,\nsame A and weights)")
    ax15.set_xticks(range(n_dtd))
    ax15.set_xticklabels([f"{lo:g}–{hi:g}" for lo, hi in zip(tau_edges_Gyr[:-1], tau_edges_Gyr[1:])])
    ax15.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax15.set_xlim(-0.5, n_dtd - 0.4)
    ax15.set_xlabel("Delay-time bin (Gyr)")
    ax15.set_ylabel(r"$\Phi_{\rm recovered} / \Phi_{\rm truth}$")
    ax15.set_title("Binned DTD from binned rate (fig. 15)", fontsize=10)
    ax15.legend(fontsize=6, loc="lower right")

    fig.tight_layout()
    outpath = pathlib.Path(__file__).parent / FIG_OUTPUT_DIR / "realizations_fig14_fig15_withsys20.png"
    save_png_and_pdf(fig, outpath, bbox_inches="tight")
    plt.close(fig)
    print("saved to", outpath)

    summary = pd.DataFrame(summary)
    summary_path = OUTPUT_DIR / "fig_14_15_withsys20_summary.csv"
    summary.to_csv(summary_path, index=False)
    per_real = pd.DataFrame({"realization": np.arange(1, n15 + 1)})
    for j in range(n_dtd):
        per_real[f"Phi_{j}"], per_real[f"Phi_{j}_err"], per_real[f"Phi_true_{j}"] = \
            Phi_all[:, j], Phi_err_all[:, j], Phi_true_all[:, j]
    per_real.to_csv(OUTPUT_DIR / "fig_14_15_withsys20_dtd_per_realization.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.precision", 4):
        print(summary)
    print("saved to", summary_path)
    return outpath


def fig_14_withsys20():
    return run_a_cmd(HOURGLASS_PROMPT_WITHSYS20_CONFIG, [])


def fig_15_withsys20():
    return run_a_cmd(HOURGLASS_PROMPT_WITHSYS20_BINNED_CONFIG, [])


def fig_14_15_withsys20(rerun=True):
    """Figs 14 and 15 over all 20 CFM_HG2_PROMPT_WITHSYS realizations (bias + uncertainty check).
    rerun=False replots from the existing OUTPUT_DIR/fig_1{4,5}_withsys20.csv without running sauron."""
    if rerun:
        out14, out15 = fig_14_withsys20(), fig_15_withsys20()
    else:
        out14, out15 = OUTPUT_DIR / "fig_14_withsys20.csv", OUTPUT_DIR / "fig_15_withsys20.csv"
    df14, df15 = pd.read_csv(out14), pd.read_csv(out15)
    if len(df14) != 20 or len(df15) != 20:
        raise RuntimeError(f"Expected 20 realizations, got {len(df14)} (fig 14) and {len(df15)} (fig 15)")
    return withsys20_realizations_plot(df14, df15)


# Figs 14 and 15, Roman alone and Roman + DES + SDSS, over the 20 prompt realizations of each survey. With systematics
# (built-in SCONE-threshold + CC and cut systematics for all three surveys) but no non-fiducial FITOPT.
HOURGLASS_DES_SDSS_FIG14_CONFIG = "/home/colefmeldorf/sauron/config_files/config_prompt_fig14_roman_des_sdss.yml"
HOURGLASS_DES_SDSS_FIG15_CONFIG = "/home/colefmeldorf/sauron/config_files/config_prompt_fig15_roman_des_sdss.yml"
COMBINED_SAMPLES = (("HOURGLASS", "Roman", "C0", "o"), ("combined", "Roman + DES + SDSS", "maroon", "s"))
COMBINED_FIG15_SURVEYS = ("HOURGLASS", "DES", "SDSS")  # surveys whose binned rates go into the combined DTD


def _rows_by_realization(df, sample):
    """Rows of a sauron output for one sample (HOURGLASS, DES, SDSS or combined), sorted by realization number."""
    sub = df[df["survey"].str.fullmatch(rf"{sample}_dataset_\d+")].copy()
    sub["_real"] = sub["survey"].str.extract(r"_dataset_(\d+)$", expand=False).astype(int)
    return sub.sort_values("_real").reset_index(drop=True)


def _mean_with_two_errors(ax, x, y, x_eom, y_eom, x_one, y_one, color, marker, label):
    """A mean point with two error bars: thick and capped = error of the mean (scatter across realizations / sqrt(N));
    thin and uncapped = the typical error of one realization (median of sauron's reported stat + sys errors; the
    scatter across realizations would miss the systematics, which shift every realization alike).
    x errors may be None."""
    ax.errorbar(x, y, xerr=x_one, yerr=y_one, fmt="none", ecolor=color, lw=0.9, alpha=0.55, capsize=0, zorder=3)
    ax.errorbar(x, y, xerr=x_eom, yerr=y_eom, fmt=marker, ms=5, color=color, mec=color, mew=0.5, lw=2.2,
                capsize=3, capthick=1.5, zorder=5, label=label)


def _error_key_handles(eom_label=r"Error on the mean (scatter / $\sqrt{N}$" + "\n"
                                 + r"$\oplus$ shared-denominator noise)"):  # EXPERIMENTAL denom term, may be removed
    """Grey legend entries explaining the two error bars (same for every sample). eom_label describes the thick one."""
    from matplotlib.lines import Line2D
    return [Line2D([], [], color="0.3", lw=2.2, marker="_", ms=6, mew=1.5, label=eom_label),
            Line2D([], [], color="0.3", lw=0.9, alpha=0.55,
                   label="Typical error, one realization\n(median reported, stat + sys)")]


# Delta chi2 of the 1, 2 and 3 sigma joint confidence regions for 2 parameters (same levels as plotting.py)
DELTA_CHI2_2PAR = (2.30, 6.18, 11.83)


def _confidence_ellipses(ax, x, y, cov, color):
    """1, 2 and 3 sigma joint (2-parameter) confidence ellipses centred on (x, y), for a Gaussian with 2x2
    covariance cov (x first). Drawn darkest for 1 sigma, lightest for 3 sigma."""
    L = np.linalg.cholesky(cov)
    t = np.linspace(0, 2 * np.pi, 400)
    circle = np.array([np.cos(t), np.sin(t)])
    for dchi2, alpha in zip(DELTA_CHI2_2PAR, (1.0, 0.65, 0.35)):
        ex, ey = np.sqrt(dchi2) * L @ circle
        ax.plot(x + ex, y + ey, color=color, lw=1, alpha=alpha, zorder=2)


def fig_14_combined_plot(df14, eta_true=1.38e-4, fP_true=0.59):
    """Fig 14: mean over the 20 realizations of the parametric (fP, eta_Ia) fit, Roman alone and Roman + DES + SDSS.
    Error bars: see _mean_with_two_errors. Ellipses: 1, 2, 3 sigma joint regions of the mean, i.e. the thick
    error bars plus their covariance (scatter covariance / N + shared-denominator covariance)."""
    LaurenNicePlots()
    fig, ax = plt.subplots(figsize=(4.5, 4), dpi=300)
    summary = []
    for sample, label, color, marker in COMBINED_SAMPLES:
        d = _rows_by_realization(df14, sample)
        n = len(d)
        fP, eta = d["f_P"].to_numpy(), d["eta_{Ia}"].to_numpy() * 1e4
        sd_fP, sd_eta = fP.std(ddof=1), eta.std(ddof=1)
        err_fP, err_eta = np.median(d["f_P_error"]), np.median(d["eta_{Ia}_error"]) * 1e4
        # EXPERIMENTAL, MAY BE REMOVED: the realizations share one denominator sim per survey, so its Poisson
        # noise is common to all of them and is not in the scatter. Add it (median over realizations of the
        # denominator-only error from runner.py) in quadrature to the error of the mean. 0 if the CSV lacks it.
        def _denom(col, scale):
            c = f"{col}_denom_error"
            return float(np.median(d[c])) * scale if c in d else 0.0
        den_fP, den_eta = _denom("f_P", 1), _denom("eta_{Ia}", 1e4)
        _mean_with_two_errors(ax, fP.mean(), eta.mean(), np.hypot(sd_fP / np.sqrt(n), den_fP),
                              np.hypot(sd_eta / np.sqrt(n), den_eta), err_fP, err_eta,
                              color, marker, f"{label} (mean of {n})")
        cov_mean = np.cov(fP, eta) / n  # ddof=1, so its diagonal is (scatter / sqrt(N))^2
        # EXPERIMENTAL, may be removed: shared-denominator covariance, as in the error bars
        c = "cov_denom_eta_{Ia}_f_P"
        den_cov = float(np.median(d[c])) * 1e4 if c in d else 0.0
        cov_mean += np.array([[den_fP ** 2, den_cov], [den_cov, den_eta ** 2]])
        _confidence_ellipses(ax, fP.mean(), eta.mean(), cov_mean, color)
        for q, v, t, col, scale in (("f_P", fP, fP_true, "f_P", 1),
                                    ("eta_Ia_x1e4", eta, eta_true * 1e4, "eta_{Ia}", 1e4)):
            sd = v.std(ddof=1)
            den = _denom(col, scale)  # EXPERIMENTAL, may be removed
            eom_tot = np.hypot(sd / np.sqrt(n), den)
            summary.append(dict(sample=label, quantity=q, truth=t, mean=v.mean(), error_of_mean=sd / np.sqrt(n),
                                bias_over_eom=(v.mean() - t) / (sd / np.sqrt(n)), scatter=sd,
                                denom_error=den, error_of_mean_with_denom=eom_tot,  # EXPERIMENTAL, may be removed
                                bias_over_eom_with_denom=(v.mean() - t) / eom_tot,
                                median_reported_error=np.median(d[f"{col}_error"]) * scale,
                                median_reported_stat_error=np.median(d[f"{col}_stat_error"]) * scale,
                                n_realizations=n))
    ax.axvline(fP_true, color="0.45", ls="--", lw=1)
    ax.axhline(eta_true * 1e4, color="0.45", ls="--", lw=1, label="Simulated value")
    ax.set_xlabel(r"$f_P$")
    ax.set_ylabel(r"$\eta_{Ia}$ [$\times 10^{-4}$]")
    ax.set_title("Prompt-fraction DTD fit", fontsize=10)
    handles, _ = ax.get_legend_handles_labels()
    from matplotlib.lines import Line2D
    ellipse_key = Line2D([], [], color="0.3", lw=1, marker="o", mfc="none", ms=6, ls="none",
                         label="1, 2, 3$\\sigma$ joint regions\nfor the mean")
    y_lo, y_hi = ax.get_ylim()
    ax.set_ylim(y_lo - 0.1 * (y_hi - y_lo), y_hi)  # room for the legend below the error bars
    ax.legend(handles=handles + _error_key_handles() + [ellipse_key], fontsize=6, loc="lower left")
    fig.tight_layout()
    outpath = pathlib.Path(__file__).parent / FIG_OUTPUT_DIR / "fig14_roman_vs_combined.png"
    save_png_and_pdf(fig, outpath, bbox_inches="tight")
    plt.close(fig)
    print("saved to", outpath)
    return pd.DataFrame(summary)


def _survey_rate_block(df15, survey, realization):
    """One survey's binned rate (SNe/yr/Mpc^3), its total (stat + sys) covariance and its z-bin edges, for one
    realization."""
    d = _rows_by_realization(df15, survey)
    row = d[d["_real"] == realization].iloc[0]
    edges = _survey_z_edges(HOURGLASS_DES_SDSS_FIG15_CONFIG, survey)
    n = len(edges) - 1
    rate = np.array([row[f"param_{i}"] for i in range(n)], dtype=float)
    if np.any(~np.isfinite(rate)) or (f"param_{n}" in row and np.isfinite(row[f"param_{n}"])):
        raise ValueError(f"{survey} realization {realization}: expected {n} finite binned rates")
    return rate, _binned_rate_covariance(row, n), edges, _binned_rate_denom_covariance(row, n)  # 4th: EXPERIMENTAL


def _survey_z_edges(config_path, survey):
    fo = load_config(config_path)[survey]["FIT_OPTIONS"]
    return np.linspace(fo["MIN_Z"], fo["MAX_Z"], fo["Z_BINS"] + 1)


def fig_15_combined_plot(df15, eta_true=1.38e-4, fP_true=0.59, tau_edges_Gyr=(0.04, 0.42, 2.4, 14)):
    """Fig 15: binned DTD inverted from the binned rate (as binned_dtd_plot), mean over the 20 realizations,
    Roman alone (its 16 z-bins) and Roman + DES + SDSS (the three surveys' binned rates inverted together: rows of A
    and blocks of the covariance stacked; the surveys are independent, so the covariance is block diagonal).
    Each realization is weighted by its own total covariance and compared with the noiseless true rate inverted with the
    same A and the same covariance. Bottom panel: (Phi - Phi_truth) / Phi_truth."""
    LaurenNicePlots()
    tau_edges_Gyr = np.asarray(tau_edges_Gyr, dtype=float)
    n_dtd = len(tau_edges_Gyr) - 1
    z_csfr_edges = np.linspace(0.001, 4.0, 400)  # same grid as binned_dtd_plot
    z_csfr_center = 0.5 * (z_csfr_edges[:-1] + z_csfr_edges[1:])
    psi = csfr_double_power_law_uncorrected(z_csfr_center)
    A_by, truth_by = {}, {}
    for s in COMBINED_FIG15_SURVEYS:
        edges = _survey_z_edges(HOURGLASS_DES_SDSS_FIG15_CONFIG, s)
        A_by[s], _ = build_response_matrix(edges, z_csfr_edges, psi, tau_edges_Gyr)
        truth_by[s] = _bin_averaged_true_rate(edges, eta_true, fP_true)
    reals = sorted(_rows_by_realization(df15, "HOURGLASS")["_real"])
    surveys_for = {"HOURGLASS": ("HOURGLASS",), "combined": COMBINED_FIG15_SURVEYS}

    results, summary = {}, []
    for sample, label, _, _ in COMBINED_SAMPLES:
        svs = surveys_for[sample]
        A = np.vstack([A_by[s] for s in svs])
        true_rate = np.concatenate([truth_by[s] for s in svs])
        Phi, Phi_true, Phi_err = (np.zeros((len(reals), n_dtd)) for _ in range(3))
        Phi_den = np.full((len(reals), n_dtd), np.nan)  # EXPERIMENTAL, may be removed
        for k, r in enumerate(reals):
            blocks = [_survey_rate_block(df15, s, r) for s in svs]
            rate = np.concatenate([b[0] for b in blocks])
            n_tot = len(rate)
            cov = np.zeros((n_tot, n_tot))
            i0 = 0
            for b in blocks:
                m = len(b[0])
                cov[i0:i0 + m, i0:i0 + m] = b[1]
                i0 += m
            Phi[k], covPhi = recover_dtd_weighted(rate, cov, A, nonnegative=True)
            Phi_true[k], _ = recover_dtd_weighted(true_rate, cov, A, nonnegative=True)
            Phi_err[k] = np.sqrt(np.diag(covPhi))
            # EXPERIMENTAL, MAY BE REMOVED: shared-denominator part of Phi's error. The (unconstrained) weighted
            # inversion is linear, Phi = G R with G = (A^T C^-1 A)^-1 A^T C^-1, so Cov_den(Phi) = G C_den G^T,
            # C_den = block diagonal of each survey's denominator-only rate covariance (surveys independent).
            if all(b[3] is not None for b in blocks):
                C_den = np.zeros((n_tot, n_tot))
                i0 = 0
                for b in blocks:
                    m = len(b[0])
                    C_den[i0:i0 + m, i0:i0 + m] = b[3]
                    i0 += m
                Ci = np.linalg.inv(cov * 1e18)
                # recover_dtd_weighted works with R in /Gyr (R*1e9) and C*1e18, so Phi = covPhi A^T Ci (1e9 R):
                G = covPhi @ A.T @ Ci * 1e9  # maps R in /yr to Phi
                Phi_den[k] = np.sqrt(np.clip(np.diag(G @ C_den @ G.T), 0, None))
        if np.any(Phi == 0):
            print(f"WARNING ({label}): DTD bins at the nnls Phi=0 bound:", np.argwhere(Phi == 0).tolist())
        resid = Phi / Phi_true - 1
        den_rel = np.nan_to_num(np.median(Phi_den / Phi_true, 0))  # EXPERIMENTAL, may be removed (0 if absent)
        results[sample] = dict(Phi=Phi, Phi_true=Phi_true, Phi_err=Phi_err, resid=resid, n=len(reals),
                               den_rel=den_rel, den_abs=np.nan_to_num(np.median(Phi_den, 0)))
        for j in range(n_dtd):
            sd = resid[:, j].std(ddof=1)
            eom_tot = np.hypot(sd / np.sqrt(len(reals)), den_rel[j])  # EXPERIMENTAL, may be removed
            summary.append(dict(sample=label, delay_bin=f"{tau_edges_Gyr[j]:g}-{tau_edges_Gyr[j + 1]:g}",
                                truth=Phi_true[:, j].mean(), mean=Phi[:, j].mean(),
                                mean_resid_pct=100 * resid[:, j].mean(),
                                error_of_mean_pct=100 * sd / np.sqrt(len(reals)),
                                bias_over_eom=resid[:, j].mean() / (sd / np.sqrt(len(reals))),
                                scatter_pct=100 * sd,
                                median_reported_error=np.median(Phi_err[:, j]),  # latex_results quotes this
                                median_reported_pct=100 * np.median(Phi_err[:, j] / Phi_true[:, j]),
                                denom_pct=100 * den_rel[j],  # EXPERIMENTAL, may be removed
                                error_of_mean_with_denom_pct=100 * eom_tot,
                                bias_over_eom_with_denom=resid[:, j].mean() / eom_tot,
                                n_realizations=len(reals)))

    fig, (ax, axr) = plt.subplots(2, 1, figsize=(4.5, 5), dpi=300, sharex=True,
                                  gridspec_kw=dict(height_ratios=[3, 1.3], hspace=0.05))
    tau_c = np.sqrt(tau_edges_Gyr[:-1] * tau_edges_Gyr[1:])  # log centres
    shift = {"HOURGLASS": 0.9, "combined": 1.1}  # multiplicative offsets so the two samples don't overlap
    tau_fine = np.logspace(np.log10(tau_edges_Gyr[0]), np.log10(tau_edges_Gyr[-1]), 2000)
    ax.plot(tau_fine, prompt_fraction_DTD(tau_fine, eta_true, fP_true), color="0.5", lw=0.8, label="True DTD")
    for sample, label, color, marker in COMBINED_SAMPLES:
        res = results[sample]
        n, x = res["n"], tau_c * shift[sample]
        Phi, resid = res["Phi"], res["resid"]
        ax.stairs(res["Phi_true"].mean(0), tau_edges_Gyr, color=color, lw=1, ls="--")
        sdP = Phi.std(0, ddof=1)
        _mean_with_two_errors(ax, x, Phi.mean(0), None, np.hypot(sdP / np.sqrt(n), res["den_abs"]), None,  # hypot: EXPERIMENTAL
                              np.median(res["Phi_err"], 0), color,
                              marker, f"{label} (mean of {n})")
        sdr = 100 * resid.std(0, ddof=1)
        err_r = 100 * np.median(res["Phi_err"] / res["Phi_true"], 0)
        _mean_with_two_errors(axr, x, 100 * resid.mean(0), None, np.hypot(sdr / np.sqrt(n), 100 * res["den_rel"]), None,
                              err_r, color, marker, None)  # hypot with denom term: EXPERIMENTAL, may be removed
    from matplotlib.lines import Line2D
    truth_key = Line2D([], [], color="0.3", lw=1, ls="--", label="Truth: noiseless rate inverted\n(same A and weights)")
    handles, _ = ax.get_legend_handles_labels()
    # The error on the mean is scatter / sqrt(N), plus the shared-denominator noise in quadrature (see above)
    eom_label = f"Error on the mean across {len(reals)} realizations"
    ax.legend(handles=handles + [truth_key] + _error_key_handles(eom_label), fontsize=6, loc="lower left")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(tau_edges_Gyr[0], tau_edges_Gyr[-1])
    ax.set_ylabel(r"$\Phi(\tau)$ [SNe / M$_\odot$ / Gyr]")
    ax.set_title("Non-parametric DTD recovery", fontsize=10)
    axr.axhline(0, color="0.45", ls="--", lw=1)
    for e in tau_edges_Gyr[1:-1]:
        axr.axvline(e, color="0.85", lw=0.6, zorder=0)
    axr.set_xlabel("Delay time (Gyr)")
    axr.set_ylabel("Residual from\ntruth [%]")
    outpath = pathlib.Path(__file__).parent / FIG_OUTPUT_DIR / "fig15_roman_vs_combined.png"
    save_png_and_pdf(fig, outpath, bbox_inches="tight")
    plt.close(fig)
    print("saved to", outpath)
    return pd.DataFrame(summary)


def fig_14_combined():
    return run_a_cmd(HOURGLASS_DES_SDSS_FIG14_CONFIG, [])


def fig_15_combined():
    return run_a_cmd(HOURGLASS_DES_SDSS_FIG15_CONFIG, [])


def fig_14_15_combined(rerun=True):
    """Figs 14 and 15, mean over the 20 prompt realizations for Roman alone and Roman + DES + SDSS. Systematics: the
    built-in SCONE-threshold and CC terms and cut systematics for all surveys, no non-fiducial FITOPT
    (see the configs). rerun=False replots from
    OUTPUT_DIR/fig_1{4,5}_combined.csv. Writes OUTPUT_DIR/fig_14_15_combined_summary.csv."""
    if rerun:
        out14, out15 = fig_14_combined(), fig_15_combined()
    else:
        out14, out15 = OUTPUT_DIR / "fig_14_combined.csv", OUTPUT_DIR / "fig_15_combined.csv"
    df14, df15 = pd.read_csv(out14), pd.read_csv(out15)
    s14 = fig_14_combined_plot(df14)
    s15 = fig_15_combined_plot(df15)
    summary_path = OUTPUT_DIR / "fig_14_15_combined_summary.csv"
    pd.concat([s14.assign(figure=14), s15.assign(figure=15)], ignore_index=True).to_csv(summary_path, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.precision", 4):
        print(s14)
        print(s15)
    print("saved to", summary_path)


# Spectroscopic TYPE codes in the data FITRES files.
#   SDSS: Sako+18 Table 3 (SNDATA_ROOT/lcmerge/SDSS_allCandidates+BOSS/*.README).
#         Ia = SNIa (118, 120); CC = SNIb (111, 115), SNIc (112), SNII (113, 117).
#         Photometric types (101-106), SNIa? (119), SLSN (114), AGN (110), Variable (5), Unknown (0) are excluded.
#   DES:  SNTYPE key (SNDATA_ROOT/lcmerge/DES-SN5YR/DES-SN5YR_DES/*.README).
#         Ia = SNIa (1); CC = SNIIb (23), SNII (29), SNIb (32), SNIc (33), SNIbc (39).
#         Uncertain "?" types (1xx), SNIa-pec (4), SNI (5), SLSN, AGN, TDE, M-star and NO_TYPE (0) are excluded.
SPEC_TYPE_COL = "TYPE"
SPEC_TYPES = {
    "SDSS": {"IA": [118, 120], "CC": [111, 112, 113, 115, 117]},
    "DES": {"IA": [1], "CC": [23, 29, 32, 33, 39]},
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
    """Run only the spectroscopically confirmed (Ia + CC) data through sauron's cuts and CC decontamination step.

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
        ia_vals, cc_vals = SPEC_TYPES[survey]["IA"], SPEC_TYPES[survey]["CC"]
        index = 1  # Real data has a single DATA_ALL file.
        data_key = f"{survey}_DATA_ALL_{index}"
        data = runner.datasets[data_key]
        if data.spec_type_col is None:
            raise ValueError(f"Spec type column '{SPEC_TYPE_COL}' was not loaded for {data_key}.")

        # Keep only spec-confirmed Ia and CC, then apply the same cuts as sauron.py.
        n_before = len(data.df)
        data.df = data.df[data.df[SPEC_TYPE_COL].isin(ia_vals + cc_vals)]
        print(f"{survey}: kept {len(data.df)} / {n_before} data SNe with a spec Ia or CC type")
        runner.apply_cuts(survey, subset_version=True)
        runner.apply_cuts(survey)

        data = runner.datasets[data_key]  # apply_cut rebinds .df, the object is the same
        z_bins = runner.fit_args_dict["z_bins"][survey]
        is_ia = data.df[SPEC_TYPE_COL].isin(ia_vals)

        # The decontamination step itself (CC cut + bias correction) as sauron runs it, plus the simulated Ia
        # efficiency of the P_Ia cut, which sauron has in eff_ij.
        n_pred = decontaminated_ia_counts(runner, prob_thresh, index, survey)

        # Pieces for bookkeeping.
        n_true = _masked_z_counts(data, is_ia, z_bins)
        n_cc = _masked_z_counts(data, ~is_ia, z_bins)
        n_ia_scone = _masked_z_counts(data, is_ia, z_bins, prob_thresh)
        n_cc_scone = _masked_z_counts(data, ~is_ia, z_bins, prob_thresh)
        n_scone = n_ia_scone + n_cc_scone
        # Net correction sauron applied (CC removed, Ia lost to the cut added back). 1 where nothing is predicted.
        bias = np.divide(n_scone, n_pred, out=np.ones_like(n_pred), where=n_pred > 0)

        table = pd.DataFrame({
            "z_lo": z_bins[:-1], "z_hi": z_bins[1:],
            "N_Ia_true": n_true, "N_CC_true": n_cc,
            "N_Ia_scone": n_ia_scone, "N_CC_scone": n_cc_scone,
            "bias_corr": bias, "N_Ia_pred": n_pred,
            "pred-true": n_pred - n_true,
        })
        print(f"\n{survey} spec-confirmed sample, PROB_SCONE > {prob_thresh}:\n"
              f"{table.to_string(index=False, float_format=lambda v: f'{v:.3f}')}")
        print(f"{survey} totals: true Ia = {n_true.sum():.0f}, predicted Ia = {n_pred.sum():.1f} "
              f"(ratio {n_pred.sum() / n_true.sum():.3f}); CC before SCONE cut = {n_cc.sum():.0f}, "
              f"CC passing SCONE = {n_cc_scone.sum():.0f}, Ia lost to SCONE = {(n_true - n_ia_scone).sum():.0f}\n")

        results[survey] = dict(z_bins=z_bins, n_true=n_true, n_pred=n_pred, n_scone=n_scone, n_cc=n_cc,
                               n_cc_scone=n_cc_scone, n_ia_scone=n_ia_scone, bias=bias, table=table)
    return results


def figure_XX(prob_thresh=0.5):
    """Spectroscopically confirmed data only: number of true SNe Ia (from spec typing) vs. the number of SNe Ia
    sauron predicts after the CUTS, the SCONE cut and the bias correction of the CC decontamination step."""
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
        ax.errorbar(z_centers - dz, r["n_true"], yerr=np.sqrt(r["n_true"]), fmt="o", ms=5, color="black",
                    label="True Ia (spec)")
        has_cc = r["n_cc"] > 0  # skip empty CC bins so they don't clutter the zero line
        ax.errorbar(z_centers[has_cc] + dz[has_cc], r["n_cc"][has_cc], yerr=np.sqrt(r["n_cc"][has_cc]), fmt="^",
                    ms=5, color="C2", label="True CC (spec)")
        ax.set_ylabel("Counts")
        ax.set_title(survey)
        ax.text(0.97, 0.97,
                f"True Ia: {r['n_true'].sum():.0f}\nPredicted Ia: {r['n_pred'].sum():.1f}\n"
                f"CC passing SCONE: {r['n_cc_scone'].sum():.0f} / {r['n_cc'].sum():.0f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

        # Same pull definition as run_decontamination: (pred - true) / sqrt(true).
        with np.errstate(divide="ignore", invalid="ignore"):
            pull = (r["n_pred"] - r["n_true"]) / np.sqrt(r["n_true"])
        ax_res.plot(z_centers, pull, "s", ms=5, color="C3")
        ax_res.axhline(0, color="k", ls="--", lw=1)
        ax_res.set_xlabel("Redshift")
        ax_res.set_ylabel(r"(Pred $-$ True) / $\sqrt{\rm True}$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=9, bbox_to_anchor=(0.5, 0.95))
    fig.suptitle("Spectroscopically confirmed SNe: true vs. predicted Ia after CC decontamination")
    plt.tight_layout(rect=(0, 0, 1, 0.92))

    generated_figures_dir = pathlib.Path(__file__).parent / FIG_OUTPUT_DIR
    os.makedirs(generated_figures_dir, exist_ok=True)
    outname = generated_figures_dir / "spec_confirmed_CC_decontamination.png"
    save_png_and_pdf(plt.gcf(), outname)
    plt.close()
    for survey in surveys:
        results[survey]["table"].to_csv(OUTPUT_DIR / f"spec_confirmed_CC_decontamination_{survey}.csv", index=False)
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
    "sys_error_breakdown": [fig_10],
    "11": [fig_11],
    "12": [fig_12],
    "13": [fig_13],
    "13_withsys": [fig_13],  # same as 13 since 2026-12-17
    "13_old": [fig_13_old],
    "14": [fig_14],
    "15": [fig_15],
    "14_15": [fig_14_15_realizations],
    "14_15_withsys20": [fig_14_15_withsys20],
    "14_15_combined": [fig_14_15_combined],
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
    fig_14_15_withsys20,
    fig_14_15_combined,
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
