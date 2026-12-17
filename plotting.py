"""Plotting routines for SAURON, split out of runner.py.

Every function here only reads the data it is given (or, for summary_plot, the runner's state) and writes
figures to disk; none of them change any fit inputs or results.
"""
import logging
import pathlib

import numpy as np
import matplotlib as mpl
import matplotlib.gridspec as gridspec
from matplotlib import pyplot as plt
from matplotlib import rcParams

# Silence matplotlib's own debug chatter.
logging.getLogger("matplotlib").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


def save_png_and_pdf(fig, path, **kwargs):
    """Save fig to path (a .png) and to the same path with .pdf. kwargs go to savefig."""
    path = pathlib.Path(path)
    for suffix in (".png", ".pdf"):
        fig.savefig(path.with_suffix(suffix), **kwargs)


# Units shown in the summary-plot axis labels, in the same order as default_parameter_name_dictionary.
default_parameter_unit_dictionary = {
    "AplusB_dtd": ["SNe yr$^{-1}$ M$_\\odot^{-1}$", "SNe M$_\\odot^{-1}$"]}


def update_rcParams(key, val):
    if key in rcParams:
        rcParams[key] = val


def LaurenNicePlots():
    update_rcParams("font.size", 10)
    update_rcParams("font.family", "serif")
    update_rcParams("xtick.major.size", 8)
    update_rcParams("xtick.labelsize", "large")
    update_rcParams("xtick.direction", "in")
    update_rcParams("xtick.minor.visible", True)
    update_rcParams("xtick.top", True)
    update_rcParams("ytick.major.size", 8)
    update_rcParams("ytick.labelsize", "large")
    update_rcParams("ytick.direction", "in")
    update_rcParams("ytick.minor.visible", True)
    update_rcParams("ytick.right", True)
    update_rcParams("xtick.minor.size", 4)
    update_rcParams("ytick.minor.size", 4)
    update_rcParams("xtick.major.pad", 10)
    update_rcParams("ytick.major.pad", 10)
    update_rcParams("legend.numpoints", 1)
    update_rcParams("mathtext.fontset", "cm")
    update_rcParams("mathtext.rm", "serif")
    update_rcParams("axes.labelsize", "x-large")
    update_rcParams("lines.marker", "None")
    update_rcParams("lines.markersize", 1)
    update_rcParams("lines.markeredgewidth", 1.0)
    update_rcParams("lines.markeredgecolor", "auto")

    cycle_colors = ["navy", "maroon", "darkorange", "darkorchid",  "6FADFA", "7D7D7D", "black"]
    # "darkmagenta",
    #cycle_colors = ['9F6CE6','FF984A','538050','6FADFA','7D7D7D','black']
    cycle_markers = ["o", "^", "*", "s", "X", "d", "1", "2", "3"]
    # cycle_colors = ['darkorchid','darkorange','darkturquoise']
    # cycle_markers = ['o','^','*']
    # + mpl.cycler(marker=cycle_markers)
    update_rcParams("axes.prop_cycle", mpl.cycler(color=cycle_colors) )


def plot_efficiency_matrix(eff_ij, z_bins, survey):
    """Save the transfer (efficiency) matrix eff_ij for a survey to plots/efficiency_matrix_<survey>.png."""
    LaurenNicePlots()
    plt.clf()
    plt.figure(figsize=(7, 6), dpi = 200)
    plt.imshow(eff_ij.T, origin="lower", aspect="auto",
               extent=[z_bins[0], z_bins[-1], z_bins[0], z_bins[-1]],
               vmin=0, vmax=np.max(eff_ij)
               )
    plt.colorbar(label=r"Efficiency (n$_{\mathrm{obs}}$ / n$_{\mathrm{sim}}$)")
    plt.title(f"Efficiency Matrix for {survey}")
    plt.ylabel("Recovered Redshift")
    plt.xlabel("True Redshift")
    path = f"plots/efficiency_matrix_{survey}.png"
    logging.debug(f"Saving efficiency matrix plot to {path}")
    save_png_and_pdf(plt.gcf(), path)


def plot_scone_decontamination(datasets, survey, index, z_bins, PROB_THRESH, n_data):
    """Debug plot comparing data/sim counts before and after the SCONE-cut CC decontamination."""
    plt.clf()
    data_norm = np.sum(datasets[f"{survey}_DATA_ALL_{index}"].z_counts(z_bins))
    plt.plot(datasets[f"{survey}_DATA_ALL_{index}"].z_counts(z_bins, PROB_THRESH)/data_norm, label="DATA ALL counts using JUST scone cut")
    plt.plot(n_data/data_norm, label="DATA ALL counts after scone cut decontamination")
    n_all = datasets[f"{survey}_DATA_ALL_{index}"].z_counts(z_bins)

    #n_data_ia = datasets[f"{survey}_DATA_IA"].z_counts(z_bins)
    #plt.plot(n_data_ia/data_norm, label="DATA IA counts cheating")

    plt.plot(n_all/data_norm, label="DATA counts before CC contamination")
    plt.axhline(0, color="k", linestyle="--", lw=1)
    n_sim = datasets[f"{survey}_SIM_ALL"].z_counts(z_bins)
    n_sim_scone_cut = datasets[f"{survey}_SIM_ALL"].z_counts(z_bins, prob_thresh=PROB_THRESH)
    sim_norm = np.sum(n_sim)
    plt.plot(n_sim/sim_norm, label="SIM ALL counts before scone cut")
    plt.plot(n_sim_scone_cut/sim_norm, label="SIM ALL counts after scone cut")
    logging.debug(f"Calculated n_data after scone cut decontamination: {n_data}")
    plt.legend()
    path = f"debug_plots/scone_decontamination_{survey}_dataset{index}.png"
    logging.debug(f"Saving scone decontamination plot to {path} ")
    plt.savefig(path)


def plot_systematic_covariance(survey, reduced_cov, reduced_cov_thresh, reduced_cov_rate_norm, cov_fitopt=None):
    """Debug plot of the reduced systematic covariance matrix and its individual terms."""
    plt.clf()
    ncols = 3 if cov_fitopt is None else 4

    plt.subplot(1, ncols, 1)
    plt.imshow(reduced_cov, origin="lower")
    plt.colorbar(label="Reduced Covariance")
    plt.title(f"Reduced Systematic Covariance Matrix for {survey}")
    plt.xlabel("Redshift Bin")
    plt.ylabel("Redshift Bin")
    plt.subplot(1, ncols, 2)
    plt.imshow(reduced_cov_thresh, origin="lower")
    plt.colorbar(label="Reduced Covariance")
    plt.title(f"Reduced Threshold Covariance Matrix for {survey}")
    plt.xlabel("Redshift Bin")
    plt.ylabel("Redshift Bin")
    plt.subplot(1, ncols, 3)
    plt.imshow(reduced_cov_rate_norm, origin="lower")
    plt.colorbar(label="Reduced Covariance")
    plt.title(f"Reduced Rate Norm Covariance Matrix for {survey}")
    plt.xlabel("Redshift Bin")
    plt.ylabel("Redshift Bin")
    if cov_fitopt is not None:
        plt.subplot(1, ncols, 4)
        fit_sd = np.sqrt(np.diag(cov_fitopt))
        fit_sd[fit_sd == 0] = 1
        plt.imshow(cov_fitopt / np.outer(fit_sd, fit_sd), origin="lower")
        plt.colorbar(label="Reduced Covariance")
        plt.title(f"Reduced FITOPT Covariance Matrix for {survey}")
        plt.xlabel("Redshift Bin")
        plt.ylabel("Redshift Bin")
    path = f"plots/cov_sys_{survey}.png"
    logging.debug(f"Saving systematic covariance plot to {path}")
    plt.savefig(path)


def plot_cut_systematics(survey, cov_cut, deltas, labels, n_nom, z_centers):
    """Debug plot of the reduced cut-systematic covariance and the fractional shift of each cut variant."""
    plt.clf()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    d = np.sqrt(np.diag(cov_cut))
    denom = np.outer(d, d)
    denom[denom == 0] = 1
    im = ax1.imshow(cov_cut / denom, origin="lower", vmin=-1, vmax=1, cmap="RdBu_r")
    fig.colorbar(im, ax=ax1, label="Reduced Covariance")
    ax1.set_title(f"Reduced Cut Systematic Covariance for {survey}")
    ax1.set_xlabel("Redshift Bin")
    ax1.set_ylabel("Redshift Bin")
    for delta, label in zip(deltas, labels):
        frac = np.divide(delta, n_nom, out=np.zeros_like(delta), where=n_nom != 0)
        ax2.plot(z_centers, frac, marker="o", label=label)
    ax2.axhline(0, color="k", linestyle="--", lw=1)
    ax2.set_xlabel("Redshift")
    ax2.set_ylabel(r"$\Delta$ / n$_{\mathrm{nom}}$")
    ax2.legend(fontsize=8)
    path = f"plots/cov_cut_sys_{survey}.png"
    logging.debug(f"Saving cut systematic covariance plot to {path}")
    fig.savefig(path)
    plt.close(fig)


def plot_sanity_checks(datasets, survey):
    """Save redshift and SCONE-probability histograms of the sim and data samples for a survey."""
    LaurenNicePlots()
    plt.clf()
    # for surv in ["DUMP_ALL", "SIM_ALL", "DATA_ALL_1"]:
    #     if surv == "DUMP_ALL":
    #         plt.subplot(1, 2, 1)
    #     if surv == "DATA_ALL_1":
    #         plt.subplot(1, 2, 2)
    #     zcol = datasets[f"{survey}_{surv}"].z_col
    #     try:
    #         plt.scatter(datasets[f"{survey}_{surv}"].df["SIM_PEAKMJD"], datasets[f"{survey}_{surv}"].df[zcol], alpha=0.5, label=surv)
    #     except Exception as _:
    #         plt.scatter(datasets[f"{survey}_{surv}"].df["PEAKMJD"], datasets[f"{survey}_{surv}"].df[zcol], alpha=0.5, label=surv)
    # plt.xlabel("Peak MJD")
    # plt.ylabel("Recovered Redshift")
    # plt.legend()
    # #plt.yscale("log")
    # plt.savefig(f"sanity_check_peakmjd_{survey}.png")


    plt.figure(figsize=(8, 8))
    ax1 = plt.subplot(2, 1, 1)
    plt.tight_layout(pad=3.0)

    bins = np.linspace(np.min(datasets[f"{survey}_DUMP_ALL"].df[datasets[f"{survey}_DUMP_ALL"].z_col]),
                       np.max(datasets[f"{survey}_DUMP_ALL"].df[datasets[f"{survey}_DUMP_ALL"].z_col]), 20)

    labels = ["Uncut Simulation CC", "Uncut Simulation IA", "Simulated Detected IA", "Simulated Detected CC"]
    for i, ds in enumerate([f"{survey}_DUMP_CC", f"{survey}_DUMP_IA", f"{survey}_SIM_IA", f"{survey}_SIM_CC"]):
        data = datasets[ds].df
        zcol = datasets[ds].z_col
        plt.hist(data[zcol], bins=bins, alpha=1.0, label=labels[i], histtype="step", linewidth=2)

    plt.xlabel("Redshift")
    plt.ylabel("Counts")
    plt.yscale("log")
    plt.legend(fontsize=12)
    plt.subplot(2, 1, 2, sharex=ax1)

    bins = np.linspace(np.min(datasets[f"{survey}_DUMP_ALL"].df[datasets[f"{survey}_DUMP_ALL"].z_col]),
                       np.max(datasets[f"{survey}_DUMP_ALL"].df[datasets[f"{survey}_DUMP_ALL"].z_col]), 10)

    labels = ["Uncut Simulation IA+CC", "Simulated Detected IA+CC", f"{survey} Data"]
    for i, ds in enumerate([f"{survey}_DUMP_ALL", f"{survey}_SIM_ALL", f"{survey}_DATA_ALL_1"]):
        data = datasets[ds].df
        zcol = datasets[ds].z_col
        if "DATA" in ds:
            plt.hist(data[zcol], bins=bins, alpha=1, label=labels[i], histtype="step", linewidth=2, color="black")
        else:
            plt.hist(data[zcol], bins=bins, alpha=1, label=labels[i], histtype="step", linewidth=2)


    plt.xlabel("Redshift")
    plt.yscale("log")
    plt.ylabel("Counts")
    plt.legend(fontsize=12)
    plt.tight_layout(pad=3.0)
    plt.suptitle(f"Simulation and Data Counts for {survey}", fontsize=16)
    path = f"debug_plots/sanity_check_counts_{survey}.png"
    logging.debug(f"Saving sanity check plots {path}")
    save_png_and_pdf(plt.gcf(), path)

    plt.clf()
    bins = np.linspace(0, 1, 20)
    labels = ["Simulated Detected IA+CC", f"{survey} Data"]
    for i, ds in enumerate([f"{survey}_SIM_ALL", f"{survey}_DATA_ALL_1"]):
        data = datasets[ds].df
        zcol = datasets[ds].z_col
        scone_col = datasets[ds].scone_col
        if "DATA" in ds:
            plt.hist(data[scone_col], bins=bins, alpha=1, label=labels[i], histtype="step", linewidth=2, color="black")
        else:
            plt.hist(data[scone_col], bins=bins, alpha=1, label=labels[i], histtype="step", linewidth=2)
    plt.xlabel("Scone Probability")
    plt.ylabel("Counts")
    plt.yscale("log")
    plt.legend()
    path = f"debug_plots/sanity_check_scone_{survey}.png"

    logging.debug(f"Saving sanity check plots {path}")
    plt.savefig(path)


def summary_plot(runner, x_zoom=1.0):
    """Generate a plot of the results, including predicted vs observed counts and chi2 contours.

    runner is a sauron_runner after fitting (needs results, final_counts, rates_to_plot, fit_args_dict, ...).
    x_zoom scales the width of the right-hand panel's x range about its center (e.g. 0.8 = 80% as wide).
    """
    from runner import default_parameter_name_dictionary  # deferred: runner imports this module

    surveys = runner.results.keys()
    num_plots = len(surveys) + 1
    sides = int(np.ceil(num_plots/2))
    LaurenNicePlots()

    fig = plt.figure(figsize=(9, 4), dpi=200)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1])

    ax1 = plt.subplot(gs[0])
    ax2 = plt.subplot(gs[1])


    plt.tight_layout()
    fig.tight_layout(pad=3.0)


    surveys = list(surveys)
    sys_bar_labelled = False
    for i, survey in enumerate(surveys):
        s = survey
        if survey != "combined":
            z_centers = np.array(runner.fit_args_dict["z_centers"][survey])

            yerr = np.array([runner.final_counts[survey]["binned_rate_84"] - runner.final_counts[survey]["binned_rate"],
                runner.final_counts[survey]["binned_rate"] - runner.final_counts[survey]["binned_rate_16"]])
            index = -1
            xerr = runner.fit_args_dict["z_centers_err"][survey][index] # this needs to be fixed for multiple sim datasets

            # Systematic error: grey bar for the total (stat ⊕ sys) behind the colored stat-only bar.
            binned_rate = runner.final_counts[survey]["binned_rate"]
            sys_err = runner.final_counts[survey].get("binned_rate_sys_err")
            has_sys = sys_err is not None and np.any(np.asarray(sys_err) > 0)
            if has_sys:
                total_err = np.sqrt(yerr**2 + np.asarray(sys_err)[None, :]**2)
                ax1.errorbar(z_centers, binned_rate, yerr=total_err, fmt="none", ecolor="grey", elinewidth=3,
                             alpha=0.6, capsize=0, zorder=1,
                             label=None if sys_bar_labelled else "Stat ⊕ sys")
                sys_bar_labelled = True
            stat_label = f" {survey} Binned Rate (stat)" if has_sys else f" {survey} Binned Rate "
            ax1.errorbar(z_centers, binned_rate, xerr=xerr, yerr=yerr, fmt="o", label=stat_label, ms=5,
                         zorder=2)

            ax1.set_xlabel("Redshift")
            # Let matplotlib pick the ticks; label them in units of 1e-5 to match the axis label.
            ax1.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda y, _: f"{y * 1e5:g}"))
            ax1.set_ylabel(r"Rate $[\times 10^{-5}$ SNe yr$^{-1}$ Mpc$^{-3}]$")


        if isinstance(runner.results[s], list):
            df = runner.results[s][0]
        else:
            df = runner.results[s]


        if "combined" in surveys:
            extraplot_survey = "combined"
        else:
            extraplot_survey = surveys[-1]

        if survey == extraplot_survey:
            smallest_x = np.inf
            biggest_x = -np.inf
            smallest_y = np.inf
            biggest_y = -np.inf
            things_to_plot = runner.rates_to_plot[survey]
            for ii, item in enumerate(things_to_plot):
                rate_fine = item["predicted_rate"]
                z_centers_fine = item["z_centers_fine"]
                z_centers = item["z_centers"]
                predicted_rate_16 = item["predicted_rate_16"]
                predicted_rate_84 = item["predicted_rate_84"]


                if item["csfr_name"] is not None:
                    csfr_label = item["csfr_name"]
                    csfr_label = csfr_label.replace("$", "").replace("\\", "").replace("_", " ")
                    # Loop through and capitalize first letter of each word
                    for i, letter in enumerate(csfr_label):
                        if letter.isalpha() and (i == 0 or csfr_label[i-1] == " "):
                            csfr_label = csfr_label[:i] + csfr_label[i].upper() + csfr_label[i+1:]

                    label = f"Best Fit Rate ({csfr_label} CSFR)"
                else:
                    label = "Best Fit Rate "

                chi_2 = item["chi"]
                reduced_chi_2 = chi_2 / (len(z_centers) - len(runner.final_counts[survey]["result"]))

                #label += "\n $\\chi^2_{reduced}$ " + f"= {reduced_chi_2:.2f}"

                color_index = ii + len(surveys) -1
                curve_color = "k" if len(things_to_plot) == 1 else "C"+str(color_index)
                if "non_parametric" not in runner.rate_function_name:
                    ax1.plot(z_centers_fine, rate_fine, label=label, color = curve_color)
                else:
                    ax1.plot(z_centers, rate_fine, label=label, color = curve_color)

                if len(things_to_plot) == 1:
                    label = "1 sigma confidence region"
                    color = "gray"
                else:
                    label = None
                    color = "C"+str(color_index)

                if "predicted_rate_fine_16" in item:  # combined fit: one band over all surveys (see runner.py)
                    ax1.fill_between(z_centers_fine, item["predicted_rate_fine_16"], item["predicted_rate_fine_84"],
                                     color=color, alpha=0.5, label=label)
                else:
                    ax1.fill_between(z_centers, predicted_rate_16, predicted_rate_84, color=color, alpha=0.5,
                                     label=label)


                #f_x = [0.05504582463125854, 0.0703363706701545, 0.10193679720668135, 0.15494386472749114, 0.2008154146511998, 0.262996845072539, 0.25178381325454047, 0.3058103034270645, 0.35473994491995636, 0.45157989344700566, 0.548419841974055, 0.6523953080982056, 0.7502545910839893, 0.8521913882906709, 0.9531090274245768]
                #f_y = [0.000027570946957244527, 0.000024788513671054033, 0.000025562153065155003, 0.000030521056092238684, 0.00003435059259758193, 0.00002883758002898668, 0.00003601373074021692, 0.00004269628409450243, 0.00003775739234030398, 0.00003749055951201835, 0.00005061882337679413, 0.000051829737326348544, 0.00006262020770162846, 0.00006144704100200326, 0.00008121774138035307]
                #f_y = np.array(f_y)

               # x = [0.05935261062199595, 0.1708633544113032, 0.30395690813771875, 0.4118706466097882, 0.5971223335035152, 0.7949640058277835, 1.0269784735197014, 1.7356115508125238]
                #y = [0.00002534543015880397, 0.000029563247583904124, 0.000037965330504586786, 0.00003470483939484611, 0.000046914721332389875, 0.000060055326655245245, 0.00007638503126417242, 0.0000624115001994188]
                #ax1.plot(f_x, f_y, label="Frohmaier Data", color="C"+str(color_index))
                #ax1.plot(x, y, label = "Strolger Data", color="C"+str(color_index))
                if ii == 0:
                    props = dict(boxstyle="round", facecolor="white", alpha=0.8)

                if item["csfr_name"] is not None:

                    ax1.text(-0.55, 0.9 - ii * 0.1, "Reduced $\\chi^2$ ({} CSFR = {:.2f})".format(csfr_label, reduced_chi_2),
                        transform=plt.gca().transAxes, fontsize=10, verticalalignment="bottom",
                            horizontalalignment="right", bbox=props)
                else:
                    ax1.text(-0.85, 0.7 - ii * 0.1, "Reduced $\\chi^2$ = {:.2f}".format(reduced_chi_2),
                        transform=plt.gca().transAxes, fontsize=10, verticalalignment="bottom",
                            horizontalalignment="right", bbox=props)

            ax1.legend(loc = "lower right", fontsize=8, framealpha=0.5)

            if "non_parametric" not in runner.rate_function_name:

                if "combined" in surveys:
                    non_combined_datasets = [survey for survey in surveys if survey != "combined"]
                    label = "+".join(non_combined_datasets)
                else:
                    label = survey


                param_names = runner.param_names
                if param_names is None:
                    param_names = ["param_" + str(i) for i in range(len(runner.final_counts[survey]["result"]))]
                param_names = [p.replace("$", "") for p in param_names]
                param_names = [p.replace("\\", "") for p in param_names]


                df_list = runner.results[s]

                if runner.multiple_csfrs:
                    csfrs = [d["csfr"].values[0] for d in df_list]
                else:
                    csfrs = [None]

                # Literature values drawn on this panel: (x, y, xerr, yerr, color, ms, label).
                # Defined here, before the chi2 map, so the panel limits can include them.
                lit_points = []
                lit_hlines = []  # (y, color, label)
                lit_vlines = []  # (x, color, label)
                if runner.rate_function_name == "power_law":
                    lit_points = [(1.82, 2e-5,    .386, .32 * 1e-5,  "red",     10, "Lasker (2020)"),
                                  (1.7,  2.27e-5, 0.21, 0.19e-5,     "cyan",    10, "Frohmaier (2019)"),
                                  (2.04, 2.32e-5, 0.9,  0.15e-5,     "green",   10, "Dilday (2010)"),
                                  (2.11, 1.7e-5,  0.28, 0.3e-5,      "orange",  10, "Perrett (2012)"),
                                  (1.55, 2.4e-5,  0.02, 0.02e-5,     "magenta", 10, "Strolger (2020)")]
                if "AplusB" in runner.rate_function_name:
                    lit_points = [(9.3e-4, 2.8e-14, 3.1e-4, 1.2e-14, "magenta", 5, "D08)"),
                                  (3.3e-4, 1.9e-14, 0.2e-4, 0.1e-14, "red", 5, "P12"),
                                  (5.4e-4, 1.5e-14, 2e-4, 0.7e-14, "cyan", 5, "K08"),
                                  (3.9e-4, 5.3e-14, 0.7e-4, 1.1e-14, "green", 5, "S06")]
                if "power_law_dtd" in runner.rate_function_name:
                    results_dict = {"G11": (-1.1, 0.1),
                                    "P12": (-0.98, 0.05),
                                    "M12": (-1.12, 0.08),
                                    "W21": (-1.13, 0.05),}
                    lit_hlines = [(beta, "C"+str(i + 3), label + " $\\sigma$ = " + str(unc))
                                  for i, (label, (beta, unc)) in enumerate(results_dict.items())]
                if "prompt_fraction" in runner.rate_function_name:
                    lit_vlines = [(0.59, "white", "Simulated Value")]
                    lit_hlines = [(1.38e-4, "white", None)]

                # Panel limits: just enclose every point with its full (stat ⊕ sys) error bar, plus
                # literature points/lines, with a small margin. The chi2 map is computed over this same
                # box so it fills the panel.
                x_lo, x_hi, y_lo, y_hi = [], [], [], []
                for d in df_list:
                    x, xe = d[param_names[1]].iloc[0], d[f"{param_names[1]}_error"].iloc[0]
                    y, ye = d[param_names[0]].iloc[0], d[f"{param_names[0]}_error"].iloc[0]
                    x_lo.append(x - xe); x_hi.append(x + xe); y_lo.append(y - ye); y_hi.append(y + ye)
                for (x, y, xe, ye, *_rest) in lit_points:
                    x_lo.append(x - xe); x_hi.append(x + xe); y_lo.append(y - ye); y_hi.append(y + ye)
                for (y, *_rest) in lit_hlines:
                    y_lo.append(y); y_hi.append(y)
                for (x, *_rest) in lit_vlines:
                    x_lo.append(x); x_hi.append(x)
                pad = 0.08


                x_span = max(x_hi) - min(x_lo)
                y_span = max(y_hi) - min(y_lo)
                # Extra headroom at the top for the legend.
                x_center = 0.5 * (min(x_lo) + max(x_hi))
                x_half_width = 0.5 * (1 + 2 * pad) * x_span * x_zoom
                panel_extent = [x_center - x_half_width, x_center + x_half_width,
                                min(y_lo) - pad * y_span, max(y_hi) + 0.35 * y_span]
                # Fixed upper y limit for the AplusB figure (A axis); the chi2 map is computed over it.
                fixed_y_top = 7.5e-14 if "AplusB" in runner.rate_function_name else None
                if fixed_y_top is not None:
                    panel_extent[3] = fixed_y_top

                extent_chi_0s = []
                extent_chi_1s = []
                extent_chi_2s = []
                extent_chi_3s = []
                sys_bar_labelled_ax2 = False
                map_artists = []  # per CSFR: dict(csfr, im, cs), so the maps can be redrawn for more headroom
                for i, c in enumerate(csfrs):
                    logging.debug(f"Processing CSFR: {c}")
                    df = df_list[i]

                    extent_chi = list(panel_extent)

                    extent_chi_0s.append(extent_chi[0])
                    extent_chi_1s.append(extent_chi[1])
                    extent_chi_2s.append(extent_chi[2])
                    extent_chi_3s.append(extent_chi[3])
                    chi2_map = runner.generate_chi2_map(s, extent=extent_chi, index =1, csfr = c) # this needs to be fixed
                    chi2_map -= np.min(chi2_map)

                    sigma_map = chi2_map

                    # Reload param names with Latex included this time.

                    im = None
                    if not runner.multiple_csfrs:
                        # Can't do this with multiple rates from multiple CSFRs being plotted, as which would get to
                        # be the color map? Instead, just plot contours.
                        im = ax2.imshow(sigma_map, extent=extent_chi, origin="lower", aspect="auto", cmap="viridis")
                        plt.colorbar(im, ax=ax2, label="Δχ²")
                    # Δχ² contour levels for 2 parameters (≈1σ, 2σ, 3σ confidence regions; see Numerical Recipes / χ² tables)
                    cs = ax2.contour(sigma_map, levels=[2.30, 6.18, 11.83], extent=extent_chi, colors="k", linewidths=1)
                    map_artists.append({"csfr": c, "im": im, "cs": cs})
                    contour_level = cs.allsegs[0]
                    segment = contour_level[0]  # This is a NumPy array of shape (N, 2)

                    x_coords = segment[:, 0]
                    min_x = np.min(x_coords)
                    if min_x < smallest_x or smallest_x is None:
                        smallest_x = min_x
                    if min_x > biggest_x or biggest_x is None:
                        biggest_x = min_x
                    y_coords = segment[:, 1]
                    min_y = np.min(y_coords)
                    if min_y < smallest_y or smallest_y is None:
                        smallest_y = min_y
                    if min_y > biggest_y or biggest_y is None:
                        biggest_y = min_y
                    logging.debug(f"Scatter plotting the following values: {df[param_names[1]]}, {df[param_names[0]]}")

                    chi_plot_label = f"{label}"
                    if runner.multiple_csfrs:
                        csfr_label = c
                        csfr_label = csfr_label.replace("$", "").replace("\\", "").replace("_", " ")
                        # Loop through and capitalize first letter of each word
                        for i, letter in enumerate(csfr_label):
                            if letter.isalpha() and (i == 0 or csfr_label[i-1] == " "):
                                csfr_label = csfr_label[:i] + csfr_label[i].upper() + csfr_label[i+1:]
                        chi_plot_label += f" ({csfr_label} CSFR)"
                    # "{p}_error" is the total (stat ⊕ sys) error; "{p}_stat_error" is stat-only.
                    # If stat-only is available, draw the total in white underneath the colored stat bar.
                    stat_cols = [f"{param_names[1]}_stat_error", f"{param_names[0]}_stat_error"]
                    has_stat_split = all(col in df.columns for col in stat_cols)
                    if has_stat_split:
                        # White shows against the chi2 map; with contours only (multiple CSFRs) the background is
                        # white, so use grey there.
                        sys_color = "white" if im is not None else "grey"
                        ax2.errorbar(df[param_names[1]], df[param_names[0]],
                                     xerr=df[f"{param_names[1]}_error"], yerr=df[f"{param_names[0]}_error"],
                                     fmt="none", ecolor=sys_color, elinewidth=3, capsize=0, zorder=3,
                                     label=None if sys_bar_labelled_ax2 else "Stat ⊕ sys")
                        sys_bar_labelled_ax2 = True
                        ax2.errorbar(df[param_names[1]], df[param_names[0]],
                                     xerr=df[stat_cols[0]], yerr=df[stat_cols[1]], fmt="o",
                                     ms=5, label=chi_plot_label + " (stat)", zorder=4)
                    else:
                        ax2.errorbar(df[param_names[1]], df[param_names[0]],
                                     xerr=df[f"{param_names[1]}_error"], yerr=df[f"{param_names[0]}_error"],
                                     fmt="o", ms=5, label=chi_plot_label)
                for (x, y, xe, ye, color, ms, lit_label) in lit_points:
                    ax2.errorbar(x, y, xerr=xe, yerr=ye, color=color, fmt="o", ms=ms, label=lit_label)
                linestyle = "--" if "prompt_fraction" in runner.rate_function_name else "-"
                for (y, color, lit_label) in lit_hlines:
                    ax2.axhline(y, color=color, linestyle=linestyle, label=lit_label)
                for (x, color, lit_label) in lit_vlines:
                    ax2.axvline(x, color=color, linestyle=linestyle, label=lit_label)


                label_names = default_parameter_name_dictionary.get(runner.rate_function_name, None)
                if label_names is None:
                    label_names = param_names


                ax2.set_xlabel(label_names[1])
                ax2.set_ylabel(label_names[0])
                unit_names = default_parameter_unit_dictionary.get(runner.rate_function_name, ["", ""])
                y_unit = f" {unit_names[0]}" if unit_names[0] else ""
                x_unit = f" {unit_names[1]}" if unit_names[1] else ""


                # Adaptively define the ticks
                extent_chi_0s = np.array(extent_chi_0s)
                extent_chi_1s = np.array(extent_chi_1s)
                extent_chi_2s = np.array(extent_chi_2s)
                extent_chi_3s = np.array(extent_chi_3s)

                smallest_x = np.min(extent_chi_0s)
                biggest_x = np.max(extent_chi_1s)
                smallest_y = np.min(extent_chi_2s)
                biggest_y = np.max(extent_chi_3s)

                # Pin the axes to the chi2 map extent (union of extents if multiple CSFRs) so the
                # background map fills the panel instead of being shrunk by literature points etc.
                ax2.set_xlim(smallest_x, biggest_x)
                ax2.set_ylim(smallest_y, biggest_y)

                # Shrink the legend until it lies entirely inside the panel.
                renderer = fig.canvas.get_renderer()
                for legend_fontsize in [8, 7, 6, 5.5, 5, 4.5, 4]:
                    leg = ax2.legend(loc="upper right", fontsize=legend_fontsize, ncol=2, markerscale=0.6,
                                     framealpha=0.7, borderaxespad=0.3, columnspacing=1.0, handletextpad=0.4)
                    leg_box = leg.get_window_extent(renderer)
                    ax_box = ax2.get_window_extent(renderer)
                    if leg_box.x0 >= ax_box.x0 and leg_box.y0 >= ax_box.y0:
                        break

                # Raise the top of the panel until all data and literature lines/points sit below the
                # legend. The legend's height in axes fraction is independent of the y limits, so one
                # adjustment suffices. The chi2 map is recomputed over the taller extent so it still fills
                # the panel.
                leg_bottom = leg.get_window_extent(renderer).transformed(ax2.transAxes.inverted()).y0
                margin = 0.03
                content_top = max(y_hi)
                y0, y1 = ax2.get_ylim()
                needs_room = leg_bottom - margin > 0 and (content_top - y0) / (y1 - y0) > leg_bottom - margin
                if fixed_y_top is None and needs_room:
                    new_top = y0 + (content_top - y0) / (leg_bottom - margin)
                    x0, x1 = ax2.get_xlim()
                    new_extent = [x0, x1, y0, new_top]
                    for art in map_artists:
                        new_map = runner.generate_chi2_map(s, extent=list(new_extent), index=1, csfr=art["csfr"])
                        new_map -= np.min(new_map)
                        if art["im"] is not None:
                            art["im"].set_data(new_map)
                            art["im"].set_extent(new_extent)
                            art["im"].set_clim(np.min(new_map), np.max(new_map))
                        try:
                            art["cs"].remove()
                        except (AttributeError, NotImplementedError, ValueError):
                            for coll in art["cs"].collections:
                                coll.remove()
                        art["cs"] = ax2.contour(new_map, levels=[2.30, 6.18, 11.83], extent=new_extent,
                                                colors="k", linewidths=1)
                    ax2.set_xlim(x0, x1)
                    ax2.set_ylim(y0, new_top)

                y_limits = ax2.get_ylim()

                # if runner.rate_function_name == "power_law_dtd":
                #     ax2.set_ylim(-1.4, -0.8) # Manual override for visualization of the DTD slope, since the literature values are all in a narrow range.

                ax2.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5))  # around 5 round-valued ticks
                y_ticks = [t for t in ax2.get_yticks() if y_limits[0] <= t <= y_limits[1]]


                log_norm = np.floor(np.log10(np.abs(max(y_ticks, key=abs))))
                norm = 10**log_norm
                log_norm = int(log_norm)
                # get current y label

                if log_norm < -1 or log_norm > 1:
                    current_ylabel = ax2.get_ylabel()
                    # update the y label to include the normalization factor
                    ax2.set_ylabel(f"{current_ylabel} ["+r"$\times"+"10^"+"{"+str(log_norm)+"}$"+y_unit+"]")
                else:
                    norm = 1
                    if y_unit:
                        ax2.set_ylabel(f"{ax2.get_ylabel()} [{y_unit.strip()}]")

                # Check the labels. If any are non-unique, dial up the precision until they are unique
                precision = 1
                while len(set([f"{y_tick/norm:.{precision}f}" for y_tick in y_ticks])) < len(y_ticks):
                    precision += 1

                # Label ticks in units of the normalization already shown in the axis label, so
                # matplotlib does not add its own "1e-5" offset text on top of the axis.
                ax2.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(
                    lambda y, _, norm=norm, precision=precision: f"{y/norm:.{precision}f}"))

                if "AplusB" in runner.rate_function_name:
                    # B (x axis) is ~1e-4: show the power of ten in the axis label, as for the y axis.
                    x_limits = ax2.get_xlim()
                    ax2.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5))
                    x_ticks = [t for t in ax2.get_xticks() if x_limits[0] <= t <= x_limits[1]]
                    x_log_norm = int(np.floor(np.log10(np.abs(max(x_ticks, key=abs)))))
                    x_norm = 10.0**x_log_norm
                    ax2.set_xlabel(f"{ax2.get_xlabel()} [" + r"$\times" + "10^{" + str(x_log_norm) + "}$"
                                   + x_unit + "]")
                    x_precision = 1
                    while len(set(f"{t/x_norm:.{x_precision}f}" for t in x_ticks)) < len(x_ticks):
                        x_precision += 1
                    ax2.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(
                        lambda x, _, n=x_norm, p=x_precision: f"{x/n:.{p}f}"))

                # # Do the same for x ticks
                # #x_limits = smallest_x, biggest_x
                # x_limits = ax2.get_xlim()
                # x_range = x_limits[1] - x_limits[0]
                # x_tick_spacing = x_range / 5  # Aim for around 5 ticks
                # x_ticks = np.arange(np.ceil(x_limits[0] / x_tick_spacing) * x_tick_spacing, np.floor(x_limits[1] / x_tick_spacing) * x_tick_spacing + x_tick_spacing, x_tick_spacing)
                # #ax2.set_xticks(x_ticks)

                # log_norm = np.floor(np.log10(np.abs(max(x_ticks))))
                # norm = 10**log_norm
                # log_norm = int(log_norm)

                # if "power_law_dtd" in runner.rate_function_name:
                #     x_unit = "SNe yr$^{-1}$ Mpc$^{-3}$"
                # else:
                #     x_unit = ""

                # if log_norm < -1 or log_norm > 1:
                #     # get current x label
                #     current_xlabel = ax2.get_xlabel()
                #     # update the x label to include the normalization factor
                #     ax2.set_xlabel(f"{current_xlabel} ["+r"$\times"+"10^"+"{"+str(log_norm)+"}$]" + f" {x_unit}")
                # else:
                #     norm = 1
                #  # Check the labels. If any are non-unique, dial up the precision until they are unique
                # precision = 1
                # while len(set([f"{x_tick/norm:.{precision}f}" for x_tick in x_ticks])) < len(x_ticks):
                #     precision += 1
                # ax2.set_xticklabels([f"{x_tick/norm:.{precision}f}" for x_tick in x_ticks])

    save_png_and_pdf(fig, "summary_plot.png")
