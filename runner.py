# Standard Library
import yaml

import copy
import glob
import logging
import os
import re
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import rcParams
import matplotlib as mpl

from scipy.optimize import minimize
from scipy.sparse import block_diag
from scipy import stats

# Astronomy
from astropy.cosmology import LambdaCDM

# Sauron modules
from config_loader import load_config
from funcs import (power_law, turnover_power_law, calculate_covariance_matrix_term, rescale_CC_for_cov,
                   calculate_null_counts, chi2, turnover_power_law_forced_cty,
                   non_parametric_histogram)
from SN_dataset import SN_dataset

from dtd_functions import (dtd_rate, power_law_DTD, binned_DTD, csfr_func_name_dictionary, precompute_AplusB, prompt_fraction_DTD,
                          calculate_DTD_x0_vals)

# Get the matplotlib logger
matplotlib_logger = logging.getLogger("matplotlib")

# Set the desired logging level (e.g., INFO, WARNING, ERROR, CRITICAL)
matplotlib_logger.setLevel(logging.WARNING)
# Logging is configured by the CLI entrypoint (sauron.py). Avoid configuring global logging on import.

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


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


cosmo = LambdaCDM(H0=70, Om0=0.315, Ode0=0.685)
# Cosmology parameters updated from Om0=0.3, Ode0=0.7 to Om0=0.315, Ode0=0.685 (Planck-like values)
# This change was made to match SNANA. If you require the previous values for consistency, revert to Om0=0.3, Ode0=0.7.

func_name_dictionary = {
    "power_law": power_law,
    "turnover_power_law": turnover_power_law,
    "dual_power_law": turnover_power_law,
    "turnover_power_law_forced_cty": turnover_power_law_forced_cty,
    "non_parametric_histogram": non_parametric_histogram,
    "file": "file"
}

dtd_func_name_dictionary = {
    "power_law_dtd": power_law_DTD,
    "binned_dtd": binned_DTD,
    "AplusB_dtd": "placeholder",
    "prompt_fraction_dtd": prompt_fraction_DTD
}

default_x0_dictionary = {
    "power_law": (2.27e-5, 1.7), # Does this cause issues in error sometimes?
    "turnover_power_law": (2.27e-5, 1.7, 7.5e-5, -0.1),
    "dual_power_law": (1, 0, 1, -2),
    "AplusB_dtd": (2.8e-14, 9.3e-4),
    "power_law_dtd": (-1, 1e-14),
    "prompt_fraction_dtd": (1.5e-4, 0.5)
}

default_parameter_name_dictionary = {
    "power_law": ["$\\alpha$", "$\\beta$"],
    "AplusB_dtd": ["A", "B"],
    "turnover_power_law": ["$\\alpha$", "$\\beta_1$", "$\\alpha_2$", "$\\beta_2$"],
    "power_law_dtd": ["$\\beta$", "$R_1$"],
    "prompt_fraction_dtd": ["$\\eta_{Ia}$", "$f_P$"]}

# Units shown in the summary-plot axis labels, in the same order as default_parameter_name_dictionary.
default_parameter_unit_dictionary = {
    "AplusB_dtd": ["SNe yr$^{-1}$ M$_\\odot^{-1}$", "SNe M$_\\odot^{-1}$"]}

default_bounds_dictionary = {
    "AplusB_dtd": ((0, 0), (np.inf, np.inf)),
}


def _numerical_hessian(f, x, args=(), step=1e-3):
    """Central-difference Hessian of the scalar function f at x.

    Used for the fit covariance instead of BFGS's hess_inv, which is a path-dependent approximation and is not
    reproducible run to run. x should be in the scaled (order-1) fit space, so one relative step suits all params.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    h = step * np.maximum(np.abs(x), 1.0)
    f0 = f(x, *args)
    H = np.empty((n, n))
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = h[i]
        H[i, i] = (f(x + ei, *args) - 2 * f0 + f(x - ei, *args)) / h[i] ** 2
        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej, *args) - f(x + ei - ej, *args)
                                 - f(x - ei + ej, *args) + f(x - ei - ej, *args)) / (4 * h[i] * h[j])
    if np.any(np.linalg.eigvalsh(H) <= 0):
        logging.warning(f"Numerical Hessian of chi2 is not positive definite at x={x} (eigenvalues "
                        f"{np.linalg.eigvalsh(H)}); the fit may not be at a minimum and its errors are unreliable.")
    return H


# ----------------------------------------------------------------------------------------------------
# FITOPT helpers. A Pippin output path names one fitopt (e.g. .../FITOPT001.FITRES.gz); the other fitopts
# live in the same directory and differ only in that number.
# ----------------------------------------------------------------------------------------------------
_FITOPT_TOKEN = re.compile(r"FITOPT(\d{3})")


def _parse_fitopt_list(value, key, survey):
    """Turn a config value (int, "001", "1,3", or a list of these) into a sorted list of unique ints."""
    if isinstance(value, (list, tuple)):
        items = list(value)
    elif isinstance(value, str):
        items = [item for item in value.split(",") if item.strip() != ""]
    else:
        items = [value]

    if len(items) == 0:
        raise ValueError(f"{key} for survey {survey} is empty; give at least one fitopt number.")

    fitopts = []
    for item in items:
        if isinstance(item, bool):
            raise ValueError(f"{key} for survey {survey} must contain integers; got {item!r}.")
        if isinstance(item, (int, np.integer)):
            fitopt = int(item)
        elif isinstance(item, str) and item.strip().isdigit():
            fitopt = int(item.strip())
        elif isinstance(item, float) and item.is_integer():
            fitopt = int(item)
        else:
            raise ValueError(f"{key} for survey {survey} must contain non-negative integers; got {item!r}.")
        if fitopt < 0:
            raise ValueError(f"{key} for survey {survey} must contain non-negative integers; got {item!r}.")
        fitopts.append(fitopt)
    return sorted(set(fitopts))


def _fitopt_path(path, fitopt):
    """Return `path` with its FITOPTnnn token swapped for `fitopt`, or None if it has no token."""
    path = str(path)
    if _FITOPT_TOKEN.search(os.path.basename(path)) is None:
        return None
    head, tail = os.path.split(path)
    return os.path.join(head, _FITOPT_TOKEN.sub(f"FITOPT{fitopt:03d}", tail))


def _fitopt_label(fitopt):
    """Name used in logs/errors: FITOPTnnn for a numbered fitopt, the label itself for a path-based one."""
    if isinstance(fitopt, (int, np.integer)):
        return f"FITOPT{int(fitopt):03d}"
    return str(fitopt)


def _split_systematic_fitopts(value, survey):
    """Split a SYSTEMATIC_FITOPTS value (not ALL/NONE) into (numbers, path_entries).

    Numbered items (int, "001", "1,3") go through _parse_fitopt_list. Mapping items give a path-based
    systematic: {NAME: optional label, <SIM/DATA key>: path or list of paths, ...}.
    """
    if isinstance(value, dict):
        items = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = None
    if items is None:
        return _parse_fitopt_list(value, "SYSTEMATIC_FITOPTS", survey), []
    entries = [item for item in items if isinstance(item, dict)]
    numbers = [item for item in items if not isinstance(item, dict)]
    if not entries and not numbers:
        raise ValueError(f"SYSTEMATIC_FITOPTS for survey {survey} is empty; give at least one fitopt.")
    numbers = _parse_fitopt_list(numbers, "SYSTEMATIC_FITOPTS", survey) if numbers else []
    return numbers, entries


def _fitopt_file_exists(path):
    """True if the path exists, or (for a path with wildcards) if the glob matches anything."""
    if glob.has_magic(path):
        return len(glob.glob(path)) > 0
    return os.path.exists(path)


def _available_fitopts(path):
    """Set of fitopt numbers present next to `path` (empty if it has no FITOPTnnn token).

    For a wildcard path, only fitopts present for every file the wildcard matches are returned.
    """
    path = str(path)
    tail = os.path.basename(path)
    match = _FITOPT_TOKEN.search(tail)
    if match is None:
        return set()
    prefix, suffix = tail[:match.start()], tail[match.end():]
    concrete = glob.glob(path) if glob.has_magic(path) else [path]
    if len(concrete) == 0:
        return set()

    available = None
    for file in concrete:
        pattern = os.path.join(glob.escape(os.path.dirname(file)),
                               glob.escape(prefix) + "FITOPT[0-9][0-9][0-9]" + glob.escape(suffix))
        found = {int(_FITOPT_TOKEN.search(os.path.basename(f)).group(1)) for f in glob.glob(pattern)}
        available = found if available is None else available & found
    return available


class sauron_runner:
    """Class to run SAURON analysis."""
    def __init__(self, args):
        self.args = args
        self.fit_args_dict = {}
        self.fit_args_dict["N_gen"] = {}
        self.fit_args_dict["null_counts"] = {}
        self.fit_args_dict["eff_ij"] = {}
        self.fit_args_dict["f_norm"] = {}
        self.fit_args_dict["n_data"] = {}
        self.fit_args_dict["cov_sys"] = {}
        self.fit_args_dict["cc_are_sep"] = {}
        self.fit_args_dict["z_bins"] = {}
        self.fit_args_dict["z_centers"] = {}
        self.fit_args_dict["n_datasets"] = {}
        self.fit_args_dict["simulated_rate_function"] = {}
        self.fit_args_dict["rate_params"] = {}
        self.fit_args_dict["fiducial_fitopts"] = {}
        self.fit_args_dict["systematic_fitopts"] = {}
        self.fit_args_dict["fitopt_paths"] = {}
        self.fit_args_dict["fitopt_delta_counts"] = {}
        self.results = {}
        self.final_counts = {}
        # CSFR bookkeeping. Stays at these defaults ("no CSFR") unless a DTD is specified in
        # FIT_OPTIONS, in which case parse_dtd_options fills them in for real.
        self.csfr_names = [None]
        self.rate_functions = {}
        self.multiple_csfrs = False

    @property
    def config(self):
        """The fully resolved config (parents merged in), loaded once on first use."""
        if getattr(self, "_config", None) is None:
            self._config = load_config(self.args.config)
        return self._config

    def parse_global_fit_options(self):
        """ Parse global fit options (I.e. those that apply to all surveys) from the config file."""

        fit_options = self.config.get("FIT_OPTIONS", {})



        rate_func = fit_options.get("RATE_FUNC")
        self.rate_function_name = fit_options.get("RATE_FUNCTION") if rate_func is None else rate_func
        dtd = fit_options.get("DTD")
        if dtd is not None and self.rate_function_name is not None:
            raise ValueError("Both DTD and RATE_FUNCTION cannot be specified simultaneously.")
        if self.rate_function_name is None and dtd is None:
            raise ValueError("RATE_FUNCTION (or RATE_FUNC) or DTD must be specified in FIT_OPTIONS in the config file.")

        if dtd is not None:
            logging.debug(f"DTD specified in config: {dtd}")
            self.parse_dtd_options(fit_options)

        else:
            logging.debug(f"RATE_FUNCTION specified in config: {self.rate_function_name}")
            self.rate_function = func_name_dictionary.get(self.rate_function_name, None)
            self.dtd_func = None

        self.param_names = default_parameter_name_dictionary.get(self.rate_function_name, None)

        potential_x0 = fit_options.get("X0", None)
        if potential_x0 is None:
            if "non_parametric" in self.rate_function_name:
                self.x0 = "non_param_x0_placeholder"
            elif "binned" in self.rate_function_name:
                pass
            else:
                self.x0 = default_x0_dictionary.get(self.rate_function_name, None)
                if self.x0 is None:
                    raise ValueError(f"No default X0 found for rate function: {self.rate_function_name}. Please specify X0 in FIT_OPTIONS.")
                else:
                    logging.warning(f"No X0 specified in FIT_OPTIONS. Using default initial guess "
                    f"for {self.rate_function_name}: {self.x0}")

             # The above should probably be changed.
        else:
            self.x0 = [float(i) for i in potential_x0.split(",")]

    def parse_dtd_options(self, fit_options):
        self.rate_function_name = fit_options.get("DTD")
        dtd_func = dtd_func_name_dictionary.get(self.rate_function_name, None)

        if dtd_func is None:
            dtd_func = dtd_func_name_dictionary.get(self.rate_function_name + "_dtd", None)
            self.rate_function_name = fit_options.get("DTD") + "_dtd"
            if dtd_func is None:
                raise ValueError(f"Unknown DTD function: {self.rate_function_name}")

        self.dtd_func = dtd_func

        if not self.rate_function_name.endswith("_dtd"):
            self.rate_function_name += "_dtd"

        if self.rate_function_name == "binned_dtd":
            bins = fit_options.get("BINS")
            if bins is None:
                logging.warning(
                    "No BINS specified for binned_dtd. Using default bins (3 bins between 0 and 14 Gyr)."
                )
                default_bins = np.array([0.0, 0.42, 2.4, 14.0])
                default_bin_means = (default_bins[:-1] + default_bins[1:]) / 2
                bins = np.array([0.0, 0.42, 2.4, 14.0])
                bin_means = (bins[:-1] + bins[1:]) / 2

                self.dtd_bins = bins
                self.x0 = np.array([140e-5, 25e-5, 1.8e-5])


                #self.x0 = np.interp(bin_means, default_bin_means, [140e-5, 25e-5, 1.8e-5])
                #self.x0 = 35.25e-5 * bin_means**-1
                #self.x0 = np.array([140e-5, 25e-5, 1.8e-5])

                bin_centers = (bins[:-1] + bins[1:]) / 2
                # self.x0 = np.interp(bin_centers, [0.21, 1.41, 8.2], [140e-5, 25e-5, 1.8e-5])
                #self.x0 = np.full(len(bins) - 1, 1e-4)
                param_names = []
                for i in range(len(self.x0)):
                    param_names.append(f"{bins[i]:.2f}-{bins[i+1]:.2f} Gyr")
                self.param_names = param_names

            else:
                bins = np.asarray(bins, dtype=float)
                self.x0 = np.full(len(bins) - 1, 1e-5)
            dtd_kwargs = {"bins": bins}
            self.dtd_bins = bins
        else:
            dtd_kwargs = None
        logging.debug(f"Parsed DTD options: rate_function_name={self.rate_function_name}, dtd_func={self.dtd_func}")
        # Figure out which CSFR(s) to convolve the DTD with. This used to be hardcoded inside
        # dtd_functions.py; now it's chosen by name from FIT_OPTIONS.CSFR in the config file. If CSFR
        # is given as a list (e.g. two names), this DTD gets fit once per CSFR, all the way through
        # sauron.py's main loop, with each fit's results tagged by which CSFR produced it.
        self.csfr_names = self._resolve_csfr_names(fit_options)
        self.multiple_csfrs = len(self.csfr_names) > 1

        if self.rate_function_name == "AplusB_dtd":
            self.rate_functions = {csfr_name: precompute_AplusB(
                z_data=np.linspace(0, 5, 100),
                cosmology=cosmo,
                csfr=csfr_func_name_dictionary[csfr_name]
            ) for csfr_name in self.csfr_names}
            logging.debug("Precomputed AplusB function for rate fitting up here!")
        else:
            self.rate_functions = {
                csfr_name: dtd_rate(dtd_func, kwargs=dtd_kwargs, csfr_func=csfr_func_name_dictionary[csfr_name])
                for csfr_name in self.csfr_names
            }
        # self.rate_function is the "currently active" rate function — everything downstream
        # (fit_rate, summary_plot, etc.) keeps reading this one attribute. sauron.py is responsible for
        # pointing it at a different entry of self.rate_functions before each fit when
        # self.multiple_csfrs is True.
        self.rate_function = self.rate_functions[self.csfr_names[0]]

    def _resolve_csfr_names(self, fit_options):
        """Parse and validate the CSFR field of FIT_OPTIONS into a list of one or more CSFR names.

        CSFR can be given as a single name (string) or a list of names (e.g. to fit the same DTD
        against two different assumed star formation histories). If it's omitted entirely, we fall
        back to 'double_power_law', which is the CSFR that used to be hardcoded.
        """
        csfr_option = fit_options.get("CSFR", None)
        if csfr_option is None:
            logging.warning(
                "No CSFR specified in FIT_OPTIONS. Defaulting to the 'B13' CSFR "
                "(the form that used to be hardcoded)."
            )
            csfr_names = ["B13"]
        elif isinstance(csfr_option, list):
            csfr_names = csfr_option
        else:
            csfr_names = [csfr_option]

        if len(csfr_names) == 0:
            raise ValueError("CSFR was specified as an empty list in FIT_OPTIONS. Provide at least one CSFR name.")

        unknown = [name for name in csfr_names if name not in csfr_func_name_dictionary]
        if unknown:
            raise ValueError(
                f"Unknown CSFR function(s): {unknown}. Available options: {list(csfr_func_name_dictionary.keys())}"
            )

        return csfr_names

    def _get_area_correction(self, args_dict, survey):
        area_correction = args_dict.get("AREA_FRAC", None)
        logging.debug(args_dict)
        if area_correction is None:
            logging.warning(f"AREA_FRAC not specified in FIT_OPTIONS for {survey}."
                             " Defaulting to 1.0 (no area correction).")
            area_correction = 1.0
        if self.fit_args_dict.get("area_frac") is None:
            self.fit_args_dict["area_frac"] = {}
        return area_correction

    def _get_f_norm(self, args_dict, survey):
        raw_f_norm = args_dict.get("F_NORM", None)
        if raw_f_norm is None:
            return None
        else:
            try:
                f_norm = float(raw_f_norm)
            except (TypeError, ValueError):
                raise ValueError(
                    f"F_NORM for survey {survey} must be a positive float; got {raw_f_norm!r}."
                )
            if f_norm <= 0:
                raise ValueError(
                    f"F_NORM for survey {survey} must be a positive float greater than zero; got {f_norm!r}."
                )

        return f_norm

    def _get_z_bins(self, args_dict, survey):
        zbins = np.arange(0.0, 1.4, 0.1)
        if "Z_BINS" in args_dict:
            if isinstance(args_dict["Z_BINS"], list):
                zbins = np.array(args_dict["Z_BINS"])
            elif isinstance(args_dict["Z_BINS"], int):
                if "MIN_Z" not in args_dict or "MAX_Z" not in args_dict:
                    logging.warning("When specifying Z_BINS as an integer, MIN_Z and MAX_Z must also be specified."
                                    " Defaulting to MIN_Z=0 and MAX_Z=1.4")
                min_z = args_dict.get("MIN_Z", 0)
                max_z = args_dict.get("MAX_Z", 1.4)
                zbins = np.linspace(min_z, max_z, args_dict["Z_BINS"] + 1)
            logging.debug(f"Using z_bin edges for {survey}: {zbins}")

        else:
            logging.warning(f"No Z_BINS specified in FIT_OPTIONS. Using default z_bins for {survey}:")

        return zbins


    def parse_survey_fit_options(self, args_dict, survey):
        """ Parse survey-specific fit options from the config file.

        Inputs
        ------
        args_dict : dict
            Dictionary of fit options for the survey, loaded from the config file.

        survey : str
            Name of the survey.
        """

        self.fit_args_dict["area_frac"][survey] = self._get_area_correction(args_dict, survey)
        self.fit_args_dict["f_norm"][survey] = self._get_f_norm(args_dict, survey)


        self.fit_args_dict["cc_are_sep"][survey] = args_dict.get("CC_ARE_SEPARATE", None)
        logging.debug(f"Setting CC_ARE_SEPARATE for {survey} to {args_dict.get('CC_ARE_SEPARATE', None)}")

        self.fit_args_dict["z_bins"][survey] = self._get_z_bins(args_dict, survey)
        self.fit_args_dict["z_centers"][survey] = (self.fit_args_dict["z_bins"][survey][1:] +
                                                   self.fit_args_dict["z_bins"][survey][:-1]) / 2

        simulated_rate_func = args_dict.get("RATE_FUNC", None)
        if simulated_rate_func is not None:
            self.fit_args_dict["simulated_rate_function"][survey] = simulated_rate_func
            self.fit_args_dict["simulated_rate_function"]["combined"] = simulated_rate_func
            logging.warning("Using specified RATE_FUNC for the surveys to define combined rate func."
                            " This needs to be fixed later.")
        else:
            raise ValueError(f"RATE_FUNC must be specified in FIT_OPTIONS for {survey}.")

        simulated_rate_params = args_dict.get("RATE_PARAMS", None)
        if simulated_rate_params is not None:
            # this is so hacky its not even funny, change this back or use rate_func to do this.
            if "/" not in simulated_rate_params:
                simulated_rate_params = [float(i) for i in simulated_rate_params.split(",")]
            else:
                simulated_rate_params = str(simulated_rate_params)
            self.fit_args_dict["rate_params"][survey] = simulated_rate_params
            self.fit_args_dict["rate_params"]["combined"] = simulated_rate_params
            logging.warning("Using specified RATE_PARAMS for the surveys to define combined rate params."
                            " This needs to be fixed later.")
        else:
            raise ValueError(f"RATE_PARAMS must be specified in FIT_OPTIONS for {survey}.")

    def parse_fitopt_options(self, survey_dict, survey):
        """Parse and validate SYSTEMATIC_FITOPTS and FIDUCIAL_FITOPT from a survey's FIT_OPTIONS.

        Both keys are mandatory.
          FIDUCIAL_FITOPT    : a number or list of numbers (e.g. 0, "0,2", [0, 2]).
          SYSTEMATIC_FITOPTS : ALL  -> every fitopt that exists for all SIM_* and DATA_* files, minus the fiducial(s)
                               NONE -> no systematic fitopts
                               a number or list of numbers (e.g. 1, "1,3", [1, 3]) -> FITOPT001, FITOPT003
                               a list may also hold path-based systematics, from any folder, as mappings
                               giving a path (or list of paths) for every SIM_*/DATA_* key, plus an optional NAME:
                                 SYSTEMATIC_FITOPTS:
                                   - 2
                                   - NAME: SDSSFIT2_F001
                                     SIM_ALL: /path/to/MERGE_SDSSFIT2_SIM/.../FITOPT001.FITRES.gz
                                     DATA_ALL: /path/to/MERGE_SDSSFIT2_DATA/.../FITOPT001.FITRES.gz
                               Without NAME a path-based systematic is labelled PATH1, PATH2, ...
        Every requested numbered fitopt must exist for every SIM_* and DATA_* file of the survey (whether those
        are SIM_ALL/DATA_ALL or SIM_IA/SIM_CC/DATA_IA/DATA_CC). Numbered fitopts are found by swapping the
        FITOPTnnn token in each configured path; path-based ones use their paths as given.

        Fills fit_args_dict["fiducial_fitopts"][survey], fit_args_dict["systematic_fitopts"][survey] and
        fit_args_dict["fitopt_paths"][survey] = {fitopt: {file_key: [paths]}}, where fitopt is the number, or
        the label of a path-based systematic.
        """
        fit_options = survey_dict.get("FIT_OPTIONS") or {}
        config_name = getattr(self.args, "config", None)
        missing_keys = [k for k in ("SYSTEMATIC_FITOPTS", "FIDUCIAL_FITOPT") if k not in fit_options]
        if missing_keys:
            raise ValueError(
                f"{' and '.join(missing_keys)} must be specified in FIT_OPTIONS for {survey} in config file "
                f"{config_name}. Use e.g. SYSTEMATIC_FITOPTS: NONE and FIDUCIAL_FITOPT: 0."
            )

        fiducials = _parse_fitopt_list(fit_options["FIDUCIAL_FITOPT"], "FIDUCIAL_FITOPT", survey)
        # With no FITOPT systematics, no path is ever rebuilt from a FITOPT number, so the SIM/DATA paths are used
        # exactly as written and need not share the fiducial's number (e.g. sim and data from different Pippin runs).
        raw_sys_option = fit_options["SYSTEMATIC_FITOPTS"]
        no_fitopt_systematics = isinstance(raw_sys_option, str) and raw_sys_option.strip().upper() == "NONE"

        # Gather the SIM_* and DATA_* paths (DUMP files have no fitopts).
        file_keys = [key for key in survey_dict
                     if key != "FIT_OPTIONS" and ("SIM" in key or "DATA" in key)]
        if not any("SIM" in k for k in file_keys) or not any("DATA" in k for k in file_keys):
            raise ValueError(
                f"Survey {survey} in config file {config_name} needs at least one SIM_* and one DATA_* entry "
                f"to check fitopts against; found {file_keys}."
            )

        file_paths = {}
        for key in file_keys:
            entry = survey_dict[key]
            if not isinstance(entry, dict) or entry.get("PATH") is None:
                logging.warning(f"{survey} {key} has no PATH (DIR-based input?); skipping its fitopt check.")
                raw_sys = fit_options["SYSTEMATIC_FITOPTS"]
                if isinstance(raw_sys, str) and raw_sys.strip().upper() == "NONE":
                    continue
                else:
                    raise ValueError(f"{survey} {key} has no PATH (DIR-based input?) but SYSTEMATIC_FITOPTS is not NONE; "
                                     "cannot check fitopts.")
            paths = entry["PATH"]
            file_paths[key] = [str(p) for p in (paths if isinstance(paths, list) else [paths])]
            named = sorted({int(m.group(1)) for p in file_paths[key]
                            for m in [_FITOPT_TOKEN.search(os.path.basename(p))] if m})
            mismatched = sorted(set(named) - set(fiducials))
            if mismatched and no_fitopt_systematics:
                logging.info(f"{survey} {key} PATH names FITOPT(s) {[f'FITOPT{n:03d}' for n in mismatched]}, not "
                             f"FIDUCIAL_FITOPT {fiducials}; using the paths as written since SYSTEMATIC_FITOPTS "
                             "is NONE.")
            elif mismatched:
                raise ValueError(
                    f"{survey} {key} PATH names FITOPT(s) {[f'FITOPT{n:03d}' for n in mismatched]} but "
                    f"FIDUCIAL_FITOPT is {fiducials} in config file {config_name}. The SIM/DATA paths must point "
                    "at the fiducial FITOPT files; fix either the paths or FIDUCIAL_FITOPT."
                )

        # Systematics
        raw_sys = fit_options["SYSTEMATIC_FITOPTS"]
        path_entries = []
        if isinstance(raw_sys, str) and raw_sys.strip().upper() == "NONE":
            systematics = []
        elif isinstance(raw_sys, str) and raw_sys.strip().upper() == "ALL":
            per_file = [_available_fitopts(p) for paths in file_paths.values() for p in paths
                        if _fitopt_path(p, 0) is not None]
            if per_file:
                common = set.intersection(*per_file)
                partial = sorted(set.union(*per_file) - common)
                if partial:
                    logging.warning(f"SYSTEMATIC_FITOPTS: ALL for {survey}: fitopts {partial} do not exist for "
                                    "every SIM/DATA file and are skipped.")
            else:
                common = set()
            systematics = sorted(common - set(fiducials))
        else:
            systematics, path_entries = _split_systematic_fitopts(raw_sys, survey)
            overlap = sorted(set(systematics) & set(fiducials))
            if overlap:
                raise ValueError(f"Fitopt(s) {overlap} for survey {survey} are listed as both FIDUCIAL_FITOPT "
                                 "and SYSTEMATIC_FITOPTS.")

        # Check that every requested fitopt exists for every SIM/DATA file.
        fitopt_paths = {}
        problems = []

        # Path-based systematics: paths given directly for each SIM/DATA key.
        path_labels = []
        for i, entry in enumerate(path_entries, start=1):
            entry = dict(entry)
            label = str(entry.pop("NAME", f"PATH{i}")).strip()
            if label == "" or label in path_labels:
                raise ValueError(f"Path-based SYSTEMATIC_FITOPTS for survey {survey} need distinct, non-empty "
                                 f"NAMEs; got {label!r} more than once or empty.")
            missing = sorted(set(file_paths) - set(entry))
            unknown = sorted(set(entry) - set(file_paths))
            if missing or unknown:
                raise ValueError(
                    f"Path-based systematic {label} for survey {survey} must give a path for exactly the SIM/DATA "
                    f"entries {sorted(file_paths)} (plus an optional NAME); missing {missing}, unexpected {unknown}."
                )
            fitopt_paths[label] = {}
            for key, paths in entry.items():
                paths = [str(p) for p in (paths if isinstance(paths, list) else [paths])]
                if len(paths) == 0:
                    problems.append(f"{label} {key}: no path given")
                for path in paths:
                    if not _fitopt_file_exists(path):
                        problems.append(f"{label} {key}: {path}")
                fitopt_paths[label][key] = paths
            path_labels.append(label)

        # Numbered fitopts: swap the FITOPTnnn token in each configured path.
        for fitopt in fiducials + systematics:
            fitopt_paths[fitopt] = {}
            for key, paths in file_paths.items():
                resolved = []
                for path in paths:
                    new_path = path if no_fitopt_systematics else _fitopt_path(path, fitopt)
                    if new_path is None:
                        if fitopt in fiducials:
                            logging.warning(f"{survey} {key} path {path} has no FITOPTnnn in its name; using it "
                                            f"as is for fiducial fitopt {fitopt}.")
                            new_path = path
                        else:
                            problems.append(f"{_fitopt_label(fitopt)} {key}: path has no FITOPTnnn token to swap: "
                                            f"{path}")
                            continue
                    if not _fitopt_file_exists(new_path):
                        problems.append(f"{_fitopt_label(fitopt)} {key}: {new_path}")
                    resolved.append(new_path)
                fitopt_paths[fitopt][key] = resolved
        if problems:
            raise FileNotFoundError(
                f"Missing files for requested fitopts of survey {survey} (config {config_name}):\n  "
                + "\n  ".join(problems)
            )

        systematics = systematics + path_labels
        logging.info(f"{survey}: fiducial fitopt(s) {fiducials}, systematic fitopt(s) {systematics}")
        self.fit_args_dict["fiducial_fitopts"][survey] = fiducials
        self.fit_args_dict["systematic_fitopts"][survey] = systematics
        self.fit_args_dict["fitopt_paths"][survey] = fitopt_paths
        return fiducials, systematics

    def unpack_dataframes(self):
        """Load dataframes pointed to in the config file into SN_dataset objects. This includes DUMP, SIM,
        and DATA files, splitting and combining them based on IA vs CC as necessary.
        """

        files_input = self.config
        surveys = list(files_input.keys())
        if "FIT_OPTIONS" in surveys:
            surveys.remove("FIT_OPTIONS")
        datasets = {}
        # Unpack dataframes into SN_dataset objects
        for survey in surveys:
            survey_dict = files_input[survey]
            fit_args_dict = survey_dict.get("FIT_OPTIONS", {})
            self.parse_survey_fit_options(fit_args_dict, survey)
            self.parse_fitopt_options(survey_dict, survey)
            datasets.update(self._load_survey_datasets(survey, survey_dict))

        self.datasets = datasets
        self.surveys = surveys

        for survey in surveys:
            if self.fit_args_dict["f_norm"][survey] is None:
                f_norm_guess = self.calculate_f_norm(survey, index=1)
                logging.debug(f"The f_norm is probably close to this number {f_norm_guess}, "
                "which is just the sum of the DATA_* counts divided by the sum of the SIM_* counts "
                "for the first dataset. Your f_norm is probably then nearest rational fraction to this number.")
                raise ValueError(f"F_NORM must be specified in FIT_OPTIONS for {survey} in config file {self.args.config}.")

        return datasets, surveys

    def _load_survey_datasets(self, survey, survey_dict, dump_datasets=None, record=True):
        """Load one survey's DUMP, SIM and DATA files into SN_dataset objects, combining or splitting IA and CC
        as needed.

        Inputs
        ------
        survey : str
            Name of the survey.
        survey_dict : dict
            The survey's section of the config.
        dump_datasets : dict or None
            If given, the survey's DUMP_* datasets are shallow-copied from this dict instead of being loaded
            (used for fitopts, which share the DUMP files). apply_cut rebinds .df, so the originals stay untouched.
        record : bool
            If True, record n_datasets in fit_args_dict (the main analysis). False for fitopt loads.

        Returns
        -------
        datasets : dict
            {f"{survey}_{key}": SN_dataset}
        """
        datasets = {}
        n_datasets = None
        if dump_datasets is not None:
            for key, dataset in dump_datasets.items():
                if key.startswith(f"{survey}_DUMP_"):
                    datasets[key] = copy.copy(dataset)

        for file in list(survey_dict.keys()):
            if "DUMP" not in file and "SIM" not in file and "DATA" not in file:
                continue  # Skip non-data files
            if "DUMP" in file and dump_datasets is not None:
                continue  # Already copied above

            sntype = "IA" if "IA" in file else "CC"

            # Either use the paths provided or glob the directory provided
            if survey_dict[file].get("PATH") is not None:
                paths = survey_dict[file]["PATH"]
                paths = [paths] if not isinstance(paths, list) else paths  # Make it a list for later
                paths = glob.glob(paths[0]) if len(paths) == 1 else paths  # Check to see if they meant to glob
                if len(paths) == 0:
                    raise FileNotFoundError(f"No files found for {survey} {file} with path {survey_dict[file]['PATH']} in config file {self.args.config}.")
            elif survey_dict[file].get("DIR") is not None:
                paths = []
                for dir in survey_dict[file]["DIR"]:
                    paths.extend(glob.glob(dir + "/**/*.gz"))
                    paths.extend(glob.glob(dir + "*.gz"))  # This extension can't be hardcoded
                logging.info(f"Found {len(paths)} files in {survey_dict[file]['DIR']}")

            logging.debug(f"Paths for {survey} {file}: {paths}")

            if "DATA" in file:
                for i, path in enumerate(paths):
                    datasets[survey+"_"+file+"_"+str(i+1)] = SN_dataset(path,
                                                                        sntype, data_name=survey+"_"+file,
                                                                        survey_dict=survey_dict)
                n_datasets = len(paths)
                if record:
                    self.fit_args_dict["n_datasets"][survey] = n_datasets
                    all_n_datasets = []
                    for k in self.fit_args_dict["n_datasets"].keys():
                        if "combined" in k:
                            continue
                        else:
                            all_n_datasets.append(self.fit_args_dict["n_datasets"][k])
                    num_combined_datasets = min(all_n_datasets) if len(all_n_datasets) > 0 else 1

                    self.fit_args_dict["n_datasets"]["combined"] = num_combined_datasets  # This needs to be fixed later TODO
                logging.info(f"Found {n_datasets} data sets for {survey}")

            else:
                datasets[survey+"_"+file] = SN_dataset(paths, sntype, data_name=survey+"_"+file,
                                                       survey_dict=survey_dict)
                logging.debug(f"scone col for {survey}_{file}: {getattr(datasets[survey+'_'+file], 'scone_col', None)}")

        if self.fit_args_dict["cc_are_sep"].get(survey) is None:
            self.fit_args_dict["cc_are_sep"][survey] = True
            logging.warning("CC_ARE_SEPARATE not specified in config file for "f"{survey}. Defaulting to True.")
        # Combine IA and CC files if they are separate

        if self.fit_args_dict["cc_are_sep"][survey]:

            if not self.args.cheat_cc and datasets.get(f"{survey}_DUMP_CC") is not None:

                logging.info("Combining IA and CC dump and sim files..")
                if dump_datasets is None:
                    datasets[f"{survey}_DUMP_ALL"] = datasets[f"{survey}_DUMP_IA"].combine_with(
                        datasets[f"{survey}_DUMP_CC"], "all", data_name=survey+"_DUMP_ALL")
                datasets[f"{survey}_SIM_ALL"] = datasets[f"{survey}_SIM_IA"].combine_with(
                    datasets[f"{survey}_SIM_CC"], "all", data_name=survey+"_SIM_ALL")
                # Data files may be combined even if sim and dump are not
                if datasets.get(f"{survey}_DATA_CC_1") is not None:
                    for i in range(n_datasets):
                        datasets[f"{survey}_DATA_ALL_{i+1}"] = datasets[f"{survey}_DATA_IA_"+str(i+1)].combine_with(
                            datasets[f"{survey}_DATA_CC_"+str(i+1)], "all", data_name=survey+f"_DATA_ALL_{i+1}")
            else:
                if self.args.cheat_cc:
                    logging.info("Skipping combining IA and CC files because --cheat_cc was set.")
                elif datasets.get(f"{survey}_DUMP_CC") is None:
                    logging.warning(f"Couldn't find {survey}_DUMP_CC to combine with IA file.")

        # Otherwise, if they aren't seperate, we need to split DUMP and SIM into IA and CC
        else:
            # Validate that combined DUMP and SIM datasets exist when corecollapse_are_separate is False
            try:
                dump_all_dataset = datasets[f"{survey}_DUMP_ALL"]
                sim_all_dataset = datasets[f"{survey}_SIM_ALL"]
            except KeyError as exc:
                raise KeyError(
                    f"Couldn't find {survey}_DUMP_ALL or {survey}_SIM_ALL in datasets. "
                    "If your DUMP and SIM files are already separate for IA and CC, "
                    "set corecollapse_are_separate to True in the config."
                ) from exc
            # Validate that required config keys are present to split combined samples into IA and CC
            try:
                dump_sn_col = survey_dict["DUMP_ALL"]["SNTYPECOL"]
                dump_ia_vals = survey_dict["DUMP_ALL"]["IA_VALS"]
                sim_sn_col = survey_dict["SIM_ALL"]["SNTYPECOL"]
                sim_ia_vals = survey_dict["SIM_ALL"]["IA_VALS"]
            except KeyError as exc:
                raise KeyError(
                    f"Missing configuration for survey '{survey}' when corecollapse_are_separate is False. "
                    "Expected keys in the survey's config section: "
                    "'DUMP_ALL.SNTYPECOL', 'DUMP_ALL.IA_VALS', "
                    "'SIM_ALL.SNTYPECOL', and 'SIM_ALL.IA_VALS'. "
                    "These are needed to separate DUMP and SIM into IA and CC."
                ) from exc
            if dump_datasets is None:
                datasets[f"{survey}_DUMP_IA"], datasets[f"{survey}_DUMP_CC"] = dump_all_dataset.split_into_IA_and_CC(
                    dump_sn_col, dump_ia_vals)
            datasets[f"{survey}_SIM_IA"], datasets[f"{survey}_SIM_CC"] = sim_all_dataset.split_into_IA_and_CC(
                sim_sn_col, sim_ia_vals)

        if self.args.cheat_cc and datasets.get(f"{survey}_DATA_IA_1") is None:
            data_sn_col = survey_dict["DATA_ALL"]["SNTYPECOL"]
            ia_vals_data = survey_dict["DATA_ALL"]["IA_VALS"]
            for i in range(n_datasets):
                logging.debug("Splitting DATA into IA and CC using cheat mode...")
                datasets[f"{survey}_DATA_IA_"+str(i+1)], _ =\
                    datasets[f"{survey}_DATA_ALL_"+str(i+1)].split_into_IA_and_CC(
                        data_sn_col, ia_vals_data)

        return datasets

    def get_counts(self, survey):
        """Get counts of generated and initialize bins for a given survey.
        Inputs
        ------
        survey : str
            Name of the survey.
        """
        z_bins = self.fit_args_dict["z_bins"][survey]
        self.fit_args_dict["N_gen"][survey] = self.datasets[f"{survey}_DUMP_IA"].z_counts(z_bins)
        self.results[survey] = []

        self.final_counts[survey] = {}
        self.final_counts["combined"] = {}


    def calculate_transfer_matrix(self, survey, datasets=None, store=True):
        """Calculate the transfer matrix, epsilon_ij, for a given survey.
        Inputs
        ------
        survey : str
            Name of the survey.
        datasets : dict, optional
            Datasets to use. Defaults to self.datasets.
        store : bool
            If False, just return eff_ij without saving it to fit_args_dict or plotting. Used by
            calculate_cut_systematics."""
        datasets = self.datasets if datasets is None else datasets
        dump = datasets[f"{survey}_DUMP_IA"]
        sim = datasets[f"{survey}_SIM_IA"]
        z_bins = self.fit_args_dict["z_bins"][survey]

        logging.info(f"Using true col: {sim.true_z_col} and recovered col: {sim.z_col}")
        simulated_events = sim.df
        sim_z_col = sim.z_col
        true_z_col = sim.true_z_col

        z_bins = self.fit_args_dict["z_bins"][survey]
        dump_counts = dump.z_counts(z_bins)

        z_bins_expanded = np.concatenate(([-np.inf], z_bins, [np.inf]))

        num, _, _ = np.histogram2d(simulated_events[true_z_col], simulated_events[sim_z_col],
                                   bins=[z_bins_expanded, z_bins])

        if np.any(dump_counts == 0):
            logging.warning("Some redshift bins have zero simulated events! This may cause issues.")
            bad_bins = np.where(dump_counts == 0)[0]
            upper_bad_bins = bad_bins + 1
            unique_bad_bins = np.sort(np.unique(np.concatenate((bad_bins, upper_bad_bins))))
            logging.warning("Specifically, these are the bin edges of the zero count bins:", z_bins[unique_bad_bins])

        eff_ij = num/dump_counts

        area_frac = self.fit_args_dict["area_frac"][survey]
        logging.debug(f"Applying area fraction correction for {survey}: {area_frac}")
        eff_ij *= self.fit_args_dict["area_frac"][survey] # Account for pixel-level losses not included in the
        # simulation: masked pixels, dead CCDs, overlap, etc.

        if not store:
            return eff_ij

        self.fit_args_dict["eff_ij"][survey] = eff_ij

        if getattr(self.args, "plot", False):
            LaurenNicePlots()
            plt.clf()
            plt.figure(figsize=(7, 6), dpi = 200)
            plt.imshow(eff_ij[1:-1, :].T, origin="lower", aspect="auto",
                       extent=[z_bins[0], z_bins[-1], z_bins[0], z_bins[-1]],
                       vmin=0, vmax=np.max(eff_ij)
                       )
            plt.colorbar(label=r"Efficiency (n$_{\mathrm{obs}}$ / n$_{\mathrm{sim}}$)")
            plt.title(f"Efficiency Matrix for {survey}")
            plt.ylabel("Recovered Redshift")
            plt.xlabel("True Redshift")
            path = f"plots/efficiency_matrix_{survey}.png"
            logging.debug(f"Saving efficiency matrix plot to {path}")
            plt.savefig(path)

        return eff_ij

    def _null_counts(self, survey, N_gen):
        """Null-hypothesis counts per (true z, observed z) for one survey, given the generated DUMP counts N_gen."""
        z_bins = self.fit_args_dict["z_bins"][survey]
        z_centers = z_bins[:-1]/2 + z_bins[1:]/2
        true_rate_function = func_name_dictionary.get(self.fit_args_dict["simulated_rate_function"][survey])
        logging.debug(f"Using true rate function: {true_rate_function}")
        logging.debug(f"With params: {self.fit_args_dict['rate_params'][survey]}")
        return calculate_null_counts(list(z_bins), np.array(z_centers), N_gen, cosmo=cosmo,
                                     true_rate_function=true_rate_function,
                                     rate_params=self.fit_args_dict["rate_params"][survey])

    def fit_rate(self, survey, index, do_just_one=False, PROB_THRESH=0.5):
        """Actually fit the rate parameters for a given survey.
        Inputs
        ------
        survey : str or list
            Name of the survey, or list of surveys to fit together.
        """
        if not isinstance(survey, list):
            survey = [survey]

        logging.info(f"Fitting survey(s): {survey} ###########################")
        z_centers = []
        z_bins_list = []
        f_norms = []
        for s in survey:
            z_bins = self.fit_args_dict["z_bins"][s]
            z_bins_list.extend(z_bins)
            z_centers.extend(z_bins[:-1]/2 + z_bins[1:]/2)

        z_centers = np.array(z_centers)
        # This needs to be done survey by survey because f_norm is per survey
        if len(survey) == 1:
            n_data = np.concatenate([self.fit_args_dict["n_data"][s][index] for s in survey])
            f_norm = self.fit_args_dict["f_norm"][s]
            logging.debug(f"Using f_norm {f_norm} for survey {s}")
            f_norms.extend(np.repeat(f_norm, len(z_bins)-1))
        else:
            n_data = np.array([])
            for s in survey:
                survey_index = self.fit_args_dict[f"{s}_combined_indices"][index-1]
                n_data = np.concatenate([n_data, self.fit_args_dict["n_data"][s][survey_index]])
                f_norm = self.fit_args_dict["f_norm"][s]
                f_norms.extend(np.repeat(f_norm, len(self.fit_args_dict["z_bins"][s])-1))

        f_norms = np.array(f_norms)
        N_gen = np.concatenate([self.fit_args_dict["N_gen"][s] for s in survey])
        eff_ij_list = [self.fit_args_dict["eff_ij"][s] for s in survey]
        eff_ij = block_diag(eff_ij_list).toarray()
        cov_sys_list = [self.fit_args_dict["cov_sys"][s] for s in survey]
        for i, c in enumerate(cov_sys_list):
            s = survey[i]
            size = len(self.fit_args_dict["z_centers"][s])
            if c is None:
                cov_sys_list[i] = np.zeros((size, size))
        cov_sys = block_diag(cov_sys_list).toarray()

        if len(survey) == 1:
            survey = survey[0]
            null_counts = self._null_counts(survey, N_gen)
        else:
            null_counts = np.concatenate([self.fit_args_dict["null_counts"][s] for s in survey])
            survey = "combined"
        self.fit_args_dict["null_counts"][survey] = null_counts

        # Note this only allows for individual surveys or all, no subsets. Fix this later.
        if survey == "combined":
            self.fit_args_dict["f_norm"][survey] = f_norms
            self.fit_args_dict["z_bins"][survey] = z_bins_list
            self.fit_args_dict["n_data"][survey] = n_data
            self.fit_args_dict["N_gen"][survey] = N_gen
            self.fit_args_dict["eff_ij"][survey] = eff_ij
            self.fit_args_dict["cov_sys"][survey] = cov_sys
            self.fit_args_dict["z_centers"][survey] = z_centers
            self.final_counts[survey] = {}
            self.results[survey] = [] if self.results.get(survey) is None else self.results[survey]

        logging.warning("This doesn't work for multiple surveys yet!")
        binned_rate = n_data / (np.sum(null_counts * eff_ij * f_norms, axis=0))


        # fJ_0 = self.rate_function(z_centers, self.x0)
        # Ei = np.sum(null_counts * eff_ij * f_norm * fJ_0, axis=0)
        # var_Ei = np.abs(Ei)
        # var_Si = np.sum(null_counts * eff_ij * f_norm**2 * fJ_0**2, axis=0)

        # cov_stat = np.diag(var_Ei + var_Si)

        # cov = cov_stat + cov_sys

        # cov_mat_in_rate = cov / (np.sum(null_counts * eff_ij * f_norms, axis=0)[:, None] *
        #      np.sum(null_counts * eff_ij * f_norms, axis=0)[None, :])
        # np.save(f"plots/cov_mat_in_rate_{survey}.npy", cov_mat_in_rate)

        np.save(f"plots/binned_rate_{survey}.npy", binned_rate)
        if "non_parametric" in self.rate_function_name:
            self.x0 = binned_rate + 1e-5

        fJ_0 = self.rate_function(z_centers, self.x0)

        x0_counts = np.sum(null_counts * eff_ij * f_norms * fJ_0, axis=0)


        # This is only an approximation of the error, this needs to be rethought
        self.final_counts[survey]["binned_rate_84"] = (n_data + np.sqrt(n_data)) / \
         (np.sum(null_counts * eff_ij * f_norms, axis=0))
        self.final_counts[survey]["binned_rate_16"] = (n_data - np.sqrt(n_data)) / \
        (np.sum(null_counts * eff_ij * f_norms, axis=0))
        # Per-bin systematic error on the binned rate: cov_sys is in data-count space, so divide by the same
        # denominator as binned_rate. Zero when no systematics are included.
        with np.errstate(divide="ignore", invalid="ignore"):
            self.final_counts[survey]["binned_rate_sys_err"] = np.nan_to_num(
                np.sqrt(np.clip(np.diag(cov_sys), 0, None)) / np.sum(null_counts * eff_ij * f_norms, axis=0),
                nan=0.0, posinf=0.0, neginf=0.0)

        np.save(f"plots/binned_rate_{survey}.npy", binned_rate)
        np.save(f"plots/z_bin_edges_{survey}.npy", z_bins_list)
        logging.debug(f"Total counts in dataset {survey}: {np.sum(n_data)}")

        if "binned" in self.rate_function_name or "non_parametric" in self.rate_function_name:
            if "binned_dtd" in self.rate_function_name:
                self.x0 = calculate_DTD_x0_vals(self.fit_args_dict["z_bins"][survey],
                                                getattr(self, "current_csfr", None),
                                                self.dtd_bins, binned_rate)
            scales = self.x0
            bounds = [(1e-12, None) for _ in self.x0]
            self.x0 += 1e-7
            logging.debug(f"Using bounds: {bounds}")

        elif self.rate_function_name == "power_law":
            scales = np.array([1e-5, 1])
            bounds = None
        elif self.rate_function_name == "power_law_dtd":
            scales = np.array([1, 1e-14])
            bounds = None
        elif self.rate_function_name == "AplusB_dtd":
            scales = np.array([1e-14, 1e-3])
            bounds = None
        elif "prompt_fraction" in self.rate_function_name:
            scales = np.array([1e-4, 0.5])
            bounds = None
        else:
            logging.debug("No information about relative parameter scales, using 1 for all parameters. "
            "This may cause issues with convergence or covariance calculation.")
            scales = np.ones_like(self.x0)
            bounds = None

        def scaled_chi2(params, *args):
            return chi2(params * scales, *args)


        def _irls_minimize(cov_sys_arg, max_iter=20, rtol=1e-4):
            """Minimize chi2 with the stat variance frozen at x_ref, then set x_ref to the new best fit and
            repeat until it stops moving: iteratively reweighted least squares, which converges to the Poisson
            maximum-likelihood fit. Returns the last minimize result (scaled space) and the converged x_ref."""
            x_ref = np.array(self.x0, dtype=float)
            for it in range(max_iter):
                res = minimize(
                    scaled_chi2,
                    x0=x_ref / scales,
                    args=(null_counts, f_norms, z_centers, eff_ij,
                          n_data, self.rate_function, self.x0, cov_sys_arg, x_ref),
                    method=None,
                    bounds=bounds,
                )
                x_new = res.x * scales
                converged = np.allclose(x_new / scales, x_ref / scales, rtol=rtol, atol=rtol)
                x_ref = x_new
                if converged:
                    logging.debug(f"IRLS converged after {it + 1} iterations: {x_ref}")
                    break
            else:
                logging.warning(f"IRLS did not converge in {max_iter} iterations for survey {survey}; "
                                f"last x_ref = {x_ref}")
            return res, x_ref

        result, x_ref = _irls_minimize(cov_sys)
        fit_params = result.x * scales
        logging.debug(f"Minimize Result: {fit_params}")


        # This calculation of cov matrix is only valid if minimizing chi2. The weights stay frozen at the
        # converged x_ref, so this is the Poisson Fisher information.
        H = _numerical_hessian(scaled_chi2, result.x, args=(null_counts, f_norms, z_centers, eff_ij,
                               n_data, self.rate_function, self.x0, cov_sys, x_ref))
        cov_x = 2 * np.linalg.inv(H) * scales[:, np.newaxis] * scales[np.newaxis, :]
        logging.debug(f"Standard errors: {np.sqrt(np.diag(cov_x))}")
        chi_squared = result.fun
        logging.debug(f"chi_squared minimize: {chi_squared}")


        # Redo the above without the cov_sys to determine the systematic_error
        no_sys_result, no_sys_x_ref = _irls_minimize(None)
        no_sys_fit_params = no_sys_result.x * scales
        logging.debug(f"Minimize Result without sys cov: {no_sys_fit_params}")
        H_no_sys = _numerical_hessian(scaled_chi2, no_sys_result.x, args=(null_counts, f_norms, z_centers, eff_ij,
                                      n_data, self.rate_function, self.x0, None, no_sys_x_ref))
        no_sys_cov_x = 2 * np.linalg.inv(H_no_sys) * scales[:, np.newaxis] * scales[np.newaxis, :]
        logging.debug(f"Standard errors without sys cov: {np.sqrt(np.diag(no_sys_cov_x))}")
        no_sys_chi_squared = no_sys_result.fun
        logging.debug(f"chi_squared minimize without sys cov: {no_sys_chi_squared}")

        total_err = np.sqrt(np.diag(cov_x))
        stat_err = np.sqrt(np.diag(no_sys_cov_x))
        sys_err_var = total_err**2 - stat_err**2
        if np.any(sys_err_var < 0):
            logging.debug(
                "Clipping negative systematic error variances to 0 for survey %s: %s",
                survey,
                sys_err_var[sys_err_var < 0],
            )
        sys_err = np.sqrt(np.clip(sys_err_var, 0.0, None))
        logging.debug(f"######## Results for survey {survey} ##########")
        for i, param_name in enumerate(default_parameter_name_dictionary.get(self.rate_function_name, [f"param_{j}" for j in range(len(fit_params))])):
            logging.debug(f"{param_name}: {fit_params[i]:.3e} +/- {stat_err[i]:.3e} (stat) +/- {sys_err[i]:.3e} (sys)")
        logging.debug("################################################")

        marginalization_calculation = self.args.marginalize
        logger.debug(f"Marginalization calculation: {marginalization_calculation}")

        if marginalization_calculation:

            if len(fit_params) != 2:
                raise ValueError("Marginalization calculation is only implemented for 2D parameter spaces.")

            from asymmetric_errs import grid_marginalized_errors

            # THIS CAN'T BE HARDCODED
            #grid1 = np.linspace(0e-5, 4e-5, 151)
            #grid2 = np.linspace(0.0, 4, 151)

            #grid1 = np.linspace(1.2e-5, 3.4e-5, 100)
            #grid2 = np.linspace(1, 2.5, 100)

            grid = [np.linspace(fit_params[i] - 3 * np.sqrt(cov_x[i, i]), fit_params[i] + 3 * np.sqrt(cov_x[i, i]), 151) for i in range(len(fit_params))]

            #grid = [grid1, grid2]  # x is the parameter of interest, y is a nuisance parameter


            grid_result = grid_marginalized_errors(chi2, grid, chi2_kwargs = {"null_counts": null_counts, "f_norm": f_norms,
                                                                "z_centers": z_centers, "eff_ij": eff_ij,
                                                                "n_data": n_data, "rate_function": self.rate_function,
                                                                "cov_sys": cov_sys, "x0": self.x0,
                                                                "x_ref": x_ref})

            high_uncs = []
            low_uncs = []


            for k in range(len(fit_params)):
                # Check if this should actually be the chi2 min result
                high_uncs.append(grid_result[k]["upper_bound"] - fit_params[k])
                low_uncs.append(fit_params[k] - grid_result[k]["lower_bound"])

            chi2_grid = grid_result["chi2_grid"]
            grid_result = grid_result[0]

            print(f"Grid result keys: {grid_result.keys()}")

            # # Plot the 2D chi2 surface and the marginalized PDF for x, just to visualize it.
            # import matplotlib.pyplot as plt
            # plt.figure(figsize=(12, 5))
            # plt.subplot(1, 2, 1)
            # plt.contourf(*np.meshgrid(*grid, indexing="ij"), np.exp(-0.5 * chi2_grid), levels=50)
            # plt.colorbar(label="Likelihood")
            # plt.xlabel("x (parameter of interest)")
            # plt.ylabel("y (nuisance parameter)")
            # plt.title("2D likelihood surface")

            # plt.subplot(1, 2, 2)
            # plt.plot(grid_result["grid"], grid_result["pdf"], label="Marginalized PDF for x")
            # plt.axvline(grid_result["mode"], color="C1", linestyle="--", label="Mode")
            # plt.axvline(grid_result["lower_bound"], color="C2", linestyle=":", label="1-sigma bounds")
            # plt.axvline(grid_result["upper_bound"], color="C2", linestyle=":")
            # plt.xlabel("x (parameter of interest)")
            # plt.ylabel("Probability density")
            # plt.title("Marginalized PDF for x")
            # plt.legend()
            # plt.tight_layout()
            # plt.savefig("asymmetric_errors_demo_recent.png", dpi=150)
            # plt.close()
        fJ = self.rate_function(z_centers, fit_params)
        Ei = np.sum(null_counts * eff_ij * f_norms * fJ, axis=0)



        # Estimate errors on Ei

        logging.debug(f"Estimating errors on Ei...")
        n_draws = 100
        samples = np.random.multivariate_normal(fit_params, cov_x, n_draws)
        fJ_draws = np.array([self.rate_function(z_centers, sample) for sample in samples]).T
        null_counts_draws = null_counts[:, np.newaxis]  # for broadcasting
        eff_ij_draws = np.repeat(eff_ij[:, :, np.newaxis], n_draws, axis=2)
        f_norms_draws = np.atleast_1d(f_norms)
        f_norms_draws = f_norms_draws[:, np.newaxis]  # for broadcasting

        Ei_draws = np.sum(null_counts_draws * eff_ij_draws * f_norms_draws * fJ_draws, axis=0)
        Ei_err = np.std(Ei_draws, axis=1)

        Ei_16, Ei_84 = np.percentile(Ei_draws, [16, 84], axis=1)


#        self.final_counts[survey]["binned_rate_84"] = Ei_84  # Come back and fix this! !!!!! XXX !!! XXX
#        self.final_counts[survey]["binned_rate_16"] = Ei_16 # This should work

        #binned_rate_84 = Ei_84 / (np.sum(null_counts * eff_ij * f_norms, axis=0))
        #binned_rate_16 = Ei_16 / (np.sum(null_counts * eff_ij * f_norms, axis=0))
        binned_rate_84 = (n_data + np.sqrt(n_data)) / \
         (np.sum(null_counts * eff_ij * f_norms, axis=0))
        binned_rate_16 = (n_data - np.sqrt(n_data)) / \
        (np.sum(null_counts * eff_ij * f_norms, axis=0))
        np.save(f"plots/binned_rate_84_{survey}.npy", binned_rate_84)
        np.save(f"plots/binned_rate_16_{survey}.npy", binned_rate_16)
        Ei_50 = np.percentile(Ei_draws, 50, axis=1)

        self.final_counts[survey]["predicted_counts"] = Ei
        self.final_counts[survey]["x0_counts"] = x0_counts
        self.final_counts[survey]["binned_rate"] = binned_rate
        self.final_counts[survey]["final_rate"] = fJ
        self.final_counts[survey]["observed_counts"] = n_data
        self.final_counts[survey]["predicted_counts_err"] = Ei_err
        self.final_counts[survey]["predicted_counts_16"] = Ei_16
        self.final_counts[survey]["predicted_counts_84"] = Ei_84

        self.final_counts[survey]["predicted_rate_16"] = Ei_16 / (np.sum(null_counts * eff_ij * f_norms, axis=0))
        self.final_counts[survey]["predicted_rate_84"] = Ei_84 / (np.sum(null_counts * eff_ij * f_norms, axis=0))


        self.n_data = n_data

        self.final_counts[survey]["result"] = fit_params
        self.final_counts[survey]["covariance"] = cov_x
        # Stat-only covariance (fit without cov_sys); used to split stat vs. total error in outputs/plots.
        self.final_counts[survey]["stat_covariance"] = no_sys_cov_x
        if marginalization_calculation:
            self.final_counts[survey]["grid_result"] = grid_result
            self.final_counts[survey]["high_uncs"] = high_uncs
            self.final_counts[survey]["low_uncs"] = low_uncs
        self.final_counts[survey]["chi"] = chi_squared

        if getattr(self, "rates_to_plot", None) is None:
            self.rates_to_plot = {}

        if self.rates_to_plot.get(survey) is None:
            self.rates_to_plot[survey] = []

        z_centers = self.fit_args_dict["z_centers"][survey]
        z_centers_fine = np.linspace(z_centers.min(), z_centers.max(), 100)
        rate_fine = self.rate_function(z_centers_fine, self.final_counts[survey]["result"])

        new_plot = {
            "type": "model",
            "index": index,
            "csfr_name": getattr(self, "current_csfr", None),
            "predicted_rate_16": Ei_16 / (np.sum(null_counts * eff_ij * f_norms, axis=0)),
            "predicted_rate_84": Ei_84 / (np.sum(null_counts * eff_ij * f_norms, axis=0)),
            "z_centers": z_centers,
            "z_centers_fine": z_centers_fine,
            "predicted_rate": rate_fine,
            "chi": chi_squared,
        }
        self.rates_to_plot[survey].append(new_plot)
        if survey != "combined":
            logging.debug(f"Calculating binned redshift errors for dataset {survey}...")
            if self.fit_args_dict.get("z_centers_err", None) is None:
                self.fit_args_dict["z_centers_err"] = {}
            if self.fit_args_dict["z_centers_err"].get(survey, None) is None:
                self.fit_args_dict["z_centers_err"][survey] = ["placeholder"]
            self.fit_args_dict["z_centers_err"][survey].append(
                self.datasets[f"{survey}_DATA_ALL_{index}"].determine_binned_z_error(self.fit_args_dict["z_bins"][survey],
                                                                                    prob_thresh=PROB_THRESH)
            )
        else:
            pass

        return fit_params, chi_squared, Ei, cov_x, Ei_err

    def save_results(self):
        """Save results to output file specified in args."""
        output_df = pd.DataFrame()
        surveys = self.results.keys()
        for survey in surveys:
            results = self.results[survey]
            results = [results] if not isinstance(results, list) else results
            for i, result in enumerate(results):
                output_df = pd.concat([output_df, result], ignore_index=True)

        output_path = self.args.output
        logging.info(f"Saving to {output_path}")
        output_df.to_csv(output_path, index=False)

    def calculate_CC_contamination(self, PROB_THRESH, index, survey, datasets=None, debug=False, method="Lasker"):
        """Calculate CC contamination for a given survey and dataset index.

        Inputs
        ------
        PROB_THRESH : float
           Probability threshold for classification, this should be the probability the SN is believed to be IA.
        index : int
            Dataset index.
        survey : str
            Name of the survey.
        datasets: dict
            Dictionary of datasets. Note, this is stored in this class as self.datasets, but since this function is also
            used for the rescaling contaminant rates systematic, it is passed as an argument here.
        """
        datasets = self.datasets if datasets is None else datasets
        z_bins = self.fit_args_dict["z_bins"][survey]
        cheat = self.args.cheat_cc
        method = "scone_cut"
        if not cheat and datasets.get(f"{survey}_DUMP_CC") is not None:
            if method == "scone_cut":
                logger.debug(f"Total counts without scone cut: {np.sum(datasets[f'{survey}_DATA_ALL_{index}'].z_counts(z_bins))}")
                n_data = datasets[f"{survey}_DATA_ALL_{index}"].z_counts(z_bins, prob_thresh=PROB_THRESH)
                logger.debug(f"Total n_data before bias correction using scone cut: {n_data}")
                bias_correction = datasets[f"{survey}_SIM_ALL"].z_counts(z_bins, prob_thresh=PROB_THRESH) / \
                                    datasets[f"{survey}_SIM_IA"].z_counts(z_bins)
                bias_correction = np.nan_to_num(bias_correction, nan=1.0, posinf=1.0, neginf=1.0)
                n_data /= bias_correction
                logger.debug(f"Total n_data after bias correction using scone cut: {n_data}")
                if debug:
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

        else:
            if cheat:
                logging.warning("SKIPPING CC CONTAMINATION STEP. USING DATA_IA AS DATA_ALL.")
            else:
                logging.warning(f"Could not find {survey}_DUMP_CC to calculate CC contamination."
                                " Skipping CC contamination step.")

            logging.warning("SKIPPING CC CONTAMINATION STEP. USING DATA_IA AS DATA_ALL.")
            if datasets.get(f"{survey}_DATA_IA_{index}") is not None:
                datasets[f"{survey}_DATA_ALL_{index}"] = datasets[f"{survey}_DATA_IA_{index}"]
            else:
                raise notImplementedError("DATA_IA file not found, and cheat_cc is set. Cannot proceed.")
                # If no DATA_IA file exists, filter DATA_ALL for IA SNe only
                # data_sn_col = survey_dict["DATA_ALL"]["SNTYPECOL"]
                # ia_vals_data = survey_dict["DATA_ALL"]["IA_VALS"]
                # datasets[f"{survey}_DATA_ALL_{index}"] = datasets[f"{survey}_DATA_ALL"][np.where(
                #     datasets[f"{survey}_DATA_ALL"].df[data_sn_col].isin(ia_vals_data))]

            n_data = datasets[f"{survey}_DATA_ALL_{index}"].z_counts(z_bins)

        return n_data

    def generate_chi2_map(self, survey, index, n_samples=50, extent=[1.4, 2.0, 2.0e-5, 2.6e-5], csfr = None):
        """Generate an array of chi2 values over a grid of alpha and beta values for a given survey.
        For now, this only works for the power law fit function.
        Inputs
        ------
        survey : str
            Name of the survey.
        """
        fit_args_dict = self.fit_args_dict
        chi2_map = np.empty((n_samples, n_samples))
        z_centers = self.fit_args_dict["z_centers"][survey]

        if len(fit_args_dict["N_gen"][survey]) != len(z_centers):
            num_surveys = len(fit_args_dict["N_gen"][survey]) / len(z_centers)
            if num_surveys % 1 != 0:
                raise ValueError("N_gen length is not a multiple of z_centers length!")
            z_centers = np.tile(z_centers, int(num_surveys))
            logging.debug("updated z_centers for chi2 map:", z_centers)

        param_names = self.param_names
        if param_names is None:
            param_names = ["param_" + str(i) for i in range(len(self.x0))]


        rate_function = self.rate_function if csfr is None else self.rate_functions[csfr]

        # Hold the stat variance at the best fit (as the fit's last IRLS step does), so the map's
        # delta-chi2 contours match the fit's errors.
        # results columns carry the names without LaTeX markup (as summary_plot strips them)
        result_cols = [p.replace("$", "").replace("\\", "") for p in param_names]
        x_ref = tuple(self.results[survey][0][result_cols].values[0])

        for i, a in enumerate(np.linspace(extent[2], extent[3], n_samples)):
            for j, b in enumerate(np.linspace(extent[0], extent[1], n_samples)):

                if survey == "combined":
                    n_data = fit_args_dict["n_data"][survey]
                else:
                    n_data = fit_args_dict["n_data"][survey][index]
                values = (a, b)
                if len(param_names) > 2:
                    values = (a, b) + tuple(self.results[survey][0][param_names[2:]].values[0])  # Keep other params at result value.
                chi2_result = chi2(values, fit_args_dict["null_counts"][survey],
                                   fit_args_dict["f_norm"][survey],
                                   z_centers,
                                   fit_args_dict["eff_ij"][survey],
                                   n_data,
                                   rate_function,
                                   x0=self.x0,
                                   cov_sys=fit_args_dict["cov_sys"][survey],
                                   x_ref=x_ref)
                # Note this is now unsquared
                chi2_map[i][j] = np.sum(chi2_result)
        return chi2_map

    def summary_plot(self, x_zoom=1.0):
        """ Generate a plot of the results, including predicted vs observed counts and chi2 contours.

        x_zoom scales the width of the right-hand panel's x range about its center (e.g. 0.8 = 80% as wide).
        """
        surveys = self.results.keys()
        num_plots = len(surveys) + 1
        sides = int(np.ceil(num_plots/2))
        LaurenNicePlots()

        fig = plt.figure(figsize=(9, 4), dpi=200)
        import matplotlib.gridspec as gridspec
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
                z_centers = np.array(self.fit_args_dict["z_centers"][survey])

                yerr = np.array([self.final_counts[survey]["binned_rate_84"] - self.final_counts[survey]["binned_rate"],
                    self.final_counts[survey]["binned_rate"] - self.final_counts[survey]["binned_rate_16"]])
                index = -1
                xerr = self.fit_args_dict["z_centers_err"][survey][index] # this needs to be fixed for multiple sim datasets

                # Systematic error: grey bar for the total (stat ⊕ sys) behind the colored stat-only bar.
                binned_rate = self.final_counts[survey]["binned_rate"]
                sys_err = self.final_counts[survey].get("binned_rate_sys_err")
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




            if isinstance(self.results[s], list):
                df = self.results[s][0]
            else:
                df = self.results[s]


            if "combined" in surveys:
                extraplot_survey = "combined"
            else:
                extraplot_survey = surveys[-1]

            if survey == extraplot_survey:
                smallest_x = np.inf
                biggest_x = -np.inf
                smallest_y = np.inf
                biggest_y = -np.inf
                things_to_plot = self.rates_to_plot[survey]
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
                    reduced_chi_2 = chi_2 / (len(z_centers) - len(self.final_counts[survey]["result"]))

                    #label += "\n $\\chi^2_{reduced}$ " + f"= {reduced_chi_2:.2f}"

                    color_index = ii + len(surveys) -1
                    curve_color = "k" if len(things_to_plot) == 1 else "C"+str(color_index)
                    if "non_parametric" not in self.rate_function_name:
                        ax1.plot(z_centers_fine, rate_fine, label=label, color = curve_color)
                    else:
                        ax1.plot(z_centers, rate_fine, label=label, color = curve_color)

                    if len(things_to_plot) == 1:
                        label = "1 sigma confidence region"
                        color = "gray"
                    else:
                        label = None
                        color = "C"+str(color_index)

                    ax1.fill_between(z_centers, predicted_rate_16, predicted_rate_84, color=color, alpha=0.5, label=label)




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

                if "non_parametric" not in self.rate_function_name:

                    if "combined" in surveys:
                        non_combined_datasets = [survey for survey in surveys if survey != "combined"]
                        label = "+".join(non_combined_datasets)
                    else:
                        label = survey


                    param_names = self.param_names
                    if param_names is None:
                        param_names = ["param_" + str(i) for i in range(len(self.final_counts[survey]["result"]))]
                    param_names = [p.replace("$", "") for p in param_names]
                    param_names = [p.replace("\\", "") for p in param_names]


                    df_list = self.results[s]

                    if self.multiple_csfrs:
                        csfrs = [d["csfr"].values[0] for d in df_list]
                    else:
                        csfrs = [None]

                    # Literature values drawn on this panel: (x, y, xerr, yerr, color, ms, label).
                    # Defined here, before the chi2 map, so the panel limits can include them.
                    lit_points = []
                    lit_hlines = []  # (y, color, label)
                    lit_vlines = []  # (x, color, label)
                    if self.rate_function_name == "power_law":
                        lit_points = [(1.82, 2e-5, .386, .32 * 1e-5, "red", 10, "Lasker (2020)"),
                                      (1.7, 2.27e-5, 0.21, 0.19e-5, "cyan", 10, "Frohmaier (2019)"),
                                      (2.04, 2.32e-5, 0.9, 0.15e-5, "green", 10, "Dilday (2010)")]
                    if "AplusB" in self.rate_function_name:
                        lit_points = [(9.3e-4, 2.8e-14, 3.1e-4, 1.2e-14, "magenta", 5, "D08)"),
                                      (3.3e-4, 1.9e-14, 0.2e-4, 0.1e-14, "red", 5, "P12"),
                                      (5.4e-4, 1.5e-14, 2e-4, 0.7e-14, "cyan", 5, "K08"),
                                      (3.9e-4, 5.3e-14, 0.7e-4, 1.1e-14, "green", 5, "S06")]
                    if "power_law_dtd" in self.rate_function_name:
                        results_dict = {"G11": (-1.1, 0.1),
                                        "P12": (-0.98, 0.05),
                                        "M12": (-1.12, 0.08),
                                        "W21": (-1.13, 0.05),}
                        lit_hlines = [(beta, "C"+str(i + 3), label + " $\\sigma$ = " + str(unc))
                                      for i, (label, (beta, unc)) in enumerate(results_dict.items())]
                    if "prompt_fraction" in self.rate_function_name:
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
                    fixed_y_top = 7.5e-14 if "AplusB" in self.rate_function_name else None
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
                        chi2_map = self.generate_chi2_map(s, extent=extent_chi, index =1, csfr = c) # this needs to be fixed
                        chi2_map -= np.min(chi2_map)

                        sigma_map = chi2_map

                        # Reload param names with Latex included this time.

                        im = None
                        if not self.multiple_csfrs:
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
                        if self.multiple_csfrs:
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
                            ax2.errorbar(df[param_names[1]], df[param_names[0]],
                                         xerr=df[f"{param_names[1]}_error"], yerr=df[f"{param_names[0]}_error"],
                                         fmt="none", ecolor="white", elinewidth=3, capsize=0, zorder=3,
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
                    linestyle = "--" if "prompt_fraction" in self.rate_function_name else "-"
                    for (y, color, lit_label) in lit_hlines:
                        ax2.axhline(y, color=color, linestyle=linestyle, label=lit_label)
                    for (x, color, lit_label) in lit_vlines:
                        ax2.axvline(x, color=color, linestyle=linestyle, label=lit_label)



                    label_names = default_parameter_name_dictionary.get(self.rate_function_name, None)
                    if label_names is None:
                        label_names = param_names


                    ax2.set_xlabel(label_names[1])
                    ax2.set_ylabel(label_names[0])
                    unit_names = default_parameter_unit_dictionary.get(self.rate_function_name, ["", ""])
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
                            new_map = self.generate_chi2_map(s, extent=list(new_extent), index=1, csfr=art["csfr"])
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

                    # if self.rate_function_name == "power_law_dtd":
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

                    if "AplusB" in self.rate_function_name:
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

                    # if "power_law_dtd" in self.rate_function_name:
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

        fig.savefig("summary_plot.png")

    def calculate_covariance(self, PROB_THRESH=0.5):
        """Calculate systematic covariance matrix for each survey.
        Inputs
        ------
        PROB_THRESH : float
            Probability threshold for classification, this should be the probability the SN is believed to be IA.
            This is used for varying the prob thresh in the covariance calculation.
        """
        for survey in self.surveys:
            do_sys_cov = getattr(self.args, "sys_cov", None)
            do_sys_cov = False if do_sys_cov is None else do_sys_cov
            if do_sys_cov:
                cov_thresh = calculate_covariance_matrix_term(self.calculate_CC_contamination, [0.45, 0.5, 0.55],
                                                              self.fit_args_dict["z_bins"][survey], 1, survey)

                xx = [0.05, 0.16, 0.5, 0.84, 0.95] # 5 values between +/- 2 sigma \
                X = stats.norm(loc=1, scale=0.2)
                vals = X.ppf(xx)


                # grid = np.meshgrid(vals, vals, vals, indexing='ij')

                # Create a copy for each unique type of CC contaminant
                val_list = [vals] * len(self.datasets[f"{survey}_SIM_CC"].df.TYPE.unique())

                grid = np.meshgrid(*val_list, indexing="ij")
                # grid0 = grid[0].flatten()
                # grid1 = grid[1].flatten()
                # grid2 = grid[2].flatten()
                seeds = np.array(np.arange(len(grid[0].flatten())))
                # rescale_vals = np.array([grid0, grid1, grid2, seeds]).T

                rescale_vals = [grid[i].flatten() for i in range(len(grid))]
                rescale_vals.append(seeds)
                rescale_vals = np.array(rescale_vals).T

                cov_rate_norm = calculate_covariance_matrix_term(rescale_CC_for_cov, rescale_vals,
                                                                 self.fit_args_dict["z_bins"][survey], PROB_THRESH,
                                                                 1, survey, self.datasets,
                                                                 self.fit_args_dict["z_bins"][survey], False)
                # Hard coding index to one needs to change. TODO: Refactor to avoid hardcoded index value
                #  (currently set to 1). This function should not need index at all.
                cov_sys = cov_thresh + cov_rate_norm

                # Systematic fitopts: run the full counts pipeline per fitopt and add sum_k outer(delta_k, delta_k)
                cov_fitopt = self.calculate_fitopt_covariance(survey, PROB_THRESH)
                if cov_fitopt is not None:
                    cov_sys = cov_sys + cov_fitopt

                reduced_cov = np.empty(cov_sys.shape)
                for i in range(cov_sys.shape[0]):
                    for j in range(cov_sys.shape[1]):
                        reduced_cov[i, j] = cov_sys[i, j] / (cov_sys[i, i]**0.5 * cov_sys[j, j]**0.5)
                reduced_cov_thresh = np.empty(cov_thresh.shape)
                for i in range(cov_thresh.shape[0]):
                    for j in range(cov_thresh.shape[1]):
                        reduced_cov_thresh[i, j] = cov_thresh[i, j] / (cov_thresh[i, i]**0.5 * cov_thresh[j, j]**0.5)
                reduced_cov_rate_norm = np.empty(cov_rate_norm.shape)
                for i in range(cov_rate_norm.shape[0]):
                    for j in range(cov_rate_norm.shape[1]):
                        reduced_cov_rate_norm[i, j] = cov_rate_norm[i, j] / (cov_rate_norm[i, i]**0.5 *
                                                                             cov_rate_norm[j, j]**0.5)


                if self.args.debug:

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
            else:
                cov_sys = None

            #logging.debug(f"Including a 5% systematic uncertainty due to area uncertainty.")
            #cov_sys *= np.eye(cov_sys.shape[0]) * 1.05
            self.fit_args_dict["cov_sys"][survey] = cov_sys

    def calculate_cut_systematics(self, survey, uncut_datasets, PROB_THRESH):
        """Add a covariance term from the CUT_SYSTEMATICS block of the config to cov_sys[survey].

        For each cut variant (the nominal CUTS with some columns overridden), the variant cuts are applied
        to copies of the datasets *before* the nominal cuts, the normal CC decontamination is run, and the
        transfer matrix is recomputed. The variant counts are mapped onto the nominal efficiency via
            n_equiv_j = n_v_j * P_nom_j / P_v_j,   P_j = sum_i N_gen_i * eff_ij
        and Delta_v = n_equiv - n_nom. Each variant is an independent systematic: C = sum_v outer(Delta_v, Delta_v).

        Must be called after the nominal apply_cuts, get_counts and calculate_transfer_matrix for this survey.

        Inputs
        ------
        survey : str
            Name of the survey.
        uncut_datasets : dict
            Shallow copies of this survey's datasets taken before the nominal CUTS were applied (SUBSET cuts
            already applied).
        PROB_THRESH : float
            Probability threshold used in the CC decontamination.

        Returns
        -------
        cov_cut : np.ndarray or None
        """
        variants = self._parse_cut_systematics(survey)
        if len(variants) == 0:
            return None
        if not getattr(self.args, "sys_cov", False):
            logging.info(f"CUT_SYSTEMATICS found for {survey} but --no-sys_cov is set. Skipping.")
            return None
        if getattr(self.args, "skip_cuts", False):
            logging.warning(f"CUT_SYSTEMATICS found for {survey} but --skip-cuts is set. Skipping cut systematics.")
            return None

        logging.info(f"Calculating cut systematics for {survey} with {len(variants)} variant(s)...")
        index = 1  # Same hardcoded index as the other systematic terms in calculate_covariance.
        z_centers = self.fit_args_dict["z_centers"][survey]
        N_gen = np.asarray(self.fit_args_dict["N_gen"][survey], dtype=float)
        eff_nom = self.fit_args_dict["eff_ij"][survey]
        # Predicted counts at the simulated rate (null_counts * f_sim = N_gen), combined with eff_ij exactly as
        # in fit_rate/chi2 (np.sum(null_counts * eff_ij * ..., axis=0)), so the ratio matches the fit's model.
        P_nom = np.sum(N_gen * eff_nom, axis=0)
        n_nom = np.asarray(self.calculate_CC_contamination(PROB_THRESH, index, survey), dtype=float)

        nominal_cuts = dict(self.config[survey].get("CUTS", None) or {})
        cov_cut = np.zeros((len(n_nom), len(n_nom)))
        deltas = []
        labels = []
        for variant in variants:
            label = ", ".join(f"{c}: {s}" for c, s in variant.items())
            labels.append(label)
            cuts = {**nominal_cuts, **variant}
            tmp = {k: copy.copy(v) for k, v in uncut_datasets.items()}
            self.apply_cuts(survey, datasets=tmp, cuts=cuts)
            n_v = np.asarray(self.calculate_CC_contamination(PROB_THRESH, index, survey, datasets=tmp), dtype=float)
            eff_v = self.calculate_transfer_matrix(survey, datasets=tmp, store=False)
            P_v = np.sum(N_gen * eff_v, axis=0)

            bad = P_v <= 0
            if np.any(bad):
                logging.warning(f"Cut variant [{label}] for {survey} leaves no simulated events in bins "
                                f"{np.where(bad)[0]}. Setting Delta=0 there.")
            ratio = np.divide(P_nom, P_v, out=np.ones_like(P_nom), where=~bad)
            n_equiv = n_v * ratio
            delta = np.where(bad, 0.0, n_equiv - n_nom)
            delta = np.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
            deltas.append(delta)
            cov_cut += np.outer(delta, delta)

            frac = np.divide(delta, n_nom, out=np.zeros_like(delta), where=n_nom != 0)
            logging.info(f"Cut variant [{label}] for {survey}:")
            logging.info(f"   n_nom:            {n_nom}")
            logging.info(f"   n_variant (raw):  {n_v}")
            logging.info(f"   eff ratio P_nom/P_v: {ratio}")
            logging.info(f"   Delta:            {delta}")
            logging.info(f"   Delta / n_nom:    {frac}")
            logging.info(f"---------------------------")

        logging.info(f"Cut systematic sigma per bin for {survey}: {np.sqrt(np.diag(cov_cut))}")

        if getattr(self.args, "debug", False):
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

        existing = self.fit_args_dict["cov_sys"].get(survey)
        self.fit_args_dict["cov_sys"][survey] = cov_cut if existing is None else existing + cov_cut
        self.fit_args_dict.setdefault("cov_cut_sys", {})[survey] = cov_cut
        return cov_cut

    def _fitopt_counts(self, survey, fitopt, PROB_THRESH):
        """Run the main counts pipeline for one fitopt of one survey, leaving the main analysis state untouched.

        The pipeline is the same as in sauron.py's main loop: load the fitopt's SIM/DATA files (DUMP files are
        shared), apply SUBSET cuts and CUTS, compute eff_ij with calculate_transfer_matrix, and decontaminate every
        data realization with calculate_CC_contamination.

        Returns
        -------
        dict with
            "n_data" : list of decontaminated counts per bin, one array per data realization (index 1..N)
            "D"      : sum_j null_counts_j * eff_ij * f_norm, the per-bin denominator used for binned_rate in fit_rate
        """
        z_bins = self.fit_args_dict["z_bins"][survey]
        survey_dict = copy.deepcopy(self.config[survey])
        for key, paths in self.fit_args_dict["fitopt_paths"][survey][fitopt].items():
            survey_dict[key]["PATH"] = paths
        for key in survey_dict:
            if ("SIM" in key or "DATA" in key) and isinstance(survey_dict[key], dict) \
                    and key not in self.fit_args_dict["fitopt_paths"][survey][fitopt]:
                logging.warning(f"{survey} {key} has no per-fitopt paths (DIR-based input?); {_fitopt_label(fitopt)} "
                                "reuses the configured files for it.")

        dumps = {k: v for k, v in self.datasets.items() if k.startswith(f"{survey}_DUMP_")}
        logging.info(f"Loading {_fitopt_label(fitopt)} datasets for {survey}")
        fitopt_datasets = self._load_survey_datasets(survey, survey_dict, dump_datasets=dumps, record=False)

        n_datasets = self.fit_args_dict["n_datasets"][survey]
        indices = {int(m.group(1)) for k in fitopt_datasets
                   for m in [re.fullmatch(rf"{re.escape(survey)}_DATA_(?:ALL|IA)_(\d+)", k)] if m}
        fitopt_n = len(indices)
        if fitopt_n != n_datasets:
            raise ValueError(f"{_fitopt_label(fitopt)} for {survey} has {fitopt_n} data realizations but the main analysis "
                             f"has {n_datasets}.")

        saved_datasets = self.datasets
        saved_eff_ij = self.fit_args_dict["eff_ij"].get(survey)
        saved_N_gen = self.fit_args_dict["N_gen"].get(survey)
        saved_plot = getattr(self.args, "plot", None)
        try:
            self.datasets = {**saved_datasets, **fitopt_datasets}
            if saved_plot is not None:
                self.args.plot = False
            # Same cut sequence as sauron.py main
            self.apply_cuts(survey, subset_version=True)
            if not getattr(self.args, "skip_cuts", False):
                self.apply_cuts(survey)
            N_gen = self.datasets[f"{survey}_DUMP_IA"].z_counts(z_bins)  # As in get_counts
            eff_ij = self.calculate_transfer_matrix(survey)
            n_data = [self.calculate_CC_contamination(PROB_THRESH, index, survey, datasets=self.datasets)
                      for index in range(1, n_datasets + 1)]
            D = np.sum(self._null_counts(survey, N_gen) * eff_ij * self.fit_args_dict["f_norm"][survey], axis=0)
        finally:
            self.datasets = saved_datasets
            self.fit_args_dict["eff_ij"][survey] = saved_eff_ij
            self.fit_args_dict["N_gen"][survey] = saved_N_gen
            if saved_plot is not None:
                self.args.plot = saved_plot
            if saved_eff_ij is None:
                self.fit_args_dict["eff_ij"].pop(survey, None)
            if saved_N_gen is None:
                self.fit_args_dict["N_gen"].pop(survey, None)

        return {"n_data": [np.asarray(n, dtype=float) for n in n_data], "D": np.asarray(D, dtype=float)}

    def calculate_fitopt_covariance(self, survey, PROB_THRESH):
        """Systematic covariance in data counts per bin from the survey's SYSTEMATIC_FITOPTS.

        Each fitopt (and the fiducial) goes through the full counts pipeline (see _fitopt_counts). The fitopt's
        counts are mapped into the fiducial efficiency frame and differenced with the fiducial:
            delta_k = n_data_k * D_fid / D_k - n_data_fid,   D = sum_j null_counts_j * eff_ij * f_norm
        averaged over all data realizations. Each fitopt is an independent 1-sigma shift, so
            C = sum_k outer(delta_k, delta_k).

        The deltas are stored in fit_args_dict["fitopt_delta_counts"][survey] = {fitopt: delta_k}.

        Returns
        -------
        np.ndarray (n_bins x n_bins), or None if the survey has no systematic fitopts.
        """
        systematics = self.fit_args_dict["systematic_fitopts"].get(survey, [])
        if not systematics:
            logging.info(f"No systematic fitopts for {survey}; skipping fitopt covariance.")
            self.fit_args_dict["fitopt_delta_counts"][survey] = {}
            return None
        fiducials = self.fit_args_dict["fiducial_fitopts"][survey]
        if len(fiducials) != 1:
            raise ValueError(f"Fitopt covariance for {survey} needs exactly one FIDUCIAL_FITOPT; got {fiducials}.")

        fiducial = self._fitopt_counts(survey, fiducials[0], PROB_THRESH)
        n_bins = len(self.fit_args_dict["z_bins"][survey]) - 1
        cov = np.zeros((n_bins, n_bins))
        deltas = {}
        for fitopt in systematics:
            shifted = self._fitopt_counts(survey, fitopt, PROB_THRESH)
            with np.errstate(divide="ignore", invalid="ignore"):
                frame_correction = fiducial["D"] / shifted["D"]
            bad = ~np.isfinite(frame_correction)
            if np.any(bad):
                logging.warning(f"{_fitopt_label(fitopt)} for {survey}: zero efficiency in bins {np.where(bad)[0]}; "
                                "setting their delta to 0.")
            per_index = []
            for n_k, n_fid in zip(shifted["n_data"], fiducial["n_data"]):
                delta = n_k * frame_correction - n_fid
                delta[bad | ~np.isfinite(delta)] = 0.0
                per_index.append(delta)
            delta_k = np.mean(per_index, axis=0)
            deltas[fitopt] = delta_k
            cov += np.outer(delta_k, delta_k)
            logging.info(f"{_fitopt_label(fitopt)} delta counts per bin for {survey}: {delta_k}")

        self.fit_args_dict["fitopt_delta_counts"][survey] = deltas
        return cov

    def calculate_f_norm(self, survey, index):
        """Calculate f_norm, the factor by which the real data is smaller than the simulation,
           for a given survey and dataset index.
        Inputs
        ------
        survey : str
            Name of the survey.
        index : int
            Dataset index.
        """

        if self.datasets.get(f"{survey}_DATA_IA_{index}") is not None or self.args.cheat_cc:
            logging.debug("Calculating f_norm using DATA_IA dataset.")
            f_norm = self.datasets[f"{survey}_DATA_IA_{index}"].total_counts / \
                self.datasets[f"{survey}_SIM_IA"].total_counts

        elif self.datasets.get(f"{survey}_DATA_ALL_{index}") is not None:
            logging.debug("Calculating f_norm using DATA_ALL dataset.")
            f_norm = self.datasets[f"{survey}_DATA_ALL_{index}"].total_counts / \
                self.datasets[f"{survey}_SIM_ALL"].total_counts

        else:

            logging.debug("Couldn't find DATA_IA dataset for f_norm calculation so I am using inferred Ia counts.")
            num_Ia = self.fit_args_dict["n_data"][survey][index]
            f_norm = np.sum(num_Ia) / \
                    self.datasets[f"{survey}_SIM_IA"].total_counts

        return f_norm

    def add_results(self, survey, index=None, csfr_name=None, error_upper=None, error_lower=None):
        """ Add results for a given survey and dataset index to the results dictionary to be saved in save_results.
        Inputs
        ------
        survey : str
            Name of the survey.
        index : int
            Dataset index.
        csfr_name : str, optional
            Name of the CSFR used to produce this fit (only meaningful when fitting a DTD; see
            parse_dtd_options). If given, it's recorded as a 'csfr' column so results from different
            assumed CSFRs can be told apart after saving.
        error_upper : dict or array-like, optional
            Upper (positive-side) 1-sigma uncertainty for each fitted parameter. SAURON does not
            calculate this itself here -- this just gives a place to store it if it was computed
            upstream (e.g. via profiling or MC draws). If a dict, keys must match the names in
            self.param_names; if array-like, must be in the same order as self.param_names. Saved as
            a '{param}_error_upper' column. If None (default), nothing changes from current behavior.
        error_lower : dict or array-like, optional
            Same as error_upper, but for the lower (negative-side) uncertainty. Saved as
            '{param}_error_lower'.
        """
        n_datasets = self.fit_args_dict["n_datasets"][survey]
        # This needs to be updated for more parameters later
        if n_datasets > 1:
            survey_name = survey + f"_dataset_{index}"
        else:
            survey_name = survey

        result = self.final_counts[survey]["result"]
        chi = self.final_counts[survey]["chi"]
        cov = self.final_counts[survey]["covariance"]
        z_bins = self.fit_args_dict["z_bins"][survey]

        param_names = self.param_names
        if param_names is None:
            param_names = ["param_" + str(i) for i in range(len(result))]



        param_names = [p.replace("$", "") for p in param_names]
        param_names = [p.replace("\\", "") for p in param_names]

        result_to_add = {}
        for i, p in enumerate(param_names):
            result_to_add[p] = result[i]
        for i, p in enumerate(param_names):
            result_to_add[f"{p}_error"] = np.sqrt(cov[i, i])
        # Stat-only error ({p}_error above is the total stat+sys error).
        stat_cov = self.final_counts[survey].get("stat_covariance")
        if stat_cov is not None:
            for i, p in enumerate(param_names):
                result_to_add[f"{p}_stat_error"] = np.sqrt(stat_cov[i, i])

        # Optional asymmetric (split normal) errors. Computing them is someone else's job (or not
        # done at all) -- this just stores whatever gets passed in.

        if "high_uncs" in self.final_counts[survey]:
            high_uncs = self.final_counts[survey]["high_uncs"]
            for i, p in enumerate(param_names):
                result_to_add[f"{p}_error_upper"] = high_uncs[i]
            low_uncs = self.final_counts[survey]["low_uncs"]
            for i, p in enumerate(param_names):
                result_to_add[f"{p}_error_lower"] = low_uncs[i]


        # if error_upper is not None:
        #     for i, p in enumerate(param_names):
        #         result_to_add[f"{p}_error_upper"] = (
        #             error_upper[p] if isinstance(error_upper, dict) else error_upper[i]
        #         )
        # if error_lower is not None:
        #     for i, p in enumerate(param_names):
        #         result_to_add[f"{p}_error_lower"] = (
        #             error_lower[p] if isinstance(error_lower, dict) else error_lower[i]
        #         )

        for i, p in enumerate(param_names):
            for j, p2 in enumerate(param_names):
                if i < j:
                    result_to_add[f"cov_{p}_{p2}"] = cov[i, j]

        result_to_add["reduced_chi_squared"] = chi / ((len(z_bins)) - len(param_names))  # This needs to be fixed!
        result_to_add["survey"] = survey_name
        if csfr_name is not None:
            result_to_add["csfr"] = csfr_name

        self.results[survey].append(pd.DataFrame(result_to_add, index=np.array([0])))

    def _parse_cut_spec(self, survey, col, raw_spec):
        """Parse a 'min, max' cut specification into a (min_val, max_val) tuple of floats."""
        try:
            parts = [p.strip() for p in str(raw_spec).split(",")]
            if len(parts) != 2:
                raise ValueError(
                    f"Expected two comma-separated values for cut, got {len(parts)} part(s)"
                )
            min_val = float(parts[0])
            max_val = float(parts[1])
        except (ValueError, IndexError, TypeError) as exc:
            logging.error(
                "Invalid cut specification for survey %s, column %s: %r. "
                "Expected format 'min,max' with numeric values.",
                survey,
                col,
                raw_spec,
            )
            raise ValueError(
                f"Invalid cut specification for survey '{survey}', column '{col}': "
                f"{raw_spec!r}. Expected format 'min,max' with numeric values."
            ) from exc
        return min_val, max_val

    def _parse_cut_systematics(self, survey):
        """Read the CUT_SYSTEMATICS block for a survey and return a list of variants, each a dict of
        {column: 'min, max'} overriding the nominal CUTS. Accepts either a dict (one variant per column)
        or a list of dicts (each dict is one variant, possibly changing several columns at once)."""
        raw = self.config[survey].get("CUT_SYSTEMATICS", None)
        if raw is None:
            return []
        if isinstance(raw, dict):
            variants = [{col: spec} for col, spec in raw.items()]
        elif isinstance(raw, list):
            variants = []
            for v in raw:
                if not isinstance(v, dict) or len(v) == 0:
                    raise ValueError(f"Each entry of CUT_SYSTEMATICS for {survey} must be a non-empty mapping "
                                     f"of column: 'min, max'. Got {v!r}.")
                variants.append(dict(v))
        else:
            raise ValueError(f"CUT_SYSTEMATICS for {survey} must be a mapping or a list of mappings. Got {raw!r}.")
        for v in variants:
            for col, spec in v.items():
                self._parse_cut_spec(survey, col, spec)  # validate early
        return variants

    def apply_cuts(self, survey, subset_version=False, datasets=None, cuts=None):
        """Apply any cuts specified in the config to the datasets for a given survey.
        The cuts are determined by the CUTS field for each survey in the config file,
        of the form:
        CUTS:
          parameter_name: min_value, max_value
        For example:
        DES:
          CUTS:
            x1: -3, 3
            c: -0.3, 0.3
        The parameter names much match the column names in the dataset DataFrame exactly.

        Inputs
        ------
        survey : str
            Name of the survey.
        subset_version : bool
            Sometimes you only want to fit the rate to a portion of a dataset. E.g., the pilot survey for Roman,
            or perhaps the deep and shallow fields for DES. In this case, we would need to apply the cuts to the
            DUMP datasets as well. This is what subset_version is for. If True, cuts will be applied to all datasets,
            including DUMP datasets, and the cuts will be fetched from the SUBSET category in the config file
            instead of the CUTS category. If False, cuts will only be applied to the SIM and DATA datasets only, and
            the cuts will be fetched from the CUTS category in the config file.
        datasets : dict, optional
            Datasets to cut. Defaults to self.datasets. Used by calculate_cut_systematics to cut copies.
        cuts : dict, optional
            Cuts of the form {column: 'min, max'} to use instead of the ones in the config file.
        """
        datasets = self.datasets if datasets is None else datasets
        files_input = self.config[survey]
        n_datasets = self.fit_args_dict["n_datasets"][survey]
        # if n_datasets == 1:
        #     for datatype in ["ALL", "IA", "CC"]:
        #         if datasets.get(f"{survey}_{datatype}") is not None:
        #             before = datasets[f"{survey}_{datatype}"].total_counts
        #             after = np.sum(datasets[f"{survey}_{datatype}"].z_counts(self.fit_args_dict["z_bins"][survey]))
        #             logging.debug(f"Applied redshift bounds cut to {survey}_{datatype}: before={before}, after={after} fraction_kept={after/before if before > 0 else 0}")
        #         else:
        #             logging.debug(f"Dataset {survey}_{datatype} not found, skipping redshift bounds cut application.")
        # else:
        for i in range(n_datasets):
            for datatype in ["ALL", "IA", "CC"]:
                if datasets.get(f"{survey}_DATA_{datatype}_{i+1}") is not None:
                    before = datasets[f"{survey}_DATA_{datatype}_{i+1}"].total_counts
                    after = np.sum(datasets[f"{survey}_DATA_{datatype}_{i+1}"].z_counts(self.fit_args_dict["z_bins"][survey]))
                    logging.debug(f"Applied redshift bounds cut to {survey}_{datatype}_{i+1}: before={before}, after={after} fraction_kept={after/before if before > 0 else 0}")



        # Something to think about: Should cuts be applied to ALL datasets, CC datasets and IA datasets,
        # or just IA datasets? For now, I am applying to all datasets.
        key = "SUBSET" if subset_version else "CUTS"
        cuts = files_input.get(key, None) if cuts is None else cuts
        logging.debug(f"I found the following cuts for survey {survey} with subset_version={subset_version}: {cuts}")

        # Cut-flow bookkeeping for the real/fake DATA_ALL datasets: {dataset_key: [(stage, N, N_spec_Ia), ...]}
        cut_flow = {}
        if not subset_version:
            for i in range(n_datasets):
                data_key = f"{survey}_DATA_ALL_{i+1}"
                if datasets.get(data_key) is not None:
                    cut_flow[data_key] = [("Before cuts", *self._cut_flow_counts(datasets[data_key]))]
        if cuts is not None:
            for col in list(cuts.keys()):
                min_val, max_val = self._parse_cut_spec(survey, col, cuts[col])

                logging.info(f"Applying cut on {col} for survey {survey}: min={min_val}, max={max_val}")

                # Apply cuts to all datasets
                data_sim_types = ["SIM", "DUMP"] if subset_version else ["SIM"]
                for data_SN_type in ["ALL", "IA", "CC"]:
                    for data_type in data_sim_types:
                        dataset_key = f"{survey}_{data_type}_{data_SN_type}"
                        if datasets.get(dataset_key) is not None:
                            logging.debug(f"Applying cuts to {dataset_key}")
                            logging.debug(f"Before cut, {dataset_key} has {datasets[dataset_key].total_counts} entries")
                            before = datasets[dataset_key].total_counts
                            datasets[dataset_key].apply_cut(col, min_val, max_val)
                            after = datasets[dataset_key].total_counts
                            logging.debug(f"After cut, {dataset_key} has {datasets[dataset_key].total_counts} entries. Fraction kept: {after/before if before > 0 else 0}")
                        else:
                            logging.debug(f"Dataset {dataset_key} not found, skipping cut application.")



                # if datasets.get(f"{survey}_SIM_ALL") is not None:
                #     logging.debug(f"Applying cuts to {survey}_SIM_ALL")
                #     datasets[f"{survey}_SIM_ALL"].apply_cut(col, min_val, max_val)

                # if datasets.get(f"{survey}_SIM_IA") is not None:
                #     logging.debug(f"Applying cuts to {survey}_SIM_IA")
                #     datasets[f"{survey}_SIM_IA"].apply_cut(col, min_val, max_val)


                # if datasets.get(f"{survey}_SIM_CC") is not None:
                #     logging.debug(f"Applying cuts to {survey}_SIM_CC")
                #     datasets[f"{survey}_SIM_CC"].apply_cut(col, min_val, max_val)

                for i in range(n_datasets):
                    if datasets.get(f"{survey}_DATA_ALL_{i+1}") is not None:
                        before = datasets[f"{survey}_DATA_ALL_{i+1}"].total_counts
                        datasets[f"{survey}_DATA_ALL_{i+1}"].apply_cut(col, min_val, max_val)
                        after = datasets[f"{survey}_DATA_ALL_{i+1}"].total_counts
                        logging.debug(f"Applied cut to {survey}_DATA_ALL_{i+1}: before={before}, after={after} fraction_kept={after/before if before > 0 else 0}")
                        if f"{survey}_DATA_ALL_{i+1}" in cut_flow:
                            cut_flow[f"{survey}_DATA_ALL_{i+1}"].append(
                                (f"{col} in [{min_val:g}, {max_val:g}]",
                                 *self._cut_flow_counts(datasets[f"{survey}_DATA_ALL_{i+1}"])))
                    if datasets.get(f"{survey}_DATA_IA_{i+1}") is not None:
                        before = datasets[f"{survey}_DATA_IA_{i+1}"].total_counts
                        datasets[f"{survey}_DATA_IA_{i+1}"].apply_cut(col, min_val, max_val)
                        after = datasets[f"{survey}_DATA_IA_{i+1}"].total_counts
                        logging.debug(f"Applied cut to {survey}_DATA_IA_{i+1}: before={before}, after={after} fraction_kept={after/before if before > 0 else 0}")
                    if datasets.get(f"{survey}_DATA_CC_{i+1}") is not None:
                        logging.debug(f"Applying cuts to {survey}_DATA_CC_{i+1}, from {datasets[f'{survey}_DATA_CC_{i+1}'].total_counts} entries")
                        datasets[f"{survey}_DATA_CC_{i+1}"].apply_cut(col, min_val, max_val)
                        logging.debug(f"After cut, {datasets[f'{survey}_DATA_CC_{i+1}'].total_counts} entries remain")

        for idx, (data_key, rows) in enumerate(cut_flow.items()):
            self._print_cut_flow_table(survey, data_key, rows, verbose=(idx == 0))

    @staticmethod
    def _cut_flow_counts(dataset, mask=None):
        """Return (N, N_spec_Ia) for a dataset, optionally restricted to a boolean mask over its rows.
        N_spec_Ia is None if the dataset has no spectroscopic type info (see SPEC_IA_VALS in the config)."""
        df = dataset.df if mask is None else dataset.df[mask]
        spec_col = getattr(dataset, "spec_type_col", None)
        if spec_col is None or spec_col not in df.columns:
            return len(df), None
        return len(df), int(df[spec_col].isin(dataset.spec_ia_vals).sum())

    def _print_cut_flow_table(self, survey, data_key, rows, verbose=True):
        """Append the redshift-range and SCONE stages (applied later, during the fit) to the cut-flow rows
        and log a table of how many SNe (and spec-confirmed Ias) survive each stage."""
        dataset = self.datasets[data_key]
        rows = list(rows)

        # Redshift range: not a df cut, but SNe outside the z bins never enter z_counts.
        z_bins = self.fit_args_dict["z_bins"][survey]
        z = dataset.df[dataset.z_col]
        z_mask = (z >= z_bins[0]) & (z <= z_bins[-1])
        rows.append((f"{dataset.z_col} in [{z_bins[0]:g}, {z_bins[-1]:g}] (fit z range)",
                     *self._cut_flow_counts(dataset, z_mask)))

        # SCONE threshold, as used by z_counts(prob_thresh=...) in the fit.
        prob_thresh = None if self.args.cheat_cc else self.args.prob_thresh
        if prob_thresh is not None and dataset.scone_col is not None:
            scone_mask = z_mask & (dataset.prob_scone() > prob_thresh)
            rows.append((f"{dataset.scone_col} > {prob_thresh:g} (fit)",
                         *self._cut_flow_counts(dataset, scone_mask)))

        n0, s0 = rows[0][1], rows[0][2]
        have_spec = s0 is not None

        def pct(n, ref):
            return f"{100 * n / ref:.1f}%" if ref else "n/a"

        table = []
        prev_n, prev_s = n0, s0
        for stage, n, s in rows:
            entry = {"Stage": stage, "N lost": prev_n - n, "N remaining": n, "% remaining": pct(n, n0)}
            if have_spec:
                entry.update({"SpecIa lost": prev_s - s, "SpecIa remaining": s, "SpecIa % remaining": pct(s, s0)})
            table.append(entry)
            prev_n, prev_s = n, s
        table_str = pd.DataFrame(table).to_string(index=False)

        header = f"Cut flow for {data_key} (cumulative; % relative to before cuts)"
        if not have_spec:
            header += " [no spec-Ia column: set SPEC_IA_VALS under DATA_ALL in the config]"
        if verbose:
            logging.info(f"{header}\n{table_str}")
        else:
            logging.debug(f"{header}\n{table_str}")

    def perform_sanity_checks(self, survey):
        """Perform sanity checks on the datasets and fit arguments."""
        logging.debug("Performing sanity checks on datasets")
        # DUMP should be larger than SIM in all bins
        if self.args.plot:
            LaurenNicePlots()
            plt.clf()
            # for surv in ["DUMP_ALL", "SIM_ALL", "DATA_ALL_1"]:
            #     if surv == "DUMP_ALL":
            #         plt.subplot(1, 2, 1)
            #     if surv == "DATA_ALL_1":
            #         plt.subplot(1, 2, 2)
            #     zcol = self.datasets[f"{survey}_{surv}"].z_col
            #     try:
            #         plt.scatter(self.datasets[f"{survey}_{surv}"].df["SIM_PEAKMJD"], self.datasets[f"{survey}_{surv}"].df[zcol], alpha=0.5, label=surv)
            #     except Exception as _:
            #         plt.scatter(self.datasets[f"{survey}_{surv}"].df["PEAKMJD"], self.datasets[f"{survey}_{surv}"].df[zcol], alpha=0.5, label=surv)
            # plt.xlabel("Peak MJD")
            # plt.ylabel("Recovered Redshift")
            # plt.legend()
            # #plt.yscale("log")
            # plt.savefig(f"sanity_check_peakmjd_{survey}.png")


            plt.figure(figsize=(8, 8))
            ax1 = plt.subplot(2, 1, 1)
            plt.tight_layout(pad=3.0)

            bins = np.linspace(np.min(self.datasets[f"{survey}_DUMP_ALL"].df[self.datasets[f"{survey}_DUMP_ALL"].z_col]),
                               np.max(self.datasets[f"{survey}_DUMP_ALL"].df[self.datasets[f"{survey}_DUMP_ALL"].z_col]), 20)

            labels = ["Uncut Simulation CC", "Uncut Simulation IA", "Simulated Detected IA", "Simulated Detected CC"]
            for i, ds in enumerate([f"{survey}_DUMP_CC", f"{survey}_DUMP_IA", f"{survey}_SIM_IA", f"{survey}_SIM_CC"]):
                data = self.datasets[ds].df
                zcol = self.datasets[ds].z_col
                plt.hist(data[zcol], bins=bins, alpha=1.0, label=labels[i], histtype="step", linewidth=2)

            plt.xlabel("Redshift")
            plt.ylabel("Counts")
            plt.yscale("log")
            plt.legend(fontsize=12)
            plt.subplot(2, 1, 2, sharex=ax1)

            bins = np.linspace(np.min(self.datasets[f"{survey}_DUMP_ALL"].df[self.datasets[f"{survey}_DUMP_ALL"].z_col]),
                               np.max(self.datasets[f"{survey}_DUMP_ALL"].df[self.datasets[f"{survey}_DUMP_ALL"].z_col]), 10)

            labels = ["Uncut Simulation IA+CC", "Simulated Detected IA+CC", f"{survey} Data"]
            for i, ds in enumerate([f"{survey}_DUMP_ALL", f"{survey}_SIM_ALL", f"{survey}_DATA_ALL_1"]):
                data = self.datasets[ds].df
                zcol = self.datasets[ds].z_col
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
            plt.savefig(path)

            plt.clf()
            bins = np.linspace(0, 1, 20)
            labels = ["Simulated Detected IA+CC", f"{survey} Data"]
            for i, ds in enumerate([f"{survey}_SIM_ALL", f"{survey}_DATA_ALL_1"]):
                data = self.datasets[ds].df
                zcol = self.datasets[ds].z_col
                scone_col = self.datasets[ds].scone_col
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

        if any(self.datasets[f"{survey}_DUMP_ALL"].z_counts(self.fit_args_dict["z_bins"][survey]) < self.datasets[f"{survey}_SIM_ALL"].z_counts(self.fit_args_dict["z_bins"][survey])):
            raise ValueError(f"DUMP_ALL dataset has fewer counts than SIM_ALL dataset in at least one redshift bin for survey {survey}!")

        if not all(self.datasets[f"{survey}_DUMP_ALL"].z_counts(self.fit_args_dict["z_bins"][survey]) >=
                     self.datasets[f"{survey}_SIM_ALL"].z_counts(self.fit_args_dict["z_bins"][survey])):
            raise ValueError(f"DUMP_ALL dataset has fewer counts than SIM_ALL dataset in at least one redshift bin for survey {survey}!")
        # No dataset should have zero total counts
        for key in self.datasets.keys():
            if self.datasets[key].total_counts == 0:
                raise ValueError(f"Dataset {key} has zero total counts, which is likely an error.")

        # The ratio between CC and IA should be reasonable
        sim_IA = self.datasets[f"{survey}_SIM_IA"].total_counts
        sim_CC = self.datasets[f"{survey}_SIM_CC"].total_counts
        ratio = sim_CC / sim_IA if sim_IA > 0 else np.inf
        # # The exact ratio is really quite variable. This is only to detect extremely bad set ups.
        # # According to Jillian's Hourglass2 simulations, the ratio is about 4 CC : 3 IA, so
        # # I set very wide bounds for the sanity check here.
        # if ratio > 5 or ratio < 0.3:
        #     raise ValueError(f"Unreasonable CC to IA ratio in SIM datasets for survey {survey}: {ratio}")
        # dump_IA = self.datasets[f"{survey}_DUMP_IA"].total_counts
        # dump_CC = self.datasets[f"{survey}_DUMP_CC"].total_counts
        # dump_ratio = dump_CC / dump_IA if dump_IA > 0 else np.inf
        # # What should these numbers be? Making them extremely wide for now.
        # if dump_ratio > 100 or dump_ratio < 0.01:
        #     raise ValueError(f"Unreasonable CC to IA ratio in DUMP datasets for survey {survey}: {dump_ratio}")

    def load_and_decontaminate_datasets(self, survey, PROB_THRESH):
        """Load in the datasets for each survey into n_data."""

        if not isinstance(survey, list):
            self.fit_args_dict["n_data"][survey] = []
            # Fill in the zeroth element because the index starts at 1 for the datasets.
            self.fit_args_dict["n_data"][survey].append("placeholder")

            for i in range(self.fit_args_dict["n_datasets"][survey]):
                index = i + 1
                self.fit_args_dict["n_data"][survey].append(
                    self.calculate_CC_contamination(PROB_THRESH, index, survey, debug=self.args.debug)
                )

            logging.debug(f"Total length of n_data for {survey}: {len(self.fit_args_dict['n_data'][survey])}")
        else:
            # Load all of the possible combination datasets for each of the different surveys. Each
            # survey may have a different number of datasets so we need to create an index meshgrid.
            data_indices = {}
            for s in survey:
                data_indices[s] = np.arange(1, self.fit_args_dict["n_datasets"][s] + 1)

            # Create a meshgrid of all possible combinations of dataset indexes across the surveys
            min_datasets = min(len(data_indices[s]) for s in survey)
            for s in survey:
                self.fit_args_dict[f"{s}_combined_indices"] = np.arange(1, min_datasets + 1)
                logging.debug(f"Combined indices for survey {s}: {self.fit_args_dict[f'{s}_combined_indices']}")
            # mesh = np.meshgrid(*[data_indices[s] for s in survey], indexing="ij")
            # mesh = [m.flatten() for m in mesh]
            # for i, s in enumerate(survey):
            #     self.fit_args_dict[f"{s}_combined_indices"] = mesh[i]
