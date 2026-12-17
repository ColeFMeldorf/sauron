# Working title: SAURON
# Survey-Agnostic volUmetric Rate Of superNovae

# Standard Library
import argparse
import copy
import logging
import math

# Sauron modules
from runner import sauron_runner



# # Configure the basic logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(filename)s:%(lineno)d] - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S"
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def main():
    parser = argparse.ArgumentParser(description="SAURON: Survey-Agnostic volUmetric Rate Of superNovae")
    parser.add_argument("config", help="Path to the config file (positional argument)")
    parser.add_argument("--output", "-o", default="sauron_output.csv", help="Path to the output file (optional)")
    parser.add_argument("--cheat_cc", action="store_true", help="Cheat and skip CC step. Data_IA will be used as"
                        " Data_All.")
    parser.add_argument("--sys_cov", "--systematic_covariance", action=argparse.BooleanOptionalAction,
                        help="Calculate systematic covariance matrix terms.", default=True)
    parser.add_argument("-p", "--plot", action="store_true", help="Generate diagnostic plots.", default=False)
    parser.add_argument("--summary-xzoom", type=float, default=1.0,
                        help="Scale the width of the summary plot's right-panel x range (e.g. 0.8 = 80%% as wide).")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging.", default=False)
    parser.add_argument("--skip-cuts", action="store_true", help="Skip applying cuts to the data.", default=False)
    parser.add_argument("--prob_thresh", type=float, default=0.5,
                        help="Probability threshold for classifying SNe as Type IA.")
    parser.add_argument("--sanity-check", action=argparse.BooleanOptionalAction, help="Perform sanity checks"
                        " that simulations look reasonable.", default=True)
    parser.add_argument("--fit-only-one-combined", "--fit1", action=argparse.BooleanOptionalAction, help="Only fit one combined dataset across all"
                        " surveys, instead of fitting as many as there are datasets. I.e., if I have 5"
                        "simulated datasets and 10 for another, I could do 5 combined datasets if this is set to False.", default=False)
    parser.add_argument("--marginalize", "-m", action=argparse.BooleanOptionalAction, help="Calculate marginalized errors.", default=False)
    args = parser.parse_args()

    runner = sauron_runner(args)
    runner.parse_global_fit_options()

    PROB_THRESH = args.prob_thresh if not args.cheat_cc else None

    datasets, surveys = runner.unpack_dataframes()

    for survey in surveys:
        logging.info(f"Processing survey: {survey} ========================")
        runner.apply_cuts(survey, subset_version=True) # This takes a subset of the data if asked for.
        runner.get_counts(survey)  # This only gets dump counts, which have no cuts applied
        if args.sanity_check:
            runner.perform_sanity_checks(survey)
        # Snapshot this survey's datasets before the nominal CUTS so that CUT_SYSTEMATICS variants
        # (which may be looser than the nominal cuts) can be applied from scratch.
        uncut_datasets = {k: copy.copy(v) for k, v in runner.datasets.items() if k.startswith(f"{survey}_")}
        if not args.skip_cuts:
            runner.apply_cuts(survey)

        runner.calculate_transfer_matrix(survey, PROB_THRESH=PROB_THRESH)

        # Covariance calculations, if requested. These must come after the cuts, so that the systematics are
        # evaluated on the same events as the fit.
        runner.calculate_covariance(PROB_THRESH=PROB_THRESH, survey=survey)
        runner.calculate_cut_systematics(survey, uncut_datasets, PROB_THRESH)

        n_datasets = runner.fit_args_dict["n_datasets"][survey]
        runner.load_and_decontaminate_datasets(survey, PROB_THRESH=PROB_THRESH)

        for i in range(n_datasets):
            logging.info(f"Working on survey {survey}, dataset {i+1} -------------------")
            index = i + 1

            # If FIT_OPTIONS.CSFR in the config was a list of more than one CSFR, this loop runs once
            # per CSFR; otherwise it runs once, exactly as before.
            logging.debug("ALL RATE FUNCTIONS: " + str(runner.rate_functions))
            for csfr_name in runner.csfr_names:
                logging.info(f"  ...assuming CSFR: {csfr_name}")
                logging.debug(f"runner.dtd_func: {runner.dtd_func}, runner.rate_function: {runner.rate_function}, runner.rate_functions: {runner.rate_functions}")
                runner.rate_function = runner.rate_functions[csfr_name] if runner.dtd_func else runner.rate_function
                logging.debug(f"Using rate function for CSFR: {runner.rate_function}")
                runner.current_csfr = csfr_name

                runner.fit_rate(survey, index, PROB_THRESH=PROB_THRESH)
                runner.add_results(survey, index, csfr_name=csfr_name)

    # Fit all surveys together

    if len(surveys) > 1:
        logging.debug("Starting combo fit with surveys: " + ", ".join(surveys))
        runner.load_and_decontaminate_datasets(surveys, PROB_THRESH=PROB_THRESH)  # index -1 is for combined datasets
        if args.fit_only_one_combined:
            logging.info("Fitting only one combined dataset across all surveys.")
            indices = [0]
        else:
            # NEW
            #total_possible_indexes = math.prod([runner.fit_args_dict["n_datasets"][s] for s in surveys])
            total_possible_indexes = min(runner.fit_args_dict["n_datasets"][s] for s in surveys)
            indices = range(1, total_possible_indexes + 1)

        runner.fit_args_dict["n_datasets"]["combined"] = len(indices)  # Update the number of datasets for the combined survey to reflect the number of combinations of datasets across surveys.

        for index in indices:
            logging.info(f"Fitting index {index} -----------------------")
            for csfr_name in runner.csfr_names:

                logging.info(f"  ...assuming CSFR: {csfr_name}")

                runner.rate_function = runner.rate_functions[csfr_name] if runner.dtd_func else runner.rate_function
                runner.current_csfr = csfr_name

                runner.fit_rate(surveys, index=index, PROB_THRESH=PROB_THRESH)
                runner.add_results("combined", index=index, csfr_name=csfr_name)
        surveys.extend(["combined"])

    if args.plot:
        runner.summary_plot(x_zoom=args.summary_xzoom)
    runner.save_results()


if __name__ == "__main__":
    main()
