"""LaTeX macros for the paper text, written to a file Overleaf can \\input.

Each fit run by run_all_fig_scripts.py writes its results to <output_dir>/<function>.csv. write_latex_results()
collects the significant ones into \\newcommand definitions, e.g.
    \\AlphaDES -> $\\alpha = (2.27 \\pm 0.18$ (stat) $\\pm 0.12$ (sys)$) \\times 10^{-5}$
plus per-CSFR tables and the B13+S20 combined results. In Overleaf: upload paper_results.txt and put
\\input{paper_results.txt} in the preamble.
"""
import os
import pathlib
import time

import numpy as np
import pandas as pd

LATEX_RESULTS_FILENAME = "paper_results.txt"

# (csv in the output directory, macro prefix, {csv parameter column: (macro name part, LaTeX symbol)})
LATEX_RESULT_SOURCES = [
    ("fig_10.csv", "", {"alpha": ("Alpha", r"\alpha"), "beta": ("Beta", r"\beta")}),
    ("fig_11.csv", "DTD", {"beta": ("Beta", r"\beta"), "R_1": ("Rone", r"R_1")}),
    ("fig_12.csv", "AplusB", {"A": ("A", "A"), "B": ("B", "B")}),
    ("fig_14.csv", "Prompt", {"eta_{Ia}": ("Eta", r"\eta_{\rm Ia}"), "f_P": ("FP", r"f_{\rm P}")}),
]

_DIGIT_WORDS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]


def _macro_part(text):
    """Make a string usable in a LaTeX command name (letters only): 'B13' -> 'BOneThree', 'combined' -> 'Combined'.
    Survey names that are already all caps (DES, SDSS) are kept as they are."""
    text = str(text)
    out = ""
    for word in text.replace("-", "_").split("_"):
        if not word:
            continue
        word = word if word.isupper() else word[0].upper() + word[1:]
        out += "".join(_DIGIT_WORDS[int(ch)] if ch.isdigit() else ch for ch in word if ch.isalnum())
    return out


def _error_decimals(err):
    """Decimal places to show an uncertainty with 1 significant figure, or 2 if the first one is a 1.
    Negative means rounding to tens, hundreds, ... (e.g. 30 -> -1)."""
    k = int(np.floor(np.log10(err)))
    leading = int(np.round(err / 10.0**k))
    if leading == 10:  # e.g. 0.096 rounds up to 0.1
        k, leading = k + 1, 1
    return -k + (1 if leading == 1 else 0)


def _fixed(x, decimals):
    """Format x to the given number of decimal places; negative decimals round to tens, hundreds, ..."""
    if decimals >= 0:
        return f"{x:.{decimals}f}"
    return f"{round(x, decimals):.0f}"


def format_latex_result(symbol, value, stat_err, total_err, extra_sys=0.0):
    r"""Format a fit result as, e.g., $\alpha = (2.13 \pm 0.12$ (stat) $\pm 0.04$ (sys)$) \times 10^{-5}$.

    sys is sqrt(total^2 - stat^2), with extra_sys (e.g. the CSFR-choice systematic) added in quadrature.
    A common power of ten is pulled out when it is not 10^{-1}, 10^0 or 10^1.
    Errors get 1 significant figure (2 if it would be a 1); the value matches the finest error. Missing errors are left out."""
    value, stat_err, total_err = float(value), float(stat_err), float(total_err)
    have_stat, have_total = np.isfinite(stat_err) and stat_err > 0, np.isfinite(total_err) and total_err > 0
    sys_err = np.sqrt(max(total_err**2 - stat_err**2, 0.0)) if (have_stat and have_total) else np.nan
    extra_sys = float(extra_sys) if np.isfinite(extra_sys) else 0.0
    if extra_sys > 0:
        if have_stat:
            sys_err = np.sqrt((sys_err if np.isfinite(sys_err) else 0.0)**2 + extra_sys**2)
        elif have_total:  # no stat/sys split available: fold it into the total
            total_err = np.sqrt(total_err**2 + extra_sys**2)
    have_sys = np.isfinite(sys_err) and sys_err > 0

    scale_ref = max(abs(value), total_err if have_total else 0.0, stat_err if have_stat else 0.0)
    exponent = int(np.floor(np.log10(scale_ref))) if scale_ref > 0 else 0
    if -1 <= exponent <= 1:
        exponent = 0
    norm = 10.0**exponent

    # Each error is rounded to 1 significant figure, or 2 if that figure would be a 1 (e.g. 0.067 -> 0.07,
    # 0.12 -> 0.12, 0.096 -> 0.10). The value is given to the finest decimal place among the errors shown.
    shown_errs = ([stat_err, sys_err] if (have_stat and have_sys) else [stat_err] if have_stat
                  else [total_err] if have_total else [])
    err_decimals = [_error_decimals(e / norm) for e in shown_errs]
    value_decimals = max(err_decimals) if err_decimals else 2
    fv = _fixed(value / norm, value_decimals)
    fe = [_fixed(e / norm, d) for e, d in zip(shown_errs, err_decimals)]

    # Build the body, tracking whether it ends in math mode, so the $ signs always balance.
    if have_stat and have_sys:
        body, ends_in_math = f"{fv} \\pm {fe[0]}$ (stat) $\\pm {fe[1]}$ (sys)", False
    elif have_stat:
        body, ends_in_math = f"{fv} \\pm {fe[0]}$ (stat)", False
    elif have_total:
        body, ends_in_math = f"{fv} \\pm {fe[0]}", True
    else:
        body, ends_in_math = f"{fv}", True

    if exponent == 0:
        return f"${symbol} = {body}" + ("$" if ends_in_math else "")
    power = f") \\times 10^{{{exponent}}}$"
    return f"${symbol} = ({body}" + (power if ends_in_math else "$" + power)


# CSFRs combined into the "STwentyplusBthirteen" result; half their difference is the CSFR-choice systematic.
CSFR_SYS_PAIR = ("B13", "S20")
CSFR_COMBINED_TAG = "STwentyplusBthirteen"


def _csfr_combined_macros(df, prefix, params):
    """Macros for the inverse-variance weighted mean of the B13 and S20 fits, per survey and parameter.

    Weights are 1 / total_error^2. Both fits use the same data, so their errors are (nearly) fully correlated:
    the stat and sys errors of the mean are the same weighted average of the two fits' errors, rather than the
    1/sqrt(sum w) of independent measurements. The CSFR-choice systematic |S20 - B13| / 2 is then added in
    quadrature to the sys error. L08 is not used."""
    lines = [f"% {CSFR_COMBINED_TAG}: inverse-variance weighted mean (weights 1/total_err^2) of the "
             f"{CSFR_SYS_PAIR[0]} and {CSFR_SYS_PAIR[1]} fits.",
             "% The two fits share the same data, so stat and sys errors are the same weighted average of the",
             "% two fits' errors (fully correlated). A CSFR-choice systematic, |S20 - B13| / 2, is added in",
             "% quadrature to sys. Macros ending in NoCSFRunc omit that systematic. L08 is not included."]
    n_written = 0
    for survey in df["survey"].unique():
        rows = df[df["survey"] == survey]
        pair = [rows[rows["csfr"] == c] for c in CSFR_SYS_PAIR]
        if any(len(p) != 1 for p in pair):
            continue  # only one of the two CSFRs was fit for this survey
        pair = [p.iloc[0] for p in pair]
        tag = _macro_part(survey) + CSFR_COMBINED_TAG
        for col, (name, symbol) in params.items():
            vals = np.array([float(p[col]) for p in pair])
            tot = np.array([float(p.get(f"{col}_error", np.nan)) for p in pair])
            stat = np.array([float(p.get(f"{col}_stat_error", np.nan)) for p in pair])
            if not (np.all(np.isfinite(tot)) and np.all(tot > 0)):
                lines.append(f"% {survey} {col}: missing total error in {CSFR_SYS_PAIR[0]} or "
                             f"{CSFR_SYS_PAIR[1]}; {CSFR_COMBINED_TAG} not written")
                continue
            w = 1.0 / tot**2
            mean = np.sum(w * vals) / np.sum(w)
            total_mean = np.sum(w * tot) / np.sum(w)
            if np.all(np.isfinite(stat)) and np.all(stat <= tot):
                stat_mean = np.sum(w * stat) / np.sum(w)
                sys_mean = np.sum(w * np.sqrt(tot**2 - stat**2)) / np.sum(w)
                total_mean = np.sqrt(stat_mean**2 + sys_mean**2)
            else:
                lines.append(f"% {survey} {col}: no valid stat/sys split in {CSFR_SYS_PAIR[0]} or "
                             f"{CSFR_SYS_PAIR[1]}; only a total error is shown")
                stat_mean = np.nan
            csfr_sys = abs(vals[1] - vals[0]) / 2.0
            text = format_latex_result(symbol, mean, stat_mean, total_mean)
            lines.append(f"\\newcommand{{\\{prefix}{name}{tag}NoCSFRunc}}{{{text}}}")
            text = format_latex_result(symbol, mean, stat_mean, total_mean, extra_sys=csfr_sys)
            lines.append(f"\\newcommand{{\\{prefix}{name}{tag}}}{{{text}}}")
            n_written += 1
    return lines if n_written else []


# Per-CSFR tables of the DES + SDSS ("combined") DTD fits. For each csv: (macro prefix, survey,
# [(parameter column, LaTeX symbol, power of ten the column is quoted in)]). CSFRs are listed in TABLE_CSFR_ORDER.
LATEX_TABLE_SOURCES = {
    "fig_11.csv": ("DTD", "combined", [("beta", r"\beta", 0), ("R_1", r"R_1", -13)]),
    "fig_12.csv": ("AplusB", "combined", [("A", "A", -14), ("B", "B", -4)]),
}
TABLE_CSFR_ORDER = ["S20", "B13", "L08"]


def _table_cells(value, stat_err, total_err, exponent):
    """Value, stat and sys cells for one parameter, in units of 10^exponent, using the same rounding as
    format_latex_result. A missing error is shown as --."""
    norm = 10.0**exponent
    value, stat_err, total_err = float(value) / norm, float(stat_err) / norm, float(total_err) / norm
    stat_ok = np.isfinite(stat_err) and stat_err > 0
    sys_err = np.sqrt(total_err**2 - stat_err**2) if (stat_ok and np.isfinite(total_err)
                                                      and total_err > stat_err) else np.nan
    sys_ok = np.isfinite(sys_err) and sys_err > 0
    decs = [_error_decimals(e) for e, ok in [(stat_err, stat_ok), (sys_err, sys_ok)] if ok]
    value_cell = f"${_fixed(value, max(decs) if decs else 2)}$"
    stat_cell = f"${_fixed(stat_err, _error_decimals(stat_err))}$" if stat_ok else "--"
    sys_cell = f"${_fixed(sys_err, _error_decimals(sys_err))}$" if sys_ok else "--"
    return [value_cell, stat_cell, sys_cell]


def _csfr_table_macros(df, prefix, survey, columns):
    r"""\<prefix>TableRows (rows only, for your own tabular and header) and \<prefix>Table (a complete tabular)
    with one row per CSFR: value, stat and sys error for each parameter."""
    rows = df[df["survey"] == survey]
    body = []
    for csfr in TABLE_CSFR_ORDER:
        row = rows[rows["csfr"] == csfr]
        if len(row) != 1:
            continue
        row = row.iloc[0]
        cells = [csfr]
        for col, _, exponent in columns:
            cells += _table_cells(row[col], row.get(f"{col}_stat_error", np.nan),
                                  row.get(f"{col}_error", np.nan), exponent)
        body.append(" & ".join(cells) + r" \\")
    if not body:
        return []
    header = ["CSFR"]
    for _, symbol, exponent in columns:
        unit = f" ($10^{{{exponent}}}$)" if exponent else ""
        header += [f"${symbol}${unit}", f"$\\sigma_{{{symbol}}}^{{\\rm stat}}$",
                   f"$\\sigma_{{{symbol}}}^{{\\rm sys}}$"]
    rows_macro = "\n  ".join(body)
    table = (f"\\begin{{tabular}}{{l{'c' * 3 * len(columns)}}}\n  \\hline\\hline\n  "
             + " & ".join(header) + " \\\\\n  \\hline\n  " + rows_macro + "\n  \\hline\\hline\n\\end{tabular}")
    return [f"% Per-CSFR table of the {survey} fits (columns: CSFR, then value, stat, sys for each parameter).",
            f"% \\{prefix}Table is a complete tabular; \\{prefix}TableRows holds only the rows, for your own header.",
            f"\\newcommand{{\\{prefix}TableRows}}{{\n  {rows_macro}}}",
            f"\\newcommand{{\\{prefix}Table}}{{{table}}}"]


# ---------------------------------------------------------------------------------------------------------------
# Cut-flow table (data SNe surviving each cut), for the DES + SDSS power-law rate run (fig_10).
# The first two rows happen in SNANA before sauron sees the data, so they are entered by hand here.
# Every other row is read from the "Cut flow for <SURVEY>_DATA_ALL_1" table that sauron logs in
# runner.sauron_runner._print_cut_flow_table; run_a_cmd saves that log as <output_dir>/fig_10.log.
# Rows are in sauron's order: quality cuts are applied before the redshift range.
# ---------------------------------------------------------------------------------------------------------------
CUT_FLOW_LOG = "fig_10.log"
CUT_FLOW_SURVEYS = ["DES", "SDSS"]
# They are NEVT_ALL and NEVT_LC_CUTS of FITOPT000 in the MERGE.LOG of the LCFIT runs that fig_10's config uses:
#   DES:  D5YR_RATEPZ_SDSSSYNC_LCFITTEST, MERGE_Dsys_SM_DATADESSMP
#   SDSS: CFM-SDSS-1016MASK-FITTEST, MERGE_SDSSFIT3_DATASDSS (SDSS_allCandidates+BOSS_PK20MSK)
MANUAL_CUT_FLOW = {  # {macro suffix: {survey: count}}, from SNANA
    "total": {"DES": 19706, "SDSS": 8398},
    "inicuts": {"DES": 11903, "SDSS": 7631},
}
# (table label, macro suffix, how to find the row in sauron's cut-flow table: "manual", "first",
#  "last_cut" = after the last CUTS column, "z" = fit z range, "scone" = PROB_SCONE threshold)
CUT_FLOW_ROWS = [
    ("Total Candidates", "total", "manual"),
    ("Initial Candidates", "inicuts", "manual"),
    ("Photo-$z$ Fit", "photoz", "first"),
    ("Quality Cuts", "quality", "last_cut"),
    ("Redshift Bounds", "zbounds", "z"),
    ("$P_{\\rm Ia} > 0.5$", "pia", "scone"),
]


def _parse_cut_flow_log(log_path, survey):
    """Return [(stage, N remaining)] from the first 'Cut flow for <survey>_DATA_ALL_1' table in a sauron log,
    or None if it is not there.

    Sauron logs this table again for each FITOPT data file and each CUT_SYSTEMATICS variant (e.g. c in
    [-0.4, 0.4]); the first one per survey is the nominal data with the nominal cuts."""
    import re
    lines = pathlib.Path(log_path).read_text().splitlines()
    starts = [i for i, ln in enumerate(lines) if f"Cut flow for {survey}_DATA_ALL_1 " in ln]
    if not starts:
        return None
    rows = []
    # Table rows look like: "<stage text>  <N lost>  <N remaining>  <% remaining> [spec-Ia columns]"
    row_re = re.compile(r"^\s*(.+?)\s+(-?\d+)\s+(\d+)\s+(\d+\.\d%|n/a)")
    for ln in lines[starts[0] + 2:]:  # skip the header line and the column-name line
        m = row_re.match(ln)
        if not m:
            break
        rows.append((m.group(1).strip(), int(m.group(3))))
    return rows or None


def _pick_cut_flow_row(rows, how):
    """Pick N remaining for one table row from sauron's cut-flow stages (see CUT_FLOW_ROWS)."""
    stages = [s for s, _ in rows]
    if how == "first":
        return rows[0][1] if stages[0] == "Before cuts" else None
    z_idx = next((i for i, s in enumerate(stages) if s.endswith("(fit z range)")), None)
    if how == "last_cut":
        return rows[z_idx - 1][1] if z_idx else None
    if how == "z":
        return rows[z_idx][1] if z_idx is not None else None
    if how == "scone":
        return next((n for s, n in rows if s.endswith("(fit)") and "SCONE" in s), None)
    return None


def _cut_flow_macros(output_dir):
    r"""\NLC<SURVEY><suffix> for every row of the cut-flow table, plus \CutFlowTable and \CutFlowTableRows."""
    log_path = pathlib.Path(output_dir) / CUT_FLOW_LOG
    lines = ["% Cut flow: data SNe remaining after each cut (cumulative).",
             "% Total/Initial Candidates are entered by hand in latex_results.MANUAL_CUT_FLOW (from SNANA);",
             f"% the rest are read from sauron's logged cut-flow table in {CUT_FLOW_LOG}."]
    parsed = {}
    if log_path.exists():
        mtime = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(log_path)))
        lines.append(f"% {CUT_FLOW_LOG} last modified {mtime}")
        for survey in CUT_FLOW_SURVEYS:
            parsed[survey] = _parse_cut_flow_log(log_path, survey)
            if parsed[survey] is None:
                lines.append(f"% WARNING: no cut-flow table for {survey} in {CUT_FLOW_LOG}")
    else:
        print(f"Cut-flow log {log_path} not found: re-run figure 10 to create it")
        lines.append(f"% WARNING: {CUT_FLOW_LOG} not found (re-run figure 10); only the SNANA rows are written")

    table_rows = []
    for label, suffix, how in CUT_FLOW_ROWS:
        cells = [label]
        for survey in CUT_FLOW_SURVEYS:
            if how == "manual":
                n = MANUAL_CUT_FLOW[suffix].get(survey)
            else:
                n = _pick_cut_flow_row(parsed[survey], how) if parsed.get(survey) else None
            if n is None:
                cells.append("--")
                continue
            lines.append(f"\\newcommand{{\\NLC{survey}{suffix}}}{{{n:,}}}")
            cells.append(f"\\NLC{survey}{suffix}")
        table_rows.append(" & ".join(cells) + r" \\")
    rows_macro = "\n  ".join(table_rows)
    table = ("\\begin{tabular}{l" + "r" * len(CUT_FLOW_SURVEYS) + "}\n  \\hline\n  Cut & "
             + " & ".join(CUT_FLOW_SURVEYS) + " \\\\\n  \\hline\n  " + rows_macro + "\n  \\hline\n\\end{tabular}")
    lines += [f"\\newcommand{{\\CutFlowTableRows}}{{\n  {rows_macro}}}",
              f"\\newcommand{{\\CutFlowTable}}{{{table}}}", ""]
    return lines


# Spectroscopically confirmed sample (figure_XX): true vs. predicted SNe Ia per redshift bin, from the CSVs it writes.
SPEC_CONFIRMED_CSV = "spec_confirmed_CC_decontamination_{survey}.csv"
SPEC_CONFIRMED_SURVEYS = ["DES", "SDSS"]


def _spec_confirmed_macros(output_dir):
    r"""\SpecConfirmedTable and \SpecConfirmedTableRows: true and sauron-predicted SNe Ia per redshift bin, DES and SDSS
    side by side. The surveys have different redshift bins, so each has its own redshift column and the shorter one is
    padded with empty cells. The last row is the total."""
    columns, lines = [], ["% Spectroscopically confirmed SNe (Ia + CC): spectroscopic vs. predicted SNe Ia per redshift bin.",
                          "% Predicted: after the cuts, the SCONE cut and the bias correction. DES and SDSS bins differ, so",
                          "% the two halves of a row are not the same redshift."]
    for survey in SPEC_CONFIRMED_SURVEYS:
        csv_path = pathlib.Path(output_dir) / SPEC_CONFIRMED_CSV.format(survey=survey)
        if not csv_path.exists():
            print(f"Skipping spec-confirmed table in LaTeX results: {csv_path.name} not found (run figure XX)")
            return []
        df = pd.read_csv(csv_path)
        lines.append(f"% From {csv_path.name} (last modified "
                     f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(csv_path)))})")
        edges = np.append(df["z_lo"], df["z_hi"].iloc[-1])
        dec = 2 if np.allclose(edges, np.round(edges, 2)) else 3
        columns.append(([f"${r.z_lo:.{dec}f}$--${r.z_hi:.{dec}f}$ & {r.N_Ia_true:.0f} & {r.N_Ia_pred:.1f}"
                         for r in df.itertuples()],
                        f"Total & {df['N_Ia_true'].sum():.0f} & {df['N_Ia_pred'].sum():.1f}"))
    n_rows = max(len(rows) for rows, _ in columns)
    body = [" & ".join(rows[i] if i < len(rows) else " & & " for rows, _ in columns) + r" \\" for i in range(n_rows)]
    body += [r"\hline", " & ".join(total for _, total in columns) + r" \\"]
    rows_macro = "\n  ".join(body)
    header = " & ".join(f"$z$ & Spectroscopic {s} Ia & Sauron predicted {s} Ia" for s in SPEC_CONFIRMED_SURVEYS) + r" \\"
    table = ("\\begin{tabular}{" + "lrr" * len(columns) + "}\n  \\hline\\hline\n  " + header + "\n  \\hline\n  "
             + rows_macro + "\n  \\hline\\hline\n\\end{tabular}")
    return lines + [f"\\newcommand{{\\SpecConfirmedTableRows}}{{\n  {rows_macro}}}",
                    f"\\newcommand{{\\SpecConfirmedTable}}{{{table}}}", ""]


# Figure 15 (binned DTD): mean over the prompt realizations, from the summary that fig_14_15_combined writes.
BINNED_DTD_SUMMARY = "fig_14_15_combined_summary.csv"
BINNED_DTD_SAMPLES = [("Roman", "Roman"), ("Roman + DES + SDSS", "RomanDESSDSS")]  # (sample in the csv, macro tag)
BINNED_DTD_BINS = ["Prompt", "Intermediate", "Delayed"]  # in order of delay time


def _binned_dtd_macros(output_dir):
    r"""\BinnedDTD<bin><sample> (value and error) and \BinnedDTD<bin>Pct<sample> (percentage error) for figure 15."""
    csv_path = pathlib.Path(output_dir) / BINNED_DTD_SUMMARY
    if not csv_path.exists():
        print(f"Skipping {BINNED_DTD_SUMMARY} in LaTeX results: file not found")
        return []
    df = pd.read_csv(csv_path)
    df = df[df["figure"] == 15]
    lines = [f"% Figure 15, binned DTD, from {BINNED_DTD_SUMMARY} (last modified "
             f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(csv_path)))})",
             "% Value: mean over the realizations. Error: typical error of ONE realization (median reported stat + sys),",
             "% not the error on the mean. Pct macros: that error / the value. Units: SNe / Msun / Gyr."]
    for sample, tag in BINNED_DTD_SAMPLES:
        rows = df[df["sample"] == sample]
        if len(rows) != len(BINNED_DTD_BINS):
            raise ValueError(f"{csv_path}: expected {len(BINNED_DTD_BINS)} delay bins for {sample}, got {len(rows)}")
        for name, (_, row) in zip(BINNED_DTD_BINS, rows.iterrows()):
            value, err = float(row["mean"]), float(row["median_reported_error"])
            if not (np.isfinite(err) and err > 0):
                raise ValueError(f"{csv_path}: no reported error for {sample}, {row['delay_bin']} Gyr; re-run "
                                 "fig_14_15_combined")
            exponent = int(np.floor(np.log10(value)))
            norm = 10.0**exponent
            pct = 100 * err / value
            lines += [f"% {sample}, {name.lower()} bin ({row['delay_bin']} Gyr), {int(row['n_realizations'])} realizations",
                      f"\\newcommand{{\\BinnedDTD{name}{tag}}}"
                      f"{{$({value / norm:.2f} \\pm {err / norm:.2f}) \\times 10^{{{exponent}}}$}}",
                      f"\\newcommand{{\\BinnedDTD{name}Pct{tag}}}{{{pct:.{0 if pct >= 9.95 else 1}f}\\%}}"]
    return lines + [""]


def _prompt_fraction_pct_macros(output_dir):
    r"""\PromptFPPct<sample> and \PromptEtaPct<sample>: percentage errors on f_P and eta_Ia in figure 14
    (fig14_roman_vs_combined), to one decimal. Same samples and definition of the error as the figure 15 macros."""
    csv_path = pathlib.Path(output_dir) / BINNED_DTD_SUMMARY
    if not csv_path.exists():
        return []  # _binned_dtd_macros reports the missing file
    df = pd.read_csv(csv_path)
    df = df[df["figure"] == 14]
    lines = [f"% Figure 14, prompt-fraction DTD fit, from {BINNED_DTD_SUMMARY} (last modified "
             f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(csv_path)))})",
             "% Percentage error: typical error of ONE realization (median reported stat + sys) / mean over the",
             "% realizations, not the error on the mean."]
    for sample, tag in BINNED_DTD_SAMPLES:
        for name, quantity in (("FP", "f_P"), ("Eta", "eta_Ia_x1e4")):
            rows = df[(df["sample"] == sample) & (df["quantity"] == quantity)]
            if len(rows) != 1:
                raise ValueError(f"{csv_path}: expected one figure 14 row for {sample} {quantity}, got {len(rows)}")
            row = rows.iloc[0]
            pct = 100 * float(row["median_reported_error"]) / float(row["mean"])
            if not (np.isfinite(pct) and pct > 0):
                raise ValueError(f"{csv_path}: no reported error for {sample} {quantity}; re-run fig_14_15_combined")
            lines += [f"% {sample}, {quantity.removesuffix('_x1e4')}, {int(row['n_realizations'])} realizations",
                      f"\\newcommand{{\\Prompt{name}Pct{tag}}}{{{pct:.1f}\\%}}"]
    return lines + [""]


def _archive_previous(path):
    """Keep the previous results file: rename paper_results.txt to paper_results_<YYYY-MM-DD_HHMM>.txt, using
    the time it was written (its modification time). Adds _2, _3, ... if that name is already taken."""
    path = pathlib.Path(path)
    if not path.exists():
        return None
    stamp = time.strftime("%Y-%m-%d_%H%M", time.localtime(os.path.getmtime(path)))
    archived = path.with_name(f"{path.stem}_{stamp}{path.suffix}")
    n = 2
    while archived.exists():
        archived = path.with_name(f"{path.stem}_{stamp}_{n}{path.suffix}")
        n += 1
    path.rename(archived)
    print(f"Moved previous {path.name} to {archived.name}")
    return archived


def write_latex_results(output_dir, sn_counts=None, prob_thresh=0.5, path=None):
    """Write \\newcommand definitions for every significant result to a text file that Overleaf can \\input.

    output_dir : folder holding the per-figure result CSVs; the file is written there as paper_results.txt
        unless path is given.
    sn_counts : optional {survey: number of data SNe passing cuts and PROB_SCONE > prob_thresh}.
    Uses whichever result CSVs exist, so it reflects the latest run of each figure."""
    output_dir = pathlib.Path(output_dir)
    path = output_dir / LATEX_RESULTS_FILENAME if path is None else pathlib.Path(path)
    lines = ["% Auto-generated by latex_results.write_latex_results() on "
             f"{time.strftime('%Y-%m-%d %H:%M')}. Do not edit by hand.",
             f"% Use in Overleaf with \\input{{{path.name}}} in the preamble.", ""]

    if sn_counts:
        lines.append(f"% Data SNe passing cuts and PROB_SCONE > {prob_thresh}")
        for survey, n in sn_counts.items():
            lines.append(f"\\newcommand{{\\NSN{_macro_part(survey)}}}{{{n:,}}}")
        lines.append(f"\\newcommand{{\\NSNTotal}}{{{sum(sn_counts.values()):,}}}")
        lines.append("")
    else:
        lines += ["% SN counts unavailable", ""]

    lines += _cut_flow_macros(output_dir)
    lines += _spec_confirmed_macros(output_dir)

    for csv_name, prefix, params in LATEX_RESULT_SOURCES:
        csv_path = output_dir / csv_name
        if not csv_path.exists():
            print(f"Skipping {csv_name} in LaTeX results: file not found")
            continue
        df = pd.read_csv(csv_path)
        lines.append(f"% From {csv_name} (last modified "
                     f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(csv_path)))})")
        for _, row in df.iterrows():
            tag = _macro_part(row["survey"])
            if "csfr" in df.columns and pd.notna(row.get("csfr")):
                tag += _macro_part(row["csfr"])
            for col, (name, symbol) in params.items():
                if col not in df.columns:
                    continue
                stat = row.get(f"{col}_stat_error", np.nan)
                total = row.get(f"{col}_error", np.nan)
                where = f"{row['survey']}{', ' + str(row['csfr']) if 'csfr' in df.columns else ''}"
                if not (np.isfinite(stat) and np.isfinite(total)):
                    lines.append(f"% WARNING: missing stat and/or total uncertainty for {col} ({where})")
                elif stat > total:
                    lines.append(f"% WARNING: stat error > total error for {col} ({where}); sys not shown")
                text = format_latex_result(symbol, row[col], stat, total)
                lines.append(f"\\newcommand{{\\{prefix}{name}{tag}}}{{{text}}}")
            if "reduced_chi_squared" in df.columns and np.isfinite(row["reduced_chi_squared"]):
                lines.append(f"\\newcommand{{\\{prefix}RedChiSq{tag}}}{{{row['reduced_chi_squared']:.2f}}}")
        if "csfr" in df.columns:
            lines += _csfr_combined_macros(df, prefix, params)
            if csv_name in LATEX_TABLE_SOURCES:
                lines += _csfr_table_macros(df, *LATEX_TABLE_SOURCES[csv_name])
        lines.append("")

    lines += _prompt_fraction_pct_macros(output_dir)
    lines += _binned_dtd_macros(output_dir)

    _archive_previous(path)
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"Wrote LaTeX results to {path}")
    return path
