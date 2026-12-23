"""Area and time normalization of the DES and SDSS rate simulations.

Why this exists
---------------
sauron turns a supernova count into a rate by comparing the data with a simulation
(SNANA) that generated SNe at a known rate over an assumed sky area (SOLID_ANGLE) and
time span (GENRANGE_PEAKMJD).  The measured rate is only right if the simulated sky x
time matches the real survey's.  AREA_FRAC multiplies sauron's predicted counts
(runner.py, ``eff_ij *= area_frac``), so

    AREA_FRAC = (real effective sky x time) / (simulated effective sky x time)
    measured rate  ∝  1 / AREA_FRAC

This module computes that factor for DES and SDSS from the simulations and data the
master config points to, writes every number to a CSV, and draws a four-panel figure:

    top row    : sky   (left DES, right SDSS)
    bottom row : time  (left DES, right SDSS)

DES (area only)
    Each simulated SN is put on one of the SIMLIB positions, chosen with equal
    probability, and inherits the real observations at that spot.  Positions in chip
    gaps or poorly covered corners almost never yield a detection, so the simulated
    live area is

        A_sim = SOLID_ANGLE x f_det,
        f_det = mean over positions of (detected / generated)
                / the same at fully covered positions ("plateau").

    The real live area is Lasker et al.'s 22.9 deg^2 (dead CCDs, CCD borders, masked
    pixels and field overlaps removed).  AREA_FRAC = 22.9 / A_sim.  Lasker's own
    0.826 = 22.9 / 27.75 would double count the chip gaps (our sim already loses
    them) and the dead CCDs (our SIMLIB has no positions on them).
    f_det depends on what counts as "detected"; we report it at SNANA detection
    (FLAG_ACCEPT) and after the analysis cuts, and the spread is the systematic.

SDSS (area and time)
    * masking: Dilday et al. 2010 remove 2% of the area (bright stars, variables): 0.98
    * area: data and sim are cut to Dilday's RA range (-51 to 57 deg), where the real
      sky is 0.08277 sr.  The sim generated SNe for SOLID_ANGLE = 0.08 sr spread over
      RA -60 to 60, so only the fraction of generated SNe inside the cut counts.
      Factor = 0.08277 / (0.08 x that fraction).
    * time: each SDSS SIMLIB position holds one season of observations, but SNe are
      generated in all three seasons, so ~2/3 land on a position that is not observed
      at their peak.  The real sky is observed every season.  Factor = real exposure
      (sum over seasons of window length x efficiency on positions observed that
      season) / exposure the sim implies (GENRANGE_PEAKMJD span x overall efficiency).
    AREA_FRAC = 0.98 x area x time.

Run standalone (from the repo root, with the sauron env):
    python plotting_scripts/area_normalization.py
or through run_all_fig_scripts.py:  python plotting_scripts/run_all_fig_scripts.py area
"""
import hashlib
import os
import pathlib
import pickle
import re
import sys

import numpy as np
import pandas as pd
import yaml
from matplotlib import pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from config_loader import load_config  # noqa: E402  (resolves PARENT_CONFIG)

# ----------------------------------------------------------------------------------
# External numbers (not measurable from our files)
# ----------------------------------------------------------------------------------
# Lasker et al. 2019, Sec. 3.2: DES-SN live area after each loss (deg^2).
LASKER_NOMINAL_DEG2 = 27.753   # active CCD pixel area of the 10 fields, no losses
LASKER_LIVE_DEG2 = 22.912      # after dead CCDs, CCD borders, masked pixels, field overlap
DES_DEAD_CCDS = (2, 31, 61)

# Dilday et al. 2010 (ApJ 713, 1026), Secs. 2, 3.1 and 5.1.
DILDAY_RA_RANGE = (-51.0, 57.0)    # calibration-star RA range used for the rate (deg)
SDSS_DEC_HALF_WIDTH = 1.258        # Stripe 82 spans -1.258 < Dec < 1.258 (deg)
DILDAY_MASK_FRAC = 0.98            # masking of bright stars and old variables

DEG2_PER_SR = (180.0 / np.pi) ** 2

# ----------------------------------------------------------------------------------
# Plot style (validated reference palette: slot 1 blue = simulation, slot 2 orange = data)
# ----------------------------------------------------------------------------------
SIM_COLOR = "#257de0"
SIM2_COLOR = "#00b894"      # second simulation series (SDSS "all positions")
DATA_COLOR = "#f47230"
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
# one-hue sequential ramp (light -> dark) for detection efficiency
EFF_CMAP = LinearSegmentedColormap.from_list(
    "eff_blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

CACHE_DIR = REPO / "plotting_scripts" / "output" / "area_normalization_cache"


# ==================================================================================
# Reading helpers
# ==================================================================================
def _cached(name, path, builder):
    """Cache an expensive parse, keyed by the source file's path and modification time."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    # stable across runs (Python's built-in hash of strings is not)
    digest = hashlib.md5(f"{name}|{path}|{os.path.getmtime(path)}".encode()).hexdigest()[:12]
    key = f"{name.split('|')[0]}_{digest}.pkl"
    f = CACHE_DIR / key
    if f.exists():
        return pd.read_pickle(f)
    out = builder()
    out.to_pickle(f)
    return out


def _first_path(entry):
    """Config PATH entries may be a string or a list of strings."""
    p = entry["PATH"]
    return p[0] if isinstance(p, list) else p


def read_sim_readme(dump_path):
    """SOLID_ANGLE (sr), GENRANGE_PEAKMJD and SIMLIB_FILE exactly as SNANA used them.
    SNANA writes <version>.README next to <version>.DUMP.gz."""
    readme = pathlib.Path(str(dump_path).replace(".DUMP.gz", ".README"))
    out = {}
    for line in open(readme):
        for key in ("SOLID_ANGLE", "GENRANGE_PEAKMJD", "SIMLIB_FILE"):
            m = re.match(rf"\s*{key}:\s+(.+?)\s*$", line)
            if m and key not in out:
                out[key] = m.group(1).split()
    return dict(solid_angle_sr=float(out["SOLID_ANGLE"][0]),
                peakmjd_range=(float(out["GENRANGE_PEAKMJD"][0]), float(out["GENRANGE_PEAKMJD"][1])),
                simlib=os.path.expandvars(out["SIMLIB_FILE"][0]))


def parse_simlib(path):
    """One row per SIMLIB position (LIBID): RA, DEC, FIELD, CCDNUM, number of epochs
    and the distinct integer MJDs it was observed on."""
    def build():
        rows, cur = [], None
        for line in open(path):
            if line.startswith("S:"):
                cur["mjds"].add(int(float(line.split()[1])))
                cur["nS"] += 1
                continue
            if line.startswith("LIBID:"):
                cur = dict(LIBID=int(line.split()[1]), nS=0, mjds=set())
                rows.append(cur)
                continue
            if cur is None:
                continue
            for key, name in (("RA", "RA"), ("DECL", "DEC"), ("DEC", "DEC"), ("FIELD", "FIELD"), ("CCDNUM", "CCDNUM")):
                m = re.search(rf"(?<![\w_]){key}: *(\S+)", line)
                if m and name not in cur:
                    cur[name] = m.group(1)
        t = pd.DataFrame(rows)
        for c in ("RA", "DEC", "CCDNUM"):
            if c in t:
                t[c] = pd.to_numeric(t[c], errors="coerce")
        t["mjds"] = [np.array(sorted(s), dtype=np.int32) for s in t.mjds]
        return t.set_index("LIBID")
    return _cached("simlib", path, build)


def read_snana_table(path, columns):
    """Read selected columns of a SNANA DUMP or FITRES file (rows start with 'SN:')."""
    def build():
        want = set(columns)
        df = pd.read_csv(path, sep=r"\s+", comment="#", low_memory=False,
                         usecols=lambda c: c in want or c.startswith("PROB_SCONE") or c == "VARNAMES:")
        if "VARNAMES:" in df:
            df = df[df["VARNAMES:"] == "SN:"].drop(columns="VARNAMES:")
        for c in df.columns:
            if c != "FIELD":
                df[c] = pd.to_numeric(df[c], errors="coerce")
        return df.reset_index(drop=True)
    return _cached("table|" + ",".join(sorted(columns)), path, build)


def apply_cuts(df, cuts):
    """Apply a config CUTS block ({'x1': '-3, 3', ...}) to a FITRES table."""
    keep = np.ones(len(df), bool)
    for col, rng in (cuts or {}).items():
        lo, hi = [float(x) for x in str(rng).split(",")]
        keep &= df[col].between(lo, hi).values
    return df[keep]


def scone_column(df):
    cols = [c for c in df.columns if c.startswith("PROB_SCONE")]
    return cols[0] if cols else None


def wrap_ra(ra):
    """RA in (-180, 180] so Stripe 82 is contiguous."""
    return (np.asarray(ra, float) + 180.0) % 360.0 - 180.0


def seasons_from_mjds(mjds, min_gap=60):
    """Split a set of MJDs into observing seasons separated by gaps > min_gap days."""
    m = np.unique(np.asarray(mjds))
    breaks = np.where(np.diff(m) > min_gap)[0]
    starts = np.r_[m[0], m[breaks + 1]]
    ends = np.r_[m[breaks], m[-1]]
    return list(zip(starts.astype(float), ends.astype(float)))


def season_index(mjd, seasons, pad=0.0):
    """Index of the season containing each MJD (-1 if none)."""
    mjd = np.asarray(mjd, float)
    out = np.full(len(mjd), -1)
    for i, (a, b) in enumerate(seasons):
        out[(mjd >= a - pad) & (mjd <= b + pad)] = i
    return out


def tangent_plane(ra, dec, ra0, dec0):
    """Gnomonic projection (deg) about (ra0, dec0)."""
    r, d, r0, d0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(r - r0)
    u = np.cos(d) * np.sin(r - r0) / c
    v = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(r - r0)) / c
    return np.degrees(u), np.degrees(v)


# ==================================================================================
# DES
# ==================================================================================
def des_numbers(cfg):
    des = cfg["DES"]
    dump_path = _first_path(des["DUMP_IA"])
    info = read_sim_readme(dump_path)
    lib = parse_simlib(info["simlib"]).copy()
    dump = read_snana_table(dump_path, ["GENTYPE", "LIBID", "PEAKMJD", "FLAG_ACCEPT", "GENZ"])
    sim = read_snana_table(_first_path(des["SIM_IA"]),
                           ["SIM_LIBID", "SIM_PEAKMJD", "SIM_GENTYPE", "x1", "c", "FITPROB", "zHD"])
    data = read_snana_table(_first_path(des["DATA_ALL"]), ["PKMJD", "x1", "c", "FITPROB", "zHD", "RA", "DEC"])

    sa_deg2 = info["solid_angle_sr"] * DEG2_PER_SR
    zlo, zhi = des["FIT_OPTIONS"]["MIN_Z"], des["FIT_OPTIONS"]["MAX_Z"]

    # analysis selection: config cuts + SCONE > 0.5 (+ redshift range for the time panel)
    sim_cut = apply_cuts(sim, des.get("CUTS"))
    data_cut = apply_cuts(data, des.get("CUTS"))
    ps, pd_ = scone_column(sim_cut), scone_column(data_cut)
    sim_sel = sim_cut[sim_cut[ps] > 0.5] if ps else sim_cut
    data_sel = data_cut[data_cut[pd_] > 0.5] if pd_ else data_cut

    # ---- per-position efficiency --------------------------------------------------
    g = dump.groupby("LIBID")
    lib["gen"] = g.size()
    lib["det"] = g.FLAG_ACCEPT.sum()                                  # SNANA detection
    lib["sel_lc"] = sim_cut.groupby("SIM_LIBID").size()               # after LC cuts
    lib["sel"] = sim_sel.groupby("SIM_LIBID").size()                  # after LC cuts + SCONE
    lib = lib.fillna({"det": 0, "sel_lc": 0, "sel": 0})

    # coverage of each position relative to the field's well-covered positions; field
    # overlaps (two fields' epochs) sit above 1.05
    lib["cov"] = lib.nS / lib.groupby("FIELD").nS.transform(lambda x: x.quantile(0.9))
    overlap = lib["cov"] > 1.05

    def f_det(col, overlap_once=False):
        eff = lib[col] / lib.gen
        if overlap_once:
            # count overlap positions once (Lasker counts overlap sky once)
            plateau = eff[(lib["cov"] >= 0.9) & ~overlap].groupby(lib.FIELD).mean()
            x = eff / lib.FIELD.map(plateau)
            return (x[~overlap].sum() + overlap.sum()) / len(lib)
        plateau = eff[lib["cov"] >= 0.9].groupby(lib.FIELD).mean()
        return eff.sum() / lib.FIELD.map(plateau).sum()

    # ---- area the SIMLIB positions represent (informational; cancels in the factor) --
    centres = lib.groupby("FIELD")[["RA", "DEC"]].median()
    u = np.zeros(len(lib)); v = np.zeros(len(lib))
    for fld, (ra0, dec0) in centres.iterrows():
        m = (lib.FIELD == fld).values
        u[m], v[m] = tangent_plane(lib.RA.values[m], lib.DEC.values[m], ra0, dec0)
    lib["u"], lib["v"] = u, v
    r_in = 0.8   # deg; well inside the focal plane, no dead CCD there
    n_in = (np.hypot(u, v) < r_in).sum()
    density = n_in / (np.pi * r_in**2 * len(centres))
    represented = len(lib) / density

    # ---- seasons: is every position observed in every season? -------------------------
    seasons = seasons_from_mjds(np.concatenate(lib.mjds.values))
    n_seasons_obs = np.array([len(set(season_index(m, seasons)) - {-1}) for m in lib.mjds])

    rows = dict(
        des_solid_angle_sr=info["solid_angle_sr"],
        des_solid_angle_deg2=sa_deg2,
        des_n_positions=len(lib),
        des_positions_on_dead_ccds=int(lib.CCDNUM.isin(DES_DEAD_CCDS).sum()),
        des_position_density_per_deg2=density,
        des_area_represented_deg2=represented,
        des_n_seasons=len(seasons),
        des_frac_positions_all_seasons=float((n_seasons_obs == len(seasons)).mean()),
        des_lasker_live_deg2=LASKER_LIVE_DEG2,
        des_lasker_factor=LASKER_LIVE_DEG2 / LASKER_NOMINAL_DEG2,
    )
    for label, col in (("detect", "det"), ("lccuts", "sel_lc"), ("lccuts_scone", "sel")):
        for once in (False, True):
            tag = label + ("_overlap_once" if once else "")
            f = f_det(col, once)
            rows[f"des_fdet_{tag}"] = f
            rows[f"des_live_sim_deg2_{tag}"] = sa_deg2 * f
            rows[f"des_area_frac_{tag}"] = LASKER_LIVE_DEG2 / (sa_deg2 * f)
    rows["des_effective_detected_deg2"] = represented * rows["des_fdet_detect"]
    rows["des_area_frac_nominal"] = rows["des_area_frac_detect"]

    plot = dict(lib=lib, dump=dump, sim_sel=sim_sel[sim_sel.zHD.between(zlo, zhi)],
                data_sel=data_sel[data_sel.zHD.between(zlo, zhi)], seasons=seasons, info=info)
    return rows, plot


# ==================================================================================
# SDSS
# ==================================================================================
def sdss_numbers(cfg):
    sd = cfg["SDSS"]
    dump_path = _first_path(sd["DUMP_ALL"])
    info = read_sim_readme(dump_path)
    lib = parse_simlib(info["simlib"]).copy()
    ia_vals = sd["DUMP_ALL"].get("IA_VALS", [1])
    dump = read_snana_table(dump_path, ["GENTYPE", "LIBID", "PEAKMJD", "GENZ", "RA"])
    dump = dump[dump.GENTYPE.isin(ia_vals)]
    sim = read_snana_table(_first_path(sd["SIM_ALL"]),
                           ["SIM_LIBID", "SIM_PEAKMJD", "SIM_GENTYPE", "SIM_ZCMB", "x1", "c", "FITPROB", "zHD", "RA"])
    sim = sim[sim.SIM_GENTYPE.isin(sd["SIM_ALL"].get("IA_VALS", [1]))]
    data = read_snana_table(_first_path(sd["DATA_ALL"]), ["PKMJD", "x1", "c", "FITPROB", "zHD", "RA", "DEC"])
    zlo, zhi = sd["FIT_OPTIONS"]["MIN_Z"], sd["FIT_OPTIONS"]["MAX_Z"]

    sim_cut = apply_cuts(sim, sd.get("CUTS"))
    data_cut = apply_cuts(data, sd.get("CUTS"))
    ps, pd_ = scone_column(sim_cut), scone_column(data_cut)
    sim_sel = sim_cut[sim_cut[ps] > 0.5] if ps else sim_cut
    data_sel = data_cut[data_cut[pd_] > 0.5] if pd_ else data_cut

    ra_lo, ra_hi = DILDAY_RA_RANGE
    in_ra = lambda ra: (wrap_ra(ra) >= ra_lo) & (wrap_ra(ra) <= ra_hi)

    # ---- area --------------------------------------------------------------------
    # real sky inside the RA cut: dRA (rad) x (sin dec_max - sin dec_min)
    real_sr = np.radians(ra_hi - ra_lo) * 2 * np.sin(np.radians(SDSS_DEC_HALF_WIDTH))
    frac_gen_in_ra = float(in_ra(dump.RA).mean())        # share of generated SNe inside the cut
    sim_sr_in_ra = info["solid_angle_sr"] * frac_gen_in_ra
    area_factor = real_sr / sim_sr_in_ra

    # ---- edges: why the RA cut (sim vs data outside it, scaled on the inside) -----------
    zs = sim_sel.zHD.between(zlo, zhi); zd = data_sel.zHD.between(zlo, zhi)
    s_in = (in_ra(sim_sel.RA) & zs).sum(); d_in = (in_ra(data_sel.RA) & zd).sum()
    scale = d_in / s_in
    xs, xd = wrap_ra(sim_sel.RA), wrap_ra(data_sel.RA)
    edge = dict(west_pred=((xs < ra_lo) & zs).sum() * scale, west_obs=int(((xd < ra_lo) & zd).sum()),
                east_pred=((xs > ra_hi) & zs).sum() * scale, east_obs=int(((xd > ra_hi) & zd).sum()))

    # ---- time --------------------------------------------------------------------
    # generation windows: the sim only generates peaks in these (clustered peak dates)
    windows = seasons_from_mjds(np.floor(dump.PEAKMJD.values).astype(int), min_gap=30)
    win_years = np.array([b - a for a, b in windows]) / 365.25
    # season of each SIMLIB position = the season holding most of its epochs
    lib_seasons = seasons_from_mjds(np.concatenate(lib.mjds.values))
    lib["season"] = [np.bincount(season_index(m, lib_seasons) + 1, minlength=len(lib_seasons) + 1)[1:].argmax()
                     for m in lib.mjds]
    n_multi = int(sum(len(set(season_index(m, lib_seasons)) - {-1}) > 1 for m in lib.mjds))

    d = dump[in_ra(dump.RA) & dump.GENZ.between(zlo, zhi)]
    s = sim_sel[in_ra(sim_sel.RA) & sim_sel.SIM_ZCMB.between(zlo, zhi)]
    d_win, d_lib = season_index(d.PEAKMJD, windows), d.LIBID.map(lib.season).values
    s_win, s_lib = season_index(s.SIM_PEAKMJD, windows), s.SIM_LIBID.map(lib.season).values
    # efficiency on positions observed in the season of the SN's peak
    eff_matched = np.array([((s_win == i) & (s_lib == i)).sum() / ((d_win == i) & (d_lib == i)).sum()
                            for i in range(len(windows))])
    eff_all = len(s) / len(d)
    t_sim = (info["peakmjd_range"][1] - info["peakmjd_range"][0]) / 365.25
    real_exposure = float(win_years @ eff_matched)          # yr, every position observed every season
    sim_exposure = t_sim * eff_all                          # yr the sim's normalization implies
    time_factor = real_exposure / sim_exposure

    rows = dict(
        sdss_solid_angle_sr=info["solid_angle_sr"],
        sdss_frac_generated_in_dilday_ra=frac_gen_in_ra,
        sdss_sim_sr_in_ra=sim_sr_in_ra,
        sdss_real_sr_in_ra=real_sr,
        sdss_area_factor=area_factor,
        sdss_mask_frac=DILDAY_MASK_FRAC,
        sdss_n_positions=len(lib),
        sdss_positions_multi_season=n_multi,
        sdss_frac_sim_ia_on_unobserved_season=1 - float((d_win == d_lib).mean()),
        sdss_gen_window_days="/".join(f"{a:.0f}-{b:.0f}" for a, b in windows),
        sdss_eff_matched=" / ".join(f"{e:.4f}" for e in eff_matched),
        sdss_eff_all=eff_all,
        sdss_sim_time_yr=t_sim,
        sdss_real_exposure_yr=real_exposure,
        sdss_sim_exposure_yr=sim_exposure,
        sdss_time_factor=time_factor,
        sdss_area_frac_total=DILDAY_MASK_FRAC * area_factor * time_factor,
        sdss_west_edge_pred=edge["west_pred"], sdss_west_edge_obs=edge["west_obs"],
        sdss_east_edge_pred=edge["east_pred"], sdss_east_edge_obs=edge["east_obs"],
    )
    plot = dict(lib=lib, dump=dump[dump.GENZ.between(zlo, zhi)], sim_sel=sim_sel[zs], data_sel=data_sel[zd],
                windows=windows, info=info)
    return rows, plot


# ==================================================================================
# Figure
# ==================================================================================
def _style(ax):
    ax.tick_params(colors=INK2, labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)


def _season_strips(fig, subspec, spans, height_ratios=(2.2, 1.0)):
    """Columns of (efficiency, data) axes, one column per season, widths ∝ season length."""
    widths = [b - a for a, b in spans]
    gs = gridspec.GridSpecFromSubplotSpec(2, len(spans), subplot_spec=subspec, width_ratios=widths,
                                          height_ratios=height_ratios, wspace=0.06, hspace=0.08)
    top = [fig.add_subplot(gs[0, i]) for i in range(len(spans))]
    bot = [fig.add_subplot(gs[1, i], sharex=top[i]) for i in range(len(spans))]
    for i, (a, b) in enumerate(spans):
        for ax in (top[i], bot[i]):
            _style(ax)
            ax.set_xlim(a, b)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            if i:
                ax.tick_params(labelleft=False)
                ax.spines["left"].set_visible(False)
        top[i].tick_params(labelbottom=False)
        mid = int(round((a + b) / 2 / 10) * 10)
        bot[i].set_xticks([mid])
    for ax in top[1:]:
        ax.sharey(top[0])
    for ax in bot[1:]:
        ax.sharey(bot[0])
    return top, bot


def _time_panel(fig, subspec, spans, series, data_mjd, sim_mjd, ylabel_eff, title, shade=None, step=10):
    """Efficiency vs peak date (top strip) and data/sim peak-date counts (bottom strip)."""
    top, bot = _season_strips(fig, subspec, spans)
    edges = np.arange(np.floor(spans[0][0] / step) * step, spans[-1][1] + step, step)
    centres = (edges[1:] + edges[:-1]) / 2
    hd = np.histogram(data_mjd, edges)[0]
    hs = np.histogram(sim_mjd, edges)[0] * len(data_mjd) / max(len(sim_mjd), 1)
    for i, (a, b) in enumerate(spans):
        for (a2, b2) in (shade or []):
            for ax in (top[i], bot[i]):
                ax.axvspan(a2, b2, color=SHADE, lw=0, zorder=0)
        for (num, den, color, ls, label) in series:
            hn = np.histogram(num, edges)[0]; hg = np.histogram(den, edges)[0]
            eff = np.where(hg > 0, hn / np.maximum(hg, 1), np.nan)
            top[i].plot(centres, eff, color=color, lw=2, ls=ls, label=label if i == 0 else None)
        bot[i].bar(centres, hd, width=step * 0.85, color=DATA_COLOR, lw=0, label="data" if i == 0 else None)
        bot[i].plot(centres, hs, color=SIM_COLOR, lw=2, label="sim (scaled to data)" if i == 0 else None)
    # the first column carries the legends, which spill over the next columns: draw it on top
    for ax in (top[0], bot[0]):
        ax.set_zorder(5)
    top[0].set_ylabel(ylabel_eff, color=INK2, fontsize=8)
    bot[0].set_ylabel(f"SNe / {step} d", color=INK2, fontsize=8)
    top[0].set_ylim(0, 1.35 * np.nanmax([l.get_ydata() for a in top for l in a.lines]))
    bot[0].set_ylim(0, 1.45 * max(hd.max(), np.nanmax(hs)))
    top[0].set_title(title, loc="left", fontsize=10, color=INK)
    for ax in (top[0], bot[0]):
        ax.legend(fontsize=7, loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="none",
                  framealpha=0.9)
    bot[len(spans) // 2].set_xlabel("Peak date (MJD)", color=INK2, fontsize=8)
    return top, bot


def make_figure(des_rows, des_plot, sdss_rows, sdss_plot, outpath):
    fig = plt.figure(figsize=(13, 10))
    outer = gridspec.GridSpec(2, 2, figure=fig, width_ratios=(1, 1.15), height_ratios=(1.25, 1),
                              wspace=0.32, hspace=0.85)

    # ---------------- DES sky: SIMLIB positions on the pooled focal plane -------------
    lib = des_plot["lib"]
    eff = lib.det / lib.gen
    plateau = eff[lib["cov"] >= 0.9].groupby(lib.FIELD).mean()
    rel = (eff / lib.FIELD.map(plateau)).clip(0, 1)
    ax = fig.add_subplot(outer[0, 0]); _style(ax)
    sc = ax.scatter(lib.u, lib.v, c=rel, s=3, cmap=EFF_CMAP, vmin=0, vmax=1, lw=0, rasterized=True)
    # dead CCDs: no SIMLIB positions there; mark their centres from the neighbouring CCDs
    cen = lib.groupby("CCDNUM")[["u", "v"]].median()
    dead = {2: (cen.loc[1] + cen.loc[3]) / 2, 61: (cen.loc[60] + cen.loc[62]) / 2,
            31: cen.loc[30] + (cen.loc[30] - cen.loc[29])}
    label_at = {2: (0.75, 1.18), 61: (0.75, -1.18), 31: (1.2, 0.55)}
    for k, p in dead.items():
        ax.annotate(f"dead CCD {k}\n(no positions)", (p.u, p.v), xytext=label_at[k], ha="center", va="center",
                    fontsize=6.5, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.set_aspect("equal"); ax.set_xlim(-1.3, 1.45); ax.set_ylim(-1.3, 1.3)
    ax.set_xlabel("Δ RA (deg, tangent plane)", color=INK2, fontsize=8)
    ax.set_ylabel("Δ Dec (deg)", color=INK2, fontsize=8)
    ax.set_title("DES sky: 10,000 SIMLIB positions, all 10 fields overlaid", loc="left", fontsize=10, color=INK)
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("detected / generated, relative to fully covered positions", color=INK2, fontsize=7)
    cb.ax.tick_params(labelsize=7, colors=INK2); cb.outline.set_visible(False)
    r = des_rows
    ax.text(0.0, -0.13,
            f"SOLID_ANGLE: {r['des_solid_angle_deg2']:.1f} deg$^2$ of SNe generated\n"
            f"positions represent {r['des_area_represented_deg2']:.1f} deg$^2$ (gaps incl., dead CCDs excl.)\n"
            f"effectively detected: $f_{{det}}$ = {r['des_fdet_detect']:.3f}\n"
            f"sim live area {r['des_solid_angle_deg2']:.1f} × {r['des_fdet_detect']:.3f} = "
            f"{r['des_live_sim_deg2_detect']:.1f} deg$^2$\n"
            f"Lasker live area {LASKER_LIVE_DEG2:.1f} deg$^2$ → factor {r['des_area_frac_detect']:.3f}\n"
            f"(after cuts: {r['des_area_frac_lccuts']:.3f}–{r['des_area_frac_lccuts_scone_overlap_once']:.3f})",
            fontsize=7.5, color=INK, va="top", ha="left", transform=ax.transAxes)

    # ---------------- SDSS sky: the two ends of Stripe 82 ------------------------------
    slib, ssel, sdat = sdss_plot["lib"], sdss_plot["sim_sel"], sdss_plot["data_sel"]
    gen = sdss_plot["dump"].groupby("LIBID").size()
    sel = ssel.groupby("SIM_LIBID").size().reindex(gen.index).fillna(0)
    seff = (sel / gen)
    x = wrap_ra(slib.RA)
    inner = (x > DILDAY_RA_RANGE[0] + 5) & (x < DILDAY_RA_RANGE[1] - 5)
    srel = (seff.reindex(slib.index) / seff.reindex(slib.index)[inner].median()).clip(0, 1)
    gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], wspace=0.08)
    rs = sdss_rows
    for j, (lo, hi, side) in enumerate(((-62, -40, "west"), (44, 62, "east"))):
        ax = fig.add_subplot(gs[0, j]); _style(ax)
        cut = DILDAY_RA_RANGE[0] if side == "west" else DILDAY_RA_RANGE[1]
        ax.axvspan(lo, cut, color=SHADE, lw=0, zorder=0) if side == "west" else ax.axvspan(cut, hi, color=SHADE, lw=0, zorder=0)
        ax.scatter(x, slib.DEC, c=srel, s=10, cmap=EFF_CMAP, vmin=0, vmax=1, lw=0, rasterized=True,
                   label="SIMLIB positions\n(colour as DES panel,\nrelative to RA -46..52)")
        dx = wrap_ra(sdat.RA)
        ax.scatter(dx, sdat.DEC, s=18, color=DATA_COLOR, edgecolor="white", lw=0.8, label="data SNe Ia", zorder=3)
        ax.axvline(cut, color=INK2, lw=1, ls="--")
        ax.set_xlim(lo, hi); ax.set_ylim(-1.45, 1.45)
        ax.set_xlabel("RA (deg)", color=INK2, fontsize=8)
        pred, obs = rs[f"sdss_{side}_edge_pred"], rs[f"sdss_{side}_edge_obs"]
        ax.text(0.03 if side == "west" else 0.97, 0.03, f"outside cut:\nsim {pred:.0f}, data {obs}",
                transform=ax.transAxes, fontsize=7, color=INK, ha="left" if side == "west" else "right", va="bottom")
        if j == 0:
            ax.set_ylabel("Dec (deg)", color=INK2, fontsize=8)
            ax.set_title("SDSS sky: the ends of Stripe 82 (shaded = outside Dilday RA cut)",
                         loc="left", fontsize=10, color=INK)
            ax.legend(fontsize=7, loc="upper left", frameon=True, facecolor="white", edgecolor="none",
                      framealpha=0.9)
        else:
            ax.tick_params(labelleft=False)
            ax.text(1.0, -0.13,
                    f"sim: {rs['sdss_solid_angle_sr']:.3f} sr × {rs['sdss_frac_generated_in_dilday_ra']:.3f} in cut"
                    f" = {rs['sdss_sim_sr_in_ra']:.4f} sr\n"
                    f"real sky in cut: {rs['sdss_real_sr_in_ra']:.5f} sr → area factor {rs['sdss_area_factor']:.3f}\n"
                    f"masking {rs['sdss_mask_frac']:.2f} × area × time {rs['sdss_time_factor']:.3f}"
                    f" = {rs['sdss_area_frac_total']:.3f}",
                    transform=ax.transAxes, fontsize=7.5, color=INK, ha="right", va="top")

    # ---------------- DES time ------------------------------------------------------
    dd = des_plot["dump"]; dsel = des_plot["sim_sel"]
    _time_panel(fig, outer[1, 0], des_plot["seasons"],
                series=[(dsel.SIM_PEAKMJD.values, dd.PEAKMJD.values, SIM_COLOR, "-", "sim: selected / generated")],
                data_mjd=des_plot["data_sel"].PKMJD.values, sim_mjd=dsel.SIM_PEAKMJD.values,
                ylabel_eff="efficiency",
                # positions missing a season are barely covered edges/gaps (already in f_det)
                title=f"DES time: no time factor\n{100 * des_rows['des_frac_positions_all_seasons']:.0f}% of "
                      f"positions see all {des_rows['des_n_seasons']} seasons; the rest are\nbarely covered "
                      f"edges, already in $f_{{det}}$")

    # ---------------- SDSS time -----------------------------------------------------
    sd = sdss_plot["dump"]; ss = sdss_plot["sim_sel"]; slib = sdss_plot["lib"]
    windows = sdss_plot["windows"]
    sd_m = season_index(sd.PEAKMJD, windows) == sd.LIBID.map(slib.season).values
    ss_m = season_index(ss.SIM_PEAKMJD, windows) == ss.SIM_LIBID.map(slib.season).values
    spans = [(a - 25, b + 25) for a, b in windows]
    _time_panel(fig, outer[1, 1], spans,
                series=[(ss.SIM_PEAKMJD.values[ss_m], sd.PEAKMJD.values[sd_m], SIM_COLOR, "-",
                         "sim, positions observed\nin the peak's season"),
                        (ss.SIM_PEAKMJD.values, sd.PEAKMJD.values, SIM2_COLOR, "--", "sim, all positions")],
                data_mjd=sdss_plot["data_sel"].PKMJD.values, sim_mjd=ss.SIM_PEAKMJD.values,
                ylabel_eff="efficiency", shade=windows,
                title=f"SDSS time: each position is observed in one season only\n"
                      f"real / sim exposure = {rs['sdss_real_exposure_yr']:.3f} / {rs['sdss_sim_exposure_yr']:.3f} yr"
                      f" = {rs['sdss_time_factor']:.3f}   (shaded: generation windows)")

    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ==================================================================================
# Entry point
# ==================================================================================
def make_area_normalization_figure(config_path, fig_dir, out_dir):
    """Compute all DES/SDSS normalization numbers, write them to
    <out_dir>/area_normalization_numbers.csv and draw <fig_dir>/area_normalization.png."""
    cfg = load_config(str(config_path))
    des_rows, des_plot = des_numbers(cfg)
    sdss_rows, sdss_plot = sdss_numbers(cfg)
    rows = {**des_rows, **sdss_rows}
    os.makedirs(out_dir, exist_ok=True); os.makedirs(fig_dir, exist_ok=True)
    pd.Series(rows, name="value").to_csv(pathlib.Path(out_dir) / "area_normalization_numbers.csv",
                                         header=True, index_label="quantity")
    for k, v in rows.items():
        print(f"{k:45s} {v:.5g}" if isinstance(v, (float, np.floating)) else f"{k:45s} {v}")
    make_figure(des_rows, des_plot, sdss_rows, sdss_plot, pathlib.Path(fig_dir) / "area_normalization.png")
    return rows


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default=str(REPO / "tests/test_configs/test_config_DES_SDSS_master.yml"))
    p.add_argument("--fig-dir", default=str(REPO / "plotting_scripts/generated_figures_fresh"))
    p.add_argument("--out-dir", default=str(REPO / "plotting_scripts/output"))
    a = p.parse_args()
    make_area_normalization_figure(a.config, a.fig_dir, a.out_dir)
