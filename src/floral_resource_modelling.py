"""
floral_resource_modelling.py
============================
Floral resource models at species, habitat, and landscape levels.

Public API
----------
accumulate_gdd                  : vectorised cumulative GDD series
flowering_dates_GDD_model       : DOY of flowering start / end via GDD (two-stage)
floral_resource_plant_curve     : daily production curve for one plant
generate_annual_curves          : 366-element wrapper around plant curve
floral_resource_habitat_curve   : aggregate to habitat level
floral_resource_landscape_curve : aggregate to landscape level
get_plant_data                  : fetch all parameters for one plant
get_flowering_dates             : resolve DOY from phen table or GDD model
print_prediction_quality        : colour-coded RMSE/MAE/n/reliability summary
"""

import calendar

import numpy as np
import pandas as pd

from env_utils import (
    PEAK_START_FRACTION,
    PEAK_END_FRACTION,
    UNRELIABLE_LABELS,
    find_habitat_file,
    read_habitat_composition,
    prod_model_data_readin,
    dens_model_data_readin,
    phen_model_data_readin,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Daily production below this threshold (mg/m²) is considered zero-flowering.
PRESENCE_THRESHOLD_MG_M2 = 0.002


# ---------------------------------------------------------------------------
# GDD accumulation - public, numpy-accelerated
# ---------------------------------------------------------------------------

def accumulate_gdd(mean_temp_year, base_temp, max_temp=None):
    """
    Vectorised cumulative GDD computation.

    Parameters
    ----------
    mean_temp_year : array-like
        Daily mean temperatures (length 365 or 366).
    base_temp : float
        Lower thermal threshold.
    max_temp : float or None
        Upper thermal threshold. Days with mean temperature above this
        contribute ZERO GDD for that day (true suppression, not capping --
        a 35°C day does not count as "however many degrees above base_temp
        max_temp is", it counts as a day the plant's development effectively
        paused). None means no suppression (used for flowering-start models,
        which were fitted without an upper threshold).

    Returns
    -------
    gdd : np.ndarray, same length as input
    """
    t = np.asarray(mean_temp_year, dtype=float)
    daily = np.clip(t - base_temp, 0, None)
    if max_temp is not None:
        daily[t > max_temp] = 0.0
    return np.cumsum(daily)


# ---------------------------------------------------------------------------
# GDD phenology model
# ---------------------------------------------------------------------------

def flowering_dates_GDD_model(mean_temp_year, base_temp_start, GDD_start,
                               base_temp_duration, max_temp_duration, GDD_duration,
                               SPGDD=-1, EPGDD=-1,
                               peak_start_fraction=None, peak_end_fraction=None):
    """
    Compute DOY of flowering start, end, peak-start and peak-end via GDD.

    Two independent stages, matching how the underlying models were fitted:

    1. Flowering START: GDD accumulated from day 1 of the year, base
       *base_temp_start*, no heat suppression. First day cumulative GDD
       reaches *GDD_start*.
    2. Flowering END: GDD accumulated from the predicted START day onward
       (not from day 1 -- this is the key difference from a naive single-stage
       model), base *base_temp_duration*, suppressed above *max_temp_duration* if set.
       First day this second accumulation reaches *GDD_duration*.

    When a threshold is not reached within the year the last DOY of the year
    is used as a silent fallback (no warning raised; use get_gdd_fallback_report
    in the notebook to inspect these cases explicitly).

    Parameters
    ----------
    mean_temp_year : array-like
        Daily mean temperatures (length 365 or 366).
    base_temp_start : float
        Tbase for the onset (flowering-start) model.
    GDD_start : float
        Cumulative GDD threshold for flowering start, from day 1.
    base_temp_duration : float
        Tbase for the duration (flowering-end) model.
    max_temp_duration : float or None
        Tupper for the duration model. None means unsuppressed.
    GDD_duration : float
        Cumulative GDD threshold for flowering end, accumulated from the
        predicted start day (not from day 1).
    SPGDD, EPGDD : float
        Cumulative GDD thresholds for peak start / end, on the SAME
        (start-anchored) accumulation as GDD_start. Pass -1 (the default) to fall
        through to *peak_start_fraction* / *peak_end_fraction* instead.
    peak_start_fraction, peak_end_fraction : float or None
        Per-species override for where the peak phase falls, as a fraction
        of flowering length (e.g. 0.275 means the peak starts 27.5% of the
        way through flowering). Only used when SPGDD/EPGDD are -1. Pass
        None (the default) to fall through to the module-level
        PEAK_START_FRACTION / PEAK_END_FRACTION constants -- i.e. there are
        three layers, tried in order: a fitted GDD threshold (SPGDD/EPGDD),
        then a per-species fraction (this parameter, e.g. from an optional
        column in the phenology input file), then the global default
        fraction, calculated as the mean across Jachuła et al.'s field
        observations.

    Returns
    -------
    Fstart_DOY, Fend_DOY, F_len,
    Fstartpeak_DOY, Fendpeak_DOY, Fpeak_len : int
    """
    doy_max = len(mean_temp_year)

    # --- Stage 1: flowering start, from day 1, no suppression ---------------
    gdd_start = accumulate_gdd(mean_temp_year, base_temp_start, None)

    def _first_doy_exceeding(gdd_series, threshold, fallback_doy):
        if threshold is None or threshold == -1:
            return fallback_doy
        idx = np.searchsorted(gdd_series, threshold, side="left")   # "left": exact-match day counts as reached, not the day after
        return int(idx) + 1 if idx < len(gdd_series) else fallback_doy

    Fstart_DOY = _first_doy_exceeding(gdd_start, GDD_start, 1)

    # --- Stage 2: flowering end, accumulated FROM Fstart_DOY, suppression allowed
    if GDD_duration is None:
        Fend_DOY = doy_max
    else:
        temp_from_start = np.asarray(mean_temp_year, dtype=float)[Fstart_DOY - 1:]
        gdd_duration = accumulate_gdd(temp_from_start, base_temp_duration, max_temp_duration)
        offset = _first_doy_exceeding(gdd_duration, GDD_duration, len(temp_from_start))
        Fend_DOY = min(Fstart_DOY - 1 + offset, doy_max)

    F_len = max(Fend_DOY - Fstart_DOY, 0)

    # --- Peak dates, on the start-anchored (stage 1) accumulation, matching
    # the original model's convention. Three-layer fallback: a fitted GDD
    # threshold (SPGDD/EPGDD) takes priority if given; otherwise a
    # per-species fraction (peak_start_fraction/peak_end_fraction, e.g. from
    # an optional phenology-file column) is used if given; otherwise the
    # global default fraction (PEAK_START_FRACTION/PEAK_END_FRACTION). -----
    if SPGDD != -1:
        Fstartpeak_DOY = _first_doy_exceeding(gdd_start, SPGDD, Fstart_DOY)
    else:
        _psf = peak_start_fraction if peak_start_fraction is not None else PEAK_START_FRACTION
        # round(), not floor(): flooring each phase's share down to whole
        # days could make Beginning/End's daily rate exceed Peak's for
        # certain window lengths even under the default 15/70/15 split -
        # concretely, a 7-day window with the 0.275/0.725 defaults floors
        # to Beginning=1/Peak=5/End=1, and 15% concentrated into 1 day
        # (rate 0.15) comes out higher than 70% spread over 5 days (rate
        # 0.14) - a biologically backwards result (shoulders outproducing
        # the peak) that's really just a rounding artifact, not a real
        # phenological signal. Checked exhaustively across every window
        # length from 2 to 365 days: round() has zero such inversions
        # under the current defaults, against exactly one for floor() (the
        # 7-day case above). The +1e-9 still guards against binary
        # floating-point imprecision landing a value that should sit
        # exactly on a rounding boundary just under it.
        Fstartpeak_DOY = round(_psf * F_len + 1e-9) + Fstart_DOY

    if EPGDD != -1:
        Fendpeak_DOY = _first_doy_exceeding(gdd_start, EPGDD, doy_max - 5)
    else:
        _pef = peak_end_fraction if peak_end_fraction is not None else PEAK_END_FRACTION
        # Anchored at Fend_DOY using the "after peak" fraction (1 - _pef),
        # not at Fstart_DOY using _pef directly. These are mathematically
        # different when _pef is a non-integer multiple of 1/F_len:
        # round(F_len - _pef*F_len) and F_len - round(_pef*F_len) differ by 1
        # in general, which would silently break Beginning/End symmetry
        # whenever the two fractions were complementary (_pef == 1 - _psf,
        # the common/intended case, e.g. the 0.275/0.725 defaults or a
        # per-species pair like 0.1/0.9) - End would end up one day longer
        # than Beginning even though both were meant to be the same
        # fraction of F_len. Computing it this way instead applies the
        # exact same round() convention to End's own fraction that
        # Fstartpeak_DOY above already applies to Beginning's, so the two
        # match exactly whenever the input fractions are complementary.
        Fend_len_ = round((1 - _pef) * F_len + 1e-9)
        Fendpeak_DOY = Fend_DOY - Fend_len_

    Fpeak_len = max(Fendpeak_DOY - Fstartpeak_DOY, 0)

    return Fstart_DOY, Fend_DOY, F_len, Fstartpeak_DOY, Fendpeak_DOY, Fpeak_len


# ---------------------------------------------------------------------------
# Data fetchers
# ---------------------------------------------------------------------------

def get_plant_data(plant, df_plants_all, prod, dens, phen):
    """
    Fetch all modelling parameters for one plant.

    Refuses (ok=False) if RELIABILITY_start or RELIABILITY_end is in
    UNRELIABLE_LABELS ({"no_data", "unreliable_bimodal", "unreliable_poor_fit",
    "unreliable_unstable_selection"}) -- these mean the underlying phenology
    fit isn't trustworthy enough to predict from, not just "no data at all".
    "assumed_default" and "low_confidence" still predict, with the caveat
    visible via print_prediction_quality().

    A species with every production resource unknown (NaN, from a -1
    sentinel in the raw CSV) never reaches this function at all - it's
    excluded from df_plants_all itself by load_project_data(), the same
    way a missing density or an unreliable phenology fit already is. A
    species with *some* resources known and others unknown does reach
    here, and is allowed through with the unknown resource(s) masked to
    0.0 - production_warning below names which ones, so that's visible
    to the person running the simulation rather than silently treated as
    a confirmed zero.

    Returns
    -------
    resource_levels, flo_density, base_temp_start, base_temp_duration, max_temp_duration,
    GDD_start, GDD_duration, reliability_start, reliability_end,
    peak_start_fraction, peak_end_fraction, ok, message, production_warning
    peak_start_fraction, peak_end_fraction : float or None
        Per-species override for peak timing, from optional
        PEAK_START_FRACTION/PEAK_END_FRACTION columns in the phenology
        input file. None if absent -- see phen_model_data_readin.
    ok : bool - False if any required data are missing or unreliable.
    production_warning : str or None
        Set when one or more resources were masked to 0.0 because they
        were never measured for this species (as opposed to a confirmed
        zero) - None when every resource present is a real, known value.
    """
    _fail = (None,) * 12 + (False,)

    if plant not in df_plants_all["plant"].values:
        return *_fail, "Plant not in plant database."

    plant_no = int(df_plants_all.loc[df_plants_all["plant"] == plant, "plant_no"].iloc[0])

    # Production is always looked up by PlantNo from the shared file
    if plant_no not in prod.index:
        return *_fail, "Missing production data (not in production_per_floral_unit.csv)."

    prow = prod.loc[plant_no]
    unknown = [name for name, col in
               (("pollen", "Pollen_ug"), ("nectar", "Nectar_ug"), ("sugar", "Sugar_ug"))
               if pd.isna(prow[col])]
    production_warning = None
    if unknown:
        production_warning = (
            f"{'/'.join(unknown)} production was never measured for '{plant}' "
            f"(as opposed to a confirmed zero) - treated as 0 in this run.")

    resource_levels = prod_model_data_readin(plant_no, prod)

    if plant_no not in dens.index:
        return *_fail, "Missing density data (not in floral_unit_density.csv)."
    flo_density = dens_model_data_readin(plant_no, dens)

    if plant_no not in phen.index:
        return *_fail, "Phenology data missing."

    (base_temp_start, GDD_start, base_temp_duration, max_temp_duration, GDD_duration,
     reliability_start, reliability_end,
     peak_start_fraction, peak_end_fraction) = phen_model_data_readin(plant_no, phen)

    if GDD_start is None or reliability_start in UNRELIABLE_LABELS:
        return *_fail, (f"Flowering-start prediction for '{plant}' is not reliable "
                         f"enough to use ({reliability_start}). See "
                         f"Data/Input_data/Supplementary_GDD_modelling_results.xlsx for why.")
    if GDD_duration is None or reliability_end in UNRELIABLE_LABELS:
        return *_fail, (f"Flowering-end prediction for '{plant}' is not reliable "
                         f"enough to use ({reliability_end}). See "
                         f"Data/Input_data/Supplementary_GDD_modelling_results.xlsx for why.")

    return (resource_levels, flo_density, base_temp_start, base_temp_duration, max_temp_duration,
            GDD_start, GDD_duration, reliability_start, reliability_end,
            peak_start_fraction, peak_end_fraction, True, "", production_warning)


# ---------------------------------------------------------------------------
# Prediction quality reporting
# ---------------------------------------------------------------------------

#: Colour per reliability label, for print_prediction_quality()'s HTML output.
_RELIABILITY_COLORS = {
    "reliable":         "#2e7d32",   # green
    "low_confidence":   "#e69138",   # amber
    "assumed_default":  "#8e63ce",   # purple -- distinct from low_confidence:
                                       # this means "no real fit was possible,
                                       # using a literature default", not
                                       # "had a fit but it's shaky"
    "unreliable_bimodal":            "#c62828",   # red
    "unreliable_poor_fit":           "#c62828",
    "unreliable_no_valid_fit":       "#c62828",
    "unreliable_unstable_selection": "#c62828",
    "no_data":                       "#c62828",
}


def print_prediction_quality(plant, plant_no, phen, year_doys=None, is_observed=False,
                              production_warning=None):
    """
    Print per-plant flowering-date info after simulation.

    Two modes:
    - GDD model (is_observed=False, default): reliability tiers for the
      start/end model, from `phen`.
    - Observed phenology (is_observed=True): dates came directly from the
      user's uploaded file, bypassing the GDD model entirely, so there's no
      model reliability to show -- just the plant name and, if available,
      the per-year DOY table read from that file.

    production_warning : str or None
        From get_plant_data() - shown as a visible warning line when set,
        so a species being simulated with one or more resources masked to
        0.0 because they were never measured (not confirmed zero) is
        flagged here rather than silently treated the same as a real,
        known zero.
    """
    if is_observed:
        rel_line = f"<i>{plant}</i>"
    else:
        if plant_no not in phen.index:
            return
        row = phen.loc[plant_no]
        rs = row.get("RELIABILITY_start", "-")
        re = row.get("RELIABILITY_end",   "-")
        cs = _RELIABILITY_COLORS.get(rs, "#666666")
        ce = _RELIABILITY_COLORS.get(re, "#666666")
        rel_line = (
            f"<i>{plant}</i> - "
            f"<b>Flowering start:</b> <span style='color:{cs};font-weight:bold'>{rs}</span>"
            f" &nbsp;|&nbsp; "
            f"<b>Flowering end:</b> <span style='color:{ce};font-weight:bold'>{re}</span>"
        )

    if year_doys:
        # Per-year DOY table, tucked into a <details> so it doesn't blow up
        # the notebook when there are many plants x many years - collapsed
        # by default, click the summary line to expand.
        rows_html = "".join(
            f"<tr><td style='padding:1px 8px;color:#555'>{yr}</td>"
            f"<td style='padding:1px 8px'>{s}</td>"
            f"<td style='padding:1px 8px'>{e}</td></tr>"
            for yr, s, e in year_doys
        )
        table_html = (
            "<table style='border-collapse:collapse;font-size:0.85em;margin:4px 0 4px 18px'>"
            "<tr style='font-weight:bold;border-bottom:1px solid #ccc'>"
            "<td style='padding:1px 8px'>Year</td>"
            "<td style='padding:1px 8px'>Start DOY</td>"
            "<td style='padding:1px 8px'>End DOY</td></tr>"
            f"{rows_html}</table>"
        )
        hint_text = ("Phenology read from the user's input file - click to show "
                     "DOY for individual years" if is_observed else
                     "Phenology predictions - click to show DOY predictions for individual years")
        hint = f"<br><span style='font-size:0.85em;color:#888'>{hint_text}</span>"
        doy_block = f"<details><summary>{rel_line}{hint}</summary>{table_html}</details>"
    else:
        doy_block = f"<div>{rel_line}</div>"

    if production_warning:
        doy_block += (
            "<div style='font-size:0.85em;color:#9a3412;margin:1px 0 1px 0'>"
            f"⚠ {production_warning}</div>")

    try:
        from IPython.display import display, HTML
        display(HTML(
            f"<div style='font-size:0.9em;margin:1px 0 2px 0'>{doy_block}</div>"))
    except ImportError:
        import re as _re
        strip = lambda s: _re.sub("<[^<]+?>", "", s)
        print(strip(rel_line))
        if production_warning:
            print(f"  WARNING: {production_warning}")
        if year_doys:
            print(f"  {'Year':<6}{'Start DOY':<12}{'End DOY':<10}")
            for yr, s, e in year_doys:
                print(f"  {yr:<6}{s:<12}{e:<10}")



# ---------------------------------------------------------------------------
# Flowering date resolver (observed dates → temperature CSV)
# ---------------------------------------------------------------------------

def get_flowering_dates(plant, year, phen_dates, temp_data,
                        base_temp_start, base_temp_duration, max_temp_duration, GDD_start, GDD_duration,
                        peak_start_fraction=None, peak_end_fraction=None):
    """
    Return (Fstart_DOY, Fend_DOY, Fstartpeak_DOY, Fendpeak_DOY).

    Data source priority:
    1. Observed phenology dates (phen_dates CSV) -- peak dates come directly
       from that file's own Fstartpeak_DOY/Fendpeak_DOY columns; the
       peak_start_fraction/peak_end_fraction arguments below are not used
       in this branch, since real observed peak dates are already more
       specific than a fraction-based estimate.
    2. Temperature CSV (GDD model applied) -- populated either from a
       user-uploaded file or from fetch_openmeteo_temperature (ERA5-Land),
       both of which produce the same Day/Month/Year/TempMean shape.

    Parameters
    ----------
    peak_start_fraction, peak_end_fraction : float or None
        Per-species override for where the peak phase falls, as a fraction
        of flowering length -- passed through to flowering_dates_GDD_model
        (see there for the full three-layer fallback it's part of). Only
        affects the GDD-modelled branch (2); ignored when observed
        phenology dates are used (branch 1).

    Returns (None, None, None, None) if no usable data are available.
    """
    _missing = (None, None, None, None)

    # 1. Observed phenology dates
    if phen_dates is not None and not phen_dates.empty:
        sub = phen_dates[(phen_dates["Plant"] == plant) & (phen_dates["Year"] == year)]
        if not sub.empty:
            row = sub.iloc[0]
            return (int(row["Fstart_DOY"]), int(row["Fend_DOY"]),
                    int(row["Fstartpeak_DOY"]), int(row["Fendpeak_DOY"]))
        return _missing

    # 2. Temperature CSV
    if temp_data is None or temp_data.empty:
        raise ValueError(
            "No temperature data available: neither observed phenology dates "
            "nor a temperature source (upload or Open-Meteo fetch) were "
            "provided. Did Step 1 complete successfully?")
    mean_temp = temp_data[temp_data["Year"] == year]["TempMean"].tolist()

    Fstart, Fend, F_len, Fstartpeak, Fendpeak, Fpeak_len = flowering_dates_GDD_model(
        mean_temp, base_temp_start, GDD_start, base_temp_duration, max_temp_duration, GDD_duration,
        -1, -1, peak_start_fraction, peak_end_fraction)

    return Fstart, Fend, Fstartpeak, Fendpeak


def get_gdd_fallback_report(plants, YRS, df_plants_all, prod, dens, phen, temp_data):
    """
    Return list of (plant, year, stage, threshold_required, threshold_reached)
    for all plant-years where a GDD threshold was not reached within the year.
    *stage* is "onset" or "duration" -- the two stages are independent, so
    either (or both) can fall back separately.

    Only meaningful when temp_data is not None (Temperature CSV mode).

    Parameters
    ----------
    plants : list[str]
    YRS : list[int]
    df_plants_all, prod, dens, phen : DataFrames
    temp_data : pd.DataFrame or None

    Returns
    -------
    fallbacks : list[tuple]
    """
    if temp_data is None:
        return []

    fallbacks = []
    for plant in plants:
        result = get_plant_data(plant, df_plants_all, prod, dens, phen)
        (_, _, base_t_start, base_t_end, max_t_end, sgdd, egdd_duration, _, _, _, _, ok, _, _) = result
        if not ok:
            continue
        for year in YRS:
            mean_temp = temp_data[temp_data["Year"] == year]["TempMean"].tolist()
            if not mean_temp:
                continue

            gdd_onset = accumulate_gdd(mean_temp, base_t_start, None)
            if gdd_onset[-1] < sgdd:
                fallbacks.append((plant, year, "onset", sgdd, round(float(gdd_onset[-1]), 1)))
                continue   # can't evaluate duration fallback without a real start day

            idx = np.searchsorted(gdd_onset, sgdd, side="left")
            fstart_doy = int(idx) + 1 if idx < len(gdd_onset) else 1
            temp_from_start = np.asarray(mean_temp, dtype=float)[fstart_doy - 1:]
            gdd_duration = accumulate_gdd(temp_from_start, base_t_end, max_t_end)
            if gdd_duration[-1] < egdd_duration:
                fallbacks.append((plant, year, "duration", egdd_duration, round(float(gdd_duration[-1]), 1)))
    return fallbacks


# ---------------------------------------------------------------------------
# Species-level production curve
# ---------------------------------------------------------------------------

def floral_resource_plant_curve(year, Fstart_DOY, Fend_DOY,
                                 Fstartpeak_DOY, Fendpeak_DOY,
                                 resource_levels, flo_density,
                                 resource_distribution):
    """
    Build daily pollen / nectar / sugar production curves for one plant-year.

    Parameters
    ----------
    year : int
    Fstart_DOY, Fend_DOY : int
    Fstartpeak_DOY, Fendpeak_DOY : int
    resource_levels : [float, float, float]   [pollen_ug, nectar_ug, sugar_ug]
    flo_density : float   Floral units per m².
    resource_distribution : [float, float, float]
        Target SHARE of total seasonal production for the [beginning, peak,
        end] phases -- e.g. [15, 70, 15] or [0.15, 0.70, 0.15] (automatically
        normalised to sum to 1, so either scale gives the same result).
        This directly implements the f term of Equation 1 (Jachuła et al.
        2021): with the tool's defaults, 70% of a plant's total seasonal
        production falls in the peak phase and 15% each in the beginning
        and end phases, regardless of how long each phase actually turns
        out to be -- the daily rate within a phase is that phase's target
        share spread evenly across its own length, not a fixed rate
        multiplier. This guarantees the daily curve sums to the full
        nominal total (resource_levels x flo_density), except in the edge
        case of a phase with zero length (e.g. an extremely short
        flowering window), where that phase's share can't be realised and
        is dropped rather than divided by zero.

    Returns
    -------
    pollen_curve, nectar_curve, sugar_curve : list[float], length = DOYmax
    """
    doy_max = 366 if calendar.isleap(year) else 365

    pollen_ug, nectar_ug, sugar_ug = resource_levels
    pollen_m2 = round(pollen_ug / 1000 * flo_density, 4)
    nectar_m2 = round(nectar_ug / 1000 * flo_density, 4)
    sugar_m2  = round(sugar_ug  / 1000 * flo_density, 4)

    F_len          = max(Fend_DOY - Fstart_DOY, 1)
    Fbeginning_len = max(Fstartpeak_DOY - Fstart_DOY, 0)
    Fpeak_len      = max(Fendpeak_DOY - Fstartpeak_DOY, 0)
    Fend_len       = max(F_len - Fbeginning_len - Fpeak_len, 0)
    phase_lens     = [Fbeginning_len, Fpeak_len, Fend_len]

    # Normalise so resource_distribution behaves as target shares (summing
    # to 1) regardless of the raw scale supplied.
    total_share = sum(resource_distribution)
    shares = ([w / total_share for w in resource_distribution]
              if total_share > 0 else [1/3, 1/3, 1/3])

    # Daily rate per phase = its target share spread evenly across that
    # phase's actual length. A zero-length phase can't realise its share --
    # dropped rather than divided by zero (see docstring).
    factors = [shares[i] / phase_lens[i] if phase_lens[i] > 0 else 0.0
               for i in range(3)]

    prodP, prodN, prodS = [], [], []
    for day in range(F_len):
        phase  = 0 if day < Fbeginning_len else (1 if day < Fbeginning_len + Fpeak_len else 2)
        factor = factors[phase]
        prodP.append(factor * pollen_m2)
        prodN.append(factor * nectar_m2)
        prodS.append(factor * sugar_m2)

    prefix = Fstart_DOY - 1
    suffix = max(doy_max - Fstart_DOY - F_len + 1, 0)

    def _build(prod_list):
        curve = [0.0] * prefix + prod_list + [0.0] * suffix
        while len(curve) < doy_max:
            curve.append(0.0)
        return curve[:doy_max]

    return _build(prodP), _build(prodN), _build(prodS)


def generate_annual_curves(year, Fstart_DOY, Fend_DOY, Fstartpeak_DOY, Fendpeak_DOY,
                            resource_levels, flo_density, resource_distribution):
    """Wrapper returning exactly 366-element curves (days 1–366)."""
    pc, nc, sc = floral_resource_plant_curve(
        year, Fstart_DOY, Fend_DOY, Fstartpeak_DOY, Fendpeak_DOY,
        resource_levels, flo_density, resource_distribution)
    while len(pc) < 366:
        pc.append(0.0); nc.append(0.0); sc.append(0.0)
    return pc[:366], nc[:366], sc[:366]


# ---------------------------------------------------------------------------
# Habitat-level aggregation
# ---------------------------------------------------------------------------

def floral_resource_habitat_curve(hab_code, ComboP_years, ComboN_years, ComboS_years,
                                   input_data, debug=False):
    """
    Scale species curves by plant cover fraction and aggregate to habitat level.

    Parameters
    ----------
    hab_code : str
    ComboP_years, ComboN_years, ComboS_years : pd.DataFrame
        Must contain columns 'plant', 'year', 1..366 only (no taxonomy columns).
    input_data : str or Path
    debug : bool

    Returns
    -------
    HabP_years, HabN_years, HabS_years,
    habitat_pollen_curve, habitat_nectar_curve, habitat_sugar_curve
    """
    hab_file_path = find_habitat_file(input_data, hab_code)
    # Species are resolved by PlantNo (names set to the FRC name).
    hab_df = read_habitat_composition(hab_file_path, input_data)

    if debug:
        print(f"\n=== Habitat {hab_code} ===")
        print(f"  {hab_df['Plant'].nunique()} plants  |  "
              f"cover sum: {hab_df['AverageCover'].sum():.1f}%")

    def _process_one(combo_df, resource_name):
        plants = sorted(hab_df["Plant"].unique())
        subset = combo_df[combo_df["plant"].isin(plants)].copy()
        if subset.empty:
            raise ValueError(
                f"No plants from habitat '{hab_code}' found in {resource_name} data.")

        cover_map            = hab_df.set_index("Plant")["AverageCover"].to_dict()
        subset["cover_frac"] = subset["plant"].map(cover_map) / 100.0
        day_cols             = [c for c in subset.columns
                                if c not in ("plant", "year", "cover_frac")]
        subset[day_cols]     = subset[day_cols].multiply(subset["cover_frac"], axis=0)
        subset               = subset.drop(columns="cover_frac").copy()
        subset["hab"]        = hab_code

        agg       = subset.groupby("year")[day_cols].sum().reset_index()
        agg["hab"] = hab_code
        hab_curve = (agg.melt(id_vars=["year", "hab"], var_name="day",
                               value_name=f"{resource_name}_prod_per_m2_habitat")
                        .assign(day=lambda d: d["day"].astype(int)))
        return subset, hab_curve

    HabP, hab_pollen = _process_one(ComboP_years, "pollen")
    HabN, hab_nectar = _process_one(ComboN_years, "nectar")
    HabS, hab_sugar  = _process_one(ComboS_years, "sugar")

    return HabP, HabN, HabS, hab_pollen, hab_nectar, hab_sugar


# ---------------------------------------------------------------------------
# Landscape-level aggregation
# ---------------------------------------------------------------------------

def floral_resource_landscape_curve(plants_habitats_pollen_df,
                                     plants_habitats_nectar_df,
                                     plants_habitats_sugar_df,
                                     df_raster_array_properties,
                                     share_col="share",
                                     debug=False):
    """
    Weight habitat curves by landscape share and aggregate to landscape level.

    Parameters
    ----------
    plants_habitats_pollen_df, _nectar_df, _sugar_df : pd.DataFrame
        Must contain 'plant', 'year', 'hab', day cols only (no taxonomy columns).
    df_raster_array_properties : pd.DataFrame
        Must contain 'hab' and *share_col*.
    share_col : str
    debug : bool

    Returns
    -------
    LandP_years, LandN_years, LandS_years,
    landscape_pollen_curve, landscape_nectar_curve, landscape_sugar_curve
    """
    def _process_one(plants_df, resource_name):
        df = plants_df.copy()
        rp = df_raster_array_properties.copy()

        df["hab"] = df["hab"].astype(str)
        rp["hab"] = rp["hab"].astype(str)

        day_cols = [c for c in df.columns if c not in ("plant", "year", "hab")]
        merged   = df.merge(rp[["hab", share_col]], on="hab", how="left")

        if merged[share_col].isna().any():
            bad = merged.loc[merged[share_col].isna(), "hab"].unique()
            raise ValueError(f"[{resource_name}] No '{share_col}' for habitats: {list(bad)}")

        if merged[share_col].max() > 1.0:
            merged[share_col] = merged[share_col] / 100.0

        merged[day_cols] = merged[day_cols].multiply(merged[share_col], axis=0)
        wide = merged[["plant", "year", "hab", share_col] + day_cols].copy()

        agg = wide.groupby("year")[day_cols].sum().reset_index()
        landscape_curve = (agg.melt(id_vars="year", var_name="day",
                                    value_name=f"{resource_name}_prod_per_m2_landscape")
                              .assign(day=lambda d: d["day"].astype(int)))
        return wide, landscape_curve

    LandP, lc_pollen = _process_one(plants_habitats_pollen_df, "pollen")
    LandN, lc_nectar = _process_one(plants_habitats_nectar_df, "nectar")
    LandS, lc_sugar  = _process_one(plants_habitats_sugar_df,  "sugar")

    if debug:
        print("✅ Landscape aggregation complete.")

    return LandP, LandN, LandS, lc_pollen, lc_nectar, lc_sugar
