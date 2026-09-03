"""
env_utils.py
============
Environment setup, data loading, and low-level data-access helpers.
Jupyter-only.

Public API
----------
load_project_data   : load all input CSVs into a DataDirHolder
phen_model_data_readin, prod_model_data_readin, dens_model_data_readin
find_habitat_file
fetch_openmeteo_temperature
"""

import os
import calendar
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

#: Fraction of flowering duration at which the peak phase starts
#: when peak GDD data are unavailable (SPGDD / EPGDD == -1).
PEAK_START_FRACTION = 0.275
PEAK_END_FRACTION   = 0.725

#: Required CSV files in Input_data/
REQUIRED_INPUT_FILES = [
    "species_lookup.csv",
    "FRC_phenology_input.csv",
    "production_per_floral_unit.csv",
    "floral_unit_density.csv",
    "habitats_list.csv",
]

#: Expected columns per CSV (used for validation)
EXPECTED_COLUMNS = {
    "species_lookup.csv":  {"SPECIES_ID", "SPECIES_NAME", "genus", "family"},
    "FRC_phenology_input.csv": {"PlantNo", "Tbase_start", "GDD_start", "Tbase_duration", "Tupper_duration",
                                      "GDD_duration", "RELIABILITY_start", "RELIABILITY_end"},
    "production_per_floral_unit.csv": {"PlantNo", "Plant", "Pollen_ug", "Nectar_ug", "Sugar_ug"},
    "floral_unit_density.csv": {"PlantNo", "Plant", "Density"},
    "habitats_list.csv":            {"Habitat_code", "Habitat_name", "RGB"},
}


# ---------------------------------------------------------------------------
# DataDirHolder
# ---------------------------------------------------------------------------

class DataDirHolder:
    """Holds paths and loaded DataFrames for one project session."""

    def __init__(self, initial_path):
        self._path        = Path(initial_path)
        self.input_data   = None
        self.output_data  = None
        self.data_loaded  = False
        # Core DataFrames
        self.look         = None
        self.phen         = None
        self.dens         = None
        self.prod         = None
        self.df_plants_all = None
        self.hab_list     = None

    def set(self, p):  self._path = Path(p)
    def get(self):     return self._path


# ---------------------------------------------------------------------------
# Folder setup
# ---------------------------------------------------------------------------

def setup_io_folders(data_dir):
    """
    Resolve Input_data and Output_data paths under *data_dir*.

    Parameters
    ----------
    data_dir : str or Path

    Returns
    -------
    input_data, output_data : Path
    """
    data_dir = Path(data_dir)

    if data_dir.name.lower() in ("input_data", "output_data"):
        base = data_dir.parent
    elif data_dir.name.lower() == "data":
        base = data_dir
    else:
        base = data_dir / "Data"

    input_data  = base / "Input_data"
    output_data = base / "Output_data"

    for folder in (input_data, output_data):
        folder.mkdir(parents=True, exist_ok=True)

    return input_data, output_data


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def validate_input_files(input_folder):
    """Return list of missing required CSV filenames."""
    return [f for f in REQUIRED_INPUT_FILES
            if not (Path(input_folder) / f).exists()]


def validate_csv_columns(df, filename):
    """
    Check that *df* contains all expected columns for *filename*.

    Returns
    -------
    missing : set
        Column names expected but absent.  Empty set = OK.
    """
    expected = EXPECTED_COLUMNS.get(filename, set())
    return expected - set(df.columns)


# ---------------------------------------------------------------------------
# Input data reading
# ---------------------------------------------------------------------------

#: RELIABILITY_start / RELIABILITY_end labels that mean "don't predict for this" --
#: mirrors the labels assigned in the phenology modelling pipeline (notebooks 11/15).
UNRELIABLE_LABELS = {"no_data", "unreliable_bimodal", "unreliable_unstable_selection"}


def read_input_data(input_data):
    """
    Load and clean all required CSV files from *input_data*.

    Parameters
    ----------
    input_data : str or Path

    Returns
    -------
    look, phen, dens, prod, df_plants_all, hab_list : pd.DataFrame
    """
    input_data = Path(input_data)

    # --- Load CSVs -----------------------------------------------------------
    # species_lookup.csv uses SPECIES_ID/SPECIES_NAME (the phenology pipeline's
    # own naming) -- renamed to PlantNo/Plant here so every other function keeps
    # working unchanged. Also contains genus and family, so no separate taxonomy
    # file is needed. One row per SPECIES_ID is kept (subspecies entries share a
    # SPECIES_ID and would otherwise create duplicate index values).
    look = (pd.read_csv(input_data / "species_lookup.csv", encoding="unicode_escape")
              .rename(columns={"SPECIES_ID": "PlantNo", "SPECIES_NAME": "Plant"})
              .drop_duplicates(subset="PlantNo")
              .set_index("PlantNo"))

    # FRC_phenology_input.csv: two-stage schema, filtered to the
    # final curated species list. Separate Tbase for flowering start (GDD_start)
    # and flowering end (Tbase_duration/Tupper_duration/GDD_duration, the latter
    # accumulated FROM the predicted start day, not from Jan 1). No -1
    # sentinel here (unlike the old floral_phenology_GDD.csv) -- missing values
    # are plain NaN, and RELIABILITY_start/RELIABILITY_end flag fit quality;
    # get_plant_data() below is what actually refuses on the unreliable labels.
    phen = pd.read_csv(input_data / "FRC_phenology_input.csv").set_index("PlantNo")

    dens = (pd.read_csv(input_data / "floral_unit_density.csv", sep=";")
              .drop_duplicates(subset=["PlantNo"])
              .set_index("PlantNo"))
    dens = dens[dens["Density"] != -1]

    # -1 in the raw file means "not measured", not a real zero - a literal 0
    # is a confirmed "this species produces none of this resource" and is
    # left untouched. Converting -1 to NaN (rather than the previous
    # `.replace(-1, 0)`) keeps that distinction alive downstream:
    # prod_model_data_readin() already treats NaN as 0.0 for the actual
    # daily-curve computation (a genuinely missing value contributes
    # nothing, same as a confirmed zero would), but get_plant_data() below
    # can now also tell the two apart to raise a warning when it's masking
    # an *unknown* value rather than reporting a *confirmed* one.
    prod = (pd.read_csv(input_data / "production_per_floral_unit.csv", sep=";")
              .drop_duplicates(subset=["PlantNo"])
              .set_index("PlantNo")
              .replace(-1, np.nan))

    # --- Build df_plants_all (plants with complete, usable data) --------------
    dens_plants = set(dens["Plant"])
    phen_idx    = set(phen.index)

    # Taxonomy comes from species_lookup.csv (already indexed by PlantNo).
    # Joined by PlantNo (integer ID), not by species-name string -- a name-based
    # join is vulnerable to case/spelling mismatches across files.
    taxonomy_by_id = look[["genus", "family"]]

    plants_with_no = []
    for plant in prod["Plant"]:
        if plant not in dens_plants:
            continue
        plant_no = dens[dens["Plant"] == plant].index[0]
        # A species needs at least one resource with a confirmed (non-NaN)
        # value to be modellable at all - pollen on its own is enough, and
        # so is nectar+sugar together (the two are always measured as a
        # pair in this dataset; see prod_model_data_readin). A species with
        # every resource unknown has nothing to simulate and is excluded
        # here, the same way a missing density or an unreliable phenology
        # fit already is - not merely warned about at Run time.
        prow = prod.loc[plant_no]
        has_pollen      = pd.notna(prow["Pollen_ug"])
        has_nectar_sugar = pd.notna(prow["Nectar_ug"]) and pd.notna(prow["Sugar_ug"])
        if not (has_pollen or has_nectar_sugar):
            continue
        if plant_no not in phen_idx:
            continue
        row = phen.loc[plant_no]
        has_onset    = pd.notna(row["GDD_start"]) and row["RELIABILITY_start"] not in UNRELIABLE_LABELS
        has_duration = pd.notna(row["GDD_duration"]) and row["RELIABILITY_end"] not in UNRELIABLE_LABELS
        if has_onset and has_duration:
            plants_with_no.append((plant, plant_no))

    df_plants_all = pd.DataFrame(sorted(plants_with_no), columns=["plant", "plant_no"])
    df_plants_all = df_plants_all.merge(taxonomy_by_id, left_on="plant_no", right_index=True, how="left")

    # --- Habitat list (optional) ---------------------------------------------
    hab_list_path = input_data / "habitats_list.csv"
    if hab_list_path.exists():
        hab_list = pd.read_csv(hab_list_path, sep=";")
    else:
        hab_list = pd.DataFrame(columns=list(EXPECTED_COLUMNS["habitats_list.csv"]))

    return look, phen, dens, prod, df_plants_all, hab_list


def diagnose_missing_plants(plant_names, look, prod, dens, phen):
    """
    Explain, for each plant name that isn't usable by the model, exactly
    which required data source is missing or unreliable - rather than a
    single generic "missing data" verdict. Mirrors the same checks used to
    build df_plants_all in read_input_data() (see above), but reports each
    failing condition individually and by name, since a plant can fail more
    than one of them at once.

    Parameters
    ----------
    plant_names : iterable of str
    look, prod, dens, phen : pd.DataFrame
        As returned by read_input_data() / stored on DataDirHolder.

    Returns
    -------
    dict[str, list[tuple[str, str]]]
        Plant name -> list of (category_key, human-readable reason) pairs.
        category_key is one of: "unknown", "no_production", "no_density",
        "no_phenology", "unreliable_start", "unreliable_end" - stable keys
        for grouping/counting, independent of the message wording. A name
        that turns out to be fully usable after all is omitted.
    """
    lookup_by_name = look.reset_index().drop_duplicates(subset="Plant").set_index("Plant")["PlantNo"]
    prod_names = set(prod["Plant"])
    dens_names = set(dens["Plant"])
    phen_idx   = set(phen.index)

    out = {}
    for plant in plant_names:
        reasons = []

        # Resolve a numeric PlantNo however possible, preferring the
        # canonical species_lookup.csv, so we can still check phenology
        # even if e.g. production data is what's missing.
        plant_no = None
        if plant in lookup_by_name.index:
            plant_no = int(lookup_by_name.loc[plant])
        elif plant in prod_names:
            plant_no = int(prod.loc[prod["Plant"] == plant].index[0])
        elif plant in dens_names:
            plant_no = int(dens.loc[dens["Plant"] == plant].index[0])

        if plant_no is None:
            out[plant] = [("unknown",
                          "Unknown plant name - not present in species_lookup.csv "
                          "at all (check spelling, or add it there first).")]
            continue

        if plant not in prod_names:
            reasons.append(("no_production",
                           "No floral resource production data (missing from "
                           "production_per_floral_unit.csv)."))
        if plant not in dens_names:
            reasons.append(("no_density",
                           "No floral unit density data (missing from "
                           "floral_unit_density.csv)."))

        if plant_no not in phen_idx:
            reasons.append(("no_phenology",
                           "No flowering phenology data at all (missing from "
                           "FRC_phenology_input.csv)."))
        else:
            row = phen.loc[plant_no]
            start_ok = pd.notna(row["GDD_start"]) and row["RELIABILITY_start"] not in UNRELIABLE_LABELS
            end_ok   = pd.notna(row["GDD_duration"]) and row["RELIABILITY_end"] not in UNRELIABLE_LABELS
            if not start_ok:
                reasons.append(("unreliable_start",
                               "Flowering-start model missing or too unreliable to "
                               f"use (RELIABILITY_start = {row['RELIABILITY_start']})."))
            if not end_ok:
                reasons.append(("unreliable_end",
                               "Flowering-end model missing or too unreliable to "
                               f"use (RELIABILITY_end = {row['RELIABILITY_end']})."))

        if reasons:
            out[plant] = reasons
    return out


# ---------------------------------------------------------------------------
# High-level loader
# ---------------------------------------------------------------------------

def load_project_data(input_folder):
    """
    Load all project input data into a DataDirHolder.

    Parameters
    ----------
    input_folder : str or Path
        Path that contains (or is a parent of) the Input_data folder.

    Returns
    -------
    holder : DataDirHolder
    """
    input_folder = Path(input_folder)
    holder = DataDirHolder(input_folder)
    holder.input_data, holder.output_data = setup_io_folders(input_folder)

    missing = validate_input_files(holder.input_data)
    if missing:
        print(f"⚠️  Missing input files - some functions will not work: {missing}")
        return holder

    (holder.look, holder.phen, holder.dens,
     holder.prod, holder.df_plants_all, holder.hab_list) = read_input_data(holder.input_data)

    holder.data_loaded = True
    n = len(holder.df_plants_all)
    print(f"✅ Data loaded - {n} plant species with complete data available.")
    return holder


# ---------------------------------------------------------------------------
# Per-plant data accessors
# ---------------------------------------------------------------------------

def phen_model_data_readin(plant_index, phen):
    """
    Return (Tbase_start, GDD_start, Tbase_duration, Tupper_duration, GDD_duration,
    RELIABILITY_start, RELIABILITY_end, PEAK_START_FRACTION, PEAK_END_FRACTION)
    for *plant_index*.

    Two-stage model: flowering START uses (Tbase_start, GDD_start) accumulated
    from day 1 with no heat suppression; flowering END uses
    (Tbase_duration, Tupper_duration, GDD_duration) accumulated FROM the predicted
    start day, with heat suppression if Tupper_duration is set.

    Parameters
    ----------
    plant_index : int
        PlantNo index in *phen*.
    phen : pd.DataFrame

    Returns
    -------
    Tbase_start, GDD_start : float
    Tbase_duration, Tupper_duration, GDD_duration : float
        Tupper_duration is None if this species' duration model is unsuppressed
        (no heat ceiling found during fitting), not a missing-data marker.
    RELIABILITY_start, RELIABILITY_end : str
    PEAK_START_FRACTION, PEAK_END_FRACTION : float or None
        Optional per-species override for where the peak phase falls
        (as a fraction of flowering length). None if these columns aren't
        present in *phen* at all, or are blank for this species -- in
        either case the caller falls back to the global default fraction.
        See flowering_dates_GDD_model's docstring for the full fallback
        chain this is part of.
    """
    row = phen.loc[plant_index]
    tupper_duration = row["Tupper_duration"]
    psf = row.get("PEAK_START_FRACTION", None)
    pef = row.get("PEAK_END_FRACTION", None)
    return (
        row["Tbase_start"],
        round(row["GDD_start"], 2) if pd.notna(row["GDD_start"]) else None,
        row["Tbase_duration"],
        None if pd.isna(tupper_duration) else tupper_duration,
        round(row["GDD_duration"], 2) if pd.notna(row["GDD_duration"]) else None,
        row["RELIABILITY_start"],
        row["RELIABILITY_end"],
        None if pd.isna(psf) else float(psf),
        None if pd.isna(pef) else float(pef),
    )


def prod_model_data_readin(plant_index, prod):
    """Return [pollen_ug, nectar_ug, sugar_ug] for *plant_index*.

    A genuinely missing value - a blank cell in production_per_floral_unit.csv,
    or a -1 sentinel already converted to NaN by load_project_data() - is
    treated the same as an explicit 0.0 - i.e. "this species doesn't
    produce this resource" - rather than being passed through as NaN.
    Without this, a NaN would still end up numerically harmless in the
    final aggregated output (pandas' groupby().sum() skips NaN by default,
    and NaN > 0 is False so it's correctly excluded from DOY-shift
    extraction too), but that safety was coincidental rather than
    guaranteed, and the species' own per-species CSV export would show
    blank/NaN cells instead of clean zeros. Handling it here makes the
    "missing == zero" behavior explicit and guaranteed everywhere,
    including that export, rather than relying on downstream defaults.

    This function only fills the value in for computation - it doesn't
    distinguish a species that's confirmed not to produce a resource from
    one where that resource was simply never measured (both end up 0.0
    here). get_plant_data() is what tells the two apart and raises a
    warning for the latter, using the same NaN it reads before calling
    this function.
    """
    row = prod.loc[plant_index]
    return [float(row["Pollen_ug"]) if pd.notna(row["Pollen_ug"]) else 0.0,
            float(row["Nectar_ug"]) if pd.notna(row["Nectar_ug"]) else 0.0,
            float(row["Sugar_ug"])  if pd.notna(row["Sugar_ug"])  else 0.0]


def dens_model_data_readin(plant_index, dens):
    """Return floral unit density (units/m²) for *plant_index*."""
    return float(dens.loc[plant_index]["Density"])


def days_in_year(year):
    """Return 365 or 366."""
    return 366 if calendar.isleap(year) else 365


# ---------------------------------------------------------------------------
# Habitat file finder (with cache)
# ---------------------------------------------------------------------------

_habitat_file_cache: dict = {}


def build_habitat_file_cache(input_data):
    """
    Walk the habitats directory once and cache all .csv paths by stem.
    Call this at startup to avoid repeated os.walk calls.
    """
    global _habitat_file_cache
    _habitat_file_cache = {}
    habitats_root = Path(input_data) / "habitats"
    if not habitats_root.exists():
        return
    for path in habitats_root.rglob("*.csv"):
        _habitat_file_cache[path.stem] = str(path)


def find_habitat_file(input_data, hab):
    """
    Return path to the CSV file for habitat code *hab*.
    Uses an in-memory cache built by build_habitat_file_cache().
    Falls back to os.walk if cache is empty.
    """
    if not _habitat_file_cache:
        build_habitat_file_cache(input_data)

    if hab in _habitat_file_cache:
        return _habitat_file_cache[hab]

    # Fallback: live search
    habitats_root = os.path.join(input_data, "habitats")
    target = f"{hab}.csv"
    for root, _, files in os.walk(habitats_root):
        if target in files:
            path = os.path.join(root, target)
            _habitat_file_cache[hab] = path
            return path

    raise FileNotFoundError(f"Habitat file '{target}' not found under {habitats_root}.")


# ---------------------------------------------------------------------------
# Open-Meteo (ERA5-Land) - global, no-upload temperature source. Matches
# the climate data source the phenology models were fitted against.
# https://open-meteo.com/, CC BY 4.0.
# ---------------------------------------------------------------------------

#: ERA5-Land reanalysis coverage starts in 1950.
_OPENMETEO_ARCHIVE_START_YEAR = 1950


def fetch_openmeteo_temperature(latitude, longitude, start_year=None, end_year=None):
    """
    Fetch daily min/max 2 m temperature from Open-Meteo's Historical
    Weather API (ERA5-Land reanalysis; global coverage, ~0.1° resolution,
    from 1950) and derive a daily mean (mean = (max + min) / 2), matching
    the temperature definition the phenology models were fitted against.

    By default the *entire* available complete record for the location is
    fetched (1950 through the end of last calendar year) - the actual years
    to simulate are chosen separately in Step 2, so there's no benefit to
    narrowing the fetch window here, and fetching everything up front means
    the year slider in Step 2 always reflects the true full range for this
    point. Pass start_year/end_year explicitly to narrow it further.

    The current (necessarily incomplete) calendar year, and any future
    year, is never included, regardless of what end_year is passed --
    silently clamped down to the last fully-complete year instead of
    raising, since the caller's underlying intent (temperature data through
    around that time) is still satisfiable, just not literally through the
    exact year asked for. This matters for correctness, not just tidiness:
    a species that genuinely flowers late in the year would otherwise show
    a spurious "GDD threshold never reached" for the current year simply
    because the year hasn't finished yet -- indistinguishable, downstream,
    from a genuine model failure, when it isn't one.

    Parameters
    ----------
    latitude, longitude : float
        Decimal degrees, WGS84.
    start_year, end_year : int, optional
        Inclusive calendar year range to fetch. Defaults to the full
        available range (1950 through the last fully-complete year).

    Returns
    -------
    pd.DataFrame
        Columns ``Day, Month, Year, TempMean`` (daily mean, °C), sorted by
        date - the same shape as the "Temperature CSV" upload option.

    Raises
    ------
    ValueError
        If the inputs are invalid, or Open-Meteo returns no usable data
        for this location/period.
    """
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    if not (-90 <= latitude <= 90) or not (-180 <= longitude <= 180):
        raise ValueError(f"Coordinates out of range: {latitude}, {longitude}.")

    today = date.today()
    last_complete_year = today.year - 1

    if start_year is None:
        start_year = _OPENMETEO_ARCHIVE_START_YEAR
    if end_year is None or end_year > last_complete_year:
        end_year = last_complete_year
    end_date = date(end_year, 12, 31)
    start_date = date(start_year, 1, 1)

    if start_date > end_date:
        raise ValueError(f"Start year ({start_year}) must not be after end year "
                         f"({end_date.year}).")
    if start_date > today:
        raise ValueError(f"Start year ({start_year}) is in the future.")

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": "temperature_2m_max,temperature_2m_min",
        "models": "era5_land",
        "timezone": "UTC",
    }
    # A single request here covers a large range (up to 76 years of daily
    # data for two variables) - Open-Meteo's free archive API occasionally
    # returns a transient 502/503/504 under that kind of load rather than
    # the requested data, even though the request itself is well-formed and
    # a retry typically succeeds. Retry a few times with backoff before
    # giving up, instead of failing Step 1 outright on what's usually a
    # momentary hiccup on their end.
    session = requests.Session()
    retry = Retry(
        total=3, backoff_factor=2,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    try:
        resp = session.get(url, params=params, timeout=120)
        resp.raise_for_status()
        payload = resp.json()
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Open-Meteo request failed: {exc}") from exc

    daily = payload.get("daily")
    if not daily or "time" not in daily:
        raise ValueError(
            f"Open-Meteo returned no data for this location/period: "
            f"{payload.get('reason', payload)}")

    dates = pd.to_datetime(daily["time"])
    tmax  = np.array(daily["temperature_2m_max"], dtype=float)
    tmin  = np.array(daily["temperature_2m_min"], dtype=float)
    tmean = (tmax + tmin) / 2.0

    df = pd.DataFrame({
        "Day":      dates.day,
        "Month":    dates.month,
        "Year":     dates.year,
        "TempMean": tmean,
    })
    df = df.dropna(subset=["TempMean"]).sort_values(
        ["Year", "Month", "Day"]).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "Open-Meteo returned no usable temperature data for this "
            "location/period (all values missing).")

    return df
