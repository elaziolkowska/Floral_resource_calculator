"""
io_utils.py
===========
All interactive widgets for the FRC Tool - Jupyter-only, Voilà-compatible.

Public API
----------
create_voila_app                : single-cell all-in-one widget for Voilà
"""

import asyncio
import base64
import contextvars
import io
import os
import re
import sys
import tempfile
import threading
import traceback
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ipywidgets as widgets
from IPython.display import clear_output, display
from IPython.utils.capture import capture_output
from ipyleaflet import Map, Marker, Rectangle, ImageOverlay, basemaps

from env_utils import (
    find_habitat_file, build_habitat_file_cache,
    fetch_openmeteo_temperature, diagnose_missing_plants,
)
from report_html import (
    _ok, _warn, _err, _step_html,
    _TABLE_BORDER, _TABLE_HEADER_BG, _EXCLUSION_CATEGORY_LABELS,
    _missing_plants_html, _gdd_fallback_html,
    _QUAL_BADGE, _QUAL_LEGEND, _make_quality_html,
    _filtered_species, _hab_filter_counts, _hab_quality_summary_html,
    _landscape_quality_html,
)
from preprocessing import (
    load_raster_as_array,
    clip_valid_raster_area,
    prepare_landscape_description,
    land_raster_properties,
)
from raster_visualization import plotting_landscape_elements, plotting_habitat_types
from floral_resource_modelling import (
    accumulate_gdd,
    get_plant_data,
    get_flowering_dates,
    get_gdd_fallback_report,
    print_prediction_quality,
    generate_annual_curves,
    floral_resource_habitat_curve,
    floral_resource_landscape_curve,
)

# IPython's capture_output() (used per-species below to route
# print_prediction_quality's output into sim_out) reassigns sys.stderr
# for the whole PROCESS, not just the thread that opened it. Grabbing the
# real stderr object once, here, at import time - before any
# capture_output() call anywhere has had a chance to swap it - and always
# writing to *this* reference instead of the dynamic `sys.stderr` name
# keeps console-only logging (e.g. the simulation heartbeat below) on the
# real console log regardless of what's currently captured on the main
# thread.
_REAL_STDERR = sys.stderr


def _console_log(msg):
    """Write straight to the real process stderr, immune to any
    IPython capture_output() currently active on the main thread."""
    print(msg, file=_REAL_STDERR, flush=True)


# ---------------------------------------------------------------------------
# HTML status helpers
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# HTML status helpers, table-styling constants, and the exclusion/fallback/
# step-header report builders now live in report_html.py (imported above) -
# they're pure functions with no widget state, kept separate so they can be
# unit-tested and edited without touching this file's widget-wiring code.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# File upload helpers
# ---------------------------------------------------------------------------

def _get_bytes(upload_widget):
    """Return bytes of first uploaded file (ipywidgets 7.x and 8.x)."""
    val = upload_widget.value
    if not val:
        return None
    if isinstance(val, dict):
        return list(val.values())[0]["content"]
    if isinstance(val, (tuple, list)):
        item = val[0]
        return item.get("content") if isinstance(item, dict) else item.content
    raise TypeError(f"Unexpected FileUpload.value type: {type(val)}")


def _read_csv_upload(upload_widget, sep=";"):
    """Return (DataFrame, filename) or raise ValueError."""
    data = _get_bytes(upload_widget)
    if data is None:
        raise ValueError("No file uploaded yet. Please upload a CSV first.")
    val  = upload_widget.value
    fname = (list(val.keys())[0] if isinstance(val, dict)
             else (val[0].get("name", "file.csv") if isinstance(val, (tuple, list))
                   else "file.csv"))
    return pd.read_csv(BytesIO(data), sep=sep), fname


# ---------------------------------------------------------------------------
# Download button helper
# ---------------------------------------------------------------------------

def _download_button(label, data_fn, filepath, shared_out=None):
    """
    Button that saves data_fn() result to filepath when clicked.

    Parameters
    ----------
    label : str
    data_fn : callable  returning DataFrame, str, or bytes
    filepath : str or Path
    shared_out : widgets.Output or None
        If provided, status messages go here (shared across buttons).
        If None, a private Output is created and returned inside a VBox.
    """
    btn = widgets.Button(description=label, button_style="", icon="download",
                         layout=widgets.Layout(width="auto"),
                         tooltip=f"Save to {filepath}")
    private_out = widgets.Output() if shared_out is None else None
    out = private_out if shared_out is None else shared_out

    def on_click(_):
        with out:
            clear_output()
            try:
                content = data_fn()
                if hasattr(content, "to_csv"):
                    content.to_csv(filepath, index=False)
                elif isinstance(content, str):
                    Path(filepath).write_text(content)
                else:
                    Path(filepath).write_bytes(content)
                display(widgets.HTML(_ok(f"Saved: {Path(filepath).name}")))
            except Exception as exc:
                display(widgets.HTML(_err(str(exc))))

    btn.on_click(on_click)
    # With a shared output the button is returned alone (caller lays out the output).
    # With a private output a VBox([btn, out]) is returned for backwards compatibility.
    return widgets.VBox([btn, private_out]) if private_out is not None else btn


# ---------------------------------------------------------------------------
# Shared simulation runner
# ---------------------------------------------------------------------------

def _push_captured(output_widget, cap):
    """
    Replay stdout/stderr/display output captured via
    IPython.utils.capture.capture_output() into an ipywidgets Output
    widget, using direct trait mutation.

    This is deliberately NOT the same as ``with output_widget: ...`` -
    that mechanism only works while the kernel request that first
    displayed the widget is still "live" (i.e. before the kernel reports
    it idle). Anything shown later - from a background thread, or from a
    callback scheduled after the fact via call_soon_threadsafe - has
    nothing left to attach to and silently vanishes. Appending to the
    widget's own ``outputs`` trait instead works regardless of timing,
    the same way a plain widget attribute update (e.g. a progress bar's
    ``.value``) does.
    """
    if cap.stdout:
        output_widget.append_stdout(cap.stdout)
    if cap.stderr:
        output_widget.append_stderr(cap.stderr)
    for out in cap.outputs:
        output_widget.outputs += (
            {"output_type": "display_data", "data": out.data, "metadata": out.metadata},
        )


def _run_simulation(holder, years, selected_plants, resource_distribution,
                    phen_dates, temp_data, latitude, longitude,
                    on_tick=None, on_plant_done=None, cancel_event=None):
    """
    Run the species-level simulation loop.

    IMPORTANT: this function does no widget/display I/O of any kind, which
    makes it safe to call from a background thread. Progress is reported
    via plain callbacks; the caller is responsible for marshalling any
    resulting widget updates back onto the main (kernel) thread, e.g. with
    ``asyncio``'s ``call_soon_threadsafe``.

    Parameters
    ----------
    on_tick : callable(int), optional
        Called with the number of plant-years just completed.
    on_plant_done : callable(plant, plant_no, year_doys, production_warning), optional
        Called once per plant (completed or cut short by cancellation)
        with the (year, start_doy, end_doy) tuples collected for it, and
        any production_warning from get_plant_data (None if every
        resource this species has was a confirmed, known value).
    cancel_event : threading.Event, optional
        If set, the loop stops after the current plant-year finishes and
        returns whatever results were accumulated so far.

    Returns
    -------
    ComboP, ComboN, ComboS : pd.DataFrame
    skipped : list[tuple[str, str]]
    cancelled : bool
        True if the run was stopped early via cancel_event.
    """
    rowsP, rowsN, rowsS = [], [], []
    skipped = []
    cancelled = False

    # ── Server-console heartbeat ────────────────────────────────────────
    # Independent of the ipywidgets Comm channel: written straight to
    # stderr, so it lands in the Voila/Docker server log regardless of
    # whether the browser's websocket is keeping up. If a run ever looks
    # "stuck" in the UI, checking this log for the last plant/year logged
    # tells you immediately whether the backend actually finished (log
    # reaches the final count -> a UI/Comm sync issue) or genuinely
    # stalled on a specific plant-year (log stops early too -> a real
    # computation issue on that combination, now easy to isolate).
    _total_plant_years = max(len(selected_plants) * max(len(years), 1), 1)
    _done = {"n": 0}

    def _tick(n, plant, year, reason):
        _done["n"] += n
        if on_tick:
            on_tick(n)
        _console_log(f"[FRC heartbeat] {_done['n']}/{_total_plant_years} plant-years "
                     f"- last: {plant} / {year} ({reason})")

    for plant in selected_plants:
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break

        result = get_plant_data(
            plant, holder.df_plants_all, holder.prod, holder.dens, holder.phen)
        (res, dens, base_t_start, base_t_end, max_t_end,
         sgdd, egdd_duration, reliability_start, reliability_end,
         peak_start_fraction, peak_end_fraction, ok, msg, production_warning) = result
        if not ok:
            skipped.append((plant, msg))
            _tick(len(years), plant, "all", "plant skipped")
            continue

        plant_no = int(holder.df_plants_all.loc[
            holder.df_plants_all["plant"] == plant, "plant_no"].iloc[0])

        year_doys = []   # collect (year, start_doy, end_doy) per year

        for year in years:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break

            try:
                fs, fe, fsp, fep = get_flowering_dates(
                    plant, year, phen_dates, temp_data,
                    base_t_start, base_t_end, max_t_end, sgdd, egdd_duration,
                    peak_start_fraction=peak_start_fraction,
                    peak_end_fraction=peak_end_fraction)
            except Exception as exc:
                skipped.append((plant, f"Year {year}: {exc}"))
                _tick(1, plant, year, f"error: {exc}")
                continue

            if fs is None:
                skipped.append((plant, f"Year {year}: no flowering dates found"))
                _tick(1, plant, year, "no flowering dates")
                continue

            year_doys.append((year, int(round(fs)), int(round(fe))))

            pc, nc, sc = generate_annual_curves(
                year, fs, fe, fsp, fep, res, dens, resource_distribution)

            base = {"plant": plant, "year": year}
            rowsP.append({**base, **dict(zip(range(1, 367), pc))})
            rowsN.append({**base, **dict(zip(range(1, 367), nc))})
            rowsS.append({**base, **dict(zip(range(1, 367), sc))})
            _tick(1, plant, year, "ok")

        if on_plant_done:
            on_plant_done(plant, plant_no, year_doys, production_warning)

        if cancelled:
            break

    ComboP = pd.DataFrame(rowsP)
    ComboN = pd.DataFrame(rowsN)
    ComboS = pd.DataFrame(rowsS)

    # Add taxonomy so genus/family plots work
    if not ComboP.empty:
        taxonomy = holder.df_plants_all[["plant", "genus", "family"]]
        ComboP = ComboP.merge(taxonomy, on="plant", how="left")
        ComboN = ComboN.merge(taxonomy, on="plant", how="left")
        ComboS = ComboS.merge(taxonomy, on="plant", how="left")

    return ComboP, ComboN, ComboS, skipped, cancelled


# ---------------------------------------------------------------------------
# Columns used when passing DataFrames into habitat/landscape functions
# (strips taxonomy to avoid multiplication errors)
# ---------------------------------------------------------------------------

_DAY_COLS_SPECIES  = ["plant", "year"] + list(range(1, 367))
_DAY_COLS_HABITAT  = ["plant", "year", "hab"] + list(range(1, 367))

# ---------------------------------------------------------------------------
# Geographic extent of the phenology calibration data (the flowering
# observation records used to fit the GDD models' per-species parameters:
# PEP725, DWD, and a few smaller Polish datasets). Rounded outward slightly
# from the data's actual bounding box (37.03-69.75N, 10.24W-44.67E), after
# dropping a handful of clearly erroneous coordinates. Shown on the maps as
# a red box.
# ---------------------------------------------------------------------------

PHENOLOGY_CALIBRATION_EXTENT = {
    "lat_min": 37, "lat_max": 70,
    "lon_min": -11, "lon_max": 45,
}

# ---------------------------------------------------------------------------
# Density overlay: a raster heatmap of where the calibration observations
# actually concentrate geographically (darker = more observations), drawn
# on the map as an ipyleaflet ImageOverlay under the boxes/marker. Built
# once, offline, from the same flowering-observation dataset as the box
# above (0.1 deg grid, Gaussian-smoothed, log-scaled, YlOrRd colormap,
# per-pixel alpha baked in so empty areas are fully transparent and the
# densest area tops out at ~55% opacity). The source records aren't part
# of the deployed app, so the image is shipped as a small bundled PNG
# (calibration_density_overlay.png, next to this file) rather than
# recomputed at runtime.
# ---------------------------------------------------------------------------

CALIBRATION_DENSITY_BOUNDS = ((34, -12), (72, 47))  # ((lat_min,lon_min),(lat_max,lon_max))

# Consolidated map legend shown under the Open-Meteo coordinate map.
_MAP_LEGEND_OPENMETEO = (
    "<div style='font-size:12px;color:#555;line-height:1.6;margin:2px 0 6px'>"
    "<b>Map legend:</b><br>"
    "🔴 Red box - extent of the flowering observation data used to "
    "calibrate the GDD models; predictions outside it are extrapolations, "
    "especially outside Europe since Open-Meteo's own coverage is global.<br>"
    "🟧 Shading - density of those calibration observations (darker = more "
    "data, lighter = sparser and less reliable).</div>"
)

# Cache for the calibration-density overlay data URI (populated lazily by
# _get_calibration_density_overlay); None means "not yet computed".
_calibration_density_data_uri = None


def _get_calibration_density_overlay():
    """
    Return the calibration-density raster as a data: URI for ipyleaflet's
    ImageOverlay, or None if the bundled PNG isn't present (e.g. an older
    deployment that hasn't picked up this asset file yet) - callers should
    just skip adding the layer in that case rather than fail.
    """
    global _calibration_density_data_uri
    if _calibration_density_data_uri is not None:
        return _calibration_density_data_uri
    asset_path = Path(__file__).parent / "calibration_density_overlay.png"
    try:
        with open(asset_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        _calibration_density_data_uri = f"data:image/png;base64,{b64}"
    except OSError:
        _calibration_density_data_uri = False  # tried and failed - don't retry every call
    return _calibration_density_data_uri or None


# ---------------------------------------------------------------------------
# Species quality helpers (_QUAL_BADGE, _QUAL_LEGEND, _make_quality_html,
# _filtered_species, _hab_filter_counts, _hab_quality_summary_html,
# _landscape_quality_html) now live in report_html.py (imported above),
# alongside the other pure report-generation functions. _update_filter_options
# stays here since it mutates a live widget's .options directly.
# ---------------------------------------------------------------------------


def _update_filter_options(flt_widget, counts):
    """Update a filter Dropdown's options with per-category counts, preserving selection."""
    LABELS = ["All species", "Poor fit excluded",
              "Assumed default excluded",
              "Poor fit and assumed default excluded",
              "Reliable only"]
    cur_label = flt_widget.value.split(" (")[0] if " (" in flt_widget.value                 else flt_widget.value
    new_opts  = [f"{lbl} ({counts.get(lbl, 0)})" for lbl in LABELS]
    flt_widget.options = new_opts
    # Restore selection by label
    for opt in new_opts:
        if opt.startswith(cur_label):
            flt_widget.value = opt
            break


def _logo_html(logo_path, height=72):
    """Return an HTML img tag with the logo embedded as base64, or empty string."""
    import base64 as _b64
    try:
        with open(logo_path, "rb") as f:
            data = _b64.b64encode(f.read()).decode()
        return (f'<img src="data:image/png;base64,{data}" height="{height}" '
                f'style="vertical-align:middle;margin-right:14px;">')
    except Exception:
        return "🌸"


def create_voila_app(holder, input_data, output_data, logo_path=None):
    """
    Self-contained interactive application widget for Voilà deployment.

    All state is internal - no cross-cell dependencies.
    Call in a single notebook cell; Voilà hides the code automatically.

    Parameters
    ----------
    holder : DataDirHolder
    input_data, output_data : str or Path
    logo_path : str or Path or None
        Path to the logo PNG.  If None or file not found, a fallback emoji is used.
    """
    input_data  = Path(input_data)
    output_data = Path(output_data)
    output_data.mkdir(parents=True, exist_ok=True)
    build_habitat_file_cache(input_data)

    state = dict(
        phen_dates=None, temp_data=None, years=[],
        latitude=None, longitude=None,
        ComboP=None, ComboN=None, ComboS=None,
    )

    # ── Logo + title ──────────────────────────────────────────────────────
    logo_img = _logo_html(logo_path) if logo_path is not None else "🌸"
    header = widgets.HTML(
        f'<div style="display:flex;align-items:center;padding:8px 0 2px;">'
        f'{logo_img}'
        f'<h2 style="margin:0">Floral Resource Calculator</h2>'
        f'</div>'
        '<p style="margin:4px 0 2px;max-width:900px">'
        'The Floral Resource Calculator (FRC Tool) is a Python-based tool for '
        'calculating daily nectar, sugar and pollen production at the species, '
        'habitat (flora) and landscape levels, developed within the '
        '<a href="https://b-good-project.eu/">B-GOOD</a> (EU Horizon 2020 '
        'programme under grant agreement No 817622) and '
        '<a href="https://www.better-b.eu/">Better-B</a> (EU Horizon Europe '
        'programme under grant agreement No 10068544) projects.'
        '</p>'
        '<p style="margin:2px 0 2px;color:#444;font-size:13px;max-width:900px">'
        'Full user manual: '
        '<a href="https://raw.githubusercontent.com/elaziolkowska/Floral_resource_calculator/main/FRC_manual.pdf" '
        'target="_blank" rel="noopener noreferrer" '
        'style="font-family:monospace;color:#4A90D9;text-decoration:none">'
        'FRC_manual.pdf</a>'
        '</p>'
        '<p style="margin:0 0 4px;color:#444;font-size:13px;max-width:900px">'
        '<b>Contact:</b> '
        'Ziółkowska Elżbieta, '
        '<a href="mailto:e.ziolkowska@uj.edu.pl" '
        'style="font-family:monospace;color:#4A90D9;text-decoration:none">'
        'e.ziolkowska@uj.edu.pl</a>'
        '</p>'
        '<div style="background:#f0f4ff;border-left:4px solid #4A90D9;'
        'padding:8px 14px;margin:10px 0 2px;border-radius:0 6px 6px 0;'
        'max-width:900px;font-size:13px;">'
        '<b>How to run a simulation</b><br>'
        'Only <b>Step 1</b> requires an action before clicking Run - '
        'select your phenology data source and click <b>Process phenology data</b>. '
        'Steps 2–4 have sensible defaults and can be adjusted at any time. '
        'Click <b>▶ Run simulation</b> in Step 5 to start - '
        'results and download buttons appear below when the run completes.'
        '</div>')

    # ── Step 0: Environment setup (auto-populated from holder) ────────────
    s0 = widgets.HTML(_step_html(0, "Environment setup"))
    i_s0_box = widgets.HTML(
        '<div style="background:#f8f9fa;border-left:3px solid #6c8ebf;padding:8px 14px;margin:4px 0 8px;border-radius:0 6px 6px 0;max-width:860px;font-size:13px;line-height:1.5;">'
        'Confirms that all required input files and data folders were found. '
        'If any item shows ❌, check that your data directory is complete '
        'before continuing - the tool cannot run without all required files.'
        '</div>')

    def _tick(ok): return "✅" if ok else "❌"
    n_species  = len(holder.df_plants_all)
    n_habitats = len(holder.hab_list) if not holder.hab_list.empty else 0

    env_status = widgets.HTML(
        f'<table style="font-size:13px;border-collapse:collapse;margin:4px 0 2px;">'
        f'<tr><td style="padding:2px 12px 2px 0">{_tick(holder.data_loaded)} Input data</td>'
        f'    <td style="color:#555">{n_species} species with complete data available</td></tr>'
        f'<tr><td style="padding:2px 12px 2px 0">{_tick(n_habitats > 0)} Habitat list</td>'
        f'    <td style="color:#555">{n_habitats} habitat type(s) defined</td></tr>'
        f'</table>')

    # ── Step 1: Phenology ─────────────────────────────────────────────────
    s1 = widgets.HTML(_step_html(1, "Phenology data source"))
    i_s1_box = widgets.HTML(
        '<div style="background:#f8f9fa;border-left:3px solid #6c8ebf;padding:8px 14px;margin:4px 0 8px;border-radius:0 6px 6px 0;max-width:860px;font-size:13px;line-height:1.5;">'
        'Choose how flowering dates (start and end) will be determined for each plant species:<br>'
        '<ul style="margin:6px 0 4px 18px;">'
        '<li><b>Open-Meteo (auto-fetch)</b> - flowering dates are modelled using the GDD approach, '
        'driven by daily temperature fetched automatically from Open-Meteo\'s ERA5-Land reanalysis '
        '(global coverage, ~0.1° resolution, from 1950), the climate data source the phenology '
        'models were calibrated on. Drag the marker on the map to your study area, or type '
        'coordinates directly - no file upload needed, and it works anywhere in the world. '
        "Data source: <a href='https://open-meteo.com/' target='_blank' "
        "rel='noopener noreferrer'>Open-Meteo</a>, CC BY 4.0.</li>"
        '<li><b>Temperature CSV</b> - flowering dates are modelled using the GDD approach based on '
        'site-specific daily temperature data. Required format: semicolon-separated file with columns '
        '<code>Day, Month, Year, TempMean</code> (daily mean temperature in °C). '
        'An example file following this format is available in the '
        '<code>Input_data/test_phenology</code> folder.</li>'
        '<li><b>Observed phenology CSV</b> - measured flowering dates are used directly, bypassing '
        'the GDD model entirely. Required format: semicolon-separated file with columns '
        '<code>Plant, Year, Fstart_DOY, Fend_DOY, Fstartpeak_DOY, Fendpeak_DOY</code>. '
        'Simulations are restricted to plants present in this file. '
        'An example file following this format is available in the '
        '<code>Input_data/test_phenology</code> folder.</li>'
        '</ul>'
        'Click <b>Process phenology data</b> after configuring your source.'
        '</div>')
    phen_radio = widgets.RadioButtons(
        options=["Open-Meteo (auto-fetch, no upload needed)",
                 "Upload temperature CSV",
                 "Upload observed phenology CSV"],
        layout=widgets.Layout(width="max-content"),
        style={"description_width": "0px"})

    from ipyleaflet import Map, Marker, Rectangle, ImageOverlay, basemaps as _basemaps

    _default_lat, _default_lon = 50.06, 19.94

    temp_upload = widgets.FileUpload(accept=".csv", multiple=False,
                                     description="Temperature CSV",
                                     tooltip="Columns: Year, TempMean")
    phen_upload = widgets.FileUpload(accept=".csv", multiple=False,
                                     description="Phenology CSV",
                                     tooltip="Columns: Plant, Year, Fstart_DOY, "
                                             "Fend_DOY, Fstartpeak_DOY, Fendpeak_DOY")

    # ── Open-Meteo (global, no upload needed) ───────────────────────────
    om_lat_w = widgets.FloatText(value=_default_lat, description="Latitude:",
                                 style={"description_width": "80px"},
                                 layout=widgets.Layout(width="220px"))
    om_lon_w = widgets.FloatText(value=_default_lon, description="Longitude:",
                                 style={"description_width": "80px"},
                                 layout=widgets.Layout(width="220px"))
    _om_map = Map(basemap=_basemaps.OpenStreetMap.Mapnik,
                  center=(_default_lat, _default_lon), zoom=4,
                  layout=widgets.Layout(height="300px", width="600px"))
    _density_uri = _get_calibration_density_overlay()
    if _density_uri:
        _om_map.add_layer(ImageOverlay(url=_density_uri, bounds=CALIBRATION_DENSITY_BOUNDS))
    _om_marker = Marker(location=(_default_lat, _default_lon), draggable=True)
    _om_map.add_layer(_om_marker)
    _om_map.add_layer(Rectangle(
        bounds=((PHENOLOGY_CALIBRATION_EXTENT["lat_min"], PHENOLOGY_CALIBRATION_EXTENT["lon_min"]),
                (PHENOLOGY_CALIBRATION_EXTENT["lat_max"], PHENOLOGY_CALIBRATION_EXTENT["lon_max"])),
        color="#c0392b", weight=1, fill_opacity=0))
    om_lat_w.observe(lambda ch: setattr(_om_marker, "location",
                     (ch["new"], _om_marker.location[1])), names="value")
    om_lon_w.observe(lambda ch: setattr(_om_marker, "location",
                     (_om_marker.location[0], ch["new"])), names="value")
    def _sync_om_marker(ch):
        om_lat_w.value = round(ch["new"][0], 5)
        om_lon_w.value = round(ch["new"][1], 5)
    _om_marker.observe(_sync_om_marker, names="location")

    om_box = widgets.VBox([
        widgets.HBox([om_lat_w, om_lon_w]),
        widgets.HTML(
            "<span style='font-size:12px;color:#666'>Data: Open-Meteo ERA5-Land reanalysis, CC BY 4.0 - see "
            "<a href='https://open-meteo.com/' target='_blank' "
            "rel='noopener noreferrer'>open-meteo.com</a>.</span>"),
        widgets.HTML(_MAP_LEGEND_OPENMETEO),
        _om_map,
    ])

    phen_input_box = widgets.VBox([om_box])
    phen_status    = widgets.HTML("")

    def _on_phen_radio(change):
        if "temperature" in change["new"].lower():
            phen_input_box.children = [temp_upload]
        elif "open-meteo" in change["new"].lower():
            phen_input_box.children = [om_box]
        else:
            phen_input_box.children = [phen_upload]

    phen_radio.observe(_on_phen_radio, names="value")

    process_phen_btn = widgets.Button(
        description="Process phenology data", button_style="primary",
        tooltip="Load and validate the phenology data source")

    def _on_process_phen(_):
        phen_status.value = "⏳ Processing..."
        # Clear all previous phenology state before setting new values
        state.update(
            phen_dates=None, temp_data=None, years=[],
            latitude=None, longitude=None,
        )
        choice = phen_radio.value
        try:
            if "temperature" in choice.lower():
                df, fname = _read_csv_upload(temp_upload)
                if "TempMean" not in df.columns:
                    phen_status.value = _err(
                        f"Missing 'TempMean' column. Found: {list(df.columns)}")
                    return
                state["temp_data"] = df
                state["years"]     = sorted(df["Year"].unique().tolist())

            elif "open-meteo" in choice.lower():
                try:
                    df = fetch_openmeteo_temperature(om_lat_w.value, om_lon_w.value)
                except (ValueError, RuntimeError) as exc:
                    phen_status.value = _err(str(exc))
                    return
                except Exception as exc:
                    phen_status.value = _err(f"Unexpected error while fetching Open-Meteo data: {exc}")
                    return
                state["temp_data"] = df
                state["latitude"]  = om_lat_w.value
                state["longitude"] = om_lon_w.value
                state["years"]     = sorted(df["Year"].unique().tolist())

            else:
                df, fname = _read_csv_upload(phen_upload)
                required = {"Plant", "Year", "Fstart_DOY", "Fend_DOY",
                            "Fstartpeak_DOY", "Fendpeak_DOY"}
                missing = required - set(df.columns)
                if missing:
                    phen_status.value = _err(
                        f"Missing columns: {missing}. Found: {list(df.columns)}")
                    return
                state["phen_dates"] = df
                state["years"]      = sorted(df["Year"].unique().tolist())

            if state["years"]:
                mn, mx = state["years"][0], state["years"][-1]
                # Expand to a safe wide range first so min ≤ value ≤ max
                # is never violated during the update sequence
                year_slider.min   = min(mn, year_slider.min)
                year_slider.max   = max(mx, year_slider.max)
                year_slider.value = [mn, mx]
                year_slider.min   = mn
                year_slider.max   = mx
                # Restrict species list if phenology file was loaded
                if state["phen_dates"] is not None:
                    plants_in_phen = set(state["phen_dates"]["Plant"].unique())
                    sp_select.options = [s for s in all_species if s in plants_in_phen]
                    # Observed phenology dates bypass the GDD model entirely --
                    # its quality filter, legend, and per-species quality
                    # table are meaningless here, so hide them.
                    for w in (sp_qual_explain, sp_qual_filter, sp_qual_legend, sp_qual_panel):
                        w.layout.display = "none"
                else:
                    sp_select.options = all_species  # restore full list
                    for w in (sp_qual_explain, sp_qual_filter, sp_qual_legend, sp_qual_panel):
                        w.layout.display = None
                phen_status.value = _ok(
                    f"Ready - {len(state['years'])} years "
                    f"({state['years'][0]}-{state['years'][-1]}).")
                if state["phen_dates"] is not None:
                    n_plants = len(set(state["phen_dates"]["Plant"].unique()))
                    phen_status.value += "<br>" + _warn(
                        f"Simulations will be restricted to the {n_plants} "
                        f"species present in this file, at every level "
                        f"(species, habitat, and landscape) - any other "
                        f"species will be skipped.")
            else:
                phen_status.value = _warn("No years detected.")

        except Exception as exc:
            phen_status.value = _err(str(exc))
            traceback.print_exc()

    process_phen_btn.on_click(_on_process_phen)

    # ── Step 2: Years ─────────────────────────────────────────────────────
    s2 = widgets.HTML(_step_html(2, "Simulation years"))
    i_s2_box = widgets.HTML(
        '<div style="background:#f8f9fa;border-left:3px solid #6c8ebf;padding:8px 14px;margin:4px 0 8px;border-radius:0 6px 6px 0;max-width:860px;font-size:13px;line-height:1.5;">'
        'The slider is pre-filled with the full year range covered by your phenology data source. '
        'Narrow it if you want to limit the simulation to a specific period. '
        'Note that DOY shift trend plots (at species level) require at least 5 years.'
        '</div>')
    year_slider = widgets.IntRangeSlider(
        value=[2000, 2010], min=1950, max=2024, step=1,
        description="Years:", continuous_update=False,
        layout=widgets.Layout(width="700px"))

    # ── Step 3: Level + items ─────────────────────────────────────────────
    s3 = widgets.HTML(_step_html(3, "Level of analysis"))
    i_s3_box = widgets.HTML(
        '<div style="background:#f8f9fa;border-left:3px solid #6c8ebf;padding:8px 14px;margin:4px 0 8px;border-radius:0 6px 6px 0;max-width:860px;font-size:13px;line-height:1.5;">'
        'Select the spatial level at which floral resources will be calculated:<br>'
        '<ul style="margin:6px 0 4px 18px;">'
        '<li><b>Species</b> - daily production curves for individual plant species. '
        'Select one or more species from the list; use the search box to filter by name.</li>'
        '<li><b>Habitat</b> - production aggregated across all plants within each habitat type. '
        'Select one or more habitats from the list. To add a habitat not yet defined, use the '
        '<i>Add new habitat</i> form above the list. '
        'An example habitat plant composition file is available in the '
        '<code>Input_data/test_habitat</code> folder.</li>'
        '<li><b>Landscape</b> - production weighted by habitat area shares within a real landscape. '
        'Upload a GeoTIFF raster and a matching habitat description CSV '
        '(columns: <code>Value, Hab, LE_name, RGB</code>), or upload a precomputed CSV of habitat areas '
        'and shares. Example landscape input files are available in the '
        '<code>Input_data/test_landscape</code> folder.</li>'
        '</ul>'
        '</div>')
    level_radio = widgets.RadioButtons(
        options=["Species", "Habitat", "Landscape"],
        layout=widgets.Layout(width="max-content"),
        style={"description_width": "0px"})

    all_species  = sorted(holder.df_plants_all["plant"].tolist())
    _phen_gdd    = holder.phen   # already loaded, indexed by PlantNo

    # ── Reliability filter ─────────────────────────────────────────────────
    n_all    = len(all_species)
    n_rel    = len(_filtered_species(holder.df_plants_all, _phen_gdd, "Reliable only"))
    n_nopoor = len(_filtered_species(holder.df_plants_all, _phen_gdd, "No poor fit"))
    n_noadef = len(_filtered_species(holder.df_plants_all, _phen_gdd, "Poor fit and assumed default excluded"))
    n_noasum = len(_filtered_species(holder.df_plants_all, _phen_gdd, "Assumed default excluded"))
    sp_qual_filter = widgets.Dropdown(
        options=[
            f"All species ({n_all})",
            f"Poor fit excluded ({n_nopoor})",
            f"Assumed default excluded ({n_noasum})",
            f"Poor fit and assumed default excluded ({n_noadef})",
            f"Reliable only ({n_rel})",
        ],
        layout=widgets.Layout(width="420px"),
        style={"description_width": "initial"},
        description="Phenology model quality filter (see legend below):")

    sp_qual_explain = widgets.HTML(
        "<div style='font-size:12px;color:#555;margin:2px 0 6px;max-width:780px'>"
        "Each species has a <i>separate</i> reliability tier for its flowering "
        "<b>start</b> model and its flowering <b>end</b> model (see legend below). "
        "A species passes this filter only if <b>both</b> the start and the end "
        "tier meet the selected threshold - e.g. a species with a reliable start "
        "but a poor-fit end is excluded once poor fits are excluded, even though "
        "its start prediction alone would qualify.</div>")

    sp_search    = widgets.Text(placeholder="Filter species by name…",
                                layout=widgets.Layout(width="360px"),
                                tooltip="Live filter by name")
    sp_select    = widgets.SelectMultiple(options=all_species, rows=10,
                                          layout=widgets.Layout(width="360px"),
                                          tooltip="Ctrl/Cmd for multi-select")
    sp_count_lbl = widgets.HTML(f"<i>{len(all_species)} species shown</i>")
    sp_qual_legend = widgets.HTML(_QUAL_LEGEND)
    sp_qual_panel  = widgets.HTML("")

    def _sp_update_list():
        # Observed phenology data bypasses the GDD model entirely -- the
        # quality filter doesn't apply, just restrict to plants present in
        # the user's file (and respect the search box).
        if state.get("phen_dates") is not None and not state["phen_dates"].empty:
            plants_in_phen = set(state["phen_dates"]["Plant"].unique())
            base = sorted(s for s in holder.df_plants_all["plant"] if s in plants_in_phen)
        else:
            qlabel = sp_qual_filter.value.split(" (")[0]
            base = _filtered_species(holder.df_plants_all, _phen_gdd, qlabel)
        q = sp_search.value.strip().lower()
        filtered = [s for s in base if q in s.lower()] if q else base
        sp_select.options = filtered
        sp_count_lbl.value = f"<i>{len(filtered)} species shown</i>"

    def _on_sp_search(change):
        _sp_update_list()

    def _on_sp_qual(change):
        _sp_update_list()

    def _on_sp_select(change):
        if state.get("phen_dates") is not None and not state["phen_dates"].empty:
            return  # quality table isn't applicable to observed phenology data
        sp_qual_panel.value = _make_quality_html(
            list(sp_select.value), holder.df_plants_all, _phen_gdd)

    sp_qual_filter.observe(_on_sp_qual, names="value")
    sp_search.observe(_on_sp_search, names="value")
    sp_select.observe(_on_sp_select, names="value")
    species_box = widgets.VBox([
        sp_qual_explain, sp_qual_filter,
        widgets.HTML("<div style='font-size:12px;font-weight:bold;margin:6px 0 2px'>"
                     "Select species to simulate (hold Ctrl/Cmd to choose multiple, "
                     "Shift to select a range):</div>"),
        sp_search, sp_select, sp_count_lbl,
        sp_qual_legend, sp_qual_panel])

    hab_opts   = (holder.hab_list["Habitat_name"].tolist()
                  if not holder.hab_list.empty else [])
    hab_select = widgets.SelectMultiple(options=hab_opts, rows=10,
                                        layout=widgets.Layout(width="360px"),
                                        tooltip="Ctrl/Cmd for multi-select")

    # Add new habitat form
    add_new_toggle = widgets.RadioButtons(
        options=["No", "Yes"], value="No",
        description="Add new habitat?",
        style={"description_width": "initial"},
        layout=widgets.Layout(width="max-content"))
    new_code_w = widgets.Text(description="Code:", placeholder="e.g. Flo_strip",
                              style={"description_width": "60px"},
                              layout=widgets.Layout(width="280px"))
    new_name_w = widgets.Text(description="Name:", placeholder="e.g. Wildflower strip",
                              style={"description_width": "60px"},
                              layout=widgets.Layout(width="280px"))
    new_r_w = widgets.IntSlider(value=100, min=0, max=255, step=1,
                                description="R:", style={"description_width": "20px"},
                                layout=widgets.Layout(width="300px"))
    new_g_w = widgets.IntSlider(value=200, min=0, max=255, step=1,
                                description="G:", style={"description_width": "20px"},
                                layout=widgets.Layout(width="300px"))
    new_b_w = widgets.IntSlider(value=100, min=0, max=255, step=1,
                                description="B:", style={"description_width": "20px"},
                                layout=widgets.Layout(width="300px"))
    new_hab_upload = widgets.FileUpload(accept=".csv", multiple=False,
                                        description="Habitat CSV",
                                        tooltip="CSV with columns: Plant, AverageCover")
    new_add_btn = widgets.Button(description="Add habitat", button_style="success")
    new_add_out = widgets.Output()
    new_form_box = widgets.VBox([
        new_code_w, new_name_w,
        widgets.HBox([new_r_w, new_g_w, new_b_w]),
        new_hab_upload, new_add_btn, new_add_out,
    ])
    new_form_box.layout.display = "none"

    def _on_add_new_toggle(change):
        new_form_box.layout.display = None if change["new"] == "Yes" else "none"

    add_new_toggle.observe(_on_add_new_toggle, names="value")

    def _on_new_add_btn(_):
        new_add_out.clear_output()
        with new_add_out:
            try:
                df, _ = _read_csv_upload(new_hab_upload)
                code  = new_code_w.value.strip()
                name  = new_name_w.value.strip()
                if not code or not name:
                    display(widgets.HTML(_err("Please enter both a code and a name.")))
                    return
                habitats_dir = input_data / "habitats"
                habitats_dir.mkdir(exist_ok=True)
                df.to_csv(habitats_dir / f"{code}.csv", sep=";", index=False)
                new_row = {"Habitat_code": code, "Habitat_name": name,
                           "GoogleDrive_ID": f"{code}.csv",
                           "RGB": f"{new_r_w.value},{new_g_w.value},{new_b_w.value}"}
                holder.hab_list.loc[len(holder.hab_list)] = new_row
                holder.hab_list.to_csv(input_data / "habitats_list.csv",
                                       sep=";", index=False)
                build_habitat_file_cache(input_data)   # refresh cache
                hab_select.options = holder.hab_list["Habitat_name"].tolist()
                display(widgets.HTML(_ok(f"Habitat '{name}' added and saved.")))
                new_form_box.layout.display = "none"
                add_new_toggle.value = "No"
            except Exception as exc:
                display(widgets.HTML(_err(str(exc))))
                traceback.print_exc()

    new_add_btn.on_click(_on_new_add_btn)

    hab_qual_panel = widgets.HTML("")

    # Quality filter for habitat/landscape species
    _n_all_v    = len(holder.df_plants_all)
    _n_nopoor_v = len(_filtered_species(holder.df_plants_all, holder.phen, "No poor fit"))
    _n_noadef_v = len(_filtered_species(holder.df_plants_all, holder.phen, "Poor fit and assumed default excluded"))
    _n_noasum_v = len(_filtered_species(holder.df_plants_all, holder.phen, "Assumed default excluded"))
    _n_rel_v    = len(_filtered_species(holder.df_plants_all, holder.phen, "Reliable only"))
    hab_sp_qual_filter = widgets.Dropdown(
        options=[
            f"All species ({_n_all_v})",
            f"Poor fit excluded ({_n_nopoor_v})",
            f"Assumed default excluded ({_n_noasum_v})",
            f"Poor fit and assumed default excluded ({_n_noadef_v})",
            f"Reliable only ({_n_rel_v})",
        ],
        description="Include in simulation:",
        style={"description_width": "160px"},
        layout=widgets.Layout(width="460px"))

    _hab_sp_qual_header = widgets.HTML(
        "<div style='margin:10px 0 4px;font-size:12px;font-weight:bold'>"
        "Phenology model quality filtering:</div>")
    _hab_sp_qual_explain = widgets.HTML(
        "<div style='font-size:12px;color:#555;margin:2px 0 6px;max-width:780px'>"
        "Each species has a <i>separate</i> reliability tier for its flowering "
        "<b>start</b> model and its flowering <b>end</b> model (see legend above). "
        "A species passes this filter only if <b>both</b> the start and the end "
        "tier meet the selected threshold - e.g. a species with a reliable start "
        "but a poor-fit end is excluded once poor fits are excluded, even though "
        "its start prediction alone would qualify.</div>")

    # hab_sp_qual_filter is shared between the Habitat and Landscape
    # sections below, each of which registers its own "value" observer on
    # it for its own live preview. _land_filter_handler holds a reference
    # to whichever Landscape-side handler is currently registered, so that
    # side can unobserve specifically that one (and only that one) before
    # re-registering each time "Process landscape" runs, without touching
    # the Habitat-side observer registered below.
    _land_filter_handler = {"fn": None}

    hab_state = {"selected_plants": []}   # populated by _on_hab_select below;
                                          # _on_run reuses it instead of re-parsing

    hab_apply_out = widgets.Output()

    def _apply_hab_filter(_change=None):
        sel_plants = hab_state["selected_plants"]
        with hab_apply_out:
            clear_output()
            if not sel_plants:
                return
            fsp = holder.df_plants_all[holder.df_plants_all["plant"].isin(sel_plants)]
            ql = hab_sp_qual_filter.value.split(" (")[0]
            if ql == "All species":
                display(widgets.HTML(
                    f"<span style='color:#1a7f37'>✅ All {len(fsp)} "
                    f"habitat species will be used.</span>"))
            else:
                qual_pass = set(_filtered_species(fsp, holder.phen, ql))
                n_pass = len(qual_pass)
                n_excl = len(fsp) - n_pass
                display(widgets.HTML(
                    f"<span style='color:#1a7f37'>✅ {n_pass} of "
                    f"{len(fsp)} habitat species will be used "
                    f"({n_excl} excluded by quality filter).</span>"))
    hab_sp_qual_filter.observe(_apply_hab_filter, names="value")

    def _on_hab_select(change):
        sel_names = list(hab_select.value)
        if not sel_names:
            hab_qual_panel.value = ""
            hab_state["selected_plants"] = []
            _apply_hab_filter()
            return
        sel_codes = holder.hab_list.loc[
            holder.hab_list["Habitat_name"].isin(sel_names),
            "Habitat_code"].tolist()

        # Gather plants from the selected habitats now (same timing as the
        # summary table below), instead of waiting until Run is clicked -
        # this matches how the Landscape level shows both together right
        # after "Process landscape". Also track which habitat(s) each
        # excluded plant came from, for the "Habitat affected" column below.
        full_sp_set = set(holder.df_plants_all["plant"])
        plants_set, plants_invalid = set(), set()
        plant_habitats = {}
        load_errors = []
        for code in sel_codes:
            hname = holder.hab_list.loc[
                holder.hab_list["Habitat_code"] == code, "Habitat_name"].iloc[0]
            try:
                hf  = find_habitat_file(input_data, code)
                hdf = pd.read_csv(hf, sep=";")
                for p in hdf["Plant"]:
                    (plants_set if p in full_sp_set else plants_invalid).add(p)
                    plant_habitats.setdefault(p, []).append(hname)
            except Exception as exc:
                load_errors.append(f"⚠️  Could not load habitat '{hname}': {exc}")
        hab_state["selected_plants"] = sorted(plants_set)

        errors_html = "".join(f"<div style='color:#c0392b;font-size:12px'>{e}</div>"
                              for e in load_errors)
        q_summary, q_details, q_note = _hab_quality_summary_html(
            sel_codes, holder.hab_list, input_data,
            holder.df_plants_all, holder.phen)
        exclusions_html = _missing_plants_html(
            sorted(plants_invalid), holder, plant_habitats=plant_habitats
        ) if plants_invalid else ""
        hab_qual_panel.value = (errors_html + q_summary + exclusions_html +
                                q_details + q_note +
                                (_QUAL_LEGEND if q_summary else ""))
        _apply_hab_filter()

    def _on_hab_sel_flt(change):
        sel_c = holder.hab_list.loc[
            holder.hab_list['Habitat_name'].isin(list(hab_select.value)),
            'Habitat_code'].tolist()
        counts = _hab_filter_counts(sel_c, input_data,
                                    holder.df_plants_all, holder.phen)
        _update_filter_options(hab_sp_qual_filter, counts)
    hab_select.observe(_on_hab_sel_flt, names='value')
    hab_select.observe(_on_hab_select, names="value")

    habitat_box = widgets.VBox([add_new_toggle, new_form_box,
                                widgets.HTML("<div style='font-size:12px;font-weight:bold;margin:6px 0 2px'>"
                                            "Select habitat(s) to simulate (hold Ctrl/Cmd to choose "
                                            "multiple, Shift to select a range):</div>"),
                                hab_select, hab_qual_panel,
                                _hab_sp_qual_header, _hab_sp_qual_explain,
                                hab_sp_qual_filter, hab_apply_out])

    raster_upload    = widgets.FileUpload(accept=".tif,.tiff,.img", multiple=False,
                                          description="Upload raster",
                                          tooltip="GeoTIFF landscape raster")
    desc_upload      = widgets.FileUpload(accept=".csv", multiple=False,
                                          description="Upload CSV description",
                                          tooltip="Raster description CSV")
    precomp_upload   = widgets.FileUpload(accept=".csv", multiple=False,
                                          tooltip="Precomputed landscape properties CSV")
    land_mode_toggle = widgets.RadioButtons(
        options=["Raster + description CSV", "Precomputed CSV"],
        layout=widgets.Layout(width="max-content"))
    land_upload_box  = widgets.VBox([raster_upload, desc_upload])

    # Populated by "Process landscape" below; _on_run reads from here instead
    # of re-parsing the raster and re-deriving species at simulation time.
    land_state = {"processed": False}

    land_process_btn = widgets.Button(description="Process landscape",
                                      button_style="success",
                                      tooltip="Parse the upload(s), detect habitats, "
                                              "and choose which species to include")
    land_process_out = widgets.Output(layout={"border": "1px solid #ddd", "padding": "6px"})

    def _on_land_mode(change):
        land_upload_box.children = (
            [raster_upload, desc_upload] if "Raster" in change["new"]
            else [precomp_upload])
        land_state["processed"] = False
        with land_process_out:
            clear_output()

    land_mode_toggle.observe(_on_land_mode, names="value")

    def _on_land_process(_):
        with land_process_out:
            clear_output()
            land_state["processed"] = False
            try:
                code_to_name = (dict(zip(holder.hab_list["Habitat_code"],
                                          holder.hab_list["Habitat_name"]))
                                if not holder.hab_list.empty else {})
                hab_name = lambda code: code_to_name.get(str(code), str(code))

                if "Raster" in land_mode_toggle.value:
                    rb = _get_bytes(raster_upload)
                    cb = _get_bytes(desc_upload)
                    if rb is None or cb is None:
                        display(widgets.HTML(_err(
                            "Upload both raster and description CSV.")))
                        return
                    with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
                        tmp.write(rb); tmp_path = tmp.name
                    arr, meta = load_raster_as_array(tmp_path)
                    clipped, _tf = clip_valid_raster_area(
                        arr, meta.get("transform"), meta.get("nodata", np.nan))
                    ci   = np.round(clipped).astype(int)
                    desc = prepare_landscape_description(
                        cb, meta.get("nodata", -9999), np.unique(ci))
                    desc["Value"] = desc["Value"].astype(int)
                    df_raster = land_raster_properties(
                        ci, meta.get("res", [1, 1])[0],
                            meta.get("res", [1, 1])[1], desc)
                    _res = meta.get("res", [1, 1])

                    land_state["raster_array"] = ci
                    land_state["pixel_size"]   = tuple(_res)
                    # Store the RAW (code-based) description for animation --
                    # hab_pollen_curves/hab_nectar_curves/hab_sugar_curves are
                    # keyed by habitat CODE (e.g. "WOODLOTS_PL"), not the
                    # display name, so val_to_hab built from this must match
                    # that representation or every animation frame silently
                    # comes back empty (no matches, no exception).
                    land_state["raster_description"] = desc

                    display(widgets.HTML(
                        f"<span style='font-size:12px'><b>Raster:</b> {ci.shape[1]}×{ci.shape[0]} pixels | "
                        f"<b>Cell size:</b> {_res[0]:.0f}×{_res[1]:.0f} m</span>"))
                    fig = plotting_landscape_elements(ci, desc)
                    display(fig); plt.close(fig)
                    if not holder.hab_list.empty:
                        fig2 = plotting_habitat_types(ci, desc, holder.hab_list)
                        display(fig2); plt.close(fig2)

                    valid = [h for h in df_raster["hab"].dropna().unique()
                             if str(h).strip() not in ("-1", "0", "nan", "")]
                    sel_hab_codes = [str(h) for h in valid]
                else:
                    cb = _get_bytes(precomp_upload)
                    if cb is None:
                        display(widgets.HTML(_err("Upload the precomputed CSV.")))
                        return
                    df_raster = pd.read_csv(BytesIO(cb))
                    land_state["raster_array"]       = None
                    land_state["raster_description"] = None
                    land_state["pixel_size"]          = (1, 1)

                    valid = [h for h in df_raster["hab"].dropna().unique()
                             if str(h).strip() not in ("-1", "0", "nan", "")]
                    sel_hab_codes = [str(h) for h in valid]
                    # No raster to preview - list the habitats from the
                    # uploaded description/properties file instead.
                    names = [hab_name(c) for c in sel_hab_codes]
                    display(widgets.HTML(
                        "<b>Habitats in uploaded file:</b> " + ", ".join(names)))

                land_state["df_raster"] = df_raster
                names = [hab_name(c) for c in sel_hab_codes]
                land_state["selected_habitat_codes"] = sel_hab_codes

                # Gather species present across the detected habitats, and
                # track which habitat(s) each plant came from (for the
                # "Habitat affected" column in the exclusions table below).
                full_sp_set = set(holder.df_plants_all["plant"])
                plants_set, plants_invalid = set(), set()
                plant_habitats = {}
                for code in sel_hab_codes:
                    hname = hab_name(code)
                    try:
                        hf  = find_habitat_file(input_data, code)
                        hdf = pd.read_csv(hf, sep=";")
                        for p in hdf["Plant"]:
                            (plants_set if p in full_sp_set else plants_invalid).add(p)
                            plant_habitats.setdefault(p, []).append(hname)
                    except Exception as exc:
                        print(f"⚠️  Could not load habitat '{hname}': {exc}")

                sel_sp_base = holder.df_plants_all[
                    holder.df_plants_all["plant"].isin(plants_set)].reset_index(drop=True)
                land_state["habitat_species_df"]  = sel_sp_base
                land_state["selected_species_df"] = sel_sp_base   # updated by filter below

                display(widgets.HTML(
                    _ok(f"Habitats detected: {names}") +
                    f"<br>Species available to model: {len(sel_sp_base)}"))

                # Per-habitat quality breakdown + the quality filter itself,
                # scoped to species actually present in these habitats.
                lq_summary, lq_details, lq_note = _landscape_quality_html(
                    sel_hab_codes, names, input_data,
                    holder.df_plants_all, holder.phen)
                if lq_summary:
                    display(widgets.HTML(lq_summary))
                if plants_invalid:
                    display(widgets.HTML(_missing_plants_html(
                        sorted(plants_invalid), holder, plant_habitats=plant_habitats)))
                if lq_details:
                    display(widgets.HTML(lq_details))
                if lq_note:
                    display(widgets.HTML(lq_note))
                display(widgets.HTML(_QUAL_LEGEND))
                display(_hab_sp_qual_header)
                display(_hab_sp_qual_explain)
                _lv_counts = _hab_filter_counts(
                    sel_hab_codes, input_data, holder.df_plants_all, holder.phen)
                _update_filter_options(hab_sp_qual_filter, _lv_counts)
                display(hab_sp_qual_filter)

                _land_apply_out = widgets.Output()

                def _apply_land_filter(_change=None, _fsp=sel_sp_base):
                    ql = hab_sp_qual_filter.value.split(" (")[0]
                    with _land_apply_out:
                        clear_output()
                        if ql == "All species":
                            land_state["selected_species_df"] = _fsp.copy()
                            display(widgets.HTML(
                                f"<span style='color:#1a7f37'>✅ All {len(_fsp)} "
                                f"landscape species will be used.</span>"))
                        else:
                            qual_pass = set(_filtered_species(_fsp, holder.phen, ql))
                            filtered = _fsp[_fsp["plant"].isin(qual_pass)].reset_index(drop=True)
                            land_state["selected_species_df"] = filtered
                            n_excl = len(_fsp) - len(filtered)
                            display(widgets.HTML(
                                f"<span style='color:#1a7f37'>✅ {len(filtered)} of "
                                f"{len(_fsp)} landscape species will be used "
                                f"({n_excl} excluded by quality filter).</span>"))

                # Applied live, with no separate confirmation step: run
                # once immediately (covers the dropdown's current value)
                # and again on every subsequent change via observe() below,
                # so the preview - and land_state, which _on_run reads at
                # Run time - are never out of sync with what the dropdown
                # currently shows.
                _apply_land_filter()
                # Unobserve by direct reference, NOT unobserve_all: this
                # widget is shared with the Habitat section above, which
                # registers its own independent "value" observer on it once
                # at setup time, and unobserve_all(name="value") would
                # remove that one too. _on_land_process can run more than
                # once per session (new raster, different filter, etc.),
                # and each run creates a fresh _apply_land_filter closure,
                # so _land_filter_handler tracks the current one to remove
                # before adding its replacement.
                if _land_filter_handler["fn"] is not None:
                    hab_sp_qual_filter.unobserve(_land_filter_handler["fn"], names="value")
                _land_filter_handler["fn"] = _apply_land_filter
                hab_sp_qual_filter.observe(_apply_land_filter, names="value")
                display(_land_apply_out)

                land_state["processed"] = True
            except Exception as exc:
                display(widgets.HTML(_err(f"Landscape processing failed: {exc}")))
                traceback.print_exc()

    land_process_btn.on_click(_on_land_process)
    landscape_box = widgets.VBox([land_mode_toggle, land_upload_box,
                                  land_process_btn, land_process_out])

    level_content = widgets.VBox([species_box])

    def _on_level(change):
        lv = change["new"]
        if lv == "Species":
            level_content.children = [species_box]
        elif lv == "Habitat":
            level_content.children = [habitat_box]
        else:
            level_content.children = [landscape_box]

    level_radio.observe(_on_level, names="value")

    # ── Step 4: Resource distribution ─────────────────────────────────────
    s4 = widgets.HTML(_step_html(4, "Resource distribution between flowering phases"))
    i_s4_box = widgets.HTML(
        '<div style="background:#f8f9fa;border-left:3px solid #6c8ebf;padding:8px 14px;margin:4px 0 8px;border-radius:0 6px 6px 0;max-width:860px;font-size:13px;line-height:1.5;">'
        'Sets the <b>share of a plant\'s total seasonal production</b> allocated to each flowering '
        'phase - <b>beginning</b>, <b>peak</b>, and <b>end</b> - directly implementing the <i>f</i> term '
        'of Equation 1 (Jachu\u0142a et al. 2021). The three values are automatically scaled to sum to '
        '100%, so entering e.g. 15 / 70 / 15 or 0.15 / 0.70 / 0.15 gives the same result. '
        'With the defaults below, <b>70% of total production falls in the peak phase and 15% each in '
        'the beginning and end phases</b> - regardless of how long each phase actually lasts, since the '
        'daily rate within a phase is that phase\'s share spread evenly across its own length, not a '
        'fixed rate multiplier. (One edge case: a phase that rounds to zero days long - possible for an '
        'extremely short flowering window - can\'t realise its share, and that share is dropped rather '
        'than causing an error.)'
        '</div>')
    rd_begin = widgets.FloatSlider(value=15, min=0, max=100, step=1,
                                   description="Beginning (%):",
                                   style={"description_width": "110px"},
                                   continuous_update=False,
                                   tooltip="Share of total seasonal production before peak")
    rd_peak  = widgets.FloatSlider(value=70, min=0, max=100, step=1,
                                   description="Peak (%):",
                                   style={"description_width": "110px"},
                                   continuous_update=False,
                                   tooltip="Share of total seasonal production during peak")
    rd_end   = widgets.FloatSlider(value=15, min=0, max=100, step=1,
                                   description="End (%):",
                                   style={"description_width": "110px"},
                                   continuous_update=False,
                                   tooltip="Share of total seasonal production after peak")

    # ── Step 5: Run ───────────────────────────────────────────────────────
    s5 = widgets.HTML(_step_html(5, "Run simulation"))
    i_s5_box = widgets.HTML(
        '<div style="background:#f8f9fa;border-left:3px solid #6c8ebf;padding:8px 14px;margin:4px 0 8px;border-radius:0 6px 6px 0;max-width:860px;font-size:13px;line-height:1.5;">'
        'Click <b>▶ Run simulation</b> to start. A progress bar tracks plant × year combinations '
        'processed. When complete, results appear below with download buttons for pollen, nectar '
        'and sugar curves (CSV), and an interactive plot panel for exploring daily production, '
        'seasonal trends, and - at landscape level - an animated map of resource distribution '
        'across the season. You can click <b>⏹ Stop</b> at any time to end the run early; '
        'results computed so far are kept and shown below.'
        '</div>')
    run_btn = widgets.Button(
        description=" ▶  Run simulation", button_style="success",
        layout=widgets.Layout(width="220px", height="40px"),
        icon="play", tooltip="Start the simulation with current settings")
    stop_btn = widgets.Button(
        description=" ⏹  Stop", button_style="danger",
        layout=widgets.Layout(width="120px", height="40px"),
        icon="stop", tooltip="Stop the running simulation", disabled=True)
    sim_out     = widgets.Output(layout=widgets.Layout(
        border="1px solid #ddd", padding="8px", min_height="60px"))
    result_area = widgets.VBox([])
    run_state   = {"cancel_event": None}

    def _on_stop(_):
        if run_state["cancel_event"] is not None:
            run_state["cancel_event"].set()
            stop_btn.disabled = True
            with sim_out:
                print("⏹  Stopping after the current plant-year finishes…")

    def _on_run(_):
        run_btn.disabled = True
        result_area.children = []

        years         = list(range(year_slider.value[0], year_slider.value[1] + 1))
        resource_dist = [rd_begin.value, rd_peak.value, rd_end.value]
        level         = level_radio.value
        taxonomy      = holder.df_plants_all[["plant", "genus", "family"]]
        # Habitat code → full name lookup (used in messages and DataFrames)
        code_to_name  = (dict(zip(holder.hab_list["Habitat_code"],
                                  holder.hab_list["Habitat_name"]))
                         if not holder.hab_list.empty else {})
        hab_name = lambda code: code_to_name.get(str(code), str(code))

        _raster_array       = None   # set only when raster uploaded
        _raster_description = None
        _raster_pixel_size  = (1, 1)
        df_raster           = pd.DataFrame()   # set only at Landscape level
        _n_habitat_species  = None

        with sim_out:
            clear_output()
            print(f"▶  Level: {level}  |  Years: {years[0]}–{years[-1]}  |  "
                  f"Resource distribution: {resource_dist}")

        # ── Validation / species resolution (fast, runs synchronously on
        #    the main thread - no need to background this part) ──────────
        if level == "Species":
            selected_plants = list(sp_select.value)
            if not selected_plants:
                with sim_out:
                    clear_output()
                    display(widgets.HTML(_warn("No species selected.")))
                run_btn.disabled = False
                return
            sel_hab_codes = []

        elif level == "Habitat":
            sel_hab_names = list(hab_select.value)
            if not sel_hab_names:
                with sim_out:
                    clear_output()
                    display(widgets.HTML(_warn("No habitats selected.")))
                run_btn.disabled = False
                return
            sel_hab_codes = holder.hab_list.loc[
                holder.hab_list["Habitat_name"].isin(sel_hab_names),
                "Habitat_code"].tolist()

            # Species were already gathered (and any exclusions shown, right
            # above the per-habitat summary table) when the habitats were
            # selected - see _on_hab_select above. Reuse that instead of
            # re-parsing every habitat file and showing the exclusions again.
            selected_plants = list(hab_state["selected_plants"])
            _n_habitat_species = len(selected_plants)   # across simulated habitats, before quality filter
            # Apply quality filter
            qlabel_hab = hab_sp_qual_filter.value.split(" (")[0]
            if qlabel_hab != "All species":
                qual_pass = set(_filtered_species(
                    holder.df_plants_all, holder.phen, qlabel_hab))
                selected_plants = [p for p in selected_plants if p in qual_pass]
                with sim_out:
                    print(f"ℹ️  Quality filter '{qlabel_hab}': "
                          f"{len(selected_plants)} species retained.")

        elif level == "Landscape":
            # Landscape now requires the "Process landscape" step (below the
            # upload widgets) to have been run first - it parses the raster
            # / precomputed CSV, shows the landscape preview and detected
            # habitats, and lets the quality filter be chosen and applied
            # *before* the simulation starts, instead of all of that
            # happening (too fast to review) at Run-simulation time.
            if not land_state.get("processed"):
                with sim_out:
                    clear_output()
                    display(widgets.HTML(_warn(
                        "Click 'Process landscape' above first (choose and apply "
                        "a quality filter there), then run the simulation.")))
                run_btn.disabled = False
                return

            _raster_array       = land_state.get("raster_array")
            _raster_description = land_state.get("raster_description")
            _raster_pixel_size  = land_state.get("pixel_size", (1, 1))
            df_raster           = land_state.get("df_raster", pd.DataFrame())
            sel_hab_codes       = land_state.get("selected_habitat_codes", [])

            habitat_species_df  = land_state.get("habitat_species_df", pd.DataFrame())
            selected_species_df = land_state.get("selected_species_df", pd.DataFrame())
            selected_plants     = sorted(selected_species_df["plant"].tolist())
            _n_habitat_species  = len(habitat_species_df)   # across simulated habitats, before quality filter
            if not selected_plants:
                with sim_out:
                    clear_output()
                    display(widgets.HTML(_warn(
                        "No species left after the quality filter - widen the "
                        "filter in 'Process landscape' above, or check the "
                        "habitats detected.")))
                run_btn.disabled = False
                return
            with sim_out:
                print(f"ℹ️  {len(selected_plants)} of {_n_habitat_species} species "
                      f"(across simulated habitats) will be simulated, per the "
                      f"filter applied in 'Process landscape' above.")

        # ── Everything below is the part that can take a while - run it in
        #    a background thread so the Stop button stays clickable. The
        #    background thread does *only* pure computation; every widget
        #    update it triggers is marshalled back onto the main/kernel
        #    thread via call_soon_threadsafe, which is the safe way to
        #    touch ipywidgets from another thread in Jupyter/Voilà. ───────
        stop_btn.disabled = False
        cancel_event = threading.Event()
        run_state["cancel_event"] = cancel_event
        main_loop = asyncio.get_event_loop()
        # Capture the *current* contextvars context (this is what carries
        # the kernel's parent-request identity used by Output widgets to
        # route print()/display() calls to the right widget). Threads start
        # with a blank context, so scheduling work via call_soon_threadsafe
        # from the worker thread would otherwise silently lose this,
        # causing "with sim_out:" / "with plot_out:" output to go nowhere.
        ui_ctx = contextvars.copy_context()

        progress_bar = widgets.IntProgress(
            value=0, min=0, max=max(len(selected_plants) * len(years), 1),
            description="Simulating:", bar_style="info",
            layout=widgets.Layout(width="480px"))
        progress_lbl = widgets.HTML(f"0 / {progress_bar.max} plant-years")
        with sim_out:
            display(widgets.HBox([progress_bar, progress_lbl]))

        # ipywidgets' Comm channel can't keep up with one message per
        # plant-year on a large run (many hundreds to low thousands of
        # ticks): pushing every single tick to the frontend can leave the
        # progress bar visually stuck partway through even though the
        # backend keeps running to completion. Coalescing ticks and
        # pushing to the widget only every _TICK_BATCH_SIZE ticks cuts
        # the message volume drastically, with guaranteed flushes at
        # plant boundaries and at the very end so the bar still always
        # lands exactly on `max`.
        #
        # _flush_ticks is called from both the worker thread (via
        # on_tick, mid-run) and the main thread (via on_plant_done, and
        # the final flush in _worker once the worker has finished) -
        # _pending_lock makes the read-then-reset in here atomic across
        # those two threads.
        _TICK_BATCH_SIZE = 20
        _pending = {"n": 0}
        _pending_lock = threading.Lock()

        def _flush_ticks():
            with _pending_lock:
                n = _pending["n"]
                _pending["n"] = 0
            if n == 0:
                return

            def _bump():
                # An uncaught exception in a call_soon_threadsafe callback
                # is swallowed by asyncio's default exception handler
                # (logged to the server console only, never shown in the
                # notebook), so without this guard a failure here would be
                # invisible in the UI - the same reasoning behind the
                # try/except in _finish_run below.
                try:
                    progress_bar.value = min(progress_bar.value + n, progress_bar.max)
                    progress_lbl.value = f"{progress_bar.value} / {progress_bar.max} plant-years"
                except Exception:
                    tb = traceback.format_exc()
                    _console_log(f"[FRC] progress bar update failed:\n{tb}")
                    sim_out.append_stdout(f"❌ Progress update failed:\n{tb}")
            main_loop.call_soon_threadsafe(_bump, context=ui_ctx)

        def on_tick(n):
            with _pending_lock:
                _pending["n"] += n
                reached_batch = _pending["n"] >= _TICK_BATCH_SIZE
            if reached_batch:
                _flush_ticks()

        def on_plant_done(plant, plant_no, year_doys, production_warning=None):
            # capture_output() redirects sys.stdout / the IPython display
            # hook globally (process-wide, NOT thread-local) -- calling it
            # from this background worker thread, potentially in quick
            # succession across species, risks one capture clobbering
            # another's redirected output before it's read back out, which
            # would silently drop that species' result rather than raise
            # anything visible. Deferring the whole capture (not just the
            # display push) into the main-thread callback keeps every
            # capture_output() call serialised on one thread, which is
            # actually thread-safe.
            def _capture_and_push():
                _flush_ticks()   # keep the bar in step with each plant's own report
                try:
                    with capture_output() as cap:
                        print_prediction_quality(plant, plant_no, holder.phen,
                                                 year_doys=year_doys,
                                                 is_observed=state["phen_dates"] is not None,
                                                 production_warning=production_warning)
                    _push_captured(sim_out, cap)
                except Exception:
                    tb = traceback.format_exc()
                    _console_log(f"[FRC] on_plant_done failed for '{plant}':\n{tb}")
                    sim_out.append_stdout(f"❌ Failed to report on '{plant}':\n{tb}")
            main_loop.call_soon_threadsafe(_capture_and_push, context=ui_ctx)

        def _finish_run(ComboP, ComboN, ComboS, skipped, cancelled):
            # Runs on the main thread (scheduled via call_soon_threadsafe) -
            # safe to create/display widgets and plots here.
            try:
                state["ComboP"] = ComboP
                state["ComboN"] = ComboN
                state["ComboS"] = ComboS

                if ComboP.empty:
                    with capture_output() as _cap:
                        if cancelled:
                            display(widgets.HTML(_warn("Stopped before any results were produced.")))
                        else:
                            display(widgets.HTML(_warn("No results - all plant-year combinations were skipped.")))
                            if skipped:
                                print(f"\n{len(skipped)} skip reason(s):")
                                # Show first unique reason only - avoids 100 identical lines
                                seen = set()
                                for plant, reason in skipped:
                                    key = reason.split("Year")[0].strip() + reason.split(":")[-1].strip()
                                    if key not in seen:
                                        print(f"   {plant}: {reason}")
                                        seen.add(key)
                                    if len(seen) >= 5:
                                        print(f"   … ({len(skipped)} total)")
                                        break
                            else:
                                display(widgets.HTML(_warn(
                                    "No plants were processed at all - check species selection.")))
                    _push_captured(sim_out, _cap)
                    return

                # Skipped plant-year report
                if skipped:
                    with capture_output() as _cap:
                        print(f"\n⚠️  {len(skipped)} plant-year(s) skipped:")
                        for plant, reason in skipped[:20]:
                            print(f"   {plant}: {reason}")
                        if len(skipped) > 20:
                            print(f"   … and {len(skipped)-20} more.")
                    _push_captured(sim_out, _cap)

                # GDD fallback report
                fallbacks = get_gdd_fallback_report(
                    selected_plants, years, holder.df_plants_all,
                    holder.prod, holder.dens, holder.phen, state["temp_data"])
                if fallbacks:
                    with capture_output() as _cap:
                        display(widgets.HTML(_gdd_fallback_html(fallbacks)))
                    _push_captured(sim_out, _cap)

                # Habitat / landscape aggregation
                HabP = HabN = HabS = None
                LandP = LandN = LandS = None
                lc_pollen = lc_nectar = lc_sugar = None
                lc_pollen_wide = lc_nectar_wide = lc_sugar_wide = None
                hab_pollen_curves = hab_nectar_curves = hab_sugar_curves = None
                hab_pollen_curves_wide = hab_nectar_curves_wide = hab_sugar_curves_wide = None

                if level in ("Habitat", "Landscape"):
                    with capture_output() as _cap:
                        print("\n⏳ Aggregating to habitat level…")
                    _push_captured(sim_out, _cap)
                    HabP_list, HabN_list, HabS_list = [], [], []
                    hab_p_list, hab_n_list, hab_s_list = [], [], []
                    for code in sel_hab_codes:
                        try:
                            hp, hn, hs, hab_p, hab_n, hab_s = floral_resource_habitat_curve(
                                code,
                                ComboP[_DAY_COLS_SPECIES],
                                ComboN[_DAY_COLS_SPECIES],
                                ComboS[_DAY_COLS_SPECIES],
                                input_data)
                            HabP_list.append(hp.copy())
                            HabN_list.append(hn.copy())
                            HabS_list.append(hs.copy())
                            hab_p_list.append(hab_p)
                            hab_n_list.append(hab_n)
                            hab_s_list.append(hab_s)
                        except Exception as exc:
                            with capture_output() as _cap:
                                print(f"⚠️  Habitat '{hab_name(code)}': {exc}")
                            _push_captured(sim_out, _cap)
                    if HabP_list:
                        HabP = pd.concat(HabP_list, ignore_index=True).merge(
                            taxonomy, on="plant", how="left")
                        HabN = pd.concat(HabN_list, ignore_index=True).merge(
                            taxonomy, on="plant", how="left")
                        HabS = pd.concat(HabS_list, ignore_index=True).merge(
                            taxonomy, on="plant", how="left")
                        # Replace habitat codes with full names for readable plots/messages
                        for df in (HabP, HabN, HabS):
                            df["hab"] = df["hab"].map(code_to_name).fillna(df["hab"])
                        # Per-habitat daily curves for animation (long/melted format --
                        # do not repurpose for the download buttons below, since
                        # visualization.py's animation functions expect this exact shape)
                        hab_pollen_curves = pd.concat(hab_p_list, ignore_index=True)
                        hab_nectar_curves = pd.concat(hab_n_list, ignore_index=True)
                        hab_sugar_curves  = pd.concat(hab_s_list, ignore_index=True)
                        # Same data, pivoted to wide (hab, year, 1..366) for CSV export --
                        # a separate copy, since the melted versions above are relied on
                        # elsewhere in their long form.
                        def _melted_to_wide(df, value_col):
                            return (df.pivot_table(index=["hab", "year"], columns="day",
                                                   values=value_col)
                                      .reset_index())
                        hab_pollen_curves_wide = _melted_to_wide(hab_pollen_curves, "pollen_prod_per_m2_habitat")
                        hab_nectar_curves_wide = _melted_to_wide(hab_nectar_curves, "nectar_prod_per_m2_habitat")
                        hab_sugar_curves_wide  = _melted_to_wide(hab_sugar_curves,  "sugar_prod_per_m2_habitat")

                if level == "Landscape" and not df_raster.empty and HabP is not None:
                    with capture_output() as _cap:
                        print("⏳ Aggregating to landscape level…")
                    _push_captured(sim_out, _cap)
                    try:
                        # Map raster hab codes → full names to match HabP/N/S
                        df_raster_named = df_raster.copy()
                        df_raster_named["hab"] = df_raster_named["hab"].map(
                            code_to_name).fillna(df_raster_named["hab"])
                        # Build name-mapped columns for landscape function
                        _hab_cols_named = ["plant", "year", "hab"] + list(range(1, 367))
                        LandP, LandN, LandS, lc_pollen, lc_nectar, lc_sugar = floral_resource_landscape_curve(
                            HabP[_hab_cols_named],
                            HabN[_hab_cols_named],
                            HabS[_hab_cols_named],
                            df_raster_named)
                        LandP = LandP.merge(taxonomy, on="plant", how="left")
                        LandN = LandN.merge(taxonomy, on="plant", how="left")
                        LandS = LandS.merge(taxonomy, on="plant", how="left")
                        # Replace habitat codes with full names in landscape DataFrames
                        for df in (LandP, LandN, LandS):
                            if "hab" in df.columns:
                                df["hab"] = df["hab"].map(code_to_name).fillna(df["hab"])
                        # Cumulative landscape curves, pivoted to wide (year, 1..366) for
                        # CSV export -- lc_pollen/lc_nectar/lc_sugar come back melted
                        # (year, day, value) from floral_resource_landscape_curve.
                        def _melted_to_wide_land(df, value_col):
                            return (df.pivot_table(index="year", columns="day",
                                                   values=value_col)
                                      .reset_index())
                        lc_pollen_wide = _melted_to_wide_land(lc_pollen, "pollen_prod_per_m2_landscape")
                        lc_nectar_wide = _melted_to_wide_land(lc_nectar, "nectar_prod_per_m2_landscape")
                        lc_sugar_wide  = _melted_to_wide_land(lc_sugar,  "sugar_prod_per_m2_landscape")
                    except Exception as exc:
                        with capture_output() as _cap:
                            print(f"⚠️  Landscape aggregation failed: {exc}")
                        _push_captured(sim_out, _cap)

                with capture_output() as _cap:
                    if cancelled:
                        print(f"\n⏹  Stopped early - showing partial results for "
                              f"{ComboP['plant'].nunique()} of {len(selected_plants)} species.")
                    else:
                        print(f"\n✅ Complete - {len(selected_plants)} species × {len(years)} year(s).")
                _push_captured(sim_out, _cap)

                # Download buttons - shared status widget keeps button row stable.
                # Each level only shows the buttons relevant to it: Species gets the
                # plain species curves; Habitat gets habitat-cumulative + habitat-by-
                # species; Landscape gets landscape-cumulative + landscape-by-species/
                # habitat only (not the intermediate habitat-level curves too, even
                # though HabP/hab_*_curves_wide are still computed as a step toward
                # landscape aggregation). All blocks are also gated on `is not None`,
                # not just `level ==`, so a failed aggregation -- caught and reported
                # above -- doesn't leave a button pointing at nothing.
                out_dir    = str(output_data)
                save_status = widgets.Output()
                dl_btns = []
                if level == "Species":
                    dl_btns += [
                        _download_button("💾 Pollen CSV", lambda: ComboP,
                                         os.path.join(out_dir, "pollen_curves.csv"), save_status),
                        _download_button("💾 Nectar CSV", lambda: ComboN,
                                         os.path.join(out_dir, "nectar_curves.csv"), save_status),
                        _download_button("💾 Sugar CSV",  lambda: ComboS,
                                         os.path.join(out_dir, "sugar_curves.csv"), save_status),
                    ]

                if level == "Habitat" and hab_pollen_curves_wide is not None:
                    dl_btns += [
                        _download_button("💾 Pollen CSV (habitat)", lambda: hab_pollen_curves_wide,
                                         os.path.join(out_dir, "pollen_curves_habitat.csv"), save_status),
                        _download_button("💾 Nectar CSV (habitat)", lambda: hab_nectar_curves_wide,
                                         os.path.join(out_dir, "nectar_curves_habitat.csv"), save_status),
                        _download_button("💾 Sugar CSV (habitat)",  lambda: hab_sugar_curves_wide,
                                         os.path.join(out_dir, "sugar_curves_habitat.csv"), save_status),
                    ]
                if level == "Habitat" and HabP is not None:
                    dl_btns += [
                        _download_button("💾 Pollen CSV (habitat, by species)", lambda: HabP,
                                         os.path.join(out_dir, "pollen_curves_habitat_by_species.csv"), save_status),
                        _download_button("💾 Nectar CSV (habitat, by species)", lambda: HabN,
                                         os.path.join(out_dir, "nectar_curves_habitat_by_species.csv"), save_status),
                        _download_button("💾 Sugar CSV (habitat, by species)",  lambda: HabS,
                                         os.path.join(out_dir, "sugar_curves_habitat_by_species.csv"), save_status),
                    ]
                if lc_pollen_wide is not None:
                    dl_btns += [
                        _download_button("💾 Pollen CSV (landscape)", lambda: lc_pollen_wide,
                                         os.path.join(out_dir, "pollen_curves_landscape.csv"), save_status),
                        _download_button("💾 Nectar CSV (landscape)", lambda: lc_nectar_wide,
                                         os.path.join(out_dir, "nectar_curves_landscape.csv"), save_status),
                        _download_button("💾 Sugar CSV (landscape)",  lambda: lc_sugar_wide,
                                         os.path.join(out_dir, "sugar_curves_landscape.csv"), save_status),
                    ]
                if LandP is not None:
                    dl_btns += [
                        _download_button("💾 Pollen CSV (landscape, by species/habitat)", lambda: LandP,
                                         os.path.join(out_dir, "pollen_curves_landscape_by_species_habitat.csv"), save_status),
                        _download_button("💾 Nectar CSV (landscape, by species/habitat)", lambda: LandN,
                                         os.path.join(out_dir, "nectar_curves_landscape_by_species_habitat.csv"), save_status),
                        _download_button("💾 Sugar CSV (landscape, by species/habitat)",  lambda: LandS,
                                         os.path.join(out_dir, "sugar_curves_landscape_by_species_habitat.csv"), save_status),
                    ]

                # Plots
                from visualization import (interactive_plant_plots,
                                            interactive_habitat_plots,
                                            interactive_landscape_plots)
                plot_out = widgets.Output()
                # capture_output() + _push_captured, not a plain "with
                # plot_out:": _finish_run runs via call_soon_threadsafe, so
                # this isn't part of a "live" kernel request any more - see
                # _push_captured's docstring above. A bare "with plot_out:"
                # would silently drop everything shown inside it under
                # those conditions.
                with capture_output() as _cap:
                    # Warning if quality filter was applied
                    if level in ("Habitat", "Landscape"):
                        ql = hab_sp_qual_filter.value.split(" (")[0]
                        if ql != "All species":
                            n_used = len(selected_plants)
                            n_full = _n_habitat_species
                            display(widgets.HTML(
                                f"<div style='background:#fff3cd;border:1px solid #ffc107;"
                                f"border-radius:6px;padding:6px 12px;margin:4px 0 8px;"
                                f"font-size:12px;max-width:860px'>"
                                f"⚠️ <b>Phenology model quality filter applied:</b> simulation restricted to "
                                f"<b>{n_used}</b> of {n_full} species (across simulated habitats). "
                                f"Plants excluded by the filter are absent from all plots.</div>"))
                    if level == "Species":
                        interactive_plant_plots(ComboP, ComboN, ComboS)
                    elif level == "Habitat" and HabP is not None:
                        interactive_habitat_plots(HabP, HabN, HabS)
                    elif level == "Landscape" and LandP is not None:
                        interactive_landscape_plots(
                            LandP, LandN, LandS,
                            raster_array       = _raster_array,
                            raster_description = _raster_description,
                            hab_pollen_curves  = hab_pollen_curves,
                            hab_nectar_curves  = hab_nectar_curves,
                            hab_sugar_curves   = hab_sugar_curves,
                            output_dir         = output_data,
                            pixel_size         = _raster_pixel_size)
                _push_captured(plot_out, _cap)

                result_area.children = [
                    widgets.HTML("<hr><b>Results</b>"),
                    widgets.HBox(dl_btns),
                    save_status,
                    plot_out,
                ]
            except Exception:
                # Without this, an exception anywhere above (aggregation,
                # plotting, download-button setup) propagates out of a
                # call_soon_threadsafe callback, where asyncio's default
                # exception handler swallows it - logged to the server
                # console at best, never shown in the app, leaving the run
                # looking complete (progress bar full, Run button
                # re-enabled) with no results ever appearing. Surface it in
                # sim_out instead, the same way _worker already does for
                # failures in _run_simulation itself.
                tb = traceback.format_exc()
                with capture_output() as _cap:
                    print(f"❌ Failed while preparing results:\n{tb}")
                _push_captured(sim_out, _cap)
            finally:
                run_btn.disabled  = False
                stop_btn.disabled = True
                run_state["cancel_event"] = None

        def _worker():
            try:
                ComboP, ComboN, ComboS, skipped, cancelled = _run_simulation(
                    holder, years, selected_plants, resource_dist,
                    state["phen_dates"], state["temp_data"],
                    state.get("latitude"), state.get("longitude"),
                    on_tick=on_tick, on_plant_done=on_plant_done,
                    cancel_event=cancel_event)
            except Exception:
                tb = traceback.format_exc()

                def _fail():
                    sim_out.append_stdout(f"❌ Simulation failed:\n{tb}")
                    run_btn.disabled  = False
                    stop_btn.disabled = True
                    run_state["cancel_event"] = None
                main_loop.call_soon_threadsafe(_fail, context=ui_ctx)
                return

            main_loop.call_soon_threadsafe(_flush_ticks, context=ui_ctx)
            main_loop.call_soon_threadsafe(
                lambda: _finish_run(ComboP, ComboN, ComboS, skipped, cancelled),
                context=ui_ctx)

        threading.Thread(target=_worker, daemon=True).start()

    run_btn.on_click(_on_run)
    stop_btn.on_click(_on_stop)

    # ── Assemble UI ───────────────────────────────────────────────────────
    ui = widgets.VBox([
        header,
        s0, i_s0_box, env_status,
        s1, i_s1_box, phen_radio, phen_input_box, process_phen_btn, phen_status,
        s2, i_s2_box, year_slider,
        s3, i_s3_box, level_radio, level_content,
        s4, i_s4_box, rd_begin, rd_peak, rd_end,
        s5, i_s5_box, widgets.HBox([run_btn, stop_btn]), sim_out,
        result_area,
    ], layout=widgets.Layout(padding="10px 0"))

    display(ui)
