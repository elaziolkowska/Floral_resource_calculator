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
import datetime
import html
import io
import os
import re
import sys
import tempfile
import threading
from types import SimpleNamespace
import traceback
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ipywidgets as widgets
from IPython.display import clear_output, display
from IPython.display import HTML as _IPyHTML
from IPython.utils.capture import capture_output
from ipyleaflet import Map, Marker, Rectangle, ImageOverlay, basemaps

from env_utils import (
    find_habitat_file, build_habitat_file_cache,
    register_session_habitat, _session_habitat_files,
    fetch_openmeteo_temperature, diagnose_missing_plants,
    read_habitat_composition, resolve_species_table,
    PHENOLOGY_REQUIRED_COLUMNS, HABITAT_REQUIRED_COLUMNS, InputDataError,
)
from report_html import (
    _ok, _warn, _err, _step_html,
    _TABLE_BORDER, _TABLE_HEADER_BG, _EXCLUSION_CATEGORY_LABELS,
    _missing_plants_html, _gdd_fallback_html,
    _QUAL_BADGE, _QUAL_LEGEND, _QUAL_LEGEND_BODY, _make_quality_html,
    _filtered_species, _hab_filter_counts, _hab_quality_summary_html,
    _landscape_quality_html,
)
from preprocessing import (
    load_raster_as_array,
    clip_valid_raster_area,
    prepare_landscape_description,
    read_csv_flexible,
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
    ex = getattr(upload_widget, "_frc_example", None)
    if ex is not None:               # "Load default example" was used
        return ex[1]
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
    ex = getattr(upload_widget, "_frc_example", None)
    if ex is not None:
        return read_csv_flexible(ex[1]), ex[0]
    fname = (list(val.keys())[0] if isinstance(val, dict)
             else (val[0].get("name", "file.csv") if isinstance(val, (tuple, list))
                   else "file.csv"))
    return read_csv_flexible(data), fname


def _species_msgs_html(msgs, max_items=15):
    """Collapsible list of PlantNo / species-name messages from resolve_species_table."""
    import html as _html
    items = "".join(f"<li>{_html.escape(m)}</li>" for m in msgs[:max_items])
    more = (f"<li>... and {len(msgs) - max_items} more</li>"
            if len(msgs) > max_items else "")
    return _warn(f"<details><summary>{len(msgs)} species note(s): rows are matched by "
                 f"PlantNo (click to see)</summary><ul style='margin:4px 0'>"
                 f"{items}{more}</ul></details>")


# ---------------------------------------------------------------------------
# Download button helper
# ---------------------------------------------------------------------------

def _sanitize_filename_part(label):
    """Collapse a user-typed label into safe filename characters only."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", label.strip())
    return cleaned.strip("_")


def _unique_output_path(output_dir, stem, ext, label=None):
    """
    Build a save path that never silently overwrites an existing file -
    shared by every CSV/log download button and the animation-save helper
    in visualization.py (same naming rule, so a labelled run's files are
    all easy to recognise together regardless of which button produced
    them).

    With a label, the filename is `<stem>_<label>.<ext>`; without one, it
    falls back to a timestamp instead of the bare stem alone, since two
    saves of the same output would otherwise still collide. Either way, if
    the resulting name is already taken, a numeric suffix (_2, _3, ...) is
    appended until it isn't.
    """
    full_stem = stem
    if label:
        safe_label = _sanitize_filename_part(label)
        if safe_label:
            full_stem += f"_{safe_label}"
    if not label:
        full_stem += f"_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

    path = os.path.join(str(output_dir), f"{full_stem}.{ext}")
    n = 2
    while os.path.exists(path):
        path = os.path.join(str(output_dir), f"{full_stem}_{n}.{ext}")
        n += 1
    return path


_RES_UNITS = {"Pollen": "pollen", "Nectar": "nectar", "Sugar": "sugar"}


def _csv_tooltip(label):
    """Hover description of a results CSV button, derived from its label
    (e.g. '💾 Pollen CSV (habitat, by species)')."""
    m = re.search(r"(Pollen|Nectar|Sugar) CSV(?: \(([^)]*)\))?", label)
    if not m:
        return None
    res = _RES_UNITS[m.group(1)]
    variant = (m.group(2) or "").strip()
    day = "daily columns 1-366 (day of year)"
    unit = f"daily {res} production in mg/m\u00b2 per day"
    stem = f"{res}_curves"
    if variant == "":
        what = (f"Species level. One row per species and simulated year (columns: plant, year, "
                f"{day}). Values are {unit} for the species at 100 % cover.")
    elif variant == "habitat":
        stem += "_habitat"
        what = (f"Habitat total. One row per habitat and simulated year (columns: hab, year, "
                f"{day}). Values are {unit} for the whole habitat: all species summed, each "
                "weighted by its cover share.")
    elif variant == "habitat, by species":
        stem += "_habitat_by_species"
        what = (f"Habitat, by species. One row per species, habitat and year (columns: plant, "
                f"year, {day}, hab, genus, family). Each species' curve is already scaled by its "
                f"cover in that habitat, so it is its contribution to the habitat total ({unit}).")
    elif variant == "landscape":
        stem += "_landscape"
        what = (f"Landscape total. One row per simulated year (columns: year, {day}). Values "
                f"are {unit} per m\u00b2 of the whole landscape: habitat totals weighted by their "
                "area share (area without a defined habitat contributes nothing).")
    elif variant == "landscape, by species/habitat":
        stem += "_landscape_by_species_habitat"
        what = (f"Landscape, by species and habitat. One row per species, habitat and year "
                f"(columns: plant, year, {day}, hab, genus, family). Each curve is that species' "
                f"contribution within that habitat after weighting by the habitat's area share "
                f"({unit}); summing all rows of a year gives the landscape total.")
    else:
        return None
    return (what + f" Saved as {stem}[_label].csv in Data/Output_data; an existing file is "
            "never overwritten.")


def _download_button(label, data_fn, filepath, shared_out=None, on_saved=None, tooltip=None):
    """
    Button that saves data_fn() result to filepath when clicked.

    Parameters
    ----------
    label : str
    data_fn : callable  returning DataFrame, str, or bytes
    filepath : str, Path, or callable
        Where to save. A callable is invoked fresh on each click (not once
        at button-creation time) - used for a save-path that depends on a
        label field the person can still be editing after this button was
        built, e.g. a run's shared "Save as" field (see _unique_output_path).
    shared_out : widgets.Output or None
        If provided, status messages go here (shared across buttons).
        If None, a private Output is created and returned inside a VBox.
    on_saved : callable(filename) or None
        Called after a successful save (used to list a run's saved files in the log).
    """
    btn = widgets.Button(description=label, button_style="", icon="download",
                         layout=widgets.Layout(width="auto"),
                         tooltip=(tooltip if tooltip else
                                  f"Save to {filepath}" if not callable(filepath)
                                  else "Save to your Data/Output_data folder"))
    private_out = widgets.Output() if shared_out is None else None
    out = private_out if shared_out is None else shared_out

    def on_click(_):
        with out:
            clear_output()
            try:
                fp = filepath() if callable(filepath) else filepath
                content = data_fn()
                if hasattr(content, "to_csv"):
                    content.to_csv(fp, index=False)
                elif isinstance(content, str):
                    # Explicit utf-8 - the log/text content here can contain
                    # emoji (✅, ⏳, ⚠️, …), and write_text()'s platform
                    # default encoding is cp1252/"charmap" on Windows, which
                    # can't represent them and raises UnicodeEncodeError.
                    Path(fp).write_text(content, encoding="utf-8")
                else:
                    Path(fp).write_bytes(content)
                display(widgets.HTML(_ok(f"Saved: {Path(fp).name}")))
                if on_saved is not None:
                    on_saved(Path(fp).name)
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


def _output_widget_to_text(output_widget):
    """
    Reconstruct a plain-text transcript of everything an ipywidgets Output
    widget has accumulated (stdout plus any displayed HTML), for saving as
    a standalone log file - independent of _push_captured, which only
    writes forward into the widget, never back out of it. HTML output
    (warnings, the quality-filter summary, etc.) is tag-stripped rather
    than skipped, so the log file reads as plain text but keeps the
    content.
    """
    lines = []
    for out in output_widget.outputs:
        otype = out.get("output_type")
        if otype == "stream":
            lines.append(out.get("text", ""))
        elif otype in ("display_data", "execute_result"):
            data = out.get("data", {})
            # text/html first, not text/plain: an IPython.display.HTML
            # object (used for the per-species phenology report) carries
            # BOTH keys, and its text/plain is just "<IPython.core.display.
            # HTML object>" - the real content is in text/html. Only fall
            # back to text/plain for things that have no html rendering at
            # all (e.g. an ipywidgets.HTML widget's own repr, which is a
            # truncated "HTML(value=\"...\")" best-effort salvage, not
            # something to prefer over real content when both exist).
            if "text/html" in data:
                text = data["text/html"]
                # The per-species phenology report (print_prediction_quality)
                # wraps its per-year DOY table in a <details>/<summary> so it
                # stays collapsed on screen, with a "click to show ..." hint
                # that only makes sense when there's something to click. In a
                # static log file that hint is just noise, and the <table>
                # rows would otherwise get mashed into one line by the
                # generic tag-strip below - so handle both before it runs.
                text = re.sub(
                    r"<br>\s*<span[^>]*>[^<]*click to show[^<]*</span>",
                    "", text)
                text = re.sub(r"<tr[^>]*>", "\n    ", text)
                text = re.sub(r"</tr>", "", text)
                text = re.sub(r"<[^>]+>", " ", text)
                lines.append(html.unescape(re.sub(r"[ \t]+", " ", text)).strip())
            elif "text/plain" in data:
                lines.append(data["text/plain"])
    return "\n".join(lines)


def _make_expandable_option(label_html, detail_html, start_open=False):
    """
    One row of a 'list the options, click ⓘ to expand details' panel: a
    label, a small info-circle button next to it, and a detail block that
    toggles open/closed on click (collapsed by default unless
    start_open=True). Returns a VBox - drop it straight into a layout.
    """
    info_btn = widgets.Button(
        icon="info-circle", button_style="info",
        layout=widgets.Layout(width="34px", height="28px"),
        tooltip="Click to show/hide details")
    detail = widgets.HTML(
        '<div style="background:#F6EFD9;border-left:3px solid #9AA45A;'
        'padding:6px 12px;margin:4px 0 6px;border-radius:0 6px 6px 0;">'
        + detail_html + '</div>',
        layout=widgets.Layout(display=None if start_open else "none"))

    def _toggle(_):
        detail.layout.display = None if detail.layout.display == "none" else "none"
    info_btn.on_click(_toggle)

    row = widgets.HBox([widgets.HTML(f"<span style='font-size:13px'>{label_html}</span>"),
                        info_btn])
    return widgets.VBox([row, detail])


def _fill_habitat_composition(box, items, editor_factory=None):
    """Habitat composition tab: per habitat, a collapsible block holding the
    composition pie and the 'species not possible to be simulated' table."""
    from visualization import plot_habitat_composition_pie
    _MISSING = "<i style='font-size:12px;color:#888'>{}</i>"
    blocks = []
    for item in items:
        pie_out = widgets.Output()
        with pie_out:
            fig = plot_habitat_composition_pie(item["cover_map"], item["name"])
            if fig is not None:
                display(fig)
            else:
                display(widgets.HTML(_MISSING.format(
                    "No composition (AverageCover) data available for this habitat.")))
        not_sim = widgets.HTML(item["not_sim_html"] or _MISSING.format(
            "All species in this habitat's composition list could be simulated."))
        # Pie is shown directly when the habitat block is opened; only the
        # not-simulated list is a further collapsible entry.
        inner = widgets.Accordion(children=[not_sim])
        inner.set_title(0, f"Species not possible to be simulated ({item['n_not_sim']})")
        inner.selected_index = None
        body = [pie_out, inner]
        if editor_factory is not None:
            edit_btn = widgets.Button(
                description="Edit composition", icon="pencil",
                tooltip="Change the cover of species, remove species or add species "
                        "to create a modified copy of this habitat (this session only).",
                layout=widgets.Layout(width="190px"))
            editor_box = widgets.VBox([])

            def _toggle(_b, item=item, editor_box=editor_box):
                editor_box.children = ([] if editor_box.children
                                       else [editor_factory(item)])
            edit_btn.on_click(_toggle)
            body += [widgets.HBox([edit_btn]), editor_box]
        outer = widgets.Accordion(children=[widgets.VBox(body)])
        outer.set_title(0, f"{item['name']} ({len(item['cover_map'])} species)")
        outer.selected_index = None
        blocks.append(outer)
    note = ("<div style='font-size:12px;color:#555;margin:2px 0 6px'><i>The number next "
            "to each habitat is the total number of species in its composition file; "
            "those that could not be simulated are listed inside.</i></div>")
    box.children = [widgets.HTML(note)] + blocks


def _fill_phenology_details(box, items):
    """Phenology modelling details tab: per habitat, a collapsible quality table."""
    note = ("<div style='font-size:12px;color:#555;margin:2px 0 6px'><i>The number "
            "next to each habitat is the number of its species that could be simulated "
            "(only these are shown) - see 'Habitat composition' for the rest.</i></div>")
    blocks = [widgets.HTML(note)]
    for item in items:
        body = widgets.HTML((item["table_html"] or
            "<i style='font-size:12px;color:#888'>No species could be simulated "
            "in this habitat.</i>"))
        acc = widgets.Accordion(children=[body])
        acc.set_title(0, f"{item['name']} ({item['n_sim']} species)")
        acc.selected_index = None
        blocks.append(acc)
    box.children = blocks


def _make_hab_tabs(general_children, get_items, extra_specs=(), editor_factory=None):
    """
    Tab widget: Overview | [extra tabs] | Habitat composition | Phenology
    modelling details. Tabs other than Overview are filled lazily the first
    time they are opened (Plotly charts built inside a hidden tab can get
    the wrong size). Returns (tab, refresh); call refresh() after the data
    behind get_items() changes.
    """
    specs = list(extra_specs) + [
        ("Habitat composition",
         lambda box: _fill_habitat_composition(box, get_items(), editor_factory)),
        ("Phenology modelling details",
         lambda box: _fill_phenology_details(box, get_items())),
    ]
    boxes = [widgets.VBox([]) for _ in specs]
    built = set()
    # Voila/JupyterLab cap each tab header at ~144px, which truncates longer
    # titles; let headers size to their text instead (style lives in the
    # always-rendered Overview tab).
    _tab_css = widgets.HTML(
        "<style>.jupyter-widgets.widget-tab > .p-TabBar .p-TabBar-tab,"
        ".jupyter-widgets.widget-tab > .lm-TabBar .lm-TabBar-tab,"
        ".jupyter-widgets.widget-tab > .widget-tab-bar .lm-TabBar-tab"
        "{flex:0 0 auto !important;max-width:none !important;}"
        ".jupyter-widgets.widget-tab .lm-TabBar-tabLabel,"
        ".jupyter-widgets.widget-tab .p-TabBar-tabLabel{overflow:visible !important;"
        "text-overflow:clip !important;}</style>")
    tab = widgets.Tab(children=[widgets.VBox([_tab_css] + list(general_children))] + boxes)
    tab.set_title(0, "Overview")
    for i, (title, _f) in enumerate(specs, start=1):
        tab.set_title(i, title)

    def _build(idx):
        if idx and (idx - 1) not in built:
            # shown while the (slow) content below is being built
            boxes[idx - 1].children = [widgets.HTML(
                "<div style='font-size:13px;color:#5E6B2A;padding:8px 2px'>\u23f3 <i>Loading...</i></div>")]
            specs[idx - 1][1](boxes[idx - 1])
            built.add(idx - 1)

    tab.observe(lambda ch: _build(ch["new"]), names="selected_index")

    def refresh():
        built.clear()
        for b in boxes:
            b.children = []
        _build(tab.selected_index or 0)
    return tab, refresh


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


_FRC_VERSION = "1.1.0"


def _quality_log_lines(selected_plants, holder, observed):
    """Plain-text phenology-model-quality table (log section 4)."""
    if observed:
        return ["Observed phenology dates were used: the GDD phenology model was not applied,",
                "so there are no model-quality figures for this run."]
    phen, dfp = holder.phen, holder.df_plants_all
    f = lambda v, s="": f"{v:.1f}{s}" if pd.notna(v) else "-"
    n = lambda v: f"{int(v)}" if pd.notna(v) and v > 0 else "-"
    out = [f"{'Species':<30}{'Stage':<7}{'Reliability':<26}{'RMSE':>8}{'MAE':>8}{'n':>8}  "
           f"{'GDD thr.':<14}{'T_base':>8}{'T_upper':>9}"]
    for plant in sorted(selected_plants):
        m = dfp[dfp["plant"] == plant]
        if m.empty:
            continue
        pno = int(m.iloc[0]["plant_no"])
        if phen is None or pno not in phen.index:
            continue
        p = phen.loc[pno]
        out.append(f"{plant:<30}{'Onset':<7}{str(p.get('RELIABILITY_start', '')):<26}"
                   f"{f(p.get('RMSE_start_days'), ' d'):>8}{f(p.get('MAE_start_days'), ' d'):>8}"
                   f"{n(p.get('n_used_start')):>8}  {f(p.get('GDD_start'), ' GDD'):<14}"
                   f"{f(p.get('Tbase_start'), ' C'):>8}{'-':>9}")
        out.append(f"{'':<30}{'End':<7}{str(p.get('RELIABILITY_end', '')):<26}"
                   f"{f(p.get('RMSE_end_days'), ' d'):>8}{f(p.get('MAE_end_days'), ' d'):>8}"
                   f"{n(p.get('n_used_end')):>8}  {f(p.get('GDD_duration'), ' GDD'):<14}"
                   f"{f(p.get('Tbase_duration'), ' C'):>8}{f(p.get('Tupper_duration'), ' C'):>9}")
    return out


def _build_run_log(info, transcript=""):
    """
    Assemble the plain-text simulation log from the run record `info`
    (settings, counts, warnings, quality lines, flowering DOY results, saved
    files) plus the raw run messages shown in 'Simulation details'.
    """
    import json
    bar, dash = "=" * 80, "-" * 80
    L = [bar, "FLORAL RESOURCE CALCULATOR (FRC Tool) - SIMULATION LOG", bar]
    kv = lambda k, v, w=24: L.append(f"{k:<{w}}{v}")
    kv("Run label", info.get("label") or "(none)")
    kv("Started", info.get("started", "-"))
    kv("Finished", info.get("finished", "(not finished)"))
    kv("Status", info.get("status", "-"))
    kv("Tool version", _FRC_VERSION)

    def sec(title):
        L.extend(["", dash, title, dash])

    sec("1. SETTINGS USED FOR THIS RUN")
    for k, v in info.get("settings", []):
        kv(k, v, 46)

    sec("2. INPUT DATA SUMMARY")
    for k, v in info.get("counts", []):
        kv(k, v, 72)
    hc = info.get("habitat_counts") or []
    if hc:
        L.append("")
        L.append(f"{'Habitat':<60}{'In composition':>15}{'Simulatable':>13}")
        for name, n_comp, n_sim in hc:
            L.append(f"{name[:58]:<60}{n_comp:>15}{n_sim:>13}")

    sec("3. WARNINGS AND NOTES")
    ws = info.get("warnings") or ["(none)"]
    L.extend(ws)

    mods = info.get("modified") or []
    if mods:
        sec("3b. USER-MODIFIED HABITAT COMPOSITIONS")
        L.append("These habitats differ from the published definitions. Changes are "
                 "listed against the habitat they were made from (cover in %).")
        for m in mods:
            L.append("")
            L.append(f"{m['name']}  (made from: {m['base']}"
                     + (f"; original habitat: {m['root_name']}" if m.get('root_name') and m['root_name'] != m['base'] else "")
                     + ")")
            for sp, old, new in m["changes"]:
                if old is None:
                    L.append(f"    {sp:<40} added: {new:g}")
                elif new is None:
                    L.append(f"    {sp:<40} removed (was {old:g})")
                else:
                    L.append(f"    {sp:<40} {old:g} -> {new:g}")

    sec("4. PHENOLOGY MODEL QUALITY (PER SPECIES)")
    L.extend(info.get("quality_lines") or ["(not available)"])

    sec("5. PHENOLOGY RESULTS - PREDICTED FLOWERING START-END (DAY OF YEAR)")
    doy = info.get("doy") or {}
    if not doy:
        L.append("(no results)")
    else:
        years = sorted({y for v in doy.values() for (y, _s, _e) in v})
        L.append("One row per species, one column per simulated year; each cell is start-end DOY.")
        L.append("")
        w = 9
        L.append(f"{'Species':<30}" + "".join(f"{y:>{w}}" for y in years)
                 + f"{'mean start':>12}{'mean end':>10}")
        for plant in sorted(doy):
            d = {y: (s, e) for (y, s, e) in doy[plant]}
            cells = "".join(f"{(str(d[y][0]) + '-' + str(d[y][1])) if y in d else '-':>{w}}"
                            for y in years)
            ss = [s for s, _e in d.values()]
            es = [e for _s, e in d.values()]
            ms = f"{sum(ss) / len(ss):.0f}" if ss else "-"
            me = f"{sum(es) / len(es):.0f}" if es else "-"
            L.append(f"{plant:<30}{cells}{ms:>12}{me:>10}")
        L.append("")
        L.append("Long format (one line per species-year), for use in a spreadsheet:")
        L.append("species ; year ; start_DOY ; end_DOY")
        for plant in sorted(doy):
            for (y, s, e) in sorted(doy[plant]):
                L.append(f"{plant} ; {y} ; {s} ; {e}")

    sec("6. FILES SAVED FROM THIS RUN (Data/Output_data)")
    L.extend(info.get("saved_files") or ["(none saved yet - use the Downloads buttons)"])

    sec("7. MACHINE-READABLE SETTINGS (for reproducing the run)")
    L.append(json.dumps(info.get("settings_json", {}), ensure_ascii=False))

    if transcript and transcript.strip():
        errs = [ln for ln in transcript.splitlines() if "\u274c" in ln or "Traceback" in ln]
        if errs:
            sec("8. ERRORS REPORTED DURING THE RUN")
            L.extend(errs)
    L.append(bar)
    return "\n".join(L) + "\n"


# Colour palette taken from the FRC logo; the CSS below restyles the standard
# Jupyter widgets (buttons, tabs, accordions, progress bars) to match.
_THEME_CSS = (
    "<style>"
    ".jupyter-widgets.jupyter-button.mod-primary{background-color:#A03232 !important;color:#fff !important;}"
    ".jupyter-widgets.jupyter-button.mod-info,.jupyter-widgets.jupyter-button.mod-success{background-color:#5E6B2A !important;color:#fff !important;}"
    ".jupyter-widgets.jupyter-button.mod-danger{background-color:#C77B6E !important;color:#fff !important;}"
    ".jupyter-widgets.jupyter-button.mod-warning{background-color:#E3A32A !important;color:#2b2118 !important;}"
    ".jupyter-widgets.jupyter-button:hover:enabled{filter:brightness(1.1);}"
    # upload buttons: hide the built-in "(0)/(1)" counter (the file name is shown beside the button)
    ".jupyter-widgets.widget-upload.frc-up{font-size:0 !important;width:auto !important;min-width:150px;max-width:260px;}"
    ".jupyter-widgets.widget-upload.frc-up i{font-size:13px;margin-right:6px;}"
    ".jupyter-widgets.widget-upload.frc-up::after{font-size:13px;}"
    ".frc-up-temp::after{content:'Temperature CSV';}.frc-up-phen::after{content:'Phenology CSV';}"
    ".frc-up-raster::after{content:'Upload raster';}.frc-up-desc::after{content:'Upload CSV description';}"
    ".frc-up-precomp::after{content:'Upload precomputed CSV';}"
    ".jupyter-widgets.widget-tab > .p-TabBar .p-TabBar-tab,.jupyter-widgets.widget-tab > .lm-TabBar .lm-TabBar-tab"
    "{background:#F6EFD9 !important;color:#2b2118 !important;border-color:#D9CFAE !important;}"
    ".jupyter-widgets.widget-tab > .p-TabBar .p-TabBar-tab.p-mod-current,"
    ".jupyter-widgets.widget-tab > .lm-TabBar .lm-TabBar-tab.lm-mod-current"
    "{background:#F3E3B8 !important;border-top:3px solid #A03232 !important;font-weight:600;}"
    ".jupyter-widget-Collapse-header{background:#F3E9CC !important;color:#2b2118 !important;border-color:#E3D6B0 !important;}"
    ".jupyter-widget-Collapse-header:hover{background:#EFE0BE !important;}"
    ".jupyter-widgets.widget-hprogress .progress-bar,.jupyter-widgets .progress-bar{background-color:#5E6B2A !important;}"
    ".jupyter-widgets .noUi-connect{background:#A03232 !important;}"
    ".jupyter-widgets .noUi-handle{border-color:#A03232 !important;}"
    ".jupyter-widgets input[type=radio],.jupyter-widgets input[type=checkbox]{accent-color:#A03232;}"
    ".jupyter-widgets.jupyter-button.frc-linkbtn{background:transparent !important;box-shadow:none !important;"
    "color:#A03232 !important;text-decoration:underline;font-size:12px;height:24px;line-height:24px;}"
    ".jp-OutputArea:has(.frc-nav),.jp-OutputArea-child:has(.frc-nav),.jp-OutputArea-output:has(.frc-nav),"
    ".jupyter-widgets.widget-container:has(.frc-nav){overflow:visible !important;}"
    ".jupyter-widgets.frc-nav{position:sticky;top:0;z-index:100;background:#FFFDF6;"
    "border-bottom:1px solid #E3D6B0;padding:6px 0;}"
    # plot selectors sized by _fit_select_box: no horizontal scrollbar
    ".jupyter-widgets.frc-fitsel select{overflow-x:hidden !important;}"
    "</style>")


def _make_step(n, title, body_children, status="", kind="", open_label="change"):
    """
    Presentation wrapper for one numbered step: header (with a status note),
    a one-line green summary shown while the step is collapsed, a 'change' /
    'collapse' link, and the body (the step's existing widgets, untouched).
    Purely visual - it never touches the widgets' values or callbacks.
    """
    hdr = widgets.HTML(_step_html(n, title, status, kind),
                       layout=widgets.Layout(flex="1 1 auto"))
    toggle = widgets.Button(description="", layout=widgets.Layout(display="none", width="auto"))
    toggle.add_class("frc-linkbtn")
    summary = widgets.HTML("", layout=widgets.Layout(display="none"))
    body = widgets.VBox(list(body_children))
    st = {"done": False, "collapsed": False, "status": status, "kind": kind}

    def _sync():
        hdr.value = _step_html(n, title, st["status"], st["kind"])
        hidden = st["done"] and st["collapsed"]
        summary.layout.display = None if hidden else "none"
        body.layout.display = "none" if hidden else None
        toggle.layout.display = None if st["done"] else "none"
        toggle.description = open_label if st["collapsed"] else "\u25b4 collapse"

    def _on_toggle(_):
        st["collapsed"] = not st["collapsed"]
        _sync()
    toggle.on_click(_on_toggle)

    def set_summary(text):
        summary.value = (
            '<div style="background:#EEF0DC;border-left:3px solid #5E6B2A;'
            'padding:4px 12px;margin:4px 0 8px;border-radius:0 6px 6px 0;'
            f'font-size:13px;max-width:860px;">\u2705 {text}</div>')

    def mark_done(text, collapse=True):
        st.update(done=True, status="\u2705 done", kind="ok", collapsed=collapse)
        set_summary(text)
        _sync()

    def mark_pending(status, kind=""):
        st.update(done=False, collapsed=False, status=status, kind=kind)
        _sync()

    def set_status(status, kind=""):
        st.update(status=status, kind=kind)
        _sync()

    box = widgets.VBox([widgets.HBox([hdr, toggle], layout=widgets.Layout(align_items="center", max_width="900px")),
                        summary, body])
    _sync()
    return SimpleNamespace(box=box, st=st, mark_done=mark_done, mark_pending=mark_pending,
                           set_status=set_status, set_summary=set_summary)


def _logo_html(logo_path, height=96):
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
        _THEME_CSS +
        f'<div style="display:flex;align-items:center;padding:8px 0 2px;">'
        f'{logo_img}'
        f'<h1 style="margin:0;font-size:30px;letter-spacing:1px;text-transform:uppercase">'
        f'Floral Resource Calculator</h1>'
        f'</div>'
        '<p style="margin:4px 0 2px;max-width:900px">'
        'The <b>Floral Resource Calculator (FRC Tool)</b> is a Python-based tool for '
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
        'style="font-family:monospace;color:#A03232;text-decoration:none">'
        'FRC_manual.pdf</a>'
        '</p>'
        '<p style="margin:0 0 4px;color:#444;font-size:13px;max-width:900px">'
        '<b>Contact:</b> '
        'Ziółkowska Elżbieta, '
        '<a href="mailto:e.ziolkowska@uj.edu.pl" '
        'style="font-family:monospace;color:#A03232;text-decoration:none">'
        'e.ziolkowska@uj.edu.pl</a>'
        '</p>'
        '<div style="background:#F6EFD9;border-left:4px solid #A03232;'
        'padding:8px 14px;margin:10px 0 2px;border-radius:0 6px 6px 0;'
        'max-width:900px;font-size:13px;">'
        '<b>How to run a simulation</b><br>'
        'Work through the steps below (the bar above lists them; finished steps collapse '
        'to a one-line summary, and <i>change</i> re-opens them). Two steps need your input '
        'before Run:'
        '<ul style="margin:4px 0 4px 18px;">'
        '<li><b>Step 0 - Environment:</b> automatic check that the input data were found.</li>'
        '<li><b>Step 1 - Phenology (required):</b> choose where flowering dates come from and '
        'click <b>Process phenology data</b>.</li>'
        '<li><b>Step 2 - Years:</b> pre-filled with the full range; narrow it if needed.</li>'
        '<li><b>Step 3 - Level (required):</b> choose Species, Habitat or Landscape and select '
        'the species or habitat(s) (or process the landscape).</li>'
        '<li><b>Step 4 - Resource distribution:</b> share of production in the beginning / peak / '
        'end of flowering; defaults 15 / 70 / 15; change if needed.</li>'
        '<li><b>Step 5 - Run:</b> click <b style="color:#5E6B2A">\u25b6 Run simulation</b>; plots, CSV downloads and the '
        'run log appear in tabs when it completes.</li></ul>'
        'Steps 2 and 4 have default settings (the full year range; 15 / 70 / 15). If you change '
        'them, click <b>Apply</b> to confirm the change - otherwise the defaults are used.'
        '</div>')

    # ── Step 0: Environment setup (auto-populated from holder) ────────────
    s0 = widgets.HTML(_step_html(0, "Environment setup"))
    i_s0_box = widgets.HTML(
        '<div style="background:#F6EFD9;border-left:3px solid #9AA45A;padding:8px 14px;margin:4px 0 8px;border-radius:0 6px 6px 0;max-width:860px;font-size:13px;line-height:1.5;">'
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
    i_s1_box = _make_expandable_option(
        "Choose how flowering dates (start and end) will be determined for each "
        "plant species:",
        "<div style='font-size:12px;color:#555;max-width:780px;margin:2px 0 4px'>"
        "<ul style='margin:4px 0 4px 18px;'>"
        "<li><b>Open-Meteo (auto-fetch)</b> - flowering dates are modelled using the GDD "
        "approach, driven by daily temperature fetched automatically from Open-Meteo's "
        "ERA5-Land reanalysis (global coverage, ~0.1° resolution, from 1950), the climate "
        "data source the phenology models were calibrated on. Drag the marker on the map "
        "to your study area, or type coordinates directly - no file upload needed, and it "
        "works anywhere in the world. Data source: "
        "<a href='https://open-meteo.com/' target='_blank' "
        "rel='noopener noreferrer'>Open-Meteo</a>, CC BY 4.0.</li>"
        "<li><b>Temperature CSV</b> - flowering dates are modelled using the GDD approach "
        "based on site-specific daily temperature data. Required format: "
        "CSV file (semicolon, comma or tab separated) with columns <code>Day, Month, Year, TempMean</code> "
        "(daily mean temperature in °C). An example file following this format is "
        "available in the <code>Input_data/test_phenology</code> folder.</li>"
        "<li><b>Observed phenology CSV</b> - measured flowering dates are used directly, "
        "bypassing the GDD model entirely. Required format: CSV file (semicolon, comma or tab separated) with "
        "columns <code>Plant, Year, Fstart_DOY, Fend_DOY, Fstartpeak_DOY, "
        "Fendpeak_DOY</code>. Simulations are restricted to plants present in this file. "
        "An example file following this format is available in the "
        "<code>Input_data/test_phenology</code> folder.</li>"
        "</ul>"
        "Click <b>Process phenology data</b> after configuring your source."
        "</div>")
    phen_radio = widgets.RadioButtons(
        options=["Open-Meteo (auto-fetch, no upload needed)",
                 "Upload temperature CSV",
                 "Upload observed phenology CSV"],
        layout=widgets.Layout(width="max-content"),
        style={"description_width": "0px"})

    from ipyleaflet import Map, Marker, Rectangle, ImageOverlay, basemaps as _basemaps

    _default_lat, _default_lon = 50.0, 20.0

    def _upload_name(w):
        ex = getattr(w, "_frc_example", None)
        if ex is not None:
            return ex[0]
        val = w.value
        if isinstance(val, dict) and val:
            return list(val.keys())[0]
        if isinstance(val, (tuple, list)) and val:
            return val[0].get("name") if isinstance(val[0], dict) else getattr(val[0], "name", None)
        return None

    def _example_row(targets, label="Load default example"):
        """Row under the upload button(s): shows the name of each loaded file
        (own upload or example) and offers a button that fills the slots from
        bundled example files. targets: list of (upload_widget, Path, role)."""
        btn = widgets.Button(description=label, tooltip="Use the example file(s) shipped with the tool")
        btn.add_class("frc-linkbtn")
        msg = widgets.HTML("")

        def _refresh():
            parts = []
            for w, _p, role in targets:
                nm = _upload_name(w)
                parts.append(f"{role + ': ' if len(targets) > 1 else ''}"
                             + (f"<b style='color:#5E6B2A'>{nm}</b>" if nm
                                else "<i style='color:#999'>no file loaded</i>"))
            msg.value = '<span style="font-size:12px">' + " &nbsp;\u00b7&nbsp; ".join(parts) + '</span>'

        for w, _p, _r in targets:
            def _chg(_c, _w=w):
                if getattr(_w, "_frc_example", None) is not None and _c["new"]:
                    _w._frc_example = None       # a manual upload replaces the example
                _refresh()
            w.observe(_chg, names="value")

        def _load(_):
            try:
                for w, p, _r in targets:
                    w._frc_example = (p.name, p.read_bytes())
                _refresh()
            except Exception as exc:
                msg.value = _err(f"Could not load example file: {exc}")
        btn.on_click(_load)
        _refresh()
        return widgets.HBox([btn, msg], layout=widgets.Layout(align_items="center"))

    _ex_dir = Path(input_data)
    temp_upload = widgets.FileUpload(accept=".csv", multiple=False,
                                     description="Temperature CSV",
                                     tooltip="Columns: Year, TempMean")
    phen_upload = widgets.FileUpload(accept=".csv", multiple=False,
                                     description="Phenology CSV",
                                     tooltip="Columns: Plant, Year, Fstart_DOY, "
                                             "Fend_DOY, Fstartpeak_DOY, Fendpeak_DOY")

    temp_box = widgets.VBox([temp_upload, _example_row(
        [(temp_upload, _ex_dir / "test_phenology" / "weather_Krakow_data_PL_1995_2011.csv", "file")])])
    phen_box = widgets.VBox([phen_upload, _example_row(
        [(phen_upload, _ex_dir / "test_phenology" / "exemplary_field_phenology_data.csv", "file")])])

    # ── Open-Meteo (global, no upload needed) ───────────────────────────
    om_lat_w = widgets.FloatText(value=_default_lat, description="Latitude:",
                                 tooltip="Decimal degrees, e.g. 55.68 (not degrees/minutes/seconds).",
                                 style={"description_width": "80px"},
                                 layout=widgets.Layout(width="220px"))
    om_lon_w = widgets.FloatText(value=_default_lon, description="Longitude:",
                                 tooltip="Decimal degrees, e.g. 12.57 (not degrees/minutes/seconds).",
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
            "<span style='font-size:12px;color:#666'>Decimal degrees (e.g. 50.06, 19.94 for "
            "Kraków) - drag the marker on the map below to fill these in automatically.</span>"),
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
            phen_input_box.children = [temp_box]
        elif "open-meteo" in change["new"].lower():
            phen_input_box.children = [om_box]
        else:
            phen_input_box.children = [phen_box]

    phen_radio.observe(_on_phen_radio, names="value")

    process_phen_btn = widgets.Button(
        description="Process phenology data", button_style="primary",
        tooltip="Load and validate the phenology data source")

    def _on_process_phen(_):
        phen_status.value = "⏳ Processing..."
        phen_msgs = []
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
                # PlantNo is obligatory; species are matched by PlantNo and
                # their names set to the FRC name (see resolve_species_table).
                try:
                    df, phen_msgs = resolve_species_table(
                        df, input_data, PHENOLOGY_REQUIRED_COLUMNS,
                        what="observed phenology file")
                except ValueError as exc:
                    phen_status.value = _err(str(exc))
                    return
                df = df[df["Plant"].notna()].reset_index(drop=True)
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
                    for w in (sp_qual_group, sp_qual_legend, sp_qual_panel):
                        w.layout.display = "none"
                else:
                    sp_select.options = all_species  # restore full list
                    for w in (sp_qual_group, sp_qual_legend, sp_qual_panel):
                        w.layout.display = None
                phen_status.value = _ok(
                    f"Ready - {len(state['years'])} years "
                    f"({state['years'][0]}-{state['years'][-1]}).")
                if state["phen_dates"] is not None:
                    n_plants = len(set(state["phen_dates"]["Plant"].unique()))
                    if phen_msgs:
                        phen_status.value += "<br>" + _species_msgs_html(phen_msgs)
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
        '<div style="background:#F6EFD9;border-left:3px solid #9AA45A;padding:8px 14px;margin:4px 0 8px;border-radius:0 6px 6px 0;max-width:860px;font-size:13px;line-height:1.5;">'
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
    i_s3_box = _make_expandable_option(
        "Select the spatial level at which floral resources will be calculated:",
        "<div style='font-size:12px;color:#555;max-width:780px;margin:2px 0 4px'>"
        "<ul style='margin:4px 0 4px 18px;'>"
        "<li><b>Species</b> - daily production curves for individual plant species. "
        "Select one or more species from the list; use the search box to filter by "
        "name.</li>"
        "<li><b>Habitat</b> - production aggregated across all plants within each habitat "
        "type. Select one or more habitats from the list. To add a habitat not yet "
        "defined, use the <i>Add new habitat</i> form above the list. An example habitat "
        "plant composition file is available in the <code>Input_data/test_habitat</code> "
        "folder.</li>"
        "<li><b>Landscape</b> - production weighted by habitat area shares within a real "
        "landscape. Upload a raster (GeoTIFF, or another raster format readable by rasterio, e.g. <code>.tif</code>, <code>.tiff</code>, <code>.img</code>) and a matching habitat description CSV "
        "(columns: <code>Value, Hab, LE_name, RGB</code>), or upload a precomputed CSV of "
        "habitat areas and shares. <b>You prepare the Value→habitat mapping yourself</b> "
        "(e.g. from a CORINE/LULC classification of your area) - the tool does not "
        "generate it, and the <code>Hab</code> names in your CSV must exactly match one "
        "of the habitats already defined in this tool (see the <i>Habitat</i> option "
        "above, or add a new one via <i>Add new habitat</i>). Example landscape input "
        "files are available in the <code>Input_data/test_landscape</code> folder, and a "
        "fully worked example is in the manual (section 5.0).</li>"
        "</ul>"
        "</div>")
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
        "<div style='font-size:12px;color:#555;margin:4px 0 6px;max-width:780px;"
        "background:#F6EFD9;border-left:3px solid #9AA45A;padding:6px 12px;"
        "border-radius:0 6px 6px 0;'>"
        "This filter sets which species are <b>included in the calculation</b> below - "
        "it is not a way to manually pick individual species (use the search box and "
        "list further down for that). Each species has a <i>separate</i> reliability "
        "tier for its flowering <b>start</b> model and its flowering <b>end</b> model "
        "(see legend below). A species passes this filter only if <b>both</b> the "
        "start and the end tier meet the selected threshold - e.g. a species with a "
        "reliable start but a poor-fit end is excluded once poor fits are excluded, "
        "even though its start prediction alone would qualify.</div>",
        layout=widgets.Layout(display="none"))  # collapsed until the ⓘ button is clicked

    sp_qual_info_btn = widgets.Button(
        icon="info-circle", button_style="info",
        layout=widgets.Layout(width="34px", height="28px"),
        tooltip="Click to show/hide details about this filter")

    def _toggle_sp_qual_explain(_):
        sp_qual_explain.layout.display = (
            None if sp_qual_explain.layout.display == "none" else "none")
    sp_qual_info_btn.on_click(_toggle_sp_qual_explain)

    sp_qual_filter_row = widgets.HBox([sp_qual_filter, sp_qual_info_btn])
    # One unit for the outer show/hide below (observed-phenology mode hides
    # the whole filter, dropdown + ⓘ + explanation, together) - independent
    # of the ⓘ button's own open/closed state.
    sp_qual_group = widgets.VBox([sp_qual_filter_row, sp_qual_explain])

    sp_search    = widgets.Text(placeholder="Filter species by name…",
                                layout=widgets.Layout(width="360px"),
                                tooltip="Live filter by name")
    sp_select    = widgets.SelectMultiple(options=all_species, rows=10,
                                          layout=widgets.Layout(width="360px"),
                                          tooltip="Ctrl/Cmd for multi-select")
    sp_count_lbl = widgets.HTML(f"<i>{len(all_species)} species shown</i>")
    sp_qual_legend = widgets.Accordion(children=[widgets.HTML(_QUAL_LEGEND_BODY)])
    sp_qual_legend.set_title(0, "Phenology model quality legend")
    sp_qual_legend.selected_index = None  # collapsed by default - click the title to expand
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
        sp_qual_group,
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
                                        tooltip="CSV with columns: Plant, PlantNo, AverageCover "
                                                "(PlantNo as in species_lookup.csv)")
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

    # ---- habitats added in this session (saved permanently on request) ----
    _sess = {"dir": None}

    def _session_dir():
        if _sess["dir"] is None:
            _sess["dir"] = tempfile.mkdtemp(prefix="frc_habitats_")
        return _sess["dir"]

    session_habs_box = widgets.VBox([])

    def _add_session_row(code, name, rgb, tmp_path):
        label = widgets.HTML(
            f"<span style='color:#5E6B2A'>&#9679;</span> <b>{name}</b> ({code}) "
            "&ndash; added for this session only&nbsp;")
        btn = widgets.Button(description="Save to habitat list",
                             button_style="primary", icon="save",
                             tooltip="Copy this habitat into Data/Input_data (habitats folder "
                                     "and habitats_list.csv) so it is available in future sessions.")
        note = widgets.HTML("")
        row = widgets.HBox([label, btn, note])

        def _save(_):
            try:
                hdir = input_data / "habitats"
                hdir.mkdir(exist_ok=True)
                final = hdir / f"{code}.csv"
                import shutil
                shutil.copyfile(tmp_path, final)
                list_path = input_data / "habitats_list.csv"
                disk = pd.read_csv(list_path, sep=";", dtype=str)
                if code not in set(disk["Habitat_code"]):
                    disk.loc[len(disk)] = {"Habitat_code": code,
                                           "Habitat_name": name, "RGB": rgb}
                    disk.to_csv(list_path, sep=";", index=False)
                _session_habitat_files.pop(code, None)
                build_habitat_file_cache(input_data)
                btn.disabled = True
                btn.description = "Saved"
                label.value = (f"<span style='color:#5E6B2A'>&#10003;</span> <b>{name}</b> "
                               f"({code}) &ndash; saved to the habitat list&nbsp;")
            except Exception as exc:
                note.value = _err(str(exc))
        btn.on_click(_save)
        session_habs_box.children = tuple(session_habs_box.children) + (row,)

    def _on_new_add_btn(_):
        new_add_out.clear_output()
        with new_add_out:
            try:
                df, _ = _read_csv_upload(new_hab_upload)
                # PlantNo is obligatory; species are matched by PlantNo.
                df, hab_msgs = resolve_species_table(
                    df, input_data, HABITAT_REQUIRED_COLUMNS,
                    what="habitat file")
                df = df[list(HABITAT_REQUIRED_COLUMNS)]
                code  = new_code_w.value.strip()
                name  = new_name_w.value.strip()
                if not code or not name:
                    display(widgets.HTML(_err("Please enter both a code and a name.")))
                    return
                if code in set(holder.hab_list["Habitat_code"].astype(str)):
                    display(widgets.HTML(_err(
                        f"A habitat with code '{code}' already exists. "
                        "Please choose a different code.")))
                    return
                # Session-only: the composition goes to a temporary file and the
                # habitat is added to the in-memory list. Nothing is written to
                # Data/Input_data until the user clicks "Save to habitat list".
                tmp_dir = Path(_session_dir())
                tmp_path = tmp_dir / f"{code}.csv"
                df.to_csv(tmp_path, sep=";", index=False)
                register_session_habitat(code, tmp_path)
                rgb = (f"{int(new_r_w.value):03d}-{int(new_g_w.value):03d}-"
                       f"{int(new_b_w.value):03d}")
                new_row = {"Habitat_code": code, "Habitat_name": name, "RGB": rgb}
                holder.hab_list.loc[len(holder.hab_list)] = new_row
                hab_select.options = holder.hab_list["Habitat_name"].tolist()
                _add_session_row(code, name, rgb, tmp_path)
                display(widgets.HTML(_ok(
                    f"Habitat '{name}' added for this session. Use the "
                    "'Save to habitat list' button below the habitat list to "
                    "keep it for future sessions.")))
                if hab_msgs:
                    display(widgets.HTML(_species_msgs_html(hab_msgs)))
                new_form_box.layout.display = "none"
                add_new_toggle.value = "No"
            except InputDataError as exc:
                display(widgets.HTML(_err(str(exc))))
            except Exception as exc:
                display(widgets.HTML(_err(str(exc))))
                traceback.print_exc()

    new_add_btn.on_click(_on_new_add_btn)

    hab_qual_panel = widgets.HTML("")

    # Habitat-level tabs (Overview | Habitat composition | Phenology modelling
    # details). hab_qual_panel is the Overview tab content.
    # ---- composition editor (habitat level): modified copies, session only ----
    modified_habs = {}   # code -> {"base": text, "root": code, "root_name": str, "changes": [...]}

    def _rel_tag(plant):
        fs = holder.df_plants_all
        row = fs[fs["plant"] == plant]
        grey = ("not simulated", "#e4e0d2", "#55523f")
        if row.empty:
            return grey
        try:
            pn = int(row.iloc[0]["plant_no"])
            a = str(holder.phen.loc[pn, "RELIABILITY_start"])
            b = str(holder.phen.loc[pn, "RELIABILITY_end"])
        except Exception:
            return grey
        txt = a if a == b else f"{a} / {b}"
        if a == "reliable" and b == "reliable":
            return (txt, "#dfe9c5", "#3f4a17")
        if a.startswith("unreliable") or b.startswith("unreliable"):
            return (txt, "#f3d4d0", "#7a2a22")
        return (txt, "#f6e6b8", "#6b4d00")

    def _make_comp_editor(item):
        base_code, base_name = item["code"], item["name"]
        is_mod = base_code in modified_habs

        def _next_code_name():
            root = modified_habs.get(base_code, {}).get("root", base_code)
            root_name = modified_habs.get(base_code, {}).get("root_name", base_name)
            names_now = set(holder.hab_list["Habitat_name"].astype(str))
            codes_now = set(holder.hab_list["Habitat_code"].astype(str))
            n = 0
            while True:
                n += 1
                code = f"{root}_MOD{n}"
                name = (f"{root_name} (modified)" if n == 1
                        else f"{root_name} (modified {n})")
                if code not in codes_now and name not in names_now:
                    return root, root_name, code, name

        orig = {str(p): float(v) for p, v in item["cover_map"].items()}
        orig_total = sum(orig.values())
        sp_names = sorted(holder.df_plants_all["plant"].astype(str))
        rows = {}
        lay_btn = widgets.Layout(width="auto")

        def _row(plant):
            o = orig.get(plant)
            tag, bg, fg = _rel_tag(plant)
            lbl = widgets.HTML(f"<div style='width:250px;font-size:13px'>{plant}</div>",
                               layout=widgets.Layout(width="250px"))
            o_html = widgets.HTML(
                "<div style='width:90px;font-size:13px;color:#555'>"
                + ("not in habitat" if o is None else f"{o:g}") + "</div>",
                layout=widgets.Layout(width="100px"))
            box = widgets.BoundedFloatText(
                value=(0.0 if o is None else o), min=0, max=100, step=0.5,
                layout=widgets.Layout(width="90px"))
            chg = widgets.HTML("", layout=widgets.Layout(width="80px"))
            tag_html = widgets.HTML(
                f"<span style='font-size:11px;padding:2px 7px;border-radius:9px;"
                f"background:{bg};color:{fg};white-space:nowrap'>{tag}</span>",
                layout=widgets.Layout(width="270px"))
            rm = widgets.Button(icon="times", tooltip="Remove this species from the composition",
                                layout=widgets.Layout(width="34px"))
            rows[plant] = dict(orig=o, box=box, chg=chg, rm=rm, lbl=lbl, removed=False,
                               row=widgets.HBox([lbl, o_html, box, chg, tag_html, rm],
                                                layout=widgets.Layout(align_items="center")))
            box.observe(lambda _c: _refresh(), names="value")

            def _rm(_b, plant=plant):
                r = rows[plant]
                r["removed"] = not r["removed"]
                r["box"].disabled = r["removed"]
                r["rm"].icon = "undo" if r["removed"] else "times"
                r["rm"].tooltip = ("Undo removal" if r["removed"]
                                   else "Remove this species from the composition")
                _refresh()
            rm.on_click(_rm)

        def _current():
            """(plant, old, new) for every species whose value differs."""
            out = []
            for p, r in rows.items():
                new = None if r["removed"] else round(float(r["box"].value), 4)
                old = r["orig"]
                if old is None and new is None:
                    continue
                if old is None or new is None or abs(old - new) > 1e-9:
                    out.append((p, old, new))
            return out

        total_html = widgets.HTML("")
        msg = widgets.HTML("")
        use_btn = widgets.Button(description="Use modified composition in this session",
                                 button_style="primary", disabled=True,
                                 layout=widgets.Layout(width="auto"))
        reset_btn = widgets.Button(description="Reset to original", layout=lay_btn)
        rescale_btn = widgets.Button(description="Rescale to original total",
                                     layout=widgets.Layout(width="auto", display="none"))

        def _refresh():
            tot = 0.0
            for p, r in rows.items():
                o = r["orig"]
                if r["removed"]:
                    r["chg"].value = "<span style='font-size:12px;color:#A03232;font-weight:600'>removed</span>"
                    r["lbl"].value = f"<div style='width:250px;font-size:13px;text-decoration:line-through;color:#888'>{p}</div>"
                    continue
                r["lbl"].value = f"<div style='width:250px;font-size:13px'>{p}</div>"
                v = float(r["box"].value)
                tot += v
                d = v - (0.0 if o is None else o)
                if abs(d) < 1e-9:
                    r["chg"].value = "<span style='font-size:12px;color:#888'>&ndash;</span>"
                else:
                    col = "#3f4a17" if d > 0 else "#A03232"
                    r["chg"].value = (f"<span style='font-size:12px;color:{col};font-weight:600'>"
                                      f"{d:+.2f}</span>")
            changes = _current()
            note = ""
            ok = True
            if tot <= 0:
                note = ("<div style='background:#f9dedb;color:#7a2a22;padding:8px 12px;"
                        "border-radius:3px;font-size:13px;margin-top:6px'>At least one species "
                        "with a cover above 0 % is required.</div>")
                ok = False
            elif tot > 100.0001:
                note = ("<div style='background:#FBE9C4;color:#5c4000;padding:8px 12px;"
                        "border-radius:3px;font-size:13px;margin-top:6px'>Total cover is above "
                        f"100 % ({tot:.1f} %; original {orig_total:.1f} %). This happens where "
                        "vegetation layers overlap - several of the tool's habitats exceed 100 % "
                        "- so it is not blocked, but please check that the increase is intended."
                        "</div>")
            if not changes:
                ok = False
            total_html.value = (f"<div style='font-size:13px;margin-top:6px'><b>Total cover: "
                                f"{tot:.1f} %</b> <span style='color:#6b6b5a'>(original "
                                f"{orig_total:.1f} %)</span></div>" + note)
            rescale_btn.layout.display = (None if (tot > 0 and abs(tot - orig_total) > 0.05
                                                    and tot > 100.0001) else "none")
            use_btn.disabled = not ok
            msg.value = ("" if changes else
                         "<i style='font-size:12px;color:#6b6b5a'>No changes yet.</i>")

        for p in orig:
            _row(p)
        rows_box = widgets.VBox([r["row"] for r in rows.values()])

        sp_in = widgets.Combobox(
            options=sp_names, ensure_option=True,
            placeholder=f"Type to search the {len(sp_names)} species...",
            layout=widgets.Layout(width="360px"))
        cov_in = widgets.BoundedFloatText(value=5.0, min=0, max=100, step=0.5,
                                          description="Cover %:",
                                          style={"description_width": "60px"},
                                          layout=widgets.Layout(width="150px"))
        add_btn = widgets.Button(description="Add", button_style="success",
                                 layout=widgets.Layout(width="70px"))
        add_msg = widgets.HTML("")

        def _add(_b):
            p = (sp_in.value or "").strip()
            if p not in sp_names:
                add_msg.value = ("<span style='color:#7a2a22;font-size:12px'>Choose a species "
                                 "from the list: only species with production, density and "
                                 "phenology data in the tool can be added.</span>")
                return
            if p in rows:
                r = rows[p]
                if r["removed"]:
                    r["removed"] = False
                    r["box"].disabled = False
                    r["rm"].icon = "times"
                r["box"].value = float(cov_in.value)
                add_msg.value = (f"<span style='color:#5E6B2A;font-size:12px'>{p} is already in "
                                 "the composition - its cover was updated.</span>")
            else:
                _row(p)
                rows[p]["box"].value = float(cov_in.value)
                rows_box.children = [r["row"] for r in rows.values()]
                add_msg.value = ""
            sp_in.value = ""
            _refresh()
        add_btn.on_click(_add)

        def _reset(_b):
            for p in list(rows):
                if rows[p]["orig"] is None:
                    del rows[p]
                else:
                    r = rows[p]
                    r["removed"] = False
                    r["box"].disabled = False
                    r["rm"].icon = "times"
                    r["box"].value = r["orig"]
            rows_box.children = [r["row"] for r in rows.values()]
            add_msg.value = ""
            _refresh()
        reset_btn.on_click(_reset)

        def _rescale(_b):
            tot = sum(float(r["box"].value) for r in rows.values() if not r["removed"])
            if tot <= 0:
                return
            f = orig_total / tot
            for r in rows.values():
                if not r["removed"]:
                    r["box"].value = round(float(r["box"].value) * f, 2)
        rescale_btn.on_click(_rescale)

        def _use(_b):
            try:
                changes = _current()
                root, root_name, code, name = _next_code_name()
                try:
                    odf = read_habitat_composition(find_habitat_file(input_data, base_code),
                                                   input_data)
                    pn_orig = (dict(zip(odf["Plant"], odf["PlantNo"]))
                               if "PlantNo" in odf.columns else {})
                except Exception:
                    pn_orig = {}
                pn_all = dict(zip(holder.df_plants_all["plant"].astype(str),
                                  holder.df_plants_all["plant_no"]))
                recs = []
                for p, r in rows.items():
                    if r["removed"] or float(r["box"].value) <= 0:
                        continue
                    recs.append({"Plant": p, "PlantNo": pn_all.get(p, pn_orig.get(p)),
                                 "AverageCover": round(float(r["box"].value), 4)})
                df = pd.DataFrame(recs, columns=["Plant", "PlantNo", "AverageCover"])
                df["PlantNo"] = pd.to_numeric(df["PlantNo"], errors="coerce").astype("Int64")
                tmp_path = Path(_session_dir()) / f"{code}.csv"
                df.to_csv(tmp_path, sep=";", index=False)
                register_session_habitat(code, tmp_path)
                hl = holder.hab_list
                brow = hl[hl["Habitat_code"].astype(str) == str(base_code)]
                rgb = str(brow.iloc[0]["RGB"]) if not brow.empty else "100-200-100"
                holder.hab_list.loc[len(holder.hab_list)] = {
                    "Habitat_code": code, "Habitat_name": name, "RGB": rgb}
                modified_habs[code] = dict(base=base_name, root=root, root_name=root_name,
                                           changes=changes)
                _add_session_row(code, name, rgb, tmp_path)
                sel = tuple(hab_select.value)
                hab_select.options = holder.hab_list["Habitat_name"].tolist()
                hab_select.value = sel + (name,)
                msg.value = (f"<span style='color:#5E6B2A;font-size:13px'>'{name}' was added "
                             "for this session and selected. Use it together with the original "
                             "to compare.</span>")
            except InputDataError as exc:
                msg.value = _err(str(exc))
            except Exception as exc:
                msg.value = _err(str(exc))
                traceback.print_exc()
        use_btn.on_click(_use)

        _new_name = _next_code_name()[3]
        if is_mod:
            _bt = ("<b>This habitat is already a user-modified copy</b> of "
                   f"<i>{modified_habs[base_code]['root_name']}</i>. Changes you make here are saved "
                   f"as another separate copy, named <i>{_new_name}</i> (this session only); this "
                   "copy and the original stay unchanged. The changes of every copy are listed in "
                   "the simulation log. Use modified habitats for scenarios, not as habitat "
                   "descriptions.")
        else:
            _bt = ("<b>User-modified composition.</b> The values you set differ from the "
                   "published habitat definition. The result is saved as a separate habitat named "
                   f"<i>{_new_name}</i> (this session only); the original stays unchanged, and "
                   "the changes are listed in the simulation log. Use it for scenarios, not as a "
                   "habitat description.")
        banner = widgets.HTML(
            "<div style='background:#FBE9C4;border:1px solid #E3A32A;border-radius:4px;"
            "padding:10px 12px;font-size:13px;line-height:1.5;margin:6px 0'>" + _bt + "</div>")
        head = widgets.HTML(
            "<div style='display:flex;font-size:12px;font-weight:600;background:#EFE0BE;"
            "padding:5px 4px;margin-top:4px'><span style='width:250px'>Species</span>"
            "<span style='width:100px'>" + ("Before %" if is_mod else "Original %") + "</span><span style='width:90px'>Your value %</span>"
            "<span style='width:80px;margin-left:8px'>Change</span>"
            "<span style='width:270px'>Phenology reliability</span></div>")
        add_row = widgets.HBox(
            [widgets.HTML("<b style='font-size:13px'>Add species&nbsp;</b>"), sp_in, cov_in, add_btn],
            layout=widgets.Layout(align_items="center", margin="8px 0 0 0"))
        _refresh()
        return widgets.VBox([banner, head, rows_box, add_row, add_msg, total_html,
                             widgets.HBox([rescale_btn, reset_btn]), widgets.HBox([use_btn]), msg])

    hab_cur = {"items": []}
    hab_tabs, _refresh_hab_tabs = _make_hab_tabs(
        [hab_qual_panel], lambda: hab_cur["items"],
        editor_factory=_make_comp_editor)
    hab_tabs.layout.display = "none"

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

    # Collapsed-by-default legend + ⓘ-toggled explanation, matching the
    # Species level's own quality-filter panel (sp_qual_legend / the ⓘ next
    # to its filter) - shared between the Habitat and Landscape sections
    # below exactly like hab_sp_qual_filter itself is (same widget
    # instance, displayed a second time in Landscape's own output; ipywidgets
    # keeps both views in sync).
    _hab_qual_legend = widgets.Accordion(children=[widgets.HTML(_QUAL_LEGEND_BODY)])
    _hab_qual_legend.set_title(0, "Phenology model quality legend")
    _hab_qual_legend.selected_index = None
    _hab_sp_qual_box = _make_expandable_option(
        "<b>Phenology model quality filtering:</b>",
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
            hab_cur["items"] = []
            hab_tabs.layout.display = "none"
            _refresh_hab_tabs()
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
                hdf = read_habitat_composition(hf, input_data)
                for p in hdf["Plant"]:
                    (plants_set if p in full_sp_set else plants_invalid).add(p)
                    plant_habitats.setdefault(p, []).append(hname)
            except Exception as exc:
                load_errors.append(f"⚠️  Could not load habitat '{hname}': {exc}")
        hab_state["selected_plants"] = sorted(plants_set)

        errors_html = "".join(f"<div style='color:#c0392b;font-size:12px'>{e}</div>"
                              for e in load_errors)
        q_summary, q_detail_items, q_note = _hab_quality_summary_html(
            sel_codes, holder.hab_list, input_data, holder)
        exclusions_html = _missing_plants_html(
            sorted(plants_invalid), holder, plant_habitats=plant_habitats
        ) if plants_invalid else ""
        hab_qual_panel.value = (errors_html + q_summary + exclusions_html + q_note)
        hab_cur["items"] = q_detail_items
        hab_tabs.layout.display = None
        _refresh_hab_tabs()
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
                                hab_select, session_habs_box, hab_tabs,
                                _hab_qual_legend, _hab_sp_qual_box,
                                hab_sp_qual_filter, hab_apply_out])

    raster_upload    = widgets.FileUpload(accept=".tif,.tiff,.img", multiple=False,
                                          description="Upload raster",
                                          tooltip="Landscape raster (GeoTIFF or other supported raster format)")
    desc_upload      = widgets.FileUpload(accept=".csv", multiple=False,
                                          description="Upload CSV description",
                                          tooltip="Raster description CSV")
    precomp_upload   = widgets.FileUpload(accept=".csv", multiple=False,
                                          tooltip="Precomputed landscape properties CSV")
    for _w, _c in ((temp_upload, "temp"), (phen_upload, "phen"), (raster_upload, "raster"),
                   (desc_upload, "desc"), (precomp_upload, "precomp")):
        _w.add_class("frc-up"); _w.add_class("frc-up-" + _c)
    land_mode_toggle = widgets.RadioButtons(
        options=["Raster + description CSV", "Precomputed CSV"],
        layout=widgets.Layout(width="max-content"))
    raster_box = widgets.VBox([raster_upload, desc_upload, _example_row(
        [(raster_upload, _ex_dir / "test_landscape" / "example_1km_base.tif", "raster"),
         (desc_upload,   _ex_dir / "test_landscape" / "example_1km_base_description_file.csv", "description")])])
    precomp_box = widgets.VBox([precomp_upload, _example_row(
        [(precomp_upload, _ex_dir / "test_landscape" / "landscape_properties_df.csv", "file")])])
    land_upload_box  = widgets.VBox([raster_box])

    # Populated by "Process landscape" below; _on_run reads from here instead
    # of re-parsing the raster and re-deriving species at simulation time.
    land_state = {"processed": False}

    land_process_btn = widgets.Button(description="Process landscape",
                                      button_style="success",
                                      tooltip="Parse the upload(s), detect habitats, "
                                              "and choose which species to include")
    land_process_out = widgets.Output(layout={"border": "1px solid #E3D6B0", "padding": "6px"})

    def _on_land_mode(change):
        land_upload_box.children = (
            [raster_box] if "Raster" in change["new"]
            else [precomp_box])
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
                    _nd = meta.get("nodata")
                    _nd_nan = _nd is None or (isinstance(_nd, float) and np.isnan(_nd))
                    clipped, _tf = clip_valid_raster_area(
                        arr, meta.get("transform"), np.nan if _nd_nan else _nd)
                    # NaN pixels (NoData stored as NaN, or none declared) are coded -9999
                    ci   = np.where(np.isnan(clipped), -9999, np.round(clipped)).astype(int)
                    _nd_int = -9999 if _nd_nan else int(round(_nd))
                    desc = prepare_landscape_description(cb, _nd_int, np.unique(ci))
                    desc["Value"] = desc["Value"].astype(int)
                    # NoData pixels (e.g. corners outside a circular clip) are left out
                    # of the landscape area, as in the batch script
                    df_raster = land_raster_properties(
                        ci, meta.get("res", [1, 1])[0],
                            meta.get("res", [1, 1])[1], desc, nodata_value=_nd_int)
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
                    # Maps are collapsed by default (click to show), like the
                    # phenology quality legend.
                    _maps_out = widgets.Output()
                    with _maps_out:
                        fig = plotting_landscape_elements(ci, desc)
                        display(fig); plt.close(fig)
                        if not holder.hab_list.empty:
                            fig2 = plotting_habitat_types(ci, desc, holder.hab_list)
                            display(fig2); plt.close(fig2)
                    _maps_acc = widgets.Accordion(children=[_maps_out])
                    _maps_acc.set_title(0, "Landscape maps (click to show)")
                    _maps_acc.selected_index = None
                    display(_maps_acc)

                    valid = [h for h in df_raster["hab"].dropna().unique()
                             if str(h).strip() not in ("-1", "0", "nan", "")]
                    sel_hab_codes = [str(h) for h in valid]
                else:
                    cb = _get_bytes(precomp_upload)
                    if cb is None:
                        display(widgets.HTML(_err("Upload the precomputed CSV.")))
                        return
                    df_raster = read_csv_flexible(cb)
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
                        hdf = read_habitat_composition(hf, input_data)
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
                lq_summary, lq_detail_items, lq_note = _landscape_quality_html(
                    sel_hab_codes, names, input_data, holder)
                land_state["detail_items"] = lq_detail_items
                general = []
                if lq_summary:
                    general.append(widgets.HTML(lq_summary))
                excl_html = (_missing_plants_html(
                    sorted(plants_invalid), holder, plant_habitats=plant_habitats)
                    if plants_invalid else "")
                if excl_html:
                    general.append(widgets.HTML(excl_html))
                if lq_note:
                    general.append(widgets.HTML(lq_note))
                share_by_name = {}
                for _, r in df_raster.iterrows():
                    c = str(r["hab"])
                    if c in sel_hab_codes:
                        share_by_name[hab_name(c)] = share_by_name.get(hab_name(c), 0.0) + float(r["share"])
                # Habitats in the raster without a composition file still
                # count towards the landscape total ("Non-modelled land").
                for _, r in df_raster.iterrows():
                    c = str(r["hab"])
                    if c not in sel_hab_codes and c not in ("-1", "0", "nan", ""):
                        share_by_name[hab_name(c)] = share_by_name.get(hab_name(c), 0.0) + float(r["share"])
                # Habitat shares of the landscape - shown in the Overview tab.
                from visualization import plot_share_pie
                # Shares are relative to the WHOLE landscape raster; whatever
                # is not covered by a defined habitat is shown separately.
                _items = sorted(((k, v) for k, v in share_by_name.items()
                                 if pd.notna(v)), key=lambda kv: -kv[1])
                _rest = 100.0 - sum(v for _, v in _items)
                if _rest > 0.05:
                    _items.append(("Area without a defined habitat", _rest))
                _fig = plot_share_pie(
                    _items, "Habitat shares of the landscape",
                    grey_labels=("Area without a defined habitat",))
                if _fig is not None:
                    _pie_out = widgets.Output()
                    with _pie_out:
                        display(_fig)
                    general.append(_pie_out)
                land_tabs, _ = _make_hab_tabs(general, lambda: lq_detail_items)
                display(land_tabs)
                display(_hab_qual_legend)
                display(_hab_sp_qual_box)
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
            except InputDataError as exc:
                display(widgets.HTML(_err(f"Landscape processing failed: {exc}")))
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
    i_s4_box = _make_expandable_option(
        "Sets the share of a plant's total seasonal production allocated to each "
        "flowering phase - beginning, peak, and end.",
        '<div style="font-size:12px;color:#555;margin:2px 0 4px;max-width:780px;line-height:1.5;">'
        'Directly implements the <i>f</i> term '
        'of Equation 1 (Jachu\u0142a et al. 2021). Set Beginning and Peak (with the slider or by typing '
        'a number); End is calculated automatically as the remainder, so the three shares always sum to 100%. '
        'With the defaults below, <b>70% of total production falls in the peak phase and 15% each in '
        'the beginning and end phases</b> - regardless of how long each phase actually lasts, since the '
        'daily rate within a phase is that phase\'s share spread evenly across its own length, not a '
        'fixed rate multiplier. (One edge case: a phase that rounds to zero days long - possible for an '
        'extremely short flowering window - can\'t realise its share, and that share is dropped rather '
        'than causing an error.) '
        '<b>This is one global setting</b>, not a per-species one - the same beginning/peak/end split '
        'is applied to every species in a run.'
        '<div style="display:flex;gap:28px;justify-content:center;margin-top:10px;flex-wrap:wrap;">'

        '<div style="text-align:center">'
        '<svg width="160" height="70" viewBox="0 0 160 70" xmlns="http://www.w3.org/2000/svg">'
        '<rect x="0"   y="0" width="53" height="58" fill="#EFE0BE"/>'
        '<rect x="53"  y="0" width="54" height="58" fill="#E3A32A"/>'
        '<rect x="107" y="0" width="53" height="58" fill="#EFE0BE"/>'
        '<path d="M0,58 L0,43 L53,43 L53,3 L107,3 L107,43 L160,43 L160,58" '
        'stroke="#A03232" stroke-width="2" fill="none"/>'
        '</svg>'
        '<div style="font-size:11px;color:#444;max-width:170px;margin:2px auto 0">'
        '<b>Default - 15 / 70 / 15</b><br>most production concentrated in a short peak '
        '(e.g. a brief, intense mass-flowering event)</div>'
        '</div>'

        '<div style="text-align:center">'
        '<svg width="160" height="70" viewBox="0 0 160 70" xmlns="http://www.w3.org/2000/svg">'
        '<rect x="0"   y="0" width="53" height="58" fill="#EFE0BE"/>'
        '<rect x="53"  y="0" width="54" height="58" fill="#E3A32A"/>'
        '<rect x="107" y="0" width="53" height="58" fill="#EFE0BE"/>'
        '<path d="M0,58 L0,31 L53,31 L53,29 L107,29 L107,31 L160,31 L160,58" '
        'stroke="#A03232" stroke-width="2" fill="none"/>'
        '</svg>'
        '<div style="font-size:11px;color:#444;max-width:170px;margin:2px auto 0">'
        '<b>Alternative - 33 / 34 / 33</b><br>production spread fairly evenly across the '
        'whole flowering period</div>'
        '</div>'

        '</div>'
        '<div style="font-size:11px;color:#777;margin-top:6px">Illustrative only, with the three '
        'phases drawn as equal-length for clarity - the real curve is flat within each phase, not a '
        'smooth bump: its height there is just that phase’s share divided by its length in days, '
        'so a short phase with a large share (like the default peak) sits much higher than a phase of '
        'the same length with a small share. The flowering window’s actual length, start and end '
        'dates still come from that species’ own predicted phenology; these three sliders only '
        'decide how the total production is shared out across that window.</div>'
        '</div>')
    rd_begin = widgets.FloatSlider(value=15, min=0, max=100, step=1,
                                   description="Beginning (%):",
                                   style={"description_width": "110px"},
                                   continuous_update=False, readout=False,
                                   tooltip="Share of total seasonal production before peak")
    rd_peak  = widgets.FloatSlider(value=70, min=0, max=100, step=1,
                                   description="Peak (%):",
                                   style={"description_width": "110px"},
                                   continuous_update=False, readout=False,
                                   tooltip="Share of total seasonal production during peak")
    rd_end   = widgets.FloatSlider(value=15, min=0, max=100, step=1,
                                   description="End (%):",
                                   style={"description_width": "110px"},
                                   continuous_update=False, readout=False, disabled=True,
                                   tooltip="Calculated automatically: 100 - Beginning - Peak")
    _rd_num = {}
    for _k, _s in (("b", rd_begin), ("p", rd_peak), ("e", rd_end)):
        _n = widgets.BoundedFloatText(value=_s.value, min=0, max=100, step=1,
                                      layout=widgets.Layout(width="80px"),
                                      disabled=(_k == "e"))
        widgets.jslink((_s, "value"), (_n, "value"))
        _rd_num[_k] = _n
    rd_end_note = widgets.HTML('<span style="font-size:12px;color:#888">'
                               'calculated automatically so the three shares sum to 100</span>')
    rd_rows = widgets.VBox([
        widgets.HBox([rd_begin, _rd_num["b"]]),
        widgets.HBox([rd_peak, _rd_num["p"]]),
        widgets.HBox([rd_end, _rd_num["e"], rd_end_note]),
    ])
    _rd_guard = {"on": False}

    def _rd_balance(change):
        if _rd_guard["on"]:
            return
        _rd_guard["on"] = True
        try:
            b, p = rd_begin.value, rd_peak.value
            if b + p > 100:
                if change["owner"] is rd_begin:
                    rd_peak.value = 100 - b
                else:
                    rd_begin.value = 100 - p
            rd_end.value = 100 - rd_begin.value - rd_peak.value
        finally:
            _rd_guard["on"] = False
    rd_begin.observe(_rd_balance, names="value")
    rd_peak.observe(_rd_balance, names="value")

    # ── Step 5: Run ───────────────────────────────────────────────────────
    s5 = widgets.HTML(_step_html(5, "Run simulation"))
    i_s5_box = widgets.HTML(
        '<div style="background:#F6EFD9;border-left:3px solid #9AA45A;padding:8px 14px;margin:4px 0 8px;border-radius:0 6px 6px 0;max-width:860px;font-size:13px;line-height:1.5;">'
        "Check the <b>Ready</b> line above, then click <b style='color:#5E6B2A'>\u25b6 Run simulation</b>. "
        "A progress bar tracks plant \u00d7 year combinations processed. You can click "
        "<b style='color:#C77B6E'>\u23f9 Stop</b> at any time to end the run early; results computed "
        "so far are kept.<br><br>"
        "When the run completes, results appear below in three tabs:"
        "<ul style='margin:4px 0 4px 18px;padding:0'>"
        "<li><b>Plots</b>: an interactive panel for exploring daily production and seasonal trends, "
        "and, at landscape level, an animated map of resource distribution across the season. "
        "Use <b>\U0001f4be Save this plot (HTML)</b> above a plot to save it, or the camera icon in its toolbar for a PNG.</li>"
        "<li><b>Simulation details</b>: the run messages, quality checks and per-species phenology results.</li>"
        "<li><b>Downloads</b>: CSV files with pollen, nectar and sugar curves, and a "
        "<b>\U0001f4be Save simulation as log file</b> button, which saves a text record of the settings, "
        "the input data and the flowering dates (start and end DOY per species and year). "
        "The \u201cSave as\u201d label is added to the names of all saved files (CSVs, log, plots and animation); if it is empty, a timestamp is used.</li></ul>"
        "<b>\u21ba Reset all settings</b> (at the bottom of this step) clears everything and restarts the tool."
        '</div>')
    # Shared across every saved file from this run (log file, and the CSV
    # download buttons built in _finish_run below) - one label instead of
    # typing it separately for each button, same reasoning as the
    # animation "Save as" field in visualization.py. Read fresh by each
    # button's own callable filepath at click time, so changing it after
    # a run has finished (but before clicking a save button) still takes
    # effect - see _unique_output_path.
    run_label_w = widgets.Text(
        description="Save as:",
        placeholder="optional label for this run's saved files, e.g. 'baseline'",
        style={"description_width": "70px"},
        layout=widgets.Layout(width="420px"),
        tooltip="Added to every saved file's name from this run (log file "
                "and CSV downloads) so a later run doesn't overwrite this "
                "one. Leave blank to save with a timestamp instead.")
    run_btn = widgets.Button(
        description=" Run simulation", button_style="success",
        layout=widgets.Layout(width="220px", height="40px"),
        icon="play", tooltip="Start the simulation with current settings")
    stop_btn = widgets.Button(
        description=" Stop", button_style="danger",
        layout=widgets.Layout(width="120px", height="40px"),
        icon="stop", tooltip="Stop the running simulation", disabled=True)
    sim_out     = widgets.Output(layout=widgets.Layout(
        border="1px solid #E3D6B0", padding="8px", min_height="60px"))
    result_area = widgets.VBox([])
    run_state   = {"cancel_event": None}

    # Run summary line (level/years/resource distribution), validation/
    # outcome warnings, and the live progress bar - all kept OUTSIDE
    # sim_out, and so outside the "Simulation details" accordion below,
    # so they stay visible even while that's collapsed. progress_area
    # holds the progress bar itself, which is rebuilt fresh each run (its
    # max depends on that run's species count).
    run_header    = widgets.HTML("")
    run_warning   = widgets.HTML("")
    progress_area = widgets.VBox([])

    # Live habitat/landscape aggregation status - same reasoning: updated
    # IN PLACE (⏳ -> ✅) rather than just appended to a scrolling log, and
    # stays visible even while "Simulation details" below is collapsed.
    hab_agg_status  = widgets.HTML("")
    land_agg_status = widgets.HTML("")
    run_done_status = widgets.HTML("")   # "Complete - N species x M years" line

    # The verbose per-species/per-year log (phenology reliability, "click
    # to show DOY predictions" links, skip/fallback reports, etc.) goes
    # inside this collapsed-by-default accordion instead of straight into
    # the page - sim_out itself is unchanged and still accumulates exactly
    # as before, this just changes how it's displayed.
    sim_out_accordion = widgets.Accordion(children=[sim_out])
    sim_out_accordion.set_title(0, "Simulation details")
    sim_out_accordion.selected_index = None
    # Shared Output kept OUTSIDE the button's own row (same pattern as the
    # CSV download buttons' save_status below) - nesting the status Output
    # inside the button's own box, as a plain _download_button() call
    # would, made that box stretch to the full row width and center once
    # something was displayed into it.
    save_log_status = widgets.Output()
    applied = {"years": None, "rd": None}   # Step 2 / Step 4 values confirmed with Apply
    run_info = {}        # structured record of the current/last run (feeds the log file)
    saved_files = []     # names of files saved from the current run

    def _dl(*a, **k):
        if "tooltip" not in k and a:
            k["tooltip"] = _csv_tooltip(str(a[0]))
        return _download_button(*a, on_saved=saved_files.append, **k)

    save_log_row = widgets.HBox([_download_button(
        "💾 Save simulation as log file",
        lambda: _build_run_log(dict(run_info, saved_files=list(saved_files)),
                               _output_widget_to_text(sim_out)),
        lambda: _unique_output_path(output_data, "simulation_log", "txt",
                                    run_label_w.value),
        shared_out=save_log_status, on_saved=saved_files.append,
        tooltip=("Plain-text record of this run: settings used, input data summary, warnings, "
                 "phenology model quality per species, predicted flowering dates, files saved "
                 "and machine-readable settings (and any user-modified compositions). Saved as "
                 "simulation_log[_label].txt in Data/Output_data."))])

    # Results area: tabs shown from the moment a run starts (the live log is
    # in 'Simulation details'); plots and CSV buttons are filled in when the
    # run completes.
    _RES_PH = "<i style='font-size:12px;color:#888'>{}</i>"
    plots_holder = widgets.VBox([widgets.HTML(_RES_PH.format(
        "Plots appear here when the run completes."))])
    dl_holder = widgets.VBox([widgets.HTML(_RES_PH.format(
        "CSV download buttons appear here when the run completes."))])
    res_tabs = widgets.Tab(children=[
        plots_holder,
        widgets.VBox([sim_out]),
        widgets.VBox([dl_holder, save_log_row, save_log_status]),
    ])
    for _i, _t in enumerate(("Plots", "Simulation details", "Downloads")):
        res_tabs.set_title(_i, _t)
    res_tabs.layout.display = "none"

    def _on_stop(_):
        if run_state["cancel_event"] is not None:
            run_state["cancel_event"].set()
            stop_btn.disabled = True
            with sim_out:
                print("⏹  Stopping after the current plant-year finishes…")

    def _on_run(_):
        run_btn.disabled = True
        result_area.children = []
        plots_holder.children = [widgets.HTML(_RES_PH.format(
            "Plots appear here when the run completes."))]
        dl_holder.children = [widgets.HTML(_RES_PH.format(
            "CSV download buttons appear here when the run completes."))]
        res_tabs.selected_index = 0
        res_tabs.layout.display = None
        run_header.value       = ""
        run_warning.value      = ""
        progress_area.children = []
        hab_agg_status.value   = ""
        land_agg_status.value  = ""
        run_done_status.value  = ""

        # Phenology data has to be processed (Step 1) before Run does
        # anything useful - without it, state["years"] is still [] and
        # year_slider still shows its hardcoded placeholder range, so the
        # simulation would otherwise silently run against no real
        # temperature/phenology data at all and produce nothing, with no
        # indication why.
        if not state.get("years"):
            run_warning.value = _warn(
                "Process phenology data first (Step 1 - click "
                "'Process phenology data') before running the simulation.")
            run_btn.disabled = False
            return

        _yr_eff = _years_effective()
        years         = list(range(_yr_eff[0], _yr_eff[1] + 1))
        resource_dist = _rd_effective()
        _pend = []
        if list(year_slider.value) != _yr_eff:
            _pend.append(f"the years shown in Step 2 ({year_slider.value[0]}-{year_slider.value[1]}) "
                         f"were not applied - used {_yr_eff[0]}-{_yr_eff[1]}")
        if [rd_begin.value, rd_peak.value, rd_end.value] != resource_dist:
            _pend.append("the resource distribution shown in Step 4 was not applied - used "
                         + " / ".join(f"{v:g}" for v in resource_dist))
        if _pend:
            run_warning.value = _warn("Click Apply to use changes in Steps 2 and 4: "
                                      + "; ".join(_pend) + ".")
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
        run_header.value = (
            f"<b>▶ Level:</b> {level} &nbsp;|&nbsp; "
            f"<b>Years:</b> {years[0]}–{years[-1]} &nbsp;|&nbsp; "
            f"<b>Resource distribution:</b> {resource_dist}")

        # ── Validation / species resolution (fast, runs synchronously on
        #    the main thread - no need to background this part) ──────────
        if level == "Species":
            selected_plants = list(sp_select.value)
            if not selected_plants:
                run_warning.value = _warn("No species selected.")
                run_btn.disabled = False
                return
            sel_hab_codes = []

        elif level == "Habitat":
            sel_hab_names = list(hab_select.value)
            if not sel_hab_names:
                run_warning.value = _warn("No habitats selected.")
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
                run_warning.value = _warn(
                    "Click 'Process landscape' above first (choose and apply "
                    "a quality filter there), then run the simulation.")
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
                run_warning.value = _warn(
                    "No species left after the quality filter - widen the "
                    "filter in 'Process landscape' above, or check the "
                    "habitats detected.")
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
        # ── Record of this run for the log file ──────────────────────────
        saved_files.clear()
        run_info.clear()
        _yrs_all = state.get("years") or []
        _qf = (sp_qual_filter.value if level == "Species" else hab_sp_qual_filter.value)
        _src = phen_radio.value.split(" (")[0]
        _settings = [("Phenology source", _src)]
        if state.get("latitude") is not None:
            _settings.append(("Coordinates", f"lat {state['latitude']}, lon {state['longitude']}"))
        if _yrs_all:
            _settings.append(("Years available", f"{_yrs_all[0]}-{_yrs_all[-1]} ({len(_yrs_all)} years)"))
        _settings.append(("Simulation years", f"{years[0]}-{years[-1]} ({len(years)} years)"))
        _settings.append(("Level of analysis", level))
        if level == "Species":
            _sel = sorted(selected_plants)
        elif level == "Habitat":
            _sel = list(sel_hab_names)
        else:
            _sel = [hab_name(c) for c in sel_hab_codes]
        _settings.append(("Selection", f"{len(_sel)} item(s): " + "; ".join(_sel)))
        _settings.append(("Phenology quality filter", _qf.split(" (")[0]))
        _settings.append(("Resource distribution (Begin / Peak / End %)",
                          " / ".join(f"{v:g}" for v in resource_dist)))
        _counts = [("Species with complete data in the tool", len(holder.df_plants_all))]
        if level in ("Habitat", "Landscape") and _n_habitat_species is not None:
            _counts.append(("Simulatable species in the selected habitats (before quality filter)",
                            _n_habitat_species))
            _counts.append(("Species removed by the quality filter",
                            max(_n_habitat_species - len(selected_plants), 0)))
        _counts.append(("Species simulated", len(selected_plants)))
        _counts.append(("Plant-years to simulate", f"{len(selected_plants) * len(years)} "
                        f"({len(selected_plants)} species x {len(years)} years)"))
        _items = (hab_cur["items"] if level == "Habitat"
                  else land_state.get("detail_items", []) if level == "Landscape" else [])
        run_info.update(
            label=run_label_w.value.strip(),
            started=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            status="Running", settings=_settings, counts=_counts,
            habitat_counts=[(i["name"], len(i["cover_map"]), i["n_sim"]) for i in _items],
            modified=[dict(name=i["name"], **modified_habs[i["code"]])
                      for i in _items if i.get("code") in modified_habs],
            warnings=([f"Quality filter '{_qf.split(' (')[0]}' applied: {len(selected_plants)} species retained."]
                      if level in ("Habitat", "Landscape") and _qf.split(" (")[0] != "All species" else []),
            doy={},
            settings_json=dict(
                label=run_label_w.value.strip(), phenology_source=_src,
                latitude=state.get("latitude"), longitude=state.get("longitude"),
                years=[years[0], years[-1]], level=level, selection=_sel,
                quality_filter=_qf.split(" (")[0], resource_distribution=list(resource_dist)))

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
        progress_area.children = [widgets.HBox([progress_bar, progress_lbl])]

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

        # Per-plant production_warning (set when pollen/nectar/sugar was
        # masked to 0.0 because it was never measured, not confirmed zero -
        # see get_plant_data) - handed to interactive_plant_plots below so
        # the warning is visible next to that plant's plot too, not just in
        # the simulation log. Written only from on_plant_done, synchronously
        # within the worker thread's own loop (not deferred like the rest of
        # on_plant_done), and only read afterwards from _finish_run, which
        # the main thread doesn't run until the worker thread has already
        # finished - so no lock is needed.
        production_warnings = {}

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
            if production_warning:
                production_warnings[plant] = production_warning
            run_info.setdefault("doy", {})[plant] = list(year_doys)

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
                run_info["finished"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                run_info["status"] = "Stopped early by user" if cancelled else "Complete"
                _w = []
                if skipped:
                    _w.append(f"{len(skipped)} plant-year(s) skipped:")
                    _w += [f"    {p}: {r}" for p, r in skipped[:50]]
                    if len(skipped) > 50:
                        _w.append(f"    ... and {len(skipped) - 50} more.")
                for p, msg in production_warnings.items():
                    _w.append(f"{p}: {re.sub(r'<[^>]+>', '', str(msg)).strip()}")
                run_info["warnings"] = _w + run_info.get("warnings", [])
                run_info["quality_lines"] = _quality_log_lines(
                    selected_plants, holder, state["phen_dates"] is not None)

                if ComboP.empty:
                    if cancelled:
                        run_warning.value = _warn("Stopped before any results were produced.")
                    elif skipped:
                        run_warning.value = _warn("No results - all plant-year combinations were skipped.")
                        with capture_output() as _cap:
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
                        _push_captured(sim_out, _cap)
                    else:
                        run_warning.value = _warn(
                            "No plants were processed at all - check species selection.")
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
                    run_info["warnings"] = run_info.get("warnings", []) + [
                        f"{len(fallbacks)} plant-year stage(s) used end-of-year fallback "
                        f"(GDD threshold not reached):"] + [
                        f"    {fb[0]} {fb[1]} - {fb[2]} stage: threshold {fb[3]} GDD, "
                        f"reached {fb[4]} GDD" for fb in fallbacks[:50]]
                if fallbacks:
                    with capture_output() as _cap:
                        # Use IPython's own HTML (not the ipywidgets one):
                        # it captures with a real "text/html" entry, so the
                        # saved log file shows the actual message instead of
                        # a truncated "HTML(value=...)" widget repr.
                        display(_IPyHTML(_gdd_fallback_html(fallbacks)))
                    _push_captured(sim_out, _cap)

                # Habitat / landscape aggregation
                HabP = HabN = HabS = None
                LandP = LandN = LandS = None
                lc_pollen = lc_nectar = lc_sugar = None
                lc_pollen_wide = lc_nectar_wide = lc_sugar_wide = None
                hab_pollen_curves = hab_nectar_curves = hab_sugar_curves = None
                hab_pollen_curves_wide = hab_nectar_curves_wide = hab_sugar_curves_wide = None

                if level in ("Habitat", "Landscape"):
                    hab_agg_status.value = "⏳ Aggregating to habitat level…"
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
                    hab_agg_status.value = (
                        "✅ Aggregating to habitat level done..." if HabP_list else
                        "⚠️ Aggregating to habitat level done - no habitats produced results.")

                if level == "Landscape" and not df_raster.empty and HabP is not None:
                    land_agg_status.value = "⏳ Aggregating to landscape level…"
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
                        land_agg_status.value = "✅ Aggregating to landscape level done..."
                    except Exception as exc:
                        land_agg_status.value = "⚠️ Landscape aggregation failed - see details below."
                        with capture_output() as _cap:
                            print(f"⚠️  Landscape aggregation failed: {exc}")
                        _push_captured(sim_out, _cap)

                # Shown next to the aggregation status lines above (not
                # repeated inside the collapsed simulation details).
                if cancelled:
                    run_done_status.value = (
                        f"<span style='color:#C77B6E'>⏹</span> Stopped early - showing partial results for "
                        f"{ComboP['plant'].nunique()} of {len(selected_plants)} species.")
                else:
                    run_done_status.value = (
                        f"✅ Complete - {len(selected_plants)} species × {len(years)} year(s).")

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
                        _dl("💾 Pollen CSV", lambda: ComboP,
                                         lambda stem="pollen_curves": _unique_output_path(out_dir, stem, "csv", run_label_w.value), save_status),
                        _dl("💾 Nectar CSV", lambda: ComboN,
                                         lambda stem="nectar_curves": _unique_output_path(out_dir, stem, "csv", run_label_w.value), save_status),
                        _dl("💾 Sugar CSV",  lambda: ComboS,
                                         lambda stem="sugar_curves": _unique_output_path(out_dir, stem, "csv", run_label_w.value), save_status),
                    ]

                if level == "Habitat" and hab_pollen_curves_wide is not None:
                    dl_btns += [
                        _dl("💾 Pollen CSV (habitat)", lambda: hab_pollen_curves_wide,
                                         lambda stem="pollen_curves_habitat": _unique_output_path(out_dir, stem, "csv", run_label_w.value), save_status),
                        _dl("💾 Nectar CSV (habitat)", lambda: hab_nectar_curves_wide,
                                         lambda stem="nectar_curves_habitat": _unique_output_path(out_dir, stem, "csv", run_label_w.value), save_status),
                        _dl("💾 Sugar CSV (habitat)",  lambda: hab_sugar_curves_wide,
                                         lambda stem="sugar_curves_habitat": _unique_output_path(out_dir, stem, "csv", run_label_w.value), save_status),
                    ]
                if level == "Habitat" and HabP is not None:
                    dl_btns += [
                        _dl("💾 Pollen CSV (habitat, by species)", lambda: HabP,
                                         lambda stem="pollen_curves_habitat_by_species": _unique_output_path(out_dir, stem, "csv", run_label_w.value), save_status),
                        _dl("💾 Nectar CSV (habitat, by species)", lambda: HabN,
                                         lambda stem="nectar_curves_habitat_by_species": _unique_output_path(out_dir, stem, "csv", run_label_w.value), save_status),
                        _dl("💾 Sugar CSV (habitat, by species)",  lambda: HabS,
                                         lambda stem="sugar_curves_habitat_by_species": _unique_output_path(out_dir, stem, "csv", run_label_w.value), save_status),
                    ]
                if lc_pollen_wide is not None:
                    dl_btns += [
                        _dl("💾 Pollen CSV (landscape)", lambda: lc_pollen_wide,
                                         lambda stem="pollen_curves_landscape": _unique_output_path(out_dir, stem, "csv", run_label_w.value), save_status),
                        _dl("💾 Nectar CSV (landscape)", lambda: lc_nectar_wide,
                                         lambda stem="nectar_curves_landscape": _unique_output_path(out_dir, stem, "csv", run_label_w.value), save_status),
                        _dl("💾 Sugar CSV (landscape)",  lambda: lc_sugar_wide,
                                         lambda stem="sugar_curves_landscape": _unique_output_path(out_dir, stem, "csv", run_label_w.value), save_status),
                    ]
                if LandP is not None:
                    dl_btns += [
                        _dl("💾 Pollen CSV (landscape, by species/habitat)", lambda: LandP,
                                         lambda stem="pollen_curves_landscape_by_species_habitat": _unique_output_path(out_dir, stem, "csv", run_label_w.value), save_status),
                        _dl("💾 Nectar CSV (landscape, by species/habitat)", lambda: LandN,
                                         lambda stem="nectar_curves_landscape_by_species_habitat": _unique_output_path(out_dir, stem, "csv", run_label_w.value), save_status),
                        _dl("💾 Sugar CSV (landscape, by species/habitat)",  lambda: LandS,
                                         lambda stem="sugar_curves_landscape_by_species_habitat": _unique_output_path(out_dir, stem, "csv", run_label_w.value), save_status),
                    ]

                # Plots
                from visualization import (interactive_plant_plots,
                                            interactive_habitat_plots,
                                            interactive_landscape_plots)
                res_tabs.selected_index = 0   # show Plots so figures render at full size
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
                        interactive_plant_plots(
                            ComboP, ComboN, ComboS,
                            production_warnings=production_warnings,
                            output_dir=output_data,
                            label_getter=lambda: run_label_w.value)
                    elif level == "Habitat" and HabP is not None:
                        interactive_habitat_plots(
                            HabP, HabN, HabS,
                            output_dir=output_data,
                            label_getter=lambda: run_label_w.value)
                    elif level == "Landscape" and LandP is not None:
                        interactive_landscape_plots(
                            LandP, LandN, LandS,
                            raster_array       = _raster_array,
                            raster_description = _raster_description,
                            hab_pollen_curves  = hab_pollen_curves,
                            hab_nectar_curves  = hab_nectar_curves,
                            hab_sugar_curves   = hab_sugar_curves,
                            output_dir         = output_data,
                            pixel_size         = _raster_pixel_size,
                            label_getter       = lambda: run_label_w.value)
                _push_captured(plot_out, _cap)

                dl_holder.children = [
                    widgets.HTML(
                        "<div style='font-size:12px;color:#555;margin:2px 0 8px'>"
                        "Each button below saves that dataset as a CSV file to your "
                        "<code>Data/Output_data</code> folder on your own computer. Plots are saved from the "
                        "<b>Plots</b> tab, with the button above each plot.</div>"),
                    widgets.HBox(dl_btns),
                    save_status,
                ]
                plots_holder.children = [plot_out]
            except InputDataError as exc:
                with capture_output() as _cap:
                    print(f"❌ {exc}")
                _push_captured(sim_out, _cap)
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
            except Exception as _exc:
                # A problem with an input file: show only the message.
                tb = (str(_exc) if isinstance(_exc, InputDataError)
                      else traceback.format_exc())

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

    # ── Step panels, step navigator and run checklist ─────────────────────
    # Presentation only: the step widgets above (and every callback) are
    # unchanged; they are just wrapped so finished steps can collapse to a
    # one-line summary, and a status bar / checklist shows what is done.
    apply_years_btn = widgets.Button(description="Apply years", button_style="primary",
                                     tooltip="Confirm the years and collapse this step")
    apply_rd_btn    = widgets.Button(description="Apply distribution", button_style="primary",
                                     tooltip="Confirm the resource distribution and collapse this step")
    reset_years_btn = widgets.Button(description="Return to default",
                                     tooltip="Back to the full year range")
    reset_rd_btn    = widgets.Button(description="Return to defaults",
                                     tooltip="Back to 15 / 70 / 15")
    apply_sel_btn   = widgets.Button(description="Done - collapse step", button_style="primary",
                                     tooltip="Collapse this step to a one-line summary. Optional: whatever is selected here is used at Run anyway.")
    apply_sel_msg   = widgets.HTML("")

    st0 = _make_step(0, "Environment setup", [i_s0_box, env_status], open_label="details")
    st1 = _make_step(1, "Phenology data source",
                     [i_s1_box, phen_radio, phen_input_box, process_phen_btn, phen_status],
                     "required", "req")
    st2 = _make_step(2, "Simulation years", [i_s2_box, year_slider, widgets.HBox([apply_years_btn, reset_years_btn])],
                     "default: full range")
    st3 = _make_step(3, "Level of analysis",
                     [i_s3_box, level_radio, level_content, widgets.HBox([apply_sel_btn]), apply_sel_msg],
                     "selection required", "req")
    st4 = _make_step(4, "Resource distribution between flowering phases",
                     [i_s4_box, rd_rows, widgets.HBox([apply_rd_btn, reset_rd_btn])],
                     "default: 15 / 70 / 15")
    ready_html = widgets.HTML("")
    reset_html = widgets.HTML(
        '<div style="margin:8px 0 2px"><a href="" class="frc-linkbtn" '
        'onclick="return confirm(\'Reset all settings? Uploaded files, selections and '
        'results will be cleared and the tool restarts.\');" '
        'style="color:#A03232;font-size:13px;text-decoration:none;border:1px solid #A03232;'
        'border-radius:4px;padding:4px 10px;">\u21ba Reset all settings</a></div>')
    st5 = _make_step(5, "Run simulation",
                     [i_s5_box, ready_html, run_label_w, widgets.HBox([run_btn, stop_btn]),
                      reset_html],
                     "not ready", "req")
    nav = widgets.HTML("")
    nav.add_class("frc-nav")

    def _sel_summary():
        lvl = level_radio.value
        if lvl == "Species":
            sel = list(sp_select.value)
            more = "\u2026" if len(sel) > 3 else ""
            return bool(sel), (f"Species level \u00b7 {len(sel)} species"
                               + (": " + ", ".join(sel[:3]) + more if sel else ""))
        if lvl == "Habitat":
            sel = list(hab_select.value)
            more = "\u2026" if len(sel) > 3 else ""
            return bool(sel), (f"Habitat level \u00b7 {len(sel)} habitat(s)"
                               + (": " + ", ".join(sel[:3]) + more if sel else ""))
        sp_df = land_state.get("selected_species_df")
        n_sp = 0 if sp_df is None else len(sp_df)
        n_h = len(land_state.get("selected_habitat_codes", []) or [])
        ok = bool(land_state.get("processed")) and n_sp > 0
        return ok, f"Landscape level \u00b7 {n_h} habitat(s), {n_sp} species"

    def _phen_summary():
        choice = phen_radio.value.split(" (")[0]
        yrs = state.get("years") or []
        txt = choice
        if "open-meteo" in choice.lower() and state.get("latitude") is not None:
            txt += f" \u00b7 {state['latitude']}, {state['longitude']}"
        if yrs:
            txt += f" \u00b7 {len(yrs)} years ({yrs[0]}\u2013{yrs[-1]})"
        return txt

    def _years_effective():
        """Years used at Run: the applied range, else the full range (default)."""
        if applied["years"]:
            return list(applied["years"])
        yrs = state.get("years") or []
        if yrs:
            return [yrs[0], yrs[-1]]
        return list(year_slider.value)

    def _rd_effective():
        """Distribution used at Run: the applied values, else 15 / 70 / 15."""
        return list(applied["rd"]) if applied["rd"] else [15, 70, 15]

    def _years_summary():
        y = _years_effective()
        return f"Years {y[0]}\u2013{y[1]}"

    def _rd_summary():
        b, p, e = _rd_effective()
        return f"Beginning {b:g} \u00b7 Peak {p:g} \u00b7 End {e:g}"

    def _pending_note():
        out = []
        if list(year_slider.value) != _years_effective():
            out.append("Step 2: years changed but not applied")
        if [rd_begin.value, rd_peak.value, rd_end.value] != _rd_effective():
            out.append("Step 4: distribution changed but not applied")
        return out

    def _refresh_status():
        ok1 = bool(state.get("years"))
        ok3, _txt = _sel_summary()
        n_req = int(ok1) + int(ok3)
        miss = []
        if not ok1:
            miss.append((1, "Phenology data processed (Step 1)"))
        if not ok3:
            miss.append((3, "Species / habitat selected, or landscape processed (Step 3)"))
        if miss:
            lines = "".join(
                f'<div style="color:#8a5a00">\u26d4 {m} - '
                f'<a href="#frc-step-{k}" style="color:#A03232">go to Step {k}</a></div>'
                for k, m in miss)
            ready_html.value = (
                '<div style="border-left:3px solid #E3A32A;background:#FDF3DC;padding:6px 12px;'
                'font-size:13px;max-width:860px;margin:4px 0 8px;border-radius:0 6px 6px 0;">'
                f'<b>Before you can run:</b>{lines}'
                '<div style="color:#666;font-size:12px;margin-top:3px">'
                'Steps 2 and 4 will use: ' + _years_summary() + ' \u00b7 '
                + _rd_summary() + '.</div></div>')
            pass
            st5.set_status("not ready", "req")
        else:
            ready_html.value = (
                '<div style="border-left:3px solid #5E6B2A;background:#F3F6E4;padding:6px 12px;'
                'font-size:13px;max-width:860px;margin:4px 0 8px;border-radius:0 6px 6px 0;">'
                '\u2705 <b>Ready to run</b> with: ' + _years_summary() + ' \u00b7 '
                + _rd_summary() + '.'
                + ''.join(f'<div style="color:#8a5a00">\u26a0 {m} - click Apply to use it '
                          '(otherwise the values above are used).</div>'
                          for m in _pending_note()) + '</div>')
            st5.set_status("ready", "ok")
        pills = []
        for n, name, stp in ((0, "Setup", st0), (1, "Phenology", st1), (2, "Years", st2),
                             (3, "Level", st3), (4, "Distribution", st4), (5, "Run", st5)):
            if n == 5:
                ic, edge, bg = ("\u25b6", "#A03232" if not miss else "#D9CFAE", "#F6EFD9")
            elif stp.st["done"]:
                ic, edge, bg = "\u2713", "#5E6B2A", "#F6EFD9"
            elif n in (1, 3):
                ic, edge, bg = "\u25cf", "#E3A32A", "#FDF3DC"
            else:
                ic, edge, bg = "\u25cb", "#D9CFAE", "#F6EFD9"
            pills.append(
                f'<a href="#frc-step-{n}" style="text-decoration:none;color:#2b2118;'
                f'font-size:13px;border-left:3px solid {edge};background:{bg};'
                f'padding:3px 10px;margin-right:4px;display:inline-block;">{ic} {n}. {name}</a>')
        nav.value = ("<div style='padding:0 2px'>" + "".join(pills)
                     + f"<span style='float:right;font-size:12px;color:#666;margin-top:4px'>"
                       f"{n_req} of 2 required steps ready</span></div>")

    # -- Step 0: start collapsed when everything was found, open otherwise
    if holder.data_loaded and n_habitats > 0:
        st0.mark_done(f"{n_species} species \u00b7 {n_habitats} habitat type(s) available")
    else:
        st0.set_status("\u26a0 check input files", "req")

    # -- Step 1: runs after the existing 'Process phenology data' handler
    def _after_process_phen(_):
        if state.get("years") and "Ready" in phen_status.value:
            st1.mark_done(_phen_summary())
            applied["years"] = None
            st2.mark_pending("default: full range")
            st2.set_summary(_years_summary())
        else:
            st1.mark_pending("required", "req")
        _refresh_status()
    process_phen_btn.on_click(_after_process_phen)

    # -- Steps 2 and 4: the defaults are used unless a change is confirmed with Apply
    def _sync_years():
        cur = list(year_slider.value)
        if cur == _years_effective():
            if applied["years"]:
                st2.mark_done(_years_summary(), collapse=False)
            else:
                st2.mark_pending("default: full range")
        else:
            st2.mark_pending("changed - click Apply to use it", "req")

    def _sync_rd():
        cur = [rd_begin.value, rd_peak.value, rd_end.value]
        if cur == _rd_effective():
            if applied["rd"]:
                st4.mark_done(_rd_summary(), collapse=False)
            else:
                st4.mark_pending("default: 15 / 70 / 15")
        else:
            st4.mark_pending("changed - click Apply to use it", "req")

    def _apply_years(_):
        applied["years"] = list(year_slider.value)
        st2.mark_done(_years_summary())
        _refresh_status()
    apply_years_btn.on_click(_apply_years)

    def _apply_rd(_):
        applied["rd"] = [rd_begin.value, rd_peak.value, rd_end.value]
        st4.mark_done(_rd_summary())
        _refresh_status()
    apply_rd_btn.on_click(_apply_rd)

    def _reset_years(_):
        applied["years"] = None
        yrs = state.get("years") or []
        if yrs:
            year_slider.value = [yrs[0], yrs[-1]]
        _sync_years(); _refresh_status()
    reset_years_btn.on_click(_reset_years)

    def _reset_rd(_):
        applied["rd"] = None
        _rd_guard["on"] = True
        rd_begin.value, rd_peak.value, rd_end.value = 15, 70, 15
        _rd_guard["on"] = False
        _sync_rd(); _refresh_status()
    reset_rd_btn.on_click(_reset_rd)

    def _on_years_change(_):
        _sync_years(); _refresh_status()
    year_slider.observe(_on_years_change, names="value")

    def _on_rd_change(_):
        _sync_rd(); _refresh_status()
    for _w in (rd_begin, rd_peak, rd_end):
        _w.observe(_on_rd_change, names="value")

    # -- Step 3
    def _apply_sel(_):
        ok, txt = _sel_summary()
        if ok:
            apply_sel_msg.value = ""
            st3.mark_done(txt)
        else:
            apply_sel_msg.value = _warn(
                "Select at least one species / habitat (or process the landscape) first.")
        _refresh_status()
    apply_sel_btn.on_click(_apply_sel)

    def _on_sel_change(_):
        ok, txt = _sel_summary()
        if st3.st["done"]:
            if ok:
                st3.set_summary(txt)
            else:
                st3.mark_pending("selection required", "req")
        _refresh_status()
    for _w in (sp_select, hab_select, level_radio):
        _w.observe(_on_sel_change, names="value")
    land_process_btn.on_click(lambda _b: _refresh_status())

    # -- Disable nothing: Run keeps its own validation messages; this only
    #    refreshes the checklist after a run ends.
    stop_btn.observe(lambda _c: _refresh_status(), names="disabled")
    _refresh_status()

    # ── Assemble UI ───────────────────────────────────────────────────────
    ui = widgets.VBox([
        header, nav,
        st0.box, st1.box, st2.box, st3.box, st4.box, st5.box,
        run_header, run_warning, progress_area,
        hab_agg_status, land_agg_status, run_done_status,
        res_tabs,
    ], layout=widgets.Layout(padding="10px 0"))

    display(ui)
