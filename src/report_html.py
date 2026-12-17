"""
report_html.py
===============
Pure HTML/report-generation helpers used by io_utils.py's widgets.

Everything here takes plain data (DataFrames, lists, dicts) and returns
either an HTML string or a plain Python value - nothing in this module
touches an ipywidgets object directly. That's a deliberate boundary: it's
what makes these functions safe to unit-test without spinning up any
widget/Voila machinery (see tests/test_report_html.py), and safe to read
or edit without needing to reason about the threading/event-wiring logic
that the rest of io_utils.py is full of.

If a function needs to mutate a live widget (e.g. _update_filter_options,
which sets a Dropdown's .options), it stays in io_utils.py instead - that
coupling to widget state is exactly what this module exists to keep out.

Public API
----------
_ok, _warn, _err, _step_html         : small inline status/heading helpers
_TABLE_BORDER, _TABLE_HEADER_BG      : shared table styling constants
_EXCLUSION_CATEGORY_LABELS           : ordered (key, label) pairs for diagnose_missing_plants categories
_missing_plants_html                 : per-species exclusion table + detail dropdown
_gdd_fallback_html                   : GDD end-of-year-fallback table + detail dropdown
_QUAL_BADGE, _QUAL_LEGEND            : phenology-model quality-tier styling/legend
_make_quality_html                   : per-species phenology quality table
_filtered_species                    : species list filtered by quality tier
_hab_filter_counts                   : per-quality-tier species counts for a set of habitats
_not_simulated_html                  : species -> reason(s) table for one habitat's unusable species
_hab_quality_summary_html            : per-habitat summary table wrapper (habitat-code aware)
_landscape_quality_html              : per-habitat summary table + per-habitat detail data (name-based)
"""

import pandas as pd

from env_utils import find_habitat_file, diagnose_missing_plants, read_habitat_composition


# ---------------------------------------------------------------------------
# HTML status helpers
# ---------------------------------------------------------------------------

def _ok(msg):   return f'<span style="color:#5E6B2A">✅ {msg}</span>'
def _warn(msg): return f'<span style="color:#b85c00">⚠️  {msg}</span>'
def _err(msg):  return f'<span style="color:#c0392b">❌ {msg}</span>'

_TABLE_BORDER    = "1px solid #ddd"     # very light gray cell boundaries, shared by all tables below
_TABLE_HEADER_BG = "#EFE0BE"            # header row background, matching the habitat summary table

_EXCLUSION_CATEGORY_LABELS = [
    ("unknown",           "Species outside of pre-defined list"),
    ("no_production",     "No production data"),
    ("no_resources",      "No pollen, nectar or sugar value known"),
    ("no_density",         "No density data"),
    ("no_phenology",       "No phenology data"),
    ("unreliable_start",   "Unreliable flowering-start model"),
    ("unreliable_end",     "Unreliable flowering-end model"),
]

def _missing_plants_html(plant_names, holder, heading="Species excluded from simulation",
                         plant_habitats=None):
    """
    Render why each plant in *plant_names* is missing/unusable as a compact
    category-count table (one row per failing requirement, e.g. "No density
    data: 5 species"), plus a collapsed per-species x per-category tick table
    a reader can expand for the full breakdown - instead of either a single
    flat "missing data" list, or restating every reason for every plant up
    front. Plants that turn out to be fully usable after all are silently
    skipped.

    Parameters
    ----------
    plant_habitats : dict[str, list[str]], optional
        Plant name -> habitat name(s) it was found in. When given, an extra
        "Habitat affected" column is added to the detail table.
    """
    diagnosis = diagnose_missing_plants(plant_names, holder.look, holder.prod,
                                        holder.dens, holder.phen)
    if not diagnosis:
        return ""

    counts = {key: 0 for key, _ in _EXCLUSION_CATEGORY_LABELS}
    for reasons in diagnosis.values():
        for key, _msg in reasons:
            counts[key] += 1

    _th = (f"padding:4px 8px;text-align:left;background:{_TABLE_HEADER_BG};"
          f"border:{_TABLE_BORDER}")
    _td = f"padding:4px 8px;border:{_TABLE_BORDER}"

    rows = "".join(
        f"<tr><td style='{_td}'>{label}</td>"
        f"<td style='{_td};text-align:center'>{counts[key]}</td></tr>"
        for key, label in _EXCLUSION_CATEGORY_LABELS if counts[key])

    # Per-species x per-category tick table. Reliability cells keep the
    # specific RELIABILITY_start/end label as a hover tooltip, so that
    # detail isn't lost even though the cell itself just shows a tick.
    active_categories = [(key, label) for key, label in _EXCLUSION_CATEGORY_LABELS
                         if counts[key]]
    habitat_col = f"<th style='{_th}'>Habitat affected</th>" if plant_habitats is not None else ""
    detail_header = (f"<th style='{_th}'>Species</th>" +
                     habitat_col +
                     "".join(f"<th style='{_th};text-align:center'>{label}</th>"
                            for _key, label in active_categories))
    detail_rows = []
    for plant, reasons in sorted(diagnosis.items()):
        by_key = {key: msg for key, msg in reasons}
        cells = "".join(
            f"<td style='{_td};text-align:center' title=\"{by_key[key].replace(chr(34), chr(39))}\">✓</td>"
            if key in by_key else f"<td style='{_td}'></td>"
            for key, _label in active_categories)
        habitat_cell = ""
        if plant_habitats is not None:
            hab_txt = ", ".join(sorted(plant_habitats.get(plant, []))) or "-"
            habitat_cell = f"<td style='{_td}'>{hab_txt}</td>"
        detail_rows.append(
            f"<tr><td style='{_td}'><b>{plant}</b></td>"
            f"{habitat_cell}{cells}</tr>")

    return (
        f"<div style='color:#000;font-size:12px;margin:4px 0'>"
        f"⚠️  <b>{heading} ({len(diagnosis)} species across all simulated habitats)</b>:"
        f"<table style='margin:4px 0 6px;border-collapse:collapse;font-size:12px'>"
        f"<tr><th style='{_th}'>Reason</th>"
        f"<th style='{_th};text-align:center'>Species affected</th></tr>{rows}</table>"
        f"<details><summary style='cursor:pointer'>Show per-species detail (click to expand)</summary>"
        f"<table style='margin:6px 0 4px;border-collapse:collapse;font-size:12px'>"
        f"<tr>{detail_header}</tr>{''.join(detail_rows)}</table></details>"
        f"</div>")


def _not_simulated_html(plant_names, holder):
    """
    Simple species -> reason(s) table for species that are listed in a
    single habitat's composition but can't be modelled (missing or
    unreliable data - see diagnose_missing_plants). One row per species
    with its reason(s) joined together; at single-habitat scope the list
    is usually short enough not to need _missing_plants_html's fuller
    category-count + tick-matrix treatment (that one is still used for the
    combined, cross-habitat exclusions breakdown elsewhere).
    """
    if not plant_names:
        return ""
    diagnosis = diagnose_missing_plants(sorted(plant_names), holder.look, holder.prod,
                                        holder.dens, holder.phen)
    if not diagnosis:
        return ""

    _th = (f"padding:4px 8px;text-align:left;background:{_TABLE_HEADER_BG};"
          f"border:{_TABLE_BORDER}")
    _td = f"padding:4px 8px;border:{_TABLE_BORDER}"
    rows = "".join(
        f"<tr><td style='{_td}'><b>{plant}</b></td>"
        f"<td style='{_td}'>{'; '.join(msg for _key, msg in reasons)}</td></tr>"
        for plant, reasons in sorted(diagnosis.items()))
    return (
        f"<table style='margin:4px 0;border-collapse:collapse;font-size:12px;"
        f"max-width:780px'><tr><th style='{_th}'>Species</th>"
        f"<th style='{_th}'>Reason</th></tr>{rows}</table>")

def _gdd_fallback_html(fallbacks):
    """
    Render the "used end-of-year fallback" plant-year list as a collapsed
    table (same visual style as the other summary/exclusion tables), instead
    of a plain monospace-padded print() block.

    Parameters
    ----------
    fallbacks : list[tuple[str, int, str, float, float]]
        (plant, year, stage, gdd_required, gdd_reached), as returned by
        get_gdd_fallback_report().
    """
    if not fallbacks:
        return ""

    _th = (f"padding:4px 8px;text-align:left;background:{_TABLE_HEADER_BG};"
          f"border:{_TABLE_BORDER}")
    _td = f"padding:4px 8px;border:{_TABLE_BORDER}"

    header = (
        f"<th style='{_th}'>Plant</th>"
        f"<th style='{_th};text-align:center'>Year</th>"
        f"<th style='{_th};text-align:center'>Stage</th>"
        f"<th style='{_th};text-align:center'>GDD required</th>"
        f"<th style='{_th};text-align:center'>GDD reached</th>")
    rows = "".join(
        f"<tr><td style='{_td}'>{plant}</td>"
        f"<td style='{_td};text-align:center'>{year}</td>"
        f"<td style='{_td};text-align:center'>{stage}</td>"
        f"<td style='{_td};text-align:center'>{required:.1f}</td>"
        f"<td style='{_td};text-align:center'>{reached:.1f}</td></tr>"
        for plant, year, stage, required, reached in fallbacks)

    return (
        f"<div style='color:#000;font-size:12px;margin:4px 0'>"
        f"ℹ️  <b>{len(fallbacks)} plant-year(s) used end-of-year fallback "
        f"(GDD threshold not reached)</b>:"
        f"<details><summary style='cursor:pointer'>Show details</summary>"
        f"<table style='margin:6px 0 4px;border-collapse:collapse;font-size:12px'>"
        f"<tr>{header}</tr>{rows}</table></details>"
        f"</div>")

def _step_html(n, title, status="", status_kind=""):
    """Step header. `status` (optional) is shown after the title; status_kind
    is 'ok' (green), 'req' (amber) or '' (grey). The id lets the step
    navigator bar link to the header."""
    col = {"ok": "#5E6B2A", "req": "#8a5a00"}.get(status_kind, "#666")
    st = (f'<span style="font-size:12px;font-weight:400;color:{col};margin-left:10px">'
          f'{status}</span>') if status else ""
    return (f'<a id="frc-step-{n}" style="display:block;height:0;position:relative;top:-70px;'
            f'visibility:hidden"></a>'
            f'<div style="border-left:3px solid #A03232;padding:4px 10px;'
            f'margin:14px 0 6px;font-size:14px;font-weight:500;">'
            f'Step {n}: {title}{st}</div>')


# ---------------------------------------------------------------------------
# Species quality helpers (used by create_voila_app)
# ---------------------------------------------------------------------------

_QUAL_BADGE = {
    "reliable":               "<span style='color:#1a7f37;font-weight:bold'>✅ reliable</span>",
    "assumed_default":        "<span style='color:#856404'>≈ assumed default</span>",
    "low_confidence":         "<span style='color:#9a3412'>⚠ low confidence</span>",
    "unreliable_poor_fit":    "<span style='color:#dc2626;font-weight:bold'>⛔ poor fit - use with caution</span>",
    "unreliable_no_valid_fit": "<span style='color:#dc2626;font-weight:bold'>⛔ no valid fit - use with caution</span>",
}

_QUAL_LEGEND_INNER = (
    "<span style='color:#1a7f37;font-weight:bold'>✅ reliable</span>"
    " - real per-species fit; good fit quality; RMSE- and MAE-based selection agree"
    " &nbsp;|&nbsp;"
    "<span style='color:#856404'>≈ assumed default</span>"
    " - no real fit possible (too few observations); literature base temperature assumed,"
    " GDD threshold computed from available observations at that base"
    " &nbsp;|&nbsp;"
    "<span style='color:#9a3412'>⚠ low confidence</span>"
    " - real fit attempted but with fewer observations or weaker support than reliable tier"
    " &nbsp;|&nbsp;"
    "<span style='color:#dc2626;font-weight:bold'>⛔ poor fit</span>"
    " - fit predicts poorly (negative cross-validated R²); included but use with caution"
    " &nbsp;|&nbsp;"
    "<span style='color:#dc2626;font-weight:bold'>⛔ no valid fit</span>"
    " - cross-validation was attempted but no candidate base temperature passed the"
    " minimum-sample-size safeguard; falls back to the same literature default and"
    " directly-computed threshold as assumed default, but is excluded by every quality"
    " filter tier stricter than 'All species'"
    "<br>"
    "<i>Excluded from simulation:</i> &nbsp;"
    "<b>unreliable_bimodal</b> - GDD distribution is bimodal; single threshold does not"
    " describe this species (onset only) &nbsp;|&nbsp;"
    "<b>unreliable_unstable_selection</b> - RMSE- and MAE-based selection criteria"
    " disagree substantially &nbsp;|&nbsp;"
    "<b>no_data</b> - no usable observations exist for this species"
    "<br>"
    "<b>GDD threshold</b>: accumulated growing degree days to reach flowering onset"
    " (Onset stage) or end (End stage, accumulated <i>from the onset day</i>)"
    " &nbsp;|&nbsp;"
    "<b>T_base</b>: temperature below which no GDD accumulates"
    " &nbsp;|&nbsp;"
    "<b>T_upper</b>: temperature above which growth is suppressed (End stage only)"
    "<br><b>RMSE / MAE</b>: model prediction error in days (lower = better)"
    " &nbsp;|&nbsp; <b>n</b>: number of observations used to fit the model"
)

# Wrapped version used where the legend stands alone with its own visible
# title (e.g. printed inline in the simulation log) - the Accordion-based
# one in the species-selection UI uses _QUAL_LEGEND_BODY instead, since the
# Accordion's own header already carries the title.
_QUAL_LEGEND = (
    "<div style='font-size:12px;background:#F6EFD9;border:1px solid #E3D6B0;"
    "border-radius:6px;padding:8px 12px;margin:4px 0;max-width:780px'>"
    "<b>Phenology model quality legend</b><br>"
    + _QUAL_LEGEND_INNER +
    "</div>"
)

_QUAL_LEGEND_BODY = (
    "<div style='font-size:12px;background:#F6EFD9;border:1px solid #E3D6B0;"
    "border-radius:6px;padding:8px 12px;margin:4px 0;max-width:780px'>"
    + _QUAL_LEGEND_INNER +
    "</div>"
)


def _make_quality_html(selected_plants, df_plants_all, phen_gdd):
    """Return an HTML table of GDD model quality for the selected plant list."""
    if phen_gdd is None or phen_gdd.empty or not selected_plants:
        return ""

    def _f(v, suf=""):
        return f"{v:.1f}{suf}" if pd.notna(v) else "-"
    def _n(v):
        return f"{int(v):,}" if pd.notna(v) and v > 0 else "-"

    rows = []
    for plant in selected_plants:
        match = df_plants_all[df_plants_all["plant"] == plant]
        if match.empty:
            continue
        pno = int(match.iloc[0]["plant_no"])
        if pno not in phen_gdd.index:
            continue
        p = phen_gdd.loc[pno]
        rs = p.get("RELIABILITY_start", "")
        re = p.get("RELIABILITY_end", "")
        rows.append(
            f"<tr>"
            f"<td rowspan='2' style='font-weight:bold;padding:4px 8px;"
            f"border:{_TABLE_BORDER};border-top:2px solid #D9CFAE;vertical-align:middle'>{plant}</td>"
            f"<td style='padding:2px 8px;color:#555;border:{_TABLE_BORDER};border-top:2px solid #D9CFAE'>Onset</td>"
            f"<td style='border:{_TABLE_BORDER};border-top:2px solid #D9CFAE'>{_QUAL_BADGE.get(rs, rs)}</td>"
            f"<td style='border:{_TABLE_BORDER};border-top:2px solid #D9CFAE'>{_f(p.get('RMSE_start_days'), 'd')}</td>"
            f"<td style='border:{_TABLE_BORDER};border-top:2px solid #D9CFAE'>{_f(p.get('MAE_start_days'), 'd')}</td>"
            f"<td style='border:{_TABLE_BORDER};border-top:2px solid #D9CFAE'>{_n(p.get('n_used_start'))}</td>"
            f"<td style='border:{_TABLE_BORDER};border-top:2px solid #D9CFAE'>{_f(p.get('GDD_start'), ' GDD')}</td>"
            f"<td style='border:{_TABLE_BORDER};border-top:2px solid #D9CFAE'>{_f(p.get('Tbase_start'), '°C')}</td>"
            f"<td style='border:{_TABLE_BORDER};border-top:2px solid #D9CFAE'>-</td></tr>"
            f"<tr style='background:#FBF7EA'>"
            f"<td style='padding:2px 8px 5px;color:#555;border:{_TABLE_BORDER}'>End</td>"
            f"<td style='border:{_TABLE_BORDER}'>{_QUAL_BADGE.get(re, re)}</td>"
            f"<td style='border:{_TABLE_BORDER}'>{_f(p.get('RMSE_end_days'), 'd')}</td>"
            f"<td style='border:{_TABLE_BORDER}'>{_f(p.get('MAE_end_days'), 'd')}</td>"
            f"<td style='border:{_TABLE_BORDER}'>{_n(p.get('n_used_end'))}</td>"
            f"<td style='border:{_TABLE_BORDER}'>{_f(p.get('GDD_duration'), ' GDD')}</td>"
            f"<td style='border:{_TABLE_BORDER}'>{_f(p.get('Tbase_duration'), '°C')}</td>"
            f"<td style='border:{_TABLE_BORDER}'>{_f(p.get('Tupper_duration'), '°C')}</td></tr>"
        )

    if not rows:
        return ""

    header = (
        "<div style='font-size:12px;color:#555;margin:4px 0 2px'>"
        "<b>Phenology model quality</b> - shows how well the GDD phenology model"
        " predicts the flowering onset and end dates for each species.</div>"
        f"<table style='font-size:12px;border-collapse:collapse;width:100%;"
        f"max-width:780px;margin-top:2px'>"
        f"<thead><tr style='background:{_TABLE_HEADER_BG};text-align:left'>"
        f"<th style='padding:4px 8px;border:{_TABLE_BORDER}'>Species</th>"
        f"<th style='padding:4px 8px;border:{_TABLE_BORDER}'>Stage</th>"
        f"<th style='padding:4px 8px;border:{_TABLE_BORDER}'>Reliability</th>"
        f"<th style='padding:4px 8px;border:{_TABLE_BORDER}'>RMSE</th>"
        f"<th style='padding:4px 8px;border:{_TABLE_BORDER}'>MAE</th>"
        f"<th style='padding:4px 8px;border:{_TABLE_BORDER}'>n</th>"
        f"<th style='padding:4px 8px;border:{_TABLE_BORDER}'>GDD threshold</th>"
        f"<th style='padding:4px 8px;border:{_TABLE_BORDER}'>T_base</th>"
        f"<th style='padding:4px 8px;border:{_TABLE_BORDER}'>T_upper</th>"
        f"</tr></thead><tbody>"
    )
    return header + "".join(rows) + "</tbody></table>"


def _filtered_species(df_plants_all, phen_gdd, qual_level):
    """Return species list filtered by quality level."""
    if phen_gdd is None or phen_gdd.empty or qual_level == "All species":
        return sorted(df_plants_all["plant"].tolist())
    PASS_RELIABLE   = {"reliable"}
    PASS_LOW_CONF   = {"reliable", "low_confidence"}                        # poor_fit + assumed_default excluded
    PASS_NO_ASSUMED = {"reliable", "low_confidence", "unreliable_poor_fit"}  # assumed_default excluded
    PASS_NOPOOR     = {"reliable", "low_confidence", "assumed_default"}     # poor_fit excluded
    PASS_ALL        = {"reliable", "low_confidence", "assumed_default", "unreliable_poor_fit"}
    threshold = (PASS_RELIABLE   if qual_level == "Reliable only"
                 else PASS_LOW_CONF   if qual_level in ("Poor fit and assumed default excluded",
                                                        "Reliable + low confidence")
                 else PASS_NO_ASSUMED if qual_level == "Assumed default excluded"
                 else PASS_NOPOOR     if qual_level in ("No poor fit", "Poor fit excluded")
                 else PASS_ALL)
    out = []
    for _, row in df_plants_all.iterrows():
        pno = int(row["plant_no"])
        if pno not in phen_gdd.index:
            continue
        p  = phen_gdd.loc[pno]
        rs = p.get("RELIABILITY_start", "")
        re = p.get("RELIABILITY_end", "")
        if rs in threshold and re in threshold:
            out.append(row["plant"])
    return sorted(out)

def _hab_quality_summary_html(hab_codes, hab_list, input_data, holder):
    """
    Per-habitat quality table + per-habitat detail data, one entry per
    habitat.

    Returns
    -------
    (summary_html, detail_items, note_html) : tuple[str, list[dict], str]
        See _landscape_quality_html() - this is a thin pass-through that
        just resolves habitat codes to display names first.
    """
    if holder.phen is None or holder.phen.empty or holder.df_plants_all.empty:
        return "", [], ""

    code_to_name = dict(zip(hab_list["Habitat_code"], hab_list["Habitat_name"]))
    hab_names    = [code_to_name.get(str(c), str(c)) for c in hab_codes]

    return _landscape_quality_html(
        hab_codes, hab_names, input_data, holder)


def _hab_filter_counts(hab_codes, input_data, full_sp, phen_gdd):
    """Species counts per filter category for the given habitat codes."""
    _EMPTY = {"All species": 0, "Poor fit excluded": 0,
              "Assumed default excluded": 0,
              "Poor fit and assumed default excluded": 0,
              "Reliable only": 0}
    if full_sp.empty or not hab_codes:
        return dict(_EMPTY)
    sp_set = set(full_sp["plant"])
    hab_plants = set()
    for code in hab_codes:
        try:
            hf = find_habitat_file(input_data, code)
            hdf = read_habitat_composition(hf, input_data)
            hab_plants.update(p for p in hdf["Plant"] if p in sp_set)
        except Exception:
            pass
    if not hab_plants:
        return dict(_EMPTY)
    hab_sp = full_sp[full_sp["plant"].isin(hab_plants)]
    return {
        "All species":             len(hab_plants),
        "Poor fit excluded":       len(_filtered_species(hab_sp, phen_gdd, "No poor fit")),
        "Assumed default excluded": len(_filtered_species(hab_sp, phen_gdd,
                                                           "Assumed default excluded")),
        "Poor fit and assumed default excluded": len(_filtered_species(
            hab_sp, phen_gdd, "Poor fit and assumed default excluded")),
        "Reliable only":           len(_filtered_species(hab_sp, phen_gdd, "Reliable only")),
    }


def _landscape_quality_html(hab_codes, hab_names, input_data, holder):
    """
    Per-habitat quality summary table + per-habitat detail data, returned
    as separate pieces so callers can interleave other content (e.g. an
    exclusions breakdown) and render the per-habitat details as widgets
    (composition pie chart, not-simulated species, quality table) rather
    than static HTML.

    Returns
    -------
    (summary_html, detail_items, note_html) : tuple[str, list[dict], str]
        summary_html and note_html may be "" if there's nothing to show.
        detail_items is a list of dicts, one per habitat that has data:
            {"code": str, "name": str, "n_sim": int, "cover_map": dict,
             "not_sim_html": str, "n_not_sim": int, "table_html": str}
        - cover_map is {plant_name: average_cover_percent} for ALL
          species listed in that habitat's own CSV (simulated or not),
          for a full composition pie chart.
        - table_html / n_sim cover only species that could be simulated;
          not_sim_html / n_not_sim cover the rest, with reasons.
    """
    full_sp, phen_gdd = holder.df_plants_all, holder.phen
    if phen_gdd is None or phen_gdd.empty or full_sp.empty:
        return "", [], ""

    sp_set = set(full_sp["plant"])
    CATS   = ["reliable", "assumed_default", "low_confidence", "unreliable_poor_fit"]
    rows_html  = []
    detail_items = []
    any_poor   = False

    for code, name in zip(hab_codes, hab_names):
        try:
            hf  = find_habitat_file(input_data, code)
            hdf = read_habitat_composition(hf, input_data)
            total_in_hab = len(hdf["Plant"].dropna())
            plants = [p for p in hdf["Plant"] if p in sp_set]
            not_sim_plants = [p for p in hdf["Plant"] if p not in sp_set]
            full_cover_map = dict(zip(hdf["Plant"], hdf["AverageCover"]))
        except Exception:
            continue

        counts = {c: 0 for c in CATS}
        for plant in plants:
            row = full_sp[full_sp["plant"] == plant]
            if row.empty: continue
            pno = int(row.iloc[0]["plant_no"])
            if pno not in phen_gdd.index: continue
            p  = phen_gdd.loc[pno]
            rs = p.get("RELIABILITY_start", "other")
            re = p.get("RELIABILITY_end",   "other")
            worst = ("unreliable_poor_fit"
                     if rs == "unreliable_poor_fit" or re == "unreliable_poor_fit"
                     else rs if rs in ("low_confidence", "other") else re)
            if worst in CATS:
                counts[worst] += 1
        n_sim = sum(counts.values())
        if n_sim == 0 and total_in_hab == 0:
            continue
        if counts["unreliable_poor_fit"] > 0:
            any_poor = True

        def _cell(v, cat):
            colors = {"reliable": "#1a7f37", "assumed_default": "#856404",
                      "low_confidence": "#9a3412", "unreliable_poor_fit": "#dc2626"}
            return (f"<td style='text-align:center;padding:3px 8px;border:{_TABLE_BORDER};"
                    f"color:{colors[cat]};font-weight:bold'>{v}</td>"
                    if v > 0 else
                    f"<td style='text-align:center;padding:3px 8px;border:{_TABLE_BORDER};"
                    f"color:#ccc'>-</td>")

        rows_html.append(
            f"<tr>"
            f"<td style='padding:3px 8px;border:{_TABLE_BORDER}'>{name}</td>"
            f"<td style='text-align:center;padding:3px 8px;border:{_TABLE_BORDER}'>{total_in_hab}</td>"
            f"<td style='text-align:center;padding:3px 8px;border:{_TABLE_BORDER}'><b>{n_sim}</b></td>"
            + "".join(_cell(counts[c], c) for c in CATS) +
            "</tr>")

        # Per-habitat detail data: quality table for simulated species,
        # reasons for the rest, and the full composition for the pie
        # chart. The caller renders these as widgets (see
        # _make_hab_detail_accordions in io_utils.py).
        sp_table     = _make_quality_html(sorted(plants), full_sp, phen_gdd)
        not_sim_html = _not_simulated_html(not_sim_plants, holder)
        detail_items.append({
            "code": code,
            "name": name,
            "n_sim": n_sim,
            "cover_map": full_cover_map,
            "not_sim_html": not_sim_html,
            "n_not_sim": len(not_sim_plants),
            "table_html": sp_table,
        })

    if not rows_html:
        return "", [], ""

    note_html = ("<div style='font-size:12px;margin:6px 0'><i>Note: ⛔ poor fit "
                "species are included but their phenology predictions may be "
                "inaccurate.</i></div>" if any_poor else "")

    summary_html = (
        "<div style='font-size:12px;max-width:900px;margin:4px 0'>"
        "<table style='border-collapse:collapse;width:100%'>"
        "<thead>"
        "<tr style='background:#EFE0BE;text-align:center'>"
        f"<th rowspan='2' style='text-align:left;padding:4px 8px;border:{_TABLE_BORDER}'>Habitat</th>"
        f"<th rowspan='2' style='padding:4px 8px;border:{_TABLE_BORDER}'>Total species<br>in habitat</th>"
        f"<th rowspan='2' style='padding:4px 8px;border:{_TABLE_BORDER}'>Species<br>in simulation</th>"
        f"<th colspan='4' style='padding:4px 8px;border:{_TABLE_BORDER};border-left:2px solid #D9CFAE'>"
        "Phenology model reliability</th>"
        "</tr>"
        "<tr style='background:#F6EFD9;text-align:center'>"
        f"<th style='padding:3px 8px;border:{_TABLE_BORDER};border-left:2px solid #D9CFAE;"
        f"color:#1a7f37'>✅ reliable</th>"
        f"<th style='padding:3px 8px;border:{_TABLE_BORDER};color:#856404'>≈ assumed default</th>"
        f"<th style='padding:3px 8px;border:{_TABLE_BORDER};color:#9a3412'>⚠ low conf.</th>"
        f"<th style='padding:3px 8px;border:{_TABLE_BORDER};color:#dc2626'>⛔ poor fit</th>"
        "</tr></thead><tbody>"
        + "".join(rows_html) +
        "</tbody></table></div>"
    )

    return summary_html, detail_items, note_html
