### This includes visualizations

import datetime
import re
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

import ipywidgets as widgets
from IPython.display import display, clear_output

# Inline style for the "✅ ..." success message shown in status_label after
# a plot/animation is generated (interactive_landscape_plots).
STATUS_STYLE = "color:#1a7f37;font-weight:600"

# ---------------------------------------------------------------------------
# DOY slider helper
# ---------------------------------------------------------------------------

def _doy_to_date(doy):
    """Convert DOY (1–366) to 'Mon DD' string using a non-leap reference year."""
    try:
        d = datetime.datetime(2020, 1, 1) + datetime.timedelta(int(doy) - 1)
        return d.strftime("%b %d")
    except Exception:
        return ""


def _make_doy_slider(value, description):
    """
    Return (slider, hbox) for a DOY picker showing both DOY number and calendar date.

    Parameters
    ----------
    value : int   Initial DOY (1–366).
    description : str

    Returns
    -------
    slider : widgets.IntSlider   Use .value to read the selected DOY.
    hbox   : widgets.HBox        Add this to your VBox layout.
    """
    slider = widgets.IntSlider(
        value=value, min=1, max=366, step=1,
        description=description,
        continuous_update=False,
        style={"description_width": "90px"},
        layout=widgets.Layout(width="340px"))
    lbl = widgets.Label(
        value=f"DOY {value} - {_doy_to_date(value)}",
        layout=widgets.Layout(min_width="120px"))
    info_icon = widgets.HTML(
        "<span title='Calendar date uses a fixed non-leap-year reference, so day "
        "numbers and dates run one day apart from a leap year’s own calendar "
        "(e.g. DOY 365 = Dec 30, DOY 366 = Dec 31).' "
        "style='cursor:help;color:#888;font-size:13px;'>ⓘ</span>",
        layout=widgets.Layout(width="18px"))

    def _update(change):
        lbl.value = f"DOY {change['new']} - {_doy_to_date(change['new'])}"

    slider.observe(_update, names="value")
    return slider, widgets.HBox([slider, lbl, info_icon])


# ---------------------------------------------------------------------------
# Animation core helpers (landscape raster animation)
# ---------------------------------------------------------------------------

#: Sentinel Hab codes/names meaning "outside the landscape / no data",
#: consistent with the nodata-row convention in prepare_landscape_description().
_NODATA_HAB_SENTINELS = {"-1", "0", "nan", ""}


def _build_production_raster(raster_array, val_to_hab, hab_production):
    """Map a 2-D integer raster to per-habitat production values for one DOY.
    Cells with zero production are left as NaN (transparent) so only genuinely
    flowering areas appear coloured. The landscape extent is shown by the border."""
    prod_map = np.full(raster_array.shape, np.nan, dtype=float)
    for val, hab in val_to_hab.items():
        try:
            prod = hab_production.get(str(hab), 0.0)
            if prod and prod > 0:
                prod_map[raster_array == int(val)] = prod
        except (ValueError, TypeError):
            continue
    return prod_map


def _build_hab_name_grid(raster_array, val_to_hab):
    """
    Per-pixel habitat display name, computed once (doesn't change across
    animation frames). Pixels whose raster value maps to a nodata sentinel
    ("-1", "0", "nan", "" - see prepare_landscape_description()) or to no
    entry at all in val_to_hab get None, meaning "outside the landscape /
    no data", so they can be told apart from a real habitat that simply has
    zero production on a given day.
    """
    grid = np.full(raster_array.shape, None, dtype=object)
    for val, hab in val_to_hab.items():
        if str(hab).strip() in _NODATA_HAB_SENTINELS:
            continue
        try:
            grid[raster_array == int(val)] = str(hab)
        except (ValueError, TypeError):
            continue
    return grid


def _build_hover_text(hab_name_grid, prod_map):
    """
    Per-pixel hover text: 'No data' outside the landscape, '<habitat><br>No
    production' for a real habitat with nothing flowering that day, and
    '<habitat><br>X.XXXX mg/m²' where production is actually happening.
    """
    flat_hab  = pd.Series(hab_name_grid.ravel())
    flat_prod = pd.Series(prod_map.ravel())

    text = pd.Series(np.full(flat_hab.shape, "No data", dtype=object))
    has_hab = flat_hab.notna()
    no_prod = has_hab & flat_prod.isna()
    has_prod = has_hab & flat_prod.notna()

    text[no_prod]  = flat_hab[no_prod] + "<br>No production"
    text[has_prod] = (flat_hab[has_prod] + "<br>"
                       + flat_prod[has_prod].map(lambda v: f"{v:.4f}") + " mg/m²")
    return text.values.reshape(hab_name_grid.shape)


#: Percentile used to cap the colorbar's upper bound (see _clipped_zmax) -
#: 98 means the top 2% of values are compressed into the top colour rather
#: than stretching the whole scale out to whatever the single highest pixel
#: (static view) or single highest day (animation) happens to be.
_COLORSCALE_CLIP_PERCENTILE = 98


def _clipped_zmax(values, percentile=_COLORSCALE_CLIP_PERCENTILE, floor=1e-6):
    """
    Colorbar upper bound for a production heatmap/animation, capped at a
    high percentile of the valid (non-NaN) values rather than their raw
    max.

    One outlier - a single unusually productive pixel in a static map, or
    a single unusually productive day shared across a whole animation's
    common colour scale - would otherwise stretch zmax out so far that
    every other, more typical pixel/day reads as pale/washed-out on the
    same scale. Capping at a high percentile keeps the scale representative
    of the bulk of the data; genuinely higher values are still shown, just
    clamped to the top colour instead of each getting their own shade.

    Returns
    -------
    zmax : float
    is_clipped : bool - True if the true max exceeds the returned zmax
        (i.e. clipping actually changed anything), so callers can decide
        whether to flag it (e.g. an "extend" colorbar arrow, or a note in
        the title) - no point flagging it when nothing was actually capped.
    """
    values = np.asarray(values, dtype=float).ravel()
    values = values[~np.isnan(values)]
    if values.size == 0:
        return floor, False
    true_max = float(values.max())
    zmax = max(float(np.percentile(values, percentile)), floor)
    # Never clip below the true max for tiny samples (e.g. a single-habitat
    # landscape on one day) - a percentile of a handful of points can land
    # right at or above the max anyway, but guard against float rounding
    # putting it a hair under.
    is_clipped = true_max > zmax * 1.0001
    return zmax, is_clipped


def _build_single_day_figure(raster_array, val_to_hab, curves_year,
                              resource_col, doy, colorscale, title):
    """
    Build a static, interactive Plotly heatmap for exactly one DOY - the
    single-frame sibling of _render_animation_frames(). No frames/Play/
    slider, so it's the same size as any other static Plotly plot in this
    file (e.g. plot_daily_production) rather than an animation's - Plotly's
    own toolbar already gives hover-to-inspect and a camera icon to save
    the view as a PNG, so neither needs building here.
    """
    day_slice = curves_year[curves_year["day"] == doy]
    if day_slice.empty:
        available = sorted(curves_year["day"].unique())
        raise ValueError(
            f"No data for DOY {doy}. Available: "
            f"{min(available)}–{max(available)}." if available else
            f"No data for DOY {doy}.")
    hab_prod = dict(zip(day_slice["hab"].astype(str), day_slice[resource_col]))

    ra = raster_array
    MAX_PIX = 300 * 300
    rows, cols = ra.shape
    if rows * cols > MAX_PIX:
        factor = max(1, int(np.sqrt(rows * cols / MAX_PIX)))
        ra = ra[::factor, ::factor]
        rows, cols = ra.shape

    fig_width  = 680
    _plot_w    = fig_width - 10 - 80
    # Same bounded-both-dimensions approach as _render_animation_frames,
    # for the same reason: `max(250, ...)` alone is a floor with no
    # ceiling, so a tall/narrow raster could make this figure far taller
    # than intended. MIN_MAP_H keeps it from going illegibly short for
    # very wide/flat rasters at the other extreme.
    MAX_MAP_H, MIN_MAP_H = 560, 220
    _map_h = min(max(MIN_MAP_H, int(_plot_w * rows / cols)), MAX_MAP_H)
    fig_height = _map_h + 60

    orig_rows, orig_cols = raster_array.shape
    ds_factor   = orig_cols / cols
    tick_step   = max(100, round(max(orig_rows, orig_cols) / 5 / 100) * 100)
    x_tick_orig = list(range(0, orig_cols + 1, tick_step))
    y_tick_orig = list(range(0, orig_rows + 1, tick_step))
    x_tick_ds   = [t / ds_factor for t in x_tick_orig]
    y_tick_ds   = [t / ds_factor for t in y_tick_orig]

    hab_name_grid = _build_hab_name_grid(ra, val_to_hab)
    pm = _build_production_raster(ra, val_to_hab, hab_prod)
    valid = pm[~np.isnan(pm)]
    zmax, is_clipped = _clipped_zmax(valid)
    cbar_title = (f"mg/m²<br><sup>(top {100 - _COLORSCALE_CLIP_PERCENTILE}% clipped)</sup>"
                  if is_clipped else "mg/m²")

    try:
        import plotly.colors as _pc
        cs_raw = _pc.get_colorscale(colorscale)
        cs = [[pos, col] for pos, col in cs_raw]
    except Exception:
        cs = colorscale

    x_range = [-0.5, cols - 0.5]
    y_range = [rows - 0.5, -0.5]

    fig = go.Figure(
        data=[go.Heatmap(
            z=pm, zmin=0, zmax=zmax, colorscale=cs,
            colorbar=dict(title=dict(text=cbar_title, side="right")),
            text=_build_hover_text(hab_name_grid, pm), hoverinfo="text")],
        layout=go.Layout(
            title=dict(text=f"{title}<br>DOY {doy} - {_doy_to_date(doy)}",
                       font=dict(size=13)),
            plot_bgcolor="white", paper_bgcolor="white",
            xaxis=dict(range=x_range, tickvals=x_tick_ds,
                       ticktext=[str(t) for t in x_tick_orig],
                       tickfont=dict(size=10), showgrid=False, zeroline=False),
            yaxis=dict(range=y_range, tickvals=y_tick_ds,
                       ticktext=[str(t) for t in y_tick_orig],
                       tickfont=dict(size=10), showgrid=False, zeroline=False,
                       scaleanchor="x", scaleratio=1, constrain="domain"),
            width=fig_width, height=fig_height,
            margin=dict(l=10, r=80, t=50, b=10),
            shapes=[dict(type="rect", x0=-0.5, x1=cols - 0.5, y0=-0.5, y1=rows - 0.5,
                        xref="x", yref="y", line=dict(color="#888888", width=1),
                        fillcolor="rgba(0,0,0,0)")]))
    return fig


def _render_animation_frames(raster_array, val_to_hab, curves_year, resource_col,
                              start_doy, end_doy, step, colorscale):
    """
    Render one PNG image per DOY in the range - the shared rendering step
    behind both _build_animation_gif() (assembles these into one GIF file)
    and the interactive Play/slider viewer in interactive_landscape_plots()
    (keeps them as separate frames, swapping one Image widget's bytes at a
    time). Doing the actual matplotlib rendering once, here, means both of
    those stay in sync automatically and never duplicate this loop.

    Each frame only gets "DOY N - date" baked in, not the fuller title
    (resource/year/raster size) - see _build_animation_gif for where that
    full title is added back in, and _on_display_anim for how the
    interactive view shows it instead (as an HTML label, not baked into
    the image).

    Requires matplotlib (already a project dependency).

    Returns
    -------
    doys : list[int]
    png_bytes : list[bytes] - one PNG per DOY, same order as doys.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Animation rendering needs matplotlib. Install with: "
            "pip install matplotlib") from exc
    import io as _io

    available_doys = set(curves_year["day"].unique())
    doys = [d for d in range(start_doy, end_doy + 1, step) if d in available_doys]
    if not doys:
        raise ValueError(
            f"No data for DOY range {start_doy}–{end_doy}. "
            f"Available: {min(available_doys)}–{max(available_doys)}.")

    ra = raster_array
    MAX_PIX = 300 * 300
    rows, cols = ra.shape
    if rows * cols > MAX_PIX:
        factor = max(1, int(np.sqrt(rows * cols / MAX_PIX)))
        ra = ra[::factor, ::factor]
        rows, cols = ra.shape

    all_maps = []
    for doy in doys:
        day_slice = curves_year[curves_year["day"] == doy]
        hab_prod  = dict(zip(day_slice["hab"].astype(str), day_slice[resource_col]))
        all_maps.append(_build_production_raster(ra, val_to_hab, hab_prod))

    # Flatten every frame's valid (non-NaN) pixels together: zmax is one
    # shared scale across the whole animation (frames must stay comparable
    # to each other), so the percentile needs to see the full distribution
    # across all days at once, not just one frame at a time.
    all_valid = np.concatenate([m[~np.isnan(m)] for m in all_maps
                                 if not np.all(np.isnan(m))]) if all_maps else np.array([])
    zmax, is_clipped = _clipped_zmax(all_valid)

    cmap_name = {"YlOrRd": "YlOrRd", "Viridis": "viridis", "Plasma": "plasma",
                 "RdYlGn": "RdYlGn", "Blues": "Blues"}.get(colorscale, colorscale)
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(color="white")   # nodata / no-production cells, same as the Plotly view

    # Bounded on BOTH dimensions, not just floored on height: the previous
    # version only had `max(3.0, fig_w * rows / cols)`, a floor with no
    # ceiling, so a tall/narrow raster (rows >> cols) could balloon fig_h
    # well past a sensible on-screen size with nothing to stop it. This is
    # a standard "scale to fit inside a box, preserving aspect ratio"
    # calculation: try fitting to the width cap first, and if that leaves
    # the height still over ITS cap, refit to the height cap instead. That
    # guarantees both fig_w <= MAX_FIG_W and fig_h <= MAX_FIG_H always,
    # for any raster aspect ratio, with no distortion (a genuinely
    # extreme, unusual aspect ratio just ends up thin rather than
    # violating one of the two caps - there's no way to keep it looking
    # "normal" AND bounded AND undistorted all at once for a shape that
    # extreme, and a thin-but-correct image is the better trade-off of
    # the three).
    MAX_FIG_W, MAX_FIG_H = 5.0, 4.5
    fig_w, fig_h = MAX_FIG_W, MAX_FIG_W * rows / cols
    if fig_h > MAX_FIG_H:
        fig_h = MAX_FIG_H
        fig_w = fig_h * cols / rows
    fig_h = fig_h + 0.6   # extra room for the title

    png_bytes = []
    for pm, doy in zip(all_maps, doys):
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=110)
        im = ax.imshow(pm, cmap=cmap, vmin=0, vmax=zmax)
        # Only DOY/date baked in here, not the full title (resource, year,
        # raster/cell size) - that combined text is long enough that it
        # started clipping against the figure's edges once the frame size
        # was capped down (see the sizing fix above). The full title still
        # reaches the GIF file (composited on separately in
        # _build_animation_gif, where there's room to add it without
        # shrinking the map itself); the interactive view shows it as a
        # normal HTML label instead (see _on_display_anim), which can't
        # clip since it's not baked into a fixed-size image.
        ax.set_title(f"DOY {doy} - {_doy_to_date(doy)}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03,
                            extend="max" if is_clipped else "neither")
        cbar.set_label("mg/m²", fontsize=8)
        cbar.ax.tick_params(labelsize=7)
        fig.tight_layout()

        buf = _io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        png_bytes.append(buf.getvalue())

    return doys, png_bytes


def _sanitize_filename_part(label):
    """Collapse a user-typed label into safe filename characters only."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", label.strip())
    return cleaned.strip("_")


def _unique_save_path(output_dir, stem, ext, label=None):
    """
    Build a save path that never overwrites an existing file. Same naming
    rule as io_utils._unique_output_path (CSV/log buttons), so every file of
    a run - CSVs, log, plots and animation - is named the same way:
    `<stem>_<label>.<ext>` with the Step 5 "Save as" label, or
    `<stem>_<timestamp>.<ext>` when no label is given. If the resulting name
    is already taken, a numeric suffix (_2, _3, ...) is appended.
    """
    import os
    full_stem = stem
    safe_label = _sanitize_filename_part(label) if label else ""
    if safe_label:
        full_stem += f"_{safe_label}"
    else:
        full_stem += f"_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    path = os.path.join(str(output_dir), f"{full_stem}.{ext}")
    n = 2
    while os.path.exists(path):
        path = os.path.join(str(output_dir), f"{full_stem}_{n}.{ext}")
        n += 1
    return path


def _unique_animation_path(output_dir, resource, year, label=None):
    """Save path for an animation GIF: `animation_<resource>_<year>` plus the
    label or a timestamp (see _unique_save_path)."""
    return _unique_save_path(
        output_dir, f"animation_{resource.lower()}_{year}", "gif", label)


def _plot_stem(*parts, max_len=90):
    """File-name stem for a saved plot: the non-empty parts joined with '_',
    reduced to safe characters and shortened."""
    text = "_".join(str(p) for p in parts if p not in (None, ""))
    return _sanitize_filename_part(text)[:max_len].strip("_") or "plot"


_SAVE_PLOT_HINT = (
    "<div style='font-size:12px;color:#555;margin:6px 0 2px;max-width:860px'>"
    "\U0001f4a1 To save a plot as an <b>image (PNG)</b>, hover over it and click the "
    "<b>camera icon</b> in the plot's toolbar (top-right); the image goes to your "
    "browser's download folder. The button below saves the interactive plot as an "
    "<b>HTML file</b> in <code>Data/Output_data</code>; the \u201cSave as\u201d label "
    "from Step 5 is added to the file name (a timestamp if the label is empty)."
    "</div>")


class _PlotSaver:
    """
    'Save this plot (HTML)' button shown above the plots of one interactive
    plot panel. The panel registers every figure it displays with add(); the
    button saves exactly those figures (one file each) to output_dir, named
    like the run's other files (Step 5 label or timestamp). Without an
    output_dir nothing is shown.
    """
    def __init__(self, output_dir, label_getter=None):
        self.output_dir = output_dir
        self.label_getter = label_getter
        self.items = []
        self.btn = widgets.Button(
            description="\U0001f4be Save this plot (HTML)",
            layout=widgets.Layout(width="auto"),
            tooltip="Save the plot shown below as an interactive HTML file "
                    "in the output folder")
        self.msg = widgets.HTML("")
        self.box = widgets.VBox(
            [widgets.HTML(_SAVE_PLOT_HINT), self.btn, self.msg],
            layout=widgets.Layout(display="none"))
        self.btn.on_click(self._save)

    def reset(self):
        self.items = []
        self.msg.value = ""
        self.box.layout.display = "none"

    def add(self, fig, stem):
        if self.output_dir is not None:
            self.items.append((fig, stem))

    def show(self):
        n = len(self.items)
        if n == 0:
            self.box.layout.display = "none"
            return
        self.btn.description = ("\U0001f4be Save this plot (HTML)" if n == 1
                                else f"\U0001f4be Save these {n} plots (HTML)")
        self.box.layout.display = None

    def _save(self, _):
        import html as _html
        label = (self.label_getter() if self.label_getter else "") or ""
        lines = []
        for fig, stem in self.items:
            try:
                path = _unique_save_path(self.output_dir, f"plot_{stem}", "html",
                                         label.strip())
                fig.write_html(path)
                lines.append(f"\u2705 Saved: {_html.escape(path)}")
            except Exception as exc:
                lines.append(f"\u274c Save failed: {_html.escape(str(exc))}")
        self.msg.value = ("<div style='font-size:12px;margin:2px 0'>"
                          + "<br>".join(lines) + "</div>")


def _build_animation_gif(png_bytes, title=None, duration_ms=350):
    """
    Assemble pre-rendered PNG frames (from _render_animation_frames) into
    one in-memory animated GIF (bytes) - a portable file for slide decks,
    email, etc., as opposed to the interactive Play/slider widget.

    Parameters
    ----------
    title : str, optional
        If given, prepended above each frame as its own text band (e.g.
        "Pollen production - 2020 - mg/m²/day | Raster: 1000x1000 px |
        Cell: 1x1 m") - unlike the interactive view, a GIF is a standalone
        file with no accompanying page to put this text on, so it's
        composited directly onto the image here instead, on a band added
        above the map rather than overlaid on top of it, so it can't
        overlap or clip the map itself regardless of how long the text is.

    Requires Pillow, which ships with matplotlib in virtually every
    scientific Python install.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise ImportError(
            "GIF export needs Pillow. Install with: pip install pillow") from exc
    import io as _io

    frames = [Image.open(_io.BytesIO(b)).convert("RGB") for b in png_bytes]

    if title:
        w, h = frames[0].size
        try:
            import matplotlib.font_manager as fm
            font_path = fm.findfont(fm.FontProperties(family="DejaVu Sans"))
        except Exception:
            font_path = None

        _measure = ImageDraw.Draw(frames[0])

        def _fits_one_line(size):
            f = ImageFont.truetype(font_path, size) if font_path else ImageFont.load_default()
            return _measure.textlength(title, font=f) <= w - 16, f

        # Shrink to fit on one line first, down to a legible floor, rather
        # than wrapping at a fixed font size - wrapping a title this long
        # (resource + year + raster/cell size) tends to leave an awkward
        # orphan fragment on its own line (e.g. just "m" left over from
        # "Cell: 1x1 m"). A slightly smaller single line reads better than
        # that in every case actually hit in practice; only fall back to
        # wrapping if even the floor size still doesn't fit on one line.
        font_size, font, fits = 13, None, False
        for candidate in range(13, 8, -1):
            fits, font = _fits_one_line(candidate)
            font_size = candidate
            if fits:
                break

        if fits:
            lines = [title]
        else:
            words, lines, cur = title.split(), [], ""
            for word in words:
                trial = f"{cur} {word}".strip()
                if _measure.textlength(trial, font=font) <= w - 16:
                    cur = trial
                else:
                    if cur:
                        lines.append(cur)
                    cur = word
            if cur:
                lines.append(cur)

        line_h   = font_size + 6
        band_h   = line_h * len(lines) + 10
        titled   = []
        for fr in frames:
            new_fr = Image.new("RGB", (w, h + band_h), "white")
            new_fr.paste(fr, (0, band_h))
            draw = ImageDraw.Draw(new_fr)
            y = 6
            for line in lines:
                tw = draw.textlength(line, font=font)
                draw.text(((w - tw) / 2, y), line, fill="black", font=font)
                y += line_h
            titled.append(new_fr)
        frames = titled

    out_buf = _io.BytesIO()
    frames[0].save(
        out_buf, format="GIF", save_all=True,
        append_images=frames[1:], duration=duration_ms, loop=0)
    out_buf.seek(0)
    return out_buf.getvalue()


def extract_flowering_doy(combo_df, threshold=0.0):
    """
    Extract Fstart_DOY and Fend_DOY from daily production curves.

    Parameters
    ----------
    combo_df : pd.DataFrame
        ComboP_years with columns: plant, year, 1..366.
    threshold : float
        Days with production above this value are considered flowering.

    Returns
    -------
    pd.DataFrame  columns: plant, year, Fstart_DOY, Fend_DOY
    """
    day_cols = sorted([c for c in combo_df.columns if isinstance(c, int)])
    if not day_cols:
        raise ValueError("No daily columns (1–366) found in dataframe.")

    records = []
    for _, row in combo_df.iterrows():
        daily = row[day_cols].values
        active = [d for d, v in zip(day_cols, daily) if v > threshold]
        if active:
            records.append({
                'plant': row['plant'],
                'year':  int(row['year']),
                'Fstart_DOY': int(min(active)),
                'Fend_DOY':   int(max(active)),
            })
    return pd.DataFrame(records)


def plot_doy_shifts(combo_p_df, doy_type='start', min_years=5, plants=None):
    """
    Scatter plot of per-species flowering DOY across years with OLS lines.

    Parameters
    ----------
    combo_p_df : pd.DataFrame
        ComboP_years - pollen curves are used to detect flowering presence.
    doy_type : str  'start' or 'end'
    min_years : int  Minimum distinct years required.
    plants : list[str], optional
        Restrict the plot to these species. Default (None) plots every
        species present in combo_p_df.

    Returns
    -------
    fig : go.Figure or None
    error_msg : str or None
    stats_df : pd.DataFrame or None
    """
    from scipy import stats as _stats

    n_years = combo_p_df['year'].nunique()
    if n_years < min_years:
        return None, (
            f"Not enough years for DOY shift analysis - "
            f"minimum {min_years} required, "
            f"but only {n_years} year(s) were simulated."
        ), None

    doy_df = extract_flowering_doy(combo_p_df)
    if doy_df.empty:
        return None, "No flowering data found in production curves.", None

    if plants is not None:
        plants_set = set(plants)
        doy_df = doy_df[doy_df['plant'].isin(plants_set)]
        if doy_df.empty:
            return None, "No flowering data found for the selected species.", None

    doy_col   = 'Fstart_DOY' if doy_type == 'start' else 'Fend_DOY'
    title     = ('Shifts in flowering start (DOY) across years'
                 if doy_type == 'start'
                 else 'Shifts in flowering end (DOY) across years')
    yax_label = ('Flowering start (DOY)' if doy_type == 'start'
                 else 'Flowering end (DOY)')

    # Tidepool categorical palette
    palette = ['#2a78d6','#1baf7a','#eda100','#4a3aa7','#e34948',
               '#e87ba4','#eb6834','#008300','#534AB7','#d85a30']

    fig      = go.Figure()
    stat_rows = []
    plants   = sorted(doy_df['plant'].unique())

    for i, plant in enumerate(plants):
        grp = doy_df[doy_df['plant'] == plant].sort_values('year')
        if grp.empty:
            continue
        col = palette[i % len(palette)]

        fig.add_trace(go.Scatter(
            x=grp['year'].tolist(),
            y=grp[doy_col].tolist(),
            mode='markers',
            name=plant,
            marker=dict(color=col, size=7, opacity=0.85),
            hovertemplate=(f'<b>{plant}</b><br>'
                           f'Year: %{{x}}<br>{yax_label}: %{{y}}<extra></extra>'),
        ))

        if len(grp) >= 2:
            slope, intercept, r, p, _ = _stats.linregress(
                grp['year'], grp[doy_col])
            x0, x1 = int(grp['year'].min()), int(grp['year'].max())
            fig.add_trace(go.Scatter(
                x=[x0, x1],
                y=[slope * x0 + intercept, slope * x1 + intercept],
                mode='lines',
                line=dict(color=col, width=1.5, dash='dash'),
                showlegend=False,
                hoverinfo='skip',
            ))
            stat_rows.append({
                'Species':        plant,
                'Slope (DOY/yr)': f'{slope:+.2f}',
                'R²':             f'{r**2:.3f}',
                'p-value':        '< 0.001' if p < 0.001 else f'{p:.3f}',
                'n (years)':      len(grp),
            })

    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        xaxis=dict(title='Year', tickformat='d'),
        yaxis=dict(title=yax_label),
        height=480,
        margin=dict(l=60, r=20, t=60, b=50),
        legend=dict(font=dict(size=10)),
        hovermode='closest',
    )

    stats_df = pd.DataFrame(stat_rows) if stat_rows else None
    return fig, None, stats_df


def get_resource_df(resource, analysis_level,
                    ComboP_years=None, ComboN_years=None, ComboS_years=None,
                    ComboHabP_years=None, ComboHabN_years=None, ComboHabS_years=None,
                    LandP_years=None, LandN_years=None, LandS_years=None):
    """
    Return the appropriate dataframe based on resource type and organizational level.
    Levels: 'Species', 'Habitat', 'Landscape'
    """
    resource = resource.lower()

    if analysis_level == "Species":
        if resource == "pollen":
            return ComboP_years
        elif resource == "nectar":
            return ComboN_years
        elif resource == "sugar":
            return ComboS_years
    elif analysis_level == "Habitat":
        if resource == "pollen":
            return ComboHabP_years
        elif resource == "nectar":
            return ComboHabN_years
        elif resource == "sugar":
            return ComboHabS_years
    elif analysis_level == "Landscape":
        if resource == "pollen":
            return LandP_years
        elif resource == "nectar":
            return LandN_years
        elif resource == "sugar":
            return LandS_years
    else:
        raise ValueError(f"Unknown level: {analysis_level}")

    raise ValueError(f"Unknown resource type: {resource}")

def update_widgets_visibility(plot_type, start_day_widget, end_day_widget, level_widget,
                              full_level_options=None, restricted_levels=None):
    """
    Hide/show widgets depending on plot type, and restrict level_widget's
    selectable options to those actually valid for the chosen plot type.

    Some plot types (e.g. "Daily shares", "Pie contributions") don't support
    every grouping level -- e.g. level='landscape' or level='habitat' raises
    a ValueError in the underlying plot function for those. Rather than let
    the user pick an invalid combination and hit that error, we remove the
    disallowed option(s) from the dropdown itself whenever such a plot type
    is selected, resetting the value to a valid option if needed.

    Parameters
    ----------
    full_level_options : list[str] or None
        The complete set of levels this widget can offer (e.g.
        ["landscape", "habitat", "plant", "genus", "family"]). If None,
        no option filtering is performed (back-compatible no-op).
    restricted_levels : dict[str, set[str]] or None
        Maps plot_type -> set of level values that are NOT valid for that
        plot type. Plot types absent from the dict allow all levels.
    """
    if plot_type in ["Daily production", "Daily shares"]:
        start_day_widget.layout.display = 'none'
        end_day_widget.layout.display = 'none'
        level_widget.layout.display = 'flex'
    elif plot_type == "Comparison between habitats":
        start_day_widget.layout.display = 'flex'
        end_day_widget.layout.display = 'flex'
        level_widget.layout.display = 'none'
    else:
        start_day_widget.layout.display = 'flex'
        end_day_widget.layout.display = 'flex'
        level_widget.layout.display = 'flex'

    if full_level_options is not None:
        disallowed = (restricted_levels or {}).get(plot_type, set())
        new_options = [lv for lv in full_level_options if lv not in disallowed]
        if list(level_widget.options) != new_options:
            cur = level_widget.value
            level_widget.options = new_options
            level_widget.value = cur if cur in new_options else new_options[0]


def _fit_select_box(widget, options, max_rows=5):
    """Size a SelectMultiple to its content: one row per option up to
    *max_rows* (a vertical scrollbar beyond that), and wide enough for the
    longest name so that no label is cut off.

    The width allows for the description label ("Habitats:", "Plants:") and
    a vertical scrollbar, and horizontal scrolling is always switched off
    (CSS class frc-fitsel, see _THEME_CSS in io_utils): a horizontal scrollbar
    can hide a row, and for a single long name it covered the name completely.
    The box is capped at the width of its container (max-width: 100%); a name
    longer than that wraps onto a second line inside its row (CSS white-space),
    so the whole name stays readable."""
    opts = [str(o) for o in options]
    n = max(len(opts), 1)
    longest = max((len(o) for o in opts), default=10)
    max_ch = 120
    width_ch = min(longest + 4, max_ch)
    # description label (~90 px) + vertical scrollbar and padding (~30 px)
    widget.layout.width = f"calc({width_ch}ch + 120px)"
    widget.layout.max_width = "100%"
    widget.layout.min_width = "200px"
    # at least 2 rows: a multi-select box of 1 row can render as a dropdown
    rows = max(min(n, max_rows), 2)
    # a name that is wrapped needs a second line
    if longest + 4 > max_ch:
        rows += 1
    widget.add_class("frc-fitsel")
    widget.rows = rows

def update_resource_options_habitat(resource, ComboHabP_years, ComboHabN_years, ComboHabS_years, year_widget, habitat_widget):
    """Update year and habitat widgets for selected resource type (habitat-level)."""
    df = get_resource_df(resource, analysis_level = "Habitat", ComboHabP_years=ComboHabP_years, ComboHabN_years=ComboHabN_years, ComboHabS_years=ComboHabS_years)
    
    # Update years
    years = sorted(df["year"].unique())
    year_widget.options = years
    year_widget.value = years[0]

    # Update habitats
    habitat_options = sorted(df["hab"].unique())
    habitat_widget.options = habitat_options
    habitat_widget.value = [habitat_options[0]]
    _fit_select_box(habitat_widget, habitat_options)  # fits content, scrolls beyond 5

    return df


def update_resource_options_landscape(resource, LandP_years, LandN_years, LandS_years, year_widget):
    """Update year widget based on selected resource dataframe (landscape-level)."""
    df = get_resource_df(
        resource,
        analysis_level="Landscape",
        LandP_years=LandP_years,
        LandN_years=LandN_years,
        LandS_years=LandS_years
    )
    
    years = sorted(df["year"].unique())
    year_widget.options = years
    year_widget.value = years[0]
    
    return df 

### Plant (species) - level

def plot_daily_production_plant(df, plant, year, resource_type="resource"):
    """
    Plot daily floral resource production for a single plant and year.
    Dashed lines indicate first and last day of production.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: 'plant', 'year', and daily DOY columns (1–366).
    plant : str
        Plant/species name to plot.
    year : int
        Year to visualize.
    resource_type : str
        'pollen', 'nectar', 'sugar' or generic label for axis and hover.

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Interactive Plotly figure.
    """

    # --- Identify daily columns
    day_cols = sorted([c for c in df.columns if isinstance(c, int)])
    if not day_cols:
        raise ValueError("No daily columns (1–366) found in dataframe.")

    # --- Filter plant and year
    df_plant = df[(df["plant"] == plant) & (df["year"] == year)]
    if df_plant.empty:
        raise ValueError(f"No data for plant '{plant}' in year {year}.")

    # --- Daily values
    plant_series = df_plant[day_cols].sum(axis=0).reindex(day_cols).fillna(0.0)
    plant_values = plant_series.values

    # --- Create figure
    fig = go.Figure()

    hover_text = [
        f"Plant: {plant}<br>DOY: {int(d)}<br>{resource_type.capitalize()}: {v:.2f} mg/m²"
        for d, v in zip(day_cols, plant_values)
    ]

    fig.add_trace(go.Scatter(
        x=day_cols,
        y=plant_values,
        mode="lines",
        line_shape="hv",
        name=plant,
        hoverinfo="text",
        hovertext=hover_text,
        line=dict(color="steelblue", width=3)
    ))

    # --- Layout
    total_production = float(plant_series.sum())
    fig.update_layout(
        title=f"Daily {resource_type} production for {plant} ({year})",
        xaxis_title="Day of Year (DOY)",
        yaxis_title=f"{resource_type.capitalize()} production (mg/m²)",
        legend_title="Plant",
        template="plotly_white",
        height=550,
        annotations=[
            dict(
                x=0.5, y=1.08, xref="paper", yref="paper",
                text=f"Total {resource_type} production: {total_production:.2f} mg/m²",
                showarrow=False,
                font=dict(size=14, color="black")
            )
        ]
    )

    return fig

# Plant-level visualization ui

def interactive_plant_plots(ComboP_years, ComboN_years, ComboS_years,
                             production_warnings=None,
                             output_dir=None, label_getter=None):
    """
    Interactive widget for plant-level daily production and DOY shift plots.

    production_warnings : dict[str, str], optional
        Plant name -> warning message, for species where one or more of
        pollen/nectar/sugar was never measured (masked to 0.0 rather than a
        confirmed zero) but the species could still be modelled with its
        other, known resources. Shown next to that plant's plot so the
        caveat is visible here too, not just in the simulation log.
    """
    production_warnings = production_warnings or {}

    MIN_YEARS_DOY = 5

    # --- Widgets
    plot_type_widget = widgets.Dropdown(
        options=[
            "Daily production",
            "Flowering start trend",
            "Flowering end trend",
        ],
        value="Daily production",
        description="Plot type:"
    )

    resource_widget = widgets.Dropdown(
        options=["pollen", "nectar", "sugar"],
        value="pollen",
        description="Resource:"
    )

    year_widget  = widgets.Dropdown(description="Year:")
    plant_widget = widgets.SelectMultiple(description="Plants:", rows=10)
    output       = widgets.Output()
    status_label = widgets.HTML("")

    # --- Helper: populate year / plant dropdowns
    def update_options(resource):
        df = get_resource_df(resource, analysis_level="Species",
                             ComboP_years=ComboP_years,
                             ComboN_years=ComboN_years,
                             ComboS_years=ComboS_years)
        years = sorted(df["year"].unique())
        year_widget.options = years
        year_widget.value   = years[0]
        plants = sorted(df["plant"].unique())
        plant_widget.options = plants
        plant_widget.value   = [plants[0]]
        _fit_select_box(plant_widget, plants)  # fits content, scrolls beyond 5

    update_options(resource_widget.value)

    # --- Helper: show/hide widgets based on plot type
    _view_state = {"was_trend": False}

    def update_visibility(plot_type):
        is_trend = plot_type in ("Flowering start trend", "Flowering end trend")
        for w in (resource_widget, year_widget):
            w.layout.display = "none" if is_trend else None
        if is_trend and not _view_state["was_trend"]:
            # Entering trend view (from Daily production) - default to every
            # species, matching how trend plots behaved before per-species
            # selection was added here. The user can still narrow down via
            # Ctrl/Cmd-click afterward; switching between the start/end
            # trend views keeps whatever selection they already made.
            plant_widget.value = tuple(plant_widget.options)
        _view_state["was_trend"] = is_trend

    # --- Save-plot button (HTML) shown above the plots
    saver = _PlotSaver(output_dir, label_getter)

    def _show_fig(fig, name=None):
        display(fig)
        saver.add(fig, _plot_stem(
            "species", plot_type_widget.value, resource_widget.value, name,
            None if "trend" in plot_type_widget.value else year_widget.value))

    # --- Observers
    def _clear_stale_display(change=None):
        # Any settings widget changing means the currently-shown plot no
        # longer matches what's selected, so it should disappear
        # immediately rather than linger until Generate is clicked again -
        # matching the same fix already applied at landscape level.
        with output:
            clear_output()
        status_label.value = ""
        saver.reset()

    resource_widget.observe(
        lambda change: update_options(change["new"])
        if change["name"] == "value" and change["new"] != change["old"] else None,
        names="value"
    )

    plot_type_widget.observe(
        lambda change: update_visibility(change["new"])
        if change["name"] == "value" else None,
        names="value"
    )

    for _w in (resource_widget, year_widget, plant_widget, plot_type_widget):
        _w.observe(_clear_stale_display, names="value")

    # --- Plot button
    def generate_plot(b):
        plot_button.disabled = True
        plot_button.description = "⏳ Generating..."
        saver.reset()
        with output:
            clear_output()
        status_label.value = ""
        try:
            plot_type = plot_type_widget.value
            with output:
                clear_output()
                if plot_type in ("Flowering start trend", "Flowering end trend"):
                    if not plant_widget.value:
                        print("⚠️  Select at least one species (Ctrl/Cmd-click to choose "
                              "several) to show its flowering trend.")
                    else:
                        doy_type = "start" if "start" in plot_type else "end"
                        fig, err, stats_df = plot_doy_shifts(
                            ComboP_years, doy_type=doy_type,
                            min_years=MIN_YEARS_DOY,
                            plants=list(plant_widget.value))
                        if err:
                            print(f"⚠️  {err}")
                        else:
                            _show_fig(fig)
                            if stats_df is not None:
                                print("\nPer-species OLS regression results:")
                                display(stats_df.style
                                        .set_properties(**{"text-align": "left"})
                                        .hide(axis="index"))
                            status_label.value = (
                                f"<span style='{STATUS_STYLE}'>✅ "
                                f"{plot_type_widget.value}</span>")
                else:  # Daily production
                    df = get_resource_df(resource_widget.value,
                                         analysis_level="Species",
                                         ComboP_years=ComboP_years,
                                         ComboN_years=ComboN_years,
                                         ComboS_years=ComboS_years)
                    for plant in plant_widget.value:
                        warning = production_warnings.get(plant)
                        if warning:
                            display(widgets.HTML(
                                "<div style='background:#fff3cd;border:1px solid #ffc107;"
                                "border-radius:6px;padding:4px 10px;margin:2px 0 6px;"
                                f"font-size:12px;max-width:860px'>⚠️ {warning}</div>"))
                        fig = plot_daily_production_plant(
                            df, plant=plant,
                            year=year_widget.value,
                            resource_type=resource_widget.value)
                        _show_fig(fig, plant)
                    status_label.value = (
                        f"<span style='{STATUS_STYLE}'>✅ "
                        f"{plot_type_widget.value} - {resource_widget.value}</span>")
        except Exception as e:
            with output:
                clear_output()
                print("Error:", e)
            status_label.value = ""
        finally:
            saver.show()
            plot_button.disabled = False
            plot_button.description = "Generate plot"


    # --- Layout (mirrors habitat widget order)
    plot_button = widgets.Button(description="Generate plot", button_style="primary")
    plot_button.on_click(generate_plot)

    ui = widgets.VBox([
        plot_type_widget,
        resource_widget,
        year_widget,
        plant_widget,
        plot_button,
        status_label,
        saver.box,
        output
    ])

    display(ui)



### Habitat (flora) - level

def plot_daily_production_habitat(df, habitat, year,
                                      resource_type="resource",
                                      level="habitat"):
    """
    Plot daily floral resource production for a single habitat and year.
    Dashed lines indicate first and last day of production based on the aggregated habitat curve (grey background).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: 'hab', 'year', 'plant'/'species', 'Genus', 'Family',
        plus daily DOY columns (1–366).
    habitat : str
        Habitat code or name to plot.
    year : int
        Year to visualize.
    resource_type : str
        'pollen', 'nectar', 'sugar' or generic label for axis and hover.
    level : str
        Grouping level: 'habitat', 'plant', 'Genus', 'Family'.

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Interactive Plotly figure.
    """

    # --- Identify daily columns (1..366)
    day_cols = sorted([c for c in df.columns if isinstance(c, int)])
    if not day_cols:
        raise ValueError("No daily columns (1–366) found in dataframe.")

    # --- Validate grouping level
    valid_levels = ["habitat", "plant", "genus", "family"]
    if level not in valid_levels:
        raise ValueError(f"Invalid level '{level}'. Must be one of {valid_levels}.")

    # --- Map 'plant' to actual column
    if level == "plant":
        if "plant" in df.columns:
            group_col = "plant"
        elif "species" in df.columns:
            group_col = "species"
        else:
            raise ValueError("Level 'plant' requested but neither 'plant' nor 'species' column present.")
    elif level == "habitat":
        group_col = None
    else:
        if level not in df.columns:
            raise ValueError(f"Level '{level}' requested but column '{level}' not found.")
        group_col = level

    # --- Filter for habitat and year
    df_h = df[(df["hab"] == habitat) & (df["year"] == year)].copy()
    if df_h.empty:
        raise ValueError(f"No data for habitat '{habitat}' in year {year}.")

    # --- Compute grey background (aggregated habitat curve)
    habitat_total_series = df_h[day_cols].sum(axis=0).reindex(day_cols).fillna(0.0)
    aggregated_values = habitat_total_series.values

    # --- Compute first and last day from grey background
    # Threshold: consider production >0.002 mg/m² as "present"
    presence = habitat_total_series > 0.002
    nonzero_days = presence[presence].index
    if not nonzero_days.empty:
        first_day = int(nonzero_days[0])
        last_day = int(nonzero_days[-1]+1)
    else:
        first_day = last_day = None
    year_total = float(habitat_total_series.sum())
    days = np.array(day_cols)

    # --- Initialize figure
    fig = go.Figure()

    # --- CASE 1: habitat-level plot
    if level == "habitat":
        hover_text = [
            f"Habitat: {habitat}<br>DOY: {int(d)}<br>{resource_type.capitalize()}: {v:.2f} mg/m²"
            for d, v in zip(days, aggregated_values)
        ]
        fig.add_trace(go.Scatter(
            x=days, y=aggregated_values,
            fill="tozeroy",
            fillcolor="lightgrey",
            line=dict(color="steelblue", width=3),
            line_shape="hv",
            name=f"{habitat} total",
            hoverinfo="text",
            hovertext=hover_text
        ))
        title = f"{habitat}: total seasonal {resource_type} production ({year})"

    # --- CASE 2: taxonomic levels (plant, Genus, Family)
    else:
        # grey background
        fig.add_trace(go.Scatter(
            x=days, y=aggregated_values,
            fill="tozeroy",
            fillcolor="lightgrey",
            line=dict(color="lightgrey"),
            line_shape="hv",
            name="Habitat total",
            hoverinfo="skip"
        ))

        # overlay curves by group
        grouped = df_h.groupby(group_col)[day_cols].sum()
        for group_name, row in grouped.iterrows():
            y_vals = row[day_cols].values
            hover_text = [
                f"Habitat: {habitat}<br>{level}: {group_name}<br>DOY: {int(d)}<br>{resource_type.capitalize()}: {v:.2f} mg/m²"
                for d, v in zip(days, y_vals)
            ]
            fig.add_trace(go.Scatter(
                x=days, y=y_vals,
                mode="lines",
                line_shape="hv",
                name=str(group_name),
                hoverinfo="text",
                hovertext=hover_text
            ))

        title = f"{habitat}: seasonal {resource_type} production by {level.lower()} ({year})"

    # --- Vertical dashed lines from grey background
    y_max = max(aggregated_values.max(), 1.0) * 1.1
    for d in [first_day, last_day]:
        if d is not None:
            fig.add_trace(go.Scatter(
                x=[d, d],
                y=[0, y_max],
                mode="lines",
                line=dict(dash="dash", color="darkgrey", width=2),
                showlegend=False
            ))

    # --- Layout
    fig.update_layout(
        title=title,
        xaxis_title="Day of Year (DOY)",
        yaxis_title=f"{resource_type.capitalize()} production (mg/m²)",
        legend_title=level,
        template="plotly_white",
        height=550,
        annotations=[
            dict(
                x=0.5, y=1.08, xref="paper", yref="paper",
                text=f"Total {resource_type} production: {year_total:.2f} mg/m²",
                showarrow=False,
                font=dict(size=14, color="black")
            )
        ]
    )

    return fig


def plot_daily_shares_habitat(df, habitat, year, level="plant", resource_type="Resource"):
    """
    Stacked area plot of daily shares per plant/genus/family within a single habitat.
    """
    if level.lower() == "habitat":
        raise ValueError("level='habitat' is not allowed for pie chart within a single habitat. Use plant/genus/family.")
    if level not in df.columns:
        raise ValueError(f"Level '{level}' not found in dataframe columns.")
    group_col = level

    df_h = df[(df["hab"] == habitat) & (df["year"] == year)]
    if df_h.empty:
        raise ValueError(f"No data for habitat '{habitat}' in year {year}.")

    day_cols = [c for c in df_h.columns if isinstance(c, int)]
    subset = df_h.groupby(group_col)[day_cols].sum()
    daily_totals = subset.sum(axis=0)
    shares = subset.div(daily_totals, axis=1).fillna(0)
    days = shares.columns.tolist()

    big_palette = (px.colors.qualitative.Set3 + px.colors.qualitative.Set2 +
                   px.colors.qualitative.Set1 + px.colors.qualitative.Dark24 +
                   px.colors.qualitative.Light24)

    fig = go.Figure()
    for i, group in enumerate(shares.index):
        fig.add_trace(go.Scatter(
            x=days,
            y=shares.loc[group],
            mode='none',
            stackgroup='one',
            name=group,
            fill='tonexty',
            fillcolor=big_palette[i % len(big_palette)],
            customdata=np.array(shares.loc[group]).reshape(1, -1)[0],
            hovertemplate=f"{group_col.capitalize()}: {group}<br>DOY: %{{x}}<br>Daily share: %{{customdata:.1%}}<extra></extra>"
        ))

    title = f"Relative daily contributions to {resource_type} production in habitat '{habitat}' ({year})"
    fig.update_layout(
        title=title, xaxis_title="Day of Year",
        yaxis_title=f"Share of total {resource_type} production",
        width=1100, height=680,
        legend=dict(orientation="v", yanchor="top", y=1.0,
                          xanchor="left", x=1.02, font=dict(size=10)),
        legend_title_text=group_col,
        margin=dict(r=220, b=60))
    return fig

def plot_pie_contributions_habitat(df, habitat, year, start_day=1, end_day=365, level="plant", resource_type="Resource"):
    """
    Interactive pie chart showing production contributions within a single habitat
    for a selected period. Only plant/genus/family levels are allowed.
    
    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'hab', 'year', group column (plant/genus/family), and daily DOY columns (1–366).
    habitat : str
        Habitat to filter.
    year : int
        Year to visualize.
    start_day : int
        First DOY to include.
    end_day : int
        Last DOY to include.
    level : str
        Grouping level: 'plant', 'genus', or 'family'.
    resource_type : str
        Label for title and hover.
        
    Returns
    -------
    fig : plotly.graph_objects.Figure
    """
    
    # --- Validate level
    if level.lower() == "habitat":
        raise ValueError("level='habitat' is not allowed for pie chart within a single habitat. Use plant/genus/family.")
    if level not in df.columns:
        raise ValueError(f"Level '{level}' not found in dataframe columns.")
    group_col = level

    # --- Filter by habitat and year
    df_h = df[(df["hab"] == habitat) & (df["year"] == year)]
    if df_h.empty:
        raise ValueError(f"No data for habitat '{habitat}' in year {year}.")

    # --- Identify day columns
    day_cols = [c for c in df_h.columns if isinstance(c, int)]
    
    # --- Aggregate by group
    subset = df_h.groupby(group_col)[day_cols].sum()
    
    # --- Restrict to selected period
    cols = [d for d in range(start_day, end_day + 1) if d in subset.columns]
    totals = subset[cols].sum(axis=1)
    grand_total = totals.sum() if totals.sum() > 0 else 1  # avoid division by zero

    # --- Prepare hover text and legend labels
    hover_text = [f"{idx}<br>Total: {v:.1f} mg/m²<br>Share: {v/grand_total:.1%}" for idx, v in totals.items()]
    labels_with_pct = [f"{idx} ({v/grand_total:.1%})" for idx, v in totals.items()]

    # --- Color palette
    big_palette = (
        px.colors.qualitative.Set3 +
        px.colors.qualitative.Set2 +
        px.colors.qualitative.Set1 +
        px.colors.qualitative.Dark24 +
        px.colors.qualitative.Light24
    )
    colors = [big_palette[i % len(big_palette)] for i in range(len(totals))]

    # --- Title
    title = (f"{group_col.capitalize()} contributions to {resource_type} production in "
             f"habitat '{habitat}' ({year}, days {start_day}-{end_day})"
             f"<br><sup>Slice size = each group's share of the total for this period, "
             f"not an absolute amount - hover a slice for its total.</sup>")

    # --- Create pie chart
    fig = go.Figure(go.Pie(
        labels=labels_with_pct,
        values=totals,
        hoverinfo="text",
        hovertext=hover_text,
        textinfo="none",
        marker=dict(colors=colors),
        showlegend=True
    ))

    fig.update_layout(title=title, legend_title_text=group_col, width=900, height=700)
    return fig

_PIE_BODY_PX = 440     # height reserved for the pie itself


def _ph(n_items):
    """Total figure height: fixed pie area + ~22 px per legend row below it."""
    return _PIE_BODY_PX + 70 + 22 * n_items


def _py(n_items):
    """Bottom edge (paper fraction) of the pie area; legend sits below it."""
    return 1.0 - (_PIE_BODY_PX / _ph(n_items))


def plot_habitat_composition_pie(cover_map, habitat_name):
    """
    Interactive pie chart of a habitat's species composition, using each
    species' AverageCover share (%) as stored in the habitat's own input
    CSV - the same value the model uses to scale each species' production
    curve before summing to the habitat level (see
    floral_resource_habitat_curve()). If the listed shares don't add up
    to 100%, the remainder is shown as a single "Other non-flowering
    species" slice (ground covered by species not tracked in this
    habitat's composition list).

    Parameters
    ----------
    cover_map : dict
        {plant_name: average_cover_percent}. Entries with a missing/NaN/
        zero share are skipped.
    habitat_name : str
        Used in the chart title only.

    Returns
    -------
    fig : plotly.graph_objects.Figure, or None if there is nothing to plot.
    """
    items = [(p, v) for p, v in cover_map.items() if pd.notna(v) and v > 0]
    if not items:
        return None
    items.sort(key=lambda kv: kv[1], reverse=True)

    total = sum(v for _, v in items)
    remainder = 100.0 - total
    has_other = remainder > 0.5   # ignore rounding noise below this
    if has_other:
        items.append(("Other non-flowering species", remainder))

    hover_text = [f"{p}<br>Share: {v:.1f}%" for p, v in items]
    labels_with_pct = [f"{p} ({v:.1f}%)" for p, v in items]
    shares = [v for _, v in items]

    big_palette = (
        px.colors.qualitative.Set3 +
        px.colors.qualitative.Set2 +
        px.colors.qualitative.Set1 +
        px.colors.qualitative.Dark24 +
        px.colors.qualitative.Light24
    )
    n_species = len(items) - (1 if has_other else 0)
    colors = [big_palette[i % len(big_palette)] for i in range(n_species)]
    if has_other:
        colors.append("#c9c9c9")   # neutral gray for the "other" slice

    fig = go.Figure(go.Pie(
        labels=labels_with_pct,
        values=shares,
        hoverinfo="text",
        hovertext=hover_text,
        textinfo="none",
        marker=dict(colors=colors),
        domain=dict(x=[0.05, 0.95], y=[_py(len(items)), 1.0]),
        showlegend=True,
    ))
    fig.update_layout(
        title=(f"Species composition - {habitat_name}"
               f"<br><sup>Share of each species in the habitat mix "
               f"(AverageCover, as used by the model).</sup>"),
        legend_title_text="Species",
        legend=dict(font=dict(size=12), orientation="v", x=0.0, xanchor="left",
                    y=_py(len(items)) - 0.01, yanchor="top"),
        width=900, height=_ph(len(items)),
        margin=dict(t=70, b=10, l=10, r=10),
    )
    return fig


def plot_share_pie(items, title, subtitle="", grey_labels=()):
    """
    Generic interactive pie of (label, percent) pairs. Labels listed in
    grey_labels (e.g. "Other non-flowering species") get neutral greys
    instead of palette colours. Returns a Figure, or None if empty.
    """
    items = [(l, v) for l, v in items if pd.notna(v) and v > 0]
    if not items:
        return None
    palette = (px.colors.qualitative.Set3 + px.colors.qualitative.Set2 +
               px.colors.qualitative.Set1 + px.colors.qualitative.Dark24 +
               px.colors.qualitative.Light24)
    greys = {"Other non-flowering species": "#c9c9c9", "Non-modelled land": "#e3e3e3",
             "Area without a defined habitat": "#e3e3e3"}
    colors, k = [], 0
    for l, _ in items:
        if l in grey_labels:
            colors.append(greys.get(l, "#d5d5d5"))
        else:
            colors.append(palette[k % len(palette)]); k += 1
    fig = go.Figure(go.Pie(
        labels=[f"{l} ({v:.1f}%)" for l, v in items],
        values=[v for _, v in items],
        hoverinfo="text",
        hovertext=[f"{l}<br>Share: {v:.1f}%" for l, v in items],
        textinfo="none", marker=dict(colors=colors), showlegend=True,
        domain=dict(x=[0.05, 0.95], y=[_py(len(items)), 1.0])))
    fig.update_layout(
        title=title + (f"<br><sup>{subtitle}</sup>" if subtitle else ""),
        legend_title_text="",
        legend=dict(font=dict(size=12), orientation="v", x=0.0, xanchor="left",
                    y=_py(len(items)) - 0.01, yanchor="top"),
        width=900, height=_ph(len(items)),
        margin=dict(t=70, b=10, l=10, r=10))
    return fig


def plot_total_production_within_habitat(df, habitat, year, start_day=1, end_day=365, level="plant", resource_type="Resource"):
    """
    Bar plot of total production per plant/genus/family within a single habitat.
    """
    if level.lower() == "habitat":
        raise ValueError("level='habitat' is not allowed for pie chart within a single habitat. Use plant/genus/family.")
    if level not in df.columns:
        raise ValueError(f"Level '{level}' not found in dataframe columns.")
    group_col = level

    df_h = df[(df["hab"] == habitat) & (df["year"] == year)]
    if df_h.empty:
        raise ValueError(f"No data for habitat '{habitat}' in year {year}.")

    day_cols = [c for c in df_h.columns if isinstance(c, int)]
    days_in_range = [d for d in day_cols if start_day <= d <= end_day]

    subset = df_h.groupby(group_col)[days_in_range].sum()
    totals = subset.sum(axis=1).reset_index()
    totals.columns = [group_col, "total"]

    totals["hover_text"] = [f"{group_col}: {row[group_col]}<br>Total production: {row['total']:.2f} mg/m²"
                            for _, row in totals.iterrows()]

    title = f"{resource_type} production per {level} in habitat '{habitat}' ({year}, days {start_day}-{end_day})"

    MAX_LABEL = 25
    totals["label"] = totals[group_col].astype(str).apply(
        lambda s: s[:MAX_LABEL] + "…" if len(s) > MAX_LABEL else s)

    fig = px.bar(
        totals,
        x="label",
        y="total",
        labels={"label": group_col, "total": f"Total {resource_type} production"},
        title=title
    )
    fig.update_traces(hovertemplate=totals["hover_text"])
    fig.update_layout(
        xaxis_title=group_col,
        yaxis_title=f"Total {resource_type} production (mg/m²)",
        xaxis=dict(tickangle=-40),
        bargap=0.3, height=580,
        margin=dict(b=200))
    return fig

def total_production_per_habitat(df, habitats, year, start_day=1, end_day=365, resource_type="Resource"):
    """
    Bar plot showing total production per habitat between two days of year.

    Parameters
    ----------
    df : pd.DataFrame
        Must include 'hab', 'year', and daily DOY columns (1-366).
    habitats : list of str
        List of habitats to include.
    year : int
        Year to filter.
    start_day : int
        First DOY (inclusive).
    end_day : int
        Last DOY (inclusive).
    resource_type : str
        Label for y-axis and hover text.

    Returns
    -------
    fig : plotly.graph_objects.Figure
    """

    # Filter by year and habitats
    df_h = df[(df["hab"].isin(habitats)) & (df["year"] == year)]
    if df_h.empty:
        raise ValueError("No data for the selected habitats/year.")

    # Identify day columns in range
    day_cols = [c for c in df_h.columns if isinstance(c, int)]
    days_in_range = [d for d in day_cols if start_day <= d <= end_day]

    # Calculate total production per habitat
    totals = df_h.groupby("hab")[days_in_range].sum().sum(axis=1).reset_index()
    totals.columns = ["habitat", "total"]

    # Sort habitats by total production descending
    totals = totals.sort_values(by="total", ascending=False)

    # Prepare hover text
    totals["hover_text"] = [f"Habitat: {row['habitat']}<br>Total {resource_type}: {row['total']:.2f} mg/m²"
                            for _, row in totals.iterrows()]

    # Create bar plot
    fig = px.bar(
        totals,
        x="habitat",
        y="total",
        title=f"Total {resource_type} production per habitat ({year}, days {start_day}-{end_day})",
        labels={"total": f"Total {resource_type} production", "habitat": "Habitat"}
    )
    fig.update_traces(hovertemplate=totals["hover_text"])
    fig.update_layout(
        yaxis_title=f"Total {resource_type} production (mg/m²)",
        xaxis_title="Habitat",
        xaxis=dict(tickangle=-40),
        bargap=0.3, height=580,
        margin=dict(b=200)
    )

    return fig


# Habitat-level visualization ui

def interactive_habitat_plots(ComboHabP_years, ComboHabN_years, ComboHabS_years,
                              output_dir=None, label_getter=None):
    """Interactive widget for habitat-level plots with resource-dependent input dataframe."""
    
    # --- Widgets
    resource_widget = widgets.Dropdown(
        options=["pollen", "nectar", "sugar"],
        value="pollen",
        description="Resource:"
    )
    
    year_widget = widgets.Dropdown(description="Year:")
    habitat_widget = widgets.SelectMultiple(description="Habitats:")
    
    level_widget = widgets.Dropdown(
        options=["habitat", "plant", "genus", "family"],
        value="habitat",
        description="Level:"
    )

    plot_type_widget = widgets.Dropdown(
        options=[
            "Daily production",
            "Daily shares",
            "Pie contributions",
            "Comparison between habitats"
        ],
        description="Plot type:"
    )

    start_day_slider, start_day_box = _make_doy_slider(1,   'Start day:')
    end_day_slider,   end_day_box   = _make_doy_slider(365, 'End day:')

    output       = widgets.Output()
    status_label = widgets.HTML("")

    # Levels not supported by certain plot types - kept out of the level
    # dropdown's options for those plot types so an invalid combination
    # can never be selected in the first place.
    _HAB_LEVEL_OPTIONS   = ["habitat", "plant", "genus", "family"]
    _HAB_RESTRICTED_LVLS = {
        "Daily shares":      {"habitat"},
        "Pie contributions": {"habitat"},
    }

    # --- Initial setup
    current_df = update_resource_options_habitat(
        resource_widget.value,
        ComboHabP_years, ComboHabN_years, ComboHabS_years,
        year_widget, habitat_widget
    )
    update_widgets_visibility(plot_type_widget.value, start_day_box, end_day_box, level_widget,
                              full_level_options=_HAB_LEVEL_OPTIONS,
                              restricted_levels=_HAB_RESTRICTED_LVLS)

    # --- Save-plot button (HTML) shown above the plots
    saver = _PlotSaver(output_dir, label_getter)

    def _show_fig(fig, name=None):
        display(fig)
        saver.add(fig, _plot_stem(
            "habitat", plot_type_widget.value, resource_widget.value, name,
            year_widget.value, level_widget.value))

    # --- Observers
    def _clear_stale_display(change=None):
        # Same fix as species level and landscape level: any settings
        # widget changing clears the current plot/status immediately
        # rather than leaving it stale until Generate is clicked again.
        with output:
            clear_output()
        status_label.value = ""
        saver.reset()

    resource_widget.observe(
        lambda change: update_resource_options_habitat(
            resource_widget.value,
            ComboHabP_years, ComboHabN_years, ComboHabS_years,
            year_widget, habitat_widget
        ),
        names="value"
    )

    plot_type_widget.observe(
        lambda change: update_widgets_visibility(
            plot_type_widget.value,
            start_day_box,
            end_day_box,
            level_widget,
            full_level_options=_HAB_LEVEL_OPTIONS,
            restricted_levels=_HAB_RESTRICTED_LVLS
        ),
        names="value"
    )

    for _w in (resource_widget, year_widget, habitat_widget, level_widget,
               plot_type_widget, start_day_slider, end_day_slider):
        _w.observe(_clear_stale_display, names="value")

    # --- Plot button callback
    def generate_plot(b):
        plot_button.disabled = True
        plot_button.description = "⏳ Generating..."
        saver.reset()
        with output:
            clear_output()
            try:
                df = get_resource_df(resource_widget.value, analysis_level="Habitat",
                    ComboHabP_years=ComboHabP_years,
                    ComboHabN_years=ComboHabN_years,
                    ComboHabS_years=ComboHabS_years)

                if plot_type_widget.value == "Daily production":
                    for hab in habitat_widget.value:
                        fig = plot_daily_production_habitat(
                            df, habitat=hab, year=year_widget.value,
                            resource_type=resource_widget.value,
                            level=level_widget.value
                        )
                        _show_fig(fig, hab)
                elif plot_type_widget.value == "Daily shares":
                    for hab in habitat_widget.value:
                        fig = plot_daily_shares_habitat(
                            df, habitat=hab, year=year_widget.value,
                            level=level_widget.value,
                            resource_type=resource_widget.value
                        )
                        _show_fig(fig, hab)
                elif plot_type_widget.value == "Pie contributions":
                    for hab in habitat_widget.value:
                        fig = plot_pie_contributions_habitat(
                            df, habitat=hab, year=year_widget.value,
                            start_day=start_day_slider.value,
                            end_day=end_day_slider.value,
                            level=level_widget.value,
                            resource_type=resource_widget.value
                        )
                        _show_fig(fig, hab)
                elif plot_type_widget.value == "Comparison between habitats":
                    fig = total_production_per_habitat(
                        df, habitats=list(habitat_widget.value),
                        year=year_widget.value,
                        start_day=start_day_slider.value,
                        end_day=end_day_slider.value,
                        resource_type=resource_widget.value
                    )
                    _show_fig(fig)
            except Exception as e:
                print("Error:", e)
                status_label.value = ""
            else:
                status_label.value = (
                    f"<span style='{STATUS_STYLE}'>✅ "
                    f"{plot_type_widget.value} - {resource_widget.value}</span>")
            finally:
                saver.show()
                plot_button.disabled = False
                plot_button.description = "Generate plot"

    plot_button = widgets.Button(description="Generate plot", button_style="primary")
    plot_button.on_click(generate_plot)

    # --- Layout
    ui = widgets.VBox([
        plot_type_widget,
        resource_widget,
        year_widget,
        habitat_widget,
        level_widget,
        start_day_box,
        end_day_box,
        plot_button,
        status_label,
        saver.box,
        output
    ])

    display(ui)

### Landscape (ecosystem) - level

def plot_daily_production_landscape(df, year, level="habitat", show_landscape=True, resource_type="resource"):
    """
    Interactive step-like daily production curves per habitat / plant / Genus / Family,
    with optional step-like landscape background.
    Vertical dashed lines show the first and last day of landscape production.
    Year-round total landscape-level production is displayed above the plot.
    Hover shows DOY and production (rounded to 2 decimals) with units kg/km².

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with daily production columns as integers.
    year : int
        Year to plot.
    level : str
        Grouping level: "habitat", "plant", "Genus", "Family", or "Landscape".
    show_landscape : bool
        Whether to show landscape total as grey background.
    resource_type : str
        Resource type, e.g., "pollen", "nectar", "sugar". Added to title and y-axis label.
    """
    # Identify daily columns
    day_cols = [c for c in df.columns if isinstance(c, int)]

    # Map level to column name
    if level.lower() == "landscape":
        group_col = None
    else:
        group_col = "hab" if level == "habitat" else level

    # Aggregate by group+year
    if group_col is not None:
        subset = df.groupby([group_col, "year"], as_index=False)[day_cols].sum()
        subset = subset[subset["year"] == year].set_index(group_col)[day_cols]
    else:
        subset = df.groupby("year", as_index=False)[day_cols].sum()
        subset = subset[subset["year"] == year].set_index("year")[day_cols]

    # Transpose (rows=days, cols=groups)
    subset_T = subset.T
    days = subset_T.index  # x-axis

    # Compute landscape total (regardless of level)
    landscape_total = subset_T.sum(axis=1)
    year_total = landscape_total.sum()  # <-- year-round total production

    # Step-like coordinates for landscape
    step_days = []
    step_values = []
    for i in range(len(days)):
        day = days[i]
        val = landscape_total.iloc[i]
        if i == 0:
            step_days.append(day)
            step_values.append(val)
        else:
            step_days.append(day)
            step_values.append(landscape_total.iloc[i-1])
            step_days.append(day)
            step_values.append(val)

    y_max = max(step_values) * 1.1 if len(step_values) > 0 else 1

    # Find first and last day of landscape production
    production_days = np.where(landscape_total > 0)[0]
    if len(production_days) > 0:
        first_day = days[production_days[0]]
        last_day = days[production_days[-1]]
    else:
        first_day = last_day = None

    # Initialize Plotly figure
    fig = go.Figure()

    # Case 1: Landscape only → show only grey area
    if group_col is None:
        fig.add_trace(go.Scatter(
            x=step_days,
            y=step_values,
            fill='tozeroy',
            fillcolor='lightgrey',
            line=dict(color='lightgrey'),
            name='Landscape total',
            hoverinfo='x+y'
        ))

    # Case 2: Other levels → show landscape background + groups
    else:
        if show_landscape:
            fig.add_trace(go.Scatter(
                x=step_days,
                y=step_values,
                fill='tozeroy',
                fillcolor='lightgrey',
                line=dict(color='lightgrey'),
                name='Landscape total',
                hoverinfo='skip'
            ))

        # Add group lines
        for col in subset_T.columns:
            y_vals = subset_T[col].copy()
            y_vals[y_vals <= 0] = None  # mask zeros

            hover_text = [
                f"DOY: {d}<br>Production: {v:.2f} kg/km<sup>2</sup>" if v is not None else "" 
                for d, v in zip(days, y_vals)
            ]

            fig.add_trace(go.Scatter(
                x=days,
                y=y_vals,
                mode="lines",
                name=str(col),
                line=dict(width=2),
                line_shape='hv',
                hoverinfo='text',
                hovertext=hover_text
            ))

    # Add vertical dashed lines (if applicable)
    if first_day is not None and last_day is not None:
        label_y = y_max * 1.02

        fig.add_trace(go.Scatter(
            x=[first_day, first_day],
            y=[0, y_max],
            mode='lines',
            line=dict(dash='dash', color='darkgrey', width=2),
            showlegend=False
        ))
        fig.add_trace(go.Scatter(
            x=[last_day, last_day],
            y=[0, y_max],
            mode='lines',
            line=dict(dash='dash', color='darkgrey', width=2),
            showlegend=False
        ))

    # Layout
    if level == 'landscape':
        title = f"Seasonal distribution of {resource_type} production within the landscape ({year})"
    elif level == 'habitat':
        title = f"Seasonal distribution of {resource_type} production within the landscape at the habitat level ({year})"
    else:
        title = f"Seasonal distribution of {resource_type} production within the landscape at the plant level ({level}-level aggregation) ({year})"
    
    fig.update_layout(
        title=title,
        xaxis_title="Day of Year",
        yaxis_title=f"Production of {resource_type} (kg/km²)",
        legend_title=group_col if group_col else "Landscape",
        template="plotly_white",
        height=550,
        annotations=[
            dict(
                x=0.5, y=1.08, xref="paper", yref="paper",
                text=f"Total landscape {resource_type} production: {year_total:.2f} kg/km²",
                showarrow=False,
                font=dict(size=14, color="black")
            )
        ]
    )

    return fig

def plot_daily_shares_landscape(df, year, level="habitat", resource_type="Resource"):
    """
    Interactive stacked area plot of daily shares per habitat / plant / genus / family
    using Plotly with hover showing daily % and unique colors per group.
    Includes resource type in the title.
    """
    
    if level.lower() == "landscape":
        raise ValueError("level='landscape' is not allowed for pie chart within a single landscape. Use habitat/plant/genus/family.")
    
    # Determine group column
    group_col = "hab" if level == "habitat" else level
    
    if group_col not in df.columns:
        raise ValueError(f"Level '{level}' not found in dataframe columns.")
    
    # Only day columns (integers)
    day_cols = [c for c in df.columns if isinstance(c, int)]
    
    # Aggregate by group + year
    subset = df.groupby([group_col, "year"], as_index=False)[day_cols].sum()
    subset = subset[subset["year"] == year].set_index(group_col)[day_cols]
    
    # Compute daily shares
    daily_totals = subset.sum(axis=0)
    shares = subset.div(daily_totals, axis=1)
    days = shares.columns.tolist()
    
    # Extended color palette (60+ distinct colors)
    big_palette = (
        px.colors.qualitative.Set3 +
        px.colors.qualitative.Set2 +
        px.colors.qualitative.Set1 +
        px.colors.qualitative.Dark24 +
        px.colors.qualitative.Light24
    )
    n_colors = len(big_palette)
    
    # Build stacked area figure
    fig = go.Figure()
    for i, group in enumerate(shares.index):
        fig.add_trace(go.Scatter(
            x=days,
            y=shares.loc[group],
            mode='none',           # no line, only filled area
            stackgroup='one',      # stacked area
            name=group,
            fill='tonexty',
            fillcolor=big_palette[i % n_colors],
            customdata=np.array(shares.loc[group]).reshape(1, -1)[0],
            hovertemplate=(
                f"Group: {group}<br>Day: %{{x}}<br>"
                "Daily share: %{customdata:.1%}<extra></extra>"
            )
        ))

    # Determine descriptive title based on level
    if level == "habitat":
        title = f"Relative daily habitat contributions to {resource_type} production at the landscape level ({year})"
    else:
        title = f"Relative daily plant contributions to {resource_type} production ({level}-level aggregation) at the landscape level ({year})"
    
    fig.update_layout(
        title=title,
        xaxis_title="Day of Year",
        yaxis_title=f"Share of total {resource_type} production",
        width=1100, height=680,
        legend=dict(orientation="v", yanchor="top", y=1.0,
                          xanchor="left", x=1.02, font=dict(size=10)),
        legend_title_text=group_col,
        margin=dict(r=220, b=60)
    )
    
    return fig

def plot_pie_contributions_landscape(df, year, start_day=1, end_day=365, level="habitat", resource_type="Resource"):
    """
    Interactive pie chart with Plotly showing production contributions 
    per habitat/plant/Genus/Family for a selected period.
    Resource type is added to the title.
    Legend shows group name + percentage.
    """
    
    if level.lower() == "landscape":
        raise ValueError("level='landscape' is not allowed for pie chart within a single landscape. Use habitat/plant/genus/family.")
    
    # Determine group column
    group_col = "hab" if level == "habitat" else level
    
    if group_col not in df.columns:
        raise ValueError(f"Level '{level}' not found in dataframe columns.")

    # Only day columns (integers)
    day_cols = [c for c in df.columns if isinstance(c, int)]
    
    # Aggregate by group + year
    subset = df.groupby([group_col, "year"], as_index=False)[day_cols].sum()
    
    # Select the desired year
    subset = subset[subset["year"] == year].set_index(group_col)[day_cols]
    
    # Restrict to chosen period
    cols = [d for d in range(start_day, end_day+1) if d in subset.columns]
    totals = subset[cols].sum(axis=1)
    grand_total = totals.sum()
    
    # Prepare hover text (mg/km²)
    hover_text = [
        f"{idx}<br>Total: {v:.1f} mg/km²<br>Share: {v/grand_total:.1%}"
        for idx, v in totals.items()
    ]
    
    # Legend labels with percentages
    labels_with_pct = [
        f"{idx} ({v/grand_total:.1%})" for idx, v in totals.items()
    ]
    
    # Extended color palette (60+ distinct colors)
    big_palette = (
        px.colors.qualitative.Set3 +
        px.colors.qualitative.Set2 +
        px.colors.qualitative.Set1 +
        px.colors.qualitative.Dark24 +
        px.colors.qualitative.Light24
    )
    colors = [big_palette[i % len(big_palette)] for i in range(len(totals))]

    # Determine descriptive title based on level
    if level == "habitat":
        title = f"Habitat contributions to {resource_type} production at the landscape level ({year}, days {start_day}-{end_day})"
    else:
        title = f"Plant contributions to {resource_type} production ({level}-level aggregation) at the landscape level ({year}, days {start_day}-{end_day})"
    title += ("<br><sup>Slice size = each group's share of the total for this period, "
              "not an absolute amount - hover a slice for its total.</sup>")

    # Pie chart
    fig = go.Figure(go.Pie(
        labels=labels_with_pct,  # legend shows name + %
        values=totals,
        hoverinfo="text",
        hovertext=hover_text,
        textinfo="none",  # hide text/percent on slices
        marker=dict(colors=colors),
        showlegend=True
    ))
    
    fig.update_layout(
        title=title,
        legend=dict(orientation="v", yanchor="top", y=1.0,
                          xanchor="left", x=1.02, font=dict(size=10)),
        legend_title_text=group_col,
        width=900, height=680,
        margin=dict(r=220, b=60)
    )
    
    return fig

def plot_total_production_within_landscape(df, year, start_day=1, end_day=365, level="habitat", resource_type="Resource"):
    """
    Interactive bar plot of total production per habitat / plant / Genus / Family
    between two days of year (using Plotly), with resource type in the title and formatted hover text.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with group_col, year, and daily columns as ints (DOY).
    year : int
        Year to filter.
    level : str
        "habitat" (default) or "plant"/"genus"/"family".
    resource_type : str
        Resource type, e.g., "Pollen", "Nectar", "Sugar".
    start_day : int
        Start day of year (inclusive).
    end_day : int
        End day of year (inclusive).
    """
    # Identify daily columns (integers only)
    day_cols = [c for c in df.columns if isinstance(c, int)]

    if level.lower() == "landscape":
        raise ValueError("level='landscape' is not allowed for pie chart within a single landscape. Use habitat/plant/genus/family.")
    
    # Determine group column
    group_col = "hab" if level == "habitat" else level
    
    if group_col not in df.columns:
        raise ValueError(f"Level '{level}' not found in dataframe columns.")

    # Aggregate by group+year
    subset = df.groupby([group_col, "year"], as_index=False)[day_cols].sum()
    subset = subset[subset["year"] == year].set_index(group_col)[day_cols]

    # Filter day range
    days_in_range = [d for d in day_cols if start_day <= d <= end_day]
    totals = subset[days_in_range].sum(axis=1).reset_index()

    # Create hover text
    totals["hover_text"] = [
        f"{group_col}: {row[group_col]}<br>Production: {row[0]:.2f} kg/km²"
        for _, row in totals.iterrows()
    ]

    # Determine descriptive title based on level
    if level == "habitat":
        title = f"{resource_type} production within the landscape per habitat type ({year}, days {start_day}-{end_day})"
    else:
        title = f"{resource_type} production within the landscape per plant ({level}-level aggregation) ({year}, days {start_day}-{end_day})"

    # Truncate long group labels for x-axis readability
    MAX_LABEL = 25
    totals["label"] = totals[group_col].astype(str).apply(
        lambda s: s[:MAX_LABEL] + "…" if len(s) > MAX_LABEL else s)

    # Create bar chart
    fig = px.bar(
        totals,
        x="label",
        y=0,
        labels={"label": group_col, 0: f"Total {resource_type} production"},
        title=title
    )

    # Update traces for formatted hover
    fig.update_traces(
        hovertemplate=totals["hover_text"]
    )

    fig.update_layout(
        xaxis_title=group_col,
        yaxis_title=f"Total {resource_type} production (kg/km²)",
        xaxis=dict(tickangle=-40),
        bargap=0.3, height=580,
        margin=dict(b=180)
    )

    return fig

# Interactive plotting ui

def interactive_landscape_plots(LandP_years, LandN_years, LandS_years,
                                raster_array=None, raster_description=None,
                                hab_pollen_curves=None, hab_nectar_curves=None,
                                hab_sugar_curves=None, output_dir=None,
                                pixel_size=(1, 1), label_getter=None):
    """Interactive widget for landscape-level plots with resource-dependent input dataframe."""

    # --- Widgets
    resource_widget = widgets.Dropdown(
        options=["pollen", "nectar", "sugar"],
        value="pollen",
        description="Resource:"
    )

    plot_type_widget = widgets.Dropdown(
        options=[
            "Daily production",
            "Daily shares",
            "Pie contributions",
            "Production contributions",
            "Animation",
            "Landscape snapshot (single day)",
        ],
        value="Daily production",
        description="Plot type:"
    )

    year_widget = widgets.Dropdown(description="Year:")

    level_widget = widgets.Dropdown(
        options=["landscape", "habitat", "plant", "genus", "family"],
        value="landscape",
        description="Level:"
    )

    start_day_slider, start_day_box = _make_doy_slider(1,   'Start day:')
    end_day_slider,   end_day_box   = _make_doy_slider(365, 'End day:')

    # Levels not supported by certain plot types - kept out of the level
    # dropdown's options for those plot types so an invalid combination
    # can never be selected in the first place.
    _LAND_LEVEL_OPTIONS   = ["landscape", "habitat", "plant", "genus", "family"]
    _LAND_RESTRICTED_LVLS = {
        "Daily shares":              {"landscape"},
        "Pie contributions":         {"landscape"},
        "Production contributions":  {"landscape"},
    }

    # --- Animation-specific widgets (shown for Animation and for the
    # single-day snapshot, which shares Resource/Year/Colour scale with it)
    anim_resource_w = widgets.Dropdown(
        options=["Pollen", "Nectar", "Sugar"], value="Pollen",
        description="Resource:", layout=widgets.Layout(display="none"))
    anim_year_w = widgets.Dropdown(description="Year:",
                                    layout=widgets.Layout(display="none"))
    anim_start_slider, anim_start_box = _make_doy_slider(1,   "Start day:")
    anim_end_slider,   anim_end_box   = _make_doy_slider(366, "End day:")
    anim_start_box.layout.display = "none"
    anim_end_box.layout.display   = "none"
    anim_step_w = widgets.Dropdown(
        options=[("Daily", 1), ("Every 3 days", 3), ("Weekly", 7), ("Bi-weekly", 14)],
        value=7, description="Frame step:",
        layout=widgets.Layout(display="none"))
    anim_cscale_w = widgets.Dropdown(
        options=["YlOrRd", "Viridis", "Plasma", "RdYlGn", "Blues"],
        value="YlOrRd", description="Colour scale:",
        layout=widgets.Layout(display="none"))

    # --- Snapshot-specific widget (single day, shown only for that plot
    # type - Animation uses the start/end range above instead)
    snap_day_slider, snap_day_box = _make_doy_slider(180, "Day:")
    snap_day_box.layout.display = "none"

    # Populate animation year dropdown from hab_pollen_curves if available
    if hab_pollen_curves is not None and not hab_pollen_curves.empty:
        anim_years = sorted(hab_pollen_curves["year"].unique().tolist())
        anim_year_w.options = anim_years
        anim_year_w.value   = anim_years[0]

    output       = widgets.Output()
    anim_output  = widgets.Output()   # dedicated animation output
    status_label = widgets.HTML("")
    # Force frontend attachment via direct trait mutation, NOT "with
    # output:" / "with anim_output:". This function can run synchronously
    # inside io_utils._finish_run's capture_output() block, which
    # temporarily replaces the kernel's real display publisher with a
    # plain CapturingDisplayPublisher for the duration of the block, and
    # that substitute publisher doesn't implement set_parent() the way
    # Output.__enter__() needs. Setting .outputs directly gets the same
    # "make the frontend attach this widget's view early" effect without
    # going through __enter__()/__exit__() at all - the same technique
    # io_utils._push_captured uses for exactly this reason.
    _empty_attach = ({"output_type": "display_data",
                       "data": {"text/html": ""}, "metadata": {}},)
    output.outputs      = _empty_attach
    anim_output.outputs = _empty_attach

    display_btn = widgets.Button(description="🖼️ Display animation",
                                 button_style="primary",
                                 layout=widgets.Layout(width="180px", display="none"),
                                 tooltip="Show the last-generated animation "
                                         "(separate from building it, in case the "
                                         "figure doesn't render immediately)")
    _anim_frames_holder = [None]   # (doys, png_bytes) set after each "Generate animation"

    def _on_display_anim(_):
        frames = _anim_frames_holder[0]
        if frames is None:
            with anim_output:
                clear_output()
                print("Generate the animation first.")
            return
        doys, png_bytes, anim_title = frames
        n = len(png_bytes)

        # The full title (resource/year/raster size) is shown as a normal
        # HTML label here rather than baked into the image like the GIF -
        # plain HTML wraps naturally at any width, so there's nothing for
        # it to clip against the way it did as matplotlib text on a
        # narrower frame.
        title_w  = widgets.HTML(
            f"<div style='font-size:13px;text-align:left;margin:2px 0'>{anim_title}</div>")
        img_w    = widgets.Image(value=png_bytes[0], format="png",
                                 layout=widgets.Layout(max_width="550px", height="auto"))
        play_w   = widgets.Play(min=0, max=n - 1, step=1, interval=350,
                                description="Press play")
        slider_w = widgets.IntSlider(min=0, max=n - 1, value=0, readout=False,
                                     layout=widgets.Layout(width="300px"))
        label_w  = widgets.Label(value=f"DOY {doys[0]} - {_doy_to_date(doys[0])}")
        # widgets.link (kernel-mediated), NOT jslink: jslink syncs the two
        # widgets' values purely in the browser, without a round trip
        # through Python - which means the observer below, which is what
        # actually swaps in the right PNG bytes per frame, would never
        # fire during Play's own autoplay. link keeps both synced through
        # the kernel so every frame change - from the slider or from Play -
        # reaches this callback. The per-frame message is tiny (one int),
        # and the PNG bytes it triggers are sent one frame at a time rather
        # than all at once - the same "many small messages beat one huge
        # one" principle behind the progress-bar batching elsewhere in
        # this codebase.
        widgets.link((play_w, "value"), (slider_w, "value"))

        def _on_frame_change(change):
            idx = change["new"]
            img_w.value   = png_bytes[idx]
            label_w.value = f"DOY {doys[idx]} - {_doy_to_date(doys[idx])}"
        slider_w.observe(_on_frame_change, names="value")

        with anim_output:
            clear_output()
            display(widgets.VBox([
                title_w,
                widgets.HBox([play_w, slider_w, label_w]),
                img_w,
            ]))

    display_btn.on_click(_on_display_anim)

    _anim_shared_widgets = [anim_resource_w, anim_year_w, anim_cscale_w]
    _anim_only_widgets   = [anim_start_box, anim_end_box, anim_step_w, display_btn]
    _snap_only_widgets   = [snap_day_box]
    _std_widgets  = [resource_widget, year_widget, level_widget,
                     start_day_box, end_day_box]

    # --- Initial setup
    update_resource_options_landscape(
        resource_widget.value, LandP_years, LandN_years, LandS_years, year_widget)
    update_widgets_visibility(plot_type_widget.value, start_day_box, end_day_box, level_widget,
                              full_level_options=_LAND_LEVEL_OPTIONS,
                              restricted_levels=_LAND_RESTRICTED_LVLS)

    # --- Save-plot button (HTML) shown above the plots
    saver = _PlotSaver(output_dir, label_getter)

    def _show_fig(fig):
        display(fig)
        saver.add(fig, _plot_stem(
            "landscape", plot_type_widget.value, resource_widget.value,
            year_widget.value, level_widget.value))

    # --- Observers
    def _clear_stale_display(change=None):
        # Shared by every settings widget below (not just plot_type): any
        # of them changing means the currently-shown plot/animation/status
        # no longer matches what's selected, so it should disappear
        # immediately rather than linger until the user clicks Generate
        # again.
        with output:
            clear_output()
        with anim_output:
            clear_output()
        status_label.value = ""
        saver.reset()

    resource_widget.observe(
        lambda change: update_resource_options_landscape(
            resource_widget.value, LandP_years, LandN_years, LandS_years, year_widget),
        names="value")
    for _w in (resource_widget, year_widget, level_widget,
               start_day_slider, end_day_slider,
               anim_resource_w, anim_year_w, anim_start_slider, anim_end_slider,
               anim_step_w, anim_cscale_w, snap_day_slider):
        _w.observe(_clear_stale_display, names="value")

    def _on_plot_type(change):
        # Clear whatever's currently shown before switching controls -
        # otherwise the previous plot type's output (and status message)
        # just sits there, stale, until the user clicks Generate again.
        _clear_stale_display()
        is_anim = change["new"] == "Animation"
        is_snap = change["new"] == "Landscape snapshot (single day)"
        for w in _anim_shared_widgets:
            w.layout.display = None if (is_anim or is_snap) else "none"
        for w in _anim_only_widgets:
            w.layout.display = None if is_anim else "none"
        for w in _snap_only_widgets:
            w.layout.display = None if is_snap else "none"
        if not (is_anim or is_snap):
            # Restore every std widget first (resource/year aren't touched
            # by update_widgets_visibility itself -- it only manages
            # start/end-day sliders and level_widget's own visibility) then
            # let it selectively hide start/end-day for plot types that
            # don't need them.
            for w in _std_widgets:
                w.layout.display = None
            update_widgets_visibility(change["new"], start_day_box, end_day_box, level_widget,
                                      full_level_options=_LAND_LEVEL_OPTIONS,
                                      restricted_levels=_LAND_RESTRICTED_LVLS)
        else:
            for w in _std_widgets:
                w.layout.display = "none"
        plot_button.description = ("Generate animation" if is_anim else
                                   "Generate snapshot" if is_snap else "Generate plot")

    plot_type_widget.observe(_on_plot_type, names="value")

    # --- Plot generation callback
    # --- Plot generation callback
    def generate_plot(b):
        is_anim = plot_type_widget.value == "Animation"
        is_snap = plot_type_widget.value == "Landscape snapshot (single day)"
        plot_button.disabled = True
        plot_button.description = ("⏳ Building..." if is_anim else
                                   "⏳ Rendering..." if is_snap else "⏳ Generating...")
        _button_restored = [False]   # flag: button already reset before display(fig)
        saver.reset()
        with output:
            clear_output()
        try:
            if is_anim:
                with output:
                    clear_output()
                    if raster_array is None or raster_description is None:
                        print("Animation requires a GeoTIFF raster upload "
                              "(not available with a precomputed CSV).")
                        return
                    if hab_pollen_curves is None:
                        print("Animation requires habitat-level production curves.")
                        return
                    resource_map = {
                        "Pollen": (hab_pollen_curves, "pollen_prod_per_m2_habitat"),
                        "Nectar": (hab_nectar_curves, "nectar_prod_per_m2_habitat"),
                        "Sugar":  (hab_sugar_curves,  "sugar_prod_per_m2_habitat"),
                    }
                    val_to_hab = dict(zip(
                        raster_description["Value"].astype(int),
                        raster_description["Hab"].astype(str)))
                    curves_df, col = resource_map[anim_resource_w.value]
                    curves_year = curves_df[
                        curves_df["year"] == anim_year_w.value][
                        ["hab", "day", col]].copy()
                    curves_year["hab"] = curves_year["hab"].astype(str)
                    if curves_year.empty:
                        print(f"No data for {anim_resource_w.value}, year {anim_year_w.value}.")
                        return
                    n_approx = ((anim_end_slider.value - anim_start_slider.value)
                                // anim_step_w.value + 1)
                    if n_approx > 120:
                        print(f"⚠️  {n_approx} frames - may be slow.")
                    print("Building animation (GIF)…")
                orig_r, orig_c = raster_array.shape
                _px_w, _px_h   = pixel_size
                _size_note     = (f" | Raster: {orig_r}×{orig_c} px"
                                  f" | Cell: {_px_w:.0f}×{_px_h:.0f} m")
                title = (f"{anim_resource_w.value} production - "
                         f"{anim_year_w.value} - mg/m²/day")
                # Rendered once as individual PNG frames, then either shown
                # interactively (one small frame swapped at a time via
                # Play/slider - see _on_display_anim) or assembled into a
                # GIF for the auto-saved file below. Neither path embeds a
                # Plotly animation figure with one full JSON heatmap frame
                # per DOY, which for a "Daily" step and a large raster grew
                # large enough that Voila's Comm channel could fail to
                # render it the first time (see the "Generate -> Display"
                # split below, which used to be the only mitigation for
                # that). Sending one small frame at a time instead sidesteps
                # the problem at its source, the same principle behind the
                # progress-bar batching fix elsewhere in this codebase.
                doys, png_bytes = _render_animation_frames(
                    raster_array, val_to_hab, curves_year, col,
                    anim_start_slider.value, anim_end_slider.value,
                    anim_step_w.value, anim_cscale_w.value)
                _anim_frames_holder[0] = (doys, png_bytes, title + _size_note)
                gif_bytes = _build_animation_gif(png_bytes, title=title + _size_note)
                save_msg = ""
                if output_dir is not None:
                    fname = _unique_animation_path(
                        output_dir, anim_resource_w.value, anim_year_w.value,
                        label=(label_getter() if label_getter else ""))
                    with open(fname, "wb") as f:
                        f.write(gif_bytes)
                    save_msg = f"✅ Saved: {fname}"
                # Building and displaying remain two separate user actions
                # (Generate -> Display button): building is still the
                # CPU-heavy step (rendering each frame with matplotlib), so
                # keeping it separate from display avoids doing a lot of
                # synchronous work and a render in the same callback.
                plot_button.disabled = False
                plot_button.description = "Generate animation"
                status_label.value = (
                    f"<span style='{STATUS_STYLE}'>✅ Animation built "
                    f"- {anim_resource_w.value} - {anim_year_w.value} "
                    f"- click 'Display animation' to show it.</span>"
                    f"<br><span style='font-size:0.85em;color:#666'>"
                    f"Shown with Play/Pause and a scrub slider. Also "
                    f"automatically saved as a GIF in the output folder.</span>")
                with output:
                    clear_output()
                    if save_msg:
                        print(save_msg)
                with anim_output:
                    clear_output()
                _button_restored[0] = True
                return

            elif is_snap:
                with output:
                    clear_output()
                    if raster_array is None or raster_description is None:
                        print("Landscape snapshot requires a GeoTIFF raster upload "
                              "(not available with a precomputed CSV).")
                        return
                    if hab_pollen_curves is None:
                        print("Landscape snapshot requires habitat-level production curves.")
                        return
                    resource_map = {
                        "Pollen": (hab_pollen_curves, "pollen_prod_per_m2_habitat"),
                        "Nectar": (hab_nectar_curves, "nectar_prod_per_m2_habitat"),
                        "Sugar":  (hab_sugar_curves,  "sugar_prod_per_m2_habitat"),
                    }
                    val_to_hab = dict(zip(
                        raster_description["Value"].astype(int),
                        raster_description["Hab"].astype(str)))
                    curves_df, col = resource_map[anim_resource_w.value]
                    curves_year = curves_df[
                        curves_df["year"] == anim_year_w.value][
                        ["hab", "day", col]].copy()
                    curves_year["hab"] = curves_year["hab"].astype(str)
                    if curves_year.empty:
                        print(f"No data for {anim_resource_w.value}, year {anim_year_w.value}.")
                        return
                    try:
                        fig = _build_single_day_figure(
                            raster_array, val_to_hab, curves_year, col,
                            snap_day_slider.value, anim_cscale_w.value,
                            f"{anim_resource_w.value} production - {anim_year_w.value}")
                    except ValueError as exc:
                        print(f"❌ {exc}")
                        return
                    clear_output()
                    # A single static Plotly figure, the same size as any
                    # other plot type here (e.g. Daily production) - no
                    # Generate/Display split needed, since there's no
                    # per-frame payload to worry about. Plotly's own
                    # toolbar (camera icon) already saves it as a PNG.
                    fig.show()
                    saver.add(fig, _plot_stem(
                        "landscape_snapshot", anim_resource_w.value,
                        anim_year_w.value, f"DOY{snap_day_slider.value}"))
                status_label.value = (
                    f"<span style='{STATUS_STYLE}'>✅ Snapshot rendered "
                    f"- {anim_resource_w.value} - {anim_year_w.value} - "
                    f"DOY {snap_day_slider.value}.</span>")
                return

            # Non-animation: clear previous animation
            with anim_output:
                clear_output()
            df = get_resource_df(
                resource_widget.value, analysis_level="Landscape",
                LandP_years=LandP_years, LandN_years=LandN_years,
                LandS_years=LandS_years)
            with output:
                clear_output()
                if plot_type_widget.value == "Daily production":
                    _show_fig(plot_daily_production_landscape(
                        df, year=year_widget.value, level=level_widget.value,
                        show_landscape=True, resource_type=resource_widget.value))
                elif plot_type_widget.value == "Daily shares":
                    _show_fig(plot_daily_shares_landscape(
                        df, year=year_widget.value, level=level_widget.value,
                        resource_type=resource_widget.value))
                elif plot_type_widget.value == "Pie contributions":
                    _show_fig(plot_pie_contributions_landscape(
                        df, year=year_widget.value,
                        start_day=start_day_slider.value,
                        end_day=end_day_slider.value,
                        level=level_widget.value, resource_type=resource_widget.value))
                elif plot_type_widget.value == "Production contributions":
                    _show_fig(plot_total_production_within_landscape(
                        df, year=year_widget.value,
                        start_day=start_day_slider.value,
                        end_day=end_day_slider.value,
                        level=level_widget.value, resource_type=resource_widget.value))
        except Exception as e:
            with output:
                clear_output()
                print("Error:", e)
            status_label.value = ""
        else:
            if not is_anim:
                status_label.value = (
                    f"<span style='{STATUS_STYLE}'>✅ "
                    f"{plot_type_widget.value} - {resource_widget.value}</span>")
            else:
                status_label.value = (
                    f"<span style='{STATUS_STYLE}'>✅ Animation generated "
                    f"- {anim_resource_w.value} - {anim_year_w.value}</span>")
        finally:
            saver.show()
            if not _button_restored[0]:   # only restore if animation didn't already do it
                plot_button.disabled = False
                plot_button.description = ("Generate animation" if is_anim else
                                           "Generate snapshot" if is_snap else "Generate plot")

    plot_button = widgets.Button(description="Generate plot", button_style="primary")
    plot_button.on_click(generate_plot)

    ui = widgets.VBox([
        plot_type_widget,
        resource_widget,
        year_widget,
        level_widget,
        start_day_box,
        end_day_box,
        anim_resource_w,
        anim_year_w,
        anim_start_box,
        anim_end_box,
        anim_step_w,
        anim_cscale_w,
        snap_day_box,
        plot_button,
        display_btn,
        status_label,
        saver.box,
        anim_output,
        output
    ])

    display(ui)

# ---------------------------------------------------------------------------
# Save helpers (appended - works with all plot functions above)
# ---------------------------------------------------------------------------

import os as _os

def _add_save_button(fig_fn, output_dir, filename_stem, output_widget):
    """
    Display a 'Save figure' button beneath an existing Plotly figure.
    fig_fn() must return a plotly Figure when called.
    """
    save_btn = widgets.Button(description="💾  Save figure",
                               button_style="", icon="download",
                               layout=widgets.Layout(width="160px"),
                               tooltip=f"Save as {filename_stem}.html and .png")
    save_out = widgets.Output()

    def _on_save(_):
        with save_out:
            clear_output()
            try:
                fig = fig_fn()
                html_path = _os.path.join(output_dir, f"{filename_stem}.html")
                fig.write_html(html_path)
                print(f"✅ Saved: {html_path}")
                try:
                    png_path = _os.path.join(output_dir, f"{filename_stem}.png")
                    fig.write_image(png_path, width=1200, height=600)
                    print(f"✅ Saved: {png_path}")
                except Exception:
                    print("ℹ️  PNG export requires kaleido: pip install kaleido")
            except Exception as exc:
                print(f"❌ Save failed: {exc}")

    save_btn.on_click(_on_save)
    with output_widget:
        display(widgets.VBox([save_btn, save_out]))
